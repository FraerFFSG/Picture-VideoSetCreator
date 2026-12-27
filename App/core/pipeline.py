from __future__ import annotations

import logging
import os
import queue
import threading
import time
from dataclasses import replace
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .caption import CaptionCache, Captioner, SceneNamer
from .checkpoint import ScanCheckpoint, describe_checkpoint, read_checkpoint
from .cluster import find_sets
from .config import Settings
from .duplicates import find_duplicates_for_photos, plan_duplicate_photos
from .embed import (
    CLIP_DIM,
    DINO_DIM,
    ClipEmbedder,
    DinoEmbedder,
    EmbeddingCache,
    fuse_embeddings,
    load_rgb,
)
from .action import get_action_catalog
from .models import Analysis, Photo, PhotoSet
from .name_groups import name_sets_for_photos
from .naming import build_name, caption_keywords, slugify, unique_name
from .style import STYLE_SUFFIX
from .scan import scan_folder
from .text_detect import current_text_signature, clear_text_flags
from .quality import QualityThresholds, assess_photos
from .templates import build_set_tokens, render_name_template, validate_name_template
from .theme import (
    THEME_SUFFIX,
    PersonDetector,
    ThemeAnalyzer,
    refine_sets,
    split_sets_by_text,
)
from . import video as video_lib

log = logging.getLogger(__name__)


class Cancelled(Exception):
    pass


class Reporter:
    """Пересчитывает прогресс фаз в общий процент (0..100)."""

    def __init__(self, status_cb, progress_cb, should_cancel):
        self.status_cb = status_cb
        self.progress_cb = progress_cb
        self.should_cancel = should_cancel
        self.phase = ""
        self.base = 0.0
        self.weight = 0.0

    def begin(self, phase: str, base: float, weight: float, text: str = "") -> None:
        self.phase = phase
        self.base = base
        self.weight = weight
        if text:
            self.status_cb(text)

    def status(self, text: str) -> None:
        self.status_cb(text)

    def progress(self, current: int, total: int, text: str | None = None) -> None:
        ratio = 1.0 if total <= 0 else min(1.0, max(0.0, current / total))
        self.progress_cb(int(round(self.base + self.weight * ratio)))
        if text:
            self.status_cb(text)

    def check_cancel(self) -> None:
        if self.should_cancel():
            raise Cancelled()


class _ModelService:
    """Единственный поток, в котором загружаются и используются модели.

    PyTorch/CUDA на Windows падает, если одну и ту же модель вызывать из
    разных потоков (наблюдался access violation в BLIP после пересчёта сетов).
    Поэтому все обращения к моделям сериализуются в этом постоянном потоке.
    """

    def __init__(self) -> None:
        self._queue: queue.Queue = queue.Queue()
        self._thread = threading.Thread(
            target=self._loop, name="psf-models", daemon=True
        )
        self._thread.start()

    def call(self, fn, *args, **kwargs):
        future: Future = Future()
        self._queue.put((fn, args, kwargs, future))
        return future.result()

    def _loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            fn, args, kwargs, future = item
            if not future.set_running_or_notify_cancel():
                continue
            try:
                future.set_result(fn(*args, **kwargs))
            except BaseException as exc:  # noqa: BLE001 - пробрасываем в вызывающий
                future.set_exception(exc)

    def close(self) -> None:
        self._queue.put(None)
        if self._thread.is_alive():
            self._thread.join(timeout=5)


class ModelHub:
    """Держит модели и гарантирует, что они работают в одном потоке."""

    def __init__(self):
        self.embedder = ClipEmbedder("auto")
        self.dino = DinoEmbedder("auto")
        self.captioner = Captioner("auto")
        self.detector = PersonDetector("auto")
        self.settings = None
        self.theme_analyzer: ThemeAnalyzer | None = None
        self.scene_namer: SceneNamer | None = None
        self.caption_cache = CaptionCache()
        self._service = _ModelService()

    def configure(self, settings: Settings) -> None:
        self._service.call(self._configure_impl, settings)

    def reset_theme_analyzer(self) -> None:
        """Сбрасывает кэш классификатора (например, после правки действий)."""
        self._service.call(self._reset_theme_impl)

    def _reset_theme_impl(self) -> None:
        self.theme_analyzer = None

    def _configure_impl(self, settings: Settings) -> None:
        self.settings = settings
        if self.theme_analyzer is not None:
            self.theme_analyzer.settings = settings
        if self.embedder.device_pref != settings.device:
            self.embedder = ClipEmbedder(settings.device)
            self.scene_namer = None
            self.theme_analyzer = None
        if self.dino.device_pref != settings.device:
            self.dino = DinoEmbedder(settings.device)
        if self.captioner.device_pref != settings.device:
            self.captioner = Captioner(settings.device)
        if self.detector.device_pref != settings.device:
            self.detector = PersonDetector(settings.device)
            self.theme_analyzer = None

    def embed(
        self,
        photos,
        folder,
        report: Reporter,
        settings=None,
        checkpoint: ScanCheckpoint | None = None,
    ) -> np.ndarray:
        return self._service.call(
            self._embed_impl, photos, folder, report, settings, checkpoint
        )

    def _embed_impl(
        self,
        photos,
        folder,
        report: Reporter,
        settings=None,
        checkpoint: ScanCheckpoint | None = None,
    ) -> np.ndarray:
        from . import video as video_lib

        settings = settings or Settings()
        report.check_cancel()
        report.begin("embed", 5, 50, "Загрузка моделей…")
        self.embedder.describe()
        try:
            use_dino = float(getattr(settings, "weight_dino", 0.35)) > 0.0
        except (TypeError, ValueError):
            use_dino = True
        if not use_dino:
            report.status("DINOv2 отключён (вес 0) — считается только SigLIP/CLIP")

        videos = sum(1 for photo in photos if photo.is_video)
        semantic_dim = int(getattr(self.embedder, "dim", CLIP_DIM))
        model_tag = str(getattr(self.embedder, "cache_tag", "clip"))
        log.info(
            "Эмбеддинги: %s, модель=%s (%s, dim=%d), DINOv2=%s, фото=%d, видео=%d",
            self.embedder.device_name(),
            getattr(self.embedder, "backend", "?"),
            model_tag,
            semantic_dim,
            "да" if use_dino else "нет",
            len(photos) - videos,
            videos,
        )

        tag = f"{model_tag}_{'dino' if use_dino else 'only'}_v2"
        cache = EmbeddingCache(folder, tag)
        fused_dim = semantic_dim + (DINO_DIM if use_dino else 0)
        total_count = len(photos)
        result = np.zeros((total_count, fused_dim), dtype=np.float32)
        todo: list[int] = []

        for index, photo in enumerate(photos):
            photo.semantic_dim = semantic_dim
            cached = cache.get(photo)
            if cached is not None and cached.shape[0] == fused_dim:
                result[index] = cached
                if photo.clip_embedding is None:
                    semantic = cached[:semantic_dim]
                    norm = float(np.linalg.norm(semantic)) or 1.0
                    photo.clip_embedding = (semantic / norm).astype(np.float32)
                if photo.is_video:
                    vectors = video_lib.load_vectors(photo.cache_key, model_tag=model_tag)
                    recognition = video_lib.load_vectors(photo.cache_key, recognition=True, model_tag=model_tag)
                    if (vectors is None or recognition is None or vectors.ndim != 2
                            or recognition.ndim != 2 or recognition.shape[1] != semantic_dim):
                        todo.append(index)
                        continue
                    photo.recognition_vectors = recognition
                    if vectors is not None and vectors.shape[1] == fused_dim:
                        photo.frame_vectors = vectors
                    photo.motion = video_lib.read_meta(photo.cache_key).get(
                        "motion", photo.motion
                    )
            else:
                todo.append(index)

        cached_count = total_count - len(todo)
        if todo:
            report.check_cancel()
            self.embedder.load()
            if use_dino:
                try:
                    self.dino.load()
                except Exception:
                    log.exception("DINOv2 недоступна, используется только смысловая модель")
                    return self._embed_impl(photos, folder, report, replace(settings, weight_dino=0.), checkpoint)
        log.info(
            "Кэш эмбеддингов: %d из %d файлов", cached_count, total_count
        )
        if cached_count:
            report.progress(
                cached_count,
                max(1, total_count),
                f"Кадры и фото: {cached_count} / {total_count} "
                "(уже в кэше, продолжаю)",
            )
        if checkpoint is not None:
            checkpoint.update(
                "embed", cached_count, total_count, cached=cached_count
            )
        started = time.monotonic()
        done_count = cached_count

        def embed_and_commit(prepared_items: list[tuple[int, dict | None]]) -> None:
            images = []
            for _index, data in prepared_items:
                if data:
                    images.extend(data["images"])
            if not images:
                return
            clip_vectors = self.embedder.embed_images(
                images,
                progress=lambda c, t: report.progress(
                    done_count,
                    max(1, total_count),
                    f"Кадры и фото: {done_count} / {total_count} "
                    f"· в партии {c} / {t}",
                ),
                should_cancel=report.should_cancel,
            )
            dino_vectors = None
            if use_dino:
                dino_vectors = self.dino.embed_images(
                    images, should_cancel=report.should_cancel
                )
            cursor = 0
            for index, data in prepared_items:
                if not data:
                    continue
                count = len(data["images"])
                clip = clip_vectors[cursor : cursor + count]
                cursor += count
                photo = photos[index]
                frame_indices = data.get("frame_indices") or list(range(count))
                scene_clip = clip[frame_indices]
                clip_mean = scene_clip.mean(axis=0)
                norm = float(np.linalg.norm(clip_mean)) or 1.0
                clip_mean = (clip_mean / norm).astype(np.float32)
                if use_dino and dino_vectors is not None:
                    dino = dino_vectors[cursor - count : cursor]
                    fused = fuse_embeddings(scene_clip, dino[frame_indices])
                    mean = fused.mean(axis=0)
                    norm = float(np.linalg.norm(mean)) or 1.0
                    mean = (mean / norm).astype(np.float32)
                else:
                    fused = scene_clip
                    mean = clip_mean
                result[index] = mean
                photo.semantic_dim = semantic_dim
                photo.clip_embedding = clip_mean
                if photo.is_video:
                    photo.motion = str(data.get("motion", ""))
                    photo.frame_vectors = fused
                    photo.recognition_vectors = clip
                    video_lib.save_vectors(photo.cache_key, fused, clip, model_tag=model_tag)
                    total_frames = int(data.get("total_frames") or 0)
                    if frame_indices:
                        best = video_lib.best_frame_index(
                            [data["images"][i] for i in frame_indices], fused
                        )
                        full_index = (
                            int(frame_indices[best])
                            if 0 <= best < len(frame_indices)
                            else total_frames // 2
                        )
                        video_lib.write_meta(
                            photo.cache_key,
                            best=full_index,
                            motion=photo.motion,
                        )
                cache.put(photo, mean)
            # Дозапись только новых векторов — быстро даже на больших папках.
            cache.save()

        todo_photos = [i for i in todo if not photos[i].is_video]
        todo_videos = [i for i in todo if photos[i].is_video]

        # Фотографии: загрузка в несколько потоков, инференс — батчами.
        if todo_photos:
            photo_chunk = 32
            photo_workers = max(1, min(8, os.cpu_count() or 4))

            def load_photo(index: int) -> tuple[int, dict | None]:
                try:
                    return index, {"images": [load_rgb(photos[index].path)]}
                except OSError:
                    return index, None

            with ThreadPoolExecutor(
                max_workers=photo_workers, thread_name_prefix="psf-photo"
            ) as pool:
                for base in range(0, len(todo_photos), photo_chunk):
                    report.check_cancel()
                    chunk = todo_photos[base : base + photo_chunk]
                    prepared = list(pool.map(load_photo, chunk))
                    for index, data in prepared:
                        if data is None:
                            log.warning(
                                "Не удалось прочитать %s",
                                photos[index].path.name,
                            )
                    report.check_cancel()
                    embed_and_commit(prepared)
                    done_count += len(chunk)
                    if checkpoint is not None:
                        checkpoint.update(
                            "embed",
                            done_count,
                            total_count,
                            cached=cached_count,
                        )
                    report.progress(
                        done_count,
                        max(1, total_count),
                        f"Кадры и фото: {done_count} / {total_count}",
                    )

        # Видео: ffmpeg-извлечение кадров идёт в нескольких потоках и
        # заготавливается заранее для следующей партии, пока GPU считает
        # эмбеддинги текущей.
        if todo_videos:
            # Количество кадров подбирается для каждого клипа по его длине:
            # 8 кадров до 10 с, далее +1 кадр за каждые 10 с (до 24).
            def video_frame_count(index: int) -> int:
                return video_lib.auto_frame_count(photos[index].duration)

            chunks: list[list[int]] = []
            current_chunk: list[int] = []
            current_frames = 0
            for index in todo_videos:
                estimate = video_frame_count(index)
                if current_chunk and (
                    len(current_chunk) >= 12
                    or current_frames + estimate > 96
                ):
                    chunks.append(current_chunk)
                    current_chunk = []
                    current_frames = 0
                current_chunk.append(index)
                current_frames += estimate
            if current_chunk:
                chunks.append(current_chunk)
            video_workers = max(
                1, min(4, os.cpu_count() or 4, len(todo_videos))
            )

            def prepare_video(index: int) -> tuple[int, dict | None]:
                photo = photos[index]
                try:
                    count = video_frame_count(index)
                    frames = video_lib.load_frames(
                        photo.path, photo.cache_key, count, should_cancel=report.should_cancel
                    )
                    if not frames:
                        return index, None
                    selected = video_lib.select_stable_frames(frames, count)
                    if not selected:
                        return index, None
                    index_map = {id(image): i for i, image in enumerate(frames)}
                    frame_indices = [
                        index_map.get(id(image), len(frames) // 2)
                        for image in selected
                    ]
                    motion = video_lib.read_meta(photo.cache_key).get(
                        "motion"
                    ) or video_lib.motion_label(frames)
                    return index, {
                        "images": frames,
                        "motion": motion,
                        "frame_indices": frame_indices,
                        "total_frames": len(frames),
                    }
                except InterruptedError:
                    raise
                except Exception as exc:  # noqa: BLE001 - пропускаем битый файл
                    log.warning(
                        "Не удалось подготовить видео %s: %s",
                        photo.path.name,
                        exc,
                    )
                    return index, None

            executor = ThreadPoolExecutor(
                max_workers=video_workers, thread_name_prefix="psf-video"
            )

            def submit_chunk(chunk: list[int]):
                return [
                    (index, executor.submit(prepare_video, index))
                    for index in chunk
                ]

            try:
                next_futures = submit_chunk(chunks[0])
                for chunk_index, chunk in enumerate(chunks):
                    report.check_cancel()
                    current_futures = next_futures
                    if chunk_index + 1 < len(chunks):
                        next_futures = submit_chunk(chunks[chunk_index + 1])
                    else:
                        next_futures = []
                    prepared: list[tuple[int, dict | None]] = []
                    for index, future in current_futures:
                        try:
                            _, data = future.result()
                        except InterruptedError:
                            raise
                        except Exception:  # noqa: BLE001
                            log.warning(
                                "Не удалось подготовить видео %s",
                                photos[index].path.name,
                            )
                            data = None
                        prepared.append((index, data))
                    report.check_cancel()
                    embed_and_commit(prepared)
                    done_count += len(chunk)
                    if checkpoint is not None:
                        checkpoint.update(
                            "embed",
                            done_count,
                            total_count,
                            cached=cached_count,
                        )
                    report.progress(
                        done_count,
                        max(1, total_count),
                        f"Кадры и фото: {done_count} / {total_count}",
                    )
            finally:
                executor.shutdown(wait=True, cancel_futures=True)

        report.progress(
            max(1, total_count), max(1, total_count)
        )
        if todo:
            log.info(
                "Эмбеддинги готовы: %.1f c на %d новых файлов (из кэша %d)",
                time.monotonic() - started,
                len(todo),
                cached_count,
            )
        return result

    def analyze_themes(
        self,
        photos,
        report: Reporter,
        checkpoint: ScanCheckpoint | None = None,
    ) -> None:
        self._service.call(self._theme_impl, photos, report, checkpoint)

    def _theme_impl(
        self,
        photos,
        report: Reporter,
        checkpoint: ScanCheckpoint | None = None,
    ) -> None:
        if not photos:
            return
        report.check_cancel()
        self.embedder.describe()
        if self.theme_analyzer is None:
            self.theme_analyzer = ThemeAnalyzer(
                self.embedder, self.detector, settings=self.settings, dino=self.dino
            )

        def theme_progress(current: int, total: int) -> None:
            if checkpoint is not None:
                checkpoint.update("theme", current, total)
            report.progress(
                current, total, f"Стиль, действия и люди: {current} / {total}"
            )

        self.theme_analyzer.analyze(
            photos,
            progress=theme_progress,
            should_cancel=report.should_cancel,
        )
        log.info(
            "Темы определены: %d фото",
            sum(1 for p in photos if p.theme != "unknown"),
        )

    def refresh_text(self, photos, report: Reporter) -> None:
        self._service.call(self._refresh_text_impl, photos, report)

    def _refresh_text_impl(self, photos, report: Reporter) -> None:
        report.check_cancel()
        if not self.settings.split_by_text:
            clear_text_flags(photos)
            return
        if self.theme_analyzer is None:
            self.theme_analyzer = ThemeAnalyzer(self.embedder, self.detector, settings=self.settings, dino=self.dino)
        self.theme_analyzer._ensure_text(photos, report.should_cancel)
        for photo in photos:
            entry = self.theme_analyzer.cache.get(photo) or {}
            photo.has_text = bool(entry.get("has_text", False))
            photo.text_score = float(entry.get("text_score", 0.))
            photo.text_lines = int(entry.get("text_lines", 0))
            photo.text_signature = str(entry.get("text_sig", ""))

    def refine_vlm(self, photos, settings: Settings, report: Reporter) -> bool:
        return self._service.call(self._refine_vlm_impl, photos, settings, report)

    def _refine_vlm_impl(self, photos, settings: Settings, report: Reporter) -> bool:
        report.check_cancel()
        self._configure_impl(settings)
        if self.theme_analyzer is None:
            return False
        analyzer = self.theme_analyzer
        report.begin("vlm", 0, 100, "Фоновое уточнение VLM…")
        changed = analyzer._ensure_vlm(
            photos, report.should_cancel,
            lambda c, t: report.progress(c, t, f"Уточнение VLM: {c} / {t}"),
        )
        report.check_cancel()
        analyzer._apply_cache(photos)
        return bool(changed)

    def prepare_captioner(self, report: Reporter | None = None) -> None:
        self._service.call(self._prepare_captioner_impl, report)
    def _prepare_captioner_impl(self, report: Reporter | None) -> None:
        if self.captioner.loaded:
            return
        if report is not None:
            report.status("Загрузка модели подписей (первый раз ~10 сек)…")
        self.captioner.load()

    def caption(self, image) -> str:
        return self._service.call(self.captioner.caption, image)

    def best_scene(self, embedding: np.ndarray) -> str:
        return self._service.call(self._best_scene_impl, embedding)

    def _best_scene_impl(self, embedding: np.ndarray) -> str:
        if self.scene_namer is None:
            self.scene_namer = SceneNamer(self.embedder)
        self.embedder.describe()
        return self.scene_namer.best_label(embedding)

    def unload(self) -> None:
        try:
            self._service.call(self._unload_impl)
        except Exception:
            log.exception("Не удалось выгрузить модели")

    def _unload_impl(self) -> None:
        import gc

        for wrapper in (self.embedder, self.dino, self.captioner, self.detector):
            wrapper.model = None
            wrapper.processor = None
        self.scene_namer = None
        self.theme_analyzer = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:
            pass

    def close(self) -> None:
        self._service.close()


def _caption_image(photo: Photo):
    """Кадр для подписи: сам файл или типичный кадр видео."""
    if photo.is_video:
        frames = video_lib.load_frames(photo.path, photo.cache_key, 3)
        selected = video_lib.select_stable_frames(frames, 7)
        if selected:
            index = video_lib.best_frame_index(selected, photo.frame_vectors)
            return selected[index]
    return load_rgb(photo.path, 768)


def _frame_vectors(photos: list[Photo]) -> dict[int, np.ndarray]:
    return {
        index: photo.frame_vectors
        for index, photo in enumerate(photos)
        if photo.frame_vectors is not None
    }


def _cluster_with_names(
    photos: list[Photo],
    embeddings: np.ndarray,
    settings: Settings,
    subset: list[int] | None = None,
    should_cancel=None,
):
    """Сначала выделяет сеты по повторяющимся словам в именах файлов,
    затем кластеризует по фону только оставшиеся файлы.

    ``subset`` позволяет кластеризовать только часть файлов (например, без
    дубликатов), но вернуть индексы в исходном списке ``photos``.
    """
    if subset is not None:
        original = [int(index) for index in subset]
        if len(original) != len(photos):
            sub_photos = [photos[index] for index in original]
            sub_embeddings = embeddings[original]
            name_sets, assigned, members, medoids, leftovers = (
                _cluster_with_names(sub_photos, sub_embeddings, settings, should_cancel=should_cancel)
            )
            for photo_set in name_sets:
                photo_set.members = sorted(
                    original[index] for index in photo_set.members
                )
                photo_set.medoid = original[photo_set.medoid]
            return (
                name_sets,
                {original[index] for index in assigned},
                [[original[index] for index in group] for group in members],
                [original[index] for index in medoids],
                [original[index] for index in leftovers],
            )
    if settings.use_name_sets:
        name_sets, assigned = name_sets_for_photos(
            photos,
            embeddings,
            settings.min_set_size,
            settings.min_video_set_size,
        )
    else:
        name_sets, assigned = [], set()
    if not assigned:
        members, medoids, leftovers = find_sets(
            embeddings,
            photos,
            threshold=settings.threshold,
            min_size=settings.min_set_size,
            use_exif=settings.use_exif,
            exif_weight=settings.exif_weight,
            video_threshold=settings.video_threshold
            if settings.use_videos
            else None,
            video_mix_penalty=settings.video_mix_penalty,
            frame_vectors=_frame_vectors(photos),
            should_cancel=should_cancel,
            min_video_size=settings.min_video_set_size,
            similarity_weights={
                "semantic": settings.weight_semantic,
                "dino": settings.weight_dino,
                "color": settings.weight_color,
                "pose": settings.weight_pose,
            },
        )
        return name_sets, assigned, members, medoids, leftovers

    rest = [index for index in range(len(photos)) if index not in assigned]
    if not rest:
        return name_sets, assigned, [], [], []
    rest_index = {original: local for local, original in enumerate(rest)}
    all_frame_vectors = _frame_vectors(photos)
    sub_frame_vectors = {
        rest_index[original]: vector
        for original, vector in all_frame_vectors.items()
        if original in rest_index
    }
    members, medoids, leftovers = find_sets(
        embeddings[rest],
        [photos[index] for index in rest],
        threshold=settings.threshold,
        min_size=settings.min_set_size,
        use_exif=settings.use_exif,
        exif_weight=settings.exif_weight,
        video_threshold=settings.video_threshold if settings.use_videos else None,
        video_mix_penalty=settings.video_mix_penalty,
        frame_vectors=sub_frame_vectors,
        should_cancel=should_cancel,
        min_video_size=settings.min_video_set_size,
        similarity_weights={
            "semantic": settings.weight_semantic,
            "dino": settings.weight_dino,
            "color": settings.weight_color,
            "pose": settings.weight_pose,
        },
    )
    original_members = [[rest[local] for local in cluster] for cluster in members]
    original_medoids = [rest[local] for local in medoids]
    original_leftovers = [rest[local] for local in leftovers]
    return (
        name_sets,
        assigned,
        original_members,
        original_medoids,
        original_leftovers,
    )


def _append_nsfw_suffix(base: str, max_len: int) -> str:
    suffix = "_nsfw"
    room = int(max_len) - len(suffix)
    if room < 1:
        return suffix.strip("_")[:max_len] or "nsfw"
    stem = base[:room].rstrip("_")
    return f"{stem}{suffix}" if stem else suffix.strip("_")[:max_len]


def _assess_quality(
    photos: list[Photo],
    settings: Settings,
    report: Reporter | None = None,
    base: float = 0.0,
    weight: float = 5.0,
) -> None:
    if not bool(getattr(settings, "filter_bad_quality", False)):
        for photo in photos:
            photo.quality_issues = []
        return
    thresholds = QualityThresholds.from_settings(settings)
    if report is not None:
        report.begin("quality", base, weight, "Проверка качества файлов…")

    def _progress(done: int, total: int) -> None:
        if report is not None:
            report.progress(
                done, max(1, total), f"Проверка качества: {done} / {total}"
            )

    assess_photos(
        photos,
        thresholds,
        progress=_progress,
        should_cancel=report.check_cancel if report is not None else None,
    )


def _filter_quality_sets(
    sets: list[PhotoSet],
    leftovers: list[int],
    photos: list[Photo],
    settings: Settings,
    excluded: set[int] | None = None,
) -> tuple[list[PhotoSet], list[int], list[int]]:
    skipped = set(excluded or ())
    bad_all = {
        index
        for index, photo in enumerate(photos)
        if photo.quality_issues and index not in skipped
    }
    if not bad_all:
        return sets, leftovers, []
    result: list[PhotoSet] = []
    new_leftovers = {index for index in leftovers if index not in bad_all}
    for photo_set in sets:
        kept = [index for index in photo_set.members if index not in bad_all]
        if not kept:
            continue
        if len(kept) != len(photo_set.members):
            photo_set.members = kept
            if photo_set.medoid not in kept:
                photo_set.medoid = kept[0]
        has_video = any(photos[index].is_video for index in kept)
        min_size = (
            settings.min_video_set_size if has_video else settings.min_set_size
        )
        if len(kept) < max(2, int(min_size)):
            new_leftovers.update(kept)
            continue
        result.append(photo_set)
    leftover_indices = sorted(
        index for index in new_leftovers if index not in bad_all
    )
    return result, leftover_indices, sorted(bad_all)


def _set_names(
    sets: list[PhotoSet],
    photos: list[Photo],
    settings: Settings,
    hub: ModelHub,
    report: Reporter,
    reserved: set[str],
    forced: dict[str, str] | None = None,
    checkpoint: ScanCheckpoint | None = None,
) -> list[PhotoSet]:
    used = set(reserved)
    total = len(sets)
    forced = forced or {}
    action_catalog = get_action_catalog()

    need_caption = any(
        photo_set.name_hint is None
        and str(photos[photo_set.medoid].path) not in forced
        and not hub.caption_cache.get(photos[photo_set.medoid])
        for photo_set in sets
    )
    if total and need_caption and not hub.captioner.loaded:
        report.check_cancel()
        try:
            hub.prepare_captioner(report)
        except Exception:
            pass

    for position, photo_set in enumerate(sets, 1):
        report.check_cancel()
        medoid = photo_set.medoid
        photo = photos[medoid]
        if photo_set.detail in ("", "unknown"):
            photo_set.detail = getattr(photo, "action_detail", "") or ""
            if photo_set.detail == "unknown":
                photo_set.detail = ""
        if photo_set.detail_label in ("", "—", "unknown"):
            photo_set.detail_label = (
                getattr(photo, "action_detail_label", "") or "—"
            )
        if photo_set.view in ("", "unknown"):
            photo_set.view = getattr(photo, "view", "") or ""
            if photo_set.view == "unknown":
                photo_set.view = ""
        if photo_set.view_label in ("", "—", "unknown"):
            photo_set.view_label = getattr(photo, "view_label", "") or "—"
        if not photo_set.clothing_color:
            color_code = str(getattr(photo, "clothing_color", "") or "")
            if color_code:
                photo_set.clothing_color = color_code
                photo_set.clothing_color_label = (
                    str(getattr(photo, "clothing_color_label", "") or "")
                    or color_code
                )
        if photo_set.clothing_color_label in ("", "—", "unknown"):
            photo_set.clothing_color_label = (
                str(getattr(photo, "clothing_color_label", "") or "") or "—"
            )
        if not photo_set.has_text:
            photo_set.has_text = bool(getattr(photo, "has_text", False))
        report.progress(
            position - 1,
            total,
            f"Названия сетов: {position} / {total}",
        )
        if checkpoint is not None:
            checkpoint.update("caption", position - 1, total)

        forced_name = forced.get(str(photo.path))
        if forced_name:
            photo_set.name = unique_name(
                slugify(forced_name, settings.name_max_len),
                used,
                settings.name_max_len,
            )
            photo_set.auto_name = False
            if checkpoint is not None:
                checkpoint.update("caption", position, total)
            continue

        if photo_set.name_hint:
            caption = ""
            plain_base = slugify(photo_set.name_hint, settings.name_max_len)
        else:
            caption = hub.caption_cache.get(photo)
            if not caption:
                try:
                    caption = hub.caption(_caption_image(photo))
                except Exception:
                    caption = ""
                hub.caption_cache.put(photo, caption)

            keywords = caption_keywords(caption)
            plain_base = build_name(keywords, settings.name_max_len)
            if not plain_base:
                dim = int(
                    getattr(photo, "semantic_dim", 0)
                    or getattr(hub.embedder, "dim", CLIP_DIM)
                )
                clip_embedding = (
                    photo.clip_embedding
                    if photo.clip_embedding is not None
                    else photo.embedding[:dim]
                )
                try:
                    plain_base = slugify(
                        hub.best_scene(clip_embedding), settings.name_max_len
                    )
                except Exception:
                    plain_base = "set"

        name_template = str(getattr(settings, "name_template", "") or "").strip()
        valid_template = ""
        if name_template:
            try:
                valid_template = validate_name_template(name_template)
            except ValueError:
                valid_template = ""
        if valid_template:
            tokens = build_set_tokens(photo_set, photos, base=plain_base)
            base = render_name_template(
                valid_template, tokens, settings.name_max_len
            )
            if not base:
                base = plain_base
        else:
            base = plain_base
            if photo_set.name_hint:
                if not photo_set.clothing_color and not photo_set.has_text:
                    if photo_set.nsfw:
                        base = _append_nsfw_suffix(
                            base, settings.name_max_len
                        )
                else:
                    parts = []
                    if photo_set.clothing_color:
                        parts.append(photo_set.clothing_color)
                    if photo_set.has_text:
                        parts.append("text")
                    if photo_set.nsfw:
                        parts.append("nsfw")
                    suffix = "_".join(parts)
                    combined = f"{base}_{suffix}"
                    if len(combined) <= settings.name_max_len:
                        base = combined
                    else:
                        base = slugify(suffix, settings.name_max_len)
            else:
                suffixes = [
                    part
                    for part in (
                        THEME_SUFFIX.get(photo_set.theme, ""),
                        STYLE_SUFFIX.get(photo_set.style, ""),
                        action_catalog.suffix.get(photo_set.action, ""),
                        photo_set.clothing_color or "",
                        "text" if photo_set.has_text else "",
                        "nsfw" if photo_set.nsfw else "",
                    )
                    if part
                ]
                if settings.use_themes and suffixes:
                    suffix = "_".join(suffixes)
                    combined = f"{base}_{suffix}"
                    if len(combined) <= settings.name_max_len:
                        base = combined
                    else:
                        base = slugify(suffix, settings.name_max_len)

        photo_set.name = unique_name(base, used, settings.name_max_len)
        photo_set.caption = caption
        photo_set.auto_name = True
        # Подписи сохраняем после каждого сета: при отмене уже названные
        # сеты не будут заново прогоняться через BLIP.
        hub.caption_cache.save()
        if checkpoint is not None:
            checkpoint.update("caption", position, total)
        log.debug(
            "Сет %s: %d фото, тема=%s, стиль=%s, действие=%s, nsfw=%s, подпись=%r",
            photo_set.name,
            len(photo_set.members),
            photo_set.theme,
            photo_set.style,
            photo_set.action,
            photo_set.nsfw,
            caption[:120],
        )

    hub.caption_cache.save()
    return sets


def _detect_duplicates(
    photos: list[Photo],
    settings: Settings,
    report: Reporter,
    base: float = 0.0,
    weight: float = 3.0,
) -> tuple[list, list[int], dict[int, dict]]:
    """Ищет дубликаты до раскладки по сетам.

    Возвращает (группы, индексы дубликатов, сведения по каждому дубликату).
    """
    if not bool(getattr(settings, "find_duplicates_first", True)) or not photos:
        return [], [], {}
    max_distance = int(getattr(settings, "duplicate_max_distance", 6))
    report.begin(
        "duplicates",
        base,
        weight,
        "Поиск дубликатов до раскладки по сетам…",
    )

    def progress(done: int, total: int) -> None:
        report.progress(
            done,
            max(1, total),
            f"Отпечатки дубликатов: {done} / {total}",
        )

    groups = find_duplicates_for_photos(
        photos,
        max_distance=max_distance,
        progress=progress,
        status=report.status,
        should_cancel=report.should_cancel,
    )
    duplicates, info = plan_duplicate_photos(groups, photos)
    duplicate_set = set(duplicates)
    for index, photo in enumerate(photos):
        if index in duplicate_set:
            entry = info.get(index, {})
            photo.duplicate_of = str(entry.get("keeper", "") or "")
            photo.duplicate_kind = str(entry.get("kind", "") or "")
            photo.duplicate_distance = int(entry.get("distance", 0) or 0)
        else:
            photo.duplicate_of = ""
            photo.duplicate_kind = ""
            photo.duplicate_distance = 0
    report.progress(1, 1)
    if duplicates:
        log.info(
            "Дубликаты найдены до сетов: групп=%d, скрыто дубликатов=%d "
            "(порог dHash %d бит)",
            len(groups),
            len(duplicates),
            max_distance,
        )
        report.status(
            f"Дубликаты: {len(duplicates)} скрыто в отдельную папку "
            f"(групп: {len(groups)})"
        )
    return groups, duplicates, info


def _full_embeddings(
    photos: list[Photo],
    active_indices: list[int],
    active_embeddings: np.ndarray,
) -> np.ndarray:
    dim = (
        int(active_embeddings.shape[1])
        if active_embeddings.ndim == 2 and active_embeddings.size
        else 0
    )
    embeddings = np.zeros((len(photos), dim), dtype=np.float32)
    if dim and active_indices:
        embeddings[np.asarray(active_indices, dtype=int)] = active_embeddings
    return embeddings


def _refresh_stale_text(photos, settings: Settings, hub: ModelHub, report: Reporter, base=0) -> bool:
    if not settings.split_by_text:
        clear_text_flags(photos)
        return False
    signature = current_text_signature()
    if all(photo.text_signature == signature for photo in photos):
        return False
    report.begin("text", base, 0, "Обновление текста в средней части изображения…")
    report.check_cancel()
    hub.refresh_text(photos, report)
    return True


def analyze(
    folder: Path,
    settings: Settings,
    hub: ModelHub,
    report: Reporter,
    preserved: dict[str, str] | None = None,
) -> Analysis:
    hub.configure(settings)
    started = time.monotonic()
    checkpoint = ScanCheckpoint(folder)
    previous = checkpoint.get()
    if previous:
        log.info(
            "Найден сохранённый прогресс для %s: %s",
            folder,
            describe_checkpoint(previous),
        )

    report.begin("scan", 0, 5, "Чтение папки, EXIF и видео…")
    photos, errors = scan_folder(
        folder, settings.use_videos, settings.video_max_duration,
        should_cancel=report.should_cancel,
    )
    report.progress(1, 1)
    if not photos:
        checkpoint.finish()
        raise RuntimeError(
            "В выбранной папке нет подходящих файлов "
            "(JPG, PNG, WEBP, MP4, MOV, M4V). Для видео нужен "
            "Runtime\\ffmpeg\\ffmpeg.exe. Если файлы уже разложены "
            "по сетам, выберите другую папку."
        )
    if len(photos) > 8000:
        report.status(
            f"Очень много файлов ({len(photos)}): анализ займёт время и память."
        )

    duplicate_groups, duplicates, _duplicate_info = _detect_duplicates(
        photos, settings, report, base=0.0, weight=3.0
    )
    duplicate_set = set(duplicates)
    active_indices = [
        index for index in range(len(photos)) if index not in duplicate_set
    ]
    if not active_indices:
        active_indices = list(range(len(photos)))
    active_photos = [photos[index] for index in active_indices]

    _assess_quality(active_photos, settings, report, base=3.0, weight=2.0)

    embeddings_active = hub.embed(
        active_photos, folder, report, settings, checkpoint=checkpoint
    )
    semantic_dim = int(getattr(hub.embedder, "dim", CLIP_DIM))
    for photo, vector in zip(active_photos, embeddings_active):
        photo.embedding = vector
        photo.semantic_dim = semantic_dim
        if photo.clip_embedding is None:
            semantic = vector[:semantic_dim]
            photo.clip_embedding = semantic / max(
                float(np.linalg.norm(semantic)), 1e-9
            )
    embeddings = _full_embeddings(photos, active_indices, embeddings_active)

    if settings.use_themes:
        report.begin(
            "theme",
            55,
            20,
            "Стиль, действия и люди: 0 / %d" % len(active_photos),
        )
        report.progress(0, max(1, len(active_photos)))
        checkpoint.update("theme", 0, len(active_photos))
        try:
            hub.analyze_themes(active_photos, report, checkpoint=checkpoint)
        except (Cancelled, InterruptedError):
            raise
        except Exception:
            log.exception("Тематический анализ не удался")
        checkpoint.update("theme", len(active_photos), len(active_photos))
        report.progress(max(1, len(active_photos)), max(1, len(active_photos)))

    _refresh_stale_text(active_photos, settings, hub, report, 75 if settings.use_themes else 55)

    report.begin(
        "cluster",
        75 if settings.use_themes else 55,
        5 if settings.use_themes else 25,
        "Поиск сетов по фону…",
    )
    checkpoint.update("cluster", 0, len(active_photos))
    report.progress(0, 1)
    name_sets, name_assigned, members, medoids, leftovers = _cluster_with_names(
        photos, embeddings, settings, subset=active_indices, should_cancel=report.should_cancel
    )
    photo_sets, leftovers = refine_sets(
        members,
        medoids,
        leftovers,
        photos,
        embeddings,
        settings.min_set_size,
        settings.use_themes,
        min_video_size=settings.min_video_set_size,
        split_by_color=bool(
            getattr(settings, "split_by_clothing_color", True)
        ),
    )
    photo_sets = name_sets + photo_sets
    photo_sets, text_leftovers = split_sets_by_text(
        photo_sets,
        photos,
        embeddings,
        settings.min_set_size,
        settings.min_video_set_size,
        bool(getattr(settings, "split_by_text", True)),
    )
    leftovers.extend(text_leftovers)
    photo_sets, leftovers, filtered = _filter_quality_sets(
        photo_sets, leftovers, photos, settings, excluded=duplicate_set
    )
    checkpoint.update("cluster", len(active_photos), len(active_photos))
    report.progress(1, 1)

    reserved: set[str] = set()
    try:
        reserved = {
            p.name.lower()
            for p in folder.iterdir()
            if p.is_dir() and not p.name.startswith(".")
        }
    except OSError:
        pass

    report.begin("caption", 80, 20, "Описание фона и названия сетов…")
    checkpoint.update("caption", 0, len(photo_sets))
    sets = _set_names(
        photo_sets,
        photos,
        settings,
        hub,
        report,
        reserved,
        preserved,
        checkpoint=checkpoint,
    )
    report.progress(1, 1)
    checkpoint.finish()

    log.info(
        "Анализ завершён: %s | файлов=%d, сетов=%d, вне сетов=%d, "
        "дубликатов=%d, по именам=%d, ошибок=%d, %.1f c",
        folder,
        len(photos),
        len(sets),
        len(leftovers),
        len(duplicates),
        len(name_assigned),
        len(errors),
        time.monotonic() - started,
    )
    return Analysis(
        folder=folder,
        photos=photos,
        sets=sets,
        errors=errors,
        leftovers=leftovers,
        filtered=filtered,
        duplicates=duplicates,
        duplicate_groups=duplicate_groups,
        model_tag=(
            f"{getattr(hub.embedder, 'cache_tag', 'clip')};"
            f"{hub.captioner.backend or 'caption'}"
        ),
    )


def recluster(
    analysis: Analysis,
    settings: Settings,
    hub: ModelHub,
    report: Reporter,
    preserved: dict[str, str] | None = None,
    force_themes: bool = False,
) -> Analysis:
    hub.configure(settings)
    started = time.monotonic()
    photos = analysis.photos
    duplicate_set = set(getattr(analysis, "duplicates", []) or [])
    active_indices = [
        index for index in range(len(photos)) if index not in duplicate_set
    ]
    if not active_indices:
        active_indices = list(range(len(photos)))
    active_photos = [photos[index] for index in active_indices]
    base_vector = next(
        (p.embedding for p in active_photos if p.embedding is not None),
        None,
    )
    dim = int(len(base_vector)) if base_vector is not None else 0
    embeddings = np.zeros((len(photos), dim), dtype=np.float32)
    if dim:
        for index in active_indices:
            vector = photos[index].embedding
            if vector is not None and len(vector) == dim:
                embeddings[index] = vector
    _assess_quality(active_photos, settings, report, base=0.0, weight=8.0)

    theme_phase = settings.use_themes and (
        force_themes or any(p.theme == "unknown" for p in active_photos)
    )
    if theme_phase:
        report.begin("theme", 8, 32, "Стиль, действия и люди…")
        report.progress(0, max(1, len(active_photos)))
        try:
            hub.analyze_themes(active_photos, report)
        except (Cancelled, InterruptedError):
            raise
        except Exception:
            log.exception("Тематический анализ при пересчёте не удался")
        report.progress(
            max(1, len(active_photos)), max(1, len(active_photos))
        )

    cluster_base = 40 if theme_phase else 8
    cluster_weight = 20 if theme_phase else 22
    _refresh_stale_text(active_photos, settings, hub, report, cluster_base)
    report.begin("cluster", cluster_base, cluster_weight, "Пересчёт сетов…")
    name_sets, _assigned, members, medoids, leftovers = _cluster_with_names(
        photos, embeddings, settings, subset=active_indices, should_cancel=report.should_cancel
    )
    photo_sets, leftovers = refine_sets(
        members,
        medoids,
        leftovers,
        photos,
        embeddings,
        settings.min_set_size,
        settings.use_themes,
        min_video_size=settings.min_video_set_size,
        split_by_color=bool(
            getattr(settings, "split_by_clothing_color", True)
        ),
    )
    photo_sets = name_sets + photo_sets
    photo_sets, text_leftovers = split_sets_by_text(
        photo_sets,
        photos,
        embeddings,
        settings.min_set_size,
        settings.min_video_set_size,
        bool(getattr(settings, "split_by_text", True)),
    )
    leftovers.extend(text_leftovers)
    photo_sets, leftovers, filtered = _filter_quality_sets(
        photo_sets, leftovers, photos, settings, excluded=duplicate_set
    )
    report.progress(1, 1)

    reserved: set[str] = set()
    try:
        reserved = {
            p.name.lower()
            for p in analysis.folder.iterdir()
            if p.is_dir() and not p.name.startswith(".")
        }
    except OSError:
        pass

    caption_base = cluster_base + cluster_weight
    report.begin(
        "caption", caption_base, 100 - caption_base, "Обновление названий…"
    )
    sets = _set_names(
        photo_sets, analysis.photos, settings, hub, report, reserved,
        preserved,
    )
    report.progress(1, 1)

    log.info(
        "Пересчёт завершён: порог=%.2f, мин.фото=%d, мин.видео=%d | "
        "сетов=%d, вне сетов=%d, дубликатов=%d, %.1f c",
        settings.threshold,
        settings.min_set_size,
        settings.min_video_set_size,
        len(sets),
        len(leftovers),
        len(duplicate_set),
        time.monotonic() - started,
    )
    return Analysis(
        folder=analysis.folder,
        photos=analysis.photos,
        sets=sets,
        errors=analysis.errors,
        leftovers=leftovers,
        filtered=filtered,
        duplicates=sorted(duplicate_set),
        duplicate_groups=list(getattr(analysis, "duplicate_groups", []) or []),
        model_tag=analysis.model_tag,
    )
