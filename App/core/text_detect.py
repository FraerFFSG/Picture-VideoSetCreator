from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage

from . import video as video_lib

log = logging.getLogger(__name__)

TEXT_CACHE_VERSION = 1
TEXT_MAX_SIDE = 640


@dataclass
class TextDetection:
    has_text: bool = False
    score: float = 0.0
    lines: int = 0
    components: int = 0


def detect_text_image(image: Image.Image) -> TextDetection:
    """Быстрый эвристический детектор текста: компоненты букв и строки."""
    try:
        gray = image.convert("L")
        if max(gray.size) > TEXT_MAX_SIDE:
            ratio = TEXT_MAX_SIDE / float(max(gray.size))
            size = (
                max(16, int(round(gray.size[0] * ratio))),
                max(16, int(round(gray.size[1] * ratio))),
            )
            gray = gray.resize(size, Image.Resampling.BILINEAR)
        arr = np.asarray(gray, dtype=np.float32)
        if arr.shape[0] < 12 or arr.shape[1] < 12:
            return TextDetection()
        height, width = arr.shape
        bg = ndimage.gaussian_filter(arr, sigma=3.0)
        absdiff = np.abs(arr - bg)
        # Контрастные мелкие элементы: буквы, цифры, знаки.
        mask = absdiff > 20.0
        if not bool(mask.any()):
            return TextDetection()
        structure = np.ones((3, 3), dtype=np.uint8)
        labels, count = ndimage.label(mask, structure=structure)
        if count <= 0:
            return TextDetection()
        areas = np.bincount(labels.ravel(), minlength=count + 1)
        slices = ndimage.find_objects(labels)
        components: list[dict] = []
        max_h = max(120, int(height * 0.35))
        max_w = max(260, int(width * 0.75))
        for index, slc in enumerate(slices, 1):
            if slc is None:
                continue
            ys, xs = slc
            h = ys.stop - ys.start
            w = xs.stop - xs.start
            if h < 5 or h > max_h or w < 2 or w > max_w:
                continue
            area = int(areas[index])
            if area < 8:
                continue
            fill = area / float(max(1, w * h))
            if fill < 0.08 or fill > 0.96:
                continue
            ratio = h / float(max(1, w))
            if ratio > 10.0 or ratio < 0.02:
                continue
            word_like = False
            if w >= h * 2.2 and h <= height * 0.24 and fill < 0.93:
                crop = labels[slc] == index
                col = crop.mean(axis=0) if crop.size else np.zeros(1)
                row = crop.mean(axis=1) if crop.size else np.zeros(1)
                col_low = float(np.mean(col < 0.18))
                row_low = float(np.mean(row < 0.18))
                col_std = float(col.std())
                row_std = float(row.std())
                transitions = int(
                    np.sum(np.abs(np.diff((col > 0.22).astype(np.int8))))
                )
                word_like = (
                    col_low >= 0.18
                    and row_low >= 0.08
                    and col_std >= 0.18
                    and row_std >= 0.10
                    and transitions >= 4
                )
            components.append({
                "x": int(xs.start),
                "y": int(ys.start),
                "w": int(w),
                "h": int(h),
                "fill": float(fill),
                "word_like": bool(word_like),
            })
        if len(components) < 3:
            return TextDetection(
                components=len(components)
            )

        parent = list(range(len(components)))

        def find(item: int) -> int:
            while parent[item] != item:
                parent[item] = parent[parent[item]]
                item = parent[item]
            return item

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for i in range(len(components)):
            a = components[i]
            for j in range(i + 1, len(components)):
                b = components[j]
                top = max(a["y"], b["y"])
                bottom = min(a["y"] + a["h"], b["y"] + b["h"])
                overlap = bottom - top
                if overlap <= 0:
                    continue
                min_h = min(a["h"], b["h"])
                max_hh = max(a["h"], b["h"])
                if overlap < 0.42 * min_h:
                    continue
                if max_hh > 2.3 * min_h:
                    continue
                gap = max(a["x"], b["x"]) - min(
                    a["x"] + a["w"], b["x"] + b["w"]
                )
                if gap > 1.8 * max_hh + 3:
                    continue
                union(i, j)

        groups: dict[int, list[dict]] = {}
        for idx, comp in enumerate(components):
            groups.setdefault(find(idx), []).append(comp)

        lines = 0
        score = 0.0
        used_components = 0
        for members in groups.values():
            if len(members) < 2:
                continue
            members.sort(key=lambda c: c["x"])
            heights = [c["h"] for c in members]
            widths = [c["w"] for c in members]
            median_h = float(np.median(heights))
            max_hh = max(heights)
            min_hh = min(heights)
            if max_hh > median_h * 2.2 or min_hh < median_h * 0.35:
                continue
            if median_h > height * 0.22:
                continue
            # Слишком много широких/длинных полос — скорее окна/забор, не текст.
            long_bars = sum(
                1 for c in members
                if c["w"] > c["h"] * 5.5 or (c["h"] > c["w"] * 7.5 and c["w"] <= 3)
            )
            if long_bars > max(1, len(members) // 4):
                continue
            span = (
                members[-1]["x"] + members[-1]["w"] - members[0]["x"]
            )
            total_width = sum(widths)
            if len(members) == 2:
                if span < median_h * 3.0 or total_width < median_h * 1.4:
                    continue
                score += 0.35
                used_components += 2
                continue
            gaps = [
                members[k + 1]["x"]
                - (members[k]["x"] + members[k]["w"])
                for k in range(len(members) - 1)
            ]
            positive_gaps = [gap for gap in gaps if gap > 0]
            if positive_gaps:
                med_gap = float(np.median(positive_gaps))
                if med_gap > median_h * 2.0:
                    continue
            if span < median_h * 2.2 and len(members) < 4:
                continue
            lines += 1
            used_components += len(members)
            score += min(1.0, 0.45 + len(members) / 10.0)
        word_like_count = sum(
            1 for comp in components if comp.get("word_like")
        )
        if word_like_count:
            lines += min(3, word_like_count)
            used_components += word_like_count
            score += min(1.5, 0.8 * word_like_count)
        has_text = lines >= 1
        return TextDetection(
            has_text=has_text,
            score=round(float(min(2.0, score)), 3),
            lines=int(lines),
            components=int(used_components),
        )
    except Exception:
        log.exception("Ошибка эвристического определения текста")
        return TextDetection()


class TextDetector:
    """Определение наличия текста на фото/кадрах видео (эвристика без OCR)."""

    def __init__(self):
        self.signature = f"text-detect-v{TEXT_CACHE_VERSION}"

    def classify(self, photo) -> dict:
        empty = {
            "has_text": False,
            "text_score": 0.0,
            "text_lines": 0,
            "text_components": 0,
        }
        try:
            if getattr(photo, "is_video", False):
                frames = video_lib.load_frames(
                    photo.path, photo.cache_key, 3
                )
                if not frames:
                    return empty
                picks = [frames[len(frames) // 2]]
                if len(frames) >= 3:
                    picks = [frames[0], frames[len(frames) // 2], frames[-1]]
                results = [detect_text_image(frame) for frame in picks]
                hits = sum(1 for item in results if item.has_text)
                best = max(results, key=lambda item: item.score)
                has_text = hits >= max(1, (len(results) + 1) // 2)
                return {
                    "has_text": bool(has_text),
                    "text_score": float(best.score),
                    "text_lines": int(max(item.lines for item in results)),
                    "text_components": int(
                        max(item.components for item in results)
                    ),
                }
            from .embed import load_rgb

            image = load_rgb(photo.path, TEXT_MAX_SIDE)
            result = detect_text_image(image)
            return {
                "has_text": bool(result.has_text),
                "text_score": float(result.score),
                "text_lines": int(result.lines),
                "text_components": int(result.components),
            }
        except Exception:
            log.exception(
                "Не удалось проверить текст на файле %s", photo.path.name
            )
            return empty
