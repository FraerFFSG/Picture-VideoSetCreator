from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "App"))

import core.training as training  # noqa: E402
from core.models import Photo  # noqa: E402

failures: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        failures.append(message)


def make_photo(name: str, vector) -> Photo:
    vec = np.asarray(vector, dtype=np.float32)
    photo = Photo(
        path=Path(name), rel=name, mtime=0.0, size=0,
        clip_embedding=vec / max(float(np.linalg.norm(vec)), 1e-9),
        semantic_dim=int(vec.shape[0]),
    )
    return photo


def test_training_roundtrip_and_apply() -> None:
    dim = 16
    orig_adapter_path = training.ADAPTER_NPZ
    orig_adapter = training._ADAPTER
    orig_stamp = training._ADAPTER_STAMP
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            store = training.TrainingStore(Path(temp_dir))
            live_vec = np.zeros(dim, dtype=np.float32); live_vec[0] = 1.0
            anime_vec = np.zeros(dim, dtype=np.float32); anime_vec[1] = 1.0
            dance_vec = np.zeros(dim, dtype=np.float32); dance_vec[2] = 1.0
            talk_vec = np.zeros(dim, dtype=np.float32); talk_vec[3] = 1.0
            nsfw_vec = np.zeros(dim, dtype=np.float32); nsfw_vec[5] = 1.0
            p1 = make_photo("live1.jpg", live_vec)
            p2 = make_photo("live2.jpg", live_vec + 0.02 * nsfw_vec)
            p3 = make_photo("anime1.jpg", anime_vec)
            p4 = make_photo("nsfw1.jpg", nsfw_vec)
            p5 = make_photo("dance1.jpg", dance_vec)
            p6 = make_photo("talk1.jpg", talk_vec)

            store.upsert(
                p1, live_vec, "live", "dance", False,
                action_detail="casual", view="side",
            )
            store.upsert(
                p2, p2.clip_embedding, "live", "dance", False,
                action_detail="casual", view="front",
            )
            store.upsert(p3, anime_vec, "anime", "unknown", False)
            store.upsert(p4, nsfw_vec, "live", "tits_drop", True,
                         action_detail="nude")
            store.upsert(p5, dance_vec, "live", "dance", False,
                         view="fullbody")
            store.upsert(p6, talk_vec, "live", "talk", False)
            check(store.count() == 6, f"example count: {store.count()}")

            adapter = store.train()
            check(adapter is not None, "adapter trained")
            if adapter is None:
                return
            check(adapter.style is not None, "style head")
            check(adapter.action is not None, "action head")
            check(adapter.nsfw is not None, "nsfw head")
            check(adapter.detail is not None, "detail head")
            check(adapter.view is not None, "view head")
            check(adapter.model_tag == training._current_model_tag(), "model tag")
            check(adapter.dim == dim, "adapter dim")

            # Подменяем глобальный путь адаптера на временный для проверки
            # применения в классификаторах.
            training.ADAPTER_NPZ = store.adapter_path
            training._ADAPTER = None
            training._ADAPTER_STAMP = None
            check(training.get_adapter() is not None, "adapter loaded globally")

            # Фото, похожее на live-пример, но базовая модель ошиблась стилем.
            wrong_style = np.array([0.05, 0.75, 0.15, 0.05], dtype=np.float32)
            blended = training.apply_style_adapter(p1, wrong_style)
            check(blended is not None, "style adapter applied")
            if blended is not None:
                check(
                    int(np.argmax(blended)) == 0,
                    f"style corrected to live: {blended}",
                )

            # Адаптер корректирует ошибки между размеченными классами.
            # Классы, отсутствующие в разметке, остаются за базовой моделью.
            from core.action import get_action_catalog

            catalog = get_action_catalog()
            n = len(catalog.ids)
            base = np.full(n + 1, 0.01 / max(1, n), dtype=np.float32)
            base[catalog.ids.index("talk")] = 0.50
            base[n] = 0.10
            blended_action = training.apply_action_adapter(p5, base)
            check(blended_action is not None, "action adapter applied")
            if blended_action is not None:
                check(
                    int(np.argmax(blended_action)) == catalog.ids.index("dance"),
                    "action corrected to dance",
                )
            unseen = np.zeros(n + 1, dtype=np.float32)
            unseen[catalog.ids.index("walk")] = 1.0
            retained = training.apply_action_adapter(p5, unseen)
            check(retained is not None and np.allclose(retained, unseen),
                  "unlabelled action remains under the base model")

            score = training.apply_nsfw_adapter(p4, 0.05)
            check(score is not None and score > 0.05, f"nsfw score: {score}")
            score_safe = training.apply_nsfw_adapter(p1, 0.9)
            check(
                score_safe is not None and score_safe < 0.9,
                f"nsfw corrected to safe: {score_safe}",
            )
            detail = training.predict_action_detail(p1)
            check(
                detail is not None and detail[0] == "casual",
                f"detail predicted: {detail}",
            )
            view = training.predict_view(p1)
            check(view is not None and view[0] == "side", f"view predicted: {view}")

            # Адаптер переживает перезагрузку с диска.
            reloaded = training._read_adapter_file(store.adapter_path)
            check(reloaded is not None, "adapter reloaded from disk")
            persisted = store.load()
            check(len(persisted[0]) == 6, "examples persisted")
            check(persisted[1].shape == (6, dim), "embeddings persisted")

            # Интеграция с _apply_cache: базовые вероятности в кэше
            # заменяются результатом адаптера.
            from core.theme import ThemeAnalyzer

            class DummyCache:
                def __init__(self, items):
                    self.items = items

                def get(self, photo):
                    return self.items.get(photo.cache_key)

            base_action = np.full(n + 1, 0.01 / max(1, n), dtype=np.float32)
            base_action[catalog.ids.index("talk")] = 0.6
            cache_entry = {
                "style_probs": [0.05, 0.75, 0.15, 0.05],
                "action_probs": [round(float(x), 5) for x in base_action],
                "action_branch": "clip_all",
                "nsfw_score": 0.05,
                "nsfw_sig": "x",
                "people": 1,
                "theme": "solo",
            }
            analyzer = ThemeAnalyzer.__new__(ThemeAnalyzer)
            analyzer.cache = DummyCache({p1.cache_key: cache_entry})
            analyzer._apply_cache([p1])
            check(p1.style == "live", f"_apply_cache style: {p1.style}")
            check(p1.action == "dance", f"_apply_cache action: {p1.action}")
    finally:
        training.ADAPTER_NPZ = orig_adapter_path
        training._ADAPTER = orig_adapter
        training._ADAPTER_STAMP = orig_stamp


def test_facets_catalog() -> None:
    from core.facets import FacetCatalog

    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "facets.json"
        catalog = FacetCatalog(path)
        check(path.exists(), "facets file created")
        check(
            any(item["id"] == "doggy" for item in catalog.details_for("sex")),
            "sex pose defaults",
        )
        check(
            any(
                item["id"] == "nude" and item.get("nsfw")
                for item in catalog.details_for("walk")
            ),
            "walk nude is nsfw",
        )
        catalog.add_detail("sex", "test_pose", "тестовая поза", False)
        catalog.add_view("test_view", "тестовый вид")
        reloaded = FacetCatalog(path)
        check(
            reloaded.detail_label("sex", "test_pose") == "тестовая поза",
            "custom detail persisted",
        )
        check(
            reloaded.view_label("test_view") == "тестовый вид",
            "custom view persisted",
        )
        failed = False
        try:
            reloaded.add_detail("sex", "test_pose", "дубль")
        except ValueError:
            failed = True
        check(failed, "duplicate detail rejected")


def test_active_learning_queue() -> None:
    from core.training import active_learning_score, rank_active_learning

    confident = Photo(path=Path("conf.jpg"), rel="conf.jpg", mtime=1.0, size=10)
    confident.style = "live"
    confident.style_confidence = 0.96
    confident.style_probs = np.array([0.97, 0.01, 0.01, 0.01], dtype=np.float32)
    confident.style_label = "живое"
    confident.nsfw_score = 0.98
    confident.nsfw = True

    uncertain = Photo(path=Path("unc.jpg"), rel="unc.jpg", mtime=2.0, size=10)
    uncertain.style = "unknown"
    uncertain.style_confidence = 0.25
    uncertain.style_probs = np.full(4, 0.25, dtype=np.float32)
    uncertain.nsfw_score = 0.5

    video = Photo(
        path=Path("vid.mp4"), rel="vid.mp4", mtime=3.0, size=10, kind="video"
    )
    video.style = "anime"
    video.style_confidence = 0.95
    video.style_probs = np.array([0.01, 0.96, 0.02, 0.01], dtype=np.float32)
    video.action = "unknown"
    video.action_confidence = 0.2
    video.action_probs = np.full(5, 0.2, dtype=np.float32)
    video.nsfw_score = 0.9

    score_conf = active_learning_score(confident)
    score_unc = active_learning_score(uncertain)
    score_video = active_learning_score(video)
    check(score_conf.score < 0.2, f"confident low score: {score_conf}")
    check(score_unc.score > 0.7, f"uncertain high score: {score_unc}")
    check(score_unc.action == 0.0, "photos without action signal don't use it")
    check(score_video.action > 0.8, f"video action uncertainty: {score_video}")

    ranked = rank_active_learning(
        [confident, uncertain, video],
        labelled_keys={confident.cache_key, uncertain.cache_key},
    )
    check(ranked[0][0] == 2, f"unlabelled video first: {[i for i, _ in ranked]}")
    check(ranked[1][0] == 1, "labelled uncertain before labelled confident")
    check(ranked[2][0] == 0, "confident last")
    check(ranked[0][1].labelled is False, "queue marks unlabelled")


def test_training_history() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        store = training.TrainingStore(Path(temp_dir))
        p1 = make_photo("h1.jpg", [1.0, 0.0, 0.0, 0.0])
        p2 = make_photo("h2.jpg", [0.0, 1.0, 0.0, 0.0])
        v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        v2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

        store.upsert(p1, v1, "live", "dance", False, action_detail="casual")
        entries = store.history()
        check(len(entries) == 1, f"history after first save: {len(entries)}")
        check(entries[0]["action"] == "save", "first history action save")
        check(entries[0]["before"] == 0 and entries[0]["after"] > 0, "states")
        check(entries[0]["new_labels"].get("style") != "—", "friendly labels")
        check(p1.cache_key in store.example_keys(), "example keys")

        store.upsert(p2, v2, "anime", "walk", False)
        store.upsert(p1, v1, "anime", "walk", True, action_detail="nude")
        entries = store.history()
        check(len(entries) == 3, "three history entries")
        update_entry = entries[-1]
        check(update_entry["action"] == "update", "update action recorded")
        old = update_entry["old_labels"]
        new = update_entry["new_labels"]
        check(old.get("style") != new.get("style"), "old/new style recorded")
        check(new.get("nsfw") == "да", "nsfw label recorded")
        check("стиль" in update_entry["description"], "diff description")

        store.train()
        check(store.adapter_path.exists(), "adapter trained before revert")

        # Откат к состоянию до изменения p1: p1 снова live/dance, p2 на месте.
        store.revert_to_before(update_entry["id"])
        records, _ = store.load()
        check(len(records) == 2, f"records after revert: {len(records)}")
        p1_record = next(r for r in records if r["key"] == p1.cache_key)
        check(p1_record["style"] == "live", "style reverted")
        check(p1_record["action"] == "dance", "action reverted")
        check(p1_record["nsfw"] is False, "nsfw reverted")
        entries = store.history()
        check(entries[-1]["action"] == "revert", "revert entry appended")
        check(
            store.adapter_path.exists(),
            "adapter retrained after revert",
        )

        # Отмена отката возвращает изменённые метки.
        store.undo_last()
        records, _ = store.load()
        p1_record = next(r for r in records if r["key"] == p1.cache_key)
        check(p1_record["style"] == "anime", "undo revert restores style")
        check(p1_record["nsfw"] is True, "undo revert restores nsfw")

        # Откат к состоянию до самого первого сохранения — примеров нет,
        # адаптер и embeddings удаляются.
        first_entry = store.history()[0]
        store.revert_to_before(first_entry["id"])
        records, embeddings = store.load()
        check(len(records) == 0, "empty records after full revert")
        check(embeddings.size == 0, "empty embeddings after full revert")
        check(not store.adapter_path.exists(), "adapter removed when no examples")
        check(not store.embeddings_path.exists(), "embeddings file removed")

        reloaded = training.TrainingStore(Path(temp_dir))
        check(len(reloaded.history()) >= 6, "history persists on disk")
        missing = False
        try:
            reloaded.revert_to_before(99999)
        except ValueError:
            missing = True
        check(missing, "unknown history entry rejected")


def test_history_migration_baseline() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        store = training.TrainingStore(Path(temp_dir))
        old = make_photo("old.jpg", [1.0, 0.0, 0.0, 0.0])
        record = {
            "key": old.cache_key,
            "path": str(old.path),
            "rel": old.rel,
            "style": "live",
            "action": "dance",
            "action_detail": "",
            "view": "",
            "nsfw": False,
            "updated": 1.0,
        }
        store._save([record], np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32))
        new = make_photo("new.jpg", [0.0, 1.0, 0.0, 0.0])
        store.upsert(
            new, [0.0, 1.0, 0.0, 0.0], "anime", "walk", False
        )
        entries = store.history()
        check(len(entries) == 1, "migration history entry")
        check(entries[0]["before"] > 0, "baseline snapshot created")
        store.revert_to_before(entries[0]["id"])
        records, _ = store.load()
        check(
            len(records) == 1 and records[0]["key"] == old.cache_key,
            "baseline restore keeps old example",
        )


def test_training_evaluate_and_impact() -> None:
    orig_adapter_path = training.ADAPTER_NPZ
    orig_adapter = training._ADAPTER
    orig_stamp = training._ADAPTER_STAMP
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            store = training.TrainingStore(Path(temp_dir) / "training")
            for i in range(12):
                vec = np.zeros(8, dtype=np.float32)
                vec[0 if i < 6 else 1] = 1.0
                vec[2 + (i % 3)] = 0.15
                vec = vec / float(np.linalg.norm(vec))
                photo = make_photo(f"ex{i}.jpg", vec)
                store.upsert(
                    photo,
                    vec,
                    "live" if i < 6 else "anime",
                    "dance" if i < 6 else "walk",
                    i < 6,
                    action_detail="casual" if i < 6 else None,
                    view="side" if i % 2 == 0 else "front",
                )
            store.train()
            report = store.evaluate(folds=3)
            check(report["examples"] == 12, "evaluate examples")
            check(
                report["heads"]["nsfw"]["roc_auc"] is not None,
                "nsfw roc auc computed",
            )
            check(
                (report["heads"]["style"]["accuracy"] or 0) >= 0.8,
                f"style cv accuracy: {report['heads']['style']}",
            )
            check(bool(report["warnings"]), "warnings present for small set")

            training.ADAPTER_NPZ = store.adapter_path
            training._ADAPTER = None
            training._ADAPTER_STAMP = None
            training.reload_adapter()
            vec = np.zeros(8, dtype=np.float32)
            vec[0] = 1.0
            vec[2] = 0.15
            vec = vec / float(np.linalg.norm(vec))
            from core.action import get_action_catalog
            from core.training import preview_training_impact

            photo = Photo(
                path=Path("cur.jpg"),
                rel="cur.jpg",
                mtime=50.0,
                size=10,
                clip_embedding=vec,
                semantic_dim=8,
                style="anime",
                style_label="аниме",
                style_base_probs=np.array(
                    [0.05, 0.8, 0.1, 0.05], dtype=np.float32
                ),
                action="walk",
                action_label="ходьба",
                action_branch="clip_all",
                nsfw=False,
                nsfw_score=0.1,
                nsfw_base_score=0.1,
            )
            probs = np.zeros(len(get_action_catalog().ids) + 1, dtype=np.float32)
            probs[0] = 0.1
            probs[1] = 0.7
            photo.action_base_probs = probs
            impact = preview_training_impact([photo])
            check(impact.affected == 1, f"impact affected: {impact.affected}")
            check(
                impact.head_applied.get("style") == 1,
                f"style applied: {impact.head_applied}",
            )
            check(
                impact.head_changed.get("style", 0) >= 1,
                f"style changed: {impact.head_changed}",
            )
            fields = {change["field"] for change in impact.changes}
            check("Стиль" in fields, f"style change listed: {fields}")
    finally:
        training.ADAPTER_NPZ = orig_adapter_path
        training._ADAPTER = orig_adapter
        training._ADAPTER_STAMP = orig_stamp


def main() -> int:
    test_training_roundtrip_and_apply()
    test_facets_catalog()
    test_active_learning_queue()
    test_training_history()
    test_history_migration_baseline()
    test_training_evaluate_and_impact()
    if failures:
        print("FAILED:")
        for failure in failures:
            print("  -", failure)
        return 1
    print("OK: training tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
