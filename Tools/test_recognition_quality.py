from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "App"))

import numpy as np
from PIL import Image
from core.models import Photo
from core.recognition import apply_saved_labels, prefer_vlm
from core.training import TaskHead, TrainingAdapter, _blend_with_embedding, TrainingStore, _read_adapter_file
from core.style import clip_vectors_for_photo, classify_label_vectors
from core.action import ActionClassifier
from core.video import select_stable_frames
from core.theme import ThemeAnalyzer
from core.vlm import build_storyboard
from core.pipeline import ModelHub, Reporter
from core.config import Settings


class QualityTests(unittest.TestCase):
    def test_manual_labels_win_over_any_prediction(self):
        photo = Photo(Path("test.jpg"), "test.jpg", 1., 10, action="walk", nsfw=True)
        record = {"style": "anime", "action": "unknown", "nsfw": False, "view": "front"}
        self.assertTrue(apply_saved_labels(photo, {photo.cache_key: record}))
        self.assertEqual(photo.style, "anime")
        self.assertEqual(photo.action, "unknown")
        self.assertEqual(photo.view, "front")
        self.assertFalse(photo.nsfw)
        self.assertTrue(photo.manual_labels)
        self.assertEqual(photo.nsfw_score, 0.)
        other = copy.copy(photo)
        other.mtime_ns = 2_000_000_000
        self.assertFalse(apply_saved_labels(other, {photo.cache_key: record}))

    def test_vlm_cannot_replace_strong_or_learned_prediction(self):
        self.assertFalse(prefer_vlm("walk", .9, .99))
        self.assertFalse(prefer_vlm("walk", .3, .99, .8))
        self.assertFalse(prefer_vlm("unknown", 0., .5))
        self.assertTrue(prefer_vlm("unknown", 0., .8))

    def test_blank_annotation_does_not_erase_an_unlabelled_field(self):
        photo = Photo(Path("partial.jpg"), "partial.jpg", 1., 10, action="walk", view="front")
        apply_saved_labels(photo, {photo.cache_key: {"style": "live", "action": "", "view": "", "nsfw": False}})
        self.assertEqual(photo.action, "walk")
        self.assertEqual(photo.view, "front")

    def test_manual_labels_are_applied_after_cache_and_vlm(self):
        photo = Photo(Path("known.jpg"), "known.jpg", 1., 10)
        analyzer = object.__new__(ThemeAnalyzer)
        analyzer.settings = Settings(nsfw_threshold_anime=.7)
        analyzer.cache = Mock()
        analyzer.cache.get.return_value = {"style": "live", "style_confidence": .9,
            "action": "walk", "action_confidence": .9, "nsfw_score": .99,
            "vlm_action": "walk", "vlm_confidence": .99, "people": 2}
        labels = {photo.cache_key: {"style": "anime", "action": "unknown", "nsfw": False}}
        with patch("core.recognition.saved_labels", return_value=labels):
            analyzer._apply_cache([photo])
        self.assertTrue(photo.manual_labels)
        self.assertEqual(photo.action, "unknown")
        self.assertEqual(photo.nsfw_threshold, .7)
        self.assertFalse(photo.nsfw)
        self.assertEqual(photo.people_count, 0)

    def test_xclip_gets_only_the_requested_classes(self):
        classifier = object.__new__(ActionClassifier)
        classifier.ensure = Mock()
        classifier._xclip = Mock()
        classifier._xclip.text.embeddings = np.ones((3, 2))
        def subset(photo, embeddings, class_ids, adaptive):
            self.assertEqual(embeddings.shape, (2, 2))
            self.assertEqual(tuple(class_ids), ("a", "b"))
            return np.array([.9, .1])
        classifier._xclip.subset_probs.side_effect = subset
        catalog = SimpleNamespace(ids=("a", "b", "adult"), nsfw={"adult": True})
        photo = Photo(Path("video.mp4"), "video.mp4", 1., 10, kind="video")
        with patch("core.action.get_action_catalog", return_value=catalog):
            probs, branch = classifier.base_probs(photo)
        self.assertEqual(branch, "xclip")
        np.testing.assert_allclose(probs, [.9, .1, 0., 0.])

    def test_scene_detection_runs_even_when_limit_equals_frame_count(self):
        frames = [Image.new("RGB", (32, 32), "black") for _ in range(3)]
        frames += [Image.new("RGB", (32, 32), "white") for _ in range(3)]
        self.assertEqual(len(select_stable_frames(frames, 6)), 3)

    def test_invalid_frames_do_not_become_confident_labels(self):
        label, confidence, _ = classify_label_vectors(np.zeros((2, 2)), np.eye(2), ("a", "b"), 0., 0.)
        self.assertEqual((label, confidence), ("unknown", 0.))
        label, _, _ = classify_label_vectors(np.array([[np.nan, 0.], [1., 0.]]), np.eye(2), ("a", "b"), .5, .1)
        self.assertEqual(label, "a")

    def test_new_adapters_save_neighbors_and_require_both_nsfw_classes(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = TrainingStore(temporary)
            records = [{"key": str(i), "path": str(i), "style": "live", "action": "walk", "nsfw": True} for i in range(2)]
            store._save(records, np.eye(2, dtype=np.float32))
            store.train()
            adapter = _read_adapter_file(store.adapter_path)
            self.assertIsNone(adapter.nsfw)
            self.assertEqual(adapter.action.neighbor_weight, .5)
            np.testing.assert_array_equal(adapter.action.support_labels, [0, 0])

    def test_untrained_classes_remain_available(self):
        head = TaskHead(("live", "cgi"), np.zeros((2, 2), dtype=np.float32), np.zeros(2), np.array([[1., 0.]]))
        adapter = TrainingAdapter("test", 2, style=head)
        base = np.array([.025, .9, .025, .05], dtype=np.float32)
        probs = _blend_with_embedding(adapter, "style", np.array([1., 0.]), base,
                                      ("live", "anime", "cartoon", "cgi"), alpha=.92)
        self.assertEqual(int(np.argmax(probs)), 1)
        self.assertGreater(probs[1], .8)

    def test_nearest_neighbors_can_resolve_linear_tie(self):
        support = np.array([[1., 0.], [0., 1.]], dtype=np.float32)
        head = TaskHead(("a", "b"), np.zeros((2, 2)), np.zeros(2), support,
                        np.array([0, 1]), .5)
        probs = head.predict(np.array([0., 1.]))
        self.assertEqual(int(np.argmax(probs)), 1)
        np.testing.assert_allclose(probs.sum(), 1.)

    def test_old_adapters_are_backward_compatible(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "old.npz"
            np.savez(path, model_tag="test", dim=2, updated=1.,
                     action_classes=np.array(["walk", "unknown"]), action_W=np.zeros((2, 2)),
                     action_b=np.zeros(2), action_support=np.array([[1., 0.]]))
            adapter = _read_adapter_file(path)
            self.assertEqual(adapter.action.neighbor_weight, 0.)
            np.testing.assert_allclose(adapter.action.predict(np.array([1., 0.])), [.5, .5])

    def test_storyboard_contains_start_middle_and_end(self):
        frames = [Image.new("RGB", (64, 64), (i * 20, 0, 0)) for i in range(10)]
        sheet = build_storyboard(frames)
        self.assertEqual(sheet.size, (768, 512))
        self.assertEqual(sheet.getpixel((128, 128)), (0, 0, 0))
        self.assertEqual(sheet.getpixel((640, 384)), (180, 0, 0))

    def test_recognition_vectors_cover_all_video_scenes(self):
        frames = [Image.new("RGB", (32, 32), (i * 30, 0, 0)) for i in range(5)]
        photo = Photo(Path("video.mp4"), "video.mp4", 1., 10, kind="video", duration=20.)
        hub = object.__new__(ModelHub)
        hub.embedder = Mock(dim=2, cache_tag="test", backend="test")
        hub.embedder.embed_images.return_value = np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.], [0., 1.]], dtype=np.float32)
        hub.dino = Mock()
        cache = Mock()
        cache.get.return_value = None
        report = Reporter(lambda _: None, lambda _: None, lambda: False)
        with patch("core.pipeline.EmbeddingCache", return_value=cache), \
             patch("core.video.load_frames", return_value=frames), \
             patch("core.video.select_stable_frames", return_value=frames[:2]), \
             patch("core.video.read_meta", return_value={}), \
             patch("core.video.save_vectors"), patch("core.video.write_meta"):
            result = hub._embed_impl([photo], Path("."), report, Settings(weight_dino=0.))
        self.assertEqual(photo.frame_vectors.shape, (2, 2))
        self.assertEqual(clip_vectors_for_photo(photo).shape, (5, 2))
        np.testing.assert_allclose(result[0], [1., 0.])

    def test_grouped_validation_keeps_folders_separate(self):
        x = np.eye(4, dtype=np.float32)
        store = TrainingStore()
        seen = []
        def train(features, labels, classes):
            seen.append(np.argmax(features, axis=1).tolist())
            return np.zeros((2, 4)), np.zeros(2)
        with patch.object(store, "_train_head", side_effect=train):
            result = store._evaluate_task(x, [(0, "a"), (1, "b"), (2, "a"), (3, "b")],
                                          ["a", "b"], groups=["one", "one", "two", "two"])
        self.assertEqual(result["validation"], "folder_groups")
        self.assertEqual(sorted(seen), [[0, 1], [2, 3]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
