"""Tests for memory, lazy loading, cancellation, duplicate review and rollback."""
from __future__ import annotations

import copy
import os
import sys
import threading
import time
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from test_priorities import PriorityTests
from core.cluster import weighted_distance_matrix, cosine_distance_matrix, adjust_video_distances, apply_exif_boost, compute_medoid
from core.distances import condensed_distances
from core.pipeline import ModelHub, Reporter, _detect_duplicates
from core.action import ActionClassifier
from core.duplicates import DuplicateGroup, DuplicateMatch, plan_duplicate_photos
from core.duplicates import _FileEntry, _group_entries, FrameSample
from core.models import Analysis
from ui.thumbnails import placeholder_pixmap
from ui.tools_dialogs import DuplicateDialog, _start_file_move
from core import move_history
from core.mover import plan_set_moves, move_sets
from core.processes import run_cancellable
from core.scan import scan_folder
from core.config import Settings
import ui.main_window as window_module
from core.manual_edits import ManualEdits
from core.caption import CaptionCache
from core.theme import ThemeAnalyzer


class ImprovementTests(unittest.TestCase):
    setUp = PriorityTests.setUp
    analysis = PriorityTests.analysis

    @classmethod
    def setUpClass(cls):
        PriorityTests.setUpClass()
        cls.app = PriorityTests.app

    def test_block_distances_equal_previous_formula(self):
        rng = np.random.default_rng(19)
        photos = self.photos
        vectors = rng.normal(size=(6, 8)).astype(np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        for i, photo in enumerate(photos):
            photo.clip_embedding = vectors[i, :4]
            photo.clothing_color = "red" if i % 2 else ""
            photo.pose = "front" if i % 3 else "back"
            photo.taken_at = datetime(2020, 1, 1) + timedelta(minutes=i * 7)
            photo.gps = (50 + i * .001, 30) if i % 2 else None
            photo.kind = "video" if i >= 4 else "photo"
        frame_vectors = {4: vectors[[0, 4]], 5: vectors[[2, 5]]}
        for weights in (None, {"semantic": .45, "dino": .35, "color": .12, "pose": .08},
                        {"semantic": 1., "dino": 0., "color": 0., "pose": 0.}):
            if weights:
                reference = weighted_distance_matrix(vectors, photos,
                    weights["semantic"], weights["dino"], weights["color"], weights["pose"])
            else:
                reference = cosine_distance_matrix(vectors)
            reference = adjust_video_distances(reference, vectors, photos, .2, .3, .03, frame_vectors)
            reference = apply_exif_boost(reference, photos, .15)
            for block in (1, 2, 256):
                actual = condensed_distances(vectors, photos, weights, threshold=.2,
                    video_threshold=.3, mixed_penalty=.03, frame_vectors=frame_vectors,
                    exif_weight=.15, block_size=block)
                np.testing.assert_allclose(actual, reference[np.triu_indices(6, 1)], atol=2e-6)
        expected = int(np.argmax((vectors @ vectors.T).sum(axis=1)))
        self.assertEqual(compute_medoid(list(range(6)), vectors), expected)

    def test_cached_embeddings_do_not_load_models(self):
        hub = object.__new__(ModelHub)
        hub.embedder = Mock(dim=4, cache_tag="test", backend="test")
        hub.dino = Mock()
        cached = np.ones(772, dtype=np.float32)
        cache = Mock()
        cache.get.return_value = cached
        report = Reporter(lambda _: None, lambda _: None, lambda: False)
        with patch("core.pipeline.EmbeddingCache", return_value=cache):
            result = hub._embed_impl(self.photos, self.root, report, Settings())
        self.assertEqual(result.shape, (6, 772))
        hub.embedder.load.assert_not_called()
        hub.dino.load.assert_not_called()

    def test_photo_actions_never_load_xclip(self):
        classifier = object.__new__(ActionClassifier)
        classifier._try_xclip = Mock()
        classifier.text = Mock()
        classifier.ensure(use_video=False)
        classifier._try_xclip.assert_not_called()

    def test_caption_cache_uses_full_media_identity(self):
        first = self.photos[0]
        other = copy.copy(first)
        other.path = self.root / "other" / first.rel
        self.assertNotEqual(CaptionCache.key(first), CaptionCache.key(other))

    def test_repeated_vlm_does_not_blend_its_own_previous_score(self):
        analyzer = object.__new__(ThemeAnalyzer)
        analyzer.settings = Settings(vlm_nsfw_low=0., vlm_nsfw_high=1.,
                                     vlm_verify_action=False, vlm_verify_color=False)
        analyzer.embedder = SimpleNamespace(cache_tag="test")
        entry = {"nsfw_score": .5}
        analyzer.cache = Mock()
        analyzer.cache.get.side_effect = lambda photo: dict(entry)
        analyzer.cache.put.side_effect = lambda photo, data: entry.update(data)
        client = Mock(signature="test")
        client.classify_media.return_value = {"nsfw_score": 1., "confidence": 1.}
        with patch("core.theme.get_vlm_client", return_value=client), \
             patch("core.theme.vlm_status", return_value=(True, "ok")):
            analyzer._ensure_vlm(self.photos[:1])
            first = entry["nsfw_score"]
            entry["vlm_sig"] = ""
            analyzer._ensure_vlm(self.photos[:1])
        self.assertEqual(first, .8)
        self.assertEqual(entry["nsfw_score"], first)

    def test_scan_and_distances_cancel(self):
        with self.assertRaises(InterruptedError):
            scan_folder(self.root, should_cancel=lambda: True)
        with self.assertRaises(InterruptedError):
            condensed_distances(np.ones((6, 4), dtype=np.float32), self.photos,
                                should_cancel=lambda: True)

    def test_subprocess_cancellation_reaps_child(self):
        event = threading.Event()
        timer = threading.Timer(.15, event.set)
        timer.start()
        try:
            started = time.monotonic()
            with self.assertRaises(InterruptedError):
                run_cancellable([sys.executable, "-c", "import time; time.sleep(10)"],
                                timeout=20, should_cancel=event.is_set,
                                creationflags=0x08000000 if os.name == "nt" else 0)
            self.assertLess(time.monotonic() - started, 2)
        finally:
            timer.join()

    def test_similar_files_are_not_automatically_hidden(self):
        items = [DuplicateMatch(p.path, p.rel, False, p.size, 24, 24) for p in self.photos[:2]]
        hidden, _ = plan_duplicate_photos([DuplicateGroup("similar", items)], self.photos)
        self.assertEqual(hidden, [])
        hidden, _ = plan_duplicate_photos([DuplicateGroup("exact", items)], self.photos)
        self.assertEqual(len(hidden), 1)

    def test_zero_duplicate_threshold_is_honored(self):
        settings = Settings(duplicate_max_distance=0)
        report = Reporter(lambda _: None, lambda _: None, lambda: False)
        with patch("core.pipeline.find_duplicates_for_photos", return_value=[]) as find:
            _detect_duplicates(self.photos, settings, report)
        self.assertEqual(find.call_args.kwargs["max_distance"], 0)

    def test_one_matching_frame_is_not_a_duplicate_video(self):
        def entry(index, values):
            return _FileEntry(self.photos[index].path, str(index), True, 123, 100, 100,
                              "", [FrameSample(dhash=h) for h in values], duration=10.)
        first = entry(0, [0, 0xFFFFFFFFFFFFFFFF, 0xAAAAAAAAAAAAAAAA, 0x5555555555555555])
        second = entry(1, [0, 0x00000000FFFFFFFF, 0x3333333333333333, 0xCCCCCCCCCCCCCCCC])
        self.assertEqual(_group_entries([first, second]), [])

    def test_only_visible_thumbnails_are_requested(self):
        hub = SimpleNamespace(captioner=SimpleNamespace(error=""))
        with patch.object(window_module, "load_settings", return_value=Settings()), \
             patch.object(window_module, "save_settings"), \
             patch.object(window_module, "ModelHub", return_value=hub):
            window = window_module.MainWindow()
            self.addCleanup(window.deleteLater)
            photos = [copy.copy(self.photos[i % 6]) for i in range(1000)]
            window.analysis = Analysis(self.root, photos, [], leftovers=list(range(1000)))
            with patch.object(window, "_thumb_for", return_value=(placeholder_pixmap(72), ("test", 72, False, 0))) as thumb:
                window._refresh_leftovers()
                self.assertEqual(thumb.call_count, 0)
                window._load_visible_leftovers()
                self.assertGreater(thumb.call_count, 0)
                self.assertLess(thumb.call_count, 200)

    def test_move_plan_and_rollback_survive_restart(self):
        a = self.analysis()
        with patch.object(move_history, "HISTORY_DIR", self.root / "history"), \
             patch("core.mover.MOVE_LOG", self.root / "moves.log"):
            plan = plan_set_moves(a, a.sets)
            report = move_sets(a, a.sets, plan=plan)
            self.assertEqual(report["moved"], 4)
            journal = move_history.latest_move(self.root)
            self.assertEqual(journal, Path(report["journal"]))
            restored = move_history.undo_moves(journal)
            self.assertEqual(restored["restored"], 4)
            self.assertEqual(restored["errors"], [])
            self.assertTrue(all(p.path.exists() for p in self.photos))
            self.assertIsNone(move_history.latest_move(self.root))

    def test_rollback_never_overwrites_new_original(self):
        source = self.photos[0].path
        destination = self.root / "moved.jpg"
        with patch.object(move_history, "HISTORY_DIR", self.root / "history"):
            journal = move_history.MoveJournal(self.root)
            journal.move(source, destination)
            source.write_bytes(b"new original")
            report = move_history.undo_moves(journal.path)
            self.assertEqual(report["restored"], 0)
            self.assertTrue(report["errors"])
            self.assertEqual(source.read_bytes(), b"new original")
            self.assertTrue(destination.exists())

    def test_tool_move_is_asynchronous_and_journaled(self):
        dialog = DuplicateDialog(None, self.root, initial_groups=[])
        self.addCleanup(dialog.deleteLater)
        dialog.show()
        self.app.processEvents()
        with patch.object(move_history, "HISTORY_DIR", self.root / "history"), \
             patch("core.mover.MOVE_LOG", self.root / "moves.log"), \
             patch("ui.tools_dialogs.QMessageBox.information"), \
             patch.object(dialog, "start_scan") as scan:
            _start_file_move(dialog, [self.photos[0].path], self.root / "duplicates")
            deadline = time.monotonic() + 3
            while dialog.worker is not None and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(.01)
            self.assertIsNone(dialog.worker)
            self.assertEqual(dialog.moved_total, 1)
            scan.assert_called_once()
            self.assertIsNotNone(move_history.latest_move(self.root))
        dialog.reject()

    def test_recovery_after_crash_between_move_and_done(self):
        source = self.photos[0].path
        destination = self.root / "moved.jpg"
        stat = source.stat()
        with patch.object(move_history, "HISTORY_DIR", self.root / "history"):
            journal = move_history.MoveJournal(self.root)
            journal.append({"event": "plan", "id": 1, "source": str(source),
                "destination": str(destination), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
            source.rename(destination)
            with journal.path.open("ab") as handle:
                handle.write(b'{"event":"done","id":')
            self.assertEqual(move_history.undo_moves(journal.path)["restored"], 1)
            self.assertTrue(source.exists())
            self.assertIsNone(move_history.latest_move(self.root))

    def test_changed_file_rejected_before_move(self):
        a = self.analysis()
        plan = plan_set_moves(a, a.sets)
        self.photos[0].path.write_bytes(b"changed")
        with patch.object(move_history, "HISTORY_DIR", self.root / "history"), \
             patch("core.mover.MOVE_LOG", self.root / "moves.log"):
            result = move_sets(a, a.sets, plan=plan)
            self.assertEqual(result["moved"], 3)
            self.assertTrue(result["errors"])
            self.assertTrue(self.photos[0].path.exists())

    def test_manual_undo_redo_and_incremental_leftovers(self):
        factory = lambda folder: ManualEdits(folder, self.projects)
        hub = SimpleNamespace(captioner=SimpleNamespace(error=""))
        with patch.object(window_module, "load_settings", return_value=Settings()), \
             patch.object(window_module, "save_settings"), \
             patch.object(window_module, "ModelHub", return_value=hub), \
             patch.object(window_module, "ManualEdits", side_effect=factory):
            window = window_module.MainWindow()
            self.addCleanup(window.deleteLater)
            window._on_done(self.analysis())
            item = window._leftover_items[4]
            window.table.item(0, 1).setText("renamed")
            window._undo_manual()
            self.assertEqual(window.analysis.sets[0].name, "first")
            window._redo_manual()
            self.assertEqual(window.analysis.sets[0].name, "renamed")
            window._refresh_leftovers()
            self.assertIs(window._leftover_items[4], item)
            window._thumb_loader._pool.waitForDone(3000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
