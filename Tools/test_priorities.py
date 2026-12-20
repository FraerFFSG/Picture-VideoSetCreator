"""Regression tests without loading neural models or changing user settings."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "App"))

import numpy as np
from PIL import Image
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt

from core.config import Settings
from core.file_identity import stat_key
from core.manual_edits import ManualEdits, layout
from core.models import Analysis, Photo, PhotoSet
from core.training import TrainingStore
from core.vlm import VlmClient
from core.theme import ThemeAnalyzer
from ui.thumbnails import AsyncThumbnailLoader
from ui.workers import RefineWorker
from unittest.mock import Mock
import ui.main_window as window_module


class PriorityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.projects = self.root / "projects"
        self.photos = []
        for i in range(6):
            path = self.root / f"{i}.jpg"
            Image.new("RGB", (24, 24), (i * 30, 0, 0)).save(path)
            stat = path.stat()
            self.photos.append(Photo(path, path.name, stat.st_mtime, stat.st_size,
                                     mtime_ns=stat.st_mtime_ns))

    def analysis(self):
        return Analysis(self.root, copy.deepcopy(self.photos),
                        [PhotoSet([0, 1], "first", medoid=0),
                         PhotoSet([2, 3], "second", medoid=2)], leftovers=[4, 5])

    def test_identity_paths_and_nanoseconds(self):
        a = self.photos[0]
        b = copy.copy(a)
        b.path = self.root / "other" / a.path.name
        self.assertNotEqual(a.cache_key, b.cache_key)
        b.path = a.path
        b.mtime_ns += 1
        self.assertNotEqual(a.cache_key, b.cache_key)
        self.assertEqual(a.cache_key, stat_key(a.path))

    def test_thumbnail_replacement(self):
        path = self.photos[0].path
        before = AsyncThumbnailLoader.key(path, 64)
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 100_000))
        self.assertNotEqual(before, AsyncThumbnailLoader.key(path, 64))

    def test_restore_manual_membership_and_leftovers(self):
        a = self.analysis()
        before = layout(a)
        a.sets[0].name = "custom"
        a.sets[0].auto_name = False
        a.sets[0].members = [0, 4]
        a.leftovers = [1, 5]
        store = ManualEdits(self.root, self.projects)
        store.capture(before, a)
        fresh = self.analysis()
        # Different automatic grouping after a new scan.
        fresh.sets = [PhotoSet([0, 1, 2, 3, 4, 5], "automatic", medoid=0)]
        fresh.leftovers = []
        ManualEdits(self.root, self.projects).apply(fresh)
        self.assertEqual(fresh.sets[0].name, "custom")
        self.assertEqual(fresh.sets[0].members, [0, 4])
        self.assertIn(1, fresh.leftovers)
        self.assertEqual(fresh.sets[1].members, [2, 3, 5])
        all_members = [i for g in fresh.sets for i in g.members] + fresh.leftovers
        self.assertEqual(sorted(all_members), list(range(6)))

    def test_merge_and_second_edit_survive_restart(self):
        a = self.analysis()
        before = layout(a)
        a.sets[0].members += a.sets.pop().members
        store = ManualEdits(self.root, self.projects)
        store.capture(before, a)
        before = layout(a)
        a.sets[0].name = "merged"
        store.capture(before, a)
        fresh = self.analysis()
        ManualEdits(self.root, self.projects).apply(fresh)
        self.assertEqual([(g.name, g.members) for g in fresh.sets], [("merged", [0, 1, 2, 3])])

    def test_changed_and_missing_files_not_reattached(self):
        a = self.analysis()
        before = layout(a)
        a.sets[0].name = "saved"
        store = ManualEdits(self.root, self.projects)
        store.capture(before, a)
        fresh = self.analysis()
        fresh.photos[0].mtime_ns += 1
        fresh.photos[1].path.unlink()
        store.apply(fresh)
        self.assertNotIn("saved", [g.name for g in fresh.sets])
        self.assertTrue(all(1 not in g.members for g in fresh.sets))

    def test_corrupt_project_ignored(self):
        store = ManualEdits(self.root, self.projects)
        store.path.parent.mkdir()
        store.path.write_text("[]", encoding="utf-8")
        with self.assertLogs("core.manual_edits", level="ERROR"):
            restored = ManualEdits(self.root, self.projects)
        self.assertEqual(restored.data["groups"], [])

    def test_legacy_training_keys_preserved(self):
        photo = self.photos[0]
        store = TrainingStore(self.root / "training")
        store.examples_path.parent.mkdir(parents=True, exist_ok=True)
        old = hashlib.sha1(f"{photo.rel}|{photo.mtime:.0f}|{photo.size}".encode()).hexdigest()
        store.examples_path.write_text(json.dumps({"examples": [{"key": old, "path": str(photo.path), "rel": photo.rel}]}), encoding="utf-8")
        np.savez(store.embeddings_path, emb=np.ones((1, 3), dtype=np.float32))
        records, vectors = store.load()
        self.assertEqual(records[0]["key"], photo.cache_key)
        self.assertEqual(vectors.shape, (1, 3))
        self.assertIn(old, store.examples_path.read_text(encoding="utf-8"))

    def test_http_cancellation_does_not_wait_for_response(self):
        client = object.__new__(VlmClient)
        client.process = None
        cancel = threading.Event()
        release = threading.Event()

        def blocked(*args, **kwargs):
            release.wait(3)
            raise OSError("cancelled connection")

        timer = threading.Timer(0.15, cancel.set)
        timer.start()
        try:
            with patch("core.vlm.urllib.request.urlopen", blocked):
                started = time.monotonic()
                with self.assertRaises(InterruptedError):
                    client._read_response(None, cancel.is_set)
                self.assertLess(time.monotonic() - started, 1)
        finally:
            release.set()
            timer.join()

    def test_refinement_owns_snapshot(self):
        a = self.analysis()
        a.photos[0].embedding = np.ones(1024, dtype=np.float32)
        def refine(photos, settings, report):
            photos[0].action = "walk"
            return True
        worker = RefineWorker(a, Settings(), SimpleNamespace(refine_vlm=refine))
        results = []
        worker.done.connect(results.append)
        with patch("ui.workers.recluster", side_effect=lambda a, *args: a):
            worker.run()
        self.assertEqual(a.photos[0].action, "unknown")
        self.assertEqual(results[0].photos[0].action, "walk")
        self.assertTrue(np.shares_memory(a.photos[0].embedding, worker.analysis.photos[0].embedding))
        self.assertFalse(worker.analysis.photos[0].embedding.flags.writeable)

    def test_foreground_theme_analysis_never_calls_vlm(self):
        analyzer = object.__new__(ThemeAnalyzer)
        analyzer.embedder = SimpleNamespace(cache_tag="test")
        analyzer.detector = SimpleNamespace(device=None)
        for name in ("text", "style", "action"):
            setattr(analyzer, name, Mock())
        analyzer.cache = Mock()
        analyzer.cache.get.return_value = {"style": "anime"}
        for name in ("_ensure_nsfw", "_ensure_style", "_ensure_clothing", "_ensure_text", "_ensure_vlm", "_apply_cache"):
            setattr(analyzer, name, Mock())
        analyzer.analyze(self.photos)
        analyzer._ensure_vlm.assert_not_called()
        analyzer._apply_cache.assert_called_once()

    def test_background_thread_keeps_ui_editable(self):
        entered, release = threading.Event(), threading.Event()

        def refine(photos, settings, report):
            entered.set()
            release.wait(3)
            return True

        hub = SimpleNamespace(captioner=SimpleNamespace(error=""), refine_vlm=refine)
        factory = lambda folder: ManualEdits(folder, self.projects)
        with patch.object(window_module, "load_settings", return_value=Settings()), \
             patch.object(window_module, "save_settings"), \
             patch.object(window_module, "ModelHub", return_value=hub), \
             patch.object(window_module, "ManualEdits", side_effect=factory), \
             patch.object(window_module, "vlm_status", return_value=(True, "ok")), \
             patch("ui.workers.recluster", side_effect=lambda a, *args: a):
            window = window_module.MainWindow()
            self.addCleanup(window.deleteLater)
            window._on_done(self.analysis())
            window._on_worker_finished()
            deadline = time.monotonic() + 2
            while not entered.is_set() and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.01)
            try:
                self.assertTrue(entered.is_set())
                self.assertFalse(window._is_busy())
                self.assertTrue(window.table.isEnabled())
                window.table.item(0, 1).setText("during_vlm")
                self.assertEqual(window.analysis.sets[0].name, "during_vlm")
            finally:
                release.set()
                if window._refine_worker is not None:
                    window._refine_worker.wait(3000)
                self.app.processEvents()
                window._thumb_loader._pool.waitForDone(3000)
            self.assertEqual(window.analysis.sets[0].name, "during_vlm")

    def test_ui_latest_edits_win_and_stale_result_ignored(self):
        factory = lambda folder: ManualEdits(folder, self.projects)
        hub = SimpleNamespace(captioner=SimpleNamespace(error=""))
        with patch.object(window_module, "load_settings", return_value=Settings()), \
             patch.object(window_module, "save_settings"), \
             patch.object(window_module, "ModelHub", return_value=hub), \
             patch.object(window_module, "ManualEdits", side_effect=factory):
            window = window_module.MainWindow()
            self.addCleanup(window.deleteLater)
            a = self.analysis()
            window._on_done(a)
            snapshot = self.analysis()
            a.sets[0].name = "while_running"
            window._save_manual_edits()
            window.table.item(1, 0).setCheckState(Qt.CheckState.Unchecked)
            generation = window._refine_generation
            window._on_refinement_done(snapshot, generation)
            self.assertEqual(window.analysis.sets[0].name, "while_running")
            self.assertEqual(window.table.item(1, 0).checkState(), Qt.CheckState.Unchecked)
            accepted = window.analysis
            window._stop_refinement()
            window._on_refinement_done(self.analysis(), generation)
            self.assertIs(window.analysis, accepted)
            window._thumb_loader._pool.waitForDone(3000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
