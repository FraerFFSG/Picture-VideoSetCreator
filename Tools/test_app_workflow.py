"""Workflow regressions without neural models or changes to user settings."""
from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "App"))

from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QTableWidgetSelectionRange

import core.config as config
import ui.main_window as window_module
import ui.thumbnails as thumbs
from core.config import Settings
from core.models import Analysis, Photo, PhotoSet
from core.file_identity import media_key
from ui.lightbox import LightboxDialog


class SettingsRecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "settings.json"
        for p in (patch.object(config, "SETTINGS_PATH", self.path),
                  patch.object(config, "ensure_dirs")):
            p.start()
            self.addCleanup(p.stop)

    def write(self, data):
        self.path.write_text(json.dumps(data), encoding="utf-8-sig")

    def test_bad_fields_do_not_discard_valid_settings(self):
        self.write({"min_set_size": None, "threshold": "bad", "exif_weight": "0.25",
                    "use_videos": "false", "split_by_text": False, "min_video_set_size": "4",
                    "vlm_gpu_layers": float("inf"), "path_template": [], "device": "bad"})
        s = config.load_settings()
        self.assertEqual(s.min_set_size, Settings().min_set_size)
        self.assertEqual(s.threshold, Settings().threshold)
        self.assertEqual(s.exif_weight, .25)
        self.assertEqual(s.min_video_set_size, 4)
        self.assertFalse(s.use_videos)
        self.assertFalse(s.split_by_text)
        self.assertEqual(s.vlm_gpu_layers, Settings().vlm_gpu_layers)
        self.assertEqual(s.path_template, "{name}")
        self.assertEqual(s.device, "auto")

    def test_broken_json_and_wrong_root_recover_from_backup(self):
        backup = self.path.with_suffix(".json.bak")
        backup.write_text(json.dumps({"min_set_size": 11}), encoding="utf-8")
        for raw in ('{"broken":', '[]', 'null'):
            self.path.write_text(raw, encoding="utf-8")
            self.assertEqual(config.load_settings().min_set_size, 11)

    def test_save_preserves_previous_valid_settings(self):
        config.save_settings(Settings(threshold=.24))
        config.save_settings(Settings(threshold=.31))
        self.path.write_text("broken", encoding="utf-8")
        self.assertEqual(config.load_settings().threshold, .24)
        config.save_settings(Settings(threshold=.28))
        self.assertEqual(json.loads(self.path.with_suffix(".json.bak").read_text())["threshold"], .24)
        self.assertEqual(config.load_settings().threshold, .28)

    def test_failed_write_leaves_original_and_no_temporary_files(self):
        config.save_settings(Settings(threshold=.24))
        before = self.path.read_bytes()
        with patch.object(Path, "replace", side_effect=OSError("replace failed")):
            with self.assertRaises(OSError):
                config.save_settings(Settings(threshold=.31))
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(list(self.path.parent.glob("*.tmp")), [])

    def test_old_minimum_migration_still_works(self):
        self.write({"min_set_size": "9"})
        s = config.load_settings()
        self.assertEqual(s.min_set_size, config.DEFAULT_MIN_SET)
        self.assertEqual(s.min_video_set_size, config.DEFAULT_MIN_VIDEO_SET)


class GuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.photos = []
        for i in range(8):
            path = self.root / f"{i}.jpg"
            Image.new("RGB", (24, 12), (i * 25, 50, 30)).save(path)
            stat = path.stat()
            self.photos.append(Photo(path, path.name, stat.st_mtime, stat.st_size, mtime_ns=stat.st_mtime_ns))
        self.windows = []
        self._patches = ExitStack()
        self.addCleanup(self._patches.close)
        self.addCleanup(self.close_windows)

    def close_windows(self):
        for window in reversed(self.windows):
            window._thumb_loader.clear_pending()
            window._thumb_loader._pool.waitForDone(3000)
            window.close()
            window.training_page._image_loader._pool.waitForDone(3000)
            window.deleteLater()
        self.app.processEvents()

    def window(self, settings=None):
        for p in (patch.object(window_module, "load_settings", return_value=settings or Settings()),
                  patch.object(window_module, "save_settings"),
                  patch.object(window_module, "close_vlm"),
                  patch.object(window_module, "ModelHub", return_value=SimpleNamespace(captioner=SimpleNamespace(error="")))):
            self._patches.enter_context(p)
        window = window_module.MainWindow()
        self.windows.append(window)
        window.analysis = Analysis(self.root, copy.deepcopy(self.photos),
                                  [PhotoSet([0, 1, 2], "first", medoid=0),
                                   PhotoSet([3, 4, 5], "second", medoid=3)], leftovers=[6, 7])
        window._fill_table()
        return window

    def test_unchecked_set_stays_unchecked_after_manual_assignment_and_merge(self):
        w = self.window()
        w.table.item(0, 0).setCheckState(Qt.CheckState.Unchecked)
        w.table.selectRow(1)
        item = w.leftovers_list.item(0)
        w.leftovers_list.setCurrentItem(item)
        item.setSelected(True)
        w._assign_leftovers()
        self.assertIn(6, w.analysis.sets[1].members)
        self.assertEqual(w.table.item(0, 0).checkState(), Qt.CheckState.Unchecked)
        self.assertEqual(w.table.item(1, 0).checkState(), Qt.CheckState.Checked)
        w.table.setRangeSelected(QTableWidgetSelectionRange(0, 0, 1, 4), True)
        w._merge_selected_sets()
        self.assertEqual(len(w.analysis.sets), 1)
        self.assertEqual(w.table.item(0, 0).checkState(), Qt.CheckState.Unchecked)
        self.assertEqual(w._checked_sets(), [])

    def test_focus_and_checks_follow_files_when_groups_are_reordered(self):
        w = self.window()
        w.table.item(0, 0).setCheckState(Qt.CheckState.Unchecked)
        w.table.selectRow(1)
        w.analysis = copy.deepcopy(w.analysis)
        w.analysis.sets.reverse()
        w._fill_table()
        self.assertEqual(w._row_set(w.table.currentRow()).name, "second")
        self.assertEqual(w.table.item(1, 0).checkState(), Qt.CheckState.Unchecked)
        self.assertEqual(w.table.item(0, 0).checkState(), Qt.CheckState.Checked)

    def test_other_folder_does_not_inherit_exclusions(self):
        w = self.window()
        w.table.item(0, 0).setCheckState(Qt.CheckState.Unchecked)
        w.analysis.folder = self.root / "another"
        w._fill_table()
        self.assertEqual(w.table.item(0, 0).checkState(), Qt.CheckState.Checked)

    def test_cached_media_identity_reuses_resolution_and_invalidates_changed_metadata(self):
        photo = copy.deepcopy(self.photos[0])
        with patch("core.models.media_key", wraps=media_key) as identify:
            first = photo.cache_key
            self.assertEqual(photo.cache_key, first)
            self.assertEqual(identify.call_count, 1)
            photo.mtime_ns += 1
            self.assertNotEqual(photo.cache_key, first)
            photo.size += 1
            before = photo.cache_key
            photo.path = self.photos[1].path
            self.assertNotEqual(photo.cache_key, before)
            self.assertEqual(identify.call_count, 4)

    def test_header_checkbox_only_changes_visible_rows(self):
        w = self.window()
        w.filter_edit.setText("first")
        w._apply_table_filters()
        self.assertTrue(w.table.isRowHidden(1))
        w._on_table_header_clicked(0)
        self.assertEqual(w.table.item(0, 0).checkState(), Qt.CheckState.Unchecked)
        self.assertEqual(w.table.item(1, 0).checkState(), Qt.CheckState.Checked)
        w._on_table_header_clicked(0)
        self.assertEqual(w.table.item(0, 0).checkState(), Qt.CheckState.Checked)

    def test_search_coalesces_fast_typing(self):
        w = self.window()
        calls = []
        w._filter_timer.timeout.connect(lambda: calls.append(1))
        for text in ("s", "se", "second"):
            w.filter_edit.setText(text)
        self.assertEqual(calls, [])
        QTest.qWait(200)
        self.assertEqual(calls, [1])
        self.assertTrue(w.table.isRowHidden(0))
        self.assertFalse(w.table.isRowHidden(1))

    def test_every_file_in_a_large_set_is_reachable_with_bounded_tiles(self):
        w = self.window()
        photos = [Photo(self.root / f"big_{i}.jpg", str(i), 0., i) for i in range(130)]
        w.analysis = Analysis(self.root, photos, [PhotoSet(list(range(130)), "large", medoid=0)])
        with patch.object(w, "_thumb_for", return_value=(thumbs.placeholder_pixmap(72), ("test", 72, False, 0))):
            w._fill_table()
            w.resize(920, 640)
            w.show()
            self.app.processEvents()
            visited = {tile.photo_index for tile in w._preview_tiles}
            self.assertEqual(len(w._preview_tiles), 64)
            w._change_preview_page(1)
            visited.update(tile.photo_index for tile in w._preview_tiles)
            self.assertEqual(w._preview_page, 1)
            w._zoom_set_preview(1)
            self.assertEqual(w._preview_page, 1)
            w._change_preview_page(1)
            visited.update(tile.photo_index for tile in w._preview_tiles)
            self.assertEqual(len(w._preview_tiles), 2)
            self.assertEqual(visited, set(range(130)))
            QTest.qWait(20)
            self.assertEqual(w.preview_scroll.verticalScrollBar().maximum(), 0)
            w._set_busy(False)
            self.assertFalse(w.btn_preview_next.isEnabled())

    def test_splitter_layout_round_trip_and_reset(self):
        w = self.window()
        w.resize(1120, 780)
        w.show()
        self.app.processEvents()
        w.top_splitter.setSizes([450, 630])
        w.splitter.setSizes([350, 280])
        w._collect_panel_layout()
        horizontal = w.top_splitter.sizes()
        vertical = w.splitter.sizes()
        w.top_splitter.setSizes([720, 360])
        w.splitter.setSizes([500, 140])
        w._restore_panel_layout()
        self.assertEqual(w.top_splitter.sizes(), horizontal)
        self.assertEqual(w.splitter.sizes(), vertical)
        self.assertTrue(w._user_split)
        w._reset_panel_layout()
        self.assertFalse(w._user_split)
        self.assertGreater(w.top_splitter.sizes()[0], w.top_splitter.sizes()[1])

    def test_thumbnail_queue_discards_old_work_and_late_results(self):
        loader = thumbs.AsyncThumbnailLoader(max_threads=1)
        loader.clear_cache()
        entered, release = threading.Event(), threading.Event()
        calls, ready = [], []
        def render(path, *args, **kwargs):
            calls.append(path.name)
            if path.name == "a":
                entered.set()
                release.wait(3)
            return b"png"
        loader.ready.connect(lambda key, data: ready.append(key))
        with patch.object(thumbs, "render_thumbnail_png", side_effect=render):
            loader.request(("a",), self.root / "a", 32)
            try:
                self.assertTrue(entered.wait(2))
                loader.request(("b",), self.root / "b", 32)
                loader.clear_pending()
                loader.request(("c",), self.root / "c", 32)
            finally:
                release.set()
                loader._pool.waitForDone(3000)
                self.app.processEvents()
        self.assertEqual(calls, ["a", "c"])
        self.assertEqual(ready, [("c",)])

    def test_broken_thumbnail_is_not_retried_until_file_changes(self):
        loader = thumbs.AsyncThumbnailLoader()
        loader.clear_cache()
        photo = self.photos[0]
        key = loader.key(photo.path, 32)
        with patch.object(thumbs, "render_thumbnail_png", return_value=b"") as render:
            for _ in range(2):
                loader.request(key, photo.path, 32)
                loader._pool.waitForDone(3000)
                self.app.processEvents()
            self.assertEqual(render.call_count, 1)
            os.utime(photo.path, ns=(photo.mtime_ns, photo.mtime_ns + 1_000_000))
            new_key = loader.key(photo.path, 32)
            self.assertNotEqual(key, new_key)
            loader.request(new_key, photo.path, 32)
            loader._pool.waitForDone(3000)
            self.app.processEvents()
            self.assertEqual(render.call_count, 2)

    def test_thumbnail_cache_respects_byte_budget(self):
        loader = thumbs.AsyncThumbnailLoader()
        loader.clear_cache()
        with patch.object(thumbs, "_ASYNC_CACHE_MAX_BYTES", 10):
            loader._on_done(loader._generation, ("a",), b"1234567")
            loader._on_done(loader._generation, ("b",), b"7654321")
            self.assertEqual(loader.cached(("a",)), b"")
            self.assertEqual(loader.cached(("b",)), b"7654321")
            self.assertLessEqual(thumbs._async_cache_bytes, 10)
        loader.clear_cache()

    def test_closing_window_cannot_restart_thumbnail_loading(self):
        w = self.window()
        w._leftover_timer.start()
        w._recluster_timer.start()
        w._filter_timer.start()
        w.close()
        self.assertFalse(w._leftover_timer.isActive())
        self.assertFalse(w._recluster_timer.isActive())
        self.assertFalse(w._filter_timer.isActive())
        with patch.object(w, "_thumb_for") as thumb:
            w._load_visible_leftovers()
        thumb.assert_not_called()

    def test_lightbox_reports_cached_image_failure_on_revisit(self):
        photo = Photo(self.root / "missing.jpg", "missing.jpg", 0., 0)
        dialog = LightboxDialog(None, [photo], [0])
        dialog._image_loader._pool.waitForDone(3000)
        self.app.processEvents()
        dialog._go(1)
        self.assertEqual(dialog.image_view.text(), "Не удалось показать изображение")
        dialog.reject()
        dialog.deleteLater()

    def test_lightbox_loads_in_background_with_orientation_and_ignores_previous_image(self):
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (24, 12), "blue").save(self.photos[1].path, exif=exif)
        original = thumbs.render_thumbnail_png
        entered, release = threading.Event(), threading.Event()
        def render(path, *args, **kwargs):
            if path == self.photos[0].path:
                entered.set()
                release.wait(3)
            return original(path, *args, **kwargs)
        with patch.object(thumbs, "render_thumbnail_png", side_effect=render):
            started = time.monotonic()
            dialog = LightboxDialog(None, self.photos, [0, 1])
            try:
                self.assertLess(time.monotonic() - started, 1.)
                self.assertTrue(entered.wait(2))
                self.assertFalse(dialog._player_checked)
                dialog._go(1)
            finally:
                release.set()
                dialog._image_loader._pool.waitForDone(3000)
                self.app.processEvents()
            source = dialog.image_view._source
            self.assertFalse(source.isNull())
            self.assertGreater(source.height(), source.width())
            dialog.reject()
            dialog.deleteLater()

    def test_training_photo_loads_in_background_without_starting_a_video_player(self):
        w = self.window()
        page = w.training_page
        self.assertFalse(page._player_checked)
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (24, 12), "green").save(w.analysis.photos[0].path, exif=exif)
        original = thumbs.render_thumbnail_png
        entered, release = threading.Event(), threading.Event()
        def render(path, size, *args, **kwargs):
            if size == 2048:
                entered.set()
                release.wait(3)
            return original(path, size, *args, **kwargs)
        with patch.object(thumbs, "render_thumbnail_png", side_effect=render):
            started = time.monotonic()
            page.load_analysis(w.analysis, start_index=0)
            try:
                self.assertLess(time.monotonic() - started, 1.)
                self.assertTrue(entered.wait(2))
                self.assertFalse(page._player_checked)
            finally:
                release.set()
                page._image_loader._pool.waitForDone(3000)
                self.app.processEvents()
        self.assertGreater(page.image_preview._source.height(), page.image_preview._source.width())
        page.stop()


if __name__ == "__main__":
    unittest.main(verbosity=2)
