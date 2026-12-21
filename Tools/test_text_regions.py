from __future__ import annotations

import sys
import unittest
import numpy as np
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "App"))

from PIL import Image, ImageDraw, ImageFont
from core.models import Photo
from core.text_detect import detect_text_image, TextDetector, TEXT_CACHE_VERSION, _detect_mask, current_text_signature
from core.theme import ThemeAnalyzer
from core.config import Settings
from core.pipeline import Reporter, _refresh_stale_text


def font():
    for path in (Path("C:/Windows/Fonts/arialbd.ttf"), Path("C:/Windows/Fonts/arial.ttf")):
        if path.exists():
            return ImageFont.truetype(str(path), 28)
    return ImageFont.load_default(size=28)


def image_with_text(positions, size=(640, 480)):
    image = Image.new("RGB", size, (35, 75, 115))
    draw = ImageDraw.Draw(image)
    for y, text in positions:
        draw.text((30, y), text, font=font(), fill="white")
    return image


class TextRegionTests(unittest.TestCase):
    def test_upper_timestamp_and_lower_caption_are_ignored(self):
        for positions in ([(8, "2026-12-20 18:40")], [(420, "BOTTOM CAPTION")],
                          [(8, "DATE 12:45"), (420, "BOTTOM CAPTION")]):
            with self.subTest(positions=positions):
                result = detect_text_image(image_with_text(positions))
                self.assertFalse(result.has_text, result)
                self.assertEqual((result.score, result.lines, result.components), (0., 0, 0))

    def test_middle_text_is_detected(self):
        result = detect_text_image(image_with_text([(210, "DIALOGUE IN THE MIDDLE")]))
        self.assertTrue(result.has_text, result)

    def test_captions_do_not_change_middle_text_score(self):
        central = [(210, "DIALOGUE IN THE MIDDLE")]
        expected = detect_text_image(image_with_text(central))
        result = detect_text_image(image_with_text(central + [(8, "DATE 12:45"), (420, "BOTTOM CAPTION")]))
        self.assertEqual(result, expected)

    def test_clouds_of_different_colors_are_supported(self):
        for background, foreground in (((255, 220, 40), "black"), ((70, 20, 110), "white"),
                                      ((255, 0, 0), (0, 130, 0)), ("white", "black"), ("black", "white")):
            with self.subTest(background=background):
                image = Image.new("RGB", (640, 480), (35, 75, 115))
                draw = ImageDraw.Draw(image)
                draw.rounded_rectangle((40, 160, 600, 340), radius=35, fill=background)
                draw.text((85, 215), "DIALOGUE IN A CLOUD", fill=foreground, font=font())
                result = detect_text_image(image)
                self.assertTrue(result.has_text, result)

    def test_empty_colored_cloud_is_not_text(self):
        for color in ("red", "white", "black", "yellow"):
            image = Image.new("RGB", (640, 480), (35, 75, 115))
            ImageDraw.Draw(image).rounded_rectangle((40, 160, 600, 340), radius=35, fill=color)
            self.assertFalse(detect_text_image(image).has_text)

    def test_rules_follow_image_height(self):
        for size in ((480, 800), (960, 320)):
            with self.subTest(size=size):
                self.assertFalse(detect_text_image(image_with_text([(8, "TIME 12:45"),
                                  (size[1] - 50, "BOTTOM CAPTION")], size)).has_text)
                self.assertTrue(detect_text_image(image_with_text([(size[1] // 2, "MIDDLE DIALOGUE")], size)).has_text)

    def test_crossing_boundary_does_not_leave_a_partial_line(self):
        face = font()
        bbox = ImageDraw.Draw(Image.new("RGB", (640, 480))).textbbox((30, 0), "CAPTION TEXT HERE", font=face)
        for boundary in (96, 312):
            y = round(boundary - (bbox[1] + bbox[3]) / 2)
            result = detect_text_image(image_with_text([(y, "CAPTION TEXT HERE")]))
            self.assertFalse(result.has_text, result)

    def test_video_frames_use_the_same_region(self):
        photo = Photo(Path("clip.mp4"), "clip.mp4", 0., 1, kind="video")
        detector = TextDetector()
        caption = image_with_text([(8, "DATE 12:45"), (420, "BOTTOM CAPTION")])
        middle = image_with_text([(210, "CENTRAL DIALOGUE")])
        with patch("core.video.load_frames", return_value=[caption, caption, caption]):
            self.assertFalse(detector.classify(photo)["has_text"])
        with patch("core.video.load_frames", return_value=[middle, caption, middle]):
            self.assertTrue(detector.classify(photo)["has_text"])

    def test_old_text_cache_is_recomputed(self):
        analyzer = object.__new__(ThemeAnalyzer)
        analyzer.text_detector = TextDetector()
        analyzer.cache = Mock()
        previous = {"has_text": True, "text_sig": "text-v1|text-detect-v1"}
        analyzer.cache.get.side_effect = lambda _: dict(previous)
        photo = Photo(Path("caption.jpg"), "caption.jpg", 0., 1)
        with patch.object(analyzer.text_detector, "classify", return_value={"has_text": False}):
            analyzer._ensure_text([photo])
        result = analyzer.cache.put.call_args.args[1]
        self.assertFalse(result["has_text"])
        self.assertNotEqual(result["text_sig"], previous["text_sig"])
        self.assertGreater(TEXT_CACHE_VERSION, 1)

    def test_staircase_of_highlights_is_not_a_text_line(self):
        mask = np.zeros((640, 360), dtype=bool)
        for x, y, width, height in ((151, 158, 11, 11), (168, 150, 13, 8),
                                     (174, 159, 2, 6), (183, 153, 12, 10)):
            mask[y, x:x + width] = True
            mask[y:y + height, x] = True
            mask[y + height - 1, x:x + width] = True
        self.assertFalse(_detect_mask(mask, 640, 360, 128, 416).has_text)

    def test_caption_panel_under_picture_is_ignored(self):
        image = Image.new("RGB", (640, 480), "white")
        pixels = np.asarray(image).copy()
        pixels[:240, :, 0] = np.linspace(60, 160, 640).astype(np.uint8)
        pixels[:240, :, 1] = 120
        pixels[:240, :, 2] = 170
        image = Image.fromarray(pixels)
        ImageDraw.Draw(image).text((40, 270), "CAPTION BELOW PHOTO", font=font(), fill="black")
        self.assertFalse(detect_text_image(image).has_text)

    def test_text_detector_is_not_called_when_disabled(self):
        analyzer = object.__new__(ThemeAnalyzer)
        analyzer.settings = Settings(split_by_text=False)
        analyzer.text_detector = Mock()
        photo = Photo(Path("old.jpg"), "old.jpg", 0., 1, has_text=True, text_score=1., text_lines=2)
        analyzer._ensure_text([photo])
        analyzer.text_detector.classify.assert_not_called()
        self.assertFalse(photo.has_text)
        self.assertEqual((photo.text_score, photo.text_lines), (0., 0))

    def test_recluster_updates_stale_text_without_reloading_models(self):
        photo = Photo(Path("old.jpg"), "old.jpg", 0., 1, has_text=True, theme="solo", text_signature="old")
        hub = Mock()
        report = Reporter(lambda _: None, lambda _: None, lambda: False)
        self.assertTrue(_refresh_stale_text([photo], Settings(split_by_text=True), hub, report))
        hub.refresh_text.assert_called_once_with([photo], report)
        hub.analyze_themes.assert_not_called()
        photo.text_signature = current_text_signature()
        hub.reset_mock()
        self.assertFalse(_refresh_stale_text([photo], Settings(split_by_text=True), hub, report))
        hub.refresh_text.assert_not_called()

    def test_disabled_recluster_clears_stale_marks(self):
        photo = Photo(Path("old.jpg"), "old.jpg", 0., 1, has_text=True, text_score=1., text_lines=2)
        hub = Mock()
        report = Reporter(lambda _: None, lambda _: None, lambda: False)
        self.assertFalse(_refresh_stale_text([photo], Settings(split_by_text=False), hub, report))
        hub.refresh_text.assert_not_called()
        self.assertFalse(photo.has_text)
        self.assertEqual((photo.text_score, photo.text_lines), (0., 0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
