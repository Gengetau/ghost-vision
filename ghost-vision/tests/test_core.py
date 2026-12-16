"""Unit tests for Ghost Vision core compositor."""

from __future__ import annotations

import unittest

import numpy as np
from PIL import Image, ImageDraw

from ghost_vision.core import GhostCompositor, GhostConfig, compose_ghost_frame


def _make_ball_frame(x: int, y: int, size: tuple[int, int] = (120, 120)) -> Image.Image:
    img = Image.new("RGB", size, (0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse((x - 10, y - 10, x + 10, y + 10), fill=(255, 255, 255))
    return img


class TestGhostVisionCore(unittest.TestCase):
    def test_three_frame_opacity_gradient(self) -> None:
        # Chronological: oldest (left) -> middle (center) -> newest (right)
        f1 = _make_ball_frame(25, 60)
        f2 = _make_ball_frame(60, 60)
        f3 = _make_ball_frame(95, 60)

        cfg = GhostConfig(weights=(0.55, 0.30, 0.15), blur_radii=(0.0, 0.0, 0.0), max_width=None)
        out = compose_ghost_frame([f1, f2, f3], config=cfg)
        arr = np.asarray(out)

        oldest_val = int(arr[60, 25, 0])
        middle_val = int(arr[60, 60, 0])
        newest_val = int(arr[60, 95, 0])

        # Newest should be brightest (~140), middle (~77), oldest (~38).
        self.assertGreater(newest_val, middle_val)
        self.assertGreater(middle_val, oldest_val)
        self.assertAlmostEqual(newest_val, round(255 * 0.55), delta=2)
        self.assertAlmostEqual(middle_val, round(255 * 0.30), delta=2)
        self.assertAlmostEqual(oldest_val, round(255 * 0.15), delta=2)

    def test_scene_cut_resets_buffer(self) -> None:
        compositor = GhostCompositor(
            config=GhostConfig(scene_cut_threshold=0.30, blur_radii=(0.0, 0.0, 0.0), max_width=None)
        )
        dark1 = Image.new("RGB", (64, 64), (10, 10, 10))
        dark2 = Image.new("RGB", (64, 64), (15, 15, 15))
        bright_cut = Image.new("RGB", (64, 64), (240, 240, 240))

        _, cut1 = compositor.push(dark1)
        _, cut2 = compositor.push(dark2)
        out3, cut3 = compositor.push(bright_cut)

        self.assertFalse(cut1)
        self.assertFalse(cut2)
        self.assertTrue(cut3)
        # After reset, output should purely match the new scene (no dark ghost bleed).
        arr = np.asarray(out3)
        self.assertGreaterEqual(int(arr[32, 32, 0]), 238)

    def test_oldest_tint_shifts_blue_channel_up(self) -> None:
        f1 = _make_ball_frame(30, 60)
        f2 = _make_ball_frame(90, 60)
        cfg = GhostConfig(
            weights=(0.6, 0.4),
            blur_radii=(0.0, 0.0),
            enable_tint=True,
            oldest_tint_rgb=(0.8, 0.95, 1.2),
            max_width=None,
        )
        out = compose_ghost_frame([f1, f2], config=cfg)
        arr = np.asarray(out)
        r, g, b = [int(v) for v in arr[60, 30]]
        self.assertGreater(b, g)
        self.assertGreater(g, r)


if __name__ == "__main__":
    unittest.main()
