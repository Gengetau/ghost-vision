"""Unit tests for Ghost Vision v0.2.0 core compositor."""

from __future__ import annotations

import unittest

import numpy as np
from PIL import Image, ImageDraw

from ghost_vision.core import (
    GhostCompositor,
    GhostConfig,
    analyze_motion,
    compose_ghost_frame,
    compose_ghost_result,
)


def _make_ball_frame(x: int, y: int, size: tuple[int, int] = (160, 120)) -> Image.Image:
    img = Image.new("RGB", size, (16, 16, 20))
    draw = ImageDraw.Draw(img)
    draw.ellipse((x - 12, y - 12, x + 12, y + 12), fill=(250, 250, 250))
    return img


class TestGhostVisionV2(unittest.TestCase):
    def test_classic_blend_opacity_gradient(self) -> None:
        f1 = _make_ball_frame(30, 60)
        f2 = _make_ball_frame(80, 60)
        f3 = _make_ball_frame(130, 60)

        cfg = GhostConfig(
            mode="blend",
            adaptive=False,
            weights=(0.55, 0.30, 0.15),
            blur_radii=(0.0, 0.0, 0.0),
            max_width=None,
        )
        out = compose_ghost_frame([f1, f2, f3], config=cfg)
        arr = np.asarray(out)

        oldest_val = int(arr[60, 30, 0])
        middle_val = int(arr[60, 80, 0])
        newest_val = int(arr[60, 130, 0])

        self.assertGreater(newest_val, middle_val)
        self.assertGreater(middle_val, oldest_val)

    def test_diff_mode_keeps_newest_subject_solid_and_paints_cyan_violet_trails(self) -> None:
        f1 = _make_ball_frame(30, 60)
        f2 = _make_ball_frame(80, 60)
        f3 = _make_ball_frame(130, 60)

        cfg = GhostConfig(mode="diff", adaptive=False, blur_radii=(0.0, 0.0, 0.0), max_width=None)
        res = compose_ghost_result([f1, f2, f3], config=cfg)
        arr = np.asarray(res.image)

        # Newest subject at x=130 stays ~100% solid white!
        self.assertGreaterEqual(int(arr[60, 130, 0]), 245)
        self.assertGreaterEqual(int(arr[60, 130, 1]), 245)
        self.assertGreaterEqual(int(arr[60, 130, 2]), 245)

        # Oldest trail at x=30 is tinted cool cyan (B > R).
        r_old, g_old, b_old = [int(v) for v in arr[60, 30]]
        self.assertGreater(b_old, r_old + 20)

        # Middle trail at x=80 is tinted soft violet (R & B > G).
        r_mid, g_mid, b_mid = [int(v) for v in arr[60, 80]]
        self.assertGreater(r_mid, g_mid)
        self.assertGreater(b_mid, g_mid)

    def test_adaptive_static_passthrough(self) -> None:
        f1 = _make_ball_frame(80, 60)
        f2 = _make_ball_frame(80, 60)
        f3 = _make_ball_frame(80, 60)

        res = compose_ghost_result([f1, f2, f3], config=GhostConfig(max_width=None))
        self.assertEqual(res.mode_used, "static")
        self.assertIn("静止", res.motion.hint)

    def test_adaptive_scene_cut_outputs_1x3_strip(self) -> None:
        compositor = GhostCompositor(
            config=GhostConfig(
                adaptive=True,
                strip_on_scene_cut=True,
                scene_cut_threshold=0.30,
                max_width=300,
            )
        )
        dark1 = Image.new("RGB", (120, 80), (10, 10, 10))
        dark2 = Image.new("RGB", (120, 80), (15, 15, 15))
        bright_cut = Image.new("RGB", (120, 80), (240, 240, 240))

        r1 = compositor.push_with_meta(dark1)
        r2 = compositor.push_with_meta(dark2)
        r3 = compositor.push_with_meta(bright_cut)

        self.assertFalse(r1.scene_cut)
        self.assertFalse(r2.scene_cut)
        self.assertTrue(r3.scene_cut)
        self.assertEqual(r3.mode_used, "strip_1x3")
        # 1x3 strip should be much wider than tall.
        self.assertGreater(r3.image.width / float(r3.image.height), 3.0)

    def test_fft_motion_direction_sign(self) -> None:
        # Create a textured frame and shift it RIGHT by +16 px -> dx_pct should be positive.
        rng = np.random.default_rng(42)
        base = rng.integers(30, 225, size=(90, 160, 3), dtype=np.uint8)
        shifted_right = np.roll(base, shift=16, axis=1)
        shifted_left = np.roll(base, shift=-16, axis=1)

        m_right = analyze_motion(Image.fromarray(base), Image.fromarray(shifted_right))
        m_left = analyze_motion(Image.fromarray(base), Image.fromarray(shifted_left))

        self.assertGreater(m_right.dx_pct, 3.0)
        self.assertLess(m_left.dx_pct, -3.0)


if __name__ == "__main__":
    unittest.main()
