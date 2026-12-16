"""Unit tests for Ghost Vision v0.2.1 core compositor."""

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


def _make_ball_frame(
    x: int,
    y: int,
    radius: int = 12,
    color: tuple[int, int, int] = (250, 250, 250),
    size: tuple[int, int] = (160, 120),
) -> Image.Image:
    img = Image.new("RGB", size, (16, 16, 20))
    draw = ImageDraw.Draw(img)
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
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

        self.assertGreater(int(arr[60, 130, 0]), int(arr[60, 80, 0]))
        self.assertGreater(int(arr[60, 80, 0]), int(arr[60, 30, 0]))

    def test_small_object_on_960x540_not_misclassified_as_static(self) -> None:
        # 40px-diameter ball moving 60px on a 960x540 frame (global mean diff ~0.002).
        f1 = _make_ball_frame(200, 270, radius=20, size=(960, 540))
        f2 = _make_ball_frame(260, 270, radius=20, size=(960, 540))
        f3 = _make_ball_frame(320, 270, radius=20, size=(960, 540))

        res = compose_ghost_result([f1, f2, f3], config=GhostConfig(max_width=960))
        self.assertEqual(res.mode_used, "ghost_diff")
        arr = np.asarray(res.image)
        # Trail at x=200 and x=260 must be visible above dark background (16).
        self.assertGreater(int(arr[270, 260, 0]), 50)
        self.assertGreater(int(arr[270, 200, 0]), 35)

    def test_noisy_background_not_corrupted_by_blurred_t2_diff(self) -> None:
        # Regression test: diff_21 must use UNBLURRED t-2 so textured backgrounds stay untouched.
        rng = np.random.default_rng(7)
        bg = rng.integers(20, 235, size=(120, 160, 3), dtype=np.uint8)
        f1 = Image.fromarray(bg.copy())
        f2 = Image.fromarray(bg.copy())
        f3 = Image.fromarray(bg.copy())
        ImageDraw.Draw(f1).ellipse((20, 48, 44, 72), fill=(250, 250, 250))
        ImageDraw.Draw(f2).ellipse((68, 48, 92, 72), fill=(250, 250, 250))
        ImageDraw.Draw(f3).ellipse((116, 48, 140, 72), fill=(250, 250, 250))

        res = compose_ghost_result(
            [f1, f2, f3],
            config=GhostConfig(mode="diff", adaptive=False, blur_radii=(0.0, 0.0, 2.0), max_width=None),
        )
        out_arr = np.asarray(res.image)
        f3_arr = np.asarray(f3)
        # Top half of frame (y < 30) is pure static textured background: >99% must be identical to f3.
        unchanged = np.mean(np.all(out_arr[:30] == f3_arr[:30], axis=2))
        self.assertGreater(unchanged, 0.99)
        # Newest subject center at (128, 60) must stay 100% solid white.
        self.assertGreaterEqual(int(out_arr[60, 128, 0]), 248)

    def test_yellow_ball_preserves_yellow_hue_in_trails(self) -> None:
        yellow = (250, 230, 30)
        f1 = _make_ball_frame(30, 60, color=yellow)
        f2 = _make_ball_frame(80, 60, color=yellow)
        f3 = _make_ball_frame(130, 60, color=yellow)

        res = compose_ghost_result(
            [f1, f2, f3],
            config=GhostConfig(mode="diff", adaptive=False, blur_radii=(0.0, 0.0, 0.0), max_width=None),
        )
        arr = np.asarray(res.image)
        # Both trails should remain warm yellow (R and G clearly higher than B, never green/cyan).
        for x in (30, 80, 130):
            r, g, b = [int(v) for v in arr[60, x]]
            self.assertGreater(r, b + 20)
            self.assertGreater(g, b + 15)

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
        self.assertGreater(r3.image.width / float(r3.image.height), 3.0)

    def test_fft_motion_direction_sign(self) -> None:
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
