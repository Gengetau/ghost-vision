"""Core temporal motion-ghosting compositor (Ghost Vision v0.2.0).

Supports:
1. Motion-Diff Trail mode (`mode="diff"`, default in v0.2):
   - Keeps static background/UI and the newest moving subject crisp and solid.
   - Paints vivid cool-cyan (t-2) -> soft-violet (t-1) -> 100% solid (t0) trails
     on genuinely moving regions, with automatic crisp fallback for full-frame camera pans.
2. Classic Blend mode (`mode="blend"`):
   - Weighted alpha-blending (default 55% / 30% / 15%) with oldest-layer blur & optional tint.
3. 3-Tier Adaptive Routing (`adaptive=True`):
   - Static scene -> 100% pure crisp latest frame
   - Continuous motion -> Ghost trail (diff or blend)
   - Hard scene cut / extreme whip-pan -> 1x3 horizontal contact strip [t-2 | t-1 | t0]
4. Fast (~1-2ms) 2D FFT phase-correlation motion hint (`MotionAnalysis`).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np
from PIL import Image, ImageFilter

VLM_SYSTEM_PROMPT_ZH = (
    "你看到的图片经过了「Ghost Vision 时序残影」处理，用来在单张图里表达连续动作：\n"
    "- 画面主体与静止背景（UI/文字）保持 100% 清晰实色，代表「当前最新帧」（新来的）；\n"
    "- 运动物体的尾迹保留物体原本颜色，按时间由远到近呈现「淡且虚化的远残影（t-2）→ 半透明近残影（t-1）→ 清晰实色本体（现在 t0）」；\n"
    "- 若遇到硬切镜头或剧烈跳变，画面会自动切换为「左→中→右 1×3 横排三连格」；\n"
    "- 如附带 motion_hint 字段，请结合其中的数学位移方向一起判断，不要把残影误判成多个独立物体。"
)

VLM_SYSTEM_PROMPT_EN = (
    "This image was processed by Ghost Vision to encode short-horizon motion into a single frame:\n"
    "- Static background/UI and the current moving subject stay sharp and solid (present, t0);\n"
    "- Moving trails preserve original object color and fade chronologically: "
    "faint blurred ghost (oldest t-2) -> semi-transparent ghost (previous t-1) -> solid crisp subject (now t0);\n"
    "- On hard scene cuts or extreme whip-pans, it automatically switches to a left-to-right 1x3 strip;\n"
    "- Combine visual trails with any provided `motion_hint` text, and do not treat trails as duplicate objects."
)

GhostMode = Literal["diff", "blend"]


@dataclass
class MotionAnalysis:
    """Lightweight mathematical motion summary computed from consecutive frames."""

    change_intensity: float
    local_peak: float
    dx_pct: float
    dy_pct: float
    pan_ratio: float
    static_regions: list[str] = field(default_factory=list)
    active_regions: list[str] = field(default_factory=list)
    hint: str = ""

    def to_dict(self) -> dict:
        return {
            "change_intensity": round(self.change_intensity, 4),
            "local_peak": round(self.local_peak, 4),
            "dx_pct": round(self.dx_pct, 2),
            "dy_pct": round(self.dy_pct, 2),
            "pan_ratio": round(self.pan_ratio, 3),
            "static_regions": self.static_regions,
            "active_regions": self.active_regions,
            "hint": self.hint,
        }


@dataclass
class GhostFrameResult:
    """Composed image plus adaptive routing and motion analysis metadata."""

    image: Image.Image
    mode_used: str
    scene_cut: bool
    motion: MotionAnalysis


@dataclass
class GhostConfig:
    """Configuration for temporal motion-ghosting."""

    # Compositing mode: "diff" (v0.2 crisp subject + cyan/violet trails) or "blend" (55/30/15).
    mode: GhostMode = "diff"
    # Enable 3-tier adaptive routing (static -> pure frame, cut -> 1x3 strip, normal -> ghost).
    adaptive: bool = True
    # Mean abs diff below which frames may be static (also gated by local_static_threshold).
    static_threshold: float = 0.015
    # Local 3x3 peak diff threshold so small moving objects (e.g. 40px ball) are never dropped as static.
    local_static_threshold: float = 0.09
    # Mean abs diff above which a hard scene cut / extreme whip-pan is detected.
    scene_cut_threshold: float = 0.32
    # In adaptive mode, emit a 1x3 horizontal strip on hard cuts instead of dropping history.
    strip_on_scene_cut: bool = True

    # Classic blend mode weights ordered NEWEST -> OLDEST (default: 55% / 30% / 15%).
    weights: tuple[float, ...] = (0.55, 0.30, 0.15)
    # Gaussian blur radius ordered NEWEST -> OLDEST (only softly blur oldest ghost by default).
    blur_radii: tuple[float, ...] = (0.0, 0.0, 1.2)
    # Optional RGB gain & additive lift applied to oldest frame in "blend" mode.
    enable_tint: bool = False
    oldest_tint_rgb: tuple[float, float, float] = (0.92, 1.0, 1.12)
    oldest_tint_offset: tuple[float, float, float] = (0.0, 0.0, 6.0)

    # Diff mode thresholds (0.11 filters H.264 compression jitter on static high-contrast text).
    diff_threshold: float = 0.11
    global_pan_ratio: float = 0.55

    # Resize frame width if larger than max_width (None or <=0 disables resizing).
    max_width: int | None = 960
    # Output image encoding settings.
    output_format: str = "JPEG"
    jpeg_quality: int = 85

    def __post_init__(self) -> None:
        if self.mode not in ("diff", "blend"):
            raise ValueError(f"Unsupported mode: {self.mode!r}. Expected 'diff' or 'blend'.")
        if not self.weights or any(w < 0 for w in self.weights) or sum(self.weights) <= 0:
            raise ValueError("weights must contain non-negative numbers with a positive sum.")
        if len(self.blur_radii) < len(self.weights):
            last_blur = self.blur_radii[-1] if self.blur_radii else 0.0
            self.blur_radii = tuple(self.blur_radii) + (last_blur,) * (
                len(self.weights) - len(self.blur_radii)
            )

    @property
    def window_size(self) -> int:
        return len(self.weights)


def _prepare_frame(frame: Image.Image, max_width: int | None) -> Image.Image:
    """Convert frame to RGB and optionally downscale preserving aspect ratio."""
    img = frame.convert("RGB")
    if max_width and max_width > 0 and img.width > max_width:
        scale = max_width / float(img.width)
        new_height = max(1, int(round(img.height * scale)))
        img = img.resize((max_width, new_height), Image.Resampling.LANCZOS)
    return img


def _frame_diff(a: np.ndarray, b: np.ndarray) -> float:
    """Compute normalized mean absolute pixel difference in [0, 1]."""
    if a.shape != b.shape:
        return 1.0
    return float(np.mean(np.abs(a - b)) / 255.0)


def _apply_tint(
    arr: np.ndarray,
    rgb_gain: tuple[float, float, float],
    rgb_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    gain = np.asarray(rgb_gain, dtype=np.float32).reshape((1, 1, 3))
    offset = np.asarray(rgb_offset, dtype=np.float32).reshape((1, 1, 3))
    return np.clip(arr * gain + offset, 0.0, 255.0)


def _phase_correlation_shift(prev_gray: np.ndarray, curr_gray: np.ndarray) -> tuple[float, float]:
    """Estimate global (dx, dy) pixel shift from prev -> curr via 2D FFT phase correlation.

    Positive dx means image content moved RIGHT (camera likely panned LEFT).
    Positive dy means image content moved DOWN (camera likely tilted UP).
    """
    h, w = prev_gray.shape
    # Remove DC mean and apply Hanning window to avoid border wrap-around artifacts.
    wy = np.hanning(h).astype(np.float32)
    wx = np.hanning(w).astype(np.float32)
    window = np.outer(wy, wx)

    a = (prev_gray - float(np.mean(prev_gray))) * window
    b = (curr_gray - float(np.mean(curr_gray))) * window

    fa = np.fft.rfft2(a)
    fb = np.fft.rfft2(b)
    cross = fb * np.conj(fa)
    mag = np.abs(cross)
    # Regularize denominator to stay numerically stable on flat frames.
    r = cross / (mag + 1e-6)
    corr = np.fft.irfft2(r, s=(h, w))

    peak_idx = int(np.argmax(corr))
    py, px = divmod(peak_idx, w)
    dx = float(px - w) if px > w // 2 else float(px)
    dy = float(py - h) if py > h // 2 else float(py)
    return dx, dy


def _local_box_peak(diff_map: np.ndarray) -> float:
    """Compute max of 3x3 local average diff so isolated 1px noise is ignored while small objects stand out."""
    if diff_map.shape[0] < 3 or diff_map.shape[1] < 3:
        return float(np.max(diff_map))
    acc = (
        diff_map[:-2, :-2]
        + diff_map[:-2, 1:-1]
        + diff_map[:-2, 2:]
        + diff_map[1:-1, :-2]
        + diff_map[1:-1, 1:-1]
        + diff_map[1:-1, 2:]
        + diff_map[2:, :-2]
        + diff_map[2:, 1:-1]
        + diff_map[2:, 2:]
    ) / 9.0
    return float(np.max(acc))


def analyze_motion(
    prev_img: Image.Image,
    curr_img: Image.Image,
    config: GhostConfig | None = None,
) -> MotionAnalysis:
    """Compute a ~1-2ms mathematical motion summary between two consecutive frames."""
    cfg = config or GhostConfig()
    # Use 128x72 for local diff peak so small 30-40px moving objects are preserved cleanly.
    diff_w, diff_h = 128, 72
    p_rgb = np.asarray(
        prev_img.resize((diff_w, diff_h), Image.Resampling.BILINEAR), dtype=np.float32
    )
    c_rgb = np.asarray(
        curr_img.resize((diff_w, diff_h), Image.Resampling.BILINEAR), dtype=np.float32
    )

    diff_map = np.mean(np.abs(c_rgb - p_rgb), axis=2) / 255.0
    change_intensity = float(np.mean(diff_map))
    local_peak = _local_box_peak(diff_map)
    pan_ratio = float(np.mean(diff_map > cfg.diff_threshold))

    # Quadrant activity analysis (using both mean and local peak so small moving targets show up).
    mh, mw = diff_h // 2, diff_w // 2
    quad_maps = {
        "左上": diff_map[:mh, :mw],
        "右上": diff_map[:mh, mw:],
        "左下": diff_map[mh:, :mw],
        "右下": diff_map[mh:, mw:],
    }
    quad_scores = {
        name: max(float(np.mean(qm)), _local_box_peak(qm) * 0.25) for name, qm in quad_maps.items()
    }
    static_regions = [
        name
        for name, qm in quad_maps.items()
        if float(np.mean(qm)) < cfg.static_threshold and _local_box_peak(qm) < cfg.local_static_threshold
    ]
    active_regions = [
        name
        for name, score in sorted(quad_scores.items(), key=lambda kv: kv[1], reverse=True)
        if name not in static_regions
    ][:2]

    is_truly_static = (
        change_intensity < cfg.static_threshold and local_peak < cfg.local_static_threshold
    )
    if is_truly_static:
        return MotionAnalysis(
            change_intensity=change_intensity,
            local_peak=local_peak,
            dx_pct=0.0,
            dy_pct=0.0,
            pan_ratio=pan_ratio,
            static_regions=list(quad_maps.keys()),
            active_regions=[],
            hint=f"画面基本静止，变化强度 {change_intensity:.3f}",
        )

    if change_intensity >= cfg.scene_cut_threshold:
        mode_note = "，已自动切换 1x3 横排三连格" if (cfg.adaptive and cfg.strip_on_scene_cut) else ""
        return MotionAnalysis(
            change_intensity=change_intensity,
            local_peak=local_peak,
            dx_pct=0.0,
            dy_pct=0.0,
            pan_ratio=pan_ratio,
            static_regions=static_regions,
            active_regions=active_regions,
            hint=f"检测到硬切镜或剧烈跳变（变化强度 {change_intensity:.2f}）{mode_note}",
        )

    # Downsample 2x to 64x36 for sub-millisecond 2D FFT phase correlation.
    p_small = p_rgb[::2, ::2]
    c_small = c_rgb[::2, ::2]
    p_gray = 0.299 * p_small[..., 0] + 0.587 * p_small[..., 1] + 0.114 * p_small[..., 2]
    c_gray = 0.299 * c_small[..., 0] + 0.587 * c_small[..., 1] + 0.114 * c_small[..., 2]
    dx, dy = _phase_correlation_shift(p_gray, c_gray)
    dx_pct = (dx / float(p_gray.shape[1])) * 100.0
    dy_pct = (dy / float(p_gray.shape[0])) * 100.0

    parts: list[str] = []
    if abs(dx_pct) >= 1.5 or abs(dy_pct) >= 1.5:
        dir_bits: list[str] = []
        cam_bits: list[str] = []
        if dx_pct <= -1.5:
            dir_bits.append("向左")
            cam_bits.append("视角右转")
        elif dx_pct >= 1.5:
            dir_bits.append("向右")
            cam_bits.append("视角左转")
        if dy_pct <= -1.5:
            dir_bits.append("向上")
            cam_bits.append("视角下低")
        elif dy_pct >= 1.5:
            dir_bits.append("向下")
            cam_bits.append("视角上抬")
        prefix = "整体画面" if pan_ratio >= 0.35 else "主要目标"
        cam_hint = f"（疑似{'/'.join(cam_bits)}）" if pan_ratio >= 0.35 else ""
        parts.append(f"{prefix}{''.join(dir_bits)}移动{cam_hint}")
    else:
        if active_regions:
            parts.append(f"局部小目标变化集中在{'/'.join(active_regions)}")
        else:
            parts.append("画面存在局部变化")

    if static_regions and len(static_regions) < 4:
        parts.append(f"{'/'.join(static_regions)}区域静止")
    parts.append(f"变化强度 {change_intensity:.3f}（局部峰值 {local_peak:.2f}）")

    return MotionAnalysis(
        change_intensity=change_intensity,
        local_peak=local_peak,
        dx_pct=dx_pct,
        dy_pct=dy_pct,
        pan_ratio=pan_ratio,
        static_regions=static_regions,
        active_regions=active_regions,
        hint="，".join(parts),
    )


def _make_horizontal_strip(frames_chronological: Sequence[Image.Image], max_width: int | None) -> Image.Image:
    """Compose up to 3 chronological frames into a left-to-right 1x3 contact strip."""
    imgs = list(frames_chronological[-3:])
    n = len(imgs)
    divider = 2
    target_total_w = max_width if (max_width and max_width > 0) else imgs[-1].width
    tile_w = max(32, (target_total_w - divider * (n - 1)) // n)
    aspect = imgs[-1].height / float(max(1, imgs[-1].width))
    tile_h = max(32, int(round(tile_w * aspect)))

    canvas_w = tile_w * n + divider * (n - 1)
    canvas = Image.new("RGB", (canvas_w, tile_h), (24, 24, 28))
    for i, im in enumerate(imgs):
        resized = im.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        canvas.paste(resized, (i * (tile_w + divider), 0))
    return canvas


def _feather_mask(mask: np.ndarray, radius: float = 1.5) -> np.ndarray:
    """Smooth a [0, 1] float32 mask using PIL GaussianBlur for clean trail edges."""
    u8 = np.clip(mask * 255.0, 0, 255).astype(np.uint8)
    blurred = Image.fromarray(u8, mode="L").filter(ImageFilter.GaussianBlur(radius=radius))
    return np.asarray(blurred, dtype=np.float32) / 255.0


def _compose_blend_mode(aligned_newest_first: Sequence[Image.Image], cfg: GhostConfig) -> Image.Image:
    target_size = aligned_newest_first[0].size
    active_weights = np.asarray(cfg.weights[: len(aligned_newest_first)], dtype=np.float32)
    active_weights = active_weights / np.sum(active_weights)

    acc = np.zeros((target_size[1], target_size[0], 3), dtype=np.float32)
    oldest_idx = len(aligned_newest_first) - 1

    for idx, img in enumerate(aligned_newest_first):
        blur_r = cfg.blur_radii[idx]
        layer_img = img.filter(ImageFilter.GaussianBlur(radius=blur_r)) if blur_r > 0 else img
        arr = np.asarray(layer_img, dtype=np.float32)
        if cfg.enable_tint and idx == oldest_idx and len(aligned_newest_first) > 1:
            arr = _apply_tint(arr, cfg.oldest_tint_rgb, cfg.oldest_tint_offset)
        acc += arr * active_weights[idx]

    out = np.clip(np.rint(acc), 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def _desaturate_and_dim(arr: np.ndarray, sat: float, gain: float) -> np.ndarray:
    """Preserve original hue while gently reducing saturation & brightness for ghost trails."""
    luma = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2])[..., None]
    desat = luma + (arr - luma) * sat
    return np.clip(desat * gain, 0.0, 255.0)


def _compose_diff_mode(
    aligned_newest_first: Sequence[Image.Image],
    cfg: GhostConfig,
    pan_ratio: float,
) -> Image.Image:
    """Compose crisp solid newest frame + hue-faithful faded/blurred motion trails.

    Important: motion masks are ALWAYS computed from UNBLURRED frames so high-frequency
    static textures (text, grass, noise) are never falsely flagged as moving.
    """
    if len(aligned_newest_first) == 1:
        return aligned_newest_first[0].copy()

    t0_img = aligned_newest_first[0]
    t1_img = aligned_newest_first[1]
    t2_img = aligned_newest_first[2] if len(aligned_newest_first) >= 3 else None

    t0 = np.asarray(t0_img, dtype=np.float32)
    t1 = np.asarray(t1_img, dtype=np.float32)

    # Preserve original color (avoid RGB hue-warping that turns yellow objects green/orange).
    # Optional subtle cool tint only if user explicitly enables `enable_tint=True`.
    t1_ghost = _desaturate_and_dim(t1, sat=0.78, gain=0.92)
    if t2_img is not None:
        t2_raw = np.asarray(t2_img, dtype=np.float32)
        blur_r = cfg.blur_radii[2] if len(cfg.blur_radii) > 2 else 1.2
        t2_blurred = t2_img.filter(ImageFilter.GaussianBlur(radius=blur_r)) if blur_r > 0 else t2_img
        t2_ghost = _desaturate_and_dim(np.asarray(t2_blurred, dtype=np.float32), sat=0.58, gain=0.84)
        if cfg.enable_tint:
            t2_ghost = _apply_tint(t2_ghost, cfg.oldest_tint_rgb, cfg.oldest_tint_offset)
    else:
        t2_raw = None
        t2_ghost = None

    # Full-frame camera pan fallback: keep newest subject strong (72%) + hue-faithful trailing layers.
    if pan_ratio >= cfg.global_pan_ratio:
        if t2_ghost is not None:
            out = t0 * 0.72 + t1_ghost * 0.18 + t2_ghost * 0.10
        else:
            out = t0 * 0.78 + t1_ghost * 0.22
        return Image.fromarray(np.clip(np.rint(out), 0, 255).astype(np.uint8), mode="RGB")

    # Local motion mode: keep static background & newest subject 100% solid sharp!
    canvas = t0.copy()
    diff_10 = np.mean(np.abs(t1 - t0), axis=2) / 255.0

    if t2_raw is not None and t2_ghost is not None:
        # Compute diff_21 from UNBLURRED t2_raw vs t1 so textured static backgrounds stay untouched!
        diff_21 = np.mean(np.abs(t2_raw - t1), axis=2) / 255.0

        # Where object WAS at t-2 (moved away between t-2 and t-1, and not covered by t0 arrival).
        raw_old = ((diff_21 > cfg.diff_threshold) & (diff_10 <= cfg.diff_threshold * 1.15)).astype(
            np.float32
        )
        alpha_old = (_feather_mask(raw_old, radius=1.4) * 0.28)[..., None]
        canvas = canvas * (1.0 - alpha_old) + t2_ghost * alpha_old

        # Where object WAS at t-1 (differs from both t-2 and t0).
        raw_mid = ((diff_21 > cfg.diff_threshold) & (diff_10 > cfg.diff_threshold)).astype(
            np.float32
        )
        alpha_mid = (_feather_mask(raw_mid, radius=1.1) * 0.40)[..., None]
        canvas = canvas * (1.0 - alpha_mid) + t1_ghost * alpha_mid
    else:
        raw_mid = (diff_10 > cfg.diff_threshold).astype(np.float32)
        alpha_mid = (_feather_mask(raw_mid, radius=1.1) * 0.34)[..., None]
        canvas = canvas * (1.0 - alpha_mid) + t1_ghost * alpha_mid

    return Image.fromarray(np.clip(np.rint(canvas), 0, 255).astype(np.uint8), mode="RGB")


def compose_ghost_result(
    frames_chronological: Sequence[Image.Image],
    config: GhostConfig | None = None,
) -> GhostFrameResult:
    """Compose a motion-ghosted image with adaptive mode selection and motion_hint."""
    if not frames_chronological:
        raise ValueError("frames_chronological must contain at least one image.")

    cfg = config or GhostConfig()
    recent = list(frames_chronological[-cfg.window_size :])
    prepared_chrono = [_prepare_frame(f, cfg.max_width) for f in recent]
    target_size = prepared_chrono[-1].size
    aligned_chrono = [
        img if img.size == target_size else img.resize(target_size, Image.Resampling.LANCZOS)
        for img in prepared_chrono
    ]

    if len(aligned_chrono) == 1:
        motion = MotionAnalysis(
            change_intensity=0.0,
            local_peak=0.0,
            dx_pct=0.0,
            dy_pct=0.0,
            pan_ratio=0.0,
            static_regions=["左上", "右上", "左下", "右下"],
            active_regions=[],
            hint="单帧输入，无时序变化",
        )
        return GhostFrameResult(
            image=aligned_chrono[0].copy(),
            mode_used="single",
            scene_cut=False,
            motion=motion,
        )

    motion = analyze_motion(aligned_chrono[-2], aligned_chrono[-1], config=cfg)
    scene_cut = motion.change_intensity >= cfg.scene_cut_threshold

    if cfg.adaptive:
        if (
            motion.change_intensity < cfg.static_threshold
            and motion.local_peak < cfg.local_static_threshold
        ):
            return GhostFrameResult(
                image=aligned_chrono[-1].copy(),
                mode_used="static",
                scene_cut=False,
                motion=motion,
            )
        if scene_cut:
            if cfg.strip_on_scene_cut:
                strip = _make_horizontal_strip(aligned_chrono, cfg.max_width)
                return GhostFrameResult(
                    image=strip,
                    mode_used="strip_1x3",
                    scene_cut=True,
                    motion=motion,
                )
            return GhostFrameResult(
                image=aligned_chrono[-1].copy(),
                mode_used="scene_cut_single",
                scene_cut=True,
                motion=motion,
            )

    newest_first = list(reversed(aligned_chrono))
    if cfg.mode == "diff":
        img = _compose_diff_mode(newest_first, cfg, pan_ratio=motion.pan_ratio)
        return GhostFrameResult(
            image=img,
            mode_used="ghost_diff",
            scene_cut=scene_cut,
            motion=motion,
        )

    img = _compose_blend_mode(newest_first, cfg)
    return GhostFrameResult(
        image=img,
        mode_used="ghost_blend",
        scene_cut=scene_cut,
        motion=motion,
    )


def compose_ghost_frame(
    frames_chronological: Sequence[Image.Image],
    config: GhostConfig | None = None,
) -> Image.Image:
    """Compose a single motion-ghosted image from frames ordered oldest -> newest."""
    return compose_ghost_result(frames_chronological, config=config).image


@dataclass
class GhostCompositor:
    """Stateful streaming compositor with adaptive routing and scene-cut handling."""

    config: GhostConfig = field(default_factory=GhostConfig)
    _buffer: deque[Image.Image] = field(default_factory=deque, init=False, repr=False)
    _last_arr: np.ndarray | None = field(default=None, init=False, repr=False)

    def reset(self) -> None:
        """Clear accumulated history frames."""
        self._buffer.clear()
        self._last_arr = None

    def push_with_meta(self, frame: Image.Image) -> GhostFrameResult:
        """Push a new chronological frame and return full GhostFrameResult."""
        prepared = _prepare_frame(frame, self.config.max_width)
        curr_arr = np.asarray(prepared, dtype=np.float32)

        scene_cut = False
        if self._last_arr is not None:
            diff = _frame_diff(self._last_arr, curr_arr)
            if diff >= self.config.scene_cut_threshold:
                scene_cut = True

        # Keep previous frames when emitting a 1x3 strip on scene cut, then reset for subsequent frames.
        self._buffer.append(prepared)
        while len(self._buffer) > self.config.window_size:
            self._buffer.popleft()

        no_resize_cfg = GhostConfig(
            mode=self.config.mode,
            adaptive=self.config.adaptive,
            static_threshold=self.config.static_threshold,
            local_static_threshold=self.config.local_static_threshold,
            scene_cut_threshold=self.config.scene_cut_threshold,
            strip_on_scene_cut=self.config.strip_on_scene_cut,
            weights=self.config.weights,
            blur_radii=self.config.blur_radii,
            enable_tint=self.config.enable_tint,
            oldest_tint_rgb=self.config.oldest_tint_rgb,
            oldest_tint_offset=self.config.oldest_tint_offset,
            diff_threshold=self.config.diff_threshold,
            global_pan_ratio=self.config.global_pan_ratio,
            max_width=None,
            output_format=self.config.output_format,
            jpeg_quality=self.config.jpeg_quality,
        )

        if scene_cut and not (self.config.adaptive and self.config.strip_on_scene_cut):
            # Non-strip mode: drop stale history immediately before composing.
            self._buffer.clear()
            self._buffer.append(prepared)

        result = compose_ghost_result(list(self._buffer), config=no_resize_cfg)
        result.scene_cut = scene_cut or result.scene_cut

        if scene_cut:
            # Reset history after emitting the cut frame so next frame starts clean on the new scene.
            self._buffer.clear()
            self._buffer.append(prepared)

        self._last_arr = curr_arr
        return result

    def push(self, frame: Image.Image) -> tuple[Image.Image, bool]:
        """Push a new chronological frame and return (ghosted_image, scene_cut_detected)."""
        res = self.push_with_meta(frame)
        return res.image, res.scene_cut
