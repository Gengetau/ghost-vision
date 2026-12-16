"""Core 3-frame temporal motion-ghosting compositor.

Encodes short-horizon motion (direction, trajectory, speed) into a single static
image by blending consecutive frames with decaying opacity and increasing blur:
- Top layer (55%, sharp): current / newest frame ("新来的")
- Middle layer (30%, slight blur): previous frame ("还在的")
- Bottom layer (15%, blurred): oldest frame ("走掉的")
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from PIL import Image, ImageFilter

VLM_SYSTEM_PROMPT_ZH = (
    "你看到的图片经过了「三帧时序残影（Ghost Vision）」叠加处理，用来在单张图里表达连续动作：\n"
    "- 最清晰、最实的主体（权重 55%）是「当前最新帧」（新来的）；\n"
    "- 半透明的中层（权重 30%）是「上一瞬间」（还在的）；\n"
    "- 最淡且带有虚化的底层残影（权重 15%）是「更早的位置」（走掉的）。\n"
    "请顺着「虚化残影 -> 半透明 -> 清晰实体」的方向来判断物体移动轨迹、视角转向或动作变化，不要把残影误判成多个独立物体。"
)

VLM_SYSTEM_PROMPT_EN = (
    "This image uses 3-frame temporal motion-ghosting (Ghost Vision) to encode motion into a single frame:\n"
    "- Sharpest, most solid layer (55%): current / newest frame (present);\n"
    "- Semi-transparent middle layer (30%): previous moment;\n"
    "- Faintest, blurred ghost layer (15%): oldest position (past).\n"
    "Read motion direction and trajectory from blurred ghost -> middle -> sharp solid. "
    "Do not treat ghost trails as separate duplicate objects."
)


@dataclass
class GhostConfig:
    """Configuration for temporal motion-ghosting."""

    # Weights ordered from NEWEST to OLDEST (default: 55% / 30% / 15%).
    weights: tuple[float, ...] = (0.55, 0.30, 0.15)
    # Gaussian blur radius ordered from NEWEST to OLDEST (only softly blur the oldest ghost).
    blur_radii: tuple[float, ...] = (0.0, 0.0, 1.2)
    # Optional RGB gain & additive lift applied to the oldest frame (gentle cool shift).
    enable_tint: bool = False
    oldest_tint_rgb: tuple[float, float, float] = (0.92, 1.0, 1.12)
    oldest_tint_offset: tuple[float, float, float] = (0.0, 0.0, 6.0)
    # Mean absolute normalized pixel difference [0, 1] above which a hard scene cut is triggered.
    scene_cut_threshold: float = 0.32
    # Resize frame width if larger than max_width (None or <=0 disables resizing).
    max_width: int | None = 960
    # Output image encoding settings.
    output_format: str = "JPEG"
    jpeg_quality: int = 85

    def __post_init__(self) -> None:
        if not self.weights or any(w < 0 for w in self.weights) or sum(self.weights) <= 0:
            raise ValueError("weights must contain non-negative numbers with a positive sum.")
        if len(self.blur_radii) < len(self.weights):
            # Pad missing blur radii with the last specified value.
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


def compose_ghost_frame(
    frames_chronological: Sequence[Image.Image],
    config: GhostConfig | None = None,
) -> Image.Image:
    """Compose a single motion-ghosted image from frames ordered oldest -> newest.

    Args:
        frames_chronological: Sequence of PIL Images from oldest to newest.
            Only the last `config.window_size` frames are used.
        config: Optional GhostConfig; uses default 55/30/15 3-frame setup if omitted.

    Returns:
        Composed RGB PIL Image.
    """
    if not frames_chronological:
        raise ValueError("frames_chronological must contain at least one image.")

    cfg = config or GhostConfig()
    recent = list(frames_chronological[-cfg.window_size :])
    # Reverse so index 0 is newest (matches cfg.weights & cfg.blur_radii).
    newest_first = list(reversed(recent))

    prepared = [_prepare_frame(f, cfg.max_width) for f in newest_first]
    target_size = prepared[0].size
    # Ensure identical dimensions in case caller passed mismatched image sizes.
    aligned = [
        img if img.size == target_size else img.resize(target_size, Image.Resampling.LANCZOS)
        for img in prepared
    ]

    active_weights = np.asarray(cfg.weights[: len(aligned)], dtype=np.float32)
    active_weights = active_weights / np.sum(active_weights)

    acc = np.zeros((target_size[1], target_size[0], 3), dtype=np.float32)
    oldest_idx = len(aligned) - 1

    for idx, img in enumerate(aligned):
        blur_r = cfg.blur_radii[idx]
        layer_img = img.filter(ImageFilter.GaussianBlur(radius=blur_r)) if blur_r > 0 else img
        arr = np.asarray(layer_img, dtype=np.float32)
        if cfg.enable_tint and idx == oldest_idx and len(aligned) > 1:
            arr = _apply_tint(arr, cfg.oldest_tint_rgb, cfg.oldest_tint_offset)
        acc += arr * active_weights[idx]

    out = np.clip(np.rint(acc), 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


@dataclass
class GhostCompositor:
    """Stateful streaming compositor with automatic hard scene-cut reset."""

    config: GhostConfig = field(default_factory=GhostConfig)
    _buffer: deque[Image.Image] = field(default_factory=deque, init=False, repr=False)
    _last_arr: np.ndarray | None = field(default=None, init=False, repr=False)

    def reset(self) -> None:
        """Clear accumulated history frames."""
        self._buffer.clear()
        self._last_arr = None

    def push(self, frame: Image.Image) -> tuple[Image.Image, bool]:
        """Push a new chronological frame and return (ghosted_image, scene_cut_detected)."""
        prepared = _prepare_frame(frame, self.config.max_width)
        curr_arr = np.asarray(prepared, dtype=np.float32)

        scene_cut = False
        if self._last_arr is not None:
            diff = _frame_diff(self._last_arr, curr_arr)
            if diff >= self.config.scene_cut_threshold:
                self.reset()
                scene_cut = True

        self._buffer.append(prepared)
        while len(self._buffer) > self.config.window_size:
            self._buffer.popleft()
        self._last_arr = curr_arr

        # Already resized, so avoid double-resizing inside compose_ghost_frame.
        no_resize_cfg = GhostConfig(
            weights=self.config.weights,
            blur_radii=self.config.blur_radii,
            enable_tint=self.config.enable_tint,
            oldest_tint_rgb=self.config.oldest_tint_rgb,
            oldest_tint_offset=self.config.oldest_tint_offset,
            scene_cut_threshold=self.config.scene_cut_threshold,
            max_width=None,
            output_format=self.config.output_format,
            jpeg_quality=self.config.jpeg_quality,
        )
        composed = compose_ghost_frame(list(self._buffer), config=no_resize_cfg)
        return composed, scene_cut
