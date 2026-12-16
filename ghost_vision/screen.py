"""Real-time screen / region burst capture into a single motion-ghosted image."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from .core import GhostCompositor, GhostConfig, GhostFrameResult


@dataclass
class ScreenGhostResult:
    """Result returned by live screen burst capture."""

    output_path: str
    mode_used: str
    scene_cut: bool
    motion_hint: str
    motion_detail: dict


def capture_live_ghost_result(
    output_path: str | Path,
    interval_sec: float = 0.25,
    monitor: int = 1,
    region: tuple[int, int, int, int] | None = None,
    config: GhostConfig | None = None,
) -> ScreenGhostResult:
    """Capture N consecutive screen frames and compose one motion-ghosted snapshot with metadata."""
    try:
        import mss
    except ImportError as exc:
        raise RuntimeError(
            "Screen capture requires 'mss'. Install it with: pip install ghost-vision[screen]"
        ) from exc

    if interval_sec < 0:
        raise ValueError("interval_sec must be >= 0.")

    cfg = config or GhostConfig()
    compositor = GhostCompositor(config=cfg)
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    any_cut = False
    last_res: GhostFrameResult | None = None

    with mss.mss() as sct:
        if region is not None:
            left, top, width, height = region
            grab_area = {"left": left, "top": top, "width": width, "height": height}
        else:
            if monitor < 0 or monitor >= len(sct.monitors):
                raise ValueError(
                    f"Invalid monitor index {monitor}; available: 0..{len(sct.monitors) - 1}"
                )
            grab_area = sct.monitors[monitor]

        for i in range(cfg.window_size):
            t0 = time.perf_counter()
            raw = sct.grab(grab_area)
            img = Image.frombytes("RGB", raw.size, raw.rgb)
            last_res = compositor.push_with_meta(img)
            any_cut = any_cut or last_res.scene_cut

            if i < cfg.window_size - 1 and interval_sec > 0:
                elapsed = time.perf_counter() - t0
                sleep_time = interval_sec - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

    assert last_res is not None
    fmt = cfg.output_format.upper()
    if fmt in {"JPG", "JPEG"}:
        last_res.image.save(out, format="JPEG", quality=cfg.jpeg_quality, optimize=True)
    else:
        last_res.image.save(out, format=fmt)

    return ScreenGhostResult(
        output_path=str(out),
        mode_used=last_res.mode_used,
        scene_cut=any_cut,
        motion_hint=last_res.motion.hint,
        motion_detail=last_res.motion.to_dict(),
    )


def capture_live_ghost(
    output_path: str | Path,
    interval_sec: float = 0.25,
    monitor: int = 1,
    region: tuple[int, int, int, int] | None = None,
    config: GhostConfig | None = None,
) -> tuple[str, bool]:
    """Backwards-compatible wrapper returning (saved_path, scene_cut_detected)."""
    res = capture_live_ghost_result(
        output_path=output_path,
        interval_sec=interval_sec,
        monitor=monitor,
        region=region,
        config=config,
    )
    return res.output_path, res.scene_cut
