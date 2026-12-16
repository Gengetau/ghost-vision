"""Real-time screen / region burst capture into a single motion-ghosted image."""

from __future__ import annotations

import time
from pathlib import Path

from PIL import Image

from .core import GhostCompositor, GhostConfig


def capture_live_ghost(
    output_path: str | Path,
    interval_sec: float = 0.25,
    monitor: int = 1,
    region: tuple[int, int, int, int] | None = None,
    config: GhostConfig | None = None,
) -> tuple[str, bool]:
    """Capture N consecutive screen frames and compose one motion-ghosted snapshot.

    Args:
        output_path: Destination image path.
        interval_sec: Delay between captures in seconds (default 0.25s).
        monitor: 1-based monitor index (used when `region` is None).
        region: Optional (left, top, width, height) capture rectangle in screen pixels.
        config: Optional GhostConfig (defaults to 3 frames: 55% / 30% / 15%).

    Returns:
        (saved_path, scene_cut_detected)
    """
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
    composed: Image.Image | None = None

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
            composed, is_cut = compositor.push(img)
            any_cut = any_cut or is_cut

            if i < cfg.window_size - 1 and interval_sec > 0:
                elapsed = time.perf_counter() - t0
                sleep_time = interval_sec - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

    assert composed is not None
    fmt = cfg.output_format.upper()
    if fmt in {"JPG", "JPEG"}:
        composed.save(out, format="JPEG", quality=cfg.jpeg_quality, optimize=True)
    else:
        composed.save(out, format=fmt)

    return str(out), any_cut
