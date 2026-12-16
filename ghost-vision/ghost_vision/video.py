"""Video frame extraction and temporal motion-ghosting pipeline (via FFmpeg)."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from .core import GhostCompositor, GhostConfig


@dataclass
class VideoGhostResult:
    """Result summary for video ghost-frame extraction."""

    video_path: str
    output_dir: str
    fps: float
    raw_frame_count: int
    output_paths: list[str] = field(default_factory=list)
    scene_cut_indices: list[int] = field(default_factory=list)


def _resolve_ffmpeg(ffmpeg_path: str | None = None) -> str:
    candidate = ffmpeg_path or shutil.which("ffmpeg")
    if not candidate:
        raise RuntimeError(
            "FFmpeg executable not found in PATH. Please install FFmpeg or pass --ffmpeg-path."
        )
    return candidate


def _save_image(img: Image.Image, path: Path, config: GhostConfig) -> None:
    fmt = config.output_format.upper()
    if fmt in {"JPG", "JPEG"}:
        img.save(path, format="JPEG", quality=config.jpeg_quality, optimize=True)
    else:
        img.save(path, format=fmt)


def extract_ghost_frames_from_video(
    video_path: str | Path,
    output_dir: str | Path,
    fps: float = 8.0,
    stride: int = 1,
    max_frames: int | None = None,
    config: GhostConfig | None = None,
    ffmpeg_path: str | None = None,
) -> VideoGhostResult:
    """Extract frames from a video and render temporal motion-ghosted images.

    Args:
        video_path: Input video file path.
        output_dir: Directory where composed ghost images will be saved.
        fps: Frame extraction rate passed to FFmpeg (default 8.0 fps = 0.125s/frame).
        stride: Save 1 ghost image every `stride` extracted frames (default 1).
        max_frames: Optional cap on saved ghost images (evenly subsampled if exceeded).
        config: Optional GhostConfig.
        ffmpeg_path: Optional explicit path to ffmpeg binary.
    """
    src = Path(video_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Video file not found: {src}")

    if fps <= 0:
        raise ValueError("fps must be positive.")
    if stride < 1:
        raise ValueError("stride must be >= 1.")

    cfg = config or GhostConfig()
    ffmpeg_bin = _resolve_ffmpeg(ffmpeg_path)
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ext = "jpg" if cfg.output_format.upper() in {"JPG", "JPEG"} else cfg.output_format.lower()

    with tempfile.TemporaryDirectory(prefix="ghost_vision_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        vf_filters = [f"fps={fps}"]
        if cfg.max_width and cfg.max_width > 0:
            vf_filters.append(f"scale='min({cfg.max_width},iw)':-2")

        cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-vf",
            ",".join(vf_filters),
            str(tmp_path / "raw_%06d.png"),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg failed (code {proc.returncode}): {proc.stderr.strip()}")

        raw_files = sorted(tmp_path.glob("raw_*.png"))
        if not raw_files:
            raise RuntimeError(f"FFmpeg extracted 0 frames from {src}")

        compositor = GhostCompositor(config=cfg)
        candidates: list[tuple[int, Image.Image]] = []
        scene_cuts: list[int] = []

        for idx, frame_file in enumerate(raw_files):
            with Image.open(frame_file) as im:
                ghost_img, is_cut = compositor.push(im)
            if is_cut:
                scene_cuts.append(idx)
            # Start emitting once we have either a full window or right after a scene cut,
            # or if the video itself is shorter than window_size.
            if idx % stride == 0 and (
                idx >= cfg.window_size - 1 or is_cut or len(raw_files) < cfg.window_size
            ):
                candidates.append((idx, ghost_img))

        # Fallback in case stride skipped everything on a very short clip.
        if not candidates:
            with Image.open(raw_files[-1]) as im:
                ghost_img, _ = compositor.push(im)
            candidates.append((len(raw_files) - 1, ghost_img))

        if max_frames and max_frames > 0 and len(candidates) > max_frames:
            # Evenly subsample across the timeline while preserving first and last.
            if max_frames == 1:
                selected = [candidates[-1]]
            else:
                step = (len(candidates) - 1) / float(max_frames - 1)
                selected = [candidates[int(round(i * step))] for i in range(max_frames)]
        else:
            selected = candidates

        output_paths: list[str] = []
        for out_idx, (raw_idx, img) in enumerate(selected, start=1):
            ts_ms = int(round((raw_idx / fps) * 1000))
            out_file = out_dir / f"ghost_{out_idx:04d}_{ts_ms:07d}ms.{ext}"
            _save_image(img, out_file, cfg)
            output_paths.append(str(out_file))

    return VideoGhostResult(
        video_path=str(src),
        output_dir=str(out_dir),
        fps=fps,
        raw_frame_count=len(raw_files),
        output_paths=output_paths,
        scene_cut_indices=scene_cuts,
    )
