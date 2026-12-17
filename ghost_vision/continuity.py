"""Video helpers for trajectory frames and cut-continuity reports (via FFmpeg).

- `trajectory_from_video`: one trajectory image for the burst that starts at a timestamp.
- `detect_cuts`: hard-cut timestamps using FFmpeg's scene score.
- `continuity_report`: for every cut, a side-by-side A|B trajectory image plus a verdict on
  whether motion direction and speed carry across the cut.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from .core import GhostConfig
from .trajectory import (
    CutContinuityResult,
    TrackConfig,
    TrajectoryResult,
    compare_cut,
    compose_trajectory,
)
from .video import _probe_duration_sec, _resolve_ffmpeg, _save_image

_PTS_RE = re.compile(r"pts_time:\s*([0-9.]+)")


@dataclass
class ContinuityReport:
    """Summary of every analysed cut in a video."""

    video_path: str
    output_dir: str
    fps: float
    frames_per_side: int
    cut_count: int
    cuts: list[dict] = field(default_factory=list)
    output_paths: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "video_path": self.video_path,
            "output_dir": self.output_dir,
            "fps": self.fps,
            "frames_per_side": self.frames_per_side,
            "cut_count": self.cut_count,
            "analysed": len(self.cuts),
            "cuts": self.cuts,
            "output_paths": self.output_paths,
        }


def extract_burst(
    video_path: str | Path,
    start_sec: float,
    frame_count: int,
    fps: float = 12.0,
    max_width: int | None = 960,
    ffmpeg_path: str | None = None,
) -> list[Image.Image]:
    """Decode `frame_count` consecutive frames at `fps` starting from `start_sec`."""
    src = Path(video_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Video file not found: {src}")
    if fps <= 0 or frame_count < 1:
        raise ValueError("fps must be positive and frame_count >= 1.")
    ffmpeg_bin = _resolve_ffmpeg(ffmpeg_path)
    filters = [f"fps={fps}"]
    if max_width and max_width > 0:
        filters.append(f"scale='min({max_width},iw)':-2")

    with tempfile.TemporaryDirectory(prefix="ghost_vision_burst_") as tmp_dir:
        cmd = [
            ffmpeg_bin, "-hide_banner", "-loglevel", "error",
            "-ss", f"{max(0.0, start_sec):.3f}", "-i", str(src),
            "-vf", ",".join(filters), "-frames:v", str(frame_count),
            str(Path(tmp_dir) / "f_%03d.png"),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg failed (code {proc.returncode}): {proc.stderr.strip()}")
        frames: list[Image.Image] = []
        for path in sorted(Path(tmp_dir).glob("f_*.png")):
            with Image.open(path) as im:
                frames.append(im.convert("RGB"))
    return frames


def trajectory_from_video(
    video_path: str | Path,
    output_path: str | Path,
    at_sec: float = 0.0,
    frame_count: int = 6,
    fps: float = 12.0,
    config: GhostConfig | None = None,
    track_config: TrackConfig | None = None,
    ffmpeg_path: str | None = None,
    annotate: bool = True,
) -> TrajectoryResult:
    """Write one trajectory image for the burst of `frame_count` frames starting at `at_sec`."""
    if frame_count < 3:
        raise ValueError("frame_count must be >= 3 (direction needs at least 3 frames).")
    cfg = config or GhostConfig()
    frames = extract_burst(video_path, at_sec, frame_count, fps, cfg.max_width, ffmpeg_path)
    if len(frames) < 3:
        raise ValueError(
            f"Only {len(frames)} frame(s) available at {at_sec}s (need at least 3); "
            "the timestamp is at or beyond the end of the video."
        )
    result = compose_trajectory(frames, cfg, track_config, annotate=annotate)
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    _save_image(result.image, out, cfg)
    return result


def detect_cuts(
    video_path: str | Path,
    scene_threshold: float = 0.3,
    ffmpeg_path: str | None = None,
) -> list[float]:
    """Return timestamps (seconds) of hard cuts using FFmpeg's scene-change score."""
    src = Path(video_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Video file not found: {src}")
    if not 0.0 < scene_threshold < 1.0:
        raise ValueError("scene_threshold must be between 0 and 1.")
    ffmpeg_bin = _resolve_ffmpeg(ffmpeg_path)
    cmd = [
        ffmpeg_bin, "-hide_banner", "-loglevel", "info", "-i", str(src), "-an",
        "-vf", f"scale=320:-2,select='gt(scene,{scene_threshold})',showinfo",
        "-f", "null", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed (code {proc.returncode}): {proc.stderr.strip()[-400:]}")
    times = [float(m.group(1)) for line in proc.stderr.splitlines() if "showinfo" in line for m in _PTS_RE.finditer(line)]
    return sorted(set(round(t, 3) for t in times))


_CUT_JUMP = 0.06


def _frame_jumps(frames: list[Image.Image]) -> list[float]:
    """Mean abs difference between consecutive frames of a burst (thumbnail scale, [0, 1])."""
    small = [np.asarray(f.resize((64, 36), Image.Resampling.BILINEAR), dtype=np.float32) for f in frames]
    return [float(np.mean(np.abs(small[i] - small[i - 1]))) / 255.0 for i in range(1, len(small))]


def _split_at_cut(
    frames: list[Image.Image], expected_index: int, frames_per_side: int
) -> tuple[list[Image.Image], list[Image.Image], float]:
    """Split a burst into (frames before the cut, frames after it, size of the jump).

    The cut is the strong jump closest to where the detector said it is, not simply the
    biggest jump in the burst: two cuts can lie within the same half second. Each side is
    then trimmed so that it never reaches across a neighbouring cut.
    """
    jumps = _frame_jumps(frames)
    if not jumps:
        return [], [], 0.0
    strong = [i for i, j in enumerate(jumps) if j >= _CUT_JUMP]
    if not strong:
        return [], [], max(jumps)
    idx = min(strong, key=lambda i: (abs(i + 1 - expected_index), -jumps[i]))
    split = idx + 1
    # A neighbouring cut is a jump of comparable size; ordinary motion is far smaller.
    other = max(_CUT_JUMP, 0.5 * jumps[idx])
    lo = split - 1
    while lo > 0 and split - lo < frames_per_side and jumps[lo - 1] < other:
        lo -= 1
    hi = split + 1
    while hi < len(frames) and hi - split < frames_per_side and jumps[hi - 1] < other:
        hi += 1
    return frames[lo:split], frames[split:hi], jumps[idx]


def continuity_report(
    video_path: str | Path,
    output_dir: str | Path,
    frames_per_side: int = 5,
    fps: float = 12.0,
    scene_threshold: float = 0.3,
    max_cuts: int | None = 12,
    config: GhostConfig | None = None,
    track_config: TrackConfig | None = None,
    ffmpeg_path: str | None = None,
) -> ContinuityReport:
    """Analyse motion continuity across every hard cut of a video.

    For each cut, `frames_per_side` frames before and after it (sampled at `fps`) are
    turned into a side-by-side A|B trajectory image saved to `output_dir`.
    """
    if frames_per_side < 3:
        raise ValueError("frames_per_side must be >= 3 (direction needs at least 3 frames).")
    src = Path(video_path).expanduser().resolve()
    cfg = config or GhostConfig()
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = "jpg" if cfg.output_format.upper() in {"JPG", "JPEG"} else cfg.output_format.lower()

    cut_times = detect_cuts(src, scene_threshold, ffmpeg_path)
    duration = _probe_duration_sec(src, _resolve_ffmpeg(ffmpeg_path))
    selected = cut_times if not (max_cuts and max_cuts > 0) else cut_times[:max_cuts]
    report = ContinuityReport(
        video_path=str(src), output_dir=str(out_dir), fps=fps,
        frames_per_side=frames_per_side, cut_count=len(cut_times),
    )
    side_w = cfg.max_width if (cfg.max_width and cfg.max_width > 0) else 1280
    span = (frames_per_side + 1) / fps

    for number, t_cut in enumerate(selected, start=1):
        entry: dict = {"index": number, "cut_sec": round(t_cut, 3)}
        start = max(0.0, t_cut - span)
        if duration is not None and start >= duration:
            continue
        burst = extract_burst(src, start, 2 * (frames_per_side + 1), fps, side_w, ffmpeg_path)
        expected = int(round((t_cut - start) * fps))
        before, after, jump = _split_at_cut(burst, expected, frames_per_side)
        if jump < _CUT_JUMP or len(before) < 3 or len(after) < 3:
            entry.update({"skipped": True, "reason": "切点前后同一镜头内的可用帧不足 3 帧（镜头太短或贴近片头片尾）"})
            report.cuts.append(entry)
            continue

        result: CutContinuityResult = compare_cut(before, after, cfg, track_config)
        out_file = out_dir / f"cut_{number:03d}_{int(round(t_cut * 1000)):07d}ms.{ext}"
        _save_image(result.image, out_file, cfg)
        entry.update({"path": str(out_file), **result.to_dict()})
        report.cuts.append(entry)
        report.output_paths.append(str(out_file))
    return report
