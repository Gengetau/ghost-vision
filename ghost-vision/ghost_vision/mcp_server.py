"""MCP Server for Ghost Vision (compatible with Antigravity, Claude, Cursor, DSH, etc.)."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from .core import (
    GhostConfig,
    VLM_SYSTEM_PROMPT_EN,
    VLM_SYSTEM_PROMPT_ZH,
    compose_ghost_frame,
)
from .screen import capture_live_ghost
from .video import extract_ghost_frames_from_video


def create_server():
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise RuntimeError(
            "MCP server requires the 'mcp' package. Install with: pip install ghost-vision[mcp]"
        ) from exc

    mcp = FastMCP("ghost-vision")

    @mcp.tool()
    def get_ghost_vision_prompt(lang: str = "zh") -> str:
        """Return the prompt instruction explaining how to read 3-frame motion-ghosted images."""
        return VLM_SYSTEM_PROMPT_EN if lang.lower().startswith("en") else VLM_SYSTEM_PROMPT_ZH

    @mcp.tool()
    def ghost_from_video(
        video_path: str,
        output_dir: str,
        fps: float = 8.0,
        stride: int = 1,
        max_frames: int = 12,
        enable_tint: bool = False,
        max_width: int = 960,
        ffmpeg_path: str | None = None,
    ) -> str:
        """Extract frames from a video and compose 3-frame motion-ghosted images (55%/30%/15%).

        Returns JSON with generated output paths, scene cut indices, and reading guide.
        """
        cfg = GhostConfig(
            enable_tint=enable_tint,
            max_width=max_width if max_width > 0 else None,
        )
        res = extract_ghost_frames_from_video(
            video_path=video_path,
            output_dir=output_dir,
            fps=fps,
            stride=stride,
            max_frames=max_frames if max_frames > 0 else None,
            config=cfg,
            ffmpeg_path=ffmpeg_path,
        )
        return json.dumps(
            {
                "video_path": res.video_path,
                "output_dir": res.output_dir,
                "fps": res.fps,
                "raw_frame_count": res.raw_frame_count,
                "output_paths": res.output_paths,
                "scene_cut_indices": res.scene_cut_indices,
                "reading_guide": VLM_SYSTEM_PROMPT_ZH,
            },
            ensure_ascii=False,
            indent=2,
        )

    @mcp.tool()
    def ghost_from_images(
        image_paths: list[str],
        output_path: str,
        enable_tint: bool = False,
        max_width: int = 960,
    ) -> str:
        """Compose 1..N chronological images (oldest -> newest) into a single motion-ghosted image."""
        if not image_paths:
            raise ValueError("image_paths must not be empty.")
        cfg = GhostConfig(
            enable_tint=enable_tint,
            max_width=max_width if max_width > 0 else None,
        )
        imgs = []
        try:
            for p in image_paths:
                imgs.append(Image.open(p).convert("RGB"))
            composed = compose_ghost_frame(imgs, config=cfg)
        finally:
            for im in imgs:
                im.close()

        out = Path(output_path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        composed.save(out, format="JPEG", quality=cfg.jpeg_quality, optimize=True)
        return json.dumps(
            {
                "output_path": str(out),
                "source_count": len(image_paths),
                "reading_guide": VLM_SYSTEM_PROMPT_ZH,
            },
            ensure_ascii=False,
            indent=2,
        )

    @mcp.tool()
    def ghost_capture_screen(
        output_path: str,
        interval_sec: float = 0.25,
        monitor: int = 1,
        enable_tint: bool = False,
        max_width: int = 960,
    ) -> str:
        """Capture 3 consecutive screen frames and compose one live motion-ghosted snapshot."""
        cfg = GhostConfig(
            enable_tint=enable_tint,
            max_width=max_width if max_width > 0 else None,
        )
        saved, is_cut = capture_live_ghost(
            output_path=output_path,
            interval_sec=interval_sec,
            monitor=monitor,
            config=cfg,
        )
        return json.dumps(
            {
                "output_path": saved,
                "interval_sec": interval_sec,
                "scene_cut_reset": is_cut,
                "reading_guide": VLM_SYSTEM_PROMPT_ZH,
            },
            ensure_ascii=False,
            indent=2,
        )

    return mcp


def main() -> None:
    server = create_server()
    server.run()


if __name__ == "__main__":
    main()
