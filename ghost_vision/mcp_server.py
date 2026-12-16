"""MCP Server for Ghost Vision v0.2.0 (supports both mcp 1.x and mcp 2.x).

Returns both JSON metadata (including `motion_hint`) and optional direct
`ImageContent` payloads so Vision-Language Models can see live screen/image
ghost frames in a single tool round-trip.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

from PIL import Image

from .core import (
    GhostConfig,
    VLM_SYSTEM_PROMPT_EN,
    VLM_SYSTEM_PROMPT_ZH,
    compose_ghost_result,
)
from .screen import capture_live_ghost_result
from .video import extract_ghost_frames_from_video


def _import_mcp_server_class():
    """Import MCPServer (mcp>=2.x) with fallback to FastMCP (mcp 1.x)."""
    try:
        from mcp.server.mcpserver import MCPServer  # type: ignore[import-not-found]

        return MCPServer
    except ImportError:
        pass

    try:
        from mcp.server.fastmcp import FastMCP  # type: ignore[import-not-found]

        return FastMCP
    except ImportError as exc:
        raise RuntimeError(
            "MCP server requires the 'mcp' package (1.x or 2.x). "
            "Install with: pip install ghost-vision[mcp]"
        ) from exc


def _build_image_response(payload: dict, image_path: Path, return_image: bool):
    text_json = json.dumps(payload, ensure_ascii=False, indent=2)
    if not return_image:
        return text_json

    try:
        from mcp.types import ImageContent, TextContent  # type: ignore[import-not-found]
    except ImportError:
        return text_json

    raw_bytes = image_path.read_bytes()
    b64_data = base64.b64encode(raw_bytes).decode("ascii")
    suffix = image_path.suffix.lower()
    mime = "image/png" if suffix == ".png" else ("image/webp" if suffix == ".webp" else "image/jpeg")

    return [
        TextContent(type="text", text=text_json),
        ImageContent(type="image", data=b64_data, mimeType=mime),
    ]


def create_server():
    server_cls = _import_mcp_server_class()
    mcp = server_cls("ghost-vision")

    @mcp.tool()
    def get_ghost_vision_prompt(lang: str = "zh") -> str:
        """Return the prompt instruction explaining how to read Ghost Vision 2.0 images."""
        return VLM_SYSTEM_PROMPT_EN if lang.lower().startswith("en") else VLM_SYSTEM_PROMPT_ZH

    @mcp.tool()
    def ghost_from_video(
        video_path: str,
        output_dir: str,
        fps: float = 8.0,
        stride: int = 1,
        max_frames: int = 12,
        seek_mode: str = "auto",
        start_sec: float | None = None,
        end_sec: float | None = None,
        mode: str = "diff",
        adaptive: bool = True,
        enable_tint: bool = False,
        max_width: int = 960,
        ffmpeg_path: str | None = None,
    ) -> str:
        """Extract frames from a video and compose Ghost Vision 2.0 motion frames.

        Automatically uses fast timestamp seeking on long videos to avoid writing thousands of PNGs.
        Returns JSON with generated output paths, per-frame `motion_hint`, and reading guide.
        """
        cfg = GhostConfig(
            mode="blend" if mode == "blend" else "diff",
            adaptive=adaptive,
            enable_tint=enable_tint,
            max_width=max_width if max_width > 0 else None,
        )
        res = extract_ghost_frames_from_video(
            video_path=video_path,
            output_dir=output_dir,
            fps=fps,
            stride=stride,
            max_frames=max_frames if max_frames > 0 else None,
            seek_mode=seek_mode,
            start_sec=start_sec,
            end_sec=end_sec,
            config=cfg,
            ffmpeg_path=ffmpeg_path,
        )
        return json.dumps(
            {
                "video_path": res.video_path,
                "output_dir": res.output_dir,
                "fps": res.fps,
                "fast_seek_used": res.fast_seek_used,
                "raw_frame_count": res.raw_frame_count,
                "output_paths": res.output_paths,
                "scene_cut_indices": res.scene_cut_indices,
                "frames": res.frames_meta,
                "reading_guide": VLM_SYSTEM_PROMPT_ZH,
            },
            ensure_ascii=False,
            indent=2,
        )

    @mcp.tool()
    def ghost_from_images(
        image_paths: list[str],
        output_path: str,
        mode: str = "diff",
        adaptive: bool = True,
        enable_tint: bool = False,
        max_width: int = 960,
        return_image: bool = True,
    ):
        """Compose 1..N chronological images (oldest -> newest) into a Ghost Vision 2.0 image."""
        if not image_paths:
            raise ValueError("image_paths must not be empty.")
        cfg = GhostConfig(
            mode="blend" if mode == "blend" else "diff",
            adaptive=adaptive,
            enable_tint=enable_tint,
            max_width=max_width if max_width > 0 else None,
        )
        imgs = []
        try:
            for p in image_paths:
                imgs.append(Image.open(p).convert("RGB"))
            res = compose_ghost_result(imgs, config=cfg)
        finally:
            for im in imgs:
                im.close()

        out = Path(output_path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        res.image.save(out, format="JPEG", quality=cfg.jpeg_quality, optimize=True)

        payload = {
            "output_path": str(out),
            "source_count": len(image_paths),
            "mode_used": res.mode_used,
            "scene_cut": res.scene_cut,
            "motion_hint": res.motion.hint,
            "motion_detail": res.motion.to_dict(),
            "reading_guide": VLM_SYSTEM_PROMPT_ZH,
        }
        return _build_image_response(payload, out, return_image=return_image)

    @mcp.tool()
    def ghost_capture_screen(
        output_path: str,
        interval_sec: float = 0.25,
        monitor: int = 1,
        mode: str = "diff",
        adaptive: bool = True,
        enable_tint: bool = False,
        max_width: int = 960,
        return_image: bool = True,
    ):
        """Capture 3 consecutive screen frames and return one live Ghost Vision 2.0 snapshot."""
        cfg = GhostConfig(
            mode="blend" if mode == "blend" else "diff",
            adaptive=adaptive,
            enable_tint=enable_tint,
            max_width=max_width if max_width > 0 else None,
        )
        res = capture_live_ghost_result(
            output_path=output_path,
            interval_sec=interval_sec,
            monitor=monitor,
            config=cfg,
        )
        payload = {
            "output_path": res.output_path,
            "interval_sec": interval_sec,
            "mode_used": res.mode_used,
            "scene_cut": res.scene_cut,
            "motion_hint": res.motion_hint,
            "motion_detail": res.motion_detail,
            "reading_guide": VLM_SYSTEM_PROMPT_ZH,
        }
        return _build_image_response(payload, Path(res.output_path), return_image=return_image)

    return mcp


def main() -> None:
    server = create_server()
    server.run()


if __name__ == "__main__":
    main()
