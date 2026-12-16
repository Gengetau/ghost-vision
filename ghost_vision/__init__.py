"""Ghost Vision: 3-frame temporal motion-ghosting for Vision-Language Models."""

from .core import (
    GhostCompositor,
    GhostConfig,
    VLM_SYSTEM_PROMPT_EN,
    VLM_SYSTEM_PROMPT_ZH,
    compose_ghost_frame,
)
from .video import VideoGhostResult, extract_ghost_frames_from_video

__all__ = [
    "GhostConfig",
    "GhostCompositor",
    "compose_ghost_frame",
    "extract_ghost_frames_from_video",
    "VideoGhostResult",
    "VLM_SYSTEM_PROMPT_ZH",
    "VLM_SYSTEM_PROMPT_EN",
]

__version__ = "0.1.0"
