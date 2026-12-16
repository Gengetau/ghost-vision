"""Ghost Vision: Temporal motion-ghosting for Vision-Language Models."""

from .core import (
    GhostCompositor,
    GhostConfig,
    GhostFrameResult,
    MotionAnalysis,
    VLM_SYSTEM_PROMPT_EN,
    VLM_SYSTEM_PROMPT_ZH,
    analyze_motion,
    compose_ghost_frame,
    compose_ghost_result,
)
from .video import VideoGhostResult, extract_ghost_frames_from_video

__all__ = [
    "GhostConfig",
    "GhostCompositor",
    "GhostFrameResult",
    "MotionAnalysis",
    "analyze_motion",
    "compose_ghost_frame",
    "compose_ghost_result",
    "extract_ghost_frames_from_video",
    "VideoGhostResult",
    "VLM_SYSTEM_PROMPT_ZH",
    "VLM_SYSTEM_PROMPT_EN",
]

__version__ = "0.2.0"
