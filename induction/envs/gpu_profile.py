"""Unified AMD/NVIDIA runtime profile for RoboTwin environments.

Use one switch:

    ROBOTWIN_GPU_PROFILE=auto|amd|nvidia

AMD selects MPLib + SAPIEN's default rasterizer. NVIDIA selects CuRobo (when
available) + ray tracing.  Fine-grained ``ROBOTWIN_PLANNER_BACKEND``,
``ROBOTWIN_CAMERA_SHADER`` and ``ROBOTWIN_RT_*`` variables remain available as
explicit overrides.
"""
from __future__ import annotations

import os

_VALID_PROFILES = {"auto", "amd", "nvidia"}
_PROFILE_ALIASES = {
    "rocm": "amd",
    "hip": "amd",
    "cuda": "nvidia",
}


def _normalize_profile(value: str | None) -> str:
    raw = str(value if value is not None else os.environ.get("ROBOTWIN_GPU_PROFILE", "auto")).strip().lower()
    return _PROFILE_ALIASES.get(raw, raw or "auto")


def resolve_gpu_profile(profile: str | None = None) -> str:
    """Resolve ``auto`` to ``amd`` or ``nvidia`` at runtime."""
    raw = _normalize_profile(profile)
    if raw not in _VALID_PROFILES:
        raise ValueError(
            f"Unsupported ROBOTWIN_GPU_PROFILE={raw!r}; expected auto, amd, or nvidia"
        )
    if raw != "auto":
        return raw

    try:
        import torch
        if getattr(torch.version, "hip", None):
            return "amd"
        if getattr(torch.version, "cuda", None) and torch.cuda.is_available():
            return "nvidia"
    except Exception:
        pass
    if os.path.exists("/dev/kfd"):
        return "amd"
    return "nvidia"


def default_planner_backend(profile: str | None = None) -> str:
    """Return the default planner for the active GPU profile."""
    explicit = os.environ.get("ROBOTWIN_PLANNER_BACKEND", "").strip().lower()
    if explicit and explicit != "auto":
        return explicit
    return "mplib" if resolve_gpu_profile(profile) == "amd" else "curobo"


def default_camera_shader(profile: str | None = None) -> str:
    """Return the default SAPIEN camera shader for the active GPU profile."""
    explicit = os.environ.get("ROBOTWIN_CAMERA_SHADER", "").strip().lower()
    if explicit:
        return explicit
    return "default" if resolve_gpu_profile(profile) == "amd" else "rt"
