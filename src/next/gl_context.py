"""
Process-wide shared single-sampled Pyrender OffscreenRenderer manager.

Pyrender's EGL platform calls `eglTerminate` when any `OffscreenRenderer.delete()` is invoked,
which invalidates every other active `OffscreenRenderer` in the same process (`EGL_BAD_CONTEXT`,
err 12294). Sharing one single-sampled offscreen renderer and resizing its viewport on demand
allows `CustomObjectRenderer`, `SpecularTemplateRenderer`, and `SyntheticTabletopCamera` to
coexist cleanly in the same process without ever triggering EGL teardown errors.
"""
import os
from typing import Tuple

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import pyrender

from src.pose.render import disable_msaa

_SHARED_RENDERER = None
_SHARED_HW = None


def get_shared_offscreen_renderer(hw: Tuple[int, int]) -> pyrender.OffscreenRenderer:
    """Return the single process-wide single-sampled OffscreenRenderer resized to `(H, W)`."""
    global _SHARED_RENDERER, _SHARED_HW
    disable_msaa()
    H, W = int(hw[0]), int(hw[1])
    if _SHARED_RENDERER is None:
        _SHARED_RENDERER = pyrender.OffscreenRenderer(W, H)
        _SHARED_HW = (H, W)
    elif _SHARED_HW != (H, W):
        _SHARED_RENDERER.viewport_width = W
        _SHARED_RENDERER.viewport_height = H
        _SHARED_HW = (H, W)
    return _SHARED_RENDERER


def reset_shared_offscreen_renderer(delete: bool = False) -> None:
    """Clear the cached shared offscreen renderer reference (e.g. after external EGL teardown)."""
    global _SHARED_RENDERER, _SHARED_HW
    if delete and _SHARED_RENDERER is not None:
        try:
            _SHARED_RENDERER.delete()
        except Exception:
            pass
    _SHARED_RENDERER = None
    _SHARED_HW = None
