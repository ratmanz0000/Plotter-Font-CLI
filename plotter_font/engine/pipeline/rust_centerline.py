"""Backward-compatible shim: plain Zhang–Suen thinning via the native backend.

The unified Rust library lives in ``native/fontconv``; this module keeps the
historical ``skeletonize_centerline`` entry point and the
``P_PLOTTER_RUST_CENTERLINE`` environment variable working. New code should
import :mod:`.rust_native` instead.
"""

from __future__ import annotations

from ..common.skeleton import _as_binary, skeletonize_binary
from . import rust_native


def skeletonize_centerline(bitmap: list[list[bool]]) -> list[list[int]]:
    """Thin a mask using the configured Rust library or the Python implementation."""
    if not rust_native.enabled():
        return skeletonize_binary(bitmap)
    if not bitmap or not bitmap[0]:
        return []
    return rust_native.zs_thin(_as_binary(bitmap))
