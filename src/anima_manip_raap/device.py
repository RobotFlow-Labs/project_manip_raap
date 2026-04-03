"""Runtime backend detection for local Mac development and later CUDA training."""

from __future__ import annotations

import os


def get_backend() -> str:
    requested = os.environ.get("ANIMA_BACKEND", "auto").lower()
    if requested != "auto":
        return requested

    try:
        import mlx.core as mx  # noqa: F401
    except ImportError:
        pass
    else:
        return "mlx"

    try:
        import torch
    except ImportError:
        return "cpu"

    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
