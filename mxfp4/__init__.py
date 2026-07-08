from __future__ import annotations

from importlib import import_module
from typing import Tuple

import torch


def _extension():
    try:
        return import_module("mxfp4_cuda")
    except ImportError as exc:
        raise ImportError(
            "mxfp4_cuda is not built. Install with `python setup.py develop` or "
            "`pip install -e .` on a CUDA/Hopper system."
        ) from exc


def fused_rht_mxfp4_quant(
    x: torch.Tensor, seed: int = 0, philox_offset: int = 0
) -> Tuple[torch.Tensor, torch.Tensor]:
    return _extension().fused_rht_mxfp4_quant(x, int(seed), int(philox_offset))


__all__ = ["fused_rht_mxfp4_quant"]
