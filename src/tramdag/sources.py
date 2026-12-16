"""Loaders for sources: given inputs outside the DAG, such as images.

A source is a [`SourceNode`][tramdag.spec.SourceNode] of the spec. Its
``load`` reads the input of each ID. The network guide (docs/networks.md)
holds the contract of ``load``.
"""

# %% imports ---------------------------------------------------------------------------
from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

# %% global variables ------------------------------------------------------------------
__all__ = ["load_npy"]


# %% private functions -----------------------------------------------------------------
def _load_npy(path: str, ids: Tensor) -> Tensor:
    """Give the arrays of the IDs from the ``.npy`` file, in the dtype of ``ids``."""
    arrays = np.load(path, mmap_mode="r")[ids.view(-1).long().numpy()]
    return torch.as_tensor(arrays, dtype=ids.dtype)


# %% public functions ------------------------------------------------------------------
def load_npy(path: str | Path) -> partial:
    """Give a loader of the arrays in one ``.npy`` file, indexed by ID.

    The loader opens the file memory-mapped at each call and gives the
    arrays of the IDs, shape ``(n, *array_shape)``, in the dtype of the IDs.

    Parameters
    ----------
    path : str | Path
        The ``.npy`` file of shape ``(n_arrays, ...)``. The loader holds
        its absolute path.

    Returns
    -------
    functools.partial
        ``fn(ids)`` for [`SourceNode`][tramdag.spec.SourceNode]. It
        pickles, so a checkpoint holds it; a YAML file cannot.
    """
    return partial(_load_npy, str(Path(path).absolute()))
