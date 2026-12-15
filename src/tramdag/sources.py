"""Sources: given inputs outside the DAG, such as images, that a term reads.

A source is a spec entry next to the modelled nodes. It is not in the
likelihood, and the flow never samples or abducts it. Every query reads it
from the data frame and holds it fixed. A ``CI`` or a ``CS`` names it as a
parent, and its network gets ``load(ids)`` of the source column. The network
guide (docs/networks.md) holds the contract of ``load``. The model guide
(docs/model.md) says what a query then means.
"""

# %% imports ---------------------------------------------------------------------------
from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

# %% global variables ------------------------------------------------------------------
__all__ = ["SourceNode", "load_npy"]


# %% private functions -----------------------------------------------------------------
def _load_npy(path: str, ids: Tensor) -> Tensor:
    """Give the arrays of the IDs from the ``.npy`` file, in the dtype of ``ids``."""
    arrays = np.load(path, mmap_mode="r")[ids.view(-1).long().numpy()]
    return torch.as_tensor(arrays, dtype=ids.dtype)


def _identify(fn: Callable) -> object:
    """Give what makes two loaders equal: a ``partial`` by its parts."""
    if isinstance(fn, partial):
        return fn.func, fn.args, fn.keywords
    return fn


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
        ``fn(ids)`` for [`SourceNode`][tramdag.sources.SourceNode]. It
        pickles, so a checkpoint holds it; a YAML file cannot.
    """
    return partial(_load_npy, str(Path(path).absolute()))


def load_source(name: str, source: SourceNode, ids: Tensor) -> Tensor:
    """Give ``source.load`` of the ID column ``ids``, checked, on its device.

    ``load`` gets the IDs, shape ``(n, 1)``, on the CPU in their dtype, the
    dtype of the model. Its output moves to the device of ``ids``.

    Raises
    ------
    ValueError
        If ``load`` fails, or does not return a tensor with one row for each
        ID, or returns a floating tensor in another dtype than ``ids``.
    """
    label = f"source {name!r}: load"
    try:
        out = source.load(ids.cpu())
    except Exception as err:
        raise ValueError(f"{label} failed on its IDs: {err!r}") from err
    if not (isinstance(out, Tensor) and out.shape[:1] == ids.shape[:1]):
        got = tuple(out.shape) if isinstance(out, Tensor) else type(out).__name__
        raise ValueError(
            f"{label} must return a torch.Tensor with {len(ids)} rows, got {got}"
        )
    if out.is_floating_point() and out.dtype != ids.dtype:
        raise ValueError(
            f"{label} must return a floating tensor in the model dtype "
            f"{ids.dtype}, got {out.dtype}"
        )
    return out.to(ids.device)


# %% public classes --------------------------------------------------------------------
class SourceNode:
    """A given input outside the DAG, read by the IDs of its column.

    A source is plain data, as a term is: equality, copies, pickling and
    [`spec_to_dict`][tramdag.spec.spec_to_dict] read ``vars()``. Two
    sources are equal when their loaders are: the same function, or a
    ``partial`` of the same function with the same arguments.

    Parameters
    ----------
    load : callable
        ``fn(ids) -> Tensor``: the network input of each row, shape
        ``(n, ...)``, from the ID column ``ids``, shape ``(n, 1)``, on the
        CPU in the model dtype. A float output has the model dtype. A
        module-level function saves as its import path; a ``partial``, such
        as [`load_npy`][tramdag.sources.load_npy], or another callable saves
        through pickle only; a lambda cannot be saved.
    style : str | None, optional
        The key of the face in the ``node_face`` mapping of a
        [`plot_dag`][tramdag.plots.plot_dag] style. ``None``, the default,
        or a key that the style does not hold, draws the face of all
        sources.

    Attributes
    ----------
    kind : str
        ``"source"``, the family of the spec entry.
    terms : tuple
        Empty: a source has no parents and no terms.

    Raises
    ------
    TypeError
        If ``load`` is not callable.
    """

    kind = "source"
    terms = ()

    def __init__(self, load: Callable[[Tensor], Tensor], style: str | None = None):
        if not callable(load):
            raise TypeError(f"SourceNode(load=) takes a callable fn(ids), got {load!r}")
        self.load = load
        self.style = style

    def __eq__(self, other):
        """Compare the class, the loader and the style."""
        return (
            type(self) is type(other)
            and _identify(self.load) == _identify(other.load)
            and self.style == other.style
        )

    def __hash__(self):
        """Hash the class, coarser than ``__eq__``."""
        return hash(type(self))

    def __repr__(self):
        """Name every option as ``name=value``."""
        args = ", ".join(f"{k}={v!r}" for k, v in vars(self).items())
        return f"{type(self).__name__}({args})"
