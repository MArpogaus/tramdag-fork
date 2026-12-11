"""Sources: given inputs outside the DAG, such as images, that a term reads.

A source is a spec entry next to the modelled nodes. It is not in the
likelihood, and the flow never samples or abducts it. Every query reads it
from the data frame and holds it fixed. A ``CI`` or a ``CS`` names it as a
parent, and its network gets ``load(x)`` of the source column. The network
guide (docs/networks.md) holds the contract of ``load`` and how to add a
source type. The model guide (docs/model.md) says what a query then means.
"""

# %% imports ---------------------------------------------------------------------------
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor

# %% global variables ------------------------------------------------------------------
__all__ = ["ImageSourceNode", "SourceNode"]


# %% public classes --------------------------------------------------------------------
class SourceNode:
    """A given input outside the DAG; each source type is a subclass.

    A source is plain data, as a term is. Its options are the keyword
    arguments of ``__init__``, assigned to ``self``. So equality, copies,
    pickling and [`spec_to_dict`][tramdag.spec.spec_to_dict] read
    ``vars()``. A source holds options only, such as a file path, and reads
    its data at each ``load`` call. A subclass defines
    [`load`][tramdag.sources.SourceNode.load]; ``__init_subclass__`` refuses
    one that does not.

    Attributes
    ----------
    kind : str
        ``"source"``, the family of the spec entry.
    terms : tuple
        Empty: a source has no parents and no terms.
    style : str | None
        The key of the face in the ``node_face`` mapping of a
        [`plot_dag`][tramdag.plots.plot_dag] style. ``None``, or a key that
        the style does not hold, draws the face of all sources.
    """

    kind = "source"
    terms = ()
    style: str | None = None

    def __init_subclass__(cls, **kwargs):
        """Refuse a source class that does not define ``load``."""
        super().__init_subclass__(**kwargs)
        if cls.load is SourceNode.load:
            raise TypeError(f"{cls.__name__}: a SourceNode subclass defines load(x)")

    def load(self, x: Tensor) -> Tensor:
        """Give the network input of each row from the source column ``x``.

        Parameters
        ----------
        x : Tensor
            The source column, shape ``(n, 1)``, in the dtype and on the
            device of the model.

        Returns
        -------
        Tensor
            One input per row, shape ``(n, ...)``, on the device of ``x``. Its
            dtype can differ from ``x``, as for int64 tokens.
        """
        raise NotImplementedError

    @property
    def label(self) -> str:
        """The plot label: the class name without ``SourceNode``, then ``· given``."""
        return f"{type(self).__name__.removesuffix('SourceNode').lower()} · given"

    def __eq__(self, other):
        """Compare the class and the options."""
        return type(self) is type(other) and vars(self) == vars(other)

    def __hash__(self):
        """Hash the class, coarser than ``__eq__``."""
        return hash(type(self))

    def __repr__(self):
        """Name every option as ``name=value``."""
        args = ", ".join(f"{k}={v!r}" for k, v in vars(self).items())
        return f"{type(self).__name__}({args})"


class ImageSourceNode(SourceNode):
    """Images in one ``.npy`` array, indexed by the integer ID of each row.

    Parameters
    ----------
    data_path : str | Path
        The ``.npy`` file of shape ``(n_images, ...)``. The source holds the
        absolute path and opens the file memory-mapped at each ``load``
        call.
    """

    def __init__(self, data_path: str | Path):
        self.data_path = str(Path(data_path).absolute())

    def load(self, x: Tensor) -> Tensor:
        """Give the image of each ID in ``x``, shape ``(n, *image_shape)``."""
        ids = x.view(-1).long().cpu().numpy()
        images = np.load(self.data_path, mmap_mode="r")[ids]
        return torch.as_tensor(images, dtype=x.dtype, device=x.device)
