"""Interpretable Neural Causal Models (TRAM-DAGs) in PyTorch."""

# %% imports ---------------------------------------------------------------------------
from importlib.metadata import version as _version

from .callbacks import Callback, EarlyStopping
from .flow import CausalFlowDAG
from .networks import CNN, MLP
from .nodes import Node
from .plots import plot_dag, plot_marginals, plot_training, plot_varying_coefficients
from .sources import ImageSourceNode, SourceNode
from .spec import (
    CI,
    CS,
    LS,
    SI,
    VC,
    ComplexShift,
    ContinuousNode,
    I,
    Intercept,
    LinearShift,
    OrdinalNode,
    Term,
    VaryingCoefficient,
    spec_from_dict,
    spec_to_dict,
)

# %% global variables ------------------------------------------------------------------
__all__ = [
    "CI",
    "CNN",
    "CS",
    "LS",
    "MLP",
    "SI",
    "VC",
    "Callback",
    "CausalFlowDAG",
    "ComplexShift",
    "ContinuousNode",
    "EarlyStopping",
    "I",
    "ImageSourceNode",
    "Intercept",
    "LinearShift",
    "Node",
    "OrdinalNode",
    "SourceNode",
    "Term",
    "VaryingCoefficient",
    "plot_dag",
    "plot_marginals",
    "plot_training",
    "plot_varying_coefficients",
    "spec_from_dict",
    "spec_to_dict",
]
__version__ = _version("tramdag")
