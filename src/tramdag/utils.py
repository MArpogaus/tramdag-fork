"""Helpers that several modules share.

``resolve_name`` turns a string option into the object it names: a class, a
function or any other module attribute. Every option that takes such an
object, such as ``net=``, a term or node class in the wire form, or a
source's ``load``, resolves its string through it.
"""

# %% imports ---------------------------------------------------------------------------
from __future__ import annotations

import pkgutil

# %% global variables ------------------------------------------------------------------
__all__ = ["resolve_name"]


# %% public functions ------------------------------------------------------------------
def resolve_name(value: object, module: str) -> object:
    """Give the object that ``value`` names, or ``value`` when it is no string.

    A bare name names an attribute of ``module``; any other string is an
    import path ``pkg.mod.name``. ``pkgutil.resolve_name`` reads it as
    ``pkg.mod:name``, so it imports exactly ``pkg.mod`` and a failing import
    raises its own error.

    Parameters
    ----------
    value : object
        The option: a string, or the object itself.
    module : str
        The module that holds the built-in names, such as
        ``"tramdag.networks"``.

    Returns
    -------
    object
        The named object, or ``value`` unchanged.
    """
    if not isinstance(value, str):
        return value
    path, _, name = value.rpartition(".")
    return pkgutil.resolve_name(f"{path or module}:{name}")
