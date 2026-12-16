"""Helpers that several modules share.

``resolve_name`` turns a string option into the object it names: a class, a
function or any other module attribute. Every option that takes such an
object, such as ``net=``, a term or node class in the wire form, or a
source's ``load``, resolves its string through it. ``PlainData`` gives the
spec classes, terms and nodes, their equality and their ``repr``.
"""

# %% imports ---------------------------------------------------------------------------
from __future__ import annotations

import pkgutil
from functools import partial

# %% global variables ------------------------------------------------------------------
__all__ = ["PlainData", "resolve_name"]


# %% private functions -----------------------------------------------------------------
def _identify(value: object) -> object:
    """Give what makes two values equal: a ``partial`` by its parts."""
    if isinstance(value, partial):
        return value.func, value.args, value.keywords
    return value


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


# %% public classes --------------------------------------------------------------------
class PlainData:
    """The base of the spec classes: plain data, read through ``vars()``.

    Two objects are equal when they share the class and everything they
    carry; a ``partial`` compares by its function and arguments, so a copy
    or a reloaded spec equals the original. The hash is the class, coarser
    than the equality. The ``repr`` names each entry of ``vars()`` as
    ``name=value``.
    """

    def __eq__(self, other: object) -> bool:
        """Compare the class and everything the object carries."""
        return (
            type(self) is type(other)
            and self._identify_vars() == other._identify_vars()
        )

    def __hash__(self) -> int:
        """Hash the class."""
        return hash(type(self))

    def __repr__(self) -> str:
        """Name each entry of ``vars()`` as ``name=value``."""
        args = ", ".join(f"{k}={v!r}" for k, v in vars(self).items())
        return f"{type(self).__name__}({args})"

    def _identify_vars(self) -> dict:
        """Give ``vars()`` with each value as ``_identify`` gives it."""
        return {k: _identify(v) for k, v in vars(self).items()}
