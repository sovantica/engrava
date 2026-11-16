"""Exception classes whose names are hostile only while a test arms them.

Not a test module. An exception class whose metaclass makes ``__name__`` raise (or return a ``str``
subclass whose own methods raise) is what the type-name readers must survive. The same property
would also break pytest's own failure report, which reads the name of every exception in the
chain, so the hostility is switched on by :func:`armed` around the call under test and off again
when the block ends, however it ends.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator

UNAVAILABLE = "<type name unavailable>"

_state = {"armed": False}


@contextlib.contextmanager
def armed() -> Iterator[None]:
    """Make the hostile classes hostile for the duration of the block."""
    _state["armed"] = True
    try:
        yield
    finally:
        _state["armed"] = False


class Ordinary(Exception):  # noqa: N818 -- a test double
    """An exception that behaves."""


class _NameRaisesMeta(type):
    @property
    def __name__(cls) -> str:  # type: ignore[override]
        if _state["armed"]:
            msg = "name exploded"
            raise RuntimeError(msg)
        return cls.__qualname__


class NameRaises(Exception, metaclass=_NameRaisesMeta):  # noqa: N818 -- a test double
    """An exception whose class refuses to say its name while armed."""


class _SubName(str):
    __slots__ = ()

    def __repr__(self) -> str:
        msg = "repr of the name exploded"
        raise RuntimeError(msg)

    def __format__(self, spec: str) -> str:
        msg = "format of the name exploded"
        raise RuntimeError(msg)


class _SubNameMeta(type):
    @property
    def __name__(cls) -> str:  # type: ignore[override]
        if _state["armed"]:
            return _SubName("SubNamed")
        return cls.__qualname__


class SubNamed(Exception, metaclass=_SubNameMeta):  # noqa: N818 -- a test double
    """An exception whose class name is a ``str`` subclass while armed."""


#: Each class and the name every type-name site records for it.
NAMES = pytest.mark.parametrize(
    ("error_type", "expected"),
    [(Ordinary, "Ordinary"), (NameRaises, UNAVAILABLE), (SubNamed, "SubNamed")],
    ids=["ordinary", "name_raises", "name_is_a_str_subclass"],
)
