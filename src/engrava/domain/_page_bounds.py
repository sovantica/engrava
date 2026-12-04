"""Shared check for the paging and result-count parameters of the read APIs.

SQLite reads a negative ``LIMIT`` as "no limit", and a slice with a negative
bound drops items from the end of a list. A negative ``limit``, ``offset`` or
``top_k`` therefore does not fail: it quietly returns the wrong rows. Every
public read method that takes one of these parameters refuses such a value
through this single check, before it builds or runs any SQL. A value above
SQLite's largest INTEGER cannot be bound to a statement at all, so it is
refused here too, instead of failing later inside the driver.
"""

from __future__ import annotations

_SQLITE_INTEGER_MAX = 2**63 - 1
"""The largest value an SQLite INTEGER holds (a signed 64-bit integer)."""


def require_non_negative_bound(name: str, value: object) -> None:
    """Raise unless ``value`` is an ``int`` (not a ``bool``) from 0 to 2**63 - 1.

    ``bool`` is rejected even though it subclasses ``int``: ``True`` would be
    read as ``1``, which is never what the caller meant by a count.

    Args:
        name: The parameter name, used in the error message.
        value: The caller-supplied value.

    Raises:
        TypeError: If ``value`` is a ``bool`` or is not an ``int``.
        ValueError: If ``value`` is negative or above 9223372036854775807
            (SQLite's INTEGER maximum).

    Examples:
        >>> require_non_negative_bound("limit", 0)
        >>> require_non_negative_bound("limit", -1)
        Traceback (most recent call last):
            ...
        ValueError: limit must be a non-negative integer, got -1

    """
    if isinstance(value, bool) or not isinstance(value, int):
        msg = f"{name} must be a non-negative integer, got {value!r}"
        raise TypeError(msg)
    if value < 0:
        msg = f"{name} must be a non-negative integer, got {value!r}"
        raise ValueError(msg)
    if value > _SQLITE_INTEGER_MAX:
        msg = f"{name} must be at most {_SQLITE_INTEGER_MAX}, got {value!r}"
        raise ValueError(msg)
