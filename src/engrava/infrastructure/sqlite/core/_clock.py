"""Shared clock seam for core collaborators.

:func:`utc_now` returns the current UTC instant. A collaborator that needs the
current time can call it instead of reading the wall clock directly, and a test
can then substitute a fixed instant without monkeypatching the stdlib
``datetime`` module.
"""

from __future__ import annotations

import datetime


def utc_now() -> datetime.datetime:
    """Return the current instant as a timezone-aware UTC ``datetime``."""
    return datetime.datetime.now(datetime.UTC)
