"""Shared clock seam for future core collaborators.

Not adopted by any collaborator in this change — ``MetricsCollector`` has no
wall-clock dependency to seam off. Later extractions that do (for example a
lifecycle service stamping ``archived_at``) call :func:`utc_now` instead of
reading the wall clock directly, so their tests can substitute a fixed
instant without monkeypatching the stdlib ``datetime`` module.
"""

from __future__ import annotations

import datetime


def utc_now() -> datetime.datetime:
    """Return the current instant as a timezone-aware UTC ``datetime``."""
    return datetime.datetime.now(datetime.UTC)
