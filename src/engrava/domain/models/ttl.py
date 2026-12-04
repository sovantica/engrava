"""TTL value objects for thought auto-expiry.

Immutable data structures representing cleanup results and
expiry strategy configuration.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum, unique


@unique
class CleanupStrategy(StrEnum):
    """Strategy applied when cleaning up expired thoughts.

    Examples:
        >>> CleanupStrategy.ARCHIVE
        <CleanupStrategy.ARCHIVE: 'archive'>
        >>> CleanupStrategy("delete")
        <CleanupStrategy.DELETE: 'delete'>

    """

    ARCHIVE = "archive"
    DELETE = "delete"


@dataclass(frozen=True)
class CleanupResult:
    """Result of a ``cleanup_expired()`` operation.

    Attributes:
        expired_count: Number of expired thoughts processed (archived or deleted,
            per ``strategy_applied``). It counts expired candidates, not rows
            changed, under both strategies: a row a trigger vetoed is counted
            although it is left as it was. A pinned thought past its TTL is never
            counted here — it is counted in ``pinned_kept_count`` instead.
            ``expired_count >= applied_count + vetoed_count``; the difference is
            the candidates that no longer existed when their own archive or
            delete ran (another connection removed them after the candidate read).
        strategy_applied: The cleanup strategy that was used.
        timestamp: ISO-8601 UTC timestamp when cleanup was performed.
        pinned_kept_count: Number of past-TTL thoughts left untouched because
            ``pinned`` is set. A priority in the hygiene policy's
            ``protected_priorities`` (default ``P1``) does **not** count here:
            priority protection is a Memory Hygiene concept, and a TTL is the
            row's own explicit lifetime — only ``pinned`` exempts a row from
            expiry. Defaults to ``0`` so existing keyword construction is
            unaffected.
        applied_count: Number of expired thoughts actually archived or deleted.
            Defaults to ``0``.
        vetoed_count: Number of expired thoughts that still exist unchanged after
            their archive or delete was attempted: a trigger refused it (a
            ``RAISE(IGNORE)``), or, under ``delete``, the pass rolled that
            candidate back because a REFLECTION retirement it needed was
            refused. Defaults to ``0``.

    Examples:
        >>> result = CleanupResult(
        ...     expired_count=5,
        ...     strategy_applied="archive",
        ...     timestamp="2026-04-12T10:00:00+00:00",
        ... )
        >>> result.expired_count
        5
        >>> result.pinned_kept_count
        0

    """

    expired_count: int
    strategy_applied: str
    timestamp: str
    pinned_kept_count: int = 0
    applied_count: int = 0
    vetoed_count: int = 0
