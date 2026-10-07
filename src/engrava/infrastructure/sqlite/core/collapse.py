"""Ranked-result collapse by a derived unit key.

Groups an already-ranked candidate list by a caller-supplied metadata key
(for example a conversation turn) and retains only the best-ranked member(s)
of each unit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from engrava.domain.models.filters import _validate_path

if TYPE_CHECKING:
    from collections.abc import Sequence


def _normalize_collapse_key(collapse_key: str | Sequence[str]) -> tuple[str, ...]:
    """Normalize a ``collapse_key`` argument to a validated path tuple.

    A single ``str`` becomes a one-element composite key; a sequence of
    paths is kept in order. Every path is validated against the restricted
    JSONPath grammar at **argument time** (never mid-query), reusing the
    shared path validator, so a malformed path raises before any SQL runs.

    Args:
        collapse_key: A single metadata path (``"$.session_turn"``) or an
            ordered sequence of paths forming a composite unit key
            (``["$.session_id", "$.turn_index"]``).

    Returns:
        The ordered tuple of validated paths (length ``>= 1``).

    Raises:
        InvalidFilterPathError: If any path violates the path grammar, or
            ``collapse_key`` is an empty sequence (no key to collapse on).

    """
    from engrava.domain.exceptions import InvalidFilterPathError  # noqa: PLC0415

    paths: tuple[str, ...]
    if isinstance(collapse_key, str):
        paths = (collapse_key,)
    else:
        paths = tuple(collapse_key)
        if not paths:
            # An empty composite key has no grouping identity; reject it at
            # argument time rather than silently behaving like collapse off.
            msg = "<empty collapse_key sequence>"
            raise InvalidFilterPathError(msg)
    for path in paths:
        _validate_path(path)
    return paths


def _retain_ranked_by_unit(
    ranked: list[tuple[str, float]],
    unit_keys: dict[str, tuple[object, ...] | None],
    max_per_unit: int,
) -> list[tuple[str, float]]:
    """Retain up to ``max_per_unit`` best rows per unit on an already-ranked list.

    Walks ``ranked`` top-down (it is already in the caller's deterministic
    ranking order, so the members of each unit are visited highest-ranked
    first). A row is admitted
    unless its unit key has already reached ``max_per_unit`` admitted members,
    in which case the surplus lower-ranked member is dropped. A row whose unit
    key is ``None`` (missing / malformed metadata, or a composite with any-NULL
    component) is its OWN unit and always passes through — never grouped with
    another key-less row, which would silently drop distinct rows.

    ``max_per_unit == 1`` is the single-keeper collapse (exactly the
    highest-ranked member per unit survives); ``max_per_unit > 1`` is a strict
    relaxation that keeps a unit's deeper members too — the intra-unit
    retention count is the only thing that changes, never which distinct units
    are eligible. The relative order of the surviving rows is preserved from
    ``ranked`` (already in that order), so no re-sort with a new rule is
    introduced; retention and final order both derive from that single
    ranking order.

    Args:
        ranked: ``(thought_id, score)`` pairs already in the caller's
            deterministic ranking order.
        unit_keys: Map from ``thought_id`` to its unit-key tuple, or ``None``
            for a key-less row. Missing ids are treated as ``None``.
        max_per_unit: Maximum admitted members per non-None unit (``>= 1``).

    Returns:
        The retained ``(thought_id, score)`` list, with that ranking order
        preserved.

    """
    unit_counts: dict[tuple[object, ...], int] = {}
    retained: list[tuple[str, float]] = []
    for thought_id, score in ranked:
        unit = unit_keys.get(thought_id)
        if unit is None:
            # Key-less row: its own unit, never grouped with another.
            retained.append((thought_id, score))
            continue
        admitted = unit_counts.get(unit, 0)
        if admitted >= max_per_unit:
            # Surplus lower-ranked member of an already-full unit: drop.
            continue
        unit_counts[unit] = admitted + 1
        retained.append((thought_id, score))
    return retained


def _collapse_ranked_by_unit(
    ranked: list[tuple[str, float]],
    unit_keys: dict[str, tuple[object, ...] | None],
) -> list[tuple[str, float]]:
    """Collapse an already-ranked candidate list to one best row per unit.

    The single-keeper special case of :func:`_retain_ranked_by_unit`
    (``max_per_unit=1``): the first (highest-ranked) member of each **non-None**
    unit key is the keeper; subsequent members of the same unit are dropped.
    Key-less rows (``None`` unit key) always pass through as their own unit.

    Args:
        ranked: ``(thought_id, score)`` pairs already in the caller's
            deterministic ranking order.
        unit_keys: Map from ``thought_id`` to its unit-key tuple, or ``None``
            for a key-less row. Missing ids are treated as ``None``.

    Returns:
        The collapsed ``(thought_id, score)`` list, with that ranking order
        preserved.

    """
    return _retain_ranked_by_unit(ranked, unit_keys, max_per_unit=1)
