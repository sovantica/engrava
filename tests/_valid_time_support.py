"""Shared fixture and oracle for the valid-time predicate tests.

A set of thoughts with open, half-open, closed, zero-length and sub-second
intervals, whose bounds sit on the instants the predicates are probed at, so
every boundary (inclusive or exclusive) decides at least one row. The oracle
is MindQL: the ids a ``ValidTime`` selects must equal the ids the MindQL
predicate of the same name selects over the same rows.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from engrava import (
    LifecycleStatus,
    Priority,
    ThoughtRecord,
    ThoughtType,
    ThoughtVisibility,
    parse,
)

if TYPE_CHECKING:
    from engrava import SqliteEngravaCore
    from engrava.domain.models.filters import ValidTime

T0 = "2026-01-01T00:00:00+00:00"
T1 = "2026-02-01T00:00:00+00:00"
T2 = "2026-03-01T00:00:00+00:00"
T3 = "2026-04-01T00:00:00+00:00"
T4 = "2026-05-01T00:00:00+00:00"
#: Half a second after ``T1`` and before ``T3``: a bound the plain-text order
#: only gets right when every bound is in the canonical form.
T1_FRACTION = "2026-02-01T00:00:00.500000+00:00"
T3_FRACTION = "2026-03-31T23:59:59.500000+00:00"
FAR_PAST = "2000-01-01T00:00:00+00:00"
FAR_FUTURE = "2100-01-01T00:00:00+00:00"
MID = "2026-02-15T12:00:00+00:00"

#: Thought id -> (valid_from, valid_until). ``None`` is an open bound.
INTERVALS: dict[str, tuple[str | None, str | None]] = {
    "open": (None, None),
    "from_t1": (T1, None),
    "from_t4": (T4, None),
    "until_t0": (None, T0),
    "until_t3": (None, T3),
    "t0_t1": (T0, T1),
    "t1_t3": (T1, T3),
    "t0_t4": (T0, T4),
    "t3_t4": (T3, T4),
    "t2_t2": (T2, T2),
    "fraction_start": (T1_FRACTION, T3),
    "fraction_end": (T1, T3_FRACTION),
}

#: The instants every kind is probed at.
PROBES = (
    FAR_PAST,
    T0,
    T1,
    T1_FRACTION,
    MID,
    T2,
    T3_FRACTION,
    T3,
    T4,
    FAR_FUTURE,
)


def thought(thought_id: str, **fields: object) -> ThoughtRecord:
    """Build a minimal active observation; ``fields`` override any record field."""
    base: dict[str, object] = {
        "thought_id": thought_id,
        "thought_type": ThoughtType.OBSERVATION,
        "essence": f"essence {thought_id}",
        "content": f"content {thought_id}",
        "priority": Priority.P3,
        "lifecycle_status": LifecycleStatus.ACTIVE,
        "created_cycle": 0,
        "updated_cycle": 0,
        "source": "test",
    }
    base.update(fields)
    return ThoughtRecord(**base)  # type: ignore[arg-type]  # keyword fields are built above


async def populate_intervals(store: SqliteEngravaCore) -> None:
    """Store one thought per entry of :data:`INTERVALS`, id = the entry's name."""
    for name, (valid_from, valid_until) in INTERVALS.items():
        await store.create_thought(thought(name, valid_from=valid_from, valid_until=valid_until))


def mindql_where(valid_time: ValidTime) -> str:
    """Return the MindQL ``WHERE`` text that names the same predicate."""
    keyword = valid_time.kind.value.lower()
    arguments = [valid_time.start] if valid_time.end is None else [valid_time.start, valid_time.end]
    return f"valid_{keyword} " + " ".join(f"'{argument}'" for argument in arguments)


async def mindql_ids(store: SqliteEngravaCore, valid_time: ValidTime) -> set[str]:
    """Return the thought ids MindQL selects with the predicate ``valid_time`` names."""
    result = await store.execute_mindql(
        parse(f"FIND thoughts WHERE {mindql_where(valid_time)} LIMIT 1000")
    )
    return {str(row["thought_id"]) for row in result.rows}


#: The instant the factorial fixture below is probed at, and the two intervals
#: that put a row inside or outside it.
FACTORIAL_AT = MID
FACTORIAL_INTERVALS = {"in": (T1, T3), "out": (T3, T4)}
_VISIBILITIES = ("public", "private")
_SCOPES = ("a", "b")
_KINDS = ("task", "obs")


def factorial_id(valid: str, scope: str, visibility: str, meta: str, kind: str) -> str:
    """Return the id of the factorial row with these five coordinates.

    ``visibility`` is the row's ``visibility`` column; ``meta`` is the ``visibility``
    key in its metadata. They vary independently, so some rows disagree with
    themselves and a predicate that reads the wrong place selects the wrong rows.
    """
    return f"{valid}-{scope}-{visibility}-{meta}-{kind}"


def factorial_ids(
    *,
    valid: str | None = None,
    scope: str | None = None,
    visibility: str | None = None,
    meta: str | None = None,
    kind: str | None = None,
) -> set[str]:
    """Return the ids of the factorial rows matching every coordinate given."""
    wanted = (valid, scope, visibility, meta, kind)
    return {
        row
        for row in (
            factorial_id(v, s, vis, m, k)
            for v in FACTORIAL_INTERVALS
            for s in _SCOPES
            for vis in _VISIBILITIES
            for m in _VISIBILITIES
            for k in _KINDS
        )
        if all(
            want is None or want == part for want, part in zip(wanted, row.split("-"), strict=True)
        )
    }


async def populate_factorial(
    store: SqliteEngravaCore, *, content: str = "factorial row", vector: list[float] | None = None
) -> None:
    """Store every combination of valid-time, scope, column and metadata visibility, type.

    Thirty-two rows. Each pair of predicates sees rows matching both, only the first,
    only the second, and neither. With ``vector`` every row also gets that embedding.
    """
    for valid, (valid_from, valid_until) in FACTORIAL_INTERVALS.items():
        for scope in _SCOPES:
            for visibility in _VISIBILITIES:
                for meta in _VISIBILITIES:
                    for kind in _KINDS:
                        thought_id = factorial_id(valid, scope, visibility, meta, kind)
                        await store.create_thought(
                            thought(
                                thought_id,
                                content=content,
                                essence=content,
                                thought_type=(
                                    ThoughtType.TASK if kind == "task" else ThoughtType.OBSERVATION
                                ),
                                visibility=ThoughtVisibility(visibility),
                                valid_from=valid_from,
                                valid_until=valid_until,
                                metadata={"scope": scope, "visibility": meta},
                            )
                        )
                        if vector is not None:
                            await store.store_embedding(thought_id, vector, model_name="fixture")
