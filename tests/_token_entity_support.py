"""Builders and calls shared by the edge and action token tests.

Not a test module. It sits beside ``tests/_token_support.py`` (the thought
builders, the seams and the spies, which these tests reuse) and adds what the
other two entities need: an edge and an action to seed, their rows and tokens,
and one call per method that makes a real change or none.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from engrava import (
    ActionRecord,
    ActionStatus,
    ActionType,
    EdgeRecord,
    EdgeType,
    RevisionToken,
    SqliteEngravaCore,
    VerificationStatus,
)
from tests._token_support import thought

if TYPE_CHECKING:
    import aiosqlite

#: The three methods that gain ``expected_revision``.
ENTITY_METHODS = ["update_edge", "invalidate_edge", "update_action"]

#: The table and the id every method of :data:`ENTITY_METHODS` targets.
TARGETS = {
    "update_edge": ("edge", "e-1"),
    "invalidate_edge": ("edge", "e-1"),
    "update_action": ("action", "a-1"),
}

#: Stands for "leave the ``expected_revision`` keyword out of the call altogether".
OMITTED = object()

#: An ISO-8601 instant that differs from the one :func:`edge` is created with.
NEW_VALID_UNTIL = "2031-01-01T00:00:00Z"


def edge(**overrides: object) -> EdgeRecord:
    """Build an edge from ``t-1`` to ``t-2``, valid until a stored instant."""
    params: dict[str, object] = {
        "edge_id": "e-1",
        "from_thought_id": "t-1",
        "to_thought_id": "t-2",
        "edge_type": EdgeType.ASSOCIATED,
        "weight": 0.5,
        "created_cycle": 0,
        "valid_until": "2030-01-01T00:00:00Z",
    }
    params.update(overrides)
    return EdgeRecord.model_validate(params)


def action(**overrides: object) -> ActionRecord:
    """Build a PLANNED action on ``t-1``."""
    params: dict[str, object] = {
        "action_id": "a-1",
        "source_thought_id": "t-1",
        "action_type": ActionType.CLI_OUTPUT,
        "intent": "do the thing",
        "status": ActionStatus.PLANNED,
        "verification_status": VerificationStatus.PENDING,
    }
    params.update(overrides)
    return ActionRecord.model_validate(params)


async def seed_graph(store: SqliteEngravaCore, **edge_overrides: object) -> None:
    """Store ``t-1`` and ``t-2``, the edge ``e-1`` between them and the action ``a-1``."""
    await store.create_thought(thought("t-1"))
    await store.create_thought(thought("t-2"))
    await store.create_edge(edge(**edge_overrides))
    await store.create_action(action())


async def seed_second_entities(store: SqliteEngravaCore) -> None:
    """Store a second edge ``e-2`` and a second action ``a-2``, each at the first one's revision."""
    await store.create_edge(edge(edge_id="e-2", edge_type=EdgeType.DEPENDS_ON))
    await store.create_action(action(action_id="a-2"))


async def entity_row(
    db: aiosqlite.Connection, table: str, entity_id: str
) -> dict[str, object] | None:
    """The whole stored row of an edge or an action as a dict, or ``None``."""
    cursor = await db.execute(
        f"SELECT * FROM {table} WHERE {table}_id = ?",  # noqa: S608 -- a test literal
        (entity_id,),
    )
    row = await cursor.fetchone()
    return None if row is None else dict(row)


async def entity_revision(db: aiosqlite.Connection, table: str, entity_id: str) -> int:
    row = await entity_row(db, table, entity_id)
    assert row is not None, (table, entity_id)
    revision = row["revision"]
    assert isinstance(revision, int)
    return revision


async def edge_token(store: SqliteEngravaCore, edge_id: str = "e-1") -> RevisionToken:
    """The token a versioned read of the edge returns."""
    versioned = await store.get_edge_versioned(edge_id)
    assert versioned is not None
    return versioned.token


async def action_token(store: SqliteEngravaCore, action_id: str = "a-1") -> RevisionToken:
    """The token a versioned read of the action returns."""
    versioned = await store.get_action_versioned(action_id)
    assert versioned is not None
    return versioned.token


async def token_for_method(store: SqliteEngravaCore, method: str) -> RevisionToken:
    """The token of the row ``method`` targets."""
    table, entity_id = TARGETS[method]
    if table == "edge":
        return await edge_token(store, entity_id)
    return await action_token(store, entity_id)


def _as_token(token: object) -> RevisionToken | None:
    """Pass ``token`` on as the keyword's value, whatever it is.

    The argument tests hand in values that are not tokens on purpose (a bare
    string, an integer), so the type is asserted here, once, not at each call.
    """
    return cast("RevisionToken | None", token)


async def update_edge_with(
    store: SqliteEngravaCore, token: object, **changes: object
) -> EdgeRecord:
    """Run ``update_edge`` on ``e-1``; ``OMITTED`` leaves the keyword out altogether."""
    if token is OMITTED:
        return await store.update_edge("e-1", **changes)  # type: ignore[arg-type]  # free-form edge fields, never the keyword
    return await store.update_edge("e-1", expected_revision=_as_token(token), **changes)


async def invalidate_edge_with(
    store: SqliteEngravaCore, token: object, valid_until: str
) -> EdgeRecord:
    """Run ``invalidate_edge`` on ``e-1``; ``OMITTED`` leaves the keyword out altogether."""
    if token is OMITTED:
        return await store.invalidate_edge("e-1", valid_until)
    return await store.invalidate_edge("e-1", valid_until, expected_revision=_as_token(token))


async def update_action_with(
    store: SqliteEngravaCore,
    token: object,
    *,
    status: ActionStatus | None = None,
    verification_status: VerificationStatus | None = None,
) -> ActionRecord:
    """Run ``update_action`` on ``a-1``; ``OMITTED`` leaves the keyword out altogether."""
    if token is OMITTED:
        return await store.update_action(
            "a-1", status=status, verification_status=verification_status
        )
    return await store.update_action(
        "a-1",
        status=status,
        verification_status=verification_status,
        expected_revision=_as_token(token),
    )


async def call_change(
    store: SqliteEngravaCore, method: str, token: object, *, variant: int = 0
) -> EdgeRecord | ActionRecord:
    """Run ``method`` with a real change and ``token`` as ``expected_revision``.

    ``OMITTED`` leaves the keyword out of the call altogether. ``variant`` 1
    makes a second change that is legal after variant 0 has landed.
    """
    if method == "update_edge":
        return await update_edge_with(store, token, weight=(0.25, 0.1)[variant])
    if method == "invalidate_edge":
        until = (NEW_VALID_UNTIL, "2032-01-01T00:00:00Z")[variant]
        return await invalidate_edge_with(store, token, until)
    status = (ActionStatus.EXECUTING, ActionStatus.CONFIRMED)[variant]
    return await update_action_with(store, token, status=status)


async def call_noop(
    store: SqliteEngravaCore, method: str, token: object
) -> EdgeRecord | ActionRecord:
    """Run ``method`` so that it changes nothing, with ``token`` as ``expected_revision``."""
    if method == "update_edge":
        return await update_edge_with(store, token, weight=0.5)
    if method == "invalidate_edge":
        return await invalidate_edge_with(store, token, "2030-01-01T00:00:00Z")
    return await update_action_with(store, token, status=ActionStatus.PLANNED)


async def move_the_row(store: SqliteEngravaCore, method: str) -> None:
    """A plain write that bumps the revision of ``method``'s target, as another writer would."""
    if TARGETS[method][0] == "edge":
        # A field none of the calls above set, so a no-op call stays a no-op afterwards.
        await store.update_edge("e-1", decay_multiplier=0.5)
    else:
        await store.update_action("a-1", verification_status=VerificationStatus.PARTIAL)
