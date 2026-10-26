"""A lifecycle or action status given by name is checked like the enum member.

``ThoughtRecord.evolve`` and ``ActionRecord.evolve`` (and, through them,
``update_thought`` and ``update_action``) used to run the state-machine check
only when the target was an enum member. A target in any other spelling the
status field accepts (``str``, ``bytes``, ``bytearray``, a ``UserString``, a
foreign enum member with a matching value) skipped the check and was stored.

These tests pin the rule through the public entry points:

* an illegal change raises ``InvalidTransitionError`` for every accepted
  spelling, with the same fields as the enum path;
* restating the current status is not a transition, for every spelling;
* a rejected store call writes nothing: status, ``revision`` and the journal
  count are unchanged;
* values the field rejects still raise the field's ``ValidationError``;
* the two archival journal-image constructions (TTL expiry and memory
  hygiene) still archive rows the transition table does not allow to move,
  such as CREATED, now through the private unchecked variant of ``evolve``.
"""

from __future__ import annotations

import collections
import datetime
import enum
from typing import TYPE_CHECKING

import aiosqlite
import pytest
from pydantic import ValidationError

from engrava import (
    ActionRecord,
    ActionStatus,
    ActionType,
    HygienePolicyConfig,
    InvalidTransitionError,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
    VerificationStatus,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


# ---------------------------------------------------------------------------
# Spellings, fixtures and helpers
# ---------------------------------------------------------------------------


class _ForeignStatus(enum.Enum):
    """A plain (non-string) enum whose member values match the engrava statuses."""

    CREATED = "CREATED"
    ACTIVE = "ACTIVE"
    DONE = "DONE"
    ARCHIVED = "ARCHIVED"
    PLANNED = "PLANNED"
    EXECUTING = "EXECUTING"
    CONFIRMED = "CONFIRMED"


def _spellings(name: str, member: enum.Enum) -> list[object]:
    """Every spelling of status ``name`` the status field accepts, enum member first."""
    return [
        pytest.param(member, id="enum"),
        pytest.param(name, id="str"),
        pytest.param(name.encode(), id="bytes"),
        pytest.param(bytearray(name.encode()), id="bytearray"),
        pytest.param(collections.UserString(name), id="user-string"),
        pytest.param(_ForeignStatus[name], id="foreign-enum"),
    ]


# Values the status field rejects: wrong case, not a member name, wrong type, None.
_THOUGHT_INVALID = [
    pytest.param("active", id="lower-case"),
    pytest.param("BOGUS", id="unknown-name"),
    pytest.param(1, id="int"),
    pytest.param(None, id="none"),
]
_ACTION_INVALID = [
    pytest.param("planned", id="lower-case"),
    pytest.param("BOGUS", id="unknown-name"),
    pytest.param(1, id="int"),
    pytest.param(None, id="none"),
]
# ``update_action(status=None)`` means "leave the status unchanged", so it is not a rejection.
_ACTION_INVALID_VIA_STORE = _ACTION_INVALID[:3]

_FAR_FUTURE = "2999-01-01T00:00:00+00:00"
_LONG_AGO = "2000-01-01T00:00:00+00:00"
_HYGIENE_NOW = datetime.datetime(2026, 1, 1, 12, 0, 0, tzinfo=datetime.UTC)


def _thought(
    thought_id: str = "t-1",
    status: LifecycleStatus = LifecycleStatus.ACTIVE,
    **fields: object,
) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence=f"essence {thought_id}",
        content=f"content of {thought_id}",
        priority=Priority.P3,
        lifecycle_status=status,
        source="test",
        **fields,
    )


def _action(status: ActionStatus = ActionStatus.PLANNED) -> ActionRecord:
    return ActionRecord(
        action_id="a-1",
        source_thought_id="t-1",
        action_type=ActionType.TOOL_CALL,
        intent="do the thing",
        status=status,
        verification_status=VerificationStatus.PENDING,
    )


@pytest.fixture
async def store() -> AsyncIterator[SqliteEngravaCore]:
    """A schema-bootstrapped in-memory store with the journal enabled."""
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA foreign_keys = ON")
    s = SqliteEngravaCore(conn, journal_enabled=True)
    try:
        await s.ensure_schema()
        yield s
    finally:
        await conn.close()


async def _journal_len(store: SqliteEngravaCore) -> int:
    cursor = await store._db.execute("SELECT COUNT(*) FROM journal_entry")
    row = await cursor.fetchone()
    assert row is not None
    return int(row[0])


async def _thought_state(store: SqliteEngravaCore, thought_id: str) -> tuple[str, int, int]:
    """Return ``(status, revision, journal entry count)`` straight from storage."""
    cursor = await store._db.execute(
        "SELECT lifecycle_status, revision FROM thought WHERE thought_id = ?", (thought_id,)
    )
    row = await cursor.fetchone()
    assert row is not None
    return str(row[0]), int(row[1]), await _journal_len(store)


async def _action_state(store: SqliteEngravaCore, action_id: str) -> tuple[str, int, int]:
    """Return ``(status, revision, journal entry count)`` straight from storage."""
    cursor = await store._db.execute(
        "SELECT status, revision FROM action WHERE action_id = ?", (action_id,)
    )
    row = await cursor.fetchone()
    assert row is not None
    return str(row[0]), int(row[1]), await _journal_len(store)


async def _seed_action(store: SqliteEngravaCore, status: ActionStatus) -> None:
    await store.create_thought(_thought("t-1"))
    await store.create_action(_action(status))


# ---------------------------------------------------------------------------
# ThoughtRecord.evolve
# ---------------------------------------------------------------------------


class TestThoughtEvolve:
    @pytest.mark.parametrize("target", _spellings("CREATED", LifecycleStatus.CREATED))
    def test_illegal_change_raises_for_every_spelling(self, target: object) -> None:
        thought = _thought(status=LifecycleStatus.ACTIVE)
        with pytest.raises(InvalidTransitionError) as raised:
            thought.evolve(lifecycle_status=target)
        assert (
            raised.value.entity_type,
            raised.value.current_state,
            raised.value.target_state,
        ) == ("LifecycleStatus", "ACTIVE", "CREATED")

    @pytest.mark.parametrize("target", _spellings("ACTIVE", LifecycleStatus.ACTIVE))
    def test_restating_the_current_status_raises_for_every_spelling(self, target: object) -> None:
        thought = _thought(status=LifecycleStatus.ACTIVE)
        with pytest.raises(InvalidTransitionError) as raised:
            thought.evolve(lifecycle_status=target)
        assert (
            raised.value.entity_type,
            raised.value.current_state,
            raised.value.target_state,
        ) == ("LifecycleStatus", "ACTIVE", "ACTIVE")

    @pytest.mark.parametrize("target", _spellings("DONE", LifecycleStatus.DONE))
    def test_legal_change_stores_the_member_for_every_spelling(self, target: object) -> None:
        thought = _thought(status=LifecycleStatus.ACTIVE)
        evolved = thought.evolve(lifecycle_status=target)
        assert evolved.lifecycle_status is LifecycleStatus.DONE
        assert thought.lifecycle_status is LifecycleStatus.ACTIVE

    @pytest.mark.parametrize("target", _THOUGHT_INVALID)
    def test_rejected_value_raises_the_field_validation_error(self, target: object) -> None:
        thought = _thought(status=LifecycleStatus.ACTIVE)
        with pytest.raises(ValidationError) as raised:
            thought.evolve(lifecycle_status=target)
        assert [error["loc"] for error in raised.value.errors()] == [("lifecycle_status",)]

    def test_a_change_that_leaves_the_status_out_is_not_checked(self) -> None:
        thought = _thought(status=LifecycleStatus.DONE)
        evolved = thought.evolve(updated_cycle=3)
        assert evolved.lifecycle_status is LifecycleStatus.DONE
        assert evolved.updated_cycle == 3


class _ExtendedThought(ThoughtRecord):
    """A subclass: an evolved record must keep its type."""

    note: str = "n"


class TestThoughtEvolveUnchecked:
    """The private variant archival uses: ``evolve`` minus only the transition check."""

    def test_skips_only_the_transition_check(self) -> None:
        created = _thought(status=LifecycleStatus.CREATED)
        with pytest.raises(InvalidTransitionError):
            created.evolve(lifecycle_status=LifecycleStatus.ARCHIVED)
        archived = created._evolve_unchecked(lifecycle_status=LifecycleStatus.ARCHIVED)
        assert archived.lifecycle_status is LifecycleStatus.ARCHIVED

    @pytest.mark.parametrize("target", _spellings("ARCHIVED", LifecycleStatus.ARCHIVED))
    def test_stores_the_member_for_every_spelling(self, target: object) -> None:
        created = _thought(status=LifecycleStatus.CREATED)
        archived = created._evolve_unchecked(lifecycle_status=target)
        assert archived.lifecycle_status is LifecycleStatus.ARCHIVED

    def test_stamps_updated_at_like_evolve(self) -> None:
        created = _thought(status=LifecycleStatus.CREATED, updated_at=_LONG_AGO)
        stamped = created._evolve_unchecked(lifecycle_status=LifecycleStatus.ARCHIVED)
        assert stamped.updated_at is not None
        assert stamped.updated_at > _LONG_AGO
        explicit = created._evolve_unchecked(
            lifecycle_status=LifecycleStatus.ARCHIVED, updated_at=_FAR_FUTURE
        )
        assert explicit.updated_at == _FAR_FUTURE

    def test_keeps_the_created_at_guard(self) -> None:
        created = _thought(status=LifecycleStatus.CREATED, created_at=_LONG_AGO)
        with pytest.raises(ValueError, match="created_at is immutable"):
            created._evolve_unchecked(created_at=_FAR_FUTURE)
        assert created._evolve_unchecked(created_at=_LONG_AGO).created_at == _LONG_AGO

    def test_still_validates_the_fields(self) -> None:
        created = _thought(status=LifecycleStatus.CREATED)
        with pytest.raises(ValidationError) as bad_status:
            created._evolve_unchecked(lifecycle_status="BOGUS")
        assert [error["loc"] for error in bad_status.value.errors()] == [("lifecycle_status",)]
        with pytest.raises(ValidationError) as bad_essence:
            created._evolve_unchecked(essence="")
        assert [error["loc"] for error in bad_essence.value.errors()] == [("essence",)]

    def test_runs_the_created_at_guard_before_validation(self) -> None:
        created = _thought(status=LifecycleStatus.CREATED, created_at=_LONG_AGO)
        with pytest.raises(ValueError, match="created_at is immutable"):
            created._evolve_unchecked(created_at=_FAR_FUTURE, lifecycle_status="BOGUS")
        with pytest.raises(ValueError, match="created_at is immutable"):
            created.evolve(created_at=_FAR_FUTURE, lifecycle_status="BOGUS")

    def test_keeps_the_subclass(self) -> None:
        created = _ExtendedThought(
            thought_id="t-x",
            thought_type=ThoughtType.OBSERVATION,
            essence="e",
            content="c",
            priority=Priority.P3,
            lifecycle_status=LifecycleStatus.CREATED,
            source="test",
            note="kept",
        )
        archived = created._evolve_unchecked(lifecycle_status=LifecycleStatus.ARCHIVED)
        assert type(archived) is _ExtendedThought
        assert archived.note == "kept"
        assert type(created.evolve(lifecycle_status="ACTIVE")) is _ExtendedThought


# ---------------------------------------------------------------------------
# ActionRecord.evolve
# ---------------------------------------------------------------------------


class TestActionEvolve:
    @pytest.mark.parametrize("target", _spellings("CONFIRMED", ActionStatus.CONFIRMED))
    def test_illegal_change_raises_for_every_spelling(self, target: object) -> None:
        action = _action(ActionStatus.PLANNED)
        with pytest.raises(InvalidTransitionError) as raised:
            action.evolve(status=target)
        assert (
            raised.value.entity_type,
            raised.value.current_state,
            raised.value.target_state,
        ) == ("ActionStatus", "PLANNED", "CONFIRMED")

    @pytest.mark.parametrize("target", _spellings("PLANNED", ActionStatus.PLANNED))
    def test_restating_the_current_status_raises_for_every_spelling(self, target: object) -> None:
        action = _action(ActionStatus.PLANNED)
        with pytest.raises(InvalidTransitionError) as raised:
            action.evolve(status=target)
        assert (
            raised.value.entity_type,
            raised.value.current_state,
            raised.value.target_state,
        ) == ("ActionStatus", "PLANNED", "PLANNED")

    @pytest.mark.parametrize("target", _spellings("EXECUTING", ActionStatus.EXECUTING))
    def test_legal_change_stores_the_member_for_every_spelling(self, target: object) -> None:
        action = _action(ActionStatus.PLANNED)
        evolved = action.evolve(status=target)
        assert evolved.status is ActionStatus.EXECUTING
        assert action.status is ActionStatus.PLANNED

    @pytest.mark.parametrize("target", _ACTION_INVALID)
    def test_rejected_value_raises_the_field_validation_error(self, target: object) -> None:
        action = _action(ActionStatus.PLANNED)
        with pytest.raises(ValidationError) as raised:
            action.evolve(status=target)
        assert [error["loc"] for error in raised.value.errors()] == [("status",)]

    def test_a_change_that_leaves_the_status_out_is_not_checked(self) -> None:
        action = _action(ActionStatus.CONFIRMED)
        evolved = action.evolve(verification_status=VerificationStatus.CONFIRMED)
        assert evolved.status is ActionStatus.CONFIRMED
        assert evolved.verification_status is VerificationStatus.CONFIRMED


# ---------------------------------------------------------------------------
# update_thought
# ---------------------------------------------------------------------------


class TestUpdateThought:
    @pytest.mark.parametrize("target", _spellings("CREATED", LifecycleStatus.CREATED))
    async def test_illegal_change_raises_and_writes_nothing(
        self, store: SqliteEngravaCore, target: object
    ) -> None:
        await store.create_thought(_thought("t-1", LifecycleStatus.ACTIVE))
        before = await _thought_state(store, "t-1")
        with pytest.raises(InvalidTransitionError) as raised:
            await store.update_thought("t-1", lifecycle_status=target)
        assert await _thought_state(store, "t-1") == before
        assert (
            raised.value.entity_type,
            raised.value.current_state,
            raised.value.target_state,
        ) == ("LifecycleStatus", "ACTIVE", "CREATED")

    @pytest.mark.parametrize("target", _spellings("ACTIVE", LifecycleStatus.ACTIVE))
    async def test_a_done_thought_cannot_be_moved_back_to_active(
        self, store: SqliteEngravaCore, target: object
    ) -> None:
        await store.create_thought(_thought("t-1", LifecycleStatus.DONE))
        before = await _thought_state(store, "t-1")
        with pytest.raises(InvalidTransitionError) as raised:
            await store.update_thought("t-1", lifecycle_status=target)
        assert await _thought_state(store, "t-1") == before
        assert before[0] == "DONE"
        assert (raised.value.current_state, raised.value.target_state) == ("DONE", "ACTIVE")

    @pytest.mark.parametrize("target", _spellings("ACTIVE", LifecycleStatus.ACTIVE))
    async def test_restating_the_current_status_raises_and_writes_nothing(
        self, store: SqliteEngravaCore, target: object
    ) -> None:
        await store.create_thought(_thought("t-1", LifecycleStatus.ACTIVE))
        before = await _thought_state(store, "t-1")
        with pytest.raises(InvalidTransitionError) as raised:
            await store.update_thought("t-1", lifecycle_status=target)
        assert await _thought_state(store, "t-1") == before
        assert (
            raised.value.entity_type,
            raised.value.current_state,
            raised.value.target_state,
        ) == ("LifecycleStatus", "ACTIVE", "ACTIVE")

    @pytest.mark.parametrize("target", _spellings("DONE", LifecycleStatus.DONE))
    async def test_legal_change_is_stored_as_the_member(
        self, store: SqliteEngravaCore, target: object
    ) -> None:
        await store.create_thought(_thought("t-1", LifecycleStatus.ACTIVE))
        _, revision, journal = await _thought_state(store, "t-1")
        returned = await store.update_thought("t-1", lifecycle_status=target)
        assert await _thought_state(store, "t-1") == ("DONE", revision + 1, journal + 1)
        stored = await store.get_thought("t-1")
        assert stored is not None
        assert stored.lifecycle_status is LifecycleStatus.DONE
        assert returned.lifecycle_status is LifecycleStatus.DONE

    @pytest.mark.parametrize("target", _THOUGHT_INVALID)
    async def test_rejected_value_raises_the_field_validation_error(
        self, store: SqliteEngravaCore, target: object
    ) -> None:
        await store.create_thought(_thought("t-1", LifecycleStatus.ACTIVE))
        before = await _thought_state(store, "t-1")
        with pytest.raises(ValidationError) as raised:
            await store.update_thought("t-1", lifecycle_status=target)
        assert await _thought_state(store, "t-1") == before
        assert [error["loc"] for error in raised.value.errors()] == [("lifecycle_status",)]


# ---------------------------------------------------------------------------
# update_action
# ---------------------------------------------------------------------------


class TestUpdateAction:
    @pytest.mark.parametrize("target", _spellings("CONFIRMED", ActionStatus.CONFIRMED))
    async def test_illegal_change_raises_and_writes_nothing(
        self, store: SqliteEngravaCore, target: object
    ) -> None:
        await _seed_action(store, ActionStatus.PLANNED)
        before = await _action_state(store, "a-1")
        with pytest.raises(InvalidTransitionError) as raised:
            await store.update_action("a-1", status=target)
        assert await _action_state(store, "a-1") == before
        assert (
            raised.value.entity_type,
            raised.value.current_state,
            raised.value.target_state,
        ) == ("ActionStatus", "PLANNED", "CONFIRMED")

    @pytest.mark.parametrize("target", _spellings("EXECUTING", ActionStatus.EXECUTING))
    async def test_legal_change_is_stored_as_the_member(
        self, store: SqliteEngravaCore, target: object
    ) -> None:
        await _seed_action(store, ActionStatus.PLANNED)
        _, revision, journal = await _action_state(store, "a-1")
        returned = await store.update_action("a-1", status=target)
        assert await _action_state(store, "a-1") == ("EXECUTING", revision + 1, journal + 1)
        [stored] = await store.get_actions("t-1")
        assert stored.status is ActionStatus.EXECUTING
        assert returned.status is ActionStatus.EXECUTING

    @pytest.mark.parametrize("target", [ActionStatus.PLANNED, "PLANNED"], ids=["enum", "str"])
    async def test_an_unchanged_status_stays_a_no_op(
        self, store: SqliteEngravaCore, target: object
    ) -> None:
        await _seed_action(store, ActionStatus.PLANNED)
        before = await _action_state(store, "a-1")
        returned = await store.update_action("a-1", status=target)
        assert await _action_state(store, "a-1") == before
        assert returned.status is ActionStatus.PLANNED

    async def test_a_none_status_stays_a_no_op(self, store: SqliteEngravaCore) -> None:
        await _seed_action(store, ActionStatus.PLANNED)
        before = await _action_state(store, "a-1")
        returned = await store.update_action("a-1", status=None)
        assert await _action_state(store, "a-1") == before
        assert returned.status is ActionStatus.PLANNED

    @pytest.mark.parametrize("target", _ACTION_INVALID_VIA_STORE)
    async def test_rejected_value_raises_the_field_validation_error(
        self, store: SqliteEngravaCore, target: object
    ) -> None:
        await _seed_action(store, ActionStatus.PLANNED)
        before = await _action_state(store, "a-1")
        with pytest.raises(ValidationError) as raised:
            await store.update_action("a-1", status=target)
        assert await _action_state(store, "a-1") == before
        assert [error["loc"] for error in raised.value.errors()] == [("status",)]


# ---------------------------------------------------------------------------
# Archival keeps working without the string bypass
# ---------------------------------------------------------------------------


def _without_updated_at(image: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in image.items() if key != "updated_at"}


async def _update_deltas(store: SqliteEngravaCore, thought_id: str) -> list[dict[str, object]]:
    writer = store.journal
    assert writer is not None
    entries = await writer.get_entries()
    return [
        entry.delta
        for entry in entries
        if entry.mutation_type == "UPDATE_THOUGHT" and entry.target_id == thought_id
    ]


async def _archival_image(
    store: SqliteEngravaCore, thought_id: str, before_status: str
) -> dict[str, object]:
    """Assert the archival committed and journaled; return the journal ``after`` image.

    The image must equal the stored row apart from ``updated_at``, which the
    raw archival write leaves alone and the image stamps.
    """
    stored = await store.get_thought(thought_id)
    assert stored is not None
    assert stored.lifecycle_status is LifecycleStatus.ARCHIVED
    [delta] = await _update_deltas(store, thought_id)
    before = delta["before"]
    after = delta["after"]
    assert isinstance(before, dict)
    assert isinstance(after, dict)
    assert before["lifecycle_status"] == before_status
    assert after["lifecycle_status"] == "ARCHIVED"
    assert _without_updated_at(after) == _without_updated_at(stored.model_dump(mode="json"))
    assert (await store.verify_journal()).valid is True
    return after


_ARCHIVABLE = pytest.mark.parametrize(
    "status", [LifecycleStatus.CREATED, LifecycleStatus.ACTIVE], ids=["created", "active"]
)


class TestArchivalWithoutBypass:
    @_ARCHIVABLE
    async def test_ttl_expiry_archives_and_journals(
        self, store: SqliteEngravaCore, status: LifecycleStatus
    ) -> None:
        await store.create_thought(_thought("t-ttl", status, expires_at=_LONG_AGO))
        result = await store.cleanup_expired()
        assert result.expired_count == 1
        after = await _archival_image(store, "t-ttl", status.value)
        assert after["expires_at"] is None
        assert after["archived_at_cycle"] is None
        assert after["archived_at"] is None

    @_ARCHIVABLE
    async def test_hygiene_archives_and_journals(self, status: LifecycleStatus) -> None:
        conn = await aiosqlite.connect(":memory:")
        conn.row_factory = aiosqlite.Row
        try:
            store = SqliteEngravaCore(
                conn,
                journal_enabled=True,
                hygiene_policy=HygienePolicyConfig(
                    enabled=True, eviction_threshold=1.0, min_inactivity_age_seconds=0
                ),
            )
            await store.ensure_schema()
            # ``action_outcome_score`` supplies the usage signal the run needs to proceed.
            await store.create_thought(
                _thought("t-cold", status, action_outcome_score=0.0, updated_cycle=0)
            )
            result = await store.run_hygiene(current_cycle=7, now=_HYGIENE_NOW)
            assert result.archived_count == 1
            after = await _archival_image(store, "t-cold", status.value)
            assert after["expires_at"] is None
            assert after["archived_at_cycle"] == 7
            [delta] = await _update_deltas(store, "t-cold")
            assert "eviction_reason" in delta
        finally:
            await conn.close()
