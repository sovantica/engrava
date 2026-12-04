"""``execute_mindql`` dispatches each of the ten MindQL mutations to the store's public method.

For every pair, the MindQL statement and the direct Python call run on two identical journaled
stores with a hook recorder. The stored rows, the journal (type and target, in order) and the hook
calls must be equal, and the outcome row must carry the entity's current revision token. Further
classes cover the revision clause, the refusals the domain calls make, and the commit boundary.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from typing import TYPE_CHECKING

import pytest

from engrava import (
    ActionStatus,
    ActionType,
    EdgeRecord,
    EdgeType,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    StaleDataError,
    ThoughtNotFoundError,
    ThoughtRecord,
    ThoughtType,
    VerificationStatus,
)
from engrava.domain.exceptions import (
    ActionNotFoundError,
    EdgeNotFoundError,
    InvalidTransitionError,
)
from engrava.domain.models.action import ActionRecord
from engrava.mindql.parser import MindQLAssignment, MindQLParseError
from tests._mindql_mutation_support import (
    FUTURE,
    RecordingHooks,
    hand_built,
    journal_types,
    run,
    seeded_store,
    table_rows,
    token_of,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    import aiosqlite

_NEW_THOUGHT = (
    "CREATE THOUGHT 'n-1' SET thought_type = OBSERVATION, essence = 'new', content = 'body', "
    "priority = P2, lifecycle_status = ACTIVE, source = 'mql', "
    "metadata.tag = 'x', metadata.deep.k = 2"
)
_NEW_EDGE = (
    "CREATE EDGE 'n-e' SET from_thought_id = 't-2', to_thought_id = 't-3', "
    "edge_type = ASSOCIATED, weight = 0.25, created_cycle = 1, metadata.k = 1"
)
_NEW_ACTION = (
    "CREATE ACTION 'n-a' SET source_thought_id = 't-1', action_type = TOOL_CALL, "
    "intent = 'go', status = PLANNED, verification_status = PENDING"
)


async def _python_create_thought(store: SqliteEngravaCore) -> object:
    return await store.create_thought(
        ThoughtRecord(
            thought_id="n-1",
            thought_type=ThoughtType.OBSERVATION,
            essence="new",
            content="body",
            priority=Priority.P2,
            lifecycle_status=LifecycleStatus.ACTIVE,
            source="mql",
            metadata={"tag": "x", "deep": {"k": 2}},
        )
    )


async def _python_create_edge(store: SqliteEngravaCore) -> object:
    return await store.create_edge(
        EdgeRecord(
            edge_id="n-e",
            from_thought_id="t-2",
            to_thought_id="t-3",
            edge_type=EdgeType.ASSOCIATED,
            weight=0.25,
            created_cycle=1,
            metadata={"k": 1},
        )
    )


async def _python_create_action(store: SqliteEngravaCore) -> object:
    return await store.create_action(
        ActionRecord(
            action_id="n-a",
            source_thought_id="t-1",
            action_type=ActionType.TOOL_CALL,
            intent="go",
            status=ActionStatus.PLANNED,
            verification_status=VerificationStatus.PENDING,
        )
    )


#: (verb, entity, MindQL text, the direct call, the id the outcome row names).
_PAIRS: list[tuple[str, str, str, Callable[[SqliteEngravaCore], Awaitable[object]], str]] = [
    ("CREATE", "thought", _NEW_THOUGHT, _python_create_thought, "n-1"),
    (
        "UPDATE",
        "thought",
        "UPDATE THOUGHT 't-1' SET essence = 'changed', priority = P1",
        lambda s: s.update_thought("t-1", essence="changed", priority="P1"),
        "t-1",
    ),
    ("DELETE", "thought", "DELETE THOUGHT 't-3'", lambda s: s.delete_thought("t-3"), "t-3"),
    (
        "INVALIDATE",
        "thought",
        f"INVALIDATE THOUGHT 't-1' AT '{FUTURE}'",
        lambda s: s.invalidate_thought("t-1", FUTURE),
        "t-1",
    ),
    ("CREATE", "edge", _NEW_EDGE, _python_create_edge, "n-e"),
    (
        "UPDATE",
        "edge",
        "UPDATE EDGE 'e-1' SET weight = 0.75, metadata = JSON '{\"only\": true}'",
        lambda s: s.update_edge("e-1", weight=0.75, metadata={"only": True}),
        "e-1",
    ),
    ("DELETE", "edge", "DELETE EDGE 'e-1'", lambda s: s.delete_edge("e-1"), "e-1"),
    (
        "INVALIDATE",
        "edge",
        f"INVALIDATE EDGE 'e-1' AT '{FUTURE}'",
        lambda s: s.invalidate_edge("e-1", FUTURE),
        "e-1",
    ),
    ("CREATE", "action", _NEW_ACTION, _python_create_action, "n-a"),
    (
        "UPDATE",
        "action",
        "UPDATE ACTION 'a-1' SET status = EXECUTING",
        lambda s: s.update_action("a-1", status="EXECUTING"),
        "a-1",
    ),
]
_IDS = [f"{verb}-{entity}" for verb, entity, *_ in _PAIRS]


async def _observe(conn: aiosqlite.Connection, recorder: RecordingHooks) -> dict[str, list[object]]:
    """The state two stores must share: rows, journal order and hook calls."""
    return {
        "thought": list(await table_rows(conn, "thought")),
        "edge": list(await table_rows(conn, "edge")),
        "action": list(await table_rows(conn, "action")),
        "journal": list(await journal_types(conn)),
        "hooks": list(recorder.calls),
    }


class TestEachCommandDoesItsDomainCall:
    """The state a statement leaves equals what the direct call leaves on an identical store."""

    @pytest.mark.parametrize(("verb", "entity", "text", "direct", "target"), _PAIRS, ids=_IDS)
    async def test_the_state_equals_the_direct_calls(
        self,
        verb: str,
        entity: str,
        text: str,
        direct: Callable[[SqliteEngravaCore], Awaitable[object]],
        target: str,
    ) -> None:
        """Rows, journal entries in type and order, and hook calls are the same."""
        mql_conn, mql_store, mql_hooks = await seeded_store()
        py_conn, py_store, py_hooks = await seeded_store()
        try:
            before = await _observe(mql_conn, mql_hooks)

            await run(mql_store, text)
            await direct(py_store)

            after = await _observe(mql_conn, mql_hooks)
            assert after == await _observe(py_conn, py_hooks), (verb, entity)
            # The control: the call changed something, so equal states are not both unchanged.
            assert after != before, (verb, entity)
        finally:
            await mql_conn.close()
            await py_conn.close()

    @pytest.mark.parametrize(("verb", "entity", "text", "direct", "target"), _PAIRS, ids=_IDS)
    async def test_the_outcome_row_carries_the_current_token(
        self,
        verb: str,
        entity: str,
        text: str,
        direct: Callable[[SqliteEngravaCore], Awaitable[object]],
        target: str,
    ) -> None:
        """One row: command, entity, id and the token ``get_*_versioned`` returns afterwards."""
        conn, store, _ = await seeded_store()
        try:
            result = await run(store, text)

            assert result.command == verb
            assert result.columns == ["command", "entity", "id", "revision"]
            assert result.count is None
            assert len(result.rows) == 1
            row = result.rows[0]
            assert (row["command"], row["entity"], row["id"]) == (verb, entity, target)
            if verb == "DELETE":
                assert row["revision"] is None
            else:
                assert row["revision"] == await token_of(store, entity, target)
        finally:
            await conn.close()


class TestMetadataPaths:
    """``metadata.*`` assembles nested keys, and an UPDATE replaces the mapping whole."""

    async def test_create_assembles_nested_metadata_paths(self) -> None:
        """Two paths with a shared head become one nested mapping on the stored thought."""
        conn, store, hooks = await seeded_store()
        try:
            await run(store, _NEW_THOUGHT)

            stored = await store.get_thought("n-1")
            assert stored is not None
            assert stored.metadata == {"tag": "x", "deep": {"k": 2}}
            # The control: the CREATE reached the store's hook, as the Python call does.
            assert ("on_store", "n-1") in hooks.calls
        finally:
            await conn.close()

    async def test_create_takes_a_whole_metadata_mapping(self) -> None:
        """``metadata = JSON '...'`` is the stored mapping, keys with spaces and dots included."""
        conn, store, _ = await seeded_store()
        try:
            text = _NEW_THOUGHT.replace(
                "metadata.tag = 'x', metadata.deep.k = 2",
                'metadata = JSON \'{"a b": 1, "k.v": {"z": 2}}\'',
            )

            await run(store, text)

            stored = await store.get_thought("n-1")
            assert stored is not None
            assert stored.metadata == {"a b": 1, "k.v": {"z": 2}}
        finally:
            await conn.close()

    async def test_update_with_a_whole_mapping_replaces_the_stored_one(self) -> None:
        """The stored ``{"keep", "nest"}`` is gone after ``metadata = JSON '...'``, not merged."""
        conn, store, _ = await seeded_store()
        try:
            before = await store.get_thought("t-1")
            assert before is not None
            assert before.metadata == {"keep": 1, "nest": {"x": 1}}

            await run(store, "UPDATE THOUGHT 't-1' SET metadata = JSON '{\"fresh\": true}'")

            stored = await store.get_thought("t-1")
            assert stored is not None
            assert stored.metadata == {"fresh": True}
        finally:
            await conn.close()

    async def test_update_with_nested_paths_replaces_the_stored_mapping_too(self) -> None:
        """``metadata.a = 1`` is the one-key mapping ``{"a": 1}``; the old keys are gone."""
        conn, store, _ = await seeded_store()
        try:
            await run(store, "UPDATE THOUGHT 't-1' SET metadata.a.b = 1, metadata.c = 'x'")

            stored = await store.get_thought("t-1")
            assert stored is not None
            assert stored.metadata == {"a": {"b": 1}, "c": "x"}
        finally:
            await conn.close()

    async def test_update_edge_replaces_the_mapping_whole(self) -> None:
        """The same replacement holds for an edge."""
        conn, store, _ = await seeded_store()
        try:
            await run(store, "UPDATE EDGE 'e-1' SET metadata.only = 1")
            await run(store, "UPDATE EDGE 'e-1' SET metadata.other = 2")

            stored = await store.get_edge_versioned("e-1")
            assert stored is not None
            assert stored.record.metadata == {"other": 2}
        finally:
            await conn.close()

    async def test_provenance_and_consolidated_from_pass_their_value_as_given(self) -> None:
        """``NULL`` clears ``consolidated_from``; a JSON array sets it."""
        conn, store, _ = await seeded_store()
        try:
            await run(store, "UPDATE THOUGHT 't-1' SET consolidated_from = JSON '[\"t-2\"]'")
            first = await store.get_thought("t-1")
            await run(store, "UPDATE THOUGHT 't-1' SET consolidated_from = NULL")
            second = await store.get_thought("t-1")

            assert first is not None
            assert first.consolidated_from == ["t-2"]
            assert second is not None
            assert second.consolidated_from is None
        finally:
            await conn.close()


class TestAReadHookAndAccessTrackingStayOutOfAMutation:
    """The outcome's revision is read privately: no hook, no buffered access, no record."""

    @pytest.mark.parametrize(("verb", "entity", "text", "direct", "target"), _PAIRS, ids=_IDS)
    async def test_a_raising_retrieval_hook_is_never_called(
        self,
        verb: str,
        entity: str,
        text: str,
        direct: Callable[[SqliteEngravaCore], Awaitable[object]],
        target: str,
    ) -> None:
        """The mutation succeeds, the hook records no retrieval, and no access is buffered."""
        hooks = RecordingHooks(retrieval_raises=True)
        conn, store, _ = await seeded_store(hooks=hooks)
        try:
            result = await run(store, text)

            assert [call for call in hooks.calls if call[0] == "on_retrieve"] == [], (verb, entity)
            assert dict(store._access_buffer._pending) == {}, (verb, entity)
            assert result.rows[0]["id"] == target
        finally:
            await conn.close()

    async def test_the_public_getter_does_both_so_the_checks_above_can_fail(self) -> None:
        """The control: ``get_thought_versioned`` calls the hook and buffers an access."""
        hooks = RecordingHooks()
        conn, store, _ = await seeded_store(hooks=hooks)
        try:
            await store.get_thought_versioned("t-1")

            assert ("on_retrieve", "t-1") in hooks.calls
            assert "t-1" in store._access_buffer._pending
        finally:
            await conn.close()


_GUARDED = [
    ("thought", "t-1", "UPDATE THOUGHT 't-1' SET essence = 'guarded'"),
    ("thought", "t-3", "DELETE THOUGHT 't-3'"),
    ("thought", "t-1", f"INVALIDATE THOUGHT 't-1' AT '{FUTURE}'"),
    ("edge", "e-1", "UPDATE EDGE 'e-1' SET weight = 0.9"),
    ("edge", "e-1", "DELETE EDGE 'e-1'"),
    ("edge", "e-1", f"INVALIDATE EDGE 'e-1' AT '{FUTURE}'"),
    ("action", "a-1", "UPDATE ACTION 'a-1' SET status = EXECUTING"),
]


class TestTheRevisionClause:
    """``EXPECT REVISION`` is forwarded: a current token applies, a stale one changes nothing."""

    @pytest.mark.parametrize(("entity", "entity_id", "text"), _GUARDED)
    async def test_a_current_token_succeeds(self, entity: str, entity_id: str, text: str) -> None:
        """The token read before the statement lets it through."""
        conn, store, _ = await seeded_store()
        try:
            token = await token_of(store, entity, entity_id)
            before = await _observe(conn, RecordingHooks())

            result = await run(store, f"{text} EXPECT REVISION '{token}'")

            assert await _observe(conn, RecordingHooks()) != before
            assert result.rows[0]["id"] == entity_id
        finally:
            await conn.close()

    @pytest.mark.parametrize(("entity", "entity_id", "text"), _GUARDED)
    async def test_a_stale_token_raises_and_changes_nothing(
        self, entity: str, entity_id: str, text: str
    ) -> None:
        """After another write moved the row, the old token is refused and no row changes."""
        conn, store, _ = await seeded_store()
        try:
            stale = await token_of(store, entity, entity_id)
            if entity == "thought":
                await store.update_thought(entity_id, essence="moved on")
            elif entity == "edge":
                await store.update_edge(entity_id, weight=0.1)
            else:
                await store.update_action(entity_id, status="EXECUTING")
                text = text.replace("EXECUTING", "FAILED")
            before = await _observe(conn, RecordingHooks())

            with pytest.raises(StaleDataError):
                await run(store, f"{text} EXPECT REVISION '{stale}'")

            assert await _observe(conn, RecordingHooks()) == before
        finally:
            await conn.close()

    @pytest.mark.parametrize(("entity", "entity_id", "text"), _GUARDED)
    async def test_without_the_clause_it_applies_unguarded(
        self, entity: str, entity_id: str, text: str
    ) -> None:
        """No clause, no guard: the statement applies even though a token would be stale."""
        conn, store, _ = await seeded_store()
        try:
            if entity == "thought":
                await store.update_thought(entity_id, essence="moved on")
            elif entity == "edge":
                await store.update_edge(entity_id, weight=0.1)
            before = await _observe(conn, RecordingHooks())

            await run(store, text)

            assert await _observe(conn, RecordingHooks()) != before
        finally:
            await conn.close()

    async def test_the_token_of_an_outcome_row_guards_the_next_statement(self) -> None:
        """Chaining: the row of one mutation is the expectation of the next."""
        conn, store, _ = await seeded_store()
        try:
            first = await run(store, "UPDATE THOUGHT 't-1' SET essence = 'one'")
            token = first.rows[0]["revision"]

            await run(
                store,
                f"UPDATE THOUGHT 't-1' SET essence = 'two' EXPECT REVISION '{token}'",  # noqa: S608 -- MindQL text
            )
            with pytest.raises(StaleDataError):
                await run(
                    store,
                    f"UPDATE THOUGHT 't-1' SET essence = 'three' EXPECT REVISION '{token}'",  # noqa: S608 -- MindQL text
                )

            stored = await store.get_thought("t-1")
            assert stored is not None
            assert stored.essence == "two"
        finally:
            await conn.close()


class TestDomainRefusalsPropagate:
    """A mutation is refused as the Python call is, and a refusal leaves no row behind."""

    async def test_update_with_an_unknown_field_raises_the_domain_value_error(self) -> None:
        """``update_thought`` names the unknown field; so does ``update_edge``."""
        conn, store, _ = await seeded_store()
        try:
            before = await _observe(conn, RecordingHooks())

            with pytest.raises(ValueError, match="no field named 'bogus'") as thought_error:
                await run(store, "UPDATE THOUGHT 't-1' SET bogus = 1")
            with pytest.raises(ValueError, match="no field named 'bogus'") as edge_error:
                await run(store, "UPDATE EDGE 'e-1' SET bogus = 1")

            assert await _observe(conn, RecordingHooks()) == before
            assert not isinstance(thought_error.value, MindQLParseError)
            assert not isinstance(edge_error.value, MindQLParseError)
        finally:
            await conn.close()

    async def test_update_action_with_another_field_is_refused(self) -> None:
        """Only ``status`` and ``verification_status`` are assignable on an action."""
        conn, store, _ = await seeded_store()
        try:
            before = await _observe(conn, RecordingHooks())

            with pytest.raises(MindQLParseError, match="assigns only status"):
                await run(store, "UPDATE ACTION 'a-1' SET intent = 'rewritten'")

            assert await _observe(conn, RecordingHooks()) == before
        finally:
            await conn.close()

    async def test_update_action_checks_the_transition_as_the_domain_does(self) -> None:
        """PLANNED to CONFIRMED is an illegal jump; the domain's error propagates."""
        conn, store, _ = await seeded_store()
        try:
            with pytest.raises(InvalidTransitionError):
                await run(store, "UPDATE ACTION 'a-1' SET status = CONFIRMED")
        finally:
            await conn.close()

    @pytest.mark.parametrize(
        ("text", "error"),
        [
            ("DELETE THOUGHT 'missing'", ThoughtNotFoundError),
            ("DELETE EDGE 'missing'", EdgeNotFoundError),
            ("UPDATE THOUGHT 'missing' SET essence = 'x'", ThoughtNotFoundError),
            ("UPDATE EDGE 'missing' SET weight = 0.5", EdgeNotFoundError),
            ("UPDATE ACTION 'missing' SET status = EXECUTING", ActionNotFoundError),
            (f"INVALIDATE THOUGHT 'missing' AT '{FUTURE}'", ThoughtNotFoundError),
            (f"INVALIDATE EDGE 'missing' AT '{FUTURE}'", EdgeNotFoundError),
        ],
    )
    async def test_an_id_that_names_nothing_raises_the_not_found_error(
        self, text: str, error: type[Exception]
    ) -> None:
        """A delete of a missing id is a refusal, like every other write on one."""
        conn, store, _ = await seeded_store()
        try:
            before = await _observe(conn, RecordingHooks())

            with pytest.raises(error):
                await run(store, text)

            assert await _observe(conn, RecordingHooks()) == before
        finally:
            await conn.close()

    @pytest.mark.parametrize(
        ("text", "table", "error", "rows"),
        [
            (_NEW_THOUGHT.replace("'n-1'", "'t-1'"), "thought", ValueError, 3),
            (_NEW_EDGE.replace("'n-e'", "'e-1'"), "edge", sqlite3.IntegrityError, 1),
            (_NEW_ACTION.replace("'n-a'", "'a-1'"), "action", sqlite3.IntegrityError, 1),
        ],
    )
    async def test_a_second_create_with_the_same_id_is_refused(
        self, text: str, table: str, error: type[Exception], rows: int
    ) -> None:
        """The key refusal is the Python call's own, and no second row exists."""
        conn, store, _ = await seeded_store()
        try:
            before = await _observe(conn, RecordingHooks())

            with pytest.raises(error) as raised:
                await run(store, text)

            assert not isinstance(raised.value, MindQLParseError)
            assert await _observe(conn, RecordingHooks()) == before
            cursor = await conn.execute(f"SELECT COUNT(*) FROM {table}")  # noqa: S608 -- a test literal
            row = await cursor.fetchone()
            assert row is not None
            assert row[0] == rows
        finally:
            await conn.close()

    async def test_a_delete_a_trigger_vetoes_is_a_refusal(self) -> None:
        """``delete_thought`` returns ``False`` for a vetoed delete; the statement raises."""
        conn, store, _ = await seeded_store()
        try:
            await conn.execute(
                "CREATE TRIGGER veto BEFORE DELETE ON thought BEGIN SELECT RAISE(IGNORE); END"
            )
            await conn.commit()
            assert await store.delete_thought("t-3") is False, "the control: the trigger vetoes"
            before = await _observe(conn, RecordingHooks())

            with pytest.raises(ThoughtNotFoundError):
                await run(store, "DELETE THOUGHT 't-3'")

            assert await _observe(conn, RecordingHooks()) == before
        finally:
            await conn.close()

    async def test_a_create_value_the_model_refuses_names_the_field_and_writes_nothing(
        self,
    ) -> None:
        """A bad enum value is a parse error that names ``priority``; no row appears."""
        conn, store, _ = await seeded_store()
        try:
            before = await _observe(conn, RecordingHooks())

            with pytest.raises(MindQLParseError, match="priority") as raised:
                await run(store, _NEW_THOUGHT.replace("priority = P2", "priority = P9"))

            assert await _observe(conn, RecordingHooks()) == before
            assert "P9" not in str(raised.value)
        finally:
            await conn.close()

    async def test_a_create_with_a_field_the_record_lacks_is_refused(self) -> None:
        """The model would drop an unknown name silently; the dispatcher refuses it instead."""
        conn, store, _ = await seeded_store()
        try:
            before = await _observe(conn, RecordingHooks())

            with pytest.raises(MindQLParseError, match="no field named 'bogus'"):
                await run(store, _NEW_THOUGHT + ", bogus = 1")

            assert await _observe(conn, RecordingHooks()) == before
        finally:
            await conn.close()

    async def test_a_hand_built_names_collision_is_refused_before_the_call(self) -> None:
        """An UPDATE cannot assign the id, ``expected_revision`` or ``self``."""
        conn, store, _ = await seeded_store()
        try:
            for name in ("thought_id", "expected_revision", "self"):
                plan = hand_built(
                    "UPDATE",
                    "thought",
                    assignments=(MindQLAssignment(path=(name,), value="x"),),
                )
                with pytest.raises(MindQLParseError, match=name):
                    await store.execute_mindql(plan)
        finally:
            await conn.close()


class TestTheCommitBoundaryIsTheDomainCalls:
    """The dispatcher adds no transaction, savepoint or commit of its own."""

    async def test_a_window_holds_the_write_until_it_commits(self, tmp_path: Path) -> None:
        """Inside ``suspend_auto_commit`` a mutation is not durable until the window closes."""
        path = str(tmp_path / "window.db")
        conn, store, _ = await seeded_store(path)
        try:
            async with store.suspend_auto_commit():
                await run(store, "UPDATE THOUGHT 't-1' SET essence = 'in the window'")
                assert _stored_essence(path, "t-1") == "essence of t-1"
            assert _stored_essence(path, "t-1") == "in the window"
        finally:
            await conn.close()

    async def test_a_window_rollback_removes_every_kind_of_mutation(self, tmp_path: Path) -> None:
        """An exception in the window undoes creates, updates and deletes alike."""
        path = str(tmp_path / "rollback.db")
        conn, store, _ = await seeded_store(path)
        try:
            before = await _observe(conn, RecordingHooks())

            async def abandoned_window() -> None:
                async with store.suspend_auto_commit():
                    await run(store, _NEW_THOUGHT)
                    await run(store, "UPDATE THOUGHT 't-1' SET essence = 'in the window'")
                    await run(store, "DELETE THOUGHT 't-3'")
                    msg = "abandon the window"
                    raise RuntimeError(msg)

            with pytest.raises(RuntimeError, match="abandon"):
                await abandoned_window()

            assert await _observe(conn, RecordingHooks()) == before
        finally:
            await conn.close()

    async def test_a_no_op_action_update_leaves_the_pending_transaction_alone(
        self, tmp_path: Path
    ) -> None:
        """Outside a window, unrelated pending work survives a no-op ``UPDATE ACTION``."""
        path = str(tmp_path / "pending.db")
        conn, store, _ = await seeded_store(path)
        try:
            await conn.execute("INSERT INTO _metadata (key, value) VALUES ('pending', '1')")
            assert conn.in_transaction

            await run(store, "UPDATE ACTION 'a-1' SET status = PLANNED")

            assert conn.in_transaction, "a no-op update commits nothing"
            await conn.rollback()
            cursor = await conn.execute("SELECT COUNT(*) FROM _metadata WHERE key = 'pending'")
            row = await cursor.fetchone()
            assert row is not None
            assert row[0] == 0
        finally:
            await conn.close()

    async def test_a_real_change_commits_as_the_python_call_does(self, tmp_path: Path) -> None:
        """The control: a real update outside a window is durable once the call returns."""
        path = str(tmp_path / "durable.db")
        conn, store, _ = await seeded_store(path)
        try:
            await run(store, "UPDATE ACTION 'a-1' SET status = EXECUTING")

            assert not conn.in_transaction
            assert _stored_status(path, "a-1") == "EXECUTING"
        finally:
            await conn.close()


def _stored_essence(path: str, thought_id: str) -> str:
    """Read a thought's essence through a second connection, so only committed state shows."""
    with closing(sqlite3.connect(path)) as other:
        row = other.execute(
            "SELECT essence FROM thought WHERE thought_id = ?", (thought_id,)
        ).fetchone()
    return str(row[0])


def _stored_status(path: str, action_id: str) -> str:
    """Read an action's status through a second connection."""
    with closing(sqlite3.connect(path)) as other:
        row = other.execute(
            "SELECT status FROM action WHERE action_id = ?", (action_id,)
        ).fetchone()
    return str(row[0])
