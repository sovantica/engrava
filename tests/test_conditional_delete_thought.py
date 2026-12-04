"""What is particular to ``delete_thought``'s conditional form: its children and its callers.

``delete_thought`` hands the delete to ``_delete_thought_atomic``, which also
sweeps orphaned edge, embedding and action rows when the parent row is absent.
A conditional delete must never reach that sweep on a refusal, and the other
callers of the helper (the TTL ``delete`` strategy, hygiene GC) must call
it with the id alone.
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
from typing import TYPE_CHECKING

import pytest

import engrava.infrastructure.sqlite.core.lifecycle as lifecycle_module
import engrava.infrastructure.sqlite.engrava_core as engrava_core_module
from engrava import SqliteEngravaCore, StaleDataError
from tests._conditional_delete_support import ThoughtTarget, action, statement_log
from tests._token_support import connect as open_connection
from tests._token_support import count, spy_on, thought

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import aiosqlite

ORPHAN = (
    "INSERT INTO embedding (embedding_id, owner_type, owner_id, model_name, dimension, "
    "vector_blob, created_at) VALUES ('orphan', 'THOUGHT', 't-1', 'test', 2, x'0000000000000000', "
    "'2026-01-01T00:00:00Z')"
)


@pytest.fixture
async def db() -> AsyncIterator[aiosqlite.Connection]:
    conn = await open_connection()
    await SqliteEngravaCore(conn).ensure_schema()
    await conn.commit()
    yield conn
    await conn.close()


@pytest.fixture
async def target(db: aiosqlite.Connection) -> ThoughtTarget:
    seeded = ThoughtTarget(SqliteEngravaCore(db, journal_enabled=True), db)
    await seeded.seed()
    return seeded


async def _orphans_left_under_a_deleted_thought(target: ThoughtTarget) -> int:
    """Delete ``t-1``, then plant an embedding row under its id (a store without FK enforcement)."""
    assert await target.delete() is True
    await target.db.execute("PRAGMA foreign_keys = OFF")
    await target.db.execute(ORPHAN)
    await target.db.commit()
    return await count(target.db, "embedding")


class TestAnAbsentRowIsNeverSwept:
    async def test_a_token_for_a_deleted_thought_is_stale_and_the_orphan_sweep_does_not_run(
        self, target: ThoughtTarget
    ) -> None:
        token = await target.token()
        embeddings = await _orphans_left_under_a_deleted_thought(target)
        sweep = spy_on(target.store, "_delete_thought_children_explicit")
        helper = spy_on(target.store, "_delete_thought_atomic")

        with pytest.raises(StaleDataError):
            await target.delete(expected_revision=token)

        assert await count(target.db, "embedding") == embeddings
        assert sweep == []
        assert helper == []
        assert not target.db.in_transaction

    async def test_without_an_expectation_the_sweep_still_runs_for_an_absent_id(
        self, target: ThoughtTarget
    ) -> None:
        """Control: an unconditional delete sweeps the orphans; the conditional form must not."""
        embeddings = await _orphans_left_under_a_deleted_thought(target)
        sweep = spy_on(target.store, "_delete_thought_children_explicit")

        deleted = await target.delete()

        assert len(sweep) == 1
        assert await count(target.db, "embedding") == embeddings - 1
        assert deleted is False

    async def test_a_veto_with_a_fresh_token_sweeps_nothing(self, target: ThoughtTarget) -> None:
        await target.install_veto_trigger()
        token = await target.token()
        children = await target.children()
        sweep = spy_on(target.store, "_delete_thought_children_explicit")

        deleted = await target.delete(expected_revision=token)

        assert sweep == []
        assert await target.children() == children
        assert deleted is False


class TestTheVectorEntry:
    @pytest.mark.skipif(
        importlib.util.find_spec("sqlite_vec") is None, reason="sqlite-vec package not installed"
    )
    async def test_a_fresh_token_delete_purges_the_vector_entry_too(
        self, db: aiosqlite.Connection
    ) -> None:
        store = SqliteEngravaCore(db, journal_enabled=True)
        await store._configure_vector_backend(backend_name="sqlite-vec", embedding_dimension=2)
        await store.create_thought(thought("t-1"))
        await store.store_embedding("t-1", [0.5, 0.5])
        await db.commit()
        assert await count(db, "embedding_vec") == 1
        token = (await store.get_thought_versioned("t-1")).token  # type: ignore[union-attr]

        deleted = await store.delete_thought("t-1", expected_revision=token)

        assert await count(db, "embedding") == 0
        assert await count(db, "embedding_vec") == 0
        assert deleted is True

    @pytest.mark.skipif(
        importlib.util.find_spec("sqlite_vec") is None, reason="sqlite-vec package not installed"
    )
    async def test_a_stale_token_leaves_the_vector_entry_alone(
        self, db: aiosqlite.Connection
    ) -> None:
        store = SqliteEngravaCore(db, journal_enabled=True)
        await store._configure_vector_backend(backend_name="sqlite-vec", embedding_dimension=2)
        await store.create_thought(thought("t-1"))
        await store.store_embedding("t-1", [0.5, 0.5])
        await db.commit()
        token = (await store.get_thought_versioned("t-1")).token  # type: ignore[union-attr]
        await store.update_thought("t-1", essence="moved")

        with pytest.raises(StaleDataError):
            await store.delete_thought("t-1", expected_revision=token)

        assert await count(db, "embedding") == 1
        assert await count(db, "embedding_vec") == 1


class TestTheOtherCallersOfTheHelperPassOnlyTheId:
    def test_no_caller_other_than_delete_thought_passes_anything_but_the_id(self) -> None:
        callers: dict[str, list[ast.Call]] = {}
        # The TTL strategy and hygiene GC bodies live in the lifecycle collaborator.
        for module in (engrava_core_module, lifecycle_module):
            tree = ast.parse(inspect.getsource(module))
            for function in ast.walk(tree):
                if not isinstance(function, ast.AsyncFunctionDef | ast.FunctionDef):
                    continue
                for node in ast.walk(function):
                    if (
                        isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "_delete_thought_atomic"
                    ):
                        callers.setdefault(function.name, []).append(node)

        assert {"delete_thought", "_cleanup_expired_batch", "_hygiene_gc"} <= set(callers)
        for name, calls in callers.items():
            if name == "delete_thought":
                continue
            for call in calls:
                assert len(call.args) == 1, name
                assert call.keywords == [], name

    async def test_the_ttl_delete_strategy_calls_the_helper_with_the_id_alone(
        self, db: aiosqlite.Connection
    ) -> None:
        store = SqliteEngravaCore(db, ttl_strategy="delete")
        await store.create_thought(thought("t-1", expires_at="2020-01-01T00:00:00Z"))
        await store.create_action(action("a-1", "t-1"))
        await db.commit()
        helper = spy_on(store, "_delete_thought_atomic")

        result = await store.cleanup_expired()

        assert result.expired_count == 1
        assert helper == [(("t-1",), {})]
        assert await count(db, "thought") == 0
        assert await count(db, "action") == 0

    async def test_an_unconditional_delete_hands_the_helper_no_expectation(
        self, target: ThoughtTarget
    ) -> None:
        helper = spy_on(target.store, "_delete_thought_atomic")

        assert await target.delete() is True
        assert await target.delete(expected_revision=None) is False

        assert [(args, kwargs.get("expectation")) for args, kwargs in helper] == [
            (("t-1",), None),
            (("t-1",), None),
        ]

    async def test_an_unconditional_delete_reads_no_epoch(self, target: ThoughtTarget) -> None:
        """Without an expectation the delete adds no read: the epoch is not touched."""
        statements = statement_log(target.store)

        assert await target.delete() is True

        assert [sql for sql in statements if "_metadata" in sql] == []
        assert [sql for sql in statements if sql.startswith("DELETE FROM thought")] == [
            "DELETE FROM thought WHERE thought_id = ?"
        ]
