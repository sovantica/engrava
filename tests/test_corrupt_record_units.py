"""The units inside one call: auto-cleanup, derivation and dreaming meet a damaged record.

``create_thought`` and ``update_thought`` commit their write first; the cadence
auto-cleanup that follows is a unit of its own. When it meets a damaged expired record
it writes nothing and is reported as one WARNING, because the call it rides on has
already succeeded; an explicit ``cleanup_expired()`` raises. The derivation run after a
``create_thought`` is a unit too: it checks every existing row a child would reuse
before it writes the first child, whatever ``on_error`` says, and the committed source
stands. ``derive_existing`` refuses a damaged source before the producer runs, and before
every no-op that would otherwise report a clean result for it: no producer registered, a
call nested in a derivation, a source that is itself a derived record.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pytest

from engrava import (
    CorruptRecordError,
    DefaultEngravaHooks,
    DeriveContext,
    DerivedRecord,
    DeriveGates,
    DeriveResult,
    Priority,
    SourceThoughtNotFoundError,
    SqliteEngravaCore,
    ThoughtType,
)
from engrava.domain.enums import EdgeType, KnowledgeSource
from engrava.domain.models.edge import EdgeRecord
from engrava.infrastructure.sqlite.engrava_core import _IN_DERIVATION, _derived_thought_id
from tests._corrupt_record_support import (
    SENTINEL,
    THOUGHT_DAMAGES,
    Damage,
    RecordingHandler,
    damage_thought,
    new_store,
    open_connection,
    thought,
)
from tests._corrupt_record_writes_support import StatementSpy, record_writes, world

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

    import aiosqlite

    from engrava.domain.models.thought import ThoughtRecord

_LONG_AGO = "2000-01-01T00:00:00+00:00"
_DAMAGES = [
    next(d for d in THOUGHT_DAMAGES if d.name == "top-level-array"),
    next(d for d in THOUGHT_DAMAGES if d.name == "invalid-utf8-metadata-text"),
    next(d for d in THOUGHT_DAMAGES if d.name == "provenance-fails-its-model"),
]
_CORE_LOGGER = "engrava.infrastructure.sqlite.engrava_core"


@pytest.fixture(params=[False, True], ids=["journal-off", "journal-on"])
def journaling(request: pytest.FixtureRequest) -> bool:
    return bool(request.param)


@pytest.fixture
async def conn() -> AsyncIterator[aiosqlite.Connection]:
    connection = await open_connection()
    yield connection
    await connection.close()


@pytest.fixture
def log() -> RecordingHandler:
    handler = RecordingHandler()
    logger = logging.getLogger("engrava")
    previous = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    yield handler
    logger.removeHandler(handler)
    logger.setLevel(previous)


class TestAutoCleanup:
    """The cadence cleanup rides on a call that has already succeeded."""

    @pytest.fixture(params=["archive", "delete"])
    def strategy(self, request: pytest.FixtureRequest) -> str:
        return str(request.param)

    @pytest.fixture
    async def store(
        self, conn: aiosqlite.Connection, journaling: bool, strategy: str
    ) -> SqliteEngravaCore:
        s = await new_store(
            conn,
            journaling=journaling,
            ttl_strategy=strategy,
            ttl_check_every_n=1,
        )
        await s.create_thought(thought("other"))
        await s.create_thought(thought("expired-ok"))
        await s.create_thought(thought("damaged"))
        await conn.execute(
            "UPDATE thought SET expires_at = ? WHERE thought_id != 'other'", (_LONG_AGO,)
        )
        await conn.commit()
        return s

    def _watch_cleanup(self, store: SqliteEngravaCore, conn: aiosqlite.Connection) -> list[str]:
        """Record the statements of the cleanup unit only (not of the call it rides on)."""
        recorded: list[str] = []
        original = store.cleanup_expired

        async def spied(*args: object, **kwargs: object) -> object:
            with StatementSpy(conn).watch() as statements:
                try:
                    return await original(*args, **kwargs)  # type: ignore[arg-type]
                finally:
                    recorded.extend(statements)

        store.cleanup_expired = spied  # type: ignore[method-assign,assignment]
        return recorded

    @pytest.mark.parametrize("damage", _DAMAGES, ids=repr)
    async def test_create_thought_returns_its_record_and_the_cleanup_writes_nothing(
        self,
        store: SqliteEngravaCore,
        conn: aiosqlite.Connection,
        log: RecordingHandler,
        damage: Damage,
    ) -> None:
        await damage_thought(conn, "damaged", damage)
        cleanup_statements = self._watch_cleanup(store, conn)
        before = await world(conn)

        created = await store.create_thought(thought("new"))

        assert record_writes(cleanup_statements) == []
        after = await world(conn)
        assert created.thought_id == "new"
        assert [row[0] for row in after["thought"]] == sorted(
            [row[0] for row in before["thought"]] + ["new"]
        )
        assert {row[0]: row for row in after["thought"] if row[0] != "new"} == {
            row[0]: row for row in before["thought"]
        }
        warnings = [
            r for r in log.records if r.levelno == logging.WARNING and r.name == _CORE_LOGGER
        ]
        assert len(warnings) == 1
        text = log.format(warnings[0])
        assert "damaged" in text
        assert " ".join(damage.columns) in text.replace(",", "")
        assert all(cause in text for cause in damage.cause_types)
        assert SENTINEL not in text
        assert warnings[0].exc_info is None
        assert all(SENTINEL not in line for line in log.formatted())

    @pytest.mark.parametrize("damage", _DAMAGES[:2], ids=repr)
    async def test_update_thought_returns_its_record_and_the_cleanup_writes_nothing(
        self,
        store: SqliteEngravaCore,
        conn: aiosqlite.Connection,
        log: RecordingHandler,
        damage: Damage,
    ) -> None:
        await damage_thought(conn, "damaged", damage)
        cleanup_statements = self._watch_cleanup(store, conn)

        updated = await store.update_thought("other", essence="changed")

        assert updated.essence == "changed"
        assert record_writes(cleanup_statements) == []
        warnings = [
            r for r in log.records if r.levelno == logging.WARNING and r.name == _CORE_LOGGER
        ]
        assert len(warnings) == 1
        assert "damaged" in log.format(warnings[0])

    @pytest.mark.parametrize("damage", _DAMAGES[:2], ids=repr)
    async def test_an_explicit_cleanup_raises(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection, damage: Damage
    ) -> None:
        await damage_thought(conn, "damaged", damage)
        before = await world(conn)

        with pytest.raises(CorruptRecordError) as caught:
            await store.cleanup_expired()

        assert caught.value.record_id == "damaged"
        assert await world(conn) == before

    async def test_control_without_damage_the_cleanup_runs_and_logs_nothing(
        self, store: SqliteEngravaCore, log: RecordingHandler, strategy: str
    ) -> None:
        await store.create_thought(thought("new"))

        assert not [r for r in log.records if r.levelno >= logging.WARNING]
        if strategy == "delete":
            assert await store.get_thought("expired-ok") is None


class _Pair(DefaultEngravaHooks):
    """Derive two children from every source, and record every source it was asked about."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    async def derive_records(
        self, thought: ThoughtRecord, ctx: DeriveContext
    ) -> Sequence[DerivedRecord]:
        self.seen.append(thought.thought_id)
        return [
            DerivedRecord(
                content=f"{thought.content} [{tag}]",
                thought_type=ThoughtType.OBSERVATION,
                priority=Priority.P3,
            )
            for tag in ("first", "second")
        ]


class _ReadingPair(_Pair):
    """A producer that reads a stored record of its own before it derives anything."""

    store: SqliteEngravaCore | None = None
    reads: str | None = None

    async def derive_records(
        self, thought: ThoughtRecord, ctx: DeriveContext
    ) -> Sequence[DerivedRecord]:
        if self.store is not None and self.reads is not None:
            await self.store.get_thought(self.reads)
        return await super().derive_records(thought, ctx)


@pytest.fixture(params=["raise", "log"])
def on_error(request: pytest.FixtureRequest) -> str:
    return str(request.param)


class TestDerivation:
    async def _setup(
        self, conn: aiosqlite.Connection, journaling: bool, on_error: str
    ) -> tuple[SqliteEngravaCore, _Pair]:
        """A store whose automatic trigger is off, so a test chooses when derivation runs."""
        producer = _Pair()
        store = await new_store(
            conn,
            journaling=journaling,
            hooks=producer,
            derive_gates=DeriveGates(enabled=False, on_error=on_error),  # type: ignore[arg-type]
        )
        return store, producer

    @pytest.mark.parametrize("damage", _DAMAGES, ids=repr)
    async def test_a_damaged_child_after_a_healthy_one_refuses_the_whole_run(
        self,
        conn: aiosqlite.Connection,
        journaling: bool,
        on_error: str,
        damage: Damage,
    ) -> None:
        store, producer = await self._setup(conn, journaling, on_error)
        second = _derived_thought_id("X [second]")
        # The first child does not exist yet; the second one is stored and damaged.
        await store.create_thought(thought(second, content="X [second]"))
        await damage_thought(conn, second, damage)
        store._derive_gates = DeriveGates(enabled=True, on_error=on_error)  # type: ignore[arg-type]
        before = await world(conn)

        with pytest.raises(CorruptRecordError) as caught:
            await store.create_thought(thought("src", content="X"))

        error = caught.value
        assert (error.record_kind, error.record_id) == ("thought", second)
        assert error.columns == damage.columns
        assert producer.seen == ["src"]
        after = await world(conn)
        # The source is stored (and journaled); no child and no edge was written.
        assert [r[0] for r in after["thought"]] == sorted(
            [r[0] for r in before["thought"]] + ["src"]
        )
        assert after["edge"] == []
        assert len(after["journal_entry"]) == len(before["journal_entry"]) + (
            1 if journaling else 0
        )
        assert {r[0]: r for r in after["thought"] if r[0] != "src"} == {
            r[0]: r for r in before["thought"]
        }

    async def test_derive_existing_counts_a_damaged_child_as_neither_skip_nor_failure(
        self, conn: aiosqlite.Connection, journaling: bool, on_error: str
    ) -> None:
        store, _producer = await self._setup(conn, journaling, on_error)
        await store.create_thought(thought("src", content="X"))
        second = _derived_thought_id("X [second]")
        await store.create_thought(thought(second, content="X [second]"))
        await damage_thought(conn, second, _DAMAGES[0])
        before = await world(conn)

        with pytest.raises(CorruptRecordError) as caught:
            await store.derive_existing("src")

        assert caught.value.record_id == second
        assert await world(conn) == before

    @pytest.mark.parametrize("damage", _DAMAGES[:2], ids=repr)
    async def test_a_producer_that_reads_a_damaged_record_fails_the_run_whatever_on_error_says(
        self, conn: aiosqlite.Connection, journaling: bool, on_error: str, damage: Damage
    ) -> None:
        """It is the store's failure, not the producer's, so ``on_error="log"`` cannot skip it."""
        producer = _ReadingPair()
        store = await new_store(
            conn,
            journaling=journaling,
            hooks=producer,
            derive_gates=DeriveGates(enabled=False, on_error=on_error),  # type: ignore[arg-type]
        )
        producer.store = store
        await store.create_thought(thought("src", content="X"))
        await store.create_thought(thought("other", content="Y"))
        await damage_thought(conn, "other", damage)
        producer.reads = "other"
        before = await world(conn)

        with pytest.raises(CorruptRecordError) as caught:
            await store.derive_existing("src")

        assert (caught.value.record_kind, caught.value.record_id) == ("thought", "other")
        assert SENTINEL not in str(caught.value)
        assert await world(conn) == before  # no child, no edge, no journal entry

    async def test_a_corrupt_record_met_while_persisting_a_child_is_never_logged_away(
        self, conn: aiosqlite.Connection, journaling: bool, on_error: str
    ) -> None:
        """Late detection (the row went bad after the run's check) is not a skipped child either."""
        store, _ = await self._setup(conn, journaling, on_error)
        await store.create_thought(thought("src", content="X"))

        async def persist(*args: object, **kwargs: object) -> bool:
            raise CorruptRecordError(
                record_kind="thought",
                record_id="child",
                columns=("metadata_json",),
                cause_types=("ValidationError",),
            )

        store._persist_derived_child = persist  # type: ignore[method-assign,assignment]

        with pytest.raises(CorruptRecordError):
            await store.derive_existing("src")

    async def test_derive_existing_on_a_damaged_source_never_calls_the_producer(
        self, conn: aiosqlite.Connection, journaling: bool, on_error: str
    ) -> None:
        store, producer = await self._setup(conn, journaling, on_error)
        await store.create_thought(thought("src", content="X"))
        await damage_thought(conn, "src", _DAMAGES[1])
        before = await world(conn)

        with pytest.raises(CorruptRecordError) as caught:
            await store.derive_existing("src")

        assert (caught.value.record_kind, caught.value.record_id) == ("thought", "src")
        assert producer.seen == []
        assert await world(conn) == before

    async def test_a_damaged_derived_child_is_refused_not_skipped_as_already_derived(
        self, conn: aiosqlite.Connection, journaling: bool, on_error: str
    ) -> None:
        """A source with an outgoing DERIVED_FROM edge is a clean no-op; damaged, it raises."""
        store, producer = await self._setup(conn, journaling, on_error)
        await store.create_thought(thought("src", content="X"))
        await store.derive_existing("src")
        child = _derived_thought_id("X [first]")
        producer.seen.clear()
        assert await store.derive_existing(child) == DeriveResult(thought_id=child)
        await damage_thought(conn, child, _DAMAGES[0])

        with pytest.raises(CorruptRecordError) as caught:
            await store.derive_existing(child)

        assert caught.value.record_id == child
        assert producer.seen == []

    async def test_a_damaged_source_is_refused_inside_a_nested_derivation_too(
        self, conn: aiosqlite.Connection, journaling: bool, on_error: str
    ) -> None:
        """A call nested in a derivation is a no-op for a readable source, not for a damaged one."""
        store, producer = await self._setup(conn, journaling, on_error)
        await store.create_thought(thought("src", content="X"))
        token = _IN_DERIVATION.set(True)
        try:
            assert await store.derive_existing("src") == DeriveResult(thought_id="src")
            await damage_thought(conn, "src", _DAMAGES[0])
            before = await world(conn)

            with pytest.raises(CorruptRecordError) as caught:
                await store.derive_existing("src")
        finally:
            _IN_DERIVATION.reset(token)

        assert (caught.value.record_kind, caught.value.record_id) == ("thought", "src")
        assert producer.seen == []
        assert await world(conn) == before

    @pytest.mark.parametrize("damage", _DAMAGES, ids=repr)
    async def test_a_damaged_source_with_a_derived_identity_is_refused_not_skipped(
        self, conn: aiosqlite.Connection, journaling: bool, on_error: str, damage: Damage
    ) -> None:
        """An id that is its content's address marks a derived record: a no-op, unless damaged."""
        store, producer = await self._setup(conn, journaling, on_error)
        marked = _derived_thought_id("X [second]")
        await store.create_thought(thought(marked, content="X [second]"))
        assert await store.derive_existing(marked) == DeriveResult(thought_id=marked)
        await damage_thought(conn, marked, damage)
        before = await world(conn)

        with pytest.raises(CorruptRecordError) as caught:
            await store.derive_existing(marked)

        assert caught.value.record_id == marked
        assert caught.value.columns == damage.columns
        assert producer.seen == []
        assert await world(conn) == before

    @pytest.mark.parametrize("damage", _DAMAGES, ids=repr)
    async def test_a_damaged_source_with_a_derived_edge_is_refused_not_skipped(
        self, conn: aiosqlite.Connection, journaling: bool, on_error: str, damage: Damage
    ) -> None:
        """An outgoing DERIVED_FROM edge marks a derived record even without its address as id."""
        store, producer = await self._setup(conn, journaling, on_error)
        await store.create_thought(thought("origin", content="X"))
        await store.create_thought(thought("kid", content="a child stored under a chosen id"))
        await store.create_edge(
            EdgeRecord(
                edge_id="derivation",
                from_thought_id="kid",
                to_thought_id="origin",
                edge_type=EdgeType.DERIVED_FROM,
                weight=1.0,
                created_cycle=0,
                source=KnowledgeSource.EXPERIENCE,
            )
        )
        assert await store.derive_existing("kid") == DeriveResult(thought_id="kid")
        await damage_thought(conn, "kid", damage)
        before = await world(conn)

        with pytest.raises(CorruptRecordError) as caught:
            await store.derive_existing("kid")

        assert caught.value.record_id == "kid"
        assert producer.seen == []
        assert await world(conn) == before

    async def test_control_without_damage_both_children_are_created(
        self, conn: aiosqlite.Connection, journaling: bool, on_error: str
    ) -> None:
        store, _ = await self._setup(conn, journaling, on_error)
        await store.create_thought(thought("src", content="X"))

        result = await store.derive_existing("src")

        assert result == DeriveResult(thought_id="src", created=2, reused=0, skipped=0)


class TestDeriveExistingWithoutAProducer:
    """With the default hooks there is nothing to call, and a damaged source still raises."""

    @pytest.mark.parametrize("damage", _DAMAGES, ids=repr)
    async def test_a_damaged_source_raises_instead_of_returning_a_clean_result(
        self, conn: aiosqlite.Connection, journaling: bool, damage: Damage
    ) -> None:
        store = await new_store(conn, journaling=journaling)
        await store.create_thought(thought("src", content="X"))
        assert await store.derive_existing("src") == DeriveResult(thought_id="src")
        await damage_thought(conn, "src", damage)
        before = await world(conn)

        with pytest.raises(CorruptRecordError) as caught:
            await store.derive_existing("src")

        assert (caught.value.record_kind, caught.value.record_id) == ("thought", "src")
        assert caught.value.columns == damage.columns
        assert SENTINEL not in str(caught.value)
        assert await world(conn) == before

    async def test_a_missing_source_is_still_not_found(
        self, conn: aiosqlite.Connection, journaling: bool
    ) -> None:
        store = await new_store(conn, journaling=journaling)

        with pytest.raises(SourceThoughtNotFoundError):
            await store.derive_existing("missing")
