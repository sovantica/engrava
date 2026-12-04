"""A thought created under a reused id does not inherit a deleted thought's vector.

An ``embedding`` row (and the ``embedding_vec`` vector that shares its rowid) can
outlive its thought: a delete made by an older build on a schema without
``ON DELETE CASCADE``, a delete made with foreign-key enforcement off, or a
database whose stamp claims a schema it does not have. A thought created later
under the same id would then own that row, and ``sync_embeddings`` would index
the old vector for it. The store removes such residue in the unit that inserts
the thought; these tests build the residue directly and check every insert path.

Two residue shapes are used throughout:

* fixture A: the deleted thought had an ``embedding`` row and a ``vec0`` vector;
* fixture B: only the ``embedding`` row is left (the vector was never indexed, or
  was already pruned).
"""

from __future__ import annotations

import importlib.util
import itertools
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import DefaultEngravaHooks, DerivedRecord, DeriveGates
from engrava.domain.enums import LifecycleStatus, Priority, ThoughtType
from engrava.domain.models.thought import ThoughtRecord
from engrava.infrastructure.sqlite.engrava_core import (
    _RESIDUE_LOOKUP_CHUNK,
    SqliteEngravaCore,
    _derived_thought_id,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
    from pathlib import Path

    from engrava.domain.protocols.derived_records import DeriveContext

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        importlib.util.find_spec("sqlite_vec") is None,
        reason="sqlite-vec package not installed",
    ),
]

_MODEL = "residue-test-model"
_DIMENSION = 3
#: The deleted thought's vector; a search for it must not return the reused id.
_OLD_VECTOR = [1.0, 0.0, 0.0]
#: An unrelated live thought whose vector is close to ``_OLD_VECTOR``, so the same
#: search that must not return the reused id does return it.
_CONTROL_VECTOR = [0.9, 0.1, 0.0]
_REUSED_ID = "reused-id"
_CONTROL_ID = "control-id"
_THRESHOLD = 0.5

#: The lookup the store runs after a genuine insert, as the SQL trace shows it.
_LOOKUP_PATTERN = re.compile(
    r"SELECT rowid, owner_id FROM embedding WHERE owner_type = 'THOUGHT' AND owner_id IN",
)


def _thought(thought_id: str, *, content: str | None = None) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence=f"essence {thought_id}",
        content=content if content is not None else f"content {thought_id}",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.CREATED,
        created_cycle=0,
        updated_cycle=0,
        source="test",
    )


async def _open_store(
    path: Path,
    *,
    journal: bool = False,
    backend: str = "sqlite-vec",
    hooks: DefaultEngravaHooks | None = None,
) -> SqliteEngravaCore:
    """Open a head-schema store with a real vector backend on an on-disk file."""
    db = await aiosqlite.connect(str(path))
    db.row_factory = aiosqlite.Row
    await db.execute("PRAGMA foreign_keys=ON")
    store = SqliteEngravaCore(db, journal_enabled=journal, hooks=hooks)
    store._owns_connection = True
    await store.ensure_schema()
    await store._configure_vector_backend(backend_name=backend, embedding_dimension=_DIMENSION)
    return store


@pytest.fixture
async def store(tmp_path: Path) -> AsyncIterator[SqliteEngravaCore]:
    opened = await _open_store(tmp_path / "residue.db")
    try:
        yield opened
    finally:
        await opened.close()


@dataclass(frozen=True)
class _VectorRows:
    """Full row snapshots of everything the vector tables hold for the given owner ids."""

    embedding: list[tuple[object, ...]]
    vec: list[tuple[object, ...]]


async def _vector_rows(store: SqliteEngravaCore, *owner_ids: str) -> _VectorRows:
    """Return every ``embedding`` column and the matching ``embedding_vec`` rows."""
    marks = ",".join("?" * len(owner_ids))
    cursor = await store._db.execute(
        "SELECT rowid, embedding_id, owner_type, owner_id, model_name, dimension, "  # noqa: S608
        f"vector_blob, created_at FROM embedding WHERE owner_id IN ({marks}) ORDER BY rowid",
        owner_ids,
    )
    embedding = [tuple(row) for row in await cursor.fetchall()]
    rowids = [int(row[0]) for row in embedding]
    vec: list[tuple[object, ...]] = []
    if rowids:
        rmarks = ",".join("?" * len(rowids))
        cursor = await store._db.execute(
            f"SELECT rowid, embedding FROM embedding_vec WHERE rowid IN ({rmarks}) "  # noqa: S608
            "ORDER BY rowid",
            rowids,
        )
        vec = [tuple(row) for row in await cursor.fetchall()]
    return _VectorRows(embedding=embedding, vec=vec)


def _carrier_rowids(residue: _VectorRows) -> list[int]:
    """Return the rowids the fixture's ``embedding`` rows had, which are also its vector rowids."""
    return [int(row[0]) for row in residue.embedding]


async def _vec_rows_at(store: SqliteEngravaCore, rowids: list[int]) -> list[tuple[object, ...]]:
    """Read ``embedding_vec`` itself at these rowids, whatever the ``embedding`` table says.

    Recorded from the fixture before the insert, the rowids let a check see a vector that
    outlived its carrier row; a read that starts from the carrier cannot.
    """
    if not rowids:
        return []
    marks = ",".join("?" * len(rowids))
    cursor = await store._db.execute(
        f"SELECT rowid, embedding FROM embedding_vec WHERE rowid IN ({marks}) ORDER BY rowid",  # noqa: S608
        rowids,
    )
    return [tuple(row) for row in await cursor.fetchall()]


async def _seed_control(store: SqliteEngravaCore) -> None:
    """Create the unrelated live thought and its vector."""
    await store.create_thought(_thought(_CONTROL_ID))
    await store.store_embedding(
        thought_id=_CONTROL_ID,
        vector=_CONTROL_VECTOR,
        model_name=_MODEL,
    )


async def make_residue(
    store: SqliteEngravaCore,
    thought_id: str = _REUSED_ID,
    *,
    keep_vec: bool,
) -> _VectorRows:
    """Create a thought with a vector, then delete it so that its vector rows remain.

    The delete is raw SQL with foreign keys off, on the correct head schema: the
    ``embedding`` row (and, when ``keep_vec`` is true, the ``vec0`` vector) outlive
    their thought. Returns the residue rows as they are afterwards.
    """
    await store.create_thought(_thought(thought_id))
    await store.store_embedding(thought_id=thought_id, vector=_OLD_VECTOR, model_name=_MODEL)
    before = await _vector_rows(store, thought_id)
    await store._db.commit()
    await store._db.execute("PRAGMA foreign_keys=OFF")
    await store._db.execute("DELETE FROM thought WHERE thought_id = ?", (thought_id,))
    if not keep_vec:
        for row in before.vec:
            await store._db.execute("DELETE FROM embedding_vec WHERE rowid = ?", (row[0],))
    await store._db.commit()
    await store._db.execute("PRAGMA foreign_keys=ON")
    residue = await _vector_rows(store, thought_id)
    assert residue.embedding == before.embedding, "fixture: the embedding row must survive"
    assert bool(residue.vec) is keep_vec, "fixture: the vector row's presence must match the shape"
    assert await store.get_thought(thought_id) is None, "fixture: the thought must be gone"
    return residue


async def _trace_statements(
    store: SqliteEngravaCore,
    action: Callable[[], Awaitable[object]],
) -> list[str]:
    """Run ``action`` and return the SQL statements it executed, in order."""
    statements: list[str] = []
    await store._db.set_trace_callback(statements.append)
    try:
        await action()
    finally:
        await store._db.set_trace_callback(None)
    return statements


# ---------------------------------------------------------------------------
# A create leaves no residue, immediately, before any reconciliation
# ---------------------------------------------------------------------------


class TestCreateThoughtDropsResidue:
    @pytest.mark.parametrize("keep_vec", [True, False], ids=["fixture_a", "fixture_b"])
    async def test_create_leaves_no_embedding_and_no_vector_row(
        self,
        store: SqliteEngravaCore,
        keep_vec: bool,
    ) -> None:
        await _seed_control(store)
        residue = await make_residue(store, keep_vec=keep_vec)
        assert residue.embedding, "the fixture must leave residue to remove"

        await store.create_thought(_thought(_REUSED_ID))

        # Asserted before any reconciliation: neither table holds a row for the id.
        after = await _vector_rows(store, _REUSED_ID)
        assert after.embedding == []
        assert after.vec == []
        for row in residue.embedding:
            leftover = await store._db.execute("SELECT 1 FROM embedding WHERE rowid = ?", (row[0],))
            assert await leftover.fetchone() is None
        assert await _vec_rows_at(store, _carrier_rowids(residue)) == []
        assert await store.get_embedding(_REUSED_ID) is None

    @pytest.mark.parametrize("keep_vec", [True, False], ids=["fixture_a", "fixture_b"])
    async def test_reconciliation_adds_nothing_and_a_search_does_not_return_the_id(
        self,
        store: SqliteEngravaCore,
        keep_vec: bool,
    ) -> None:
        await _seed_control(store)
        await make_residue(store, keep_vec=keep_vec)

        await store.create_thought(_thought(_REUSED_ID))

        assert store._vector_backend is not None
        assert await store._vector_backend.sync_embeddings(store._db) == 0
        found = await store.search_similar(_OLD_VECTOR, top_k=5, threshold=_THRESHOLD)
        assert _REUSED_ID not in [thought_id for thought_id, _ in found]
        # Control: the same search does return the unrelated live thought.
        assert _CONTROL_ID in [thought_id for thought_id, _ in found]

    @pytest.mark.parametrize("keep_vec", [True, False], ids=["fixture_a", "fixture_b"])
    async def test_a_new_vector_stored_afterwards_is_the_only_one(
        self,
        store: SqliteEngravaCore,
        keep_vec: bool,
    ) -> None:
        """The purge is not a block: the reused id can own a fresh vector."""
        await _seed_control(store)
        await make_residue(store, keep_vec=keep_vec)
        await store.create_thought(_thought(_REUSED_ID))

        await store.store_embedding(
            thought_id=_REUSED_ID, vector=[0.0, 0.0, 1.0], model_name=_MODEL
        )

        found = await store.search_similar([0.0, 0.0, 1.0], top_k=5, threshold=_THRESHOLD)
        assert [thought_id for thought_id, _ in found] == [_REUSED_ID]
        old = await store.search_similar(_OLD_VECTOR, top_k=5, threshold=_THRESHOLD)
        assert _REUSED_ID not in [thought_id for thought_id, _ in old]


class TestEveryInsertEntryPointDropsResidue:
    """The other callers of the insert helper: get-or-create, upsert and deduplicated create."""

    @pytest.mark.parametrize("entry_point", ["get_or_create", "upsert_by_hash", "create_dedup"])
    async def test_the_insert_branch_inherits_no_vector(
        self,
        store: SqliteEngravaCore,
        entry_point: str,
    ) -> None:
        await _seed_control(store)
        await make_residue(store, keep_vec=True)
        candidate = _thought(_REUSED_ID)

        if entry_point == "get_or_create":
            _, created = await store.get_or_create(candidate)
            assert created is True
        elif entry_point == "upsert_by_hash":
            await store.upsert_by_hash(candidate)
        else:
            await store.create_thought(candidate, deduplicate=True)

        assert await store.get_thought(_REUSED_ID) is not None
        assert await _vector_rows(store, _REUSED_ID) == _VectorRows([], [])
        found = await store.search_similar(_OLD_VECTOR, top_k=5, threshold=_THRESHOLD)
        assert [thought_id for thought_id, _ in found] == [_CONTROL_ID]

    @pytest.mark.parametrize("entry_point", ["get_or_create", "upsert_by_hash", "create_dedup"])
    async def test_a_hit_leaves_the_matching_thoughts_vector_alone(
        self,
        store: SqliteEngravaCore,
        entry_point: str,
    ) -> None:
        live = await store.create_thought(_thought("live-id", content="shared content"))
        await store.store_embedding(
            thought_id=live.thought_id, vector=[0.5, 0.5, 0.0], model_name=_MODEL
        )
        live_before = await _vector_rows(store, "live-id")
        # The candidate reuses the live thought's id and content: a hit, not an insert.
        candidate = _thought("live-id", content="shared content")

        if entry_point == "get_or_create":
            _, created = await store.get_or_create(candidate)
            assert created is False
        elif entry_point == "upsert_by_hash":
            await store.upsert_by_hash(candidate)
        else:
            await store.create_thought(candidate, deduplicate=True)

        assert await _vector_rows(store, "live-id") == live_before


# ---------------------------------------------------------------------------
# An unrelated live thought is untouched
# ---------------------------------------------------------------------------


class TestAnUnrelatedThoughtIsUntouched:
    @pytest.mark.parametrize("keep_vec", [True, False], ids=["fixture_a", "fixture_b"])
    async def test_the_control_keeps_its_embedding_and_vector(
        self,
        store: SqliteEngravaCore,
        keep_vec: bool,
    ) -> None:
        await _seed_control(store)
        await make_residue(store, keep_vec=keep_vec)
        control_before = await _vector_rows(store, _CONTROL_ID)
        assert control_before.embedding
        assert control_before.vec

        await store.create_thought(_thought(_REUSED_ID))

        assert await _vector_rows(store, _CONTROL_ID) == control_before
        found = await store.search_similar(_OLD_VECTOR, top_k=5, threshold=_THRESHOLD)
        assert [thought_id for thought_id, _ in found] == [_CONTROL_ID]

    async def test_a_thought_whose_id_never_had_a_vector_is_unchanged(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        await _seed_control(store)
        control_before = await _vector_rows(store, _CONTROL_ID)

        created = await store.create_thought(_thought("fresh-id"))

        assert created.thought_id == "fresh-id"
        assert (await _vector_rows(store, "fresh-id")).embedding == []
        assert await _vector_rows(store, _CONTROL_ID) == control_before


# ---------------------------------------------------------------------------
# One extra statement, on an index
# ---------------------------------------------------------------------------


def _shape(statement: str) -> str:
    """Return a statement with its literal values blanked, so two runs compare equal."""
    return re.sub(r"'(?:[^']|'')*'", "?", statement)


class TestACreateCostsOneLookup:
    async def test_a_create_on_a_clean_database_executes_one_extra_statement(
        self,
        store: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        await _seed_control(store)

        with_purge = await _trace_statements(
            store, lambda: store.create_thought(_thought("clean-one"))
        )
        lookups = [s for s in with_purge if _LOOKUP_PATTERN.search(s)]
        assert len(lookups) == 1

        # The same create with the helper stubbed out is the statement trace of a
        # store that has no residue handling at all.
        async def no_purge(self: SqliteEngravaCore, thought_id: str) -> None:
            return None

        monkeypatch.setattr(SqliteEngravaCore, "_purge_embedding_residue", no_purge)
        without_purge = await _trace_statements(
            store, lambda: store.create_thought(_thought("clean-two"))
        )
        assert [s for s in without_purge if _LOOKUP_PATTERN.search(s)] == []

        assert len(with_purge) == len(without_purge) + 1
        assert [_shape(s) for s in with_purge if not _LOOKUP_PATTERN.search(s)] == [
            _shape(s) for s in without_purge
        ]
        # A clean database also writes nothing for the lookup: no DELETE ran.
        assert not [s for s in with_purge if s.startswith("DELETE FROM embedding")]

    async def test_the_lookup_uses_the_owner_index(self, store: SqliteEngravaCore) -> None:
        statements = await _trace_statements(
            store, lambda: store.create_thought(_thought("indexed-one"))
        )
        (lookup,) = [s for s in statements if _LOOKUP_PATTERN.search(s)]

        cursor = await store._db.execute(f"EXPLAIN QUERY PLAN {lookup}")
        plan = " | ".join(str(row[3]) for row in await cursor.fetchall())

        assert "idx_embedding_owner" in plan
        assert "SCAN" not in plan

    async def test_residue_adds_only_deletes_to_the_trace(self, store: SqliteEngravaCore) -> None:
        await _seed_control(store)
        residue = await make_residue(store, keep_vec=True)

        statements = await _trace_statements(
            store, lambda: store.create_thought(_thought(_REUSED_ID))
        )

        assert len([s for s in statements if _LOOKUP_PATTERN.search(s)]) == 1
        # A trigger that runs for a statement shows the statement's text again in the trace.
        deletes = [
            s for s, _ in itertools.groupby(s for s in statements if s.startswith("DELETE FROM"))
        ]
        assert [d.split(" WHERE")[0] for d in deletes] == [
            "DELETE FROM embedding",
            "DELETE FROM embedding_vec",
        ]
        assert len(residue.embedding) == 1


# ---------------------------------------------------------------------------
# The journal describes only the insert
# ---------------------------------------------------------------------------


async def _journal_entries(store: SqliteEngravaCore) -> list[tuple[str, str]]:
    cursor = await store._db.execute(
        "SELECT mutation_type, target_id FROM journal_entry ORDER BY sequence_number"
    )
    return [(str(row[0]), str(row[1])) for row in await cursor.fetchall()]


class TestTheJournalDescribesOnlyTheInsert:
    async def test_the_purge_writes_no_journal_entry(self, tmp_path: Path) -> None:
        journaled = await _open_store(tmp_path / "journaled.db", journal=True)
        try:
            await _seed_control(journaled)
            await make_residue(journaled, keep_vec=True)
            before = await _journal_entries(journaled)

            await journaled.create_thought(_thought(_REUSED_ID))

            after = await _journal_entries(journaled)
            assert after[: len(before)] == before
            assert after[len(before) :] == [("INSERT_THOUGHT", _REUSED_ID)]
            assert (await journaled.verify_journal()).valid
        finally:
            await journaled.close()


# ---------------------------------------------------------------------------
# The derivation path and bulk_store
# ---------------------------------------------------------------------------

_DERIVED_CONTENT = "a derived child whose id a deleted thought used to own"


class _OneChildProducer(DefaultEngravaHooks):
    """Derive one fixed-content child from every source."""

    def __init__(self, *, attach_edge: bool = True) -> None:
        self._attach_edge = attach_edge

    async def derive_records(
        self,
        thought: ThoughtRecord,
        ctx: DeriveContext,
    ) -> Sequence[DerivedRecord]:
        return [
            DerivedRecord(
                content=_DERIVED_CONTENT,
                thought_type=ThoughtType.OBSERVATION,
                priority=Priority.P3,
                attach_provenance_edge=self._attach_edge,
            )
        ]


async def _open_deriving_store(
    path: Path,
    *,
    attach_edge: bool = True,
    on_error: str = "raise",
    journal: bool = False,
) -> SqliteEngravaCore:
    """Open a head-schema store with a vector backend and a deriving producer.

    Derivation is driven explicitly through ``derive_existing`` (the gate stays off),
    and ``on_error="raise"`` so that a failure inside a child's unit reaches the test.
    """
    db = await aiosqlite.connect(str(path))
    db.row_factory = aiosqlite.Row
    await db.execute("PRAGMA foreign_keys=ON")
    store = SqliteEngravaCore(
        db,
        hooks=_OneChildProducer(attach_edge=attach_edge),
        derive_gates=DeriveGates(enabled=False, on_error=on_error),  # type: ignore[arg-type]
        journal_enabled=journal,
    )
    store._owns_connection = True
    await store.ensure_schema()
    await store._configure_vector_backend(
        backend_name="sqlite-vec",
        embedding_dimension=_DIMENSION,
    )
    return store


@pytest.fixture
async def deriving_store(tmp_path: Path) -> AsyncIterator[SqliteEngravaCore]:
    opened = await _open_deriving_store(tmp_path / "deriving.db")
    try:
        yield opened
    finally:
        await opened.close()


_CHILD_ID = _derived_thought_id(_DERIVED_CONTENT)


class TestADerivedChildDropsResidue:
    @pytest.mark.parametrize("keep_vec", [True, False], ids=["fixture_a", "fixture_b"])
    async def test_a_derived_child_under_a_reused_id_inherits_no_vector(
        self,
        deriving_store: SqliteEngravaCore,
        keep_vec: bool,
    ) -> None:
        store = deriving_store
        await _seed_control(store)
        residue = await make_residue(store, _CHILD_ID, keep_vec=keep_vec)
        assert residue.embedding
        source = await store.create_thought(_thought("derivation-source"))

        result = await store.derive_existing(source.thought_id)

        assert (result.created, result.reused, result.skipped) == (1, 0, 0)
        assert await store.get_thought(_CHILD_ID) is not None
        # Before any reconciliation, read the vector table at the fixture's own rowids.
        assert (await _vector_rows(store, _CHILD_ID)).embedding == []
        assert await _vec_rows_at(store, _carrier_rowids(residue)) == []
        assert store._vector_backend is not None
        assert await store._vector_backend.sync_embeddings(store._db) == 0
        found = await store.search_similar(_OLD_VECTOR, top_k=5, threshold=_THRESHOLD)
        assert [thought_id for thought_id, _ in found] == [_CONTROL_ID]


class TestBulkStoreDropsResidue:
    @pytest.mark.parametrize("keep_vec", [True, False], ids=["fixture_a", "fixture_b"])
    async def test_bulk_store_under_a_reused_id_inherits_no_vector(
        self,
        store: SqliteEngravaCore,
        keep_vec: bool,
    ) -> None:
        await _seed_control(store)
        residue = await make_residue(store, keep_vec=keep_vec)
        assert residue.embedding

        stored = await store.bulk_store([_thought("batch-before"), _thought(_REUSED_ID)])

        assert [record.thought_id for record in stored] == ["batch-before", _REUSED_ID]
        # Before any reconciliation, read the vector table at the fixture's own rowids.
        assert (await _vector_rows(store, _REUSED_ID)).embedding == []
        assert await _vec_rows_at(store, _carrier_rowids(residue)) == []
        assert store._vector_backend is not None
        assert await store._vector_backend.sync_embeddings(store._db) == 0
        found = await store.search_similar(_OLD_VECTOR, top_k=5, threshold=_THRESHOLD)
        assert [thought_id for thought_id, _ in found] == [_CONTROL_ID]

    async def test_residue_is_dropped_in_every_chunk_of_a_batch(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        """Residue at the first and last id of a chunk, and the first id of the next."""
        await _seed_control(store)
        total = _RESIDUE_LOOKUP_CHUNK + 5
        ids = [f"bulk-{index:04d}" for index in range(total)]
        reused = [ids[0], ids[_RESIDUE_LOOKUP_CHUNK - 1], ids[_RESIDUE_LOOKUP_CHUNK], ids[-1]]
        for thought_id in reused:
            await make_residue(store, thought_id, keep_vec=thought_id != ids[-1])
        control_before = await _vector_rows(store, _CONTROL_ID)

        stored = await store.bulk_store([_thought(thought_id) for thought_id in ids])

        assert len(stored) == total
        assert (await _vector_rows(store, *reused)).embedding == []
        assert (await _vector_rows(store, *reused)).vec == []
        cursor = await store._db.execute("SELECT COUNT(*) FROM embedding_vec")
        assert (await cursor.fetchone())[0] == 1  # only the control's vector is left
        assert await _vector_rows(store, _CONTROL_ID) == control_before
        assert store._vector_backend is not None
        assert await store._vector_backend.sync_embeddings(store._db) == 0

    async def test_a_deduplication_hit_inserts_and_purges_nothing(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        """A live thought's own vector rows survive a batch that dedups onto it."""
        await _seed_control(store)
        live = await store.create_thought(_thought("live-id", content="shared content"))
        await store.store_embedding(
            thought_id=live.thought_id, vector=[0.5, 0.5, 0.0], model_name=_MODEL
        )
        live_before = await _vector_rows(store, live.thought_id)
        assert live_before.embedding
        assert live_before.vec

        # The submitted record reuses the live thought's id and content: a hit.
        stored = await store.bulk_store(
            [_thought("live-id", content="shared content")],
            deduplicate=True,
        )

        assert [record.thought_id for record in stored] == ["live-id"]
        assert await _vector_rows(store, "live-id") == live_before

    async def test_a_batch_with_a_hit_still_drops_the_residue_of_its_inserted_rows(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        await _seed_control(store)
        await store.create_thought(_thought("live-id", content="shared content"))
        await store.store_embedding(thought_id="live-id", vector=[0.5, 0.5, 0.0], model_name=_MODEL)
        live_before = await _vector_rows(store, "live-id")
        await make_residue(store, keep_vec=True)

        await store.bulk_store(
            [_thought("live-id", content="shared content"), _thought(_REUSED_ID)],
            deduplicate=True,
        )

        assert await _vector_rows(store, "live-id") == live_before
        assert (await _vector_rows(store, _REUSED_ID)).embedding == []
        assert (await _vector_rows(store, _REUSED_ID)).vec == []


class _EmbedOnStoreHooks(DefaultEngravaHooks):
    """An ``on_store`` hook that stores its own vector for every thought it is shown."""

    def __init__(self, vector: list[float]) -> None:
        self.vector = vector
        self.store: SqliteEngravaCore | None = None

    async def on_store(self, thought: ThoughtRecord) -> ThoughtRecord:
        assert self.store is not None
        await self.store.store_embedding(
            thought_id=thought.thought_id, vector=self.vector, model_name=_MODEL
        )
        return thought


class TestAVectorAHookStoresIsNotResidue:
    async def test_bulk_store_keeps_the_vector_an_on_store_hook_stored(
        self,
        tmp_path: Path,
    ) -> None:
        """The purge removes what predates the insert, never what the batch itself wrote."""
        hook_vector = [0.0, 0.0, 1.0]
        hooks = _EmbedOnStoreHooks(hook_vector)
        hooked = await _open_store(tmp_path / "hooked.db", hooks=hooks)
        hooks.store = hooked
        try:
            await _seed_control(hooked)
            await make_residue(hooked, keep_vec=True)

            await hooked.bulk_store([_thought("batch-first"), _thought(_REUSED_ID)])

            for thought_id in ("batch-first", _REUSED_ID):
                rows = await _vector_rows(hooked, thought_id)
                assert len(rows.embedding) == 1
                assert len(rows.vec) == 1
            found = await hooked.search_similar(hook_vector, top_k=5, threshold=_THRESHOLD)
            assert sorted(thought_id for thought_id, _ in found) == sorted(
                ["batch-first", _REUSED_ID]
            )
            old = await hooked.search_similar(_OLD_VECTOR, top_k=5, threshold=_THRESHOLD)
            assert _REUSED_ID not in [thought_id for thought_id, _ in old]
        finally:
            await hooked.close()


class _FreeARowidHooks(DefaultEngravaHooks):
    """While one batch row is stored, delete another stored thought and embed the first.

    The deleted thought's embedding rowid is free again, so the new vector takes it.
    """

    def __init__(self, *, deleted_id: str, embedded_id: str, vector: list[float]) -> None:
        self.deleted_id = deleted_id
        self.embedded_id = embedded_id
        self.vector = vector
        self.store: SqliteEngravaCore | None = None

    async def on_store(self, thought: ThoughtRecord) -> ThoughtRecord:
        assert self.store is not None
        if thought.thought_id == self.embedded_id:
            await self.store.delete_thought(self.deleted_id)
            await self.store.store_embedding(
                thought_id=self.embedded_id, vector=self.vector, model_name=_MODEL
            )
        return thought


class TestAReusedRowidIsNotAStaleLeftover:
    async def test_a_snapshot_rowid_that_now_belongs_to_another_thought_is_left_alone(
        self,
        tmp_path: Path,
    ) -> None:
        """The lookup saw ``stale-b``'s vector at a rowid that ``stale-a`` owns by insert time.

        ``bulk_store`` looks the chunk up before inserting it. ``stale-a``'s hook deletes
        ``stale-b`` and embeds ``stale-a``, which reuses ``stale-b``'s freed rowid. The
        insert of ``stale-b`` must then purge nothing: the rowid no longer names its row.
        """
        hook_vector = [0.0, 0.0, 1.0]
        hooks = _FreeARowidHooks(deleted_id="stale-b", embedded_id="stale-a", vector=hook_vector)
        hooked = await _open_store(tmp_path / "rowid-reuse.db", hooks=hooks)
        hooks.store = hooked
        try:
            await hooked.create_thought(_thought("stale-b"))
            await hooked.store_embedding(
                thought_id="stale-b", vector=_OLD_VECTOR, model_name=_MODEL
            )
            b_rowid = (await _vector_rows(hooked, "stale-b")).embedding[0][0]

            await hooked.bulk_store([_thought("stale-a"), _thought("stale-b")])

            a_rows = await _vector_rows(hooked, "stale-a")
            # The hook's vector reused the freed rowid, so the stale lookup was a real hazard.
            assert [row[0] for row in a_rows.embedding] == [b_rowid]
            assert len(a_rows.vec) == 1
            assert (await _vector_rows(hooked, "stale-b")) == _VectorRows([], [])
            found = await hooked.search_similar(hook_vector, top_k=5, threshold=_THRESHOLD)
            assert [thought_id for thought_id, _ in found] == ["stale-a"]
        finally:
            await hooked.close()


class _NestedBatchHooks(DefaultEngravaHooks):
    """An ``on_store`` hook that starts a second batch from inside the first."""

    def __init__(self) -> None:
        self.store: SqliteEngravaCore | None = None

    async def on_store(self, thought: ThoughtRecord) -> ThoughtRecord:
        assert self.store is not None
        if thought.thought_id == "outer-1":
            await self.store.bulk_store([_thought("inner-1")])
        return thought


class TestABatchStartedFromAHookLeavesTheOuterChunkIntact:
    async def test_the_outer_batch_keeps_its_one_lookup(self, tmp_path: Path) -> None:
        hooks = _NestedBatchHooks()
        nested = await _open_store(tmp_path / "nested.db", hooks=hooks)
        hooks.store = nested
        try:
            await _seed_control(nested)
            await make_residue(nested, "outer-3", keep_vec=True)
            batch = [_thought("outer-1"), _thought("outer-2"), _thought("outer-3")]

            statements = await _trace_statements(nested, lambda: nested.bulk_store(batch))

            # One lookup for the outer chunk and one for the inner batch's own.
            assert len([s for s in statements if _LOOKUP_PATTERN.search(s)]) == 2
            assert (await _vector_rows(nested, "outer-3")) == _VectorRows([], [])
            assert await nested.get_thought("inner-1") is not None
        finally:
            await nested.close()


class TestABatchCostsOneLookupPerChunk:
    async def test_three_chunks_execute_three_lookups(self, store: SqliteEngravaCore) -> None:
        total = 2 * _RESIDUE_LOOKUP_CHUNK + 1
        thoughts = [_thought(f"counted-{index:05d}") for index in range(total)]

        statements = await _trace_statements(store, lambda: store.bulk_store(thoughts))

        lookups = [s for s in statements if _LOOKUP_PATTERN.search(s)]
        assert len(lookups) == 3
        assert [lookup.count("'counted-") for lookup in lookups] == [
            _RESIDUE_LOOKUP_CHUNK,
            _RESIDUE_LOOKUP_CHUNK,
            1,
        ]
        # A clean database writes nothing for the lookups.
        assert not [s for s in statements if s.startswith("DELETE FROM embedding")]
        assert (await store.count_thoughts()) == total

    async def test_a_chunk_lookup_uses_the_owner_index(self, store: SqliteEngravaCore) -> None:
        thoughts = [_thought(f"planned-{index}") for index in range(3)]
        statements = await _trace_statements(store, lambda: store.bulk_store(thoughts))
        (lookup,) = [s for s in statements if _LOOKUP_PATTERN.search(s)]

        cursor = await store._db.execute(f"EXPLAIN QUERY PLAN {lookup}")
        plan = " | ".join(str(row[3]) for row in await cursor.fetchall())

        assert "idx_embedding_owner" in plan
        assert "SCAN" not in plan

    async def test_an_empty_batch_looks_nothing_up(self, store: SqliteEngravaCore) -> None:
        statements = await _trace_statements(store, lambda: store.bulk_store([]))

        assert statements == []


# ---------------------------------------------------------------------------
# A derivation conflict keeps the reused child's own vector rows
# ---------------------------------------------------------------------------


async def _derive_child_with_a_vector(store: SqliteEngravaCore) -> tuple[str, _VectorRows]:
    """Derive the child once, give it a live vector, and return its source id and rows."""
    source = await store.create_thought(_thought("conflict-source"))
    first = await store.derive_existing(source.thought_id)
    assert (first.created, first.reused, first.skipped) == (1, 0, 0)
    await store.store_embedding(thought_id=_CHILD_ID, vector=[0.1, 0.9, 0.0], model_name=_MODEL)
    rows = await _vector_rows(store, _CHILD_ID)
    assert rows.embedding
    assert rows.vec
    return source.thought_id, rows


class TestADerivationConflictPurgesNothing:
    @pytest.mark.parametrize("attach_edge", [True, False], ids=["edge_exists", "no_edge"])
    async def test_reusing_a_child_inside_a_raw_transaction_keeps_its_vector_rows(
        self,
        tmp_path: Path,
        attach_edge: bool,
    ) -> None:
        store = await _open_deriving_store(tmp_path / "raw.db", attach_edge=attach_edge)
        try:
            source_id, child_rows = await _derive_child_with_a_vector(store)
            await store._db.execute("BEGIN IMMEDIATE")
            assert store._db.in_transaction is True

            second = await store.derive_existing(source_id)

            # State first, then the return value.
            assert await _vector_rows(store, _CHILD_ID) == child_rows
            assert store._db.in_transaction is True
            assert (second.created, second.reused, second.skipped) == (0, 1, 0)
            await store._db.rollback()
            assert await _vector_rows(store, _CHILD_ID) == child_rows
        finally:
            await store.close()

    @pytest.mark.parametrize("attach_edge", [True, False], ids=["edge_exists", "no_edge"])
    async def test_reusing_a_child_inside_a_suspended_window_keeps_its_vector_rows(
        self,
        tmp_path: Path,
        attach_edge: bool,
    ) -> None:
        store = await _open_deriving_store(tmp_path / "window.db", attach_edge=attach_edge)
        try:
            source_id, child_rows = await _derive_child_with_a_vector(store)

            async with store.suspend_auto_commit():
                await store.create_thought(_thought("caller-write"))
                assert store._db.in_transaction is True

                second = await store.derive_existing(source_id)

                assert await _vector_rows(store, _CHILD_ID) == child_rows
                assert store._db.in_transaction is True
                assert (second.created, second.reused, second.skipped) == (0, 1, 0)

            assert await _vector_rows(store, _CHILD_ID) == child_rows
            assert await store.get_thought("caller-write") is not None
        finally:
            await store.close()

    async def test_reusing_a_child_with_no_transaction_keeps_its_vector_rows(
        self,
        tmp_path: Path,
    ) -> None:
        store = await _open_deriving_store(tmp_path / "plain.db")
        try:
            source_id, child_rows = await _derive_child_with_a_vector(store)

            second = await store.derive_existing(source_id)

            assert await _vector_rows(store, _CHILD_ID) == child_rows
            assert store._db.in_transaction is False
            assert (second.created, second.reused, second.skipped) == (0, 1, 0)
        finally:
            await store.close()


# ---------------------------------------------------------------------------
# A failure after both purge deletes undoes the insert and the purge
# ---------------------------------------------------------------------------


class _InjectedFailureError(RuntimeError):
    """Raised by a test after the purge deletes ran, to fail the write unit."""


@dataclass
class _PurgeProbe:
    """What the wrapped purge saw: the vector rows of the id once the real purge returned."""

    rows_after_purge: _VectorRows | None = None
    vec_rows_after_purge: list[tuple[object, ...]] | None = None


def _fail_after_the_purge(
    monkeypatch: pytest.MonkeyPatch,
    thought_id: str,
    residue: _VectorRows,
) -> _PurgeProbe:
    """Wrap the real purge helper so that it raises once it has returned.

    Both deletes have run by then: the probe records the rows the id still had at that
    point, and what ``embedding_vec`` holds at the fixture's own rowids, which must be
    none for the failure to be a late one.
    """
    probe = _PurgeProbe()
    rowids = _carrier_rowids(residue)
    real_purge = SqliteEngravaCore._purge_embedding_residue

    async def purge_then_fail(self: SqliteEngravaCore, purged_id: str) -> None:
        await real_purge(self, purged_id)
        if purged_id == thought_id:
            probe.rows_after_purge = await _vector_rows(self, purged_id)
            probe.vec_rows_after_purge = await _vec_rows_at(self, rowids)
            message = "injected failure after the purge"
            raise _InjectedFailureError(message)

    monkeypatch.setattr(SqliteEngravaCore, "_purge_embedding_residue", purge_then_fail)
    return probe


async def _assert_unwound(
    store: SqliteEngravaCore,
    thought_id: str,
    residue: _VectorRows,
    probe: _PurgeProbe,
) -> None:
    """The insert is gone and both residue rows are back, byte for byte, under their rowids."""
    assert probe.rows_after_purge == _VectorRows(embedding=[], vec=[]), (
        "the failure must come after both deletes ran"
    )
    assert probe.vec_rows_after_purge == [], "the vector table must have been emptied at that point"
    assert await store.get_thought(thought_id) is None
    assert await _vector_rows(store, thought_id) == residue
    assert await _vec_rows_at(store, _carrier_rowids(residue)) == residue.vec


_CONTEXTS = ["no_transaction", "suspended_window"]


class TestAFailureAfterThePurgeUndoesBoth:
    @pytest.mark.parametrize("keep_vec", [True, False], ids=["fixture_a", "fixture_b"])
    @pytest.mark.parametrize("context", _CONTEXTS)
    async def test_create_thought(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        context: str,
        keep_vec: bool,
    ) -> None:
        journaled = await _open_store(tmp_path / "create.db", journal=True)
        try:
            await _seed_control(journaled)
            residue = await make_residue(journaled, keep_vec=keep_vec)
            journal_before = await _journal_entries(journaled)
            probe = _fail_after_the_purge(monkeypatch, _REUSED_ID, residue)

            if context == "no_transaction":
                with pytest.raises(_InjectedFailureError):
                    await journaled.create_thought(_thought(_REUSED_ID))
                assert journaled._db.in_transaction is False
            else:
                async with journaled.suspend_auto_commit():
                    await journaled.create_thought(_thought("caller-write"))
                    with pytest.raises(_InjectedFailureError):
                        await journaled.create_thought(_thought(_REUSED_ID))
                    # The caller's transaction and its pending write are untouched.
                    assert journaled._db.in_transaction is True
                    assert await journaled.get_thought("caller-write") is not None
                assert await journaled.get_thought("caller-write") is not None

            await _assert_unwound(journaled, _REUSED_ID, residue, probe)
            journal_after = await _journal_entries(journaled)
            if context == "no_transaction":
                assert journal_after == journal_before
            else:
                assert journal_after == [*journal_before, ("INSERT_THOUGHT", "caller-write")]
            monkeypatch.undo()
            # The residue is still there to be removed by a create that succeeds.
            await journaled.create_thought(_thought(_REUSED_ID))
            assert (await _vector_rows(journaled, _REUSED_ID)) == _VectorRows([], [])
        finally:
            await journaled.close()

    @pytest.mark.parametrize("context", [*_CONTEXTS, "raw_begin"])
    async def test_derived_child(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        context: str,
    ) -> None:
        store = await _open_deriving_store(tmp_path / "derived.db", journal=True)
        try:
            await _seed_control(store)
            residue = await make_residue(store, _CHILD_ID, keep_vec=True)
            source = await store.create_thought(_thought("derivation-source"))
            journal_before = await _journal_entries(store)
            probe = _fail_after_the_purge(monkeypatch, _CHILD_ID, residue)

            if context == "no_transaction":
                with pytest.raises(_InjectedFailureError):
                    await store.derive_existing(source.thought_id)
                assert store._db.in_transaction is False
            elif context == "raw_begin":
                await store._db.execute("BEGIN IMMEDIATE")
                with pytest.raises(_InjectedFailureError):
                    await store.derive_existing(source.thought_id)
                assert store._db.in_transaction is True
                await store._db.rollback()
            else:
                async with store.suspend_auto_commit():
                    await store.create_thought(_thought("caller-write"))
                    with pytest.raises(_InjectedFailureError):
                        await store.derive_existing(source.thought_id)
                    assert store._db.in_transaction is True
                assert await store.get_thought("caller-write") is not None

            await _assert_unwound(store, _CHILD_ID, residue, probe)
            journal_after = await _journal_entries(store)
            if context == "suspended_window":
                assert journal_after == [*journal_before, ("INSERT_THOUGHT", "caller-write")]
            else:
                assert journal_after == journal_before
        finally:
            await store.close()

    @pytest.mark.parametrize("context", _CONTEXTS)
    async def test_bulk_store(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        context: str,
    ) -> None:
        store = await _open_store(tmp_path / "bulk.db")
        try:
            await _seed_control(store)
            residue = await make_residue(store, keep_vec=True)
            probe = _fail_after_the_purge(monkeypatch, _REUSED_ID, residue)

            if context == "no_transaction":
                with pytest.raises(_InjectedFailureError):
                    await store.bulk_store([_thought("batch-first"), _thought(_REUSED_ID)])
                # The batch owned its transaction: nothing of it is left.
                assert await store.get_thought("batch-first") is None
            else:
                async with store.suspend_auto_commit():
                    await store.create_thought(_thought("caller-write"))
                    with pytest.raises(_InjectedFailureError):
                        await store.bulk_store([_thought(_REUSED_ID)])
                    assert store._db.in_transaction is True
                assert await store.get_thought("caller-write") is not None

            await _assert_unwound(store, _REUSED_ID, residue, probe)
        finally:
            await store.close()

    @pytest.mark.parametrize("context", _CONTEXTS)
    async def test_a_journal_failure_after_the_purge_restores_the_residue(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        context: str,
    ) -> None:
        """The journal append runs after the purge; its failure unwinds the purge too."""
        journaled = await _open_store(tmp_path / "journal-failure.db", journal=True)
        try:
            await _seed_control(journaled)
            residue = await make_residue(journaled, keep_vec=True)
            assert journaled.journal is not None

            async def failing_append(*args: object, **kwargs: object) -> None:
                message = "injected journal failure"
                raise _InjectedFailureError(message)

            monkeypatch.setattr(journaled.journal, "append", failing_append)
            if context == "no_transaction":
                with pytest.raises(_InjectedFailureError):
                    await journaled.create_thought(_thought(_REUSED_ID))
            else:
                async with journaled.suspend_auto_commit():
                    with pytest.raises(_InjectedFailureError):
                        await journaled.create_thought(_thought(_REUSED_ID))
                    assert journaled._db.in_transaction is False  # nothing of the caller's yet

            assert await journaled.get_thought(_REUSED_ID) is None
            assert await _vector_rows(journaled, _REUSED_ID) == residue
        finally:
            await journaled.close()
