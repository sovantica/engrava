"""Scope discovery, the orphan sweep and the centroid rebind name a damaged document.

Dreaming works one scope partition at a time, and three steps decode a ``metadata_json``
in Python to learn a scope: discovery (``scope_partitions``) for the rows SQL does not
certify, the orphan sweep for each reflection and each source it was consolidated from,
and the centroid rebind for the same. A document that cannot become metadata is a damaged
record, not a scope: each of them raises ``CorruptRecordError`` naming the thought, never
the stored text, where they used to give it the malformed key and skip it in silence.

* Discovery: a malformed document and an undecodable one, stored as TEXT that SQL does not
  certify and as a BLOB, in a UTF-8 and a UTF-16 database. A decodable scope outside the
  grammar (a number, an object, a string) is not damage and is still skipped.
* The sweep and the rebind read everything they will decode before their first write, so a
  damaged source (or a damaged reflection) refuses the whole unit with no record write.
  They read again in the loop, because an earlier write can change a later decision, and
  that read names damage met after the first one as well.
* The rebind that follows an ``update_thought`` rides on a write that has already succeeded,
  like the cadence auto-cleanup: it writes no centroid, ``update_thought`` returns its
  record, and one WARNING names the damaged record. The rebind called as a unit of its own
  raises.
"""

from __future__ import annotations

import logging
import traceback
from typing import TYPE_CHECKING

import pytest

from engrava import CallbackProvider, CorruptRecordError, SqliteEngravaCore
from engrava.config import DreamingConfig, DreamingGates, EdgeCreationConfig
from engrava.domain.enums import (
    EdgeType,
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    ThoughtType,
)
from engrava.extensions.dreaming import DreamingExtension
from engrava.infrastructure.sqlite.centroid import CENTROID_MODEL_NAME, compute_centroid
from tests._corrupt_record_support import (
    CODECS,
    SENTINEL,
    THOUGHT_DAMAGES,
    Damage,
    RecordingHandler,
    damage_thought,
    edge,
    new_store,
    open_connection,
    thought,
)
from tests._corrupt_record_writes_support import StatementSpy, record_writes, world

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator
    from pathlib import Path

    import aiosqlite

    from engrava import ThoughtRecord

_ENCODINGS = ["UTF-8", "UTF-16le"]
_DAMAGES = [
    next(d for d in THOUGHT_DAMAGES if d.name == "top-level-array"),
    next(d for d in THOUGHT_DAMAGES if d.name == "invalid-utf8-metadata-text"),
    next(d for d in THOUGHT_DAMAGES if d.name == "nul-after-object"),
]


async def _open(
    path: Path, encoding: str, *, journaling: bool = False, **options: object
) -> tuple[aiosqlite.Connection, SqliteEngravaCore]:
    conn = await open_connection(path)
    if encoding != "UTF-8":
        await conn.execute(f'PRAGMA encoding = "{encoding}"')  # before the first table
    return conn, await new_store(conn, journaling=journaling, **options)


async def _set_raw(
    conn: aiosqlite.Connection, thought_id: str, value: str | bytes, *, as_text_bytes: bool = False
) -> None:
    """Store ``value`` as the thought's ``metadata_json``: TEXT, a BLOB, or bytes read as TEXT."""
    placeholder = "CAST(? AS TEXT)" if as_text_bytes else "?"
    await conn.execute(
        f"UPDATE thought SET metadata_json = {placeholder} WHERE thought_id = ?",  # noqa: S608
        (value, thought_id),
    )
    await conn.commit()


def _documents(encoding: str) -> dict[str, tuple[str | bytes, bool]]:
    """Damaged documents SQL does not certify: ``(value, is_bytes_read_as_text)`` by shape.

    Every one carries ``SENTINEL`` and a scope SQL cannot name (a number), so a row stored
    as TEXT is routed to the Python decoder. A TEXT value is repaired by a UTF-16 database
    on the way out, so only a BLOB can be undecodable there.
    """
    codec = CODECS[encoding]
    malformed = f'{{"scope": 7, "n": "{SENTINEL}'
    undecodable_tail = b"\xff" if encoding == "UTF-8" else b"\x00\xd8"
    undecodable = f'{{"scope": 7, "n": "{SENTINEL} '.encode(codec) + undecodable_tail
    documents: dict[str, tuple[str | bytes, bool]] = {
        "text-malformed": (malformed, False),
        "blob-malformed": (malformed.encode(codec), False),
        "blob-undecodable": (undecodable + '"}'.encode(codec), False),
    }
    if encoding == "UTF-8":
        documents["text-undecodable"] = (undecodable + b'"}', True)
    return documents


def _case_ids() -> list[tuple[str, str]]:
    return [(enc, name) for enc in _ENCODINGS for name in _documents(enc)]


class TestDiscoveryRefusesADamagedDocument:
    @pytest.mark.parametrize(("encoding", "shape"), _case_ids())
    async def test_a_document_that_cannot_become_metadata_raises_and_names_the_thought(
        self, tmp_path: Path, encoding: str, shape: str
    ) -> None:
        conn, store = await _open(tmp_path / "d.db", encoding)
        try:
            await store.create_thought(thought("healthy"))
            await store.create_thought(thought("damaged"))
            value, as_text_bytes = _documents(encoding)[shape]
            await _set_raw(conn, "damaged", value, as_text_bytes=as_text_bytes)

            with pytest.raises(CorruptRecordError) as caught:
                await store.scope_partitions()
        finally:
            await conn.close()

        error = caught.value
        assert (error.record_kind, error.record_id) == ("thought", "damaged")
        assert error.columns == ("metadata_json",)
        assert error.cause_types
        assert SENTINEL not in str(error)
        assert error.__cause__ is None
        assert error.__context__ is None
        assert SENTINEL not in "".join(traceback.format_exception(error))

    @pytest.mark.parametrize("encoding", _ENCODINGS)
    async def test_it_names_the_smallest_id_among_the_thoughts_that_hold_the_document(
        self, tmp_path: Path, encoding: str
    ) -> None:
        conn, store = await _open(tmp_path / "d.db", encoding)
        try:
            value, as_text_bytes = _documents(encoding)["text-malformed"]
            for thought_id in ("t-3", "t-1", "t-2"):
                await store.create_thought(thought(thought_id))
                await _set_raw(conn, thought_id, value, as_text_bytes=as_text_bytes)

            with pytest.raises(CorruptRecordError) as caught:
                await store.scope_partitions()
        finally:
            await conn.close()

        assert caught.value.record_id == "t-1"

    @pytest.mark.parametrize("status", ["ACTIVE", "ARCHIVED"])
    async def test_only_the_asked_lifecycle_status_is_decoded(
        self, tmp_path: Path, status: str
    ) -> None:
        conn, store = await _open(tmp_path / "d.db", "UTF-8")
        try:
            await store.create_thought(thought("healthy"))
            await store.create_thought(thought("damaged"))
            value, as_text_bytes = _documents("UTF-8")["text-malformed"]
            await _set_raw(conn, "damaged", value, as_text_bytes=as_text_bytes)
            if status == "ARCHIVED":
                await conn.execute("UPDATE thought SET lifecycle_status = 'ARCHIVED'")
                await conn.commit()

            assert await store.scope_partitions(lifecycle_status="DONE") == []
            with pytest.raises(CorruptRecordError):
                await store.scope_partitions(lifecycle_status=status)
        finally:
            await conn.close()

    @pytest.mark.parametrize("encoding", _ENCODINGS)
    async def test_control_a_decodable_scope_outside_the_grammar_is_not_damage(
        self, tmp_path: Path, encoding: str
    ) -> None:
        conn, store = await _open(tmp_path / "d.db", encoding)
        try:
            documents = {
                "number": '{"scope": 7}',
                "float": '{"scope": 2.5}',
                "boolean": '{"scope": true}',
                "object": '{"scope": {"x": 1}}',
                "string": '{"scope": "Not A Scope"}',
            }
            for thought_id, document in documents.items():
                await store.create_thought(thought(thought_id))
                await _set_raw(conn, thought_id, document)
                await store.create_thought(thought(f"{thought_id}-blob"))
                await _set_raw(conn, f"{thought_id}-blob", document.encode(CODECS[encoding]))

            keys = await store.scope_partitions()
        finally:
            await conn.close()

        assert len(keys) == len(documents)
        assert all(key.selector() is None for key in keys)

    async def test_an_empty_document_hydrates_and_keeps_the_malformed_key(
        self, tmp_path: Path
    ) -> None:
        """An empty document reads as empty metadata, so it is not damage; it has no scope."""
        conn, store = await _open(tmp_path / "d.db", "UTF-8")
        try:
            await store.create_thought(thought("empty"))
            await _set_raw(conn, "empty", "")

            keys = await store.scope_partitions()
            hydrated = await store.get_thought("empty")
        finally:
            await conn.close()

        assert [key.is_malformed for key in keys] == [True]
        assert hydrated is not None


def _dreaming() -> DreamingExtension:
    return DreamingExtension(
        config=DreamingConfig(
            enabled=True,
            promote_threshold=0.0,
            self_filter_mode="any",
            max_p1_fraction=1.0,
            gates=DreamingGates(min_confirmations=0, min_age_cycles=0, enable_reflections=False),
            edges=EdgeCreationConfig(enabled=False),
            clustering_backend="numpy",
        )
    )


class TestADreamingRunRaises:
    @pytest.mark.parametrize("encoding", _ENCODINGS)
    async def test_a_document_discovery_decodes_stops_the_run_before_any_read_or_write(
        self, tmp_path: Path, encoding: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        conn, store = await _open(tmp_path / "d.db", encoding)
        try:
            for thought_id in ("a", "b"):
                await store.create_thought(
                    thought(thought_id, thought_type=ThoughtType.OBSERVATION)
                )
            await store.create_thought(thought("damaged", thought_type=ThoughtType.OBSERVATION))
            value, as_text_bytes = _documents(encoding)["blob-malformed"]
            await _set_raw(conn, "damaged", value, as_text_bytes=as_text_bytes)
            before = await world(conn)

            with (
                caplog.at_level(logging.DEBUG),
                StatementSpy(conn).watch() as statements,
                pytest.raises(CorruptRecordError) as caught,
            ):
                await _dreaming().run_consolidation(store, current_cycle=5)

            assert (caught.value.record_kind, caught.value.record_id) == ("thought", "damaged")
            assert record_writes(statements) == []
            assert await world(conn) == before
        finally:
            await conn.close()
        assert all(SENTINEL not in line for line in caplog.messages)

    @pytest.mark.parametrize("damage", _DAMAGES, ids=repr)
    async def test_a_document_sql_certifies_is_met_when_its_partition_is_read(
        self, tmp_path: Path, damage: Damage
    ) -> None:
        """Absent, null or a grammar name: listed under its partition, then the read raises."""
        conn, store = await _open(tmp_path / "d.db", "UTF-8")
        try:
            for thought_id in ("a", "b"):
                await store.create_thought(
                    thought(thought_id, thought_type=ThoughtType.OBSERVATION)
                )
            await damage_thought(conn, "b", damage)
            assert [key.is_default for key in await store.scope_partitions()] == [True]
            before = await world(conn)

            with (
                StatementSpy(conn).watch() as statements,
                pytest.raises(CorruptRecordError) as caught,
            ):
                await _dreaming().run_consolidation(store, current_cycle=5)

            assert caught.value.record_id == "b"
            assert SENTINEL not in str(caught.value)
            assert record_writes(statements) == []
            assert await world(conn) == before
        finally:
            await conn.close()

    async def test_control_decodable_legacy_scopes_are_skipped_without_an_error(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        conn, store = await _open(tmp_path / "d.db", "UTF-8")
        try:
            await store.create_thought(thought("home", thought_type=ThoughtType.OBSERVATION))
            for thought_id, document in {
                "number": '{"scope": 7}',
                "object": '{"scope": {"x": 1}}',
                "string": '{"scope": "Not A Scope"}',
            }.items():
                await store.create_thought(
                    thought(thought_id, thought_type=ThoughtType.OBSERVATION)
                )
                await _set_raw(conn, thought_id, document)

            with caplog.at_level(logging.INFO, logger="engrava.extensions.dreaming"):
                result = await _dreaming().run_consolidation(store, current_cycle=5)
        finally:
            await conn.close()

        assert result.candidates_evaluated == 1
        skipped = [m for m in caplog.messages if "partition(s) skipped" in m]
        assert len(skipped) == 1
        assert skipped[0].startswith("Dreaming: 3 scope partition(s) skipped")


@pytest.fixture(params=[False, True], ids=["journal-off", "journal-on"])
def journaling(request: pytest.FixtureRequest) -> bool:
    return bool(request.param)


@pytest.fixture
async def conn() -> AsyncIterator[aiosqlite.Connection]:
    connection = await open_connection()
    yield connection
    await connection.close()


@pytest.fixture
async def store(conn: aiosqlite.Connection, journaling: bool) -> SqliteEngravaCore:
    return await new_store(conn, journaling=journaling)


def _reflection(thought_id: str) -> ThoughtRecord:
    return thought(
        thought_id,
        thought_type=ThoughtType.REFLECTION,
        priority=Priority.P3,
        source=f"dreaming:{thought_id}",
        source_type=KnowledgeSource.DREAMING,
    )


async def _orphans(store: SqliteEngravaCore, count: int) -> list[str]:
    """``count`` reflections, each with one ARCHIVED source: every one is retirable."""
    for index in range(count):
        member, reflection = f"m{index}", f"r{index}"
        await store.create_thought(thought(member, thought_type=ThoughtType.OBSERVATION))
        await store.create_thought(_reflection(reflection))
        await store.create_edge(edge(f"e{index}", reflection, member, EdgeType.CONSOLIDATED_FROM))
        await store.update_thought(member, lifecycle_status=LifecycleStatus.ARCHIVED)
    listed = await store.list_thoughts(
        thought_type="REFLECTION", lifecycle_status="ACTIVE", limit=100
    )
    return [t.thought_id for t in listed]


def _member_of(reflection_id: str) -> str:
    return "m" + reflection_id[1:]


async def _statuses(conn: aiosqlite.Connection) -> dict[str, str]:
    cursor = await conn.execute("SELECT thought_id, lifecycle_status FROM thought")
    return {r[0]: r[1] for r in await cursor.fetchall()}


class TestTheSweepReadsEverythingBeforeItsFirstWrite:
    async def test_control_every_orphan_is_retired(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        order = await _orphans(store, 3)

        assert await store.retire_orphan_reflections() == 3
        statuses = await _statuses(conn)
        assert all(statuses[r] == "ARCHIVED" for r in order)

    @pytest.mark.parametrize("damage", _DAMAGES, ids=repr)
    async def test_a_damaged_source_of_the_last_candidate_refuses_the_sweep_unwritten(
        self,
        store: SqliteEngravaCore,
        conn: aiosqlite.Connection,
        damage: Damage,
    ) -> None:
        order = await _orphans(store, 3)
        last = order[-1]
        await damage_thought(conn, _member_of(last), damage)
        before = await world(conn)

        with StatementSpy(conn).watch() as statements, pytest.raises(CorruptRecordError) as caught:
            await store.retire_orphan_reflections()

        assert (caught.value.record_kind, caught.value.record_id) == ("thought", _member_of(last))
        assert caught.value.columns == damage.columns
        assert SENTINEL not in str(caught.value)
        assert record_writes(statements) == []
        assert await world(conn) == before
        statuses = await _statuses(conn)
        assert all(statuses[r] == "ACTIVE" for r in order)

    @pytest.mark.parametrize("damage", _DAMAGES, ids=repr)
    async def test_a_damaged_last_candidate_refuses_the_sweep_unwritten(
        self,
        store: SqliteEngravaCore,
        conn: aiosqlite.Connection,
        damage: Damage,
    ) -> None:
        order = await _orphans(store, 3)
        await damage_thought(conn, order[-1], damage)
        before = await world(conn)

        with StatementSpy(conn).watch() as statements, pytest.raises(CorruptRecordError) as caught:
            await store.retire_orphan_reflections()

        assert caught.value.record_id == order[-1]
        assert record_writes(statements) == []
        assert await world(conn) == before

    async def test_a_source_shared_by_two_reflections_is_named_once_and_nothing_is_written(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        order = await _orphans(store, 2)
        await store.create_edge(
            edge("shared", order[0], _member_of(order[1]), EdgeType.CONSOLIDATED_FROM)
        )
        await damage_thought(conn, _member_of(order[1]), _DAMAGES[0])
        before = await world(conn)

        with StatementSpy(conn).watch() as statements, pytest.raises(CorruptRecordError) as caught:
            await store.retire_orphan_reflections()

        assert caught.value.record_id == _member_of(order[1])
        assert record_writes(statements) == []
        assert await world(conn) == before

    async def test_damage_that_appears_after_the_first_read_is_named_not_skipped(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        """The loop decodes again (an earlier archive can change a later decision).

        Damage met there is still a typed error: it is never read as another scope's source.
        Writes made before it stand, as on any error that escapes mid-call.
        """
        order = await _orphans(store, 3)
        last = order[-1]
        first_read = store._refuse_damaged_scope_documents

        async def then_damage(reflection_ids: list[str]) -> None:
            await first_read(reflection_ids)
            await damage_thought(conn, _member_of(last), _DAMAGES[0])

        store._refuse_damaged_scope_documents = then_damage  # type: ignore[method-assign,assignment]

        with pytest.raises(CorruptRecordError) as caught:
            await store.retire_orphan_reflections()

        assert caught.value.record_id == _member_of(last)
        assert (await _statuses(conn))[last] == "ACTIVE"

    async def test_a_reflection_damaged_after_the_first_read_is_named_not_skipped(
        self, store: SqliteEngravaCore, conn: aiosqlite.Connection
    ) -> None:
        order = await _orphans(store, 3)
        last = order[-1]
        first_read = store._refuse_damaged_scope_documents

        async def then_damage(reflection_ids: list[str]) -> None:
            await first_read(reflection_ids)
            await damage_thought(conn, last, _DAMAGES[0])

        store._refuse_damaged_scope_documents = then_damage  # type: ignore[method-assign,assignment]

        with pytest.raises(CorruptRecordError) as caught:
            await store.retire_orphan_reflections()

        assert caught.value.record_id == last


_VECTORS = {"one": [1.0, 0.0], "two": [0.0, 1.0]}


def _embed(text: str) -> list[float]:
    for keyword, vector in _VECTORS.items():
        if keyword in text.lower():
            return list(vector)
    return [1.0, 1.0]


@pytest.fixture
async def embedding_store(conn: aiosqlite.Connection, journaling: bool) -> SqliteEngravaCore:
    provider = CallbackProvider(callback=_embed, dimension=2, model_name="two-d")
    return await new_store(
        conn, journaling=journaling, embedding_provider=provider, auto_embed=True
    )


async def _consolidate(store: SqliteEngravaCore, reflection_id: str, member_ids: list[str]) -> None:
    await store.create_thought(_reflection(reflection_id))
    for member_id in member_ids:
        await store.create_edge(
            edge(
                f"{reflection_id}-{member_id}", reflection_id, member_id, EdgeType.CONSOLIDATED_FROM
            )
        )
    await store.store_embedding(
        reflection_id,
        compute_centroid([_embed(await _content(store, m)) for m in member_ids]),
        model_name=CENTROID_MODEL_NAME,
    )


async def _content(store: SqliteEngravaCore, thought_id: str) -> str:
    found = await store.get_thought(thought_id)
    assert found is not None
    return found.content


async def _centroid(conn: aiosqlite.Connection, reflection_id: str) -> bytes:
    cursor = await conn.execute(
        "SELECT vector_blob FROM embedding WHERE owner_type = 'THOUGHT' AND owner_id = ?",
        (reflection_id,),
    )
    row = await cursor.fetchone()
    assert row is not None
    return bytes(row[0])


async def _setup_two_reflections(store: SqliteEngravaCore) -> None:
    """``m1`` feeds both reflections; ``r2`` also holds ``m2``, ``r1`` only ``m1``."""
    await store.create_thought(thought("m1", content="one", thought_type=ThoughtType.OBSERVATION))
    await store.create_thought(thought("m2", content="two", thought_type=ThoughtType.OBSERVATION))
    await _consolidate(store, "r1", ["m1"])
    await _consolidate(store, "r2", ["m1", "m2"])


def _count_centroid_writes(store: SqliteEngravaCore) -> list[str]:
    written: list[str] = []
    original = store.store_embedding

    async def counting(thought_id: str, vector: list[float], **kwargs: object) -> object:
        if kwargs.get("model_name") == CENTROID_MODEL_NAME:
            written.append(thought_id)
        return await original(thought_id, vector, **kwargs)  # type: ignore[arg-type]

    store.store_embedding = counting  # type: ignore[method-assign,assignment]
    return written


class TestTheRebindAsAUnitOfItsOwnRaises:
    """``_rebind_consolidated_reflections`` called directly: it reads before it writes."""

    async def test_control_both_centroids_are_rebound(
        self, embedding_store: SqliteEngravaCore
    ) -> None:
        await _setup_two_reflections(embedding_store)
        written = _count_centroid_writes(embedding_store)

        assert await embedding_store._rebind_consolidated_reflections("m1") == 2

        assert sorted(written) == ["r1", "r2"]

    @pytest.mark.parametrize("damage", _DAMAGES, ids=repr)
    async def test_a_damaged_member_of_the_last_reflection_refuses_the_rebind_unwritten(
        self,
        embedding_store: SqliteEngravaCore,
        conn: aiosqlite.Connection,
        damage: Damage,
    ) -> None:
        await _setup_two_reflections(embedding_store)
        # Only r2 holds another member, so the damage is met in whichever turn r2 has.
        await damage_thought(conn, "m2", damage)
        centroids = {r: await _centroid(conn, r) for r in ("r1", "r2")}
        written = _count_centroid_writes(embedding_store)

        with pytest.raises(CorruptRecordError) as caught:
            await embedding_store._rebind_consolidated_reflections("m1")

        assert (caught.value.record_kind, caught.value.record_id) == ("thought", "m2")
        assert caught.value.columns == damage.columns
        assert SENTINEL not in str(caught.value)
        assert written == []
        assert {r: await _centroid(conn, r) for r in ("r1", "r2")} == centroids

    @pytest.mark.parametrize("damage", _DAMAGES[:2], ids=repr)
    async def test_a_damaged_reflection_refuses_the_rebind_unwritten(
        self,
        embedding_store: SqliteEngravaCore,
        conn: aiosqlite.Connection,
        damage: Damage,
    ) -> None:
        await _setup_two_reflections(embedding_store)
        await damage_thought(conn, "r2", damage)
        centroids = {r: await _centroid(conn, r) for r in ("r1", "r2")}
        written = _count_centroid_writes(embedding_store)

        with pytest.raises(CorruptRecordError) as caught:
            await embedding_store._rebind_consolidated_reflections("m1")

        assert caught.value.record_id == "r2"
        assert written == []
        assert {r: await _centroid(conn, r) for r in ("r1", "r2")} == centroids

    @pytest.mark.parametrize("victim", ["m2", "r2"])
    async def test_damage_that_appears_after_the_first_read_is_named_not_skipped(
        self, embedding_store: SqliteEngravaCore, conn: aiosqlite.Connection, victim: str
    ) -> None:
        await _setup_two_reflections(embedding_store)
        first_read = embedding_store._refuse_damaged_scope_documents

        async def then_damage(reflection_ids: list[str]) -> None:
            await first_read(reflection_ids)
            await damage_thought(conn, victim, _DAMAGES[0])

        embedding_store._refuse_damaged_scope_documents = then_damage  # type: ignore[method-assign,assignment]

        with pytest.raises(CorruptRecordError) as caught:
            await embedding_store._rebind_consolidated_reflections("m1")

        assert caught.value.record_id == victim


_CORE_LOGGER = "engrava.infrastructure.sqlite.engrava_core"


@pytest.fixture
def log() -> Iterator[RecordingHandler]:
    handler = RecordingHandler()
    logger = logging.getLogger("engrava")
    previous = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    yield handler
    logger.removeHandler(handler)
    logger.setLevel(previous)


def _warnings(log: RecordingHandler) -> list[logging.LogRecord]:
    return [r for r in log.records if r.levelno >= logging.WARNING and r.name == _CORE_LOGGER]


class TestTheRebindThatFollowsAnUpdateWarnsInsteadOfRaising:
    """The update has stored its write, so the follow-up that meets damage is reported."""

    async def _updated(self, store: SqliteEngravaCore) -> ThoughtRecord:
        return await store.update_thought("m1", essence="two", content="two now")

    async def test_control_a_healthy_update_logs_nothing_and_rebinds_both(
        self, embedding_store: SqliteEngravaCore, log: RecordingHandler
    ) -> None:
        await _setup_two_reflections(embedding_store)
        written = _count_centroid_writes(embedding_store)

        await self._updated(embedding_store)

        assert sorted(written) == ["r1", "r2"]
        assert _warnings(log) == []

    @pytest.mark.parametrize("victim", ["m2", "r2"])
    @pytest.mark.parametrize("damage", _DAMAGES, ids=repr)
    async def test_the_update_returns_and_stores_its_write_and_one_warning_names_the_record(
        self,
        embedding_store: SqliteEngravaCore,
        conn: aiosqlite.Connection,
        log: RecordingHandler,
        damage: Damage,
        victim: str,
    ) -> None:
        await _setup_two_reflections(embedding_store)
        await damage_thought(conn, victim, damage)
        centroids = {r: await _centroid(conn, r) for r in ("r1", "r2")}
        written = _count_centroid_writes(embedding_store)

        updated = await self._updated(embedding_store)

        assert (updated.thought_id, updated.content) == ("m1", "two now")
        stored = await embedding_store.get_thought("m1")
        assert stored is not None
        assert stored.content == "two now"
        assert written == []
        assert {r: await _centroid(conn, r) for r in ("r1", "r2")} == centroids
        [record] = _warnings(log)
        text = log.format(record)
        assert f"'{victim}'" in text
        assert "stored thought" in text
        for column in damage.columns:
            assert column in text
        for cause in damage.cause_types:
            assert cause in text
        assert SENTINEL not in text
        assert record.exc_info is None
        assert all(SENTINEL not in line for line in log.formatted())

    @pytest.mark.parametrize("victim", ["m2", "r2"])
    async def test_damage_that_appears_after_the_first_read_is_reported_the_same_way(
        self,
        embedding_store: SqliteEngravaCore,
        conn: aiosqlite.Connection,
        log: RecordingHandler,
        victim: str,
    ) -> None:
        await _setup_two_reflections(embedding_store)
        first_read = embedding_store._refuse_damaged_scope_documents

        async def then_damage(reflection_ids: list[str]) -> None:
            await first_read(reflection_ids)
            await damage_thought(conn, victim, _DAMAGES[0])

        embedding_store._refuse_damaged_scope_documents = then_damage  # type: ignore[method-assign,assignment]

        updated = await self._updated(embedding_store)

        assert updated.content == "two now"
        [record] = _warnings(log)
        assert f"'{victim}'" in log.format(record)
        assert all(SENTINEL not in line for line in log.formatted())
