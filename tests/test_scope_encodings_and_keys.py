"""The scope SQL reads is the scope the decoded record carries, whatever the store.

Two things could make them differ, and neither is a hand-written row:

* **The database encoding.** A UTF-16 database stores TEXT as UTF-16, so
  ``CAST(... AS BLOB)`` returns UTF-16 bytes. The by-hash lookup must neither lose a
  healthy row there (and insert a duplicate) nor decode its payloads as UTF-8.
* **A key that starts with ``scope``.** The API accepts a metadata key such as
  ``"scope\\x00"``. SQLite's path lookup treats it as equal to ``"scope"``, Python
  does not. The lookup and the scope selector match the key exactly instead, so the
  two readers agree for every payload the API can write. A genuinely repeated key
  (only hand-written SQL can store one) counts once, first value, in both.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import (
    CoreThoughtRecord,
    CorruptRecordError,
    FieldOp,
    FieldPredicate,
    KnowledgeSource,
    LifecycleStatus,
    MetadataFilter,
    Priority,
    SqliteEngravaCore,
    ThoughtType,
)
from engrava.domain.models.provenance import ProvenanceContext
from engrava.domain.scope import scope_key_of_json, scope_key_of_metadata, scope_key_of_value
from engrava.infrastructure.sqlite.engrava_core import _compute_content_hash
from tests.test_top_level_key_reads import glob_blind_to_blobs

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from engrava.domain.models.thought import ThoughtRecord

_SAME = "Identical content for a dedup lookup."
_HASH = _compute_content_hash(_SAME)
_SCOPES = [pytest.param(None, id="default"), pytest.param("a", id="named")]


def _thought(
    thought_id: str,
    *,
    scope: str | None = None,
    metadata: dict[str, object] | None = None,
    essence: str = "essence",
    provenance: ProvenanceContext | None = None,
) -> CoreThoughtRecord:
    body: dict[str, object] = dict(metadata or {})
    if scope is not None:
        body["scope"] = scope
    return CoreThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.NOTE,
        essence=essence,
        content=_SAME,
        priority=Priority.P2,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test-suite",
        source_type=KnowledgeSource.EXPERIENCE,
        metadata=body,  # type: ignore[arg-type]
        provenance=provenance,
    )


async def _open(encoding: str) -> aiosqlite.Connection:
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA foreign_keys = ON")
    await conn.execute(f"PRAGMA encoding = '{encoding}'")
    boot = SqliteEngravaCore(conn)
    await boot.ensure_schema()
    cursor = await conn.execute("PRAGMA encoding")
    row = await cursor.fetchone()
    assert row is not None
    assert str(row[0]).lower() == encoding.lower()
    return conn


@pytest.fixture(params=["UTF-8", "UTF-16le", "UTF-16be"])
async def db(request: pytest.FixtureRequest) -> AsyncIterator[aiosqlite.Connection]:
    conn = await _open(request.param)
    yield conn
    await conn.close()


@pytest.fixture
async def store(db: aiosqlite.Connection) -> SqliteEngravaCore:
    s = SqliteEngravaCore(db)
    await s._probe_fts()
    return s


async def _count(db: aiosqlite.Connection) -> int:
    cursor = await db.execute("SELECT COUNT(*) FROM thought")
    row = await cursor.fetchone()
    assert row is not None
    return int(row[0])


async def _confirmations(db: aiosqlite.Connection, thought_id: str) -> int:
    cursor = await db.execute(
        "SELECT confirmation_count FROM thought WHERE thought_id = ?", (thought_id,)
    )
    row = await cursor.fetchone()
    assert row is not None
    return int(row[0])


async def _stored_json(db: aiosqlite.Connection, thought_id: str) -> str:
    cursor = await db.execute(
        "SELECT metadata_json FROM thought WHERE thought_id = ?", (thought_id,)
    )
    row = await cursor.fetchone()
    assert row is not None
    return str(row[0])


async def _via_get_or_create(store: SqliteEngravaCore, thought: ThoughtRecord) -> str:
    record, _ = await store.get_or_create(thought)
    return record.thought_id


async def _via_upsert(store: SqliteEngravaCore, thought: ThoughtRecord) -> str:
    return (await store.upsert_by_hash(thought)).thought_id


async def _via_create_dedup(store: SqliteEngravaCore, thought: ThoughtRecord) -> str:
    return (await store.create_thought(thought, deduplicate=True)).thought_id


async def _via_bulk_dedup(store: SqliteEngravaCore, thought: ThoughtRecord) -> str:
    return (await store.bulk_store([thought], deduplicate=True))[0].thought_id


_PATHS: dict[str, Callable[[SqliteEngravaCore, ThoughtRecord], Awaitable[str]]] = {
    "get_or_create": _via_get_or_create,
    "upsert_by_hash": _via_upsert,
    "create_thought_dedup": _via_create_dedup,
    "bulk_store_dedup": _via_bulk_dedup,
}


@pytest.fixture(params=sorted(_PATHS))
def path(
    request: pytest.FixtureRequest,
) -> Callable[[SqliteEngravaCore, ThoughtRecord], Awaitable[str]]:
    return _PATHS[request.param]  # type: ignore[no-any-return]


class TestEveryDatabaseEncoding:
    """A healthy store dedups whatever encoding it was created with."""

    @pytest.mark.parametrize("scope", _SCOPES)
    async def test_every_dedup_path_finds_the_stored_row(
        self,
        store: SqliteEngravaCore,
        db: aiosqlite.Connection,
        path: Callable[[SqliteEngravaCore, ThoughtRecord], Awaitable[str]],
        scope: str | None,
    ) -> None:
        await store.create_thought(_thought("old", scope=scope))

        matched = await path(store, _thought("new", scope=scope))

        assert matched == "old"
        assert await _count(db) == 1

    @pytest.mark.parametrize("scope", _SCOPES)
    async def test_a_hit_confirms_the_stored_row_once(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, scope: str | None
    ) -> None:
        await store.create_thought(_thought("old", scope=scope))

        record, created = await store.get_or_create(_thought("new", scope=scope))

        assert (created, record.thought_id) == (False, "old")
        assert await _confirmations(db, "old") == 1

    @pytest.mark.parametrize("scope", _SCOPES)
    async def test_an_upsert_updates_the_stored_row_in_place(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, scope: str | None
    ) -> None:
        await store.create_thought(_thought("old", scope=scope, essence="old essence"))

        stored = await store.upsert_by_hash(_thought("new", scope=scope, essence="new essence"))

        assert stored.thought_id == "old"
        assert stored.essence == "new essence"
        assert await _count(db) == 1

    async def test_another_scope_is_still_another_row(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought("a-row", scope="a"))

        record, created = await store.get_or_create(_thought("b-row", scope="b"))

        assert (created, record.thought_id) == (True, "b-row")
        assert await _count(db) == 2

    @pytest.mark.parametrize("scope", _SCOPES)
    @pytest.mark.parametrize(
        ("metadata", "provenance"),
        [
            ({}, None),
            ({"k": "caf\u00e9", "cjk": "\u4e2d\u6587", "emoji": "\U0001f600"}, None),
            ({"n": {"x": 1, "y": 1.5, "t": True, "z": None}}, None),
            ({"k": "v"}, ProvenanceContext(actor_id="bob", session_id="s-\u00e9")),
        ],
        ids=["empty", "unicode", "nested", "provenance"],
    )
    async def test_the_candidate_row_hydrates_to_the_record_get_thought_returns(
        self,
        store: SqliteEngravaCore,
        scope: str | None,
        metadata: dict[str, object],
        provenance: ProvenanceContext | None,
    ) -> None:
        await store.create_thought(
            _thought("only", scope=scope, metadata=metadata, provenance=provenance)
        )

        from_lookup = await store._get_thought_by_content_hash(_HASH, scope=scope)
        from_get = await store.get_thought("only")

        assert from_lookup is not None
        assert from_get is not None
        assert from_lookup.model_dump_json() == from_get.model_dump_json()

    @pytest.mark.parametrize("scope", _SCOPES)
    async def test_an_unusable_row_is_skipped_and_the_healthy_one_after_it_is_found(
        self,
        store: SqliteEngravaCore,
        db: aiosqlite.Connection,
        path: Callable[[SqliteEngravaCore, ThoughtRecord], Awaitable[str]],
        scope: str | None,
    ) -> None:
        await store.create_thought(_thought("bad", scope=scope))
        await store.create_thought(_thought("good", scope=scope))
        bad = '{"n": [1]}' if scope is None else '{"scope": "a", "n": [1]}'
        await db.execute("UPDATE thought SET metadata_json = ? WHERE thought_id = 'bad'", (bad,))
        await db.commit()

        matched = await path(store, _thought("new", scope=scope))

        assert matched == "good"
        assert await _count(db) == 2

    @pytest.mark.parametrize("scope", _SCOPES)
    async def test_a_row_with_text_after_a_nul_character_is_skipped(
        self,
        store: SqliteEngravaCore,
        db: aiosqlite.Connection,
        scope: str | None,
    ) -> None:
        await store.create_thought(_thought("bad", scope=scope))
        base = "{}" if scope is None else '{"scope": "a"}'
        await db.execute(
            "UPDATE thought SET metadata_json = ? WHERE thought_id = 'bad'",
            (base + "\x00garbage",),
        )
        await db.commit()

        record, created = await store.get_or_create(_thought("new", scope=scope))

        assert (created, record.thought_id) == (True, "new")


class TestTheTransportFollowsTheEncoding:
    async def test_the_select_list_casts_the_payloads_only_in_a_utf8_database(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        cursor = await db.execute("PRAGMA encoding")
        row = await cursor.fetchone()
        assert row is not None
        is_utf8 = str(row[0]) == "UTF-8"

        columns = await store._candidate_select_list()

        cast = 'CAST("metadata_json" AS BLOB) AS "metadata_json"'
        assert (cast in columns) is is_utf8
        assert ('CAST("provenance" AS BLOB) AS "provenance"' in columns) is is_utf8
        assert '"essence"' in columns

    async def test_a_candidate_payload_is_bytes_in_utf8_and_text_in_utf16(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought("only", metadata={"k": "caf\u00e9"}))
        cursor = await db.execute("PRAGMA encoding")
        encoding_row = await cursor.fetchone()
        assert encoding_row is not None
        columns = await store._candidate_select_list()
        cursor = await db.execute(f"SELECT {columns} FROM thought")  # noqa: S608
        row = await cursor.fetchone()
        assert row is not None

        expected = bytes if str(encoding_row[0]) == "UTF-8" else str
        assert isinstance(row["metadata_json"], expected)
        assert json.loads(row["metadata_json"]) == {"k": "caf\u00e9"}

    async def test_the_encoding_is_read_once_per_store(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        statements: list[str] = []
        await db.set_trace_callback(statements.append)
        try:
            await store.create_thought(_thought("only"))
            for _ in range(3):
                await store._get_thought_by_content_hash(_HASH, scope=None)
        finally:
            await db.set_trace_callback(lambda _statement: None)

        reads = [s for s in statements if s.strip().upper().startswith("PRAGMA ENCODING")]
        assert len(reads) == 1


class TestTheEncodingIsReadOnce:
    async def test_no_row_costs_a_second_read_of_the_encoding(
        self, db: aiosqlite.Connection
    ) -> None:
        store = SqliteEngravaCore(db)
        statements: list[str] = []
        await db.set_trace_callback(statements.append)
        try:
            await store.create_thought(_thought("only"))
            for _ in range(3):
                await store.get_thought("only")
                await store.list_thoughts()
                await store._get_thought_by_content_hash(_HASH, scope=None)
                await store.get_or_create(_thought("again"))
        finally:
            await db.set_trace_callback(lambda _statement: None)

        reads = [s for s in statements if s.strip().upper().startswith("PRAGMA ENCODING")]
        assert len(reads) == 1


# Metadata the API accepts whose decoded scope SQLite's own path lookup reads differently.
_NUL_KEYS = [
    pytest.param({"scope\x00": "a", "scope": "b"}, "b", id="nul-suffixed-key-first"),
    pytest.param({"scope\x00": "a"}, None, id="nul-suffixed-key-only"),
    pytest.param({"scope\x00x": "a", "scope": "b"}, "b", id="nul-then-more"),
    pytest.param({"scope\x00\x00": "a", "scope": "b"}, "b", id="two-nuls"),
    pytest.param({"scope": "b", "scope\x00": "a"}, "b", id="real-key-first"),
    pytest.param({"\x00scope": "a", "scope": "b"}, "b", id="nul-prefixed-key"),
]


class TestAKeyThatStartsWithScope:
    @pytest.fixture
    async def utf8_store(self) -> AsyncIterator[SqliteEngravaCore]:
        conn = await _open("UTF-8")
        s = SqliteEngravaCore(conn)
        await s._probe_fts()
        yield s
        await conn.close()

    @pytest.mark.parametrize(("metadata", "decoded_scope"), _NUL_KEYS)
    async def test_the_decoded_scope_and_the_partition_key_agree(
        self,
        utf8_store: SqliteEngravaCore,
        metadata: dict[str, object],
        decoded_scope: str | None,
    ) -> None:
        await utf8_store.create_thought(_thought("row", metadata=metadata))
        stored = await utf8_store.get_thought("row")
        assert stored is not None
        raw = await _stored_json(utf8_store._db, "row")

        assert stored.metadata.get("scope") == decoded_scope
        assert scope_key_of_metadata(stored.metadata) == scope_key_of_value(decoded_scope)
        assert scope_key_of_json(raw) == scope_key_of_value(decoded_scope)

    @pytest.mark.parametrize(("metadata", "decoded_scope"), _NUL_KEYS)
    async def test_the_scopes_own_selector_selects_the_row_and_no_other_scopes_does(
        self,
        utf8_store: SqliteEngravaCore,
        metadata: dict[str, object],
        decoded_scope: str | None,
    ) -> None:
        await utf8_store.create_thought(_thought("row", metadata=metadata))
        own = scope_key_of_value(decoded_scope).selector()
        other = scope_key_of_value("a" if decoded_scope != "a" else "zzz").selector()
        assert own is not None
        assert other is not None

        selected = await utf8_store.list_thoughts(filters=own)
        not_selected = await utf8_store.list_thoughts(filters=other)

        assert [r.thought_id for r in selected] == ["row"]
        assert not_selected == []
        assert await utf8_store.count_thoughts(filters=own) == 1
        assert await utf8_store.count_thoughts(filters=other) == 0

    @pytest.mark.parametrize(("metadata", "decoded_scope"), _NUL_KEYS)
    async def test_a_candidate_in_the_scope_sqlite_misreads_is_not_a_hit_and_retags_nothing(
        self,
        utf8_store: SqliteEngravaCore,
        path: Callable[[SqliteEngravaCore, ThoughtRecord], Awaitable[str]],
        metadata: dict[str, object],
        decoded_scope: str | None,
    ) -> None:
        if decoded_scope == "a":
            pytest.skip("the decoded scope is the one SQLite reads")
        await utf8_store.create_thought(_thought("row", metadata=metadata))
        before = await _stored_json(utf8_store._db, "row")

        matched = await path(utf8_store, _thought("new", scope="a"))

        assert matched == "new"
        assert await _count(utf8_store._db) == 2
        assert await _stored_json(utf8_store._db, "row") == before
        assert await _confirmations(utf8_store._db, "row") == 0

    @pytest.mark.parametrize(("metadata", "decoded_scope"), _NUL_KEYS)
    async def test_a_candidate_in_the_decoded_scope_is_the_hit(
        self,
        utf8_store: SqliteEngravaCore,
        path: Callable[[SqliteEngravaCore, ThoughtRecord], Awaitable[str]],
        metadata: dict[str, object],
        decoded_scope: str | None,
    ) -> None:
        await utf8_store.create_thought(_thought("row", metadata=metadata))

        matched = await path(utf8_store, _thought("new", scope=decoded_scope))

        assert matched == "row"
        assert await _count(utf8_store._db) == 1

    @pytest.mark.parametrize(("metadata", "decoded_scope"), _NUL_KEYS)
    async def test_get_or_create_from_the_decoded_scope_confirms_that_row(
        self,
        utf8_store: SqliteEngravaCore,
        metadata: dict[str, object],
        decoded_scope: str | None,
    ) -> None:
        await utf8_store.create_thought(_thought("row", metadata=metadata))

        record, created = await utf8_store.get_or_create(_thought("new", scope=decoded_scope))

        assert (created, record.thought_id) == (False, "row")
        assert dict(record.metadata) == metadata
        assert await _confirmations(utf8_store._db, "row") == 1

    async def test_an_upsert_from_the_decoded_scope_keeps_the_keys_it_does_not_change(
        self, utf8_store: SqliteEngravaCore
    ) -> None:
        metadata: dict[str, object] = {"scope\x00": "a", "scope": "b"}
        await utf8_store.create_thought(_thought("row", metadata=metadata))

        stored = await utf8_store.upsert_by_hash(_thought("new", metadata=dict(metadata)))

        assert stored.thought_id == "row"
        assert dict(stored.metadata) == metadata

    async def test_both_scopes_can_hold_the_same_content_beside_the_nul_keyed_row(
        self, utf8_store: SqliteEngravaCore
    ) -> None:
        await utf8_store.create_thought(_thought("row", metadata={"scope\x00": "a", "scope": "b"}))
        await utf8_store.create_thought(_thought("a-row", scope="a"))

        in_a, created_a = await utf8_store.get_or_create(_thought("new-a", scope="a"))
        in_b, created_b = await utf8_store.get_or_create(_thought("new-b", scope="b"))

        assert (created_a, in_a.thought_id) == (False, "a-row")
        assert (created_b, in_b.thought_id) == (False, "row")


class TestABlobPayloadHoldingANulKey:
    """A ``metadata_json`` left as a BLOB is read in the scope the decoded record carries.

    A build compiled with ``LIKE_DOESNT_MATCH_BLOBS`` never lets ``GLOB`` match a BLOB, so the
    reader must not rely on it to find the escaped NUL in one; ``blind-to-blobs`` runs the same
    cases on a connection that behaves that way whatever the interpreter's SQLite was built with.
    The BLOB holds the payload in the database encoding, which is what ``CAST(... AS BLOB)`` gives
    and what SQLite reads back as text, so a UTF-16 database holds UTF-16 bytes.
    """

    @pytest.fixture(
        params=[
            (build, encoding)
            for encoding in ("UTF-8", "UTF-16le", "UTF-16be")
            for build in ("native", "blind-to-blobs")
        ],
        ids=lambda param: f"{param[0]}-{param[1]}",
    )
    async def blob_store(self, request: pytest.FixtureRequest) -> AsyncIterator[SqliteEngravaCore]:
        build, encoding = request.param
        conn = await _open(encoding)
        s = SqliteEngravaCore(conn)
        await s.ensure_schema()
        if build == "blind-to-blobs":
            await conn.create_function("glob", 2, glob_blind_to_blobs, deterministic=True)
        yield s
        await conn.close()

    @staticmethod
    async def _keep_as_blob(store: SqliteEngravaCore, thought_id: str) -> bytes:
        await store._db.execute(
            "UPDATE thought SET metadata_json = CAST(metadata_json AS BLOB) WHERE thought_id = ?",
            (thought_id,),
        )
        await store._db.commit()
        return await TestABlobPayloadHoldingANulKey._payload(store, thought_id)

    @staticmethod
    async def _payload(store: SqliteEngravaCore, thought_id: str) -> bytes:
        cursor = await store._db.execute(
            "SELECT metadata_json FROM thought WHERE thought_id = ?", (thought_id,)
        )
        row = await cursor.fetchone()
        assert row is not None
        assert isinstance(row[0], bytes)
        return bytes(row[0])

    @pytest.mark.parametrize(("metadata", "decoded_scope"), _NUL_KEYS)
    async def test_the_scopes_own_selector_selects_the_row_and_no_other_scopes_does(
        self,
        blob_store: SqliteEngravaCore,
        metadata: dict[str, object],
        decoded_scope: str | None,
    ) -> None:
        await blob_store.create_thought(_thought("row", metadata=metadata))
        await self._keep_as_blob(blob_store, "row")
        own = scope_key_of_value(decoded_scope).selector()
        other = scope_key_of_value("a" if decoded_scope != "a" else "zzz").selector()
        assert own is not None
        assert other is not None

        selected = await blob_store.list_thoughts(filters=own)
        not_selected = await blob_store.list_thoughts(filters=other)

        assert [r.thought_id for r in selected] == ["row"]
        assert not_selected == []

    @pytest.mark.parametrize(("metadata", "decoded_scope"), _NUL_KEYS)
    async def test_the_hash_lookup_finds_the_row_only_in_its_decoded_scope(
        self,
        blob_store: SqliteEngravaCore,
        metadata: dict[str, object],
        decoded_scope: str | None,
    ) -> None:
        await blob_store.create_thought(_thought("row", metadata=metadata))
        await self._keep_as_blob(blob_store, "row")

        own = await blob_store._get_thought_by_content_hash(_HASH, scope=decoded_scope)
        other = await blob_store._get_thought_by_content_hash(
            _HASH, scope="a" if decoded_scope != "a" else "zzz"
        )

        assert own is not None
        assert own.thought_id == "row"
        assert other is None

    @pytest.mark.parametrize(("metadata", "decoded_scope"), _NUL_KEYS)
    async def test_a_candidate_in_the_scope_sqlite_misreads_is_not_a_hit_and_retags_nothing(
        self,
        blob_store: SqliteEngravaCore,
        path: Callable[[SqliteEngravaCore, ThoughtRecord], Awaitable[str]],
        metadata: dict[str, object],
        decoded_scope: str | None,
    ) -> None:
        if decoded_scope == "a":
            pytest.skip("the decoded scope is the one SQLite reads")
        await blob_store.create_thought(_thought("row", metadata=metadata))
        before = await self._keep_as_blob(blob_store, "row")

        matched = await path(blob_store, _thought("new", scope="a"))

        assert matched == "new"
        assert await _count(blob_store._db) == 2
        assert await self._payload(blob_store, "row") == before
        assert await _confirmations(blob_store._db, "row") == 0

    @pytest.mark.parametrize(("metadata", "decoded_scope"), _NUL_KEYS)
    async def test_a_candidate_in_the_decoded_scope_is_the_hit(
        self,
        blob_store: SqliteEngravaCore,
        path: Callable[[SqliteEngravaCore, ThoughtRecord], Awaitable[str]],
        metadata: dict[str, object],
        decoded_scope: str | None,
    ) -> None:
        await blob_store.create_thought(_thought("row", metadata=metadata))
        await self._keep_as_blob(blob_store, "row")

        matched = await path(blob_store, _thought("new", scope=decoded_scope))

        assert matched == "row"
        assert await _count(blob_store._db) == 1


class TestABlobPayloadInTheDatabaseEncoding:
    """A payload left as a BLOB is the text SQLite reads in the database encoding.

    ``CAST(metadata_json AS BLOB)`` returns the bytes the database stores, so in a UTF-16
    database they are UTF-16. SQLite's JSON functions read a BLOB as text in that encoding;
    hydration, the by-hash lookup and the filters must agree with ``json_extract`` on the same
    row, and bytes that encoding cannot decode stay damaged.
    """

    @pytest.fixture(params=["UTF-8", "UTF-16le", "UTF-16be"])
    async def blob_db(self, request: pytest.FixtureRequest) -> AsyncIterator[SqliteEngravaCore]:
        conn = await _open(request.param)
        s = SqliteEngravaCore(conn)
        await s.ensure_schema()
        yield s
        await conn.close()

    @staticmethod
    async def _keep_as_blob(store: SqliteEngravaCore, thought_id: str) -> bytes:
        await store._db.execute(
            "UPDATE thought SET metadata_json = CAST(metadata_json AS BLOB) WHERE thought_id = ?",
            (thought_id,),
        )
        await store._db.commit()
        cursor = await store._db.execute(
            "SELECT metadata_json FROM thought WHERE thought_id = ?", (thought_id,)
        )
        row = await cursor.fetchone()
        assert row is not None
        assert isinstance(row[0], bytes)
        return bytes(row[0])

    @staticmethod
    async def _sqlite_reads(store: SqliteEngravaCore, thought_id: str) -> tuple[int, object]:
        cursor = await store._db.execute(
            "SELECT json_valid(metadata_json), CASE WHEN json_valid(metadata_json) "
            "THEN json_extract(metadata_json, '$.scope') END FROM thought WHERE thought_id = ?",
            (thought_id,),
        )
        row = await cursor.fetchone()
        assert row is not None
        return int(row[0]), row[1]

    @pytest.mark.parametrize("scope", _SCOPES)
    async def test_sqlite_and_the_decoded_record_read_the_same_scope(
        self, blob_db: SqliteEngravaCore, scope: str | None
    ) -> None:
        await blob_db.create_thought(_thought("only", scope=scope, metadata={"k": "caf\u00e9"}))
        await self._keep_as_blob(blob_db, "only")

        valid, sqlite_scope = await self._sqlite_reads(blob_db, "only")
        record = await blob_db.get_thought("only")

        assert valid == 1
        assert record is not None
        assert sqlite_scope == scope
        assert record.metadata.get("scope") == scope
        assert record.metadata["k"] == "caf\u00e9"

    @pytest.mark.parametrize("scope", _SCOPES)
    async def test_the_hash_lookup_hydrates_the_record_get_thought_returns(
        self, blob_db: SqliteEngravaCore, scope: str | None
    ) -> None:
        await blob_db.create_thought(
            _thought(
                "only",
                scope=scope,
                metadata={"k": "caf\u00e9"},
                provenance=ProvenanceContext(actor_id="bob", session_id="s-\u00e9"),
            )
        )
        await self._keep_as_blob(blob_db, "only")
        await blob_db._db.execute("UPDATE thought SET provenance = CAST(provenance AS BLOB)")
        await blob_db._db.commit()

        from_lookup = await blob_db._get_thought_by_content_hash(_HASH, scope=scope)
        from_get = await blob_db.get_thought("only")

        assert from_lookup is not None
        assert from_get is not None
        assert from_lookup.model_dump_json() == from_get.model_dump_json()

    @pytest.mark.parametrize("scope", _SCOPES)
    async def test_every_dedup_path_finds_the_stored_row(
        self,
        blob_db: SqliteEngravaCore,
        path: Callable[[SqliteEngravaCore, ThoughtRecord], Awaitable[str]],
        scope: str | None,
    ) -> None:
        await blob_db.create_thought(_thought("old", scope=scope))
        await self._keep_as_blob(blob_db, "old")

        matched = await path(blob_db, _thought("new", scope=scope))

        assert matched == "old"
        assert await _count(blob_db._db) == 1

    @pytest.mark.parametrize("scope", _SCOPES)
    async def test_a_hit_confirms_the_stored_row_once(
        self, blob_db: SqliteEngravaCore, scope: str | None
    ) -> None:
        await blob_db.create_thought(_thought("old", scope=scope))
        await self._keep_as_blob(blob_db, "old")

        record, created = await blob_db.get_or_create(_thought("new", scope=scope))

        assert (created, record.thought_id) == (False, "old")
        assert await _confirmations(blob_db._db, "old") == 1

    async def test_another_scope_is_still_another_row(self, blob_db: SqliteEngravaCore) -> None:
        await blob_db.create_thought(_thought("a-row", scope="a"))
        await self._keep_as_blob(blob_db, "a-row")

        record, created = await blob_db.get_or_create(_thought("b-row", scope="b"))

        assert (created, record.thought_id) == (True, "b-row")
        assert await _count(blob_db._db) == 2

    @pytest.mark.parametrize("scope", _SCOPES)
    async def test_the_filters_select_the_row_the_scope_and_a_key_name(
        self, blob_db: SqliteEngravaCore, scope: str | None
    ) -> None:
        await blob_db.create_thought(_thought("only", scope=scope, metadata={"k": "v"}))
        await self._keep_as_blob(blob_db, "only")
        own = scope_key_of_value(scope).selector()
        other = scope_key_of_value("zzz" if scope != "zzz" else "yyy").selector()
        by_key = MetadataFilter([FieldPredicate("$.k", FieldOp.EQ, "v")])
        by_other_key = MetadataFilter([FieldPredicate("$.k", FieldOp.EQ, "w")])
        assert own is not None
        assert other is not None

        assert [r.thought_id for r in await blob_db.list_thoughts(filters=own)] == ["only"]
        assert await blob_db.list_thoughts(filters=other) == []
        assert [r.thought_id for r in await blob_db.list_thoughts(filters=by_key)] == ["only"]
        assert await blob_db.list_thoughts(filters=by_other_key) == []

    @pytest.fixture(params=["UTF-16le", "UTF-16be"])
    async def utf16_db(self, request: pytest.FixtureRequest) -> AsyncIterator[SqliteEngravaCore]:
        conn = await _open(request.param)
        s = SqliteEngravaCore(conn)
        await s.ensure_schema()
        yield s
        await conn.close()

    async def test_bytes_in_another_encoding_are_not_json_for_either_reader(
        self, utf16_db: SqliteEngravaCore
    ) -> None:
        """UTF-8 bytes in a UTF-16 database are UTF-16 text to SQLite, and not a document."""
        await utf16_db.create_thought(_thought("old"))
        await utf16_db._db.execute(
            "UPDATE thought SET metadata_json = ? WHERE thought_id = 'old'",
            (b'{"scope": "a"}',),
        )
        await utf16_db._db.commit()

        valid, _ = await self._sqlite_reads(utf16_db, "old")
        record, created = await utf16_db.get_or_create(_thought("new"))

        assert valid == 0
        assert (created, record.thought_id) == (True, "new")
        with pytest.raises(CorruptRecordError):
            await utf16_db.get_thought("old")

    @pytest.mark.parametrize(
        "text",
        ["{", "{\ud800}"],
        ids=["odd-length", "lone-surrogate"],
    )
    async def test_bytes_the_encoding_cannot_decode_are_skipped(
        self, utf16_db: SqliteEngravaCore, text: str
    ) -> None:
        cursor = await utf16_db._db.execute("PRAGMA encoding")
        encoding_row = await cursor.fetchone()
        assert encoding_row is not None
        codec = "utf-16-le" if str(encoding_row[0]) == "UTF-16le" else "utf-16-be"
        raw = text.encode(codec, errors="surrogatepass")
        if text == "{":
            raw += b"\x00"
        await utf16_db.create_thought(_thought("bad"))
        await utf16_db.create_thought(_thought("good"))
        await utf16_db._db.execute(
            "UPDATE thought SET metadata_json = ? WHERE thought_id = 'bad'", (raw,)
        )
        await utf16_db._db.commit()

        matched = await _via_get_or_create(utf16_db, _thought("new"))

        assert matched == "good"
        assert await _count(utf16_db._db) == 2


class TestABareStoreReadsTheDatabaseEncoding:
    """A store that never ran ``ensure_schema`` still reads a BLOB in the database encoding.

    ``SqliteEngravaCore(conn)`` over an existing database is a documented way in. The
    store reads ``PRAGMA encoding`` before the first row it fetches for hydration, so a
    payload held as native-encoding bytes is decoded as SQLite reads it.
    """

    @pytest.fixture(params=["UTF-8", "UTF-16le", "UTF-16be"])
    async def bare(self, request: pytest.FixtureRequest) -> AsyncIterator[SqliteEngravaCore]:
        conn = await _open(request.param)
        seed = SqliteEngravaCore(conn)
        await seed.ensure_schema()
        await seed.create_thought(
            _thought(
                "default",
                metadata={"k": "caf\u00e9"},
                provenance=ProvenanceContext(actor_id="bob", session_id="s-\u00e9"),
            )
        )
        await seed.create_thought(_thought("named", scope="a", essence="in a"))
        await conn.execute(
            "UPDATE thought SET metadata_json = CAST(metadata_json AS BLOB), "
            "provenance = CAST(provenance AS BLOB)"
        )
        await conn.commit()
        cursor = await conn.execute("SELECT DISTINCT typeof(metadata_json) FROM thought")
        assert [row[0] for row in await cursor.fetchall()] == ["blob"]
        store = SqliteEngravaCore(conn)
        assert store._payload_codec is None
        yield store
        await conn.close()

    async def test_get_thought_decodes_the_row(self, bare: SqliteEngravaCore) -> None:
        record = await bare.get_thought("default")

        assert record is not None
        assert record.metadata == {"k": "caf\u00e9"}
        assert record.provenance is not None
        assert record.provenance.session_id == "s-\u00e9"

    async def test_get_thought_versioned_decodes_the_row(self, bare: SqliteEngravaCore) -> None:
        versioned = await bare.get_thought_versioned("named")

        assert versioned is not None
        assert versioned.record.metadata == {"scope": "a"}

    async def test_a_listing_decodes_every_row(self, bare: SqliteEngravaCore) -> None:
        listed = {record.thought_id: dict(record.metadata) for record in await bare.list_thoughts()}

        assert listed == {"default": {"k": "caf\u00e9"}, "named": {"scope": "a"}}

    async def test_a_scope_filter_selects_the_row(self, bare: SqliteEngravaCore) -> None:
        selector = scope_key_of_value("a").selector()
        assert selector is not None

        listed = await bare.list_thoughts(filters=selector)

        assert [record.thought_id for record in listed] == ["named"]

    @pytest.mark.parametrize("scope", _SCOPES)
    async def test_every_dedup_path_finds_the_stored_row(
        self,
        bare: SqliteEngravaCore,
        path: Callable[[SqliteEngravaCore, ThoughtRecord], Awaitable[str]],
        scope: str | None,
    ) -> None:
        matched = await path(bare, _thought("new", scope=scope, metadata={"k": "caf\u00e9"}))

        assert matched == ("default" if scope is None else "named")
        assert await _count(bare._db) == 2

    async def test_an_update_reads_the_stored_row(self, bare: SqliteEngravaCore) -> None:
        updated = await bare.update_thought("default", essence="changed")

        assert updated.essence == "changed"
        assert updated.metadata == {"k": "caf\u00e9"}

    async def test_a_confirmation_reads_the_stored_row(self, bare: SqliteEngravaCore) -> None:
        confirmed = await bare.confirm_thought("default")

        assert confirmed.confirmation_count == 1
        assert confirmed.metadata == {"k": "caf\u00e9"}

    async def test_a_deletion_reads_the_stored_row(self, bare: SqliteEngravaCore) -> None:
        await bare.delete_thought("default")

        assert await _count(bare._db) == 1


class TestAnUnreadEncodingIsNeverGuessed:
    def test_payload_bytes_with_no_codec_are_refused(self) -> None:
        from engrava.infrastructure.sqlite.engrava_core import _decode_stored_metadata

        with pytest.raises(RuntimeError, match="encoding"):
            _decode_stored_metadata(b"{}", codec=None)

    def test_text_needs_no_codec(self) -> None:
        from engrava.infrastructure.sqlite.engrava_core import _decode_stored_metadata

        assert _decode_stored_metadata("{}", codec=None) == {}

    async def test_a_mapper_reached_with_bytes_before_the_encoding_is_read_fails(self) -> None:
        conn = await _open("UTF-16le")
        try:
            seed = SqliteEngravaCore(conn)
            await seed.ensure_schema()
            await seed.create_thought(_thought("only"))
            await conn.execute("UPDATE thought SET metadata_json = CAST(metadata_json AS BLOB)")
            await conn.commit()
            cursor = await conn.execute("SELECT * FROM thought")
            row = await cursor.fetchone()
            assert row is not None
            bare = SqliteEngravaCore(conn)

            with pytest.raises(RuntimeError, match="encoding"):
                bare._row_to_thought(row)
        finally:
            await conn.close()


class TestRepeatedKeysWrittenByHand:
    """Only hand-written SQL can store a repeated key; the first one counts, everywhere."""

    @pytest.fixture
    async def utf8_store(self) -> AsyncIterator[SqliteEngravaCore]:
        conn = await _open("UTF-8")
        s = SqliteEngravaCore(conn)
        await s._probe_fts()
        yield s
        await conn.close()

    @pytest.mark.parametrize(
        ("raw", "first_scope"),
        [
            ('{"scope": "a", "scope": "b"}', "a"),
            ('{"scope": "a", "scope\\u0000": "x", "scope": "b"}', "a"),
            ('{"scope\\u0000": "x", "scope": "a", "scope": "b"}', "a"),
            ('{"scope": null, "scope": "b"}', None),
        ],
        ids=["plain", "nul-key-between", "nul-key-first", "null-first"],
    )
    async def test_the_lookup_the_selector_and_the_record_read_the_first_one(
        self,
        utf8_store: SqliteEngravaCore,
        raw: str,
        first_scope: str | None,
    ) -> None:
        db = utf8_store._db
        await utf8_store.create_thought(_thought("row"))
        await db.execute("UPDATE thought SET metadata_json = ? WHERE thought_id = 'row'", (raw,))
        await db.commit()
        selector = scope_key_of_value(first_scope).selector()
        assert selector is not None

        record = await utf8_store._get_thought_by_content_hash(_HASH, scope=first_scope)
        other = await utf8_store._get_thought_by_content_hash(
            _HASH, scope="b" if first_scope else "a"
        )
        selected = await utf8_store.list_thoughts(filters=selector)
        stored = await utf8_store.get_thought("row")

        assert record is not None
        assert other is None
        assert [r.thought_id for r in selected] == ["row"]
        assert stored is not None
        assert scope_key_of_json(raw) == scope_key_of_value(first_scope)
        assert stored.metadata.get("scope") == first_scope
