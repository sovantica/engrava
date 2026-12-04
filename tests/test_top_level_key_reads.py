"""Every SQL read of a top-level metadata key agrees with the decoded record.

``compile_path_read`` is the one place a one-key path (``$.k``) is read in SQL: by a
``FieldPredicate``, by the ``$.visibility`` and ``$.owner`` of a ``VisibilityQueryFilter``
and by the collapse-key projection. SQLite's own path lookup reads a key that merely starts
with ``k`` and goes on with an escaped NUL as the key ``k``; the decoded record does not.
The reader is therefore guarded: a document without the escape is read with ``json_extract``,
a document with it key by key. A repeated key (only hand-written SQL stores one) counts once,
first value, as in the decoded record. A path with more than one segment, or an index, keeps
``json_extract``.

Only a TEXT value takes the cheap path. A build compiled with ``LIKE_DOESNT_MATCH_BLOBS`` never
lets ``GLOB`` match a BLOB, so the test for the escape cannot see it there: a BLOB is read key by
key. ``glob_blind_to_blobs`` makes any build behave that way, so the BLOB cases below do not
depend on how the interpreter's SQLite was compiled.
"""

from __future__ import annotations

import fnmatch
import json
import sqlite3
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import (
    CoreThoughtRecord,
    FieldOp,
    FieldPredicate,
    LifecycleStatus,
    MetadataFilter,
    Priority,
    SqliteEngravaCore,
    ThoughtType,
    VisibilityQueryFilter,
)
from engrava.domain.models.filters import compile_path_read
from engrava.domain.scope import first_pair_wins

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

_KEYS = ["scope", "visibility", "owner", "doc"]


def _docs(key: str) -> list[str]:
    """Documents that stress the reading of ``key``: NUL-bearing keys, repeats, odd tops."""
    nul = json.dumps({key + "\x00": "x", key: "real"})
    return [
        json.dumps({key: "value", "other": 1}),
        nul,
        json.dumps({key + "\x00": "x"}),
        json.dumps({key + "\x00y": "x", key: "real"}),
        json.dumps({"\x00" + key: "x", key: "real"}),
        json.dumps({key: "real", key + "\x00": "x"}),
        f'{{"{key}": "first", "{key}": "second"}}',
        f'{{"{key}": "first", "{key}\\u0000": "x", "{key}": "second"}}',
        f'{{"{key}\\u0000": "x", "{key}": "first", "{key}": "second"}}',
        json.dumps({key: "a\x00b"}),
        json.dumps({key: "caf\u00e9 \U0001f600"}),
        json.dumps({"n": {key + "\x00": 1}, key: "real"}),
        json.dumps({key: 1}),
        json.dumps({key: 1.5}),
        json.dumps({key: True}),
        json.dumps({key: False}),
        json.dumps({key: None}),
        json.dumps({"other": 1}),
        "{}",
        "[]",
        "7",
        '"s"',
        "null",
    ]


def glob_blind_to_blobs(pattern: str, value: object) -> int | None:
    """Evaluate ``value GLOB pattern`` as a build with ``LIKE_DOESNT_MATCH_BLOBS`` does.

    SQLite runs ``X GLOB Y`` as a call of ``glob(Y, X)`` and lets a connection replace that
    function. A build with the option never matches a BLOB (so ``NOT GLOB`` is true for one);
    a NULL gives NULL, and text is matched as usual. The only pattern the readers use has no
    wildcard but ``*``.
    """
    if value is None:
        return None
    if isinstance(value, bytes):
        return 0
    return int(fnmatch.fnmatchcase(str(value), pattern))


def _python_value(document: str, key: str) -> object:
    decoded = json.loads(document, object_pairs_hook=first_pair_wins)
    if not isinstance(decoded, dict):
        return None
    value = decoded.get(key)
    if isinstance(value, bool):
        return int(value)
    return value


def _read_all(connection: sqlite3.Connection, key: str, *, as_blob: bool) -> list[object]:
    sql, params = compile_path_read("m", f"$.{key}")
    out: list[object] = []
    for document in _docs(key):
        connection.execute("DELETE FROM t")
        value: object = sqlite3.Binary(document.encode()) if as_blob else document
        connection.execute("INSERT INTO t VALUES (?)", (value,))
        row = connection.execute(
            f"SELECT CASE WHEN json_valid(m) THEN {sql} ELSE NULL END FROM t",  # noqa: S608
            params,
        ).fetchone()
        out.append(row[0])
    return out


class TestTheReaderAgreesWithTheDecodedRecord:
    @pytest.mark.parametrize("key", _KEYS)
    @pytest.mark.parametrize("encoding", ["UTF-8", "UTF-16le", "UTF-16be"])
    def test_a_text_payload_reads_the_value_the_record_carries(
        self, key: str, encoding: str
    ) -> None:
        connection = sqlite3.connect(":memory:")
        connection.execute(f"PRAGMA encoding = '{encoding}'")
        connection.execute("CREATE TABLE t (m TEXT)")

        read = _read_all(connection, key, as_blob=False)

        expected = [_python_value(document, key) for document in _docs(key)]
        assert read == expected

    @pytest.mark.parametrize("key", _KEYS)
    @pytest.mark.parametrize("build", ["native", "blind-to-blobs"])
    def test_a_blob_payload_reads_the_value_the_record_carries(self, key: str, build: str) -> None:
        """A value stored as a BLOB is JSON text in a UTF-8 database."""
        connection = sqlite3.connect(":memory:")
        connection.execute("CREATE TABLE t (m)")
        if build == "blind-to-blobs":
            connection.create_function("glob", 2, glob_blind_to_blobs, deterministic=True)

        read = _read_all(connection, key, as_blob=True)

        expected = [_python_value(document, key) for document in _docs(key)]
        assert read == expected

    @pytest.mark.parametrize("encoding", ["UTF-16le", "UTF-16be"])
    @pytest.mark.parametrize("key", ["scope"])
    def test_utf8_bytes_in_a_utf16_database_are_not_json_at_all(
        self, key: str, encoding: str
    ) -> None:
        """SQLite reads a BLOB as text in the database encoding: UTF-8 bytes are not JSON there.

        A payload held in the database's own encoding is the case that is JSON (see the store
        tests); these bytes are not, so no reader consults them.
        """
        connection = sqlite3.connect(":memory:")
        connection.execute(f"PRAGMA encoding = '{encoding}'")
        connection.execute("CREATE TABLE t (m)")
        valid = []
        for document in _docs(key):
            connection.execute("DELETE FROM t")
            connection.execute("INSERT INTO t VALUES (?)", (sqlite3.Binary(document.encode()),))
            valid.append(connection.execute("SELECT json_valid(m) FROM t").fetchone()[0])

        read = _read_all(connection, key, as_blob=True)

        assert set(valid) == {0}
        assert set(read) == {None}

    def test_the_guard_takes_the_fast_path_when_the_escape_is_absent(self) -> None:
        sql, params = compile_path_read("m", "$.k")

        assert "typeof(m) = 'text' AND m NOT GLOB" in sql
        assert sql.index("json_extract") < sql.index("json_each")
        assert params == ["$.k", "k"]

    @pytest.mark.parametrize("path", ["$", "$.a.b", "$.tags[0]", "$[3]"])
    def test_a_path_with_more_than_one_segment_keeps_json_extract(self, path: str) -> None:
        assert compile_path_read("m", path) == ("json_extract(m, ?)", [path])


class _Store:
    """A store over an in-memory database, with the thoughts the tests below need."""

    def __init__(self, store: SqliteEngravaCore) -> None:
        self.store = store

    async def add(self, thought_id: str, essence: str, metadata: dict[str, object]) -> None:
        await self.store.create_thought(
            CoreThoughtRecord(
                thought_id=thought_id,
                thought_type=ThoughtType.NOTE,
                essence=essence,
                content=essence,
                priority=Priority.P3,
                lifecycle_status=LifecycleStatus.ACTIVE,
                created_cycle=0,
                updated_cycle=0,
                source="test-suite",
                metadata=metadata,  # type: ignore[arg-type]
            )
        )

    async def keep_as_blobs(self) -> None:
        """Turn every stored ``metadata_json`` into a BLOB, as hand-written SQL can leave it."""
        await self.store._db.execute(
            "UPDATE thought SET metadata_json = CAST(metadata_json AS BLOB)"
        )
        await self.store._db.commit()
        cursor = await self.store._db.execute("SELECT DISTINCT typeof(metadata_json) FROM thought")
        assert [row[0] for row in await cursor.fetchall()] == ["blob"]


@pytest.fixture
async def stored() -> AsyncIterator[_Store]:
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    store = SqliteEngravaCore(conn)
    await store.ensure_schema()
    yield _Store(store)
    await conn.close()


@pytest.fixture(params=["native", "blind-to-blobs"])
async def blob_stored(request: pytest.FixtureRequest) -> AsyncIterator[_Store]:
    """A store over this interpreter's SQLite, or over one whose ``GLOB`` cannot match a BLOB."""
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    store = SqliteEngravaCore(conn)
    await store.ensure_schema()
    if request.param == "blind-to-blobs":
        await conn.create_function("glob", 2, glob_blind_to_blobs, deterministic=True)
    yield _Store(store)
    await conn.close()


def _ids(result: object) -> list[str]:
    return [thought_id for thought_id, _ in result.results]  # type: ignore[attr-defined]


class TestTheVisibilityFilter:
    async def test_a_nul_keyed_visibility_does_not_admit_a_private_row(
        self, stored: _Store
    ) -> None:
        await stored.add("p", "kiwi", {"visibility\x00": "public", "visibility": "private"})
        await stored.add("q", "kiwi", {"visibility": "public"})

        public = await stored.store.search_hybrid(
            "kiwi", visibility=VisibilityQueryFilter({"public"})
        )
        private = await stored.store.search_hybrid(
            "kiwi", visibility=VisibilityQueryFilter({"private"})
        )

        assert _ids(public) == ["q"]
        assert _ids(private) == ["p"]

    async def test_a_nul_keyed_visibility_alone_means_no_visibility(self, stored: _Store) -> None:
        await stored.add("n", "lime", {"visibility\x00": "public"})

        public = await stored.store.search_hybrid(
            "lime", visibility=VisibilityQueryFilter({"public"})
        )

        assert _ids(public) == []

    async def test_a_nul_keyed_owner_is_not_the_owner(self, stored: _Store) -> None:
        await stored.add("mine", "plum", {"owner\x00": "alice", "owner": "bob"})
        await stored.add("hers", "plum", {"owner": "alice"})

        alice = await stored.store.search_hybrid(
            "plum", visibility=VisibilityQueryFilter(frozenset(), owner="alice")
        )
        bob = await stored.store.search_hybrid(
            "plum", visibility=VisibilityQueryFilter(frozenset(), owner="bob")
        )

        assert _ids(alice) == ["hers"]
        assert _ids(bob) == ["mine"]

    async def test_public_or_mine_reads_both_keys_exactly(self, stored: _Store) -> None:
        await stored.add(
            "row", "fig", {"visibility\x00": "public", "visibility": "private", "owner": "bob"}
        )

        as_alice = await stored.store.search_hybrid(
            "fig", visibility=VisibilityQueryFilter({"public"}, owner="alice")
        )
        as_bob = await stored.store.search_hybrid(
            "fig", visibility=VisibilityQueryFilter({"public"}, owner="bob")
        )

        assert _ids(as_alice) == []
        assert _ids(as_bob) == ["row"]


class TestTheCollapseKeyProjection:
    async def test_the_unit_key_is_the_decoded_value(self, stored: _Store) -> None:
        await stored.add("a", "nut", {"doc\x00": "x", "doc": "same"})
        await stored.add("b", "nut", {"doc": "same"})
        await stored.add("c", "nut", {"doc\x00": "x"})
        await stored.add("d", "nut", {"doc": "other", "doc\x00": "x"})

        keys = await stored.store._retrieval._fetch_collapse_unit_keys(
            thought_ids=["a", "b", "c", "d"], paths=("$.doc",)
        )

        assert keys == {"a": ("same",), "b": ("same",), "c": None, "d": ("other",)}

    async def test_a_composite_key_reads_each_part_exactly(self, stored: _Store) -> None:
        await stored.add("a", "oak", {"doc\x00": "x", "doc": "d", "turn\x00": 1, "turn": 2})

        keys = await stored.store._retrieval._fetch_collapse_unit_keys(
            thought_ids=["a"], paths=("$.doc", "$.turn")
        )

        assert keys == {"a": ("d", 2)}

    async def test_a_nested_path_keeps_json_extract(self, stored: _Store) -> None:
        await stored.add("a", "elm", {"n": {"k": "v"}})

        keys = await stored.store._retrieval._fetch_collapse_unit_keys(
            thought_ids=["a"], paths=("$.n.k",)
        )

        assert keys == {"a": ("v",)}

    async def test_collapse_groups_by_the_decoded_unit(self, stored: _Store) -> None:
        """Two rows of one decoded unit collapse to one; a key-less row keeps its own."""
        await stored.add("a", "fir tree", {"doc\x00": "x", "doc": "same"})
        await stored.add("b", "fir tree", {"doc": "same"})
        await stored.add("c", "fir tree", {"doc\x00": "x"})

        result = await stored.store.search_hybrid("fir", top_k=10, collapse_key="$.doc")

        returned = set(_ids(result))
        assert "c" in returned
        assert len(returned & {"a", "b"}) == 1

    async def test_a_scope_filter_and_the_collapse_key_agree_on_one_row(
        self, stored: _Store
    ) -> None:
        await stored.add("a", "ash", {"scope\x00": "x", "scope": "s1"})
        flt = MetadataFilter([FieldPredicate("$.scope", FieldOp.EQ, "s1")])

        listed = await stored.store.list_thoughts(filters=flt)
        keys = await stored.store._retrieval._fetch_collapse_unit_keys(
            thought_ids=["a"], paths=("$.scope",)
        )

        assert [t.thought_id for t in listed] == ["a"]
        assert keys == {"a": ("s1",)}


class TestEveryReaderOverABlobPayload:
    """A BLOB holding the escaped-NUL key before the real one is read as the record decodes it."""

    async def test_a_field_predicate_reads_the_decoded_scope(self, blob_stored: _Store) -> None:
        await blob_stored.add("p", "kiwi", {"scope\x00": "a", "scope": "b"})
        await blob_stored.keep_as_blobs()
        record = await blob_stored.store.get_thought("p")
        assert record is not None
        decoded = record.metadata["scope"]
        assert decoded == "b"

        own = MetadataFilter([FieldPredicate("$.scope", FieldOp.EQ, decoded)])
        misread = MetadataFilter([FieldPredicate("$.scope", FieldOp.EQ, "a")])

        assert [t.thought_id for t in await blob_stored.store.list_thoughts(filters=own)] == ["p"]
        assert await blob_stored.store.list_thoughts(filters=misread) == []
        assert await blob_stored.store.count_thoughts(filters=own) == 1
        assert await blob_stored.store.count_thoughts(filters=misread) == 0

    async def test_the_visibility_filter_reads_the_decoded_visibility(
        self, blob_stored: _Store
    ) -> None:
        await blob_stored.add("p", "kiwi", {"visibility\x00": "public", "visibility": "private"})
        await blob_stored.add("q", "kiwi", {"visibility": "public"})
        await blob_stored.keep_as_blobs()

        public = await blob_stored.store.search_hybrid(
            "kiwi", visibility=VisibilityQueryFilter({"public"})
        )
        private = await blob_stored.store.search_hybrid(
            "kiwi", visibility=VisibilityQueryFilter({"private"})
        )

        assert _ids(public) == ["q"]
        assert _ids(private) == ["p"]

    async def test_the_visibility_filter_reads_the_decoded_owner(self, blob_stored: _Store) -> None:
        await blob_stored.add("mine", "plum", {"owner\x00": "alice", "owner": "bob"})
        await blob_stored.add("hers", "plum", {"owner": "alice"})
        await blob_stored.keep_as_blobs()

        alice = await blob_stored.store.search_hybrid(
            "plum", visibility=VisibilityQueryFilter(frozenset(), owner="alice")
        )
        bob = await blob_stored.store.search_hybrid(
            "plum", visibility=VisibilityQueryFilter(frozenset(), owner="bob")
        )

        assert _ids(alice) == ["hers"]
        assert _ids(bob) == ["mine"]

    async def test_the_collapse_key_is_the_decoded_value(self, blob_stored: _Store) -> None:
        await blob_stored.add("a", "nut", {"doc\x00": "x", "doc": "same"})
        await blob_stored.add("b", "nut", {"doc": "same"})
        await blob_stored.add("c", "nut", {"doc\x00": "x"})
        await blob_stored.add("d", "nut", {"doc": "other", "doc\x00": "x"})
        await blob_stored.keep_as_blobs()

        keys = await blob_stored.store._retrieval._fetch_collapse_unit_keys(
            thought_ids=["a", "b", "c", "d"], paths=("$.doc",)
        )
        result = await blob_stored.store.search_hybrid("nut", top_k=10, collapse_key="$.doc")

        assert keys == {"a": ("same",), "b": ("same",), "c": None, "d": ("other",)}
        returned = set(_ids(result))
        assert "c" in returned
        assert len(returned & {"a", "b"}) == 1
