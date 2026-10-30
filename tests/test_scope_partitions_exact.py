"""Scope discovery gives every stored document the key the decoder gives it.

``scope_partitions`` groups the thoughts of a lifecycle status in one query. SQL decides a
row's key only for the default scope (a valid document whose ``scope`` is absent or
``null``) and for a name inside the scope grammar; every other row comes back with its
whole document and the id of a thought that holds it, and gets its key from the domain
decoder (``scope_key_of_json``). So a key is never built from a value SQLite extracted: a
number keeps its identity. A document that cannot become metadata is a damaged record:
where discovery decodes it in Python it raises ``CorruptRecordError`` naming the thought,
and where SQL certified it (a valid document whose scope is absent, ``null`` or a name) it
is listed under the partition its filter reader names, and the read of that partition
raises. Only an empty document, which hydrates as empty metadata, and a ``NaN`` scope, which
the decoder refuses and metadata accepts, keep the malformed key.

The first group compares discovery with the decoder over every shape a document can have,
in TEXT and BLOB storage and in UTF-8, UTF-16le and UTF-16be databases. The second group is
the damaged records SQLite reads and Python cannot decode: there the key is the one the
filter reader names, because that is the partition a read meets the row in.
"""

from __future__ import annotations

import json
import random
import sqlite3
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import CorruptRecordError, SqliteEngravaCore
from engrava.domain.enums import LifecycleStatus, Priority, ThoughtType
from engrava.domain.models.thought import ThoughtRecord
from engrava.domain.scope import (
    DEFAULT_SCOPE_KEY,
    MALFORMED_SCOPE_KEY,
    ScopeKey,
    is_scope_name,
    scope_key_of_json,
    scope_key_of_value,
)
from engrava.infrastructure.sqlite.json_depth import sqlite_json_max_depth
from engrava.infrastructure.sqlite.scope_partitions import (
    DEFAULT_ROW,
    DOCUMENT_ROW,
    NAME_ROW,
    metadata_transport,
    partition_order,
    scope_partition_query,
)

if TYPE_CHECKING:
    from pathlib import Path

_ENCODINGS = {"utf-8": "UTF-8", "utf-16-le": "UTF-16le", "utf-16-be": "UTF-16be"}
_DEPTH = sqlite_json_max_depth()


def _thought(thought_id: str) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence="note",
        content=f"content {thought_id}",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
    )


async def _open(path: Path, codec: str) -> tuple[aiosqlite.Connection, SqliteEngravaCore]:
    conn = await aiosqlite.connect(str(path))
    await conn.execute(f"PRAGMA encoding = '{_ENCODINGS[codec]}'")
    conn.row_factory = aiosqlite.Row
    store = SqliteEngravaCore(conn)
    await store.ensure_schema()
    return conn, store


async def _store_document(
    store: SqliteEngravaCore,
    thought_id: str,
    document: str,
    *,
    as_blob: bool,
    codec: str,
) -> None:
    """Create a thought, then store ``document`` as its ``metadata_json`` by raw SQL."""
    await store.create_thought(_thought(thought_id))
    value: str | bytes = document.encode(codec, errors="surrogatepass") if as_blob else document
    await store._db.execute(
        "UPDATE thought SET metadata_json = ? WHERE thought_id = ?", (value, thought_id)
    )
    await store._db.commit()


def _nested(depth: int) -> str:
    return "[" * depth + "]" * depth


# Every shape a document can have that Python can decode (or refuse as a whole).
_DECODABLE: dict[str, str] = {
    "empty": "{}",
    "null": '{"scope": null}',
    "name": '{"scope": "a"}',
    "name-with-neighbours": '{"x": 1, "scope": "team.ops:1", "y": [1, 2]}',
    "repeated": '{"scope": "a", "scope": "b"}',
    "repeated-null-first": '{"scope": null, "scope": "b"}',
    "escaped-nul-key": '{"scope\\u0000x": "a"}',
    "escaped-key": '{"sc\\u006fpe": "a"}',
    "object": '{"scope": {"x": [1, {"y": null}]}}',
    "object-repeated-inside": '{"scope": {"a": 1, "a": 2}}',
    "array": '{"scope": [1, 2]}',
    "true": '{"scope": true}',
    "false": '{"scope": false}',
    "one": '{"scope": 1}',
    "one-point-zero": '{"scope": 1.0}',
    "one-plus-an-ulp": '{"scope": 1.0000000000000002}',
    "minus": '{"scope": -3}',
    "zero": '{"scope": 0}',
    "negative-zero": '{"scope": -0.0}',
    "positive-zero": '{"scope": 0.0}',
    "int64-max": '{"scope": 9223372036854775807}',
    "past-int64": '{"scope": 9223372036854775808}',
    "past-int64-by-one": '{"scope": 9223372036854775809}',
    "exponent": '{"scope": 1e2}',
    "huge-exponent": '{"scope": 1e400}',
    "non-ascii": '{"scope": "caf\\u00e9"}',
    "empty-string": '{"scope": ""}',
    "uppercase": '{"scope": "Not A Scope"}',
    "single-uppercase": '{"scope": "A"}',
    "trailing-newline": '{"scope": "a\\n"}',
    "nul-inside-string": '{"scope": "a\\u0000b"}',
    "too-long": '{"scope": "' + "x" * 65 + '"}',
    "longest": '{"scope": "' + "x" * 64 + '"}',
    "array-document": "[1, 2]",
    "scalar-document": "7",
    "string-document": '"text"',
    "not-json": "{not json",
    "json5-unquoted-key": "{scope: 'a'}",
    "json5-single-quotes": "{\"scope\": 'a'}",
    "json5-trailing-comma": '{"scope": "a",}',
    "json5-comment": '{"scope": "a"} // note',
    "json5-hex": '{"scope": 0x10}',
    "nan": '{"scope": NaN}',
    "bom": '\ufeff{"scope": "a"}',
    "empty-document": "",
    "depth-at-the-limit": '{"scope": "a", "deep": ' + _nested(_DEPTH - 1) + "}",
    "depth-past-the-limit": '{"scope": "a", "deep": ' + _nested(_DEPTH) + "}",
}


#: Shapes whose document cannot become metadata: a read of the row raises ``CorruptRecordError``
#: (a list value, a document that is not an object, text that is not JSON, nesting too deep to
#: decode). The rest hydrate. ``test_the_readable_shapes_hydrate_and_the_others_do_not`` pins it.
_UNREADABLE = frozenset(
    {
        "name-with-neighbours",
        "object",
        "array",
        "array-document",
        "scalar-document",
        "string-document",
        "not-json",
        "json5-unquoted-key",
        "json5-single-quotes",
        "json5-trailing-comma",
        "json5-comment",
        "json5-hex",
        "bom",
        "depth-at-the-limit",
        "depth-past-the-limit",
    }
)
#: Of those, the ones SQLite certifies as TEXT (a valid document whose scope is absent, null or a
#: grammar name) and the partition the filter reader lists each under.
_CERTIFIED_UNREADABLE = {
    "name-with-neighbours": scope_key_of_value("team.ops:1"),
    "array-document": DEFAULT_SCOPE_KEY,
    "scalar-document": DEFAULT_SCOPE_KEY,
    "string-document": DEFAULT_SCOPE_KEY,
    "depth-at-the-limit": scope_key_of_value("a"),
}
_READABLE = {name: document for name, document in _DECODABLE.items() if name not in _UNREADABLE}


class TestTheShapesAreSorted:
    @pytest.mark.parametrize("name", list(_DECODABLE))
    async def test_the_readable_shapes_hydrate_and_the_others_do_not(
        self, name: str, tmp_path: Path
    ) -> None:
        conn, store = await _open(tmp_path / "shape.db", "utf-8")
        try:
            await _store_document(store, "t", _DECODABLE[name], as_blob=False, codec="utf-8")

            if name in _UNREADABLE:
                with pytest.raises(CorruptRecordError):
                    await store.get_thought("t")
            else:
                assert (await store.get_thought("t")) is not None
        finally:
            await conn.close()

    def test_a_certified_shape_is_unreadable(self) -> None:
        assert set(_CERTIFIED_UNREADABLE) <= _UNREADABLE


class TestDiscoveryEqualsTheDecoder:
    @pytest.mark.parametrize("name", list(_READABLE))
    async def test_a_text_document_in_a_utf8_database(self, name: str, tmp_path: Path) -> None:
        document = _READABLE[name]
        conn, store = await _open(tmp_path / "u8.db", "utf-8")
        try:
            await _store_document(store, "t", document, as_blob=False, codec="utf-8")

            assert await store.scope_partitions() == [scope_key_of_json(document, max_depth=_DEPTH)]
        finally:
            await conn.close()

    @pytest.mark.parametrize("codec", list(_ENCODINGS))
    @pytest.mark.parametrize("as_blob", [False, True], ids=["text", "blob"])
    async def test_every_shape_in_every_storage(
        self, codec: str, as_blob: bool, tmp_path: Path
    ) -> None:
        conn, store = await _open(tmp_path / "enc.db", codec)
        try:
            expected: set[ScopeKey] = set()
            for index, document in enumerate(_READABLE.values()):
                await _store_document(store, f"t-{index}", document, as_blob=as_blob, codec=codec)
                expected.add(scope_key_of_json(document, max_depth=_DEPTH))

            assert set(await store.scope_partitions()) == expected
        finally:
            await conn.close()

    @pytest.mark.parametrize("codec", list(_ENCODINGS))
    @pytest.mark.parametrize("name", sorted(_UNREADABLE))
    async def test_an_unreadable_text_document_is_listed_where_sql_certifies_it_else_it_raises(
        self, name: str, codec: str, tmp_path: Path
    ) -> None:
        conn, store = await _open(tmp_path / "text.db", codec)
        try:
            await _store_document(store, "t", _DECODABLE[name], as_blob=False, codec=codec)

            if name in _CERTIFIED_UNREADABLE:
                assert await store.scope_partitions() == [_CERTIFIED_UNREADABLE[name]]
            else:
                with pytest.raises(CorruptRecordError) as caught:
                    await store.scope_partitions()
                assert (caught.value.record_kind, caught.value.record_id) == ("thought", "t")
                assert caught.value.columns == ("metadata_json",)
        finally:
            await conn.close()

    @pytest.mark.parametrize("codec", list(_ENCODINGS))
    @pytest.mark.parametrize("name", sorted(_UNREADABLE))
    async def test_an_unreadable_blob_document_always_raises(
        self, name: str, codec: str, tmp_path: Path
    ) -> None:
        """A BLOB is never decided in SQL, so even a shape SQL certifies as TEXT is refused."""
        conn, store = await _open(tmp_path / "blob.db", codec)
        try:
            await _store_document(store, "t", _DECODABLE[name], as_blob=True, codec=codec)

            with pytest.raises(CorruptRecordError) as caught:
                await store.scope_partitions()

            assert (caught.value.record_kind, caught.value.record_id) == ("thought", "t")
            assert caught.value.columns == ("metadata_json",)
        finally:
            await conn.close()

    async def test_numbers_that_sqlite_renders_alike_stay_apart(self, tmp_path: Path) -> None:
        conn, store = await _open(tmp_path / "num.db", "utf-8")
        try:
            documents = [
                '{"scope": 1.0}',
                '{"scope": 1.0000000000000002}',
                '{"scope": 0.0}',
                '{"scope": -0.0}',
                '{"scope": 9223372036854775807}',
                '{"scope": 9223372036854775808}',
                '{"scope": true}',
                '{"scope": 1}',
            ]
            for index, document in enumerate(documents):
                await _store_document(store, f"t-{index}", document, as_blob=False, codec="utf-8")

            keys = await store.scope_partitions()

            assert len(keys) == len(documents)
            assert scope_key_of_value(1.0000000000000002) in keys
            assert scope_key_of_value(-0.0) in keys
            assert scope_key_of_value(9223372036854775808) in keys
            assert MALFORMED_SCOPE_KEY not in keys
        finally:
            await conn.close()


# Documents SQLite reads and Python cannot decode: damaged records.
_DAMAGED_NUL_TAIL = '{"scope": "a"}\x00junk'
_DAMAGED_NULL_TAIL = '{"scope": null}\x00junk'
_DAMAGED_DIGITS = '{"scope": "a", "n": ' + "9" * 5000 + "}"
_DAMAGED_DIGITS_NO_SCOPE = '{"n": ' + "9" * 5000 + "}"
_DAMAGED_OFF_GRAMMAR = '{"scope": "Not A Scope"}\x00junk'
_DAMAGED_NUMBER = '{"scope": 1.5}\x00junk'


async def _reader_key(store: SqliteEngravaCore) -> ScopeKey | None:
    """The key whose selector (the filter reader) selects the one stored row, if any."""
    for key in (DEFAULT_SCOPE_KEY, scope_key_of_value("a")):
        selector = key.selector()
        assert selector is not None
        if await store.count_thoughts(filters=selector) == 1:
            return key
    return None


class TestADamagedRecordIsReportedWhereAReadMeetsIt:
    @pytest.mark.parametrize("codec", list(_ENCODINGS))
    @pytest.mark.parametrize("as_blob", [False, True], ids=["text", "blob"])
    @pytest.mark.parametrize(
        ("document", "reads_as"),
        [
            (_DAMAGED_NUL_TAIL, "a"),
            (_DAMAGED_NULL_TAIL, None),
            (_DAMAGED_DIGITS, "a"),
            (_DAMAGED_DIGITS_NO_SCOPE, None),
        ],
        ids=["nul-after-a-name", "nul-after-null", "digits-beside-a-name", "digits-no-scope"],
    )
    async def test_the_key_is_the_one_the_filter_reader_names(
        self,
        codec: str,
        as_blob: bool,
        document: str,
        reads_as: str | None,
        tmp_path: Path,
    ) -> None:
        conn, store = await _open(tmp_path / "damaged.db", codec)
        try:
            await _store_document(store, "t", document, as_blob=as_blob, codec=codec)
            reader = await _reader_key(store)

            if as_blob or reader is None:
                # A BLOB is never decided in SQL, and a document SQLite does not read
                # either has no partition: the decoder refuses it.
                with pytest.raises(CorruptRecordError) as caught:
                    await store.scope_partitions()
                assert (caught.value.record_kind, caught.value.record_id) == ("thought", "t")
            else:
                keys = await store.scope_partitions()
                assert keys == [reader]
                assert reader == (
                    DEFAULT_SCOPE_KEY if reads_as is None else scope_key_of_value(reads_as)
                )
                selector = keys[0].selector()
                assert selector is not None
                assert await store.count_thoughts(filters=selector) == 1
        finally:
            await conn.close()

    @pytest.mark.parametrize("codec", list(_ENCODINGS))
    async def test_a_text_damaged_document_is_read_by_sqlite_in_every_encoding(
        self, codec: str, tmp_path: Path
    ) -> None:
        """Guard for the tests above: at least the TEXT form is a document SQLite reads."""
        conn, store = await _open(tmp_path / "read.db", codec)
        try:
            await _store_document(store, "t", _DAMAGED_NUL_TAIL, as_blob=False, codec=codec)

            assert await _reader_key(store) == scope_key_of_value("a")
            assert await store.scope_partitions() == [scope_key_of_value("a")]
        finally:
            await conn.close()

    async def test_invalid_utf8_text_is_read_by_the_filter_reader(self, tmp_path: Path) -> None:
        conn, store = await _open(tmp_path / "bytes.db", "utf-8")
        try:
            await store.create_thought(_thought("t"))
            await store._db.execute(
                "UPDATE thought SET metadata_json = CAST(? AS TEXT) WHERE thought_id = 't'",
                (b'{"scope": "a", "note": "\xff\xfe"}',),
            )
            await store._db.commit()
            reader = await _reader_key(store)

            if reader is None:
                with pytest.raises(CorruptRecordError):
                    await store.scope_partitions()
            else:
                assert await store.scope_partitions() == [reader]
        finally:
            await conn.close()

    @pytest.mark.parametrize(
        "document", [_DAMAGED_OFF_GRAMMAR, _DAMAGED_NUMBER], ids=["off-grammar", "number"]
    )
    async def test_a_damaged_document_with_a_scope_sql_does_not_certify_raises(
        self, document: str, tmp_path: Path
    ) -> None:
        """Only a default or a grammar name is decided in SQL; the decoder refuses the rest."""
        conn, store = await _open(tmp_path / "other.db", "utf-8")
        try:
            await _store_document(store, "t", document, as_blob=False, codec="utf-8")

            with pytest.raises(CorruptRecordError) as caught:
                await store.scope_partitions()

            assert (caught.value.record_kind, caught.value.record_id) == ("thought", "t")
        finally:
            await conn.close()


def _grouped(
    documents: list[object], *, utf8: bool = True
) -> list[tuple[int, object, object, object]]:
    """Run the discovery query over a bare table, as SQLite itself would.

    The thoughts are ``t-00000``, ``t-00001`` and so on, in the order of ``documents``.
    """
    connection = sqlite3.connect(":memory:")
    try:
        connection.execute("CREATE TABLE thought (thought_id, metadata_json, lifecycle_status)")
        connection.executemany(
            "INSERT INTO thought VALUES (?, ?, 'ACTIVE')",
            [(f"t-{index:05d}", document) for index, document in enumerate(documents)],
        )
        sql, params = scope_partition_query(utf8=utf8)
        return [tuple(row) for row in connection.execute(sql, [*params, "ACTIVE"])]
    finally:
        connection.close()


def _kind_of(document: str) -> int:
    [(kind, _name, _document, _thought_id)] = _grouped([document])
    return int(kind)


class TestTheQueryCertifiesExactlyTheGrammar:
    _CANDIDATES = (
        *["a", "0", "z9", "a-b", "a_b", "a.b", "a:b", "a-", "0abc_-.:", "x" * 64, "1", "01"],
        *["", "A", "a b", "a\n", "a\r", "a\t", "-a", "_a", ".a", ":a", "x" * 65, "caf\u00e9"],
        *["a\u0000b", "\u0000", "ab\u0000", "a/b", "a+b", "\u00e0", "a\u0301", " a", "a "],
        *["\uff41", "a\u200b", "9" * 64, "9" * 65],
    )

    @pytest.mark.parametrize("candidate", _CANDIDATES)
    def test_a_string_is_a_name_row_exactly_when_it_matches_the_grammar(
        self, candidate: str
    ) -> None:
        kind = _kind_of(json.dumps({"scope": candidate}))

        assert (kind == NAME_ROW) == is_scope_name(candidate)

    def test_random_strings_agree_with_the_grammar(self) -> None:
        generator = random.Random(407)  # noqa: S311
        alphabet = "abcxyz0189_.:-ABZ \n\u00e9\u0000/"
        documents = []
        values = []
        for _ in range(600):
            value = "".join(generator.choice(alphabet) for _ in range(generator.randint(0, 70)))
            values.append(value)
            documents.append(json.dumps({"scope": value}))
        names = {
            bytes(name).decode()
            for kind, name, _document, _thought_id in _grouped(documents)
            if kind == NAME_ROW
        }

        assert names == {value for value in values if is_scope_name(value)}

    def test_the_row_kinds(self) -> None:
        assert _kind_of("{}") == DEFAULT_ROW
        assert _kind_of('{"scope": null}') == DEFAULT_ROW
        assert _kind_of("[1]") == DEFAULT_ROW
        assert _kind_of('{"scope": "a"}') == NAME_ROW
        for other in ('{"scope": 1}', '{"scope": true}', '{"scope": {"a": 1}}', "{not json"):
            assert _kind_of(other) == DOCUMENT_ROW

    def test_a_default_or_name_row_carries_no_document_and_the_rest_do(self) -> None:
        rows = _grouped(['{"x": 1}', '{"scope": "a"}', '{"scope": 7}'])

        by_kind = {kind: (name, document, thought) for kind, name, document, thought in rows}
        assert by_kind[DEFAULT_ROW] == (None, None, None)
        assert by_kind[NAME_ROW] == (b"a", None, None)
        assert by_kind[DOCUMENT_ROW] == (None, b'{"scope": 7}', "t-00002")

    def test_equal_documents_are_one_row_that_names_the_smallest_id(self) -> None:
        rows = _grouped(['{"scope": 7}'] * 50)

        assert len(rows) == 1
        assert rows[0][3] == "t-00000"

    def test_a_document_row_names_the_smallest_id_among_the_thoughts_that_hold_it(self) -> None:
        rows = _grouped(["{not json", '{"scope": 7}', "{not json", '{"scope": 7}'])

        assert sorted(row[3] for row in rows) == ["t-00000", "t-00001"]

    def test_a_utf16_database_selects_the_document_as_it_is(self) -> None:
        assert metadata_transport("m", utf8=True) == "CAST(m AS BLOB)"
        assert metadata_transport("m", utf8=False) == "m"
        rows = _grouped(['{"scope": 7}'], utf8=False)
        assert rows == [(DOCUMENT_ROW, None, '{"scope": 7}', "t-00000")]


class TestTheQueryRoutesByStorage:
    """A document that is not stored as text is never decided in SQL."""

    @pytest.mark.parametrize(
        "document",
        [b"{}", b'{"scope": null}', b'{"scope": "a"}', b'{"scope": 7}', b"[1]", b""],
        ids=["empty", "null", "name", "number", "array", "empty-blob"],
    )
    def test_a_blob_document_always_reaches_the_python_path(self, document: bytes) -> None:
        [(kind, name, carried, _thought_id)] = _grouped([document])

        assert kind == DOCUMENT_ROW
        assert name is None
        assert carried == document

    def test_a_null_document_reaches_the_python_path_with_nothing_to_decode(self) -> None:
        assert _grouped([None]) == [(DOCUMENT_ROW, None, None, "t-00000")]

    def test_the_same_text_stored_as_text_is_decided_in_sql(self) -> None:
        assert _kind_of('{"scope": "a"}') == NAME_ROW
        assert _kind_of("{}") == DEFAULT_ROW

    def test_a_utf16_database_routes_a_blob_to_the_python_path_too(self) -> None:
        document = '{"scope": "a"}'.encode("utf-16-le")

        assert _grouped([document], utf8=False) == [(DOCUMENT_ROW, None, document, "t-00000")]

    async def test_a_store_decodes_a_blob_document_with_the_domain_decoder(
        self, tmp_path: Path
    ) -> None:
        conn, store = await _open(tmp_path / "blob.db", "utf-8")
        try:
            await _store_document(
                store, "t", '{"scope": 1.0000000000000002}', as_blob=True, codec="utf-8"
            )

            assert await store.scope_partitions() == [scope_key_of_value(1.0000000000000002)]
        finally:
            await conn.close()


class TestTheScopeIsReadOnceForEachRow:
    """SQLite must not flatten the projection and copy the scope reader into every use.

    Flattened, the reader ran 19 times per row and discovery on 100 000 documents with a
    named scope and a 1 500-byte sibling took 1.7 s; read once it takes about 0.5 s.
    """

    @staticmethod
    def _explain() -> str:
        connection = sqlite3.connect(":memory:")
        try:
            connection.execute("CREATE TABLE thought (thought_id, metadata_json, lifecycle_status)")
            sql, params = scope_partition_query(utf8=True)
            rows = connection.execute("EXPLAIN " + sql, [*params, "ACTIVE"]).fetchall()
        finally:
            connection.close()
        return "\n".join(" ".join(str(cell) for cell in row) for row in rows)

    def test_the_plan_holds_one_path_read_and_two_validity_checks(self) -> None:
        plan = self._explain()

        assert plan.count("json_extract") == 1
        assert plan.count("json_valid") == 2

    def test_a_row_costs_one_read_whatever_its_scope(self) -> None:
        reads: list[str] = []

        def counting_extract(document: str, path: str) -> object:
            reads.append(path)
            return json.loads(document).get(path.removeprefix("$."))

        connection = sqlite3.connect(":memory:")
        try:
            connection.execute("CREATE TABLE thought (thought_id, metadata_json, lifecycle_status)")
            connection.create_function("json_extract", 2, counting_extract)
            documents = [json.dumps({"scope": "a", "n": index}) for index in range(40)]
            documents += [json.dumps({"scope": 7, "n": index}) for index in range(40)]
            documents += [json.dumps({"n": index}) for index in range(40)]
            connection.executemany(
                "INSERT INTO thought VALUES (?, ?, 'ACTIVE')",
                [(f"t-{index:05d}", doc) for index, doc in enumerate(documents)],
            )
            sql, params = scope_partition_query(utf8=True)

            connection.execute(sql, [*params, "ACTIVE"]).fetchall()
        finally:
            connection.close()

        assert len(reads) == len(documents)


class TestPartitionOrder:
    def test_the_default_then_names_then_legacy_keys_then_the_malformed_key(self) -> None:
        keys = [
            MALFORMED_SCOPE_KEY,
            scope_key_of_value("b"),
            scope_key_of_value(True),
            scope_key_of_value("a"),
            scope_key_of_value({"x": 1}),
            DEFAULT_SCOPE_KEY,
            scope_key_of_value("Not A Scope"),
        ]

        ordered = sorted(keys, key=partition_order)

        assert ordered[:3] == [DEFAULT_SCOPE_KEY, scope_key_of_value("a"), scope_key_of_value("b")]
        assert ordered[-1] is MALFORMED_SCOPE_KEY
        assert {key.json_type.value for key in ordered[3:-1]} == {"boolean", "object", "string"}
