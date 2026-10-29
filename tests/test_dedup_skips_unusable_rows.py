"""The by-hash lookup skips a row that cannot become a record, and reaches a usable one.

Hand-written SQL can leave a row that SQLite accepts (valid JSON, the right scope) but
that no ``ThoughtRecord`` can hold: metadata with an array in it, nested or at the top
(``[]``, ``null``), a repeated key whose first value is an array, or provenance that is not
a provenance object. Such a row must neither abort a deduplicating write nor hide a usable
match behind it: the lookup takes the first candidate that hydrates, and a miss (so the
write inserts) when none does. Any other failure still propagates.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import aiosqlite
import pytest
from pydantic import TypeAdapter, ValidationError

from engrava import (
    CoreThoughtRecord,
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    ThoughtType,
)
from engrava.domain.scope import MALFORMED_SCOPE_KEY, scope_key_of_json
from engrava.infrastructure.sqlite import engrava_core
from engrava.infrastructure.sqlite.engrava_core import _compute_content_hash

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from engrava.domain.models.thought import MetadataValue, ThoughtRecord

_SAME = "Identical content for a dedup lookup."


def _hash() -> str:
    return _compute_content_hash(_SAME)


@pytest.fixture
async def db() -> AsyncIterator[aiosqlite.Connection]:
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA foreign_keys = ON")
    boot = SqliteEngravaCore(conn)
    await boot.ensure_schema()
    yield conn
    await conn.close()


@pytest.fixture
async def store(db: aiosqlite.Connection) -> SqliteEngravaCore:
    s = SqliteEngravaCore(db)
    await s._probe_fts()
    return s


def _thought(thought_id: str, *, scope: str | None, essence: str = "essence") -> CoreThoughtRecord:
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
        metadata={} if scope is None else {"scope": scope},
    )


#: A stored payload: JSON text, or raw bytes stored as a BLOB or (with ``"text"``) as TEXT.
_Raw = str | tuple[str, bytes]


class _Unusable:
    """One way to leave a row that SQLite accepts and no record can hold."""

    def __init__(
        self,
        name: str,
        *,
        scope: str | None,
        metadata: _Raw | None = None,
        provenance: _Raw | None,
    ) -> None:
        self.name = name
        self.scope = scope
        self.metadata = metadata
        self.provenance = provenance

    def __repr__(self) -> str:
        return self.name


_UNUSABLE = [
    _Unusable(
        "default-nested-first-array",
        scope=None,
        provenance=None,
        metadata='{"n": {"x": [], "x": 1}}',
    ),
    _Unusable("default-top-level-array", scope=None, provenance=None, metadata="[]"),
    _Unusable("default-top-level-null", scope=None, provenance=None, metadata="null"),
    _Unusable("default-top-level-number", scope=None, provenance=None, metadata="7"),
    _Unusable("default-nested-array", scope=None, provenance=None, metadata='{"n": {"x": [1, 2]}}'),
    _Unusable("default-array-value", scope=None, provenance=None, metadata='{"n": [1]}'),
    _Unusable("default-bad-provenance", scope=None, metadata=None, provenance="[]"),
    _Unusable(
        "default-bad-provenance-field", scope=None, metadata=None, provenance='{"actor_id": []}'
    ),
    _Unusable(
        "named-nested-first-array",
        scope="a",
        provenance=None,
        metadata='{"scope": "a", "n": {"x": [], "x": 1}}',
    ),
    _Unusable(
        "named-nested-array",
        scope="a",
        provenance=None,
        metadata='{"scope": "a", "n": {"x": [1, 2]}}',
    ),
    _Unusable("named-array-value", scope="a", provenance=None, metadata='{"scope": "a", "n": [1]}'),
    _Unusable(
        "named-repeated-scope-array-first",
        scope="a",
        provenance=None,
        metadata='{"scope": "a", "scope": "a", "n": [1]}',
    ),
    _Unusable("named-bad-provenance", scope="a", metadata=None, provenance="[]"),
    _Unusable(
        "named-bad-provenance-field", scope="a", metadata=None, provenance='{"actor_id": []}'
    ),
]


def _deep(depth: int) -> str:
    return '{"a":' * depth + "1" + "}" * depth


for _label, _scope, _head in (
    ("default", None, "{"),
    ("named", "a", '{"scope": "a", '),
):
    _UNUSABLE += [
        _Unusable(
            f"{_label}-5000-digit-int",
            scope=_scope,
            provenance=None,
            metadata=_head + '"n": ' + "9" * 5000 + "}",
        ),
        _Unusable(
            f"{_label}-4301-digit-int",
            scope=_scope,
            provenance=None,
            metadata=_head + '"n": ' + "9" * 4301 + "}",
        ),
        _Unusable(
            f"{_label}-deep-nesting",
            scope=_scope,
            provenance=None,
            metadata=_head + '"n": ' + _deep(300) + "}",
        ),
        _Unusable(
            f"{_label}-invalid-utf8-text",
            scope=_scope,
            provenance=None,
            metadata=("text", (_head + '"n": "').encode() + b'\xff\xfe"}'),
        ),
        _Unusable(
            f"{_label}-invalid-utf8-blob",
            scope=_scope,
            provenance=None,
            metadata=("blob", (_head + '"n": "').encode() + b'\xff\xfe"}'),
        ),
        _Unusable(
            f"{_label}-overlong-utf8-text",
            scope=_scope,
            provenance=None,
            metadata=("text", (_head + '"n": "').encode() + b'\xc0\xaf"}'),
        ),
        _Unusable(
            f"{_label}-provenance-invalid-utf8-blob",
            scope=_scope,
            metadata=None,
            provenance=("blob", b'{"actor_id": "\xff"}'),
        ),
        _Unusable(
            f"{_label}-provenance-invalid-utf8-text",
            scope=_scope,
            metadata=None,
            provenance=("text", b'{"actor_id": "\xff"}'),
        ),
        _Unusable(
            f"{_label}-provenance-5000-digit-int",
            scope=_scope,
            metadata=None,
            provenance='{"session_id": ' + "9" * 5000 + "}",
        ),
    ]
_CASES = [pytest.param(case, id=case.name) for case in _UNUSABLE]


async def _store_raw(db: aiosqlite.Connection, thought_id: str, column: str, raw: _Raw) -> None:
    if isinstance(raw, tuple):
        kind, data = raw
        placeholder = "CAST(? AS TEXT)" if kind == "text" else "?"
        value: object = data
    else:
        placeholder, value = "?", raw
    await db.execute(
        f"UPDATE thought SET {column} = {placeholder} WHERE thought_id = ?",  # noqa: S608
        (value, thought_id),
    )


async def _break(db: aiosqlite.Connection, thought_id: str, case: _Unusable) -> None:
    """Rewrite one stored row into ``case``'s shape, by hand."""
    if case.metadata is not None:
        await _store_raw(db, thought_id, "metadata_json", case.metadata)
    if case.provenance is not None:
        await _store_raw(db, thought_id, "provenance", case.provenance)
    await db.commit()


async def _raw_row(db: aiosqlite.Connection, thought_id: str) -> tuple[object, ...]:
    cursor = await db.execute(
        "SELECT CAST(metadata_json AS BLOB), CAST(provenance AS BLOB), confirmation_count, "
        "essence, revision FROM thought WHERE thought_id = ?",
        (thought_id,),
    )
    row = await cursor.fetchone()
    assert row is not None
    return tuple(row)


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


class TestAnUnusableRowBeforeAUsableMatch:
    @pytest.mark.parametrize("case", _CASES)
    async def test_the_usable_row_is_the_match(
        self,
        store: SqliteEngravaCore,
        db: aiosqlite.Connection,
        path: Callable[[SqliteEngravaCore, ThoughtRecord], Awaitable[str]],
        case: _Unusable,
    ) -> None:
        await store.create_thought(_thought("bad", scope=case.scope))
        await store.create_thought(_thought("good", scope=case.scope))
        await _break(db, "bad", case)
        bad_before = await _raw_row(db, "bad")

        matched = await path(store, _thought("new", scope=case.scope, essence="candidate"))

        assert await _count(db) == 2
        assert await _raw_row(db, "bad") == bad_before
        assert matched == "good"

    @pytest.mark.parametrize("case", _CASES[:1] + _CASES[1:2] + _CASES[8:9])
    async def test_the_first_usable_row_is_the_one_taken(
        self,
        store: SqliteEngravaCore,
        db: aiosqlite.Connection,
        case: _Unusable,
    ) -> None:
        await store.create_thought(_thought("bad", scope=case.scope))
        await store.create_thought(_thought("good-1", scope=case.scope))
        await store.create_thought(_thought("good-2", scope=case.scope))
        await _break(db, "bad", case)

        record, created = await store.get_or_create(_thought("new", scope=case.scope))

        assert (created, record.thought_id) == (False, "good-1")
        assert await _confirmations(db, "good-1") == 1
        assert await _confirmations(db, "good-2") == 0
        assert await _confirmations(db, "bad") == 0

    @pytest.mark.parametrize("case", _CASES)
    async def test_get_or_create_confirms_the_usable_row_only(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, case: _Unusable
    ) -> None:
        await store.create_thought(_thought("bad", scope=case.scope))
        await store.create_thought(_thought("good", scope=case.scope))
        await _break(db, "bad", case)

        record, created = await store.get_or_create(_thought("new", scope=case.scope))

        assert (created, record.thought_id) == (False, "good")
        assert await _confirmations(db, "good") == 1
        assert await _confirmations(db, "bad") == 0

    @pytest.mark.parametrize("case", _CASES)
    async def test_upsert_by_hash_updates_the_usable_row_only(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, case: _Unusable
    ) -> None:
        await store.create_thought(_thought("bad", scope=case.scope, essence="bad essence"))
        await store.create_thought(_thought("good", scope=case.scope, essence="old essence"))
        await _break(db, "bad", case)
        bad_before = await _raw_row(db, "bad")

        stored = await store.upsert_by_hash(
            _thought("new", scope=case.scope, essence="new essence")
        )

        assert stored.thought_id == "good"
        assert stored.essence == "new essence"
        assert await _raw_row(db, "bad") == bad_before


class TestOnlyUnusableRows:
    @pytest.mark.parametrize("case", _CASES)
    async def test_it_is_a_miss_and_the_write_inserts(
        self,
        store: SqliteEngravaCore,
        db: aiosqlite.Connection,
        path: Callable[[SqliteEngravaCore, ThoughtRecord], Awaitable[str]],
        case: _Unusable,
    ) -> None:
        await store.create_thought(_thought("bad", scope=case.scope))
        await _break(db, "bad", case)
        bad_before = await _raw_row(db, "bad")

        matched = await path(store, _thought("new", scope=case.scope))

        assert await _count(db) == 2
        assert await _raw_row(db, "bad") == bad_before
        assert matched == "new"

    @pytest.mark.parametrize("case", _CASES[:1] + _CASES[8:9])
    async def test_several_unusable_rows_are_all_skipped(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection, case: _Unusable
    ) -> None:
        for name in ("bad-1", "bad-2", "bad-3"):
            await store.create_thought(_thought(name, scope=case.scope))
            await _break(db, name, case)

        record, created = await store.get_or_create(_thought("new", scope=case.scope))

        assert (created, record.thought_id) == (True, "new")
        assert await _count(db) == 4


class TestAnUnusableRowAfterAUsableMatch:
    """Control: a usable row first is taken as before, and the broken one is never read."""

    @pytest.mark.parametrize("case", _CASES)
    async def test_the_usable_row_still_wins(
        self,
        store: SqliteEngravaCore,
        db: aiosqlite.Connection,
        path: Callable[[SqliteEngravaCore, ThoughtRecord], Awaitable[str]],
        case: _Unusable,
    ) -> None:
        await store.create_thought(_thought("good", scope=case.scope))
        await store.create_thought(_thought("bad", scope=case.scope))
        await _break(db, "bad", case)

        matched = await path(store, _thought("new", scope=case.scope))

        assert matched == "good"
        assert await _count(db) == 2


class TestAnotherScopeIsNotRescued:
    async def test_an_unusable_row_of_another_scope_is_not_a_candidate_at_all(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought("other", scope="b"))
        other = _Unusable("other", scope="b", provenance=None, metadata='{"scope": "b", "n": [1]}')
        await _break(db, "other", other)

        record, created = await store.get_or_create(_thought("new", scope="a"))

        assert (created, record.thought_id) == (True, "new")


_SCOPES = [pytest.param(None, id="default"), pytest.param("a", id="named")]


class TestEveryOtherFailurePropagates:
    """Only the two stored payloads are guarded; the mapper and every other column are not."""

    @pytest.mark.parametrize("scope", _SCOPES)
    @pytest.mark.parametrize(
        ("column", "value", "error"),
        [
            ("priority", "P9", ValueError),
            ("thought_type", "BOGUS", ValueError),
            ("lifecycle_status", "NOPE", ValueError),
            ("created_cycle", "oops", ValidationError),
            ("consolidated_from", "not JSON", json.JSONDecodeError),
        ],
        ids=["priority", "thought_type", "lifecycle_status", "created_cycle", "consolidated_from"],
    )
    async def test_a_corrupt_other_column_is_not_swallowed(
        self,
        *,
        store: SqliteEngravaCore,
        db: aiosqlite.Connection,
        path: Callable[[SqliteEngravaCore, ThoughtRecord], Awaitable[str]],
        scope: str | None,
        column: str,
        value: str,
        error: type[Exception],
    ) -> None:
        await store.create_thought(_thought("bad", scope=scope))
        await store.create_thought(_thought("good", scope=scope))
        await db.execute(f"UPDATE thought SET {column} = ? WHERE thought_id = 'bad'", (value,))  # noqa: S608
        await db.commit()

        with pytest.raises(error):
            await path(store, _thought("new", scope=scope))

        assert await _count(db) == 2
        assert await _confirmations(db, "good") == 0

    @pytest.mark.parametrize("scope", _SCOPES)
    async def test_a_subclass_mapper_that_raises_its_own_validation_error_propagates(
        self,
        db: aiosqlite.Connection,
        path: Callable[[SqliteEngravaCore, ThoughtRecord], Awaitable[str]],
        scope: str | None,
    ) -> None:
        class _Strict(SqliteEngravaCore):
            def _row_to_thought(self, row: aiosqlite.Row) -> ThoughtRecord:
                record = super()._row_to_thought(row)
                if record.thought_id == "bad":
                    TypeAdapter(int).validate_python("not an int")  # raises ValidationError
                return record

        store = _Strict(db)
        await store._probe_fts()
        await SqliteEngravaCore(db).create_thought(_thought("bad", scope=scope))
        await SqliteEngravaCore(db).create_thought(_thought("good", scope=scope))

        with pytest.raises(ValidationError):
            await path(store, _thought("new", scope=scope))

        assert await _count(db) == 2

    @pytest.mark.parametrize("error", [RuntimeError, KeyError, TypeError, OSError])
    async def test_an_error_raised_by_a_subclass_mapper_propagates(
        self, db: aiosqlite.Connection, error: type[Exception]
    ) -> None:
        class _Failing(SqliteEngravaCore):
            def _row_to_thought(self, row: aiosqlite.Row) -> ThoughtRecord:
                msg = "not a decoding or validation error"
                raise error(msg)

        store = _Failing(db)
        await store._probe_fts()
        await SqliteEngravaCore(db).create_thought(_thought("old", scope=None))

        with pytest.raises(error, match="not a decoding"):
            await store.get_or_create(_thought("new", scope=None))

    async def test_the_mapper_runs_once_on_the_usable_row_only(
        self, db: aiosqlite.Connection
    ) -> None:
        seen: list[str] = []

        class _Recording(SqliteEngravaCore):
            def _row_to_thought(self, row: aiosqlite.Row) -> ThoughtRecord:
                seen.append(str(row["thought_id"]))
                return super()._row_to_thought(row)

        store = _Recording(db)
        await store._probe_fts()
        plain = SqliteEngravaCore(db)
        await plain.create_thought(_thought("bad", scope=None))
        await plain.create_thought(_thought("good", scope=None))
        await _break(db, "bad", _UNUSABLE[0])
        seen.clear()

        await store.get_or_create(_thought("new", scope=None))

        assert seen[:1] == ["good"]


class TestTheGuardCoversEveryPayloadError:
    """Each error class named for the guard, forced where no stored text raises it."""

    @pytest.mark.parametrize(
        "error",
        [
            RecursionError("maximum recursion depth exceeded"),
            ValueError("exceeds the limit (4300 digits)"),
            UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte"),
            json.JSONDecodeError("Expecting value", "", 0),
        ],
        ids=["recursion", "value-error", "unicode", "json"],
    )
    async def test_each_is_a_skip_for_one_row(
        self,
        db: aiosqlite.Connection,
        monkeypatch: pytest.MonkeyPatch,
        error: BaseException,
    ) -> None:
        store = SqliteEngravaCore(db)
        await store._probe_fts()
        await store.create_thought(_thought("bad", scope=None))
        await store.create_thought(_thought("good", scope=None))
        await db.execute(
            "UPDATE thought SET metadata_json = ? WHERE thought_id = 'bad'", ('{"marker": 1}',)
        )
        await db.commit()
        real = engrava_core._decode_stored_metadata

        def decode(raw: str | bytes | None, *, codec: str) -> dict[str, MetadataValue]:
            if raw and b"marker" in (raw if isinstance(raw, bytes) else raw.encode()):
                raise error
            return real(raw, codec=codec)

        monkeypatch.setattr(engrava_core, "_decode_stored_metadata", decode)

        record, created = await store.get_or_create(_thought("new", scope=None))

        assert (created, record.thought_id) == (False, "good")


class TestOneCandidateIsFetchedAtATime:
    @pytest.fixture
    def fetches(self, monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
        """Count the cursor fetch calls the driver makes while a test runs."""
        counts = {"fetchone": 0, "fetchmany": 0, "fetchall": 0}
        originals = {
            "fetchone": aiosqlite.Cursor.fetchone,
            "fetchmany": aiosqlite.Cursor.fetchmany,
            "fetchall": aiosqlite.Cursor.fetchall,
        }

        def counting(name: str) -> Callable[..., Awaitable[object]]:
            async def call(self: aiosqlite.Cursor, *args: object) -> object:
                counts[name] += 1
                return await originals[name](self, *args)  # type: ignore[operator]

            return call

        for name in originals:
            monkeypatch.setattr(aiosqlite.Cursor, name, counting(name))
        return counts

    @pytest.mark.parametrize("scope", _SCOPES)
    async def test_a_healthy_first_row_costs_one_fetch(
        self,
        store: SqliteEngravaCore,
        fetches: dict[str, int],
        scope: str | None,
    ) -> None:
        for name in ("good", "later-1", "later-2", "later-3"):
            await store.create_thought(_thought(name, scope=scope))
        await store._candidate_select_list()  # the one-time PRAGMA is not a candidate fetch
        for key in fetches:
            fetches[key] = 0

        record = await store._get_thought_by_content_hash(_hash(), scope=scope)

        assert record is not None
        assert record.thought_id == "good"
        assert fetches == {"fetchone": 1, "fetchmany": 0, "fetchall": 0}

    @pytest.mark.parametrize("scope", _SCOPES)
    async def test_the_scan_stops_at_the_first_usable_row(
        self,
        store: SqliteEngravaCore,
        db: aiosqlite.Connection,
        fetches: dict[str, int],
        scope: str | None,
    ) -> None:
        for name in ("bad-1", "bad-2", "good", "later"):
            await store.create_thought(_thought(name, scope=scope))
        case = _UNUSABLE[0] if scope is None else _UNUSABLE[8]
        await _break(db, "bad-1", case)
        await _break(db, "bad-2", case)
        await store._candidate_select_list()  # the one-time PRAGMA is not a candidate fetch
        for key in fetches:
            fetches[key] = 0

        record = await store._get_thought_by_content_hash(_hash(), scope=scope)

        assert record is not None
        assert record.thought_id == "good"
        assert fetches["fetchone"] == 3
        assert fetches["fetchmany"] == fetches["fetchall"] == 0

    @pytest.mark.parametrize("scope", _SCOPES)
    async def test_a_later_row_the_driver_cannot_read_never_hides_a_healthy_earlier_one(
        self,
        store: SqliteEngravaCore,
        db: aiosqlite.Connection,
        path: Callable[[SqliteEngravaCore, ThoughtRecord], Awaitable[str]],
        scope: str | None,
    ) -> None:
        """Invalid UTF-8 in another TEXT column fails the driver on that row's fetch only."""
        await store.create_thought(_thought("good", scope=scope))
        await store.create_thought(_thought("later", scope=scope))
        await db.execute(
            "UPDATE thought SET essence = CAST(? AS TEXT) WHERE thought_id = 'later'",
            (b"\xff\xfe",),
        )
        await db.commit()

        matched = await path(store, _thought("new", scope=scope))

        assert matched == "good"
        assert await _count(db) == 2


class TestHydrationAcceptsBytes:
    """The candidate row carries the two payloads as bytes; the record is the same."""

    @pytest.mark.parametrize("scope", _SCOPES)
    @pytest.mark.parametrize(
        ("metadata", "provenance"),
        [
            ("{}", None),
            ('{"k": "caf\u00e9", "n": {"x": 1, "y": [0]}}'.replace(', "y": [0]', ""), None),
            ('{"k": "\u00e9\u4e2d", "n": {"x": 1.5, "t": true, "z": null}}', None),
            ('{"k": "first", "k": "second", "n": {"x": 1, "x": 2}}', None),
            ("{}", '{"actor_id": "bob", "session_id": "s-1"}'),
            ('{"k": "v"}', '{"actor_id": "caf\u00e9"}'),
        ],
        ids=["empty", "unicode", "unicode-nested", "repeated-keys", "provenance", "both"],
    )
    async def test_a_candidate_row_hydrates_to_the_record_get_thought_returns(
        self,
        store: SqliteEngravaCore,
        db: aiosqlite.Connection,
        scope: str | None,
        metadata: str,
        provenance: str | None,
    ) -> None:
        await store.create_thought(_thought("only", scope=scope))
        if scope is not None:
            metadata = (
                metadata.replace("{", '{"scope": "a", ', 1)
                if metadata != "{}"
                else ('{"scope": "a"}')
            )
        await db.execute(
            "UPDATE thought SET metadata_json = ?, provenance = ? WHERE thought_id = 'only'",
            (metadata, provenance),
        )
        await db.commit()

        from_lookup = await store._get_thought_by_content_hash(_hash(), scope=scope)
        from_get = await store.get_thought("only")

        assert from_lookup is not None
        assert from_get is not None
        assert from_lookup.model_dump() == from_get.model_dump()
        assert from_lookup.model_dump_json() == from_get.model_dump_json()

    async def test_the_mapper_takes_bytes_for_the_two_payloads(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought("only", scope=None))
        await db.execute(
            "UPDATE thought SET metadata_json = ?, provenance = ? WHERE thought_id = 'only'",
            ('{"k": "caf\u00e9"}', '{"actor_id": "bob"}'),
        )
        await db.commit()
        cursor = await db.execute("SELECT * FROM thought WHERE thought_id = 'only'")
        as_text = await cursor.fetchone()
        columns = await store._candidate_select_list()
        cursor = await db.execute(f"SELECT {columns} FROM thought WHERE thought_id = 'only'")  # noqa: S608
        as_bytes = await cursor.fetchone()
        assert as_text is not None
        assert as_bytes is not None
        assert isinstance(as_bytes["metadata_json"], bytes)
        assert isinstance(as_bytes["provenance"], bytes)

        assert store._row_to_thought(as_bytes) == store._row_to_thought(as_text)


class TestBytesAreDecodedAsStrictUtf8:
    """A payload arriving as bytes reads exactly as the same text would, nothing more lenient."""

    @pytest.mark.parametrize(
        "raw",
        [b"\xef\xbb\xbf{}", '{"a": 1}'.encode("utf-16"), b'{"a": "\xff"}', b"\xef\xbb\xbf{}"[:2]],
        ids=["utf-8-bom", "utf-16", "invalid-utf-8", "truncated-bom"],
    )
    def test_metadata_bytes_json_would_guess_at_are_refused(self, raw: bytes) -> None:
        with pytest.raises(ValueError):
            engrava_core._decode_stored_metadata(raw, codec="utf-8")

    def test_a_bom_is_refused_as_text_too(self) -> None:
        with pytest.raises(ValueError):
            engrava_core._decode_stored_metadata("\ufeff{}", codec="utf-8")

    @pytest.mark.parametrize("raw", [b"\xef\xbb\xbf{}", '{"actor_id": "x"}'.encode("utf-16")])
    def test_provenance_bytes_json_would_guess_at_are_refused(self, raw: bytes) -> None:
        with pytest.raises(ValueError):
            engrava_core._decode_provenance(raw, codec="utf-8")

    def test_valid_bytes_and_valid_text_decode_alike(self) -> None:
        text = '{"k": "caf\u00e9", "n": {"x": 1}}'

        assert engrava_core._decode_stored_metadata(
            text.encode(), codec="utf-8"
        ) == engrava_core._decode_stored_metadata(text, codec="utf-8")
        assert engrava_core._decode_provenance(
            b'{"actor_id": "bob"}', codec="utf-8"
        ) == engrava_core._decode_provenance('{"actor_id": "bob"}', codec="utf-8")

    @pytest.mark.parametrize("empty", [None, "", b""])
    def test_an_empty_or_absent_metadata_column_is_empty_metadata(
        self, empty: str | bytes | None
    ) -> None:
        assert engrava_core._decode_stored_metadata(empty, codec="utf-8") == {}


class TestBytesAreDecodedInTheDatabaseEncoding:
    """SQLite reads a BLOB as text in the database encoding; so does the decoder, strictly."""

    @pytest.mark.parametrize("codec", ["utf-16-le", "utf-16-be"])
    def test_bytes_in_the_database_encoding_decode_like_the_same_text(self, codec: str) -> None:
        text = '{"k": "caf\u00e9 \U0001f600", "n": {"x": 1}}'

        assert engrava_core._decode_stored_metadata(
            text.encode(codec), codec=codec
        ) == engrava_core._decode_stored_metadata(text, codec=codec)
        assert engrava_core._decode_provenance(
            '{"actor_id": "bob"}'.encode(codec), codec=codec
        ) == engrava_core._decode_provenance('{"actor_id": "bob"}', codec=codec)

    @pytest.mark.parametrize("codec", ["utf-16-le", "utf-16-be"])
    @pytest.mark.parametrize(
        "raw",
        [b"{\x00", b"\x00\xd8", b"\xff\xfe{\x00}\x00", b'{"a": 1}'],
        ids=["odd-length", "lone-surrogate", "byte-order-mark", "utf-8-text"],
    )
    def test_bytes_the_encoding_does_not_hold_are_refused(self, codec: str, raw: bytes) -> None:
        with pytest.raises(ValueError):
            engrava_core._decode_stored_metadata(raw, codec=codec)
        with pytest.raises(ValueError):
            engrava_core._decode_provenance(raw, codec=codec)

    @pytest.mark.parametrize(
        ("codec", "other"), [("utf-16-le", "utf-16-be"), ("utf-16-be", "utf-16-le")]
    )
    def test_the_other_byte_order_is_not_the_document(self, codec: str, other: str) -> None:
        assert engrava_core._decode_stored_metadata("{}".encode(codec), codec=codec) == {}
        with pytest.raises(ValueError):
            engrava_core._decode_stored_metadata("{}".encode(other), codec=codec)

    @pytest.mark.parametrize("codec", ["utf-8", "utf-16-le", "utf-16-be"])
    def test_the_partition_key_of_bytes_is_the_key_of_the_decoded_text(self, codec: str) -> None:
        text = '{"scope": "a"}'

        assert engrava_core._scope_key_of_stored(text.encode(codec), codec=codec) == (
            scope_key_of_json(text)
        )
        assert engrava_core._scope_key_of_stored(text, codec=codec) == scope_key_of_json(text)
        assert engrava_core._scope_key_of_stored(b"\xff\xff\xff", codec="utf-8") == (
            MALFORMED_SCOPE_KEY
        )
        assert engrava_core._scope_key_of_stored(None, codec=codec) == MALFORMED_SCOPE_KEY

    def test_the_database_encoding_names_the_codec(self) -> None:
        assert engrava_core._PAYLOAD_CODECS == {
            "UTF-8": "utf-8",
            "UTF-16LE": "utf-16-le",
            "UTF-16BE": "utf-16-be",
        }


class TestTheSelectList:
    async def test_it_names_every_column_and_casts_only_the_two_payloads(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        cursor = await db.execute("PRAGMA table_info(thought)")
        names = [str(row[1]) for row in await cursor.fetchall()]

        columns = await store._candidate_select_list()

        parts = [part.strip() for part in columns.split(", ")]
        assert len(parts) == len(names)
        for name, part in zip(names, parts, strict=True):
            if name in ("metadata_json", "provenance"):
                assert part == f'CAST("{name}" AS BLOB) AS "{name}"'
            else:
                assert part == f'"{name}"'

    async def test_the_driver_returns_bytes_for_the_two_payloads_and_the_usual_types_otherwise(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought("only", scope=None))
        columns = await store._candidate_select_list()
        cursor = await db.execute(f"SELECT {columns} FROM thought")  # noqa: S608
        row = await cursor.fetchone()
        assert row is not None

        assert isinstance(row["metadata_json"], bytes)
        assert row["provenance"] is None
        assert isinstance(row["essence"], str)
        assert isinstance(row["created_cycle"], int)

    async def test_it_is_built_once_and_dropped_when_the_schema_is_ensured_again(
        self, store: SqliteEngravaCore
    ) -> None:
        first = await store._candidate_select_list()
        assert store._candidate_columns_sql == first

        await store.ensure_schema()

        assert store._candidate_columns_sql is None
        assert await store._candidate_select_list() == first

    async def test_the_lookup_still_uses_the_hash_index(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        await store.create_thought(_thought("only", scope="a"))
        await store._candidate_select_list()
        statements: list[str] = []
        await db.set_trace_callback(statements.append)
        try:
            await store._get_thought_by_content_hash(_hash(), scope="a")
        finally:
            await db.set_trace_callback(lambda _statement: None)
        lookups = [s for s in statements if "content_hash" in s and s.lstrip().startswith("SELECT")]
        assert len(lookups) == 1

        cursor = await db.execute(f"EXPLAIN QUERY PLAN {lookups[0]}")
        plan = " ".join(str(row[3]) for row in await cursor.fetchall())

        assert "idx_thought_content_hash" in plan
        # No LIMIT on the candidate scan itself (the key match inside has its own).
        assert lookups[0].rstrip().endswith("ELSE 0 END")


class TestTheCheckIsOneHelper:
    async def test_the_lookup_offers_each_candidate_to_it_in_order(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        for name in ("bad", "good", "after"):
            await store.create_thought(_thought(name, scope=None))
        await _break(db, "bad", _UNUSABLE[0])
        seen: list[str] = []
        original = store._candidate_decodes

        def spy(row: aiosqlite.Row) -> bool:
            result = original(row)
            seen.append(f"{row['thought_id']}:{result}")
            return result

        store._candidate_decodes = spy  # type: ignore[method-assign]

        await store.get_or_create(_thought("new", scope=None))

        assert seen == ["bad:False", "good:True"]

    async def test_a_nul_row_is_offered_to_the_check_and_rejected_by_it(
        self, store: SqliteEngravaCore, db: aiosqlite.Connection
    ) -> None:
        """No separate NUL predicate: the guarded decoding rejects the literal NUL."""
        await store.create_thought(_thought("nul", scope="a"))
        await db.execute(
            "UPDATE thought SET metadata_json = ? WHERE thought_id = 'nul'",
            ('{"scope": "a"}\x00garbage',),
        )
        await db.commit()
        verdicts: list[tuple[str, bool]] = []
        original = store._candidate_decodes

        def spy(row: aiosqlite.Row) -> bool:
            result = original(row)
            verdicts.append((str(row["thought_id"]), result))
            return result

        store._candidate_decodes = spy  # type: ignore[method-assign]

        record, created = await store.get_or_create(_thought("new", scope="a"))

        assert (created, record.thought_id) == (True, "new")
        assert verdicts
        assert set(verdicts) == {("nul", False)}

    async def test_the_check_reads_only_the_two_payload_columns(
        self, store: SqliteEngravaCore
    ) -> None:
        """A row with nothing but the two payloads is enough for it."""
        await store._database_codec()
        row = {"metadata_json": b'{"k": 1}', "provenance": None}

        assert store._candidate_decodes(row) is True  # type: ignore[arg-type]
        assert store._candidate_decodes({"metadata_json": b"[]", "provenance": None}) is False  # type: ignore[arg-type]
