"""A derived record inherits its source's scope, and its identity includes it.

A derived child takes its **source's** scope. In the default scope its id is the
plain content address, exactly as before; in any other scope it is a scoped
content address in a namespace of its own, so identical derived content in two
scopes is two rows and an edge joins two rows of one scope. A derive record that
names another scope, or a source holding an off-grammar scope, is a
``DerivedRecordError`` handled per ``on_error``. On every reuse the stored
row's scope must equal the source's.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import (
    CoreThoughtRecord,
    DefaultEngravaHooks,
    DeriveContext,
    DerivedRecord,
    DerivedRecordError,
    DeriveGates,
    DeriveResult,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    ThoughtType,
)
from engrava.embeddings.callback import CallbackProvider
from engrava.infrastructure.sqlite.engrava_core import (
    _derived_thought_id,
    _scoped_derived_thought_id,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

    from engrava.domain.models.thought import ThoughtRecord


@pytest.fixture
async def db() -> AsyncIterator[aiosqlite.Connection]:
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA foreign_keys = ON")
    boot = SqliteEngravaCore(conn)
    await boot.ensure_schema()
    yield conn
    await conn.close()


def _thought(
    thought_id: str,
    content: str,
    *,
    scope: object = "<absent>",
    extra: dict[str, object] | None = None,
) -> CoreThoughtRecord:
    metadata: dict[str, object] = dict(extra or {})
    if scope != "<absent>":
        metadata["scope"] = scope
    return CoreThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.NOTE,
        essence="essence",
        content=content,
        priority=Priority.P2,
        lifecycle_status=LifecycleStatus.CREATED,
        created_cycle=0,
        updated_cycle=0,
        source="test-suite",
        metadata=metadata,  # type: ignore[arg-type]
    )


class _Producer(DefaultEngravaHooks):
    """Derive one child per source: its content plus a marker.

    ``metadata`` is copied onto the derived record; ``attach_edge`` and
    ``content_of`` are read on every call, so a test can change them between
    runs. ``seen`` records every source the producer ran over.
    """

    def __init__(
        self,
        *,
        attach_edge: bool = True,
        metadata: dict[str, object] | None = None,
    ) -> None:
        self.attach_edge = attach_edge
        self.metadata: dict[str, object] = metadata or {}
        self.seen: list[str] = []

    def content_of(self, source: ThoughtRecord) -> str:
        return f"{source.content} [d]"

    async def derive_records(
        self, thought: ThoughtRecord, ctx: DeriveContext
    ) -> Sequence[DerivedRecord]:
        self.seen.append(thought.thought_id)
        return [
            DerivedRecord(
                content=self.content_of(thought),
                thought_type=ThoughtType.OBSERVATION,
                priority=Priority.P3,
                metadata=dict(self.metadata),  # type: ignore[arg-type]
                attach_provenance_edge=self.attach_edge,
            )
        ]


def _store(
    db: aiosqlite.Connection,
    producer: _Producer,
    *,
    enabled: bool = False,
    on_error: str = "raise",
    **kwargs: object,
) -> SqliteEngravaCore:
    """A store; by default the automatic trigger is off, so only a backfill derives."""
    return SqliteEngravaCore(
        db,
        hooks=producer,
        derive_gates=DeriveGates(enabled=enabled, on_error=on_error),  # type: ignore[arg-type]
        **kwargs,  # type: ignore[arg-type]
    )


async def _row(db: aiosqlite.Connection, thought_id: str) -> aiosqlite.Row | None:
    cursor = await db.execute("SELECT * FROM thought WHERE thought_id = ?", (thought_id,))
    return await cursor.fetchone()


async def _metadata(db: aiosqlite.Connection, thought_id: str) -> dict[str, object]:
    row = await _row(db, thought_id)
    assert row is not None, thought_id
    decoded: dict[str, object] = json.loads(row["metadata_json"])
    return decoded


async def _count(db: aiosqlite.Connection, table: str = "thought") -> int:
    cursor = await db.execute(f"SELECT COUNT(*) FROM {table}")  # noqa: S608
    row = await cursor.fetchone()
    assert row is not None
    return int(row[0])


async def _edges(db: aiosqlite.Connection) -> list[tuple[str, str]]:
    cursor = await db.execute("SELECT from_thought_id, to_thought_id FROM edge")
    return sorted((str(r[0]), str(r[1])) for r in await cursor.fetchall())


async def _legacy(db: aiosqlite.Connection, thought_id: str, raw_json: str) -> None:
    await db.execute(
        "UPDATE thought SET metadata_json = ? WHERE thought_id = ?", (raw_json, thought_id)
    )
    await db.commit()


class TestTheIdentity:
    def test_the_default_scope_keeps_the_plain_content_address(self) -> None:
        """Pinned: no existing derived id changes."""
        assert _derived_thought_id("X [d]") == "56454e9b-62f1-533d-80ee-b6cf63a389a0"

    def test_a_scoped_identity_is_pinned_too(self) -> None:
        assert _scoped_derived_thought_id("team-a", "X [d]") == (
            "09982943-08f2-53d8-ad36-a1a8ff647566"
        )

    def test_a_scoped_identity_differs_from_the_default_one_and_from_other_scopes(self) -> None:
        ids = {
            _derived_thought_id("body"),
            _scoped_derived_thought_id("a", "body"),
            _scoped_derived_thought_id("b", "body"),
            _scoped_derived_thought_id("a", "other"),
        }

        assert len(ids) == 4

    def test_the_scoped_and_default_namespaces_cannot_collide(self) -> None:
        """Default content ``a NUL body`` against scope ``a``'s ``body``."""
        assert _derived_thought_id("a\x00body") != _scoped_derived_thought_id("a", "body")

    def test_the_helpers_are_deterministic(self) -> None:
        assert _scoped_derived_thought_id("a", "x") == _scoped_derived_thought_id("a", "x")


class TestAChildTakesItsSourcesScope:
    @pytest.mark.parametrize("path", ["on_store", "backfill"])
    async def test_a_scoped_source_gets_a_scoped_child_with_the_scoped_id(
        self, db: aiosqlite.Connection, path: str
    ) -> None:
        producer = _Producer(metadata={"kind": "summary"})
        store = _store(db, producer, enabled=path == "on_store")
        await store.create_thought(_thought("src", "X", scope="team-a", extra={"owner": "me"}))
        if path == "backfill":
            await store.derive_existing("src")

        child_id = _scoped_derived_thought_id("team-a", "X [d]")
        assert await _metadata(db, child_id) == {"kind": "summary", "scope": "team-a"}
        assert await _row(db, _derived_thought_id("X [d]")) is None
        assert await _edges(db) == [(child_id, "src")]

    @pytest.mark.parametrize("path", ["on_store", "backfill"])
    async def test_a_default_source_gets_a_child_at_the_plain_content_address(
        self, db: aiosqlite.Connection, path: str
    ) -> None:
        producer = _Producer(metadata={"kind": "summary"})
        store = _store(db, producer, enabled=path == "on_store")
        await store.create_thought(_thought("src", "X"))
        if path == "backfill":
            await store.derive_existing("src")

        child_id = _derived_thought_id("X [d]")
        assert await _metadata(db, child_id) == {"kind": "summary"}
        assert await _edges(db) == [(child_id, "src")]

    async def test_a_null_scope_source_is_the_default_scope(self, db: aiosqlite.Connection) -> None:
        store = _store(db, _Producer(), enabled=True)
        await store.create_thought(_thought("src", "X", scope=None))

        assert await _row(db, _derived_thought_id("X [d]")) is not None
        assert await _count(db) == 2

    async def test_the_scope_travels_through_bulk_store_get_or_create_and_upsert(
        self, db: aiosqlite.Connection
    ) -> None:
        store = _store(db, _Producer(), enabled=True)

        await store.bulk_store([_thought("s-bulk", "bulk", scope="team-a")])
        await store.get_or_create(_thought("s-goc", "goc", scope="team-a"))
        await store.upsert_by_hash(_thought("s-ups", "ups", scope="team-a"))

        for content in ("bulk", "goc", "ups"):
            child = _scoped_derived_thought_id("team-a", f"{content} [d]")
            assert (await _metadata(db, child))["scope"] == "team-a"
            assert await _row(db, _derived_thought_id(f"{content} [d]")) is None

    async def test_identical_derived_content_in_two_scopes_is_two_rows(
        self, db: aiosqlite.Connection
    ) -> None:
        class _Fixed(_Producer):
            def content_of(self, source: ThoughtRecord) -> str:
                return "the same derived content"

        store = _store(db, _Fixed(), enabled=True)

        await store.create_thought(_thought("src-a", "one", scope="team-a"))
        await store.create_thought(_thought("src-b", "two", scope="team-b"))
        await store.create_thought(_thought("src-d", "three"))

        a = _scoped_derived_thought_id("team-a", "the same derived content")
        b = _scoped_derived_thought_id("team-b", "the same derived content")
        d = _derived_thought_id("the same derived content")
        assert len({a, b, d}) == 3
        assert (await _metadata(db, a))["scope"] == "team-a"
        assert (await _metadata(db, b))["scope"] == "team-b"
        assert "scope" not in await _metadata(db, d)
        assert await _edges(db) == sorted([(a, "src-a"), (b, "src-b"), (d, "src-d")])
        assert await _count(db) == 6

    async def test_the_default_and_the_scoped_namespace_never_share_a_row(
        self, db: aiosqlite.Connection
    ) -> None:
        class _Crafted(_Producer):
            def content_of(self, source: ThoughtRecord) -> str:
                return "a\x00body" if source.thought_id == "src-d" else "body"

        store = _store(db, _Crafted(), enabled=True)

        await store.create_thought(_thought("src-d", "default source"))
        await store.create_thought(_thought("src-a", "scoped source", scope="a"))

        assert await _row(db, _derived_thought_id("a\x00body")) is not None
        assert await _row(db, _scoped_derived_thought_id("a", "body")) is not None
        assert await _count(db) == 4

    async def test_a_record_that_names_the_sources_own_scope_is_accepted(
        self, db: aiosqlite.Connection
    ) -> None:
        store = _store(db, _Producer(metadata={"scope": "team-a"}), enabled=True)
        await store.create_thought(_thought("src", "X", scope="team-a"))

        assert (await _metadata(db, _scoped_derived_thought_id("team-a", "X [d]")))[
            "scope"
        ] == "team-a"

    async def test_a_null_scope_record_under_a_default_source_is_accepted(
        self, db: aiosqlite.Connection
    ) -> None:
        store = _store(db, _Producer(metadata={"scope": None}), enabled=True)
        await store.create_thought(_thought("src", "X"))

        assert await _metadata(db, _derived_thought_id("X [d]")) == {"scope": None}


class TestARefusedDerivation:
    """A record naming another scope, or an off-grammar source, is a DerivedRecordError."""

    @pytest.mark.parametrize("named", ["team-b", None, "team-A", 7])
    async def test_a_record_naming_another_scope_is_raised_under_raise(
        self, db: aiosqlite.Connection, named: object
    ) -> None:
        store = _store(db, _Producer(metadata={"scope": named}), on_error="raise")
        await store.create_thought(_thought("src", "X", scope="team-a"))

        with pytest.raises(DerivedRecordError, match="scope"):
            await store.derive_existing("src")

        assert await _count(db) == 1
        assert await _edges(db) == []

    @pytest.mark.parametrize("named", ["team-b", None, "team-A", 7])
    async def test_a_record_naming_another_scope_is_skipped_under_log(
        self, db: aiosqlite.Connection, caplog: pytest.LogCaptureFixture, named: object
    ) -> None:
        store = _store(db, _Producer(metadata={"scope": named}), on_error="log")
        await store.create_thought(_thought("src", "X", scope="team-a"))

        with caplog.at_level(logging.WARNING):
            result = await store.derive_existing("src")

        assert result == DeriveResult(thought_id="src", created=0, reused=0, skipped=1)
        assert any("derived-record persistence failed" in r.getMessage() for r in caplog.records)
        assert await _count(db) == 1
        assert await _edges(db) == []

    async def test_a_scope_under_a_default_source_is_refused(
        self, db: aiosqlite.Connection
    ) -> None:
        store = _store(db, _Producer(metadata={"scope": "team-a"}), on_error="raise")
        await store.create_thought(_thought("src", "X"))

        with pytest.raises(DerivedRecordError, match="scope"):
            await store.derive_existing("src")

        assert await _count(db) == 1

    async def test_the_on_store_trigger_raises_it_too_and_keeps_the_source(
        self, db: aiosqlite.Connection
    ) -> None:
        store = _store(db, _Producer(metadata={"scope": "team-b"}), enabled=True, on_error="raise")

        with pytest.raises(DerivedRecordError, match="scope"):
            await store.create_thought(_thought("src", "X", scope="team-a"))

        assert await _row(db, "src") is not None
        assert await _count(db) == 1

    async def test_the_on_store_trigger_logs_it_under_log_and_keeps_the_source(
        self, db: aiosqlite.Connection
    ) -> None:
        store = _store(db, _Producer(metadata={"scope": "team-b"}), enabled=True, on_error="log")

        await store.create_thought(_thought("src", "X", scope="team-a"))

        assert await _count(db) == 1

    async def test_a_refused_record_does_not_stop_a_later_valid_one_under_log(
        self, db: aiosqlite.Connection
    ) -> None:
        class _Mixed(_Producer):
            async def derive_records(
                self, thought: ThoughtRecord, ctx: DeriveContext
            ) -> Sequence[DerivedRecord]:
                return [
                    DerivedRecord(
                        content="refused",
                        thought_type=ThoughtType.OBSERVATION,
                        priority=Priority.P3,
                        metadata={"scope": "team-b"},
                    ),
                    DerivedRecord(
                        content="accepted",
                        thought_type=ThoughtType.OBSERVATION,
                        priority=Priority.P3,
                    ),
                ]

        store = _store(db, _Mixed(), on_error="log")
        await store.create_thought(_thought("src", "X", scope="team-a"))

        result = await store.derive_existing("src")

        assert result == DeriveResult(thought_id="src", created=1, reused=0, skipped=1)
        assert await _row(db, _scoped_derived_thought_id("team-a", "accepted")) is not None
        assert await _row(db, _scoped_derived_thought_id("team-a", "refused")) is None

    @pytest.mark.parametrize(
        "raw",
        [
            '{"scope": 7}',
            '{"scope": true}',
            '{"scope": {"a": 1}}',
            '{"scope": "A"}',
            '{"scope": ""}',
        ],
    )
    async def test_a_source_holding_an_off_grammar_scope_is_raised_under_raise(
        self, db: aiosqlite.Connection, raw: str
    ) -> None:
        producer = _Producer()
        store = _store(db, producer, on_error="raise")
        await store.create_thought(_thought("src", "X"))
        await _legacy(db, "src", raw)

        with pytest.raises(DerivedRecordError, match="grammar"):
            await store.derive_existing("src")

        assert await _count(db) == 1
        assert await _edges(db) == []

    @pytest.mark.parametrize(
        "raw",
        [
            '{"scope": 7}',
            '{"scope": true}',
            '{"scope": {"a": 1}}',
            '{"scope": "A"}',
            '{"scope": ""}',
        ],
    )
    async def test_a_source_holding_an_off_grammar_scope_is_skipped_under_log(
        self, db: aiosqlite.Connection, raw: str
    ) -> None:
        store = _store(db, _Producer(), on_error="log")
        await store.create_thought(_thought("src", "X"))
        await _legacy(db, "src", raw)

        result = await store.derive_existing("src")

        assert result == DeriveResult(thought_id="src", created=0, reused=0, skipped=1)
        assert await _count(db) == 1


class TestReuse:
    async def test_a_second_run_reuses_the_scoped_child(self, db: aiosqlite.Connection) -> None:
        store = _store(db, _Producer())
        await store.create_thought(_thought("src", "X", scope="team-a"))
        first = await store.derive_existing("src")
        before = await _count(db)

        second = await store.derive_existing("src")

        assert first == DeriveResult(thought_id="src", created=1, reused=0, skipped=0)
        assert second == DeriveResult(thought_id="src", created=0, reused=1, skipped=0)
        assert await _count(db) == before
        assert len(await _edges(db)) == 1

    @pytest.mark.parametrize(
        ("first_edge", "second_edge"),
        [(False, False), (False, True), (True, True), (True, False)],
    )
    @pytest.mark.parametrize("moved_to", ["team-b", None, "<legacy>"])
    async def test_a_child_moved_to_another_scope_is_a_collision_with_or_without_the_edge(
        self,
        db: aiosqlite.Connection,
        first_edge: bool,
        second_edge: bool,
        moved_to: str | None,
    ) -> None:
        producer = _Producer(attach_edge=first_edge)
        store = _store(db, producer, on_error="raise")
        await store.create_thought(_thought("src", "X", scope="team-a"))
        await store.derive_existing("src")
        child_id = _scoped_derived_thought_id("team-a", "X [d]")
        if moved_to == "<legacy>":
            await _legacy(db, child_id, '{"scope": 7}')
        else:
            await store.update_thought(child_id, metadata={"scope": moved_to})
        edges_before = await _edges(db)
        child_before = await _row(db, child_id)
        assert child_before is not None
        producer.attach_edge = second_edge

        with pytest.raises(DerivedRecordError, match="scope"):
            await store.derive_existing("src")

        assert await _edges(db) == edges_before
        after = await _row(db, child_id)
        assert after is not None
        assert dict(after) == dict(child_before)

    async def test_the_collision_is_skipped_under_log(self, db: aiosqlite.Connection) -> None:
        producer = _Producer(attach_edge=False)
        store = _store(db, producer, on_error="log")
        await store.create_thought(_thought("src", "X", scope="team-a"))
        await store.derive_existing("src")
        child_id = _scoped_derived_thought_id("team-a", "X [d]")
        await store.update_thought(child_id, metadata={"scope": "team-b"})

        result = await store.derive_existing("src")

        assert result == DeriveResult(thought_id="src", created=0, reused=0, skipped=1)
        assert await _edges(db) == []

    async def test_a_default_scope_child_moved_into_a_scope_is_a_collision(
        self, db: aiosqlite.Connection
    ) -> None:
        producer = _Producer(attach_edge=False)
        store = _store(db, producer, on_error="raise")
        await store.create_thought(_thought("src", "X"))
        await store.derive_existing("src")
        child_id = _derived_thought_id("X [d]")
        await store.update_thought(child_id, metadata={"scope": "team-a"})

        with pytest.raises(DerivedRecordError, match="scope"):
            await store.derive_existing("src")

        assert await _edges(db) == []

    @pytest.mark.parametrize("attach_edge", [True, False])
    async def test_a_row_of_another_scope_pre_created_at_the_default_id_is_a_collision(
        self, db: aiosqlite.Connection, attach_edge: bool
    ) -> None:
        """Same content, same id, other scope: no reuse, no edge, row untouched."""
        seed = SqliteEngravaCore(db)
        foreign_id = _derived_thought_id("X [d]")
        await seed.create_thought(_thought(foreign_id, "X [d]", scope="team-a"))
        store = _store(db, _Producer(attach_edge=attach_edge), on_error="raise")
        await store.create_thought(_thought("src", "X"))
        before = await _row(db, foreign_id)
        assert before is not None

        with pytest.raises(DerivedRecordError, match="scope"):
            await store.derive_existing("src")

        assert await _edges(db) == []
        after = await _row(db, foreign_id)
        assert after is not None
        assert dict(after) == dict(before)

    @pytest.mark.parametrize("attach_edge", [True, False])
    async def test_a_default_row_pre_created_at_a_scoped_id_is_a_collision(
        self, db: aiosqlite.Connection, attach_edge: bool
    ) -> None:
        seed = SqliteEngravaCore(db)
        foreign_id = _scoped_derived_thought_id("team-a", "X [d]")
        await seed.create_thought(_thought(foreign_id, "X [d]"))
        store = _store(db, _Producer(attach_edge=attach_edge), on_error="raise")
        await store.create_thought(_thought("src", "X", scope="team-a"))

        with pytest.raises(DerivedRecordError, match="scope"):
            await store.derive_existing("src")

        assert await _edges(db) == []

    async def test_a_row_of_the_same_scope_at_the_id_is_reused(
        self, db: aiosqlite.Connection
    ) -> None:
        seed = SqliteEngravaCore(db)
        child_id = _scoped_derived_thought_id("team-a", "X [d]")
        await seed.create_thought(_thought(child_id, "X [d]", scope="team-a"))
        store = _store(db, _Producer(), on_error="raise")
        await store.create_thought(_thought("src", "X", scope="team-a"))

        result = await store.derive_existing("src")

        assert result == DeriveResult(thought_id="src", created=0, reused=1, skipped=0)
        assert await _edges(db) == [(child_id, "src")]

    @pytest.mark.parametrize("scope", ["<absent>", "team-a"])
    async def test_the_content_check_still_runs_only_with_the_edge(
        self, db: aiosqlite.Connection, scope: str
    ) -> None:
        """A same-scope row with other content: a collision with the edge, a reuse without."""
        seed = SqliteEngravaCore(db)
        in_scope = None if scope == "<absent>" else scope
        child_id = (
            _derived_thought_id("X [d]")
            if in_scope is None
            else _scoped_derived_thought_id(in_scope, "X [d]")
        )
        await seed.create_thought(_thought(child_id, "unrelated body", scope=scope))
        producer = _Producer(attach_edge=True)
        store = _store(db, producer, on_error="raise")
        await store.create_thought(_thought("src", "X", scope=scope))

        with pytest.raises(DerivedRecordError, match="unrelated"):
            await store.derive_existing("src")
        assert await _edges(db) == []

        producer.attach_edge = False
        result = await store.derive_existing("src")

        assert result == DeriveResult(thought_id="src", created=0, reused=1, skipped=0)
        assert await _edges(db) == []

    async def test_a_scoped_child_that_would_take_its_sources_id_is_a_collision(
        self, db: aiosqlite.Connection
    ) -> None:
        source_id = _scoped_derived_thought_id("team-a", "X [d]")
        store = _store(db, _Producer(), on_error="raise")
        await store.create_thought(_thought(source_id, "X", scope="team-a"))

        with pytest.raises(DerivedRecordError, match="source thought"):
            await store.derive_existing(source_id)

        assert await _count(db) == 1


def _embedder(text: str) -> list[float]:
    return [float(len(text) % 5), 1.0, 0.0, 0.5]


class TestAForeignScopeRowIsNotTouched:
    async def test_a_row_of_another_scope_at_the_id_is_not_embedded(
        self, db: aiosqlite.Connection
    ) -> None:
        seed = SqliteEngravaCore(db)
        foreign_id = _derived_thought_id("X [d]")
        await seed.create_thought(_thought(foreign_id, "X [d]", scope="team-a"))
        provider = CallbackProvider(_embedder, dimension=4, model_name="probe-4")
        store = _store(
            db, _Producer(), on_error="raise", embedding_provider=provider, auto_embed=True
        )
        await store.create_thought(_thought("src", "X"))
        assert await store.get_embedding(foreign_id) is None

        with pytest.raises(DerivedRecordError, match="scope"):
            await store.derive_existing("src")

        assert await store.get_embedding(foreign_id) is None

    async def test_an_unembedded_row_of_the_same_scope_is_embedded_on_reuse(
        self, db: aiosqlite.Connection
    ) -> None:
        """Control: enrichment of a reused same-scope row is unchanged."""
        seed = SqliteEngravaCore(db)
        child_id = _scoped_derived_thought_id("team-a", "X [d]")
        await seed.create_thought(_thought(child_id, "X [d]", scope="team-a"))
        provider = CallbackProvider(_embedder, dimension=4, model_name="probe-4")
        store = _store(
            db, _Producer(), on_error="raise", embedding_provider=provider, auto_embed=True
        )
        await store.create_thought(_thought("src", "X", scope="team-a"))

        result = await store.derive_existing("src")

        assert result.reused == 1
        assert await store.get_embedding(child_id) is not None


class TestABackfillRecognisesAScopedChild:
    """``derive_existing`` never runs a producer over a derived record, scoped or not."""

    async def test_a_scoped_child_stored_without_its_edge_is_skipped(
        self, db: aiosqlite.Connection
    ) -> None:
        producer = _Producer(attach_edge=False)
        store = _store(db, producer)
        await store.create_thought(_thought("src", "X", scope="team-a"))
        await store.derive_existing("src")
        child_id = _scoped_derived_thought_id("team-a", "X [d]")
        assert await _edges(db) == []

        result = await store.derive_existing(child_id)

        assert result == DeriveResult(thought_id=child_id)
        assert producer.seen == ["src"]
        assert await _count(db) == 2

    async def test_a_default_child_stored_without_its_edge_is_still_skipped(
        self, db: aiosqlite.Connection
    ) -> None:
        producer = _Producer(attach_edge=False)
        store = _store(db, producer)
        await store.create_thought(_thought("src", "X"))
        await store.derive_existing("src")
        child_id = _derived_thought_id("X [d]")

        result = await store.derive_existing(child_id)

        assert result == DeriveResult(thought_id=child_id)
        assert producer.seen == ["src"]

    async def test_a_child_a_previous_release_wrote_into_a_scope_is_still_skipped(
        self, db: aiosqlite.Connection
    ) -> None:
        """Its id is the plain content address, whatever scope the old release gave it."""
        producer = _Producer(attach_edge=False)
        store = _store(db, producer)
        old_id = _derived_thought_id("X [d]")
        await store.create_thought(_thought(old_id, "X [d]", scope="team-a"))

        result = await store.derive_existing(old_id)

        assert result == DeriveResult(thought_id=old_id)
        assert producer.seen == []

    async def test_a_scoped_child_whose_content_was_edited_is_a_source_again(
        self, db: aiosqlite.Connection
    ) -> None:
        producer = _Producer(attach_edge=False)
        store = _store(db, producer)
        await store.create_thought(_thought("src", "X", scope="team-a"))
        await store.derive_existing("src")
        child_id = _scoped_derived_thought_id("team-a", "X [d]")
        await store.update_thought(child_id, content="edited body")

        result = await store.derive_existing(child_id)

        assert result == DeriveResult(thought_id=child_id, created=1, reused=0, skipped=0)
        assert producer.seen == ["src", child_id]
        assert await _row(db, _scoped_derived_thought_id("team-a", "edited body [d]")) is not None

    async def test_the_scoped_address_is_computed_for_the_thoughts_own_scope(
        self, db: aiosqlite.Connection
    ) -> None:
        """A thought sitting at team-a's address, but in team-b, is an ordinary source."""
        producer = _Producer(attach_edge=False)
        store = _store(db, producer)
        at_a = _scoped_derived_thought_id("team-a", "body")
        await store.create_thought(_thought(at_a, "body", scope="team-b"))

        result = await store.derive_existing(at_a)

        assert result == DeriveResult(thought_id=at_a, created=1, reused=0, skipped=0)
        assert producer.seen == [at_a]
        assert await _row(db, _scoped_derived_thought_id("team-b", "body [d]")) is not None

    async def test_a_default_thought_at_a_scoped_address_is_an_ordinary_source(
        self, db: aiosqlite.Connection
    ) -> None:
        producer = _Producer(attach_edge=False)
        store = _store(db, producer)
        at_a = _scoped_derived_thought_id("team-a", "body")
        await store.create_thought(_thought(at_a, "body"))

        result = await store.derive_existing(at_a)

        assert result.created == 1
        assert producer.seen == [at_a]

    async def test_a_source_with_a_legacy_scope_is_judged_by_the_default_address_only(
        self, db: aiosqlite.Connection
    ) -> None:
        producer = _Producer(attach_edge=False, metadata={})
        store = _store(db, producer, on_error="log")
        await store.create_thought(_thought("src", "X"))
        await _legacy(db, "src", '{"scope": 7}')

        result = await store.derive_existing("src")

        assert producer.seen == ["src"]
        assert result == DeriveResult(thought_id="src", created=0, reused=0, skipped=1)


class TestAChildAPreviousReleaseWroteStays:
    async def test_the_next_derivation_makes_a_scoped_child_and_leaves_the_old_row(
        self, db: aiosqlite.Connection
    ) -> None:
        store = _store(db, _Producer())
        await store.create_thought(_thought("src", "X", scope="team-a"))
        old_id = _derived_thought_id("X [d]")
        # The previous release's child: the plain content address, in the source's scope.
        await store.create_thought(_thought(old_id, "X [d]", scope="team-a"))
        await db.execute(
            "INSERT INTO edge (edge_id, from_thought_id, to_thought_id, edge_type, weight, "
            "created_cycle, source, decay_multiplier, metadata_json) "
            "VALUES ('old-edge', ?, 'src', 'DERIVED_FROM', 1.0, 0, 'EXPERIENCE', 1.0, '{}')",
            (old_id,),
        )
        await db.commit()

        result = await store.derive_existing("src")

        new_id = _scoped_derived_thought_id("team-a", "X [d]")
        assert result == DeriveResult(thought_id="src", created=1, reused=0, skipped=0)
        assert new_id != old_id
        assert await _row(db, old_id) is not None
        assert await _metadata(db, new_id) == {"scope": "team-a"}
        assert await _edges(db) == sorted([(old_id, "src"), (new_id, "src")])
