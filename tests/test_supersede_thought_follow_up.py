"""The successor's preparation and follow-up are ``create_thought``'s.

* **Preparation.** The successor goes through the pre-insert seam
  (``prepare_thought_for_insert``) once, before the call takes its write lock;
  what the seam returns is what is checked and stored, and a rejection writes
  nothing.
* **Follow-up** (auto-embedding, expired cleanup, ``on_store``, derived
  records). At the top level it runs after the commit, so a failure in it leaves
  the supersession durable. Inside a caller's ``suspend_auto_commit()`` window it
  runs before the caller commits and derivation is skipped; an error that
  escapes the window leaves no supersession, one the caller catches first leaves
  it committed with the window.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import pytest

from engrava import (
    CallbackProvider,
    DefaultEngravaHooks,
    DerivedRecord,
    DeriveGates,
    EdgeType,
    EmbeddingGenerationError,
    Priority,
    SqliteEngravaCore,
    SupersessionError,
    ThoughtType,
)
from tests._supersession_support import AT, Tables, committed_tables, open_store, tables, thought
from tests._token_support import connect

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
    from pathlib import Path

    from engrava import DeriveContext, ThoughtRecord


class _Provider(CallbackProvider):
    """An embedding provider that works until told to fail, and remembers its failures."""

    def __init__(self) -> None:
        self.failing = False
        self.raised: list[Exception] = []
        super().__init__(callback=self._embed, dimension=4, model_name="stub")

    def _embed(self, text: str) -> list[float]:
        del text
        if self.failing:
            error = RuntimeError("embedding provider is down")
            self.raised.append(error)
            raise error
        return [1.0, 0.0, 0.0, 0.0]


class _Hooks(DefaultEngravaHooks):
    """Record, for each ``on_store``, what another connection could see at that moment."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.seen: list[tuple[str, Tables]] = []
        self.derived_sources: list[str] = []
        self.fail_on_store = False
        self.known: set[object] = set()

    async def on_store(self, thought: ThoughtRecord) -> ThoughtRecord:
        self.seen.append((thought.thought_id, await committed_tables(self.path)))
        if self.fail_on_store and thought.thought_id == "b":
            message = "on_store is down"
            raise RuntimeError(message)
        return thought

    async def derive_records(
        self, thought: ThoughtRecord, ctx: DeriveContext
    ) -> Sequence[DerivedRecord]:
        self.derived_sources.append(ctx.source_thought_id)
        return [
            DerivedRecord(
                content=f"derived from {thought.thought_id}",
                thought_type=ThoughtType.OBSERVATION,
                priority=Priority.P3,
            )
        ]


async def _unchanged(candidate: ThoughtRecord) -> ThoughtRecord:
    return candidate


class _Preparing(SqliteEngravaCore):
    """A store whose pre-insert seam runs a function the test supplies, and counts its runs."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401 -- forwarded as given
        super().__init__(*args, **kwargs)
        self.prepare: Callable[[ThoughtRecord], Awaitable[ThoughtRecord]] = _unchanged
        self.runs = 0
        self.lock_depths: list[int] = []

    async def prepare_thought_for_insert(self, thought: ThoughtRecord) -> ThoughtRecord:
        self.runs += 1
        self.lock_depths.append(self._write_lock._depth)
        return await self.prepare(thought)


def _changed(candidate: ThoughtRecord, **changes: object) -> ThoughtRecord:
    """``candidate`` with some fields replaced, validated as a record."""
    return type(candidate).model_validate({**candidate.model_dump(), **changes})


@pytest.fixture
async def provider() -> _Provider:
    """The embedding provider the stores below share."""
    return _Provider()


@pytest.fixture
async def hooks(tmp_path: Path) -> _Hooks:
    """The recording hooks, pointed at the store's database file."""
    return _Hooks(tmp_path / "follow.db")


@pytest.fixture
async def store(
    tmp_path: Path, provider: _Provider, hooks: _Hooks
) -> AsyncIterator[SqliteEngravaCore]:
    """A store with auto-embedding, recording hooks and the derived-records seam on."""
    opened = await open_store(
        str(tmp_path / "follow.db"),
        embedding_provider=provider,
        auto_embed=True,
        hooks=hooks,
        derive_gates=DeriveGates(enabled=True),
    )
    await opened.create_thought(thought("a"))
    hooks.seen.clear()
    hooks.derived_sources.clear()
    hooks.known = {row["thought_id"] for row in (await tables(opened))["thought"]}
    yield opened
    await opened._db.close()


@pytest.fixture
async def hooked(tmp_path: Path) -> AsyncIterator[tuple[SqliteEngravaCore, _Hooks]]:
    """A store with recording hooks and nothing else: no provider, no derivation."""
    recording = _Hooks(tmp_path / "hooked.db")
    opened = await open_store(str(tmp_path / "hooked.db"), hooks=recording)
    await opened.create_thought(thought("a"))
    recording.seen.clear()
    yield opened, recording
    await opened._db.close()


def _new_ids(contents: Tables, known: set[object]) -> list[object]:
    """The thought ids ``contents`` holds beyond ``known`` (the seed and its derived child)."""
    return [row["thought_id"] for row in contents["thought"] if row["thought_id"] not in known]


def _lineage_ids(contents: Tables) -> list[object]:
    """The ids of the ``SUPERSEDES`` edges in ``contents``."""
    return [
        row["edge_id"] for row in contents["edge"] if row["edge_type"] == EdgeType.SUPERSEDES.value
    ]


class TestAtTheTopLevel:
    """The follow-up runs after the commit, as it does for ``create_thought``."""

    async def test_on_store_runs_once_for_the_successor_after_the_commit(
        self, store: SqliteEngravaCore, hooks: _Hooks
    ) -> None:
        result = await store.supersede_thought("a", thought("b"), at=AT)

        assert [seen_id for seen_id, _ in hooks.seen] == ["b"]
        committed = hooks.seen[0][1]
        assert "b" in _new_ids(committed, hooks.known)
        assert _lineage_ids(committed) == [result.lineage.edge_id]

    async def test_on_store_sees_the_supersession_committed_even_when_nothing_embeds(
        self, hooked: tuple[SqliteEngravaCore, _Hooks]
    ) -> None:
        """Embedding commits on its own; with none, the commit before the hook is the call's."""
        store, recording = hooked

        result = await store.supersede_thought("a", thought("b"), at=AT)

        assert [seen_id for seen_id, _ in recording.seen] == ["b"]
        assert _lineage_ids(recording.seen[0][1]) == [result.lineage.edge_id]

    async def test_the_successor_is_embedded_and_the_predecessor_is_not_touched(
        self, store: SqliteEngravaCore
    ) -> None:
        before = await store.get_embedding("a")

        await store.supersede_thought("a", thought("b"), at=AT)

        assert await store.get_embedding("b") is not None
        assert await store.get_embedding("a") == before

    async def test_derived_records_are_made_from_the_successor_after_the_commit(
        self, store: SqliteEngravaCore, hooks: _Hooks, tmp_path: Path
    ) -> None:
        await store.supersede_thought("a", thought("b"), at=AT)

        assert hooks.derived_sources == ["b"]
        committed = await committed_tables(tmp_path / "follow.db")
        derived = [i for i in _new_ids(committed, hooks.known) if i != "b"]
        assert len(derived) == 1
        provenance = [
            (row["from_thought_id"], row["to_thought_id"])
            for row in committed["edge"]
            if row["edge_type"] == EdgeType.DERIVED_FROM.value and row["to_thought_id"] == "b"
        ]
        assert provenance == [(derived[0], "b")]

    async def test_a_failing_provider_leaves_the_supersession_durable_and_raises_its_error(
        self,
        store: SqliteEngravaCore,
        provider: _Provider,
        hooks: _Hooks,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        provider.failing = True

        with (
            caplog.at_level(logging.WARNING, logger="engrava"),
            pytest.raises(RuntimeError, match="embedding provider is down") as raised,
        ):
            await store.supersede_thought("a", thought("b"), at=AT)

        assert raised.value is provider.raised[0]
        assert any("Auto-embed failed for thought b" in record.message for record in caplog.records)
        committed = await committed_tables(tmp_path / "follow.db")
        assert "b" in _new_ids(committed, hooks.known)
        assert len(_lineage_ids(committed)) == 1
        old = next(row for row in committed["thought"] if row["thought_id"] == "a")
        assert old["valid_until"] == AT
        assert await store.get_embedding("b") is None

    async def test_in_strict_mode_the_failure_is_the_typed_error_with_the_providers_as_cause(
        self, tmp_path: Path, provider: _Provider
    ) -> None:
        strict = await open_store(
            str(tmp_path / "strict.db"),
            embedding_provider=provider,
            auto_embed=True,
            require_embedding=True,
        )
        try:
            await strict.create_thought(thought("a"))
            provider.failing = True

            with pytest.raises(EmbeddingGenerationError) as raised:
                await strict.supersede_thought("a", thought("b"), at=AT)

            assert raised.value.__cause__ is provider.raised[0]
            committed = await committed_tables(tmp_path / "strict.db")
            assert [row["thought_id"] for row in committed["thought"]] == ["a", "b"]
            assert len(_lineage_ids(committed)) == 1
        finally:
            await strict._db.close()

    async def test_a_failing_on_store_hook_leaves_the_supersession_durable(
        self, store: SqliteEngravaCore, hooks: _Hooks, tmp_path: Path
    ) -> None:
        hooks.fail_on_store = True

        with pytest.raises(RuntimeError, match="on_store is down"):
            await store.supersede_thought("a", thought("b"), at=AT)

        committed = await committed_tables(tmp_path / "follow.db")
        assert "b" in _new_ids(committed, hooks.known)
        assert len(_lineage_ids(committed)) == 1


class TestInsideACallersWindow:
    """The follow-up runs before the caller commits, and derivation does not run."""

    async def test_embedding_and_on_store_run_before_the_window_commits(
        self, store: SqliteEngravaCore, hooks: _Hooks, tmp_path: Path
    ) -> None:
        before = await committed_tables(tmp_path / "follow.db")

        async with store.suspend_auto_commit():
            await store.supersede_thought("a", thought("b"), at=AT)

            assert [seen_id for seen_id, _ in hooks.seen] == ["b"]
            assert hooks.seen[0][1] == before
            assert await store.get_embedding("b") is not None

        assert "b" in _new_ids(await committed_tables(tmp_path / "follow.db"), hooks.known)

    async def test_derivation_does_not_run(
        self, store: SqliteEngravaCore, hooks: _Hooks, tmp_path: Path
    ) -> None:
        async with store.suspend_auto_commit():
            await store.supersede_thought("a", thought("b"), at=AT)

        assert hooks.derived_sources == []
        committed = await committed_tables(tmp_path / "follow.db")
        assert _new_ids(committed, hooks.known) == ["b"]

    async def test_a_follow_up_error_that_escapes_the_window_leaves_no_supersession(
        self, store: SqliteEngravaCore, provider: _Provider, tmp_path: Path
    ) -> None:
        before = await committed_tables(tmp_path / "follow.db")
        provider.failing = True

        with pytest.raises(RuntimeError, match="embedding provider is down"):
            async with store.suspend_auto_commit():
                await store.supersede_thought("a", thought("b"), at=AT)

        assert await committed_tables(tmp_path / "follow.db") == before
        assert await tables(store) == before

    async def test_a_follow_up_error_the_caller_catches_leaves_the_supersession_committed(
        self, store: SqliteEngravaCore, provider: _Provider, hooks: _Hooks, tmp_path: Path
    ) -> None:
        provider.failing = True

        async with store.suspend_auto_commit():
            with pytest.raises(RuntimeError, match="embedding provider is down"):
                await store.supersede_thought("a", thought("b"), at=AT)

        committed = await committed_tables(tmp_path / "follow.db")
        assert "b" in _new_ids(committed, hooks.known)
        assert len(_lineage_ids(committed)) == 1
        old = next(row for row in committed["thought"] if row["thought_id"] == "a")
        assert old["valid_until"] == AT


@pytest.fixture
async def preparing() -> AsyncIterator[_Preparing]:
    """A journal-enabled store with a replaceable pre-insert seam and one stored thought."""
    conn = await connect()
    opened = _Preparing(conn, journal_enabled=True)
    await opened.ensure_schema()
    await opened.create_thought(thought("a"))
    await opened.create_thought(thought("x"))
    opened.runs = 0
    opened.lock_depths.clear()
    yield opened
    await conn.close()


class TestPreparation:
    """The successor goes through the pre-insert seam once, before the write lock."""

    async def test_an_enrichment_the_seam_makes_is_what_is_stored(
        self, preparing: _Preparing
    ) -> None:
        async def enrich(candidate: ThoughtRecord) -> ThoughtRecord:
            return _changed(candidate, metadata={"enriched": True})

        preparing.prepare = enrich

        result = await preparing.supersede_thought("a", thought("b"), at=AT)

        stored = await preparing.get_thought("b")
        assert stored is not None
        assert stored.metadata == {"enriched": True}
        assert result.successor.metadata == {"enriched": True}

    async def test_it_runs_once_and_outside_the_write_lock(self, preparing: _Preparing) -> None:
        await preparing.supersede_thought("a", thought("b"), at=AT)

        assert preparing.runs == 1
        assert preparing.lock_depths == [0]

    async def test_it_runs_once_for_a_call_that_is_then_refused(
        self, preparing: _Preparing
    ) -> None:
        with pytest.raises(SupersessionError):
            await preparing.supersede_thought("a", thought("x"), at=AT)

        assert preparing.runs == 1

    async def test_a_seam_that_rejects_stops_the_call_before_any_write(
        self, preparing: _Preparing
    ) -> None:
        async def reject(candidate: ThoughtRecord) -> ThoughtRecord:
            message = f"{candidate.thought_id} is not acceptable"
            raise ValueError(message)

        preparing.prepare = reject
        before = await tables(preparing)

        with pytest.raises(ValueError, match="b is not acceptable"):
            await preparing.supersede_thought("a", thought("b"), at=AT)

        assert await tables(preparing) == before

    @pytest.mark.parametrize(
        ("changes", "reason"),
        [
            ({"thought_id": "x"}, "successor_exists"),
            ({"thought_id": "a"}, "self_supersession"),
            ({"valid_from": "2026-02-01T00:00:00+00:00"}, "successor_valid_from_mismatch"),
            ({"valid_until": "2026-02-01T00:00:00+00:00"}, "successor_interval_inverted"),
        ],
        ids=["id-of-another-thought", "id-of-the-predecessor", "other-start", "ends-early"],
    )
    async def test_the_checks_are_made_on_the_record_the_seam_returned(
        self, preparing: _Preparing, changes: dict[str, object], reason: str
    ) -> None:
        async def change(candidate: ThoughtRecord) -> ThoughtRecord:
            return _changed(candidate, **changes)

        preparing.prepare = change
        before = await tables(preparing)

        with pytest.raises(SupersessionError) as raised:
            await preparing.supersede_thought("a", thought("b"), at=AT)

        assert raised.value.reason == reason
        assert await tables(preparing) == before
