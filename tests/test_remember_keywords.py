"""``remember`` takes the thought's type, priority, status and source.

``remember(text, *, thought_type=OBSERVATION, priority=P2, lifecycle_status=ACTIVE,
source="agent", metadata=None, deduplicate=False)`` is the decided shape. A thought
stored on the short path is an ``OBSERVATION``, the type default dreaming promotes
and clusters, so a memory stored with one call takes part in consolidation without
the caller building a record. These tests pin:

* the defaults, and that each keyword sets its field (an enum member or its string
  value), with a refused value leaving the store untouched;
* that the keywords are keyword-only;
* that a deduplication hit returns the stored row unchanged apart from its
  confirmation count;
* that the store, the protocol and the read-only view declare the same parameters,
  and that the view still refuses a call that passes every keyword;
* that two stored-by-default thoughts are promoted and consolidated under a dreaming
  configuration that leaves both type allowlists at their defaults;
* that ``engrava remember`` uses the same defaults and still honours ``--type`` and
  ``--priority``.
"""

from __future__ import annotations

import inspect
import sqlite3
from typing import TYPE_CHECKING, Any

import aiosqlite
import pytest
from click.testing import CliRunner
from pydantic import ValidationError

from engrava import (
    LifecycleStatus,
    Priority,
    ReadOnlyViolationError,
    SqliteEngravaCore,
    ThoughtType,
)
from engrava.cli.main import cli
from engrava.config import DreamingConfig, DreamingGates, EdgeCreationConfig
from engrava.domain.protocols.engrava_core import EngravaCoreProtocol
from engrava.extensions.dreaming import DreamingExtension
from engrava.infrastructure.read_only_store import ReadOnlyEngrava

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from pathlib import Path

_REMEMBER_KEYWORDS = (
    "thought_type",
    "priority",
    "lifecycle_status",
    "source",
    "metadata",
    "deduplicate",
)


@pytest.fixture
async def store() -> AsyncIterator[SqliteEngravaCore]:
    """Return an empty schema-applied in-memory store.

    Yields:
        A :class:`SqliteEngravaCore` over an in-memory database.
    """
    conn = await aiosqlite.connect(":memory:")
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA foreign_keys = ON")
    core = SqliteEngravaCore(conn)
    await core.ensure_schema()
    yield core
    await conn.close()


# ---------------------------------------------------------------------------
# The defaults
# ---------------------------------------------------------------------------


class TestDefaults:
    """A bare ``remember(text)`` is an ``ACTIVE`` ``OBSERVATION`` at ``P2``."""

    async def test_a_bare_call_stores_an_active_p2_observation_from_the_agent(
        self, store: SqliteEngravaCore
    ) -> None:
        text = "The user prefers concise answers."

        stored = await store.remember(text)

        # The persisted row first, then the returned record.
        row = await store.get_thought(stored.thought_id)
        assert row is not None
        assert (
            row.thought_type,
            row.priority,
            row.lifecycle_status,
            row.source,
            row.created_cycle,
            row.updated_cycle,
            row.essence,
            row.content,
        ) == (
            ThoughtType.OBSERVATION,
            Priority.P2,
            LifecycleStatus.ACTIVE,
            "agent",
            0,
            0,
            text,
            text,
        )
        assert stored.thought_type is ThoughtType.OBSERVATION
        assert stored.priority is Priority.P2

    async def test_a_long_text_still_gives_a_200_character_essence(
        self, store: SqliteEngravaCore
    ) -> None:
        text = "x" * 450

        stored = await store.remember(text)

        assert stored.essence == text[:200]
        assert stored.content == text


# ---------------------------------------------------------------------------
# Each keyword sets its field
# ---------------------------------------------------------------------------


class TestKeywordsSetTheirFields:
    """Every keyword reaches the stored row, as a member or as its string value."""

    @pytest.mark.parametrize(
        ("keyword", "value"),
        [
            ("thought_type", ThoughtType.NOTE),
            ("thought_type", ThoughtType.TASK),
            ("priority", Priority.P1),
            ("priority", Priority.P4),
            ("lifecycle_status", LifecycleStatus.CREATED),
            ("lifecycle_status", LifecycleStatus.DONE),
            ("source", "ingest-job"),
        ],
    )
    async def test_a_member_sets_its_field(
        self, store: SqliteEngravaCore, keyword: str, value: object
    ) -> None:
        kwargs: dict[str, Any] = {keyword: value}

        stored = await store.remember("keyword probe", **kwargs)

        row = await store.get_thought(stored.thought_id)
        assert row is not None
        assert getattr(row, keyword) == value
        assert getattr(stored, keyword) == value

    @pytest.mark.parametrize(
        ("keyword", "value", "expected"),
        [
            ("thought_type", "BELIEF", ThoughtType.BELIEF),
            ("priority", "P3", Priority.P3),
            ("lifecycle_status", "DONE", LifecycleStatus.DONE),
        ],
    )
    async def test_a_string_equal_to_a_member_value_is_accepted(
        self, store: SqliteEngravaCore, keyword: str, value: str, expected: object
    ) -> None:
        kwargs: dict[str, Any] = {keyword: value}

        stored = await store.remember("string keyword probe", **kwargs)

        row = await store.get_thought(stored.thought_id)
        assert row is not None
        assert getattr(row, keyword) is expected

    async def test_every_keyword_together(self, store: SqliteEngravaCore) -> None:
        stored = await store.remember(
            "all keywords at once",
            thought_type=ThoughtType.TASK,
            priority=Priority.P1,
            lifecycle_status=LifecycleStatus.CREATED,
            source="planner",
            metadata={"lang": "en"},
            deduplicate=True,
        )

        row = await store.get_thought(stored.thought_id)
        assert row is not None
        assert (row.thought_type, row.priority, row.lifecycle_status, row.source) == (
            ThoughtType.TASK,
            Priority.P1,
            LifecycleStatus.CREATED,
            "planner",
        )
        assert row.metadata == {"lang": "en"}

    @pytest.mark.parametrize(
        ("keyword", "value"),
        [
            ("thought_type", "NOT_A_TYPE"),
            ("thought_type", ""),
            ("priority", "P9"),
            ("priority", "p2"),
            ("lifecycle_status", "SLEEPING"),
            ("source", ""),
        ],
    )
    async def test_a_refused_value_raises_and_writes_nothing(
        self, store: SqliteEngravaCore, keyword: str, value: str
    ) -> None:
        kwargs: dict[str, Any] = {keyword: value}

        with pytest.raises(ValidationError):
            await store.remember("refused keyword probe", **kwargs)

        assert await store.count_thoughts() == 0


# ---------------------------------------------------------------------------
# Keyword-only
# ---------------------------------------------------------------------------


class TestKeywordsAreKeywordOnly:
    """The decided keywords cannot ride a positional argument."""

    async def test_a_second_positional_argument_is_a_type_error(
        self, store: SqliteEngravaCore
    ) -> None:
        extra: tuple[Any, ...] = (ThoughtType.NOTE,)

        with pytest.raises(TypeError):
            await store.remember("positional probe", *extra)

        assert await store.count_thoughts() == 0

    def test_every_keyword_after_text_is_keyword_only(self) -> None:
        params = inspect.signature(SqliteEngravaCore.remember).parameters

        assert [p.name for p in params.values() if p.kind is p.KEYWORD_ONLY] == list(
            _REMEMBER_KEYWORDS
        )
        positional = [
            p.name
            for p in params.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        assert positional == ["self", "text"]


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------


class TestDeduplicationKeepsTheStoredRow:
    """A deduplication hit confirms the first row; the second call's keywords are ignored."""

    async def test_a_hit_with_other_keywords_changes_only_the_confirmation_count(
        self, store: SqliteEngravaCore
    ) -> None:
        text = "The standup moved to ten o'clock."
        first = await store.remember(text, deduplicate=True)

        second = await store.remember(
            text,
            deduplicate=True,
            thought_type=ThoughtType.NOTE,
            priority=Priority.P4,
            source="another-writer",
        )

        # The stored state first, then the returned record.
        assert await store.count_thoughts() == 1
        row = await store.get_thought(first.thought_id)
        assert row is not None
        assert (row.thought_type, row.priority, row.source) == (
            ThoughtType.OBSERVATION,
            Priority.P2,
            "agent",
        )
        assert row.confirmation_count == first.confirmation_count + 1
        assert second.thought_id == first.thought_id
        assert second.thought_type is ThoughtType.OBSERVATION
        assert second.confirmation_count == first.confirmation_count + 1

    async def test_without_deduplicate_a_repeat_is_a_second_row(
        self, store: SqliteEngravaCore
    ) -> None:
        first = await store.remember("same text twice")
        second = await store.remember("same text twice", thought_type=ThoughtType.NOTE)

        assert await store.count_thoughts() == 2
        assert second.thought_id != first.thought_id
        assert (first.thought_type, second.thought_type) == (
            ThoughtType.OBSERVATION,
            ThoughtType.NOTE,
        )


# ---------------------------------------------------------------------------
# Parity: store, protocol and read-only view
# ---------------------------------------------------------------------------


def _shape(method: Callable[..., object]) -> list[tuple[str, Any, object]]:
    """Return a method's parameters as (name, kind, default), annotations left out.

    Args:
        method: The function to inspect.

    Returns:
        One tuple per parameter, in declaration order.
    """
    return [(p.name, p.kind, p.default) for p in inspect.signature(method).parameters.values()]


class TestParity:
    """The store, the protocol and the read-only view declare one ``remember``."""

    def test_the_protocol_declares_the_stores_parameters(self) -> None:
        assert _shape(EngravaCoreProtocol.remember) == _shape(SqliteEngravaCore.remember)

    def test_the_read_only_view_declares_the_stores_parameters(self) -> None:
        assert _shape(ReadOnlyEngrava.remember) == _shape(SqliteEngravaCore.remember)

    def test_the_declared_defaults_are_the_decided_ones(self) -> None:
        defaults = {
            name: default
            for name, _kind, default in _shape(SqliteEngravaCore.remember)
            if default is not inspect.Parameter.empty
        }

        assert defaults == {
            "thought_type": ThoughtType.OBSERVATION,
            "priority": Priority.P2,
            "lifecycle_status": LifecycleStatus.ACTIVE,
            "source": "agent",
            "metadata": None,
            "deduplicate": False,
        }

    async def test_the_view_refuses_a_call_that_passes_every_keyword(
        self, store: SqliteEngravaCore
    ) -> None:
        view = ReadOnlyEngrava(store)

        with pytest.raises(ReadOnlyViolationError):
            await view.remember(
                "written through the view",
                thought_type=ThoughtType.NOTE,
                priority=Priority.P3,
                lifecycle_status=LifecycleStatus.ACTIVE,
                source="viewer",
                metadata={"k": "v"},
                deduplicate=True,
            )

        assert await store.count_thoughts() == 0

    async def test_the_view_refuses_a_bare_call_too(self, store: SqliteEngravaCore) -> None:
        with pytest.raises(ReadOnlyViolationError):
            await ReadOnlyEngrava(store).remember("written through the view")

        assert await store.count_thoughts() == 0


# ---------------------------------------------------------------------------
# Default dreaming promotes and consolidates what remember() stored
# ---------------------------------------------------------------------------

#: Fixture-only gates: leave ``promote_targets`` and ``cluster_allowed_types`` at
#: their defaults and make a two-thought corpus deterministic. The type
#: allowlists are the only thing that decides whether the thoughts take part.
_FIXTURE_DREAMING = DreamingConfig(
    enabled=True,
    promote_threshold=0.0,
    max_p1_fraction=1.0,
    gates=DreamingGates(
        min_age_cycles=0,
        allow_zero_confirmation=True,
        max_promoted_per_run=50,
        enable_reflections=True,
        cluster_algorithm="agglomerative",
        min_cluster_size=2,
        cluster_quality_gating_enabled=False,
    ),
    edges=EdgeCreationConfig(enabled=False),
)

_NEAR_VECTORS = ([0.9, 0.1, 0.0], [0.88, 0.12, 0.0])


class TestDefaultDreaming:
    """Two near thoughts from ``remember()`` are promoted and consolidated."""

    def test_the_fixture_leaves_both_type_allowlists_at_their_defaults(self) -> None:
        assert _FIXTURE_DREAMING.promote_targets == "OBS_ONLY"
        assert _FIXTURE_DREAMING.gates.cluster_allowed_types == ("OBSERVATION",)

    async def test_two_remembered_thoughts_become_one_reflection(
        self, store: SqliteEngravaCore
    ) -> None:
        ids = []
        for text, vector in zip(
            ("quarterly roadmap planning in detail", "quarterly roadmap follow-up in detail"),
            _NEAR_VECTORS,
            strict=True,
        ):
            stored = await store.remember(text)
            await store.store_embedding(stored.thought_id, vector, model_name="fixture")
            ids.append(stored.thought_id)

        result = await DreamingExtension(config=_FIXTURE_DREAMING).run_consolidation(
            store, current_cycle=1
        )

        # Stored state first: one reflection that consolidates both sources.
        reflections = await store.list_thoughts(thought_type="REFLECTION")
        assert len(reflections) == 1
        for source_id in ids:
            assert await store.reflections_consolidated_from(source_id) == [
                reflections[0].thought_id
            ]
        assert (result.promoted_count, result.reflections_created) == (2, 1)

    async def test_the_same_thoughts_stored_as_notes_are_left_alone(
        self, store: SqliteEngravaCore
    ) -> None:
        for text, vector in zip(
            ("quarterly roadmap planning in detail", "quarterly roadmap follow-up in detail"),
            _NEAR_VECTORS,
            strict=True,
        ):
            stored = await store.remember(text, thought_type=ThoughtType.NOTE, priority=Priority.P3)
            await store.store_embedding(stored.thought_id, vector, model_name="fixture")

        result = await DreamingExtension(config=_FIXTURE_DREAMING).run_consolidation(
            store, current_cycle=1
        )

        assert await store.list_thoughts(thought_type="REFLECTION") == []
        assert (result.promoted_count, result.reflections_created) == (0, 0)


# ---------------------------------------------------------------------------
# The command line stores what the library stores
# ---------------------------------------------------------------------------


def _remember_from_the_shell(db: Path, *args: str) -> sqlite3.Row:
    """Run ``engrava remember`` and return the row it stored.

    Args:
        db: The database file to write.
        *args: The arguments after ``remember``.

    Returns:
        The stored ``thought`` row.
    """
    result = CliRunner().invoke(cli, ["--db", str(db), "remember", *args])
    assert result.exit_code == 0, result.output
    thought_id = result.output.splitlines()[-1]
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute("SELECT * FROM thought WHERE thought_id = ?", (thought_id,)).fetchone()
    finally:
        conn.close()
    assert row is not None
    return row


class TestCommandLine:
    """``engrava remember`` defaults to an ``OBSERVATION`` at ``P2``."""

    def test_the_defaults_are_an_observation_at_p2(self, tmp_path: Path) -> None:
        row = _remember_from_the_shell(tmp_path / "m.db", "The deploy window is Friday")

        assert (row["thought_type"], row["priority"], row["lifecycle_status"]) == (
            "OBSERVATION",
            "P2",
            "ACTIVE",
        )

    def test_the_command_keeps_its_own_source_label(self, tmp_path: Path) -> None:
        row = _remember_from_the_shell(tmp_path / "m.db", "The deploy window is Friday")

        assert (row["source"], row["source_type"]) == ("engrava-cli-remember", "EXPERIENCE")

    def test_the_command_defaults_match_the_library_defaults(self, tmp_path: Path) -> None:
        defaults = {
            name: default
            for name, _kind, default in _shape(SqliteEngravaCore.remember)
            if name in ("thought_type", "priority")
        }

        row = _remember_from_the_shell(tmp_path / "m.db", "The deploy window is Friday")

        assert (row["thought_type"], row["priority"]) == (
            defaults["thought_type"],
            defaults["priority"],
        )

    def test_type_and_priority_can_ask_for_the_old_values(self, tmp_path: Path) -> None:
        row = _remember_from_the_shell(
            tmp_path / "m.db", "The deploy window is Friday", "--type", "NOTE", "--priority", "P3"
        )

        assert (row["thought_type"], row["priority"]) == ("NOTE", "P3")

    def test_giving_only_the_type_leaves_the_priority_at_p2(self, tmp_path: Path) -> None:
        row = _remember_from_the_shell(
            tmp_path / "m.db", "The deploy window is Friday", "--type", "NOTE"
        )

        assert (row["thought_type"], row["priority"]) == ("NOTE", "P2")

    def test_giving_only_the_priority_leaves_the_type_an_observation(self, tmp_path: Path) -> None:
        row = _remember_from_the_shell(
            tmp_path / "m.db", "The deploy window is Friday", "--priority", "P3"
        )

        assert (row["thought_type"], row["priority"]) == ("OBSERVATION", "P3")
