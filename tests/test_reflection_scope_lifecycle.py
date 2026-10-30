"""A reflection lives in one scope: the orphan sweep and the centroid rebinding respect it.

A REFLECTION carries its scope in ``metadata["scope"]`` (absent is the default
scope). Two later steps read its members, and both count a member only while it
sits in the reflection's scope:

* the orphan sweep (``retire_orphan_reflections``) retires a reflection with no
  live member, where live means ACTIVE **and** in the reflection's scope;
* the centroid rebinding (after a member is re-embedded) averages only the
  members in the reflection's scope.
"""

from __future__ import annotations

import logging
import struct
from typing import TYPE_CHECKING

import aiosqlite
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
from engrava.domain.models.edge import EdgeRecord
from engrava.domain.models.thought import MetadataValue, ThoughtRecord
from engrava.extensions.dreaming import DreamingExtension
from engrava.infrastructure.sqlite.centroid import CENTROID_MODEL_NAME, compute_centroid

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

_VECTORS = {"one": [1.0, 0.0], "two": [0.0, 1.0], "down": [0.0, -1.0]}


def _embed(text: str) -> list[float]:
    """Map the first keyword found to a two-dimensional vector."""
    for keyword, vector in _VECTORS.items():
        if keyword in text.lower():
            return list(vector)
    return [1.0, 1.0]


@pytest.fixture
async def store(tmp_path: Path) -> AsyncIterator[SqliteEngravaCore]:
    """A store that embeds a thought's content when it is written or changed."""
    db = await aiosqlite.connect(str(tmp_path / "reflection-scope.db"))
    db.row_factory = aiosqlite.Row
    provider = CallbackProvider(callback=_embed, dimension=2, model_name="two-d")
    s = SqliteEngravaCore(db=db, embedding_provider=provider, auto_embed=True)
    await s.ensure_schema()
    try:
        yield s
    finally:
        await db.close()


def _member(thought_id: str, scope: str | None, *, content: str = "one") -> ThoughtRecord:
    metadata: dict[str, MetadataValue] = {} if scope is None else {"scope": scope}
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence=content,
        content=content,
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
        metadata=metadata,
    )


def _reflection(
    thought_id: str,
    scope: str | None,
    *,
    priority: Priority = Priority.P2,
    pinned: bool = False,
) -> ThoughtRecord:
    metadata: dict[str, MetadataValue] = {} if scope is None else {"scope": scope}
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.REFLECTION,
        essence=f"REFLECTION [{thought_id}]",
        content="{}",
        priority=priority,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source=f"dreaming:{thought_id}",
        source_type=KnowledgeSource.DREAMING,
        pinned=pinned,
        metadata=metadata,
    )


async def _consolidate(
    store: SqliteEngravaCore,
    reflection: ThoughtRecord,
    members: list[ThoughtRecord],
) -> None:
    """Store the members, the reflection, its lineage edges and its centroid."""
    for member in members:
        await store.create_thought(member)
    await store.create_thought(reflection)
    for member in members:
        await store.create_edge(
            EdgeRecord(
                edge_id=f"{reflection.thought_id}-{member.thought_id}",
                from_thought_id=reflection.thought_id,
                to_thought_id=member.thought_id,
                edge_type=EdgeType.CONSOLIDATED_FROM,
                weight=1.0,
                created_cycle=0,
                source=KnowledgeSource.DREAMING,
            )
        )
    vectors = [_embed(member.content) for member in members]
    await store.store_embedding(
        reflection.thought_id, compute_centroid(vectors), model_name=CENTROID_MODEL_NAME
    )


async def _status(store: SqliteEngravaCore, thought_id: str) -> str:
    cursor = await store._db.execute(
        "SELECT lifecycle_status FROM thought WHERE thought_id = ?", (thought_id,)
    )
    row = await cursor.fetchone()
    assert row is not None
    return str(row["lifecycle_status"])


async def _move(store: SqliteEngravaCore, thought_id: str, scope: str | None) -> None:
    metadata: dict[str, MetadataValue] = {} if scope is None else {"scope": scope}
    await store.update_thought(thought_id, metadata=metadata)


class TestTheOrphanSweepCountsOnlyMembersInTheReflectionsScope:
    async def test_a_reflection_whose_members_all_moved_to_another_scope_is_retired(
        self, store: SqliteEngravaCore
    ) -> None:
        await _consolidate(
            store, _reflection("r", "a"), [_member("m1", "a"), _member("m2", "a", content="two")]
        )
        assert await store.retire_orphan_reflections() == 0
        await _move(store, "m1", "b")
        await _move(store, "m2", "b")

        retired = await store.retire_orphan_reflections()

        assert retired == 1
        assert await _status(store, "r") == "ARCHIVED"

    async def test_one_member_still_in_scope_keeps_it(self, store: SqliteEngravaCore) -> None:
        await _consolidate(
            store, _reflection("r", "a"), [_member("m1", "a"), _member("m2", "a", content="two")]
        )
        await _move(store, "m2", "b")

        assert await store.retire_orphan_reflections() == 0
        assert await _status(store, "r") == "ACTIVE"

    async def test_a_member_that_left_every_scope_is_not_in_the_reflections(
        self, store: SqliteEngravaCore
    ) -> None:
        """Moving into the default scope leaves a named scope as much as any other move."""
        await _consolidate(store, _reflection("r", "a"), [_member("m1", "a")])
        await _move(store, "m1", None)

        assert await store.retire_orphan_reflections() == 1

    async def test_a_legacy_default_reflection_whose_members_sit_in_other_scopes_is_retired(
        self, store: SqliteEngravaCore
    ) -> None:
        await _consolidate(
            store, _reflection("legacy", None), [_member("m1", "a"), _member("m2", "b")]
        )

        retired = await store.retire_orphan_reflections()

        assert retired == 1
        assert await _status(store, "legacy") == "ARCHIVED"

    async def test_a_mixed_legacy_reflection_with_a_live_default_member_stays(
        self, store: SqliteEngravaCore
    ) -> None:
        await _consolidate(
            store,
            _reflection("legacy", None),
            [_member("m1", None), _member("m2", "a"), _member("m3", "b")],
        )

        assert await store.retire_orphan_reflections() == 0
        assert await _status(store, "legacy") == "ACTIVE"

    async def test_a_mixed_legacy_reflection_is_retired_once_its_default_member_dies(
        self, store: SqliteEngravaCore
    ) -> None:
        await _consolidate(
            store, _reflection("legacy", None), [_member("m1", None), _member("m2", "a")]
        )
        await store.update_thought("m1", lifecycle_status=LifecycleStatus.ARCHIVED)

        assert await store.retire_orphan_reflections() == 1

    @pytest.mark.parametrize(
        ("priority", "pinned"),
        [(Priority.P1, False), (Priority.P2, True)],
        ids=["protected-priority", "pinned"],
    )
    async def test_a_protected_reflection_is_never_retired(
        self, store: SqliteEngravaCore, priority: Priority, pinned: bool
    ) -> None:
        await _consolidate(
            store, _reflection("r", "a", priority=priority, pinned=pinned), [_member("m1", "a")]
        )
        await _move(store, "m1", "b")

        assert await store.retire_orphan_reflections() == 0
        assert await _status(store, "r") == "ACTIVE"

    async def test_members_that_left_active_still_retire_it_as_before(
        self, store: SqliteEngravaCore
    ) -> None:
        await _consolidate(store, _reflection("r", "a"), [_member("m1", "a")])
        await store.update_thought("m1", lifecycle_status=LifecycleStatus.ARCHIVED)

        assert await store.retire_orphan_reflections() == 1

    async def test_a_retired_reflection_can_be_restored(self, store: SqliteEngravaCore) -> None:
        await _consolidate(store, _reflection("r", "a"), [_member("m1", "a")])
        await _move(store, "m1", "b")
        await store.retire_orphan_reflections()

        await store.restore_thought("r")

        assert await _status(store, "r") == "ACTIVE"

    async def test_a_consolidation_run_reports_the_scope_aware_sweep(
        self, store: SqliteEngravaCore
    ) -> None:
        await _consolidate(store, _reflection("r", "a"), [_member("m1", "a")])
        await _move(store, "m1", "b")
        extension = DreamingExtension(
            config=DreamingConfig(
                enabled=True,
                promote_threshold=1.0,
                gates=DreamingGates(enable_reflections=False),
                edges=EdgeCreationConfig(enabled=False),
            )
        )

        result = await extension.run_consolidation(store, current_cycle=5)

        assert result.orphans_retired == 1
        assert await _status(store, "r") == "ARCHIVED"


async def _centroid(store: SqliteEngravaCore, reflection_id: str) -> list[float]:
    cursor = await store._db.execute(
        "SELECT dimension, vector_blob FROM embedding "
        "WHERE owner_type = 'THOUGHT' AND owner_id = ?",
        (reflection_id,),
    )
    row = await cursor.fetchone()
    assert row is not None
    return list(struct.unpack(f"{int(row['dimension'])}f", row["vector_blob"]))


class TestTheCentroidIsReboundFromMembersInScopeOnly:
    async def _two_member_reflection(self, store: SqliteEngravaCore) -> None:
        await _consolidate(
            store, _reflection("r", "a"), [_member("m1", "a"), _member("m2", "a", content="two")]
        )
        assert await _centroid(store, "r") == pytest.approx([0.7071068, 0.7071068])

    async def test_a_member_moved_away_and_re_embedded_no_longer_moves_the_centroid(
        self, store: SqliteEngravaCore
    ) -> None:
        await self._two_member_reflection(store)

        await store.update_thought("m2", essence="down", content="down", metadata={"scope": "b"})

        assert await _centroid(store, "r") == pytest.approx([1.0, 0.0])

    async def test_the_result_does_not_depend_on_the_moved_members_new_vector(
        self, store: SqliteEngravaCore
    ) -> None:
        await self._two_member_reflection(store)

        await store.update_thought("m2", essence="one", content="one", metadata={"scope": "b"})

        assert await _centroid(store, "r") == pytest.approx([1.0, 0.0])

    async def test_with_no_member_left_in_scope_the_centroid_is_left_as_it_was(
        self, store: SqliteEngravaCore
    ) -> None:
        await self._two_member_reflection(store)
        await store.update_thought("m2", essence="down", content="down", metadata={"scope": "b"})
        before = await _centroid(store, "r")

        await store.update_thought("m1", essence="down", content="down", metadata={"scope": "b"})

        assert await _centroid(store, "r") == before == pytest.approx([1.0, 0.0])

    async def test_an_in_scope_member_still_moves_it(self, store: SqliteEngravaCore) -> None:
        """Control: the rebinding itself still follows a member that stays in scope."""
        await self._two_member_reflection(store)

        await store.update_thought("m2", essence="down", content="down")

        assert await _centroid(store, "r") == pytest.approx([0.7071068, -0.7071068], abs=1e-6)

    async def test_a_default_scope_reflection_follows_its_default_members_only(
        self, store: SqliteEngravaCore
    ) -> None:
        await _consolidate(
            store,
            _reflection("legacy", None),
            [_member("m1", None), _member("m2", "a", content="two")],
        )
        assert await _centroid(store, "legacy") == pytest.approx([0.7071068, 0.7071068])

        await store.update_thought("m2", essence="down", content="down")

        assert await _centroid(store, "legacy") == pytest.approx([1.0, 0.0])


# ---------------------------------------------------------------------------
# Scopes that SQLite reads alike, or reads where Python cannot
# ---------------------------------------------------------------------------


async def _set_document(
    store: SqliteEngravaCore, thought_id: str, document: str, *, as_blob: bool = False
) -> None:
    """Store ``document`` as the thought's ``metadata_json`` by raw SQL (the API refuses it)."""
    value: str | bytes = document.encode() if as_blob else document
    await store._db.execute(
        "UPDATE thought SET metadata_json = ? WHERE thought_id = ?", (value, thought_id)
    )
    await store._db.commit()


_NUL_TAIL = '{"scope": "a"}\x00junk'
_PAST_THE_DIGIT_LIMIT = '{"scope": "a", "n": ' + "9" * 5000 + "}"

_NUMERIC_SCOPES = [
    pytest.param("1.0000000000000002", "1.0", id="one-plus-an-ulp-vs-one"),
    pytest.param("-0.0", "0.0", id="negative-zero-vs-zero"),
    pytest.param("9223372036854775808", "9223372036854775809", id="two-integers-past-int64"),
    pytest.param("1", "true", id="one-vs-true"),
]


class TestAMembersKeyComesFromItsDecodedDocument:
    """The sweep and the rebinding read a member's scope in Python, never from SQLite's value."""

    @pytest.mark.parametrize(("reflection_scope", "member_scope"), _NUMERIC_SCOPES)
    async def test_a_member_whose_number_differs_by_a_digit_no_longer_keeps_the_reflection(
        self, store: SqliteEngravaCore, reflection_scope: str, member_scope: str
    ) -> None:
        await _consolidate(store, _reflection("r", None), [_member("m", None)])
        await _set_document(store, "r", '{"scope": ' + reflection_scope + "}")
        await _set_document(store, "m", '{"scope": ' + member_scope + "}")

        assert await store.retire_orphan_reflections() == 1
        assert await _status(store, "r") == "ARCHIVED"

    @pytest.mark.parametrize(("reflection_scope", "member_scope"), _NUMERIC_SCOPES)
    async def test_the_same_number_keeps_it(
        self, store: SqliteEngravaCore, reflection_scope: str, member_scope: str
    ) -> None:
        del member_scope
        await _consolidate(store, _reflection("r", None), [_member("m", None)])
        await _set_document(store, "r", '{"scope": ' + reflection_scope + "}")
        await _set_document(store, "m", '{"scope": ' + reflection_scope + "}")

        assert await store.retire_orphan_reflections() == 0
        assert await _status(store, "r") == "ACTIVE"

    @pytest.mark.parametrize("document", [_NUL_TAIL, _PAST_THE_DIGIT_LIMIT], ids=["nul", "digits"])
    @pytest.mark.parametrize("as_blob", [False, True], ids=["text", "blob"])
    async def test_a_member_python_cannot_decode_refuses_the_sweep(
        self, store: SqliteEngravaCore, document: str, as_blob: bool
    ) -> None:
        """SQLite reads scope ``a`` in the TEXT form; the document is a damaged record.

        The sweep used to count the member as another scope's and retire the reflection. It
        raises instead, naming the member, and archives nothing.
        """
        await _consolidate(store, _reflection("r", "a"), [_member("m", "a")])
        await _set_document(store, "m", document, as_blob=as_blob)

        with pytest.raises(CorruptRecordError) as caught:
            await store.retire_orphan_reflections()

        assert (caught.value.record_kind, caught.value.record_id) == ("thought", "m")
        assert await _status(store, "r") == "ACTIVE"

    @pytest.mark.parametrize(("reflection_scope", "member_scope"), _NUMERIC_SCOPES)
    async def test_the_centroid_ignores_a_member_whose_number_differs(
        self, store: SqliteEngravaCore, reflection_scope: str, member_scope: str
    ) -> None:
        await _consolidate(
            store,
            _reflection("r", None),
            [_member("m1", None), _member("m2", None, content="two")],
        )
        await _set_document(store, "r", '{"scope": ' + reflection_scope + "}")
        await _set_document(store, "m1", '{"scope": ' + member_scope + "}")
        await _set_document(store, "m2", '{"scope": ' + reflection_scope + "}")

        await store.update_thought("m2", essence="down", content="down")

        assert await _centroid(store, "r") == pytest.approx([0.0, -1.0])

    @pytest.mark.parametrize("document", [_NUL_TAIL, _PAST_THE_DIGIT_LIMIT], ids=["nul", "digits"])
    async def test_the_rebind_skips_a_member_python_cannot_decode_and_says_so(
        self,
        store: SqliteEngravaCore,
        document: str,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """The centroid used to leave the member out. The update has succeeded, so the rebind
        that follows it writes no centroid and logs one WARNING naming the member."""
        await _consolidate(
            store,
            _reflection("r", "a"),
            [_member("m1", "a"), _member("m2", "a", content="two")],
        )
        before = await _centroid(store, "r")
        await _set_document(store, "m2", document)

        with caplog.at_level(logging.WARNING, logger="engrava.infrastructure.sqlite.engrava_core"):
            updated = await store.update_thought("m1", essence="one", content="one again")

        assert updated.content == "one again"
        assert await _centroid(store, "r") == pytest.approx(before)
        [message] = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
        assert "'m2'" in message
