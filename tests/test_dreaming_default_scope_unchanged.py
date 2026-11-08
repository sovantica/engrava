"""A store that uses only the default scope consolidates exactly as it did before scopes.

``tests/data/dreaming_default_scope_run.json`` records two consecutive consolidation
runs over a fixed default-scope corpus, taken from the code as it stood before dreaming
worked one scope partition at a time, except for the reflection centroids and what follows from
them: the fixture's vectors are not unit length (their third component is ``0.1 * index``), and a
centroid is the normalised mean of unit-length members, so the centroids recorded here, and what a
second run does with them, follow that rule (for unit-length vectors it changes nothing). Random
ids and the wall clock are frozen while the run is recorded and while it is compared, so nothing
is left out of the comparison:
every field of each run's result; every thought, reflection ids, timestamps, priorities
and the whole reflection content included (member excerpts, temporal span and
``created_at`` among them); every edge with its id; and every reflection centroid. A
change to how a default-scope run promotes, links, clusters, hashes, builds or reports
shows up here. The one field the run gained, ``partitions``, is not part of the record.
"""

from __future__ import annotations

import contextlib
import datetime
import json
import math
import struct
import uuid
from pathlib import Path
from typing import TYPE_CHECKING
from unittest import mock

import aiosqlite
import pytest

from engrava import SqliteEngravaCore
from engrava.config import DreamingConfig, DreamingGates, EdgeCreationConfig
from engrava.domain.enums import LifecycleStatus, Priority, ThoughtType
from engrava.domain.models.thought import ThoughtRecord
from engrava.extensions.dreaming import DreamingExtension

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator

GOLDEN_PATH = Path(__file__).parent / "data" / "dreaming_default_scope_run.json"

_TOPICS = {
    "violin": [
        "practised violin pieces in the morning",
        "played violin scales after breakfast",
        "recorded violin etudes for my teacher",
        "tuned the violin strings before lesson",
    ],
    "garden": [
        "planted tomato seedlings along the fence",
        "watered the tomato garden at dawn",
        "pruned the tomato vines in the garden",
        "harvested tomato fruit from the garden bed",
    ],
    "misc": ["bought a new bicycle helmet yesterday", "booked train tickets to the coast"],
}
_ANGLE = {"violin": 0.0, "garden": 90.0, "misc": 45.0}
_RESULT_FIELDS = (
    "candidates_evaluated",
    "promoted_count",
    "promoted_ids",
    "skipped_gate_count",
    "edges_created",
    "reflections_created",
    "promotion_capped",
    "orphans_retired",
    "flat_signals",
)


_REAL_DATETIME = datetime.datetime
_INSTANT = _REAL_DATETIME(2030, 1, 1, 12, 0, 0, tzinfo=datetime.UTC)


class _InstanceOfTheRealClass(type):
    """Make the frozen class stand in for ``datetime.datetime`` in ``isinstance`` checks."""

    def __instancecheck__(cls, instance: object) -> bool:
        return isinstance(instance, _REAL_DATETIME)

    def __subclasscheck__(cls, subclass: type) -> bool:
        return issubclass(subclass, _REAL_DATETIME)


class _FrozenDatetime(_REAL_DATETIME, metaclass=_InstanceOfTheRealClass):
    """``datetime.datetime`` whose ``now()`` is always the same instant."""

    @classmethod
    def now(cls, tz: datetime.tzinfo | None = None) -> datetime.datetime:
        return _INSTANT if tz is None else _INSTANT.astimezone(tz)


@contextlib.contextmanager
def frozen_ids_and_clock() -> Iterator[None]:
    """Freeze ``uuid.uuid4`` to a counter and ``datetime.datetime.now`` to one instant.

    The clock does not advance: the number of clock reads is not part of the contract,
    only what they stamp. Ids come from a counter, so the same sequence of draws gives the
    same ids on any tree that draws in the same order.
    """
    counter = iter(range(1, 10_000))

    def next_id() -> uuid.UUID:
        return uuid.UUID(int=next(counter))

    with (
        mock.patch.object(uuid, "uuid4", next_id),
        mock.patch.object(datetime, "datetime", _FrozenDatetime),
    ):
        yield


def _vector(topic: str, index: int) -> list[float]:
    angle = math.radians(_ANGLE[topic] + 3.0 * index)
    return [math.cos(angle), math.sin(angle), 0.1 * index, 0.0]


async def _fill(store: SqliteEngravaCore) -> None:
    position = 0
    for topic, lines in _TOPICS.items():
        for index, text in enumerate(lines):
            thought_id = f"{topic}-{index}"
            await store.create_thought(
                ThoughtRecord(
                    thought_id=thought_id,
                    thought_type=ThoughtType.OBSERVATION,
                    essence=text[:40],
                    content="[USER] I " + text,
                    priority=Priority.P3,
                    lifecycle_status=LifecycleStatus.ACTIVE,
                    created_cycle=position % 3,
                    updated_cycle=2 + position,
                    created_at=f"2029-12-{1 + position:02d}T08:00:00+00:00",
                    source="test",
                    confirmation_count=(position * 7) % 5,
                    confidence=0.5 + 0.05 * (position % 6),
                    metadata={"source": {"is_self": False, "confidence": "high"}},
                )
            )
            await store.store_embedding(thought_id, _vector(topic, index), model_name="golden")
            position += 1


def _extension(algorithm: str) -> DreamingExtension:
    return DreamingExtension(
        config=DreamingConfig(
            enabled=True,
            promote_threshold=0.2,
            max_p1_fraction=0.5,
            candidates_limit=50,
            gates=DreamingGates(
                min_age_cycles=1,
                allow_zero_confirmation=True,
                max_promoted_per_run=4,
                min_cluster_size=3,
                cluster_algorithm=algorithm,  # type: ignore[arg-type]
                cluster_similarity_threshold=0.9,
                clustering_min_new_candidates=0,
                cold_start_clustering=True,
                cluster_quality_gating_enabled=False,
            ),
            edges=EdgeCreationConfig(enabled=True, top_k=2, min_similarity=0.5),
        )
    )


async def fingerprint(store: SqliteEngravaCore, algorithm: str) -> dict[str, object]:
    """Run two consolidations over the fixed corpus and describe everything they did."""
    with frozen_ids_and_clock():
        await _fill(store)
        extension = _extension(algorithm)
        results = [await extension.run_consolidation(store, current_cycle=c) for c in (10, 20)]
        thoughts = await store.list_thoughts(limit=100)
        edges = await store.list_edges(limit=1000)
        centroids: dict[str, str] = {}
        for thought in thoughts:
            embedding = await store.get_embedding(thought.thought_id)
            if embedding is not None:
                values = struct.unpack(f"{embedding.dimension}f", embedding.vector_blob)
                centroids[thought.thought_id] = ",".join(f"{value:.9g}" for value in values)

    runs = []
    for result in results:
        record: dict[str, object] = {field: getattr(result, field) for field in _RESULT_FIELDS}
        record["p1_fraction_after"] = round(result.p1_fraction_after, 9)
        record["active_signal_weights"] = {
            k: round(v, 9) for k, v in result.active_signal_weights.items()
        }
        record["scores"] = {k: round(v, 9) for k, v in sorted(result.scores.items())}
        runs.append(record)
    return {
        "runs": runs,
        "thoughts": [
            t.model_dump(mode="json") for t in sorted(thoughts, key=lambda t: t.thought_id)
        ],
        "edges": [e.model_dump(mode="json") for e in sorted(edges, key=lambda e: e.edge_id)],
        "embeddings": centroids,
    }


@pytest.fixture
async def store() -> AsyncIterator[SqliteEngravaCore]:
    db = await aiosqlite.connect(":memory:")
    db.row_factory = aiosqlite.Row
    s = SqliteEngravaCore(db=db)
    await s.ensure_schema()
    try:
        yield s
    finally:
        await db.close()


@pytest.mark.parametrize("algorithm", ["agglomerative", "lpa"])
async def test_a_default_scope_run_is_what_it_was_before_partitioning(
    store: SqliteEngravaCore, algorithm: str
) -> None:
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))

    live = json.loads(json.dumps(await fingerprint(store, algorithm)))

    assert live == golden[algorithm]
    kinds = {t["thought_type"] for t in golden[algorithm]["thoughts"]}
    assert "REFLECTION" in kinds, "the golden corpus must make a reflection"
    assert golden[algorithm]["edges"], "the golden corpus must make dream edges"
    reflection = next(t for t in golden[algorithm]["thoughts"] if t["thought_type"] == "REFLECTION")
    content = json.loads(reflection["content"])
    assert content["member_excerpts"], "the golden must pin the member excerpts"
    assert content["temporal_span"]["min_created_at"].startswith("2029-12-")
    assert content["created_at"] == _INSTANT.isoformat()
