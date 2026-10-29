"""The cohesion gate computes a scale-safe cosine and refuses what it cannot measure.

Three shapes of input used to give a wrong answer silently:

* components whose squares overflow gave ``nan``, which compares as "not low
  cohesion", so the cluster was admitted;
* components whose squares underflow gave a zero norm, so a perfectly tight
  cluster of tiny vectors scored ``0.0`` and was refused;
* vectors of two widths were scored over the shorter one while the norms used
  every component.

The cosine now divides each vector by its largest absolute component first, and
a cluster holding a non-finite component, a zero vector or two widths is
refused: ``nan`` score, ``is_loose=True``, a ``DEBUG`` record naming the reason.
The checks run before the fewer-than-two shortcut, so a broken lone vector is
refused too.
"""

from __future__ import annotations

import logging
import math
import struct
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import SqliteEngravaCore
from engrava.config import DreamingConfig, DreamingGates
from engrava.domain.enums import LifecycleStatus, Priority, ThoughtType
from engrava.domain.models import MetadataValue, ThoughtRecord
from engrava.extensions.dreaming import DreamingExtension
from engrava.extensions.dreaming_cluster_quality import (
    cluster_cohesion_score,
    is_low_cohesion,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

_GATE_LOGGER = "engrava.extensions.dreaming_cluster_quality"
_DREAMING_LOGGER = "engrava.extensions.dreaming"
_TOLERANCE = 1e-12
_SCALES = [1e200, 1e-200]


class TestScaleSafeCosine:
    def test_overflowing_pair_scores_its_true_cosine_and_is_refused(self) -> None:
        # The squares of 1e200 overflow float64. The true cosine is 1/3, below
        # the 0.40 default threshold, so the cluster must be refused.
        embeddings = [[1e200] + [0.0] * 8, [1e200] * 9]

        is_loose, score = is_low_cohesion(embeddings)

        assert score == pytest.approx(1 / 3, abs=_TOLERANCE)
        assert is_loose is True

    def test_underflowing_pair_scores_one_and_is_admitted(self) -> None:
        # The squares of 1e-200 underflow to 0.0; the true cosine is 1.0.
        embeddings = [[1e-200, 0.0], [1e-200, 0.0]]

        is_loose, score = is_low_cohesion(embeddings)

        assert score == pytest.approx(1.0, abs=_TOLERANCE)
        assert is_loose is False

    @pytest.mark.parametrize("scale", _SCALES)
    def test_negative_parallel_pair_scores_one(self, scale: float) -> None:
        """Control: scaling by the absolute value leaves a parallel pair parallel."""
        embeddings = [[-scale, -2 * scale], [-2 * scale, -4 * scale]]

        assert cluster_cohesion_score(embeddings) == pytest.approx(1.0, abs=_TOLERANCE)

    @pytest.mark.parametrize("scale", _SCALES)
    def test_mixed_sign_antiparallel_pair_scores_minus_one(self, scale: float) -> None:
        """Control: a mixed-sign pair with opposite directions scores -1."""
        embeddings = [[scale, -2 * scale], [-scale, 2 * scale]]

        assert cluster_cohesion_score(embeddings) == pytest.approx(-1.0, abs=_TOLERANCE)

    @pytest.mark.parametrize("scale", _SCALES)
    def test_all_positive_against_all_negative_scores_minus_one(self, scale: float) -> None:
        """The discriminating pair.

        A scaling by the signed maximum divides the second vector by a negative
        number, flips it, and scores this antiparallel pair as parallel.
        """
        embeddings = [[scale, 2 * scale], [-scale, -2 * scale]]

        score = cluster_cohesion_score(embeddings)

        assert score == pytest.approx(-1.0, abs=_TOLERANCE)
        assert is_low_cohesion(embeddings)[0] is True

    def test_ordinary_unit_vectors_keep_their_scores(self) -> None:
        """Control: the scaling changes nothing a sentence-transformer vector shows."""
        assert cluster_cohesion_score([[1.0, 0.0], [0.0, 1.0]]) == pytest.approx(0.0)
        assert cluster_cohesion_score([[0.6, 0.8], [0.8, 0.6]]) == pytest.approx(0.96)


_REFUSED = [
    pytest.param([[float("nan"), 1.0], [1.0, 0.0]], "non-finite", id="nan-component"),
    pytest.param([[float("inf"), 1.0], [1.0, 0.0]], "non-finite", id="inf-component"),
    pytest.param([[1.0, 0.0], [-float("inf"), 1.0]], "non-finite", id="negative-inf-component"),
    pytest.param([[0.0, 0.0], [1.0, 0.0]], "zero vector", id="zero-vector"),
    pytest.param([[1.0, 0.0], [0.0, 0.0]], "zero vector", id="zero-vector-last"),
    pytest.param([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], "mixed widths", id="3-and-4-wide"),
    pytest.param([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], "mixed widths", id="4-and-3-wide"),
    pytest.param(
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
        "mixed widths",
        id="one-wider-member-in-four",
    ),
    pytest.param([[float("nan")]], "non-finite", id="single-nan"),
    pytest.param([[float("inf")]], "non-finite", id="single-inf"),
    pytest.param([[0.0]], "zero vector", id="single-zero"),
]


class TestRefusals:
    @pytest.mark.parametrize(("embeddings", "reason"), _REFUSED)
    def test_the_cluster_is_flagged_with_a_nan_score(
        self, embeddings: list[list[float]], reason: str
    ) -> None:
        is_loose, score = is_low_cohesion(embeddings)

        assert is_loose is True
        assert math.isnan(score)

    @pytest.mark.parametrize(("embeddings", "reason"), _REFUSED)
    def test_the_flag_does_not_depend_on_the_threshold(
        self, embeddings: list[list[float]], reason: str
    ) -> None:
        for threshold in (-1.0, 0.0, 0.4, 1.0):
            assert is_low_cohesion(embeddings, cohesion_threshold=threshold)[0] is True

    @pytest.mark.parametrize(("embeddings", "reason"), _REFUSED)
    def test_a_debug_record_names_the_reason(
        self,
        caplog: pytest.LogCaptureFixture,
        embeddings: list[list[float]],
        reason: str,
    ) -> None:
        with caplog.at_level(logging.DEBUG, logger=_GATE_LOGGER):
            cluster_cohesion_score(embeddings)

        records = [r for r in caplog.records if r.name == _GATE_LOGGER]
        assert len(records) == 1
        assert records[0].levelno == logging.DEBUG
        assert reason in records[0].getMessage()

    def test_a_valid_single_embedding_is_trivially_cohesive(self) -> None:
        assert cluster_cohesion_score([[0.3, -0.4]]) == 1.0
        assert is_low_cohesion([[0.3, -0.4]]) == (False, 1.0)

    def test_no_embeddings_are_trivially_cohesive(self) -> None:
        assert cluster_cohesion_score([]) == 1.0

    def test_a_valid_cluster_logs_nothing(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.DEBUG, logger=_GATE_LOGGER):
            cluster_cohesion_score([[1.0, 0.0], [0.0, 1.0]])

        assert not [r for r in caplog.records if r.name == _GATE_LOGGER]


def _member(thought_id: str, content: str) -> ThoughtRecord:
    metadata: dict[str, MetadataValue] = {"source": {"is_self": False, "confidence": "high"}}
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence=content[:60],
        content=content,
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
        metadata=metadata,
    )


# Three lines with enough non-generic vocabulary to clear the keyphrase gate and
# distinct enough to clear the duplicate gate.
_CONTENTS = (
    "[USER] I practised violin pieces in the morning",
    "[USER] Played violin scales after breakfast yesterday",
    "[USER] Recorded violin etudes for my teacher",
)


@pytest.fixture
async def store(tmp_path: Path) -> AsyncIterator[SqliteEngravaCore]:
    db = await aiosqlite.connect(str(tmp_path / "cohesion.db"))
    db.row_factory = aiosqlite.Row
    s = SqliteEngravaCore(db)
    await s.ensure_schema()
    try:
        yield s
    finally:
        await db.close()


async def _seed(
    store: SqliteEngravaCore,
    widths: list[int],
    *,
    prefix: str = "cohesion",
    vectors: list[list[float]] | None = None,
) -> frozenset[str]:
    """Write three members whose stored vectors have the given widths (or are ``vectors``).

    The rows go in with SQL: a store with a locked identity refuses two widths
    through ``store_embedding``, and a ``nan`` has no business in a vector, but a
    corpus can hold them (a legacy file, a restore from an older version), and the
    gate must meet them safely.
    """
    ids = []
    for index, (content, width) in enumerate(zip(_CONTENTS, widths, strict=True)):
        thought_id = f"{prefix}-{index}"
        await store.create_thought(_member(thought_id, content))
        vector = vectors[index] if vectors is not None else [1.0] + [0.0] * (width - 1)
        await store._db.execute(
            "INSERT INTO embedding (embedding_id, owner_type, owner_id, model_name, "
            "dimension, vector_blob, created_at) VALUES (?, 'THOUGHT', ?, 'test', ?, ?, ?)",
            (
                f"emb-{thought_id}",
                thought_id,
                width,
                struct.pack(f"{width}f", *vector),
                "2026-01-01T00:00:00+00:00",
            ),
        )
        ids.append(thought_id)
    await store._db.commit()
    return frozenset(ids)


def _extension(*, gating: bool = True) -> DreamingExtension:
    gates = DreamingGates(
        min_confirmations=0,
        min_age_cycles=0,
        min_cluster_size=2,
        cluster_algorithm="agglomerative",
        clustering_min_new_candidates=0,
        cluster_similarity_threshold=0.5,
        cluster_quality_gating_enabled=gating,
    )
    return DreamingExtension(
        config=DreamingConfig(enabled=True, gates=gates, clustering_backend="numpy")
    )


class TestThroughReflectionCreation:
    async def test_a_mixed_width_cluster_creates_no_reflection(
        self, store: SqliteEngravaCore, caplog: pytest.LogCaptureFixture
    ) -> None:
        cluster = await _seed(store, [3, 3, 4])

        with caplog.at_level(logging.INFO, logger=_DREAMING_LOGGER):
            created = await _extension()._create_reflections(store, [cluster], current_cycle=10)

        assert created == 0
        assert await store.list_thoughts(thought_type="REFLECTION", limit=10) == []
        summary = [r.getMessage() for r in caplog.records if "gating rejected" in r.getMessage()]
        assert summary == ["Cluster quality gating rejected 1 cluster(s): {'low_cohesion': 1}"]

    async def test_control_the_same_cluster_at_one_width_creates_a_reflection(
        self, store: SqliteEngravaCore, caplog: pytest.LogCaptureFixture
    ) -> None:
        cluster = await _seed(store, [3, 3, 3])

        with caplog.at_level(logging.INFO, logger=_DREAMING_LOGGER):
            created = await _extension()._create_reflections(store, [cluster], current_cycle=10)

        assert created == 1
        assert not [r for r in caplog.records if "gating rejected" in r.getMessage()]


def _info_messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.INFO]


class TestWhatTheRefusalLogs:
    async def test_a_refused_cluster_logs_its_reason_not_a_score(
        self, store: SqliteEngravaCore, caplog: pytest.LogCaptureFixture
    ) -> None:
        cluster = await _seed(store, [3, 3, 4])

        with caplog.at_level(logging.INFO, logger=_DREAMING_LOGGER):
            await _extension()._create_reflections(store, [cluster], current_cycle=10)

        skipped = [m for m in _info_messages(caplog) if m.startswith("Skipping cluster")]
        assert len(skipped) == 1
        assert skipped[0].endswith("embeddings cannot be measured (mixed widths)")
        assert "nan" not in skipped[0]
        assert "below threshold" not in skipped[0]

    async def test_a_measured_score_below_the_threshold_keeps_its_message(
        self, store: SqliteEngravaCore, caplog: pytest.LogCaptureFixture
    ) -> None:
        orthogonal = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        cluster = await _seed(store, [3, 3, 3], vectors=orthogonal)

        with caplog.at_level(logging.INFO, logger=_DREAMING_LOGGER):
            created = await _extension()._create_reflections(store, [cluster], current_cycle=10)

        assert created == 0
        skipped = [m for m in _info_messages(caplog) if m.startswith("Skipping cluster")]
        assert len(skipped) == 1
        assert skipped[0].endswith("cohesion 0.000 below threshold")
        assert "cannot be measured" not in skipped[0]


_UNMEASURABLE_CLUSTERS = [
    pytest.param([3, 3, 4], None, "mixed widths", id="3-3-4-wide"),
    pytest.param([4, 3, 3], None, "mixed widths", id="4-3-3-wide"),
    pytest.param(
        [3, 3, 3],
        [[1.0, 0.0, 0.0], [float("nan"), 0.0, 0.0], [1.0, 0.0, 0.0]],
        "non-finite component",
        id="nan-member",
    ),
    pytest.param(
        [3, 3, 3],
        [[1.0, 0.0, 0.0], [float("inf"), 0.0, 0.0], [1.0, 0.0, 0.0]],
        "non-finite component",
        id="inf-member",
    ),
    pytest.param(
        [3, 3, 3],
        [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        "zero vector",
        id="zero-member",
    ),
]


class TestWithTheQualityGatesOff:
    """Switching the quality gates off does not let an unmeasurable cluster reach the centroid.

    The centroid used to be built from whatever the members held: a shorter later
    member raised ``IndexError`` and a longer one was silently cut to the first
    member's width. The same validation the cohesion gate uses now runs first.
    """

    @pytest.mark.parametrize(("widths", "vectors", "reason"), _UNMEASURABLE_CLUSTERS)
    async def test_the_cluster_is_skipped_with_its_reason(
        self,
        store: SqliteEngravaCore,
        caplog: pytest.LogCaptureFixture,
        widths: list[int],
        vectors: list[list[float]] | None,
        reason: str,
    ) -> None:
        cluster = await _seed(store, widths, vectors=vectors)

        with caplog.at_level(logging.DEBUG, logger=_DREAMING_LOGGER):
            created = await _extension(gating=False)._create_reflections(
                store, [cluster], current_cycle=10
            )

        assert created == 0
        assert await store.list_thoughts(thought_type="REFLECTION", limit=10) == []
        cursor = await store._db.execute(
            "SELECT COUNT(*) FROM embedding WHERE model_name != 'test'"
        )
        row = await cursor.fetchone()
        assert row is not None
        assert row[0] == 0
        debug = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
        assert [m for m in debug if reason in m and "cannot be measured" in m]
        # Nothing at INFO or above: no gate ran, so no score, no rejection counter.
        assert _info_messages(caplog) == []

    @pytest.mark.parametrize(("widths", "vectors", "reason"), _UNMEASURABLE_CLUSTERS)
    async def test_the_next_cluster_still_consolidates(
        self,
        store: SqliteEngravaCore,
        widths: list[int],
        vectors: list[list[float]] | None,
        reason: str,
    ) -> None:
        # The good rows go in first: on a store whose rows already disagree the first
        # stored row is the width reference for a centroid, and it must be theirs.
        good = await _seed(store, [3, 3, 3], prefix="good")
        bad = await _seed(store, widths, prefix="bad", vectors=vectors)

        created = await _extension(gating=False)._create_reflections(
            store, [bad, good], current_cycle=10
        )

        assert created == 1
        [reflection] = await store.list_thoughts(thought_type="REFLECTION", limit=10)
        assert frozenset(await store.consolidated_member_ids(reflection.thought_id)) == good
        embedding = await store.get_embedding(reflection.thought_id)
        assert embedding is not None
        assert embedding.dimension == 3

    async def test_control_a_measurable_cluster_is_built_with_the_gates_off(
        self, store: SqliteEngravaCore
    ) -> None:
        cluster = await _seed(store, [3, 3, 3])

        created = await _extension(gating=False)._create_reflections(
            store, [cluster], current_cycle=10
        )

        assert created == 1
