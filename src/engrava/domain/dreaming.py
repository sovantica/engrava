"""Backend-independent primitives shared by Dreaming and Memory Hygiene.

Signals compute a normalized ``[0.0, 1.0]`` score for a thought during
memory consolidation.  The six default signals operate **exclusively**
on ``CoreThoughtRecord`` fields — no external dependencies.

This inward-facing module also owns the consolidation result value object
and deterministic centroid math.  It deliberately imports no storage backend
or optional extension implementation, so infrastructure and extensions can
share the same definitions without depending on each other.

Consumers can register custom signal functions (implementing
``DreamingSignalProtocol``) to score extended fields (e.g.
``emotional_charge``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from engrava.domain.models.thought import ThoughtRecord

# ------------------------------------------------------------------
# Context & Protocol
# ------------------------------------------------------------------


@dataclass(frozen=True)
class DreamingContext:
    """Context provided to signal functions during consolidation.

    Attributes:
        current_cycle: The cognitive cycle number for this consolidation run.
        total_thoughts: Total number of candidate thoughts being evaluated.

    Examples:
        >>> ctx = DreamingContext(current_cycle=500, total_thoughts=120)
        >>> ctx.current_cycle
        500

    """

    current_cycle: int
    total_thoughts: int


@runtime_checkable
class DreamingSignalProtocol(Protocol):
    """Single scoring signal for dreaming consolidation.

    Implementations compute a normalized score in ``[0.0, 1.0]`` from
    a thought and its context.  Higher values indicate a stronger
    signal for promotion.

    Examples:
        >>> class MySignal:
        ...     def __call__(self, thought, ctx):
        ...         return 0.5
        >>> isinstance(MySignal(), DreamingSignalProtocol)
        True

    """

    def __call__(
        self,
        thought: ThoughtRecord,
        ctx: DreamingContext,
    ) -> float:
        """Compute a signal score for the given thought.

        Args:
            thought: The thought record to score.
            ctx: Consolidation context.

        Returns:
            A float in ``[0.0, 1.0]``.

        """
        ...


@dataclass(frozen=True)
class PartitionOutcome:
    """What one scope partition contributed to a dreaming consolidation run.

    A run works one scope partition at a time, so the values that depend on
    the candidate pool (the redistributed signal weights, the P1 budget) differ
    from one partition to the next. ``ConsolidationResult.partitions`` holds one
    outcome per partition that ran.

    Attributes:
        scope: The partition's scope name, or ``None`` for the default scope.
        candidates_evaluated: Number of thoughts assessed in this partition.
        promoted_ids: Thought IDs promoted in this partition.
        promotion_capped: Whether promotion in this partition stopped at the
            P1 promotion budget.
        p1_fraction_after: Fraction at P1 after the run's promotions, over
            the partition's unexpired thoughts counted before them
            (REFLECTIONs the run creates are not counted).
        active_signal_weights: Effective per-signal weights over this
            partition's candidates, after inactive signal redistribution.
        flat_signals: Sorted names of configured signals that were inactive
            in this partition.

    Examples:
        >>> PartitionOutcome(scope="team", candidates_evaluated=3).scope
        'team'

    """

    scope: str | None
    candidates_evaluated: int
    promoted_ids: list[str] = field(default_factory=list)
    promotion_capped: bool = False
    p1_fraction_after: float = 0.0
    active_signal_weights: dict[str, float] = field(default_factory=dict)
    flat_signals: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ConsolidationResult:
    """Result of a dreaming consolidation run.

    A run works one scope partition at a time (see ``partitions``). The counts
    are sums over the partitions that ran, ``promoted_ids`` concatenates their
    promotions in partition order (the default scope first, then the others by
    name), and ``scores`` is the union of their scores. A store that uses only
    the default scope is one partition, and its result is the partition's.

    Attributes:
        candidates_evaluated: Total number of thoughts assessed.
        promoted_count: Number of thoughts that passed gates and threshold.
        promoted_ids: Thought IDs that were promoted.
        skipped_gate_count: Thoughts that failed gate checks.
        scores: Mapping of thought ID to computed weighted score.
        edges_created: Number of edges created during this run.
        reflections_created: Number of reflection thoughts created from
            clusters during this run.
        promotion_capped: Whether promotion stopped at the P1 promotion budget in
            any partition.
        p1_fraction_after: Fraction at P1 after this run's promotions, over
            the store's unexpired thoughts counted when the run began
            (REFLECTIONs the run creates are not counted).
        orphans_retired: Number of orphaned reflections retired this run.
        active_signal_weights: Effective per-signal weights after inactive
            signal redistribution. The partition's own when exactly one
            partition ran; empty when several ran, because each partition has
            its own (see ``partitions``).
        flat_signals: Sorted names of configured signals that were inactive.
            The partition's own when exactly one partition ran; empty when
            several ran.
        partitions: One outcome per scope partition that ran, in the order the
            run took them. Empty for a run that found no candidate.

    Examples:
        >>> result = ConsolidationResult(
        ...     candidates_evaluated=100,
        ...     promoted_count=2,
        ...     promoted_ids=["t1", "t2"],
        ... )
        >>> result.promoted_count
        2

    """

    candidates_evaluated: int
    promoted_count: int
    promoted_ids: list[str] = field(default_factory=list)
    skipped_gate_count: int = 0
    scores: dict[str, float] = field(default_factory=dict)
    edges_created: int = 0
    reflections_created: int = 0
    promotion_capped: bool = False
    p1_fraction_after: float = 0.0
    orphans_retired: int = 0
    active_signal_weights: dict[str, float] = field(default_factory=dict)
    flat_signals: list[str] = field(default_factory=list)
    partitions: list[PartitionOutcome] = field(default_factory=list)


#: Model identifier under which a reflection centroid embedding is stored.
CENTROID_MODEL_NAME = "dreaming-centroid"


def _scaled_to_unit_length(vector: list[float]) -> list[float]:
    """Return ``vector`` scaled to unit length, or unchanged when it is the zero vector."""
    norm = math.sqrt(sum(x * x for x in vector))
    if norm > 0.0:
        return [x / norm for x in vector]
    return vector


def compute_centroid(member_vectors: list[list[float]]) -> list[float]:
    """Compute the L2-normalized mean of a cluster's unit-length member vectors.

    Each member vector is first scaled to unit length (a zero member stays
    zero), so a member contributes its direction and not its magnitude: an
    embedding provider need not return unit-length vectors, and a long vector
    would otherwise dominate the mean. The centroid is the arithmetic mean of
    those unit vectors, normalized to unit length. When the mean is the zero
    vector, it is returned unchanged rather than dividing by zero. Scaling a
    member that already has unit length leaves it as it is.

    Args:
        member_vectors: Non-empty list of equal-length embedding vectors.

    Returns:
        The centroid vector, normalized to unit length when its magnitude is
        positive.

    Raises:
        ValueError: If ``member_vectors`` is empty.

    Examples:
        >>> compute_centroid([[1.0, 0.0], [0.0, 1.0]])
        [0.7071067811865475, 0.7071067811865475]
        >>> compute_centroid([[1.0, 0.0], [0.0, 10.0]])
        [0.7071067811865475, 0.7071067811865475]

    """
    if not member_vectors:
        msg = "compute_centroid requires at least one member vector"
        raise ValueError(msg)

    units = [_scaled_to_unit_length(v) for v in member_vectors]
    dim = len(units[0])
    count = len(units)
    centroid = [sum(v[i] for v in units) / count for i in range(dim)]
    return _scaled_to_unit_length(centroid)


# ------------------------------------------------------------------
# Default signals (core fields only)
# ------------------------------------------------------------------


class RecencySignal:
    """Score based on how recently the thought was updated.

    Uses exponential decay: ``score = exp(-decay_rate * age_cycles)``.
    More recent thoughts score higher.

    Args:
        decay_rate: Exponential decay constant (default 0.01).

    Examples:
        >>> sig = RecencySignal()
        >>> ctx = DreamingContext(current_cycle=100, total_thoughts=50)
        >>> from engrava.domain.models.thought import ThoughtRecord
        >>> t = ThoughtRecord(
        ...     thought_id="t1", thought_type="TASK", essence="test",
        ...     content="test content", priority="P2",
        ...     lifecycle_status="ACTIVE", created_cycle=0,
        ...     updated_cycle=90, source="test",
        ... )
        >>> 0.9 < sig(t, ctx) < 1.0
        True

    """

    def __init__(self, decay_rate: float = 0.01) -> None:
        self._decay_rate = decay_rate

    def __call__(
        self,
        thought: ThoughtRecord,
        ctx: DreamingContext,
    ) -> float:
        """Compute recency score via exponential decay.

        Args:
            thought: The thought record.
            ctx: Consolidation context with current_cycle.

        Returns:
            Float in ``[0.0, 1.0]``.

        """
        age = max(0, ctx.current_cycle - thought.updated_cycle)
        return math.exp(-self._decay_rate * age)


class StalenessSignal:
    """Score based on activity span (updated_cycle - created_cycle).

    Thoughts that have been updated many times over their lifetime
    score higher — a proxy for sustained relevance.

    Args:
        max_span: Cycle span that maps to a score of 1.0 (default 100).

    Examples:
        >>> sig = StalenessSignal()
        >>> ctx = DreamingContext(current_cycle=200, total_thoughts=50)
        >>> from engrava.domain.models.thought import ThoughtRecord
        >>> t = ThoughtRecord(
        ...     thought_id="t1", thought_type="TASK", essence="test",
        ...     content="test content", priority="P2",
        ...     lifecycle_status="ACTIVE", created_cycle=0,
        ...     updated_cycle=50, source="test",
        ... )
        >>> sig(t, ctx)
        0.5

    """

    def __init__(self, max_span: int = 100) -> None:
        self._max_span = max(1, max_span)

    def __call__(
        self,
        thought: ThoughtRecord,
        ctx: DreamingContext,  # noqa: ARG002
    ) -> float:
        """Compute staleness score from lifecycle span.

        Args:
            thought: The thought record.
            ctx: Consolidation context (unused).

        Returns:
            Float in ``[0.0, 1.0]``.

        """
        span = thought.updated_cycle - thought.created_cycle
        return min(1.0, span / self._max_span)


class ConfirmationSignal:
    """Score based on ``confirmation_count``.

    More confirmations indicate higher confidence in thought quality.

    Args:
        max_count: Confirmation count that maps to 1.0 (default 5).

    Examples:
        >>> sig = ConfirmationSignal()
        >>> ctx = DreamingContext(current_cycle=100, total_thoughts=50)
        >>> from engrava.domain.models.thought import ThoughtRecord
        >>> t = ThoughtRecord(
        ...     thought_id="t1", thought_type="TASK", essence="test",
        ...     content="test content", priority="P2",
        ...     lifecycle_status="ACTIVE", created_cycle=0,
        ...     updated_cycle=0, source="test", confirmation_count=3,
        ... )
        >>> sig(t, ctx)
        0.6

    """

    def __init__(self, max_count: int = 5) -> None:
        self._max_count = max(1, max_count)

    def __call__(
        self,
        thought: ThoughtRecord,
        ctx: DreamingContext,  # noqa: ARG002
    ) -> float:
        """Compute confirmation score.

        Args:
            thought: The thought record.
            ctx: Consolidation context (unused).

        Returns:
            Float in ``[0.0, 1.0]``.

        """
        return min(1.0, thought.confirmation_count / self._max_count)


class ConfidenceSignal:
    """Score based on the ``confidence`` field (nullable → default 0.5).

    Examples:
        >>> sig = ConfidenceSignal()
        >>> ctx = DreamingContext(current_cycle=100, total_thoughts=50)
        >>> from engrava.domain.models.thought import ThoughtRecord
        >>> t = ThoughtRecord(
        ...     thought_id="t1", thought_type="TASK", essence="test",
        ...     content="test content", priority="P2",
        ...     lifecycle_status="ACTIVE", created_cycle=0,
        ...     updated_cycle=0, source="test", confidence=0.8,
        ... )
        >>> sig(t, ctx)
        0.8

    """

    def __call__(
        self,
        thought: ThoughtRecord,
        ctx: DreamingContext,  # noqa: ARG002
    ) -> float:
        """Return the thought's confidence (or 0.5 if null).

        Args:
            thought: The thought record.
            ctx: Consolidation context (unused).

        Returns:
            Float in ``[0.0, 1.0]``.

        """
        return thought.confidence if thought.confidence is not None else 0.5


class FrequencySignal:
    """Score based on how often a thought has been explicitly accessed.

    Uses the ``access_count`` field.
    More accesses indicate higher relevance for promotion.

    Args:
        max_accesses: Access count that maps to a score of 1.0 (default 10).

    Examples:
        >>> sig = FrequencySignal()
        >>> ctx = DreamingContext(current_cycle=100, total_thoughts=50)
        >>> from engrava.domain.models.thought import ThoughtRecord
        >>> t = ThoughtRecord(
        ...     thought_id="t1", thought_type="TASK", essence="test",
        ...     content="test content", priority="P2",
        ...     lifecycle_status="ACTIVE", created_cycle=0,
        ...     updated_cycle=0, source="test", access_count=5,
        ... )
        >>> sig(t, ctx)
        0.5

    """

    def __init__(self, max_accesses: int = 10) -> None:
        self._max_accesses = max(1, max_accesses)

    def __call__(
        self,
        thought: ThoughtRecord,
        ctx: DreamingContext,  # noqa: ARG002
    ) -> float:
        """Compute frequency score from access count.

        Args:
            thought: The thought record.
            ctx: Consolidation context (unused).

        Returns:
            Float in ``[0.0, 1.0]``.

        """
        return min(1.0, thought.access_count / self._max_accesses)


class ActionOutcomeSignal:
    """Score based on the denormalised ``action_outcome_score`` field.

    Reads a thought's aggregated action-outcome value directly: a thought
    whose linked actions succeeded (and verified) scores high, one whose
    actions failed scores low. A thought with no terminal actions has a
    ``None`` score and contributes ``0.0`` — but only when this signal is
    active for the run (i.e. at least one candidate has an outcome).
    Activeness is presence-based, not variance-based: candidates that share
    the same non-null outcome still count as data-bearing and keep the
    signal active. In an action-free pool — every candidate's outcome is
    ``None`` — the signal is inactive and its weight is redistributed onto
    the active signals, so it never nudges any score.

    Examples:
        >>> sig = ActionOutcomeSignal()
        >>> ctx = DreamingContext(current_cycle=100, total_thoughts=50)
        >>> from engrava.domain.models.thought import ThoughtRecord
        >>> t = ThoughtRecord(
        ...     thought_id="t1", thought_type="TASK", essence="test",
        ...     content="test content", priority="P2",
        ...     lifecycle_status="ACTIVE", created_cycle=0,
        ...     updated_cycle=0, source="test", action_outcome_score=0.75,
        ... )
        >>> sig(t, ctx)
        0.75

    """

    def __call__(
        self,
        thought: ThoughtRecord,
        ctx: DreamingContext,  # noqa: ARG002
    ) -> float:
        """Return the thought's action-outcome score (or 0.0 if null).

        Args:
            thought: The thought record.
            ctx: Consolidation context (unused).

        Returns:
            Float in ``[0.0, 1.0]``.

        """
        return thought.action_outcome_score if thought.action_outcome_score is not None else 0.0


# ------------------------------------------------------------------
# Default signal registry
# ------------------------------------------------------------------

DEFAULT_SIGNALS: dict[str, type] = {
    "recency": RecencySignal,
    "staleness": StalenessSignal,
    "confirmation": ConfirmationSignal,
    "confidence": ConfidenceSignal,
    "frequency": FrequencySignal,
    "action_outcome": ActionOutcomeSignal,
}
"""Registry mapping signal names to their default factory classes."""


def default_signal_active(
    name: str,
    candidates: list[ThoughtRecord],
    *,
    current_cycle: int | None,
    access_tracking_enabled: bool,
) -> bool:
    """Report whether a default signal has a data source for this run.

    A signal is **active for a consolidation run** when its underlying data
    source yields a non-default value for at least one candidate in the pool.
    An inactive (structurally flat) signal contributes the same constant to
    every candidate, so it carries no ranking information — its weight is
    redistributed onto the active signals by the consuming scorer.

    The predicate is **pool-relative and evaluated once per run**, never
    per-thought: a per-thought active set would let a single thought's data
    presence over-promote thoughts that lack it.

    Args:
        name: Default-signal name (one of :data:`DEFAULT_SIGNALS`).
        candidates: The candidate pool for this consolidation run.
        current_cycle: The run's cycle number, or ``None`` when the caller
            did not supply one (cycle-based signals are then inactive).
        access_tracking_enabled: Whether access tracking is enabled; the
            ``frequency`` signal can only be active when it is.

    Returns:
        ``True`` when the named default signal is active for this run.

    Raises:
        KeyError: If ``name`` is not a recognised default signal.

    """
    if name not in DEFAULT_SIGNALS:
        msg = f"not a default signal: {name!r}"
        raise KeyError(msg)
    if name in ("recency", "staleness"):
        # Cycle-based decay/span — meaningful only with a run cycle.
        return current_cycle is not None
    if name == "confirmation":
        return any(t.confirmation_count > 0 for t in candidates)
    if name == "confidence":
        return any(t.confidence is not None for t in candidates)
    if name == "action_outcome":
        # Active only when at least one candidate carries an outcome aggregate.
        # In an action-free pool every score is ``None`` so the signal is flat
        # and drops out of the redistribution denominator.
        return any(t.action_outcome_score is not None for t in candidates)
    # frequency
    return access_tracking_enabled and any(t.access_count > 0 for t in candidates)
