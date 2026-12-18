"""DreamingExtension — periodic memory consolidation.

A standalone module for promoting short-term thoughts to long-term
memory based on configurable scoring signals and gate thresholds.

**Not** built into core CRUD — the consumer decides when to invoke
``run_consolidation()`` directly or calls ``run_if_due()`` from its cycle loop
to honor ``schedule_every_n_cycles``.

Default signals operate **exclusively** on ``CoreThoughtRecord`` fields.
Custom signals can be provided via ``DreamingSignalProtocol`` to score
extension-specific fields.
"""

from __future__ import annotations

import logging
import math
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

from engrava.config import DreamingConfig
from engrava.config_validation import require_exact_type
from engrava.domain._search_metrics import SUPPRESS_SEARCH_METRICS
from engrava.domain.dreaming import (
    CENTROID_MODEL_NAME,
    DEFAULT_SIGNALS,
    ConsolidationResult,
    DreamingContext,
    DreamingSignalProtocol,
    PartitionOutcome,
    compute_centroid,
    default_signal_active,
)
from engrava.domain.exceptions import CorruptRecordError, DuplicateEdgeError
from engrava.domain.protocols.dreaming import DreamingStoreProtocol
from engrava.domain.scope import DEFAULT_SCOPE_KEY, ScopeKey
from engrava.infrastructure.exception_text import _exception_type_name

if TYPE_CHECKING:
    from collections.abc import Mapping

    from engrava.domain.models.embedding import EmbeddingRecord
    from engrava.domain.models.thought import ThoughtRecord
    from engrava.extensions.dreaming_keyphrases import KeyphraseCorpusIndex

logger = logging.getLogger(__name__)


# Row-chunk size for the vectorized agglomerative clustering.
# N <= this threshold -> single-shot N x N matmul; N > threshold -> chunked
# processing in blocks of this size. At 10 000 the peak float32 similarity
# matrix is 400 MB (10 000 x 10 000 x 4 bytes). Exposed as a module
# constant so tests can monkey-patch it to exercise the chunked path on
# small synthetic inputs.
_VECTORIZED_CLUSTERING_CHUNK_SIZE = 10_000

# Most edges one partition's clustering reads: the ``list_edges`` limit the LPA
# path passes, which equals the store protocol's default. A read that returns
# exactly this many cannot tell this many matching edges from more, so it is
# reported (see ``_build_clusters``).
_CLUSTER_EDGE_READ_LIMIT = 5000


@dataclass
class _PartitionRun:
    """What one scope partition's pass produced, before the runs are summed.

    Attributes:
        key: The partition's scope key.
        candidates_evaluated: Number of candidates assessed in the partition.
        promoted_ids: Thought ids promoted in the partition.
        scores: Promotion score of every candidate.
        skipped_gate_count: Candidates that failed a gate.
        promotion_capped: Whether promotion stopped at the P1 promotion budget.
        p1_fraction_after: The partition's P1 fraction after the pass's
            promotions, over its unexpired thoughts counted before them.
        active_signal_weights: Redistributed signal weights over the partition.
        flat_signals: Configured signals found inactive in the partition.
        edges_created: Dream edges created for the partition's promotions.
        reflections_created: Reflections created over the partition's clusters.

    """

    key: ScopeKey
    candidates_evaluated: int
    promoted_ids: list[str]
    scores: dict[str, float]
    skipped_gate_count: int
    promotion_capped: bool
    p1_fraction_after: float
    active_signal_weights: dict[str, float]
    flat_signals: list[str]
    edges_created: int = 0
    reflections_created: int = 0


def _scope_label(key: ScopeKey) -> str:
    """Name a partition for a log line.

    Args:
        key: A valid partition key.

    Returns:
        ``"the default scope"`` or ``"scope 'name'"``.

    """
    return "the default scope" if key.is_default else f"scope {key.name!r}"


def _outcome_of(run: _PartitionRun) -> PartitionOutcome:
    """Report one partition's pass as the outcome ``ConsolidationResult`` carries.

    Args:
        run: The partition's pass.

    Returns:
        The frozen outcome, with the scope name (``None`` for the default scope).

    """
    return PartitionOutcome(
        scope=run.key.name,
        candidates_evaluated=run.candidates_evaluated,
        promoted_ids=list(run.promoted_ids),
        promotion_capped=run.promotion_capped,
        p1_fraction_after=run.p1_fraction_after,
        active_signal_weights=dict(run.active_signal_weights),
        flat_signals=list(run.flat_signals),
    )


# ------------------------------------------------------------------
# Extension
# ------------------------------------------------------------------


class DreamingExtension:
    """Periodic memory consolidation with configurable scoring and gates.

    Signals compute per-thought scores; gates enforce minimum thresholds.
    Thoughts that pass gates **and** exceed the ``promote_threshold``
    weighted score are promoted by setting their priority to ``P1``.

    Args:
        config: Parsed ``DreamingConfig`` with weights, gates, and schedule.
        custom_signals: Optional overrides for signal functions, keyed by
            signal name. Only supplies the *callable*: a key here is
            resolved only if that same name also carries a weight in
            ``config.signals`` — a name matching a default signal replaces
            the default callable, and a name absent from ``config.signals``
            is never resolved, never scored, and raises no error.

    Raises:
        ValueError: If a signal name from config is unknown and not
            provided in ``custom_signals``.

    Examples:
        >>> from engrava.config import DreamingConfig
        >>> ext = DreamingExtension(config=DreamingConfig(enabled=True))

    """

    def __init__(
        self,
        config: DreamingConfig,
        custom_signals: dict[str, DreamingSignalProtocol] | None = None,
    ) -> None:
        # Exactly a ``DreamingConfig``, not an instance of one. Everything this
        # extension does is steered by reading settings off this object -
        # gates, signal weights, eligibility, promotion targets, reflection
        # creation - so a subclass answering those reads for itself would steer
        # all of it, whatever the object reported while it was validated.
        self._config = require_exact_type(config, DreamingConfig, "DreamingExtension.config")
        self._signals = self._build_signal_map(custom_signals or {})
        # Tracks, per scope partition, the ACTIVE candidate count from the last
        # consolidation run that executed clustering in that partition.  Used by
        # the early-stop guard to skip a partition's clustering when too few
        # new candidates have appeared in it since then, so one scope's growth
        # neither triggers nor suppresses another scope's clustering.
        self._last_clustering_candidate_counts: dict[ScopeKey, int] = {}

    @property
    def config(self) -> DreamingConfig:
        """Return the dreaming configuration.

        Returns:
            The ``DreamingConfig`` instance.

        """
        return self._config

    def is_due(self, current_cycle: int) -> bool:
        """Return whether configured cycle cadence permits consolidation.

        The helper does not own a background scheduler. Consumers call it from
        their own cycle loop, or use :meth:`run_if_due`. Cycle ``0`` is treated
        as initialization rather than the first scheduled run.

        Args:
            current_cycle: Non-negative cognitive cycle number.

        Returns:
            ``True`` when Dreaming is enabled and the cycle is a positive
            multiple of ``schedule_every_n_cycles``.

        Raises:
            ValueError: If ``current_cycle`` is negative or not an integer.

        """
        # A single value-domain contract: the cycle must be a non-negative,
        # non-bool integer. Combining the type and range guards keeps the public
        # ValueError contract (documented above and asserted by the tests) rather
        # than splitting into a TypeError for the type case.
        is_nonneg_int = (
            not isinstance(current_cycle, bool)
            and isinstance(current_cycle, int)
            and current_cycle >= 0
        )
        if not is_nonneg_int:
            msg = "current_cycle must be a non-negative integer"
            raise ValueError(msg)
        return (
            self._config.enabled
            and current_cycle > 0
            and current_cycle % self._config.schedule_every_n_cycles == 0
        )

    async def run_if_due(
        self,
        store: DreamingStoreProtocol,
        current_cycle: int,
    ) -> ConsolidationResult | None:
        """Run consolidation only when the configured cadence is due.

        This is the schedule-aware convenience path. Explicit callers that
        intentionally need an immediate pass can call
        :meth:`run_consolidation`, which is unconditional.

        Args:
            store: Store to consolidate when the cadence is due.
            current_cycle: Current cognitive cycle number.

        Returns:
            A consolidation result when a pass ran, otherwise ``None``.

        """
        if not self.is_due(current_cycle):
            return None
        return await self.run_consolidation(store, current_cycle)

    def _build_signal_map(
        self,
        custom: dict[str, DreamingSignalProtocol],
    ) -> dict[str, tuple[DreamingSignalProtocol, float]]:
        """Resolve signal names to ``(callable, weight)`` pairs.

        Custom signals override defaults with the same name.  Unknown
        names raise ``ValueError``.

        Args:
            custom: Custom signal overrides keyed by name.

        Returns:
            Mapping of signal name to ``(signal_callable, weight)``.

        Raises:
            ValueError: For unknown signal names not in defaults or custom.

        """
        signal_map: dict[str, tuple[DreamingSignalProtocol, float]] = {}
        for name, weight in self._config.signals.items():
            if name in custom:
                signal_map[name] = (custom[name], weight)
            elif name in DEFAULT_SIGNALS:
                signal_map[name] = (DEFAULT_SIGNALS[name](), weight)
            else:
                msg = (
                    f"Unknown dreaming signal: {name!r}. "
                    f"Available defaults: {sorted(DEFAULT_SIGNALS)}. "
                    f"Register custom signals via custom_signals parameter."
                )
                raise ValueError(msg)
        return signal_map

    async def run_consolidation(
        self,
        store: DreamingStoreProtocol,
        current_cycle: int,
    ) -> ConsolidationResult:
        """Execute one consolidation pass over candidate thoughts.

        The pass works one scope partition at a time (``metadata["scope"]``: the
        default scope, then each scope name in name order), so a thought of one
        scope never shapes another scope's candidates, scores or budgets. A store
        that uses only the default scope is one partition. A partition whose
        scope is outside the scope grammar, or whose
        metadata is not valid JSON, is skipped with one log line naming the count.

        For each partition it fetches the ``ACTIVE`` thoughts (up to
        ``config.candidates_limit`` of that partition), scores each via configured
        signals, applies gate thresholds, and promotes qualifying thoughts by
        setting their priority to ``P1``.  Besides the configured promotion
        gates, two constraints are enforced, each per partition:

        * **P1 promotion budget** -- before its promotion phase a run reads
          the partition's size and ``P1`` count once; it may promote up to
          ``max(1, int(partition_size * config.max_p1_fraction))`` minus that
          count, or none if that is negative, so a partition with no ``P1``
          can still receive one.  Once that budget is used, promotion stops
          regardless of how many candidates still qualify by score.  Existing
          ``P1`` thoughts are never demoted, so the budget does not bound the ``P1`` population.
        * **Promote-targets filter** — only thought types listed in
          ``config.promote_targets`` are eligible for promotion.
          Default is ``"OBS_ONLY"`` (OBSERVATION thoughts only).

        ``config.gates.max_promoted_per_run`` caps the promotions of each
        partition, not of the whole run.

        Beyond promotion, this call also: creates dream edges from each
        promoted thought to its most-similar prior candidates, when
        ``config.edges.enabled``; clusters the candidate pool and
        materialises new REFLECTION thoughts from qualifying clusters, when
        ``config.gates.enable_reflections``; and — unconditionally, gated by
        neither of those two flags nor by Memory Hygiene — sweeps orphaned
        REFLECTIONs, flipping any unprotected one whose entire
        ``CONSOLIDATED_FROM`` source set has left ``ACTIVE`` from ``ACTIVE`` to
        ``ARCHIVED``. The sweep is this method's only data-archiving step.

        Args:
            store: A store implementing the Dreaming capability protocol.
            current_cycle: Current cognitive cycle number.

        Returns:
            ``ConsolidationResult`` with diagnostic counts and promoted IDs,
            summed over the partitions, and one ``PartitionOutcome`` per partition
            that ran in ``partitions``.

        """
        # The neighbour searches of the edge stage are machinery, not caller
        # searches: keep them out of the search-latency metric. Task-local and
        # reset in a ``finally``, so a failure or a cancellation cannot leave it set.
        token = SUPPRESS_SEARCH_METRICS.set(True)
        try:
            return await self._run_consolidation(store, current_cycle)
        finally:
            SUPPRESS_SEARCH_METRICS.reset(token)

    async def _run_consolidation(
        self,
        store: DreamingStoreProtocol,
        current_cycle: int,
    ) -> ConsolidationResult:
        """Body of :meth:`run_consolidation`; see its docstring."""
        from engrava.extensions.dreaming_keyphrases import (  # noqa: PLC0415 -- local import keeps the top-of-file import surface stable
            KeyphraseCorpusIndex,
        )

        partitions, skipped_partitions, default_only = await self._discover_partitions(store)
        if skipped_partitions:
            logger.info(
                "Dreaming: %d scope partition(s) skipped, their scope is outside the scope "
                "grammar or their metadata is not valid JSON; consolidation resumes once "
                "their scope is valid",
                skipped_partitions,
            )

        # The store-wide P1 population, read once before any promotion: the
        # result reports the store's fraction, while each
        # partition spends its own budget (see ``_consolidate_partition``).
        store_total = await store.count_thoughts()
        store_p1_count = await store.count_thoughts(priority="P1")

        # What the run learns about its texts (tokens, per-corpus document
        # frequencies) is kept here, shared by every partition's reflections and
        # dropped with the run: nothing on the extension holds it.
        corpus_index = KeyphraseCorpusIndex()

        runs: list[_PartitionRun] = []
        for key in partitions:
            candidates = await store.list_thoughts(
                lifecycle_status="ACTIVE",
                filters=key.selector(),
                limit=self._config.candidates_limit,
            )
            if candidates:
                runs.append(
                    await self._consolidate_partition(
                        store,
                        key,
                        candidates,
                        current_cycle,
                        default_only=default_only,
                        corpus_index=corpus_index,
                    )
                )
        outcomes = [_outcome_of(run) for run in runs]
        if not runs:
            # No partition has a candidate: report the empty pool of the default
            # scope.
            runs.append(
                await self._consolidate_partition(
                    store,
                    DEFAULT_SCOPE_KEY,
                    [],
                    current_cycle,
                    default_only=default_only,
                    corpus_index=corpus_index,
                )
            )

        # --- Orphan REFLECTION sweep ---
        # Retire any pre-existing ACTIVE REFLECTION whose entire source
        # cluster has left the active set. REFLECTIONs created above keep
        # live sources, so they are naturally safe from the sweep. The sweep
        # reads each reflection's own scope, so it runs once for the store.
        orphans_retired = await self._sweep_orphan_reflections(store)

        promoted = [thought_id for run in runs for thought_id in run.promoted_ids]
        scores = {thought_id: score for run in runs for thought_id, score in run.scores.items()}
        candidates_evaluated = sum(run.candidates_evaluated for run in runs)
        skipped_gate = sum(run.skipped_gate_count for run in runs)
        edges_created = sum(run.edges_created for run in runs)
        reflections_created = sum(run.reflections_created for run in runs)
        promotion_capped = any(run.promotion_capped for run in runs)
        p1_fraction_after = (
            (store_p1_count + len(promoted)) / store_total if store_total > 0 else 0.0
        )
        # One partition's weights describe the run; several partitions' do not, and
        # each outcome in ``partitions`` carries its own.
        sole = runs[0] if len(runs) == 1 else None

        logger.info(
            "Dreaming consolidation: %d candidates, %d promoted "
            "(capped=%s, p1_fraction=%.1f%%), "
            "%d skipped gates, %d edges created, %d reflections created, "
            "%d orphan reflections retired",
            candidates_evaluated,
            len(promoted),
            promotion_capped,
            p1_fraction_after * 100.0,
            skipped_gate,
            edges_created,
            reflections_created,
            orphans_retired,
        )
        if len(runs) > 1:
            for run in runs:
                logger.info(
                    "Dreaming partition %s: %d candidates, %d promoted "
                    "(capped=%s, p1_fraction=%.1f%%), "
                    "%d skipped gates, %d edges created, %d reflections created",
                    _scope_label(run.key),
                    run.candidates_evaluated,
                    len(run.promoted_ids),
                    run.promotion_capped,
                    run.p1_fraction_after * 100.0,
                    run.skipped_gate_count,
                    run.edges_created,
                    run.reflections_created,
                )

        return ConsolidationResult(
            candidates_evaluated=candidates_evaluated,
            promoted_count=len(promoted),
            promoted_ids=promoted,
            skipped_gate_count=skipped_gate,
            scores=scores,
            edges_created=edges_created,
            reflections_created=reflections_created,
            promotion_capped=promotion_capped,
            p1_fraction_after=p1_fraction_after,
            orphans_retired=orphans_retired,
            active_signal_weights=sole.active_signal_weights if sole is not None else {},
            flat_signals=sole.flat_signals if sole is not None else [],
            partitions=outcomes,
        )

    async def _discover_partitions(
        self, store: DreamingStoreProtocol
    ) -> tuple[list[ScopeKey], int, bool]:
        """List the scope partitions a run consolidates, and count the ones it skips.

        The store names the partition of every ACTIVE thought. The default scope
        comes first, then the scope names in name order. A key outside the scope
        grammar, and the key of a thought whose metadata is not valid JSON, have
        no filter that selects their thoughts and no valid scope for a
        reflection to carry, so they are skipped.

        A neighbour search also reaches thoughts that are not ACTIVE, so the store
        counts as holding only the default scope when no ACTIVE, CREATED or DONE
        thought (the statuses a search does not leave out) has another key. An
        ARCHIVED thought is never a neighbour.

        Args:
            store: The store to ask.

        Returns:
            The partitions to consolidate, in order, the number skipped, and
            whether the store holds only the default scope.

        """
        keys = list(dict.fromkeys(await store.scope_partitions(lifecycle_status="ACTIVE")))
        valid = sorted(
            (key for key in keys if key.is_valid),
            key=lambda key: (0, "") if key.is_default else (1, key.name or ""),
        )
        default_only = all(key.is_default for key in keys)
        if default_only:
            # Local import keeps the top-of-file import surface stable.
            from engrava.domain.enums import LifecycleStatus  # noqa: PLC0415

            for status in (LifecycleStatus.CREATED, LifecycleStatus.DONE):
                others = await store.scope_partitions(lifecycle_status=status.value)
                if not all(key.is_default for key in others):
                    default_only = False
                    break
        return valid, len(keys) - len(valid), default_only

    async def _consolidate_partition(
        self,
        store: DreamingStoreProtocol,
        key: ScopeKey,
        candidates: list[ThoughtRecord],
        current_cycle: int,
        *,
        default_only: bool,
        corpus_index: KeyphraseCorpusIndex | None = None,
    ) -> _PartitionRun:
        """Consolidate one scope partition: promote, link, cluster and reflect.

        Every read of the partition carries the filter that selects its scope, so
        the candidate window, the redistributed signal weights, the P1 budget and
        the promotion cap are the partition's own, and another scope's thoughts
        take no slot in any of them. The neighbour search for dream edges is the
        one read that does not carry it when the store holds only the default
        scope: there is no other scope to exclude, and the search takes the
        unfiltered path (and, on a ``vec0`` store, the nearest-neighbour index).

        Args:
            store: The store to consolidate.
            key: The partition, a valid scope key.
            candidates: The partition's ACTIVE candidates, newest update first.
            current_cycle: Current cognitive cycle number.
            default_only: Whether the store holds only the default scope.
            corpus_index: The run's keyphrase index, shared by its partitions;
                ``None`` gives the partition's reflections an index of their own.

        Returns:
            What the partition produced.

        """
        selector = key.selector()
        ctx = DreamingContext(
            current_cycle=current_cycle,
            total_thoughts=len(candidates),
        )
        where = "" if key.is_default else f" in {_scope_label(key)}"

        # --- Reachable scoring: active-signal weight redistribution ---
        # Computed ONCE over the partition's candidate pool (pool-relative, not
        # per-thought). Flat signals (no data source this run) contribute 0
        # and their weight redistributes onto the active signals, mirroring
        # the hybrid-search precedent ``_redistribute_hybrid_weights``.
        active_weights, flat_signals = self._compute_active_weights(
            candidates,
            current_cycle=current_cycle,
        )
        if flat_signals:
            logger.info(
                "Dreaming scoring: %d signal(s) structurally flat this run%s (no data "
                "source) — weight redistributed onto active signals: %s",
                len(flat_signals),
                where,
                flat_signals,
            )

        # --- compute available P1 slots under the promotion budget ---
        # Per partition: ``current_p1_count`` is the partition's existing P1
        # count, whatever set it, so ``available_slots`` is the budget left after
        # those P1s (never negative; the budget itself has a floor of one P1).
        # Existing P1s are never demoted, so this does not bound the P1
        # population, and one scope's P1s never use another scope's budget.
        total_thoughts = await store.count_thoughts(filters=selector)
        current_p1_count = await store.count_thoughts(priority="P1", filters=selector)
        max_p1_count = max(1, int(total_thoughts * self._config.max_p1_fraction))
        available_slots = max(0, max_p1_count - current_p1_count)

        if available_slots == 0:
            logger.info(
                "dreaming.promote: P1 fraction cap reached%s (%d/%d = %.1f%%), "
                "no promotion slots available",
                where,
                current_p1_count,
                total_thoughts,
                current_p1_count * 100.0 / total_thoughts if total_thoughts else 0.0,
            )

        promoted, scores, skipped_gate, promotion_capped = await self._apply_promotions(
            store=store,
            candidates=candidates,
            ctx=ctx,
            current_cycle=current_cycle,
            available_slots=available_slots,
            promote_type_filter=self._build_promote_type_filter(),
            active_weights=active_weights,
        )

        p1_fraction_after = (
            (current_p1_count + len(promoted)) / total_thoughts if total_thoughts > 0 else 0.0
        )

        # --- Edge creation for promoted thoughts ---
        edges_created = 0
        if promoted and self._config.edges.enabled:
            edges_created = await self._create_edges_for_promoted(
                store=store,
                promoted_ids=promoted,
                current_cycle=current_cycle,
                partition=key,
                filter_neighbours=not default_only,
            )

        # --- Clustering + REFLECTION creation ---
        reflections_created = 0
        if self._config.gates.enable_reflections:
            clusters = await self._run_clustering_if_needed(store, current_cycle, partition=key)
            if clusters:
                reflections_created = await self._create_reflections(
                    store=store,
                    clusters=clusters,
                    current_cycle=current_cycle,
                    candidate_corpus=[t.content for t in candidates],
                    partition=key,
                    corpus_index=corpus_index,
                )

        return _PartitionRun(
            key=key,
            candidates_evaluated=len(candidates),
            promoted_ids=promoted,
            scores=scores,
            skipped_gate_count=skipped_gate,
            promotion_capped=promotion_capped,
            p1_fraction_after=p1_fraction_after,
            active_signal_weights=active_weights,
            flat_signals=flat_signals,
            edges_created=edges_created,
            reflections_created=reflections_created,
        )

    async def _sweep_orphan_reflections(self, store: DreamingStoreProtocol) -> int:
        """Retire REFLECTIONs whose entire source cluster has left ACTIVE.

        Thin delegation to the store-owned ``retire_orphan_reflections``
        capability, which is the single shared implementation also used by the
        Memory Hygiene GC stage. This wrapper preserves the consolidation
        call-site without binding Dreaming to a concrete backend.

        Args:
            store: The store to sweep.

        Returns:
            Number of REFLECTIONs retired during this sweep.

        """
        return await store.retire_orphan_reflections()

    def _compute_active_weights(
        self,
        candidates: list[ThoughtRecord],
        *,
        current_cycle: int,
    ) -> tuple[dict[str, float], list[str]]:
        """Compute the redistributed per-signal weights for this run.

        The promotion score is a **weighted sum over the signals active
        for the run**. A signal is active when its data source yields a
        non-default value for at least one candidate in the pool (see
        :func:`~engrava.domain.dreaming.default_signal_active`);
        an inactive signal contributes the same constant to every candidate
        and so carries no ranking information. This mirrors the hybrid-search
        precedent ``_redistribute_hybrid_weights``: the configured weights of
        the inactive signals are dropped and the remainder renormalised over
        the active set, so flat signals fall out of the denominator instead of
        dragging every score toward a constant.

        A custom signal (registered via ``custom_signals``) under a name that
        is not one of :data:`DEFAULT_SIGNALS` has no introspectable data
        source, so it is always treated as active — the operator opted into
        it deliberately. One that reuses a default name is scored
        differently: the check below is keyed on the *name*, not on which
        callable implements it, so it follows that default's own activeness
        rule (see :func:`~engrava.domain.dreaming.default_signal_active`)
        even though a different function actually computes its value.

        **Degenerate guard.** When the configured weights of the active signals
        sum to ``0.0`` (which includes no signal being active) the returned
        weights are all zero, so every score is ``0.0`` and nothing promotes —
        the exact analogue of the precedent's ``active_weight == 0 -> zeros``
        branch.

        **Pool-relative, once per run.** Activeness is decided over the whole
        candidate pool a single time; it is never recomputed per thought (a
        per-thought active set would let one thought's data presence
        over-promote thoughts that lack it).

        Args:
            candidates: The candidate pool for this consolidation run.
            current_cycle: The run's cycle number (drives the cycle-based
                ``recency`` / ``staleness`` activeness).

        Returns:
            A ``(weights, flat_signals)`` pair. ``weights`` maps every
            configured signal name to its effective (renormalised) weight —
            ``0.0`` for inactive signals. ``flat_signals`` is the sorted list
            of configured signals found inactive this run.

        """
        active_names: list[str] = []
        flat_signals: list[str] = []
        for name in self._signals:
            if name in DEFAULT_SIGNALS:
                is_active = default_signal_active(
                    name,
                    candidates,
                    current_cycle=current_cycle,
                    access_tracking_enabled=self._config.access_tracking_enabled,
                )
            else:
                # Custom signal — no introspectable data source; treat as active.
                is_active = True
            if is_active:
                active_names.append(name)
            else:
                flat_signals.append(name)

        active_weight = sum(self._signals[name][1] for name in active_names)
        if active_weight == 0.0:
            # No active signal (or all active weights zero) -> nothing promotes.
            weights = dict.fromkeys(self._signals, 0.0)
            return weights, sorted(flat_signals)

        weights = {
            name: (self._signals[name][1] / active_weight if name in active_names else 0.0)
            for name in self._signals
        }
        return weights, sorted(flat_signals)

    async def _apply_promotions(
        self,
        *,
        store: DreamingStoreProtocol,
        candidates: list[ThoughtRecord],
        ctx: DreamingContext,
        current_cycle: int,
        available_slots: int,
        promote_type_filter: frozenset[object],
        active_weights: dict[str, float],
    ) -> tuple[list[str], dict[str, float], int, bool]:
        """Score candidates and promote qualifying thoughts to P1.

        Separated from ``run_consolidation`` to keep per-method complexity
        within bounds.

        Args:
            store: The store to write promotion updates to.
            candidates: Active thoughts to evaluate.
            ctx: Scoring context for this pass.
            current_cycle: Current cognitive cycle (for gate checks).
            available_slots: Maximum number of new P1 promotions allowed.
            promote_type_filter: Frozenset of ``ThoughtType`` values eligible
                for promotion (``promote_targets``).
            active_weights: Redistributed per-signal weights for this run (see
                :meth:`_compute_active_weights`), applied by
                :meth:`_compute_score`.

        Returns:
            Tuple of ``(promoted_ids, scores, skipped_gate_count, promotion_capped)``.

        """
        promoted: list[str] = []
        scores: dict[str, float] = {}
        skipped_gate = 0
        promotion_capped = False
        filtered_metadata = 0

        for thought in candidates:
            score = self._compute_score(thought, ctx, active_weights)
            scores[thought.thought_id] = score

            if not self._passes_gates(thought, current_cycle):
                skipped_gate += 1
                continue

            # Metadata-aware eligibility filter — a separate exit from gate
            # checks so the observability counter can distinguish gate
            # skips (threshold/cycle) from metadata skips (perspective /
            # is_self / confidence / content_type).
            if not _is_eligible_for_dreaming(thought, self._config):
                filtered_metadata += 1
                continue

            if score > self._config.promote_threshold:
                # Per-run cap reached - continue scoring but stop promoting, so
                # ``scores`` covers every candidate of the window.
                if len(promoted) >= self._config.gates.max_promoted_per_run:
                    continue
                # Skip thoughts already at P1 — they are counted in
                # ``current_p1_count`` and must not consume a new slot.
                if thought.priority.value == "P1":
                    continue
                # P1 promotion budget used -- continue scoring but stop promoting
                if len(promoted) >= available_slots:
                    promotion_capped = True
                    continue
                # promote_targets type filter
                if thought.thought_type not in promote_type_filter:
                    continue
                await store.update_thought(thought.thought_id, priority="P1")
                promoted.append(thought.thought_id)

        if filtered_metadata > 0:
            logger.debug(
                "dreaming filter: %d/%d candidates rejected by metadata filter (cycle %d)",
                filtered_metadata,
                len(candidates),
                current_cycle,
            )

        return promoted, scores, skipped_gate, promotion_capped

    def _compute_score(
        self,
        thought: ThoughtRecord,
        ctx: DreamingContext,
        active_weights: dict[str, float] | None = None,
    ) -> float:
        """Compute the promotion score as a weighted sum of the signal values.

        When ``active_weights`` is provided (the consolidation path always
        passes it), each signal's value is multiplied by the weight
        :meth:`_compute_active_weights` gives it; an inactive signal's weight
        there is ``0.0``.

        When ``active_weights`` is ``None`` (direct callers / unit tests) the
        raw configured weights are used unchanged. **On this compatibility
        path a structurally-flat signal still consumes its weight**; it exists
        only for direct callers. The consolidation path MUST pass the
        redistributed ``active_weights`` from
        :meth:`_compute_active_weights` — it is the only production caller and
        always does. Do not add a new production caller that omits them.

        Args:
            thought: The thought to score.
            ctx: Consolidation context.
            active_weights: Effective per-signal weights for this run, or
                ``None`` to use the raw configured weights.

        Returns:
            Weighted score (typically in ``[0.0, 1.0]``).

        """
        total = 0.0
        for name, (signal_fn, raw_weight) in self._signals.items():
            weight = raw_weight if active_weights is None else active_weights.get(name, 0.0)
            if weight == 0.0:
                continue
            total += signal_fn(thought, ctx) * weight
        return total

    def _passes_gates(self, thought: ThoughtRecord, current_cycle: int) -> bool:
        """Check whether a thought meets the minimum gate thresholds.

        When ``allow_zero_confirmation`` is ``True`` the confirmation
        gate is bypassed, allowing freshly ingested thoughts (with
        zero confirmations) to be eligible for promotion.  The
        minimum-age gate is always enforced.

        Args:
            thought: The thought to check.
            current_cycle: Current cycle number.

        Returns:
            ``True`` if all active gates are satisfied.

        """
        gates = self._config.gates
        age = current_cycle - thought.created_cycle
        if age < gates.min_age_cycles:
            return False
        if gates.allow_zero_confirmation:
            return True
        return thought.confirmation_count >= gates.min_confirmations

    def _build_promote_type_filter(self) -> frozenset[object]:
        """Return the set of thought types eligible for priority promotion.

        Determined by ``DreamingConfig.promote_targets``.

        Returns:
            Frozenset of ``ThoughtType`` values that may be promoted.

        """
        from engrava.domain.enums import ThoughtType  # noqa: PLC0415

        target = self._config.promote_targets
        if target == "OBS_ONLY":
            return frozenset({ThoughtType.OBSERVATION})
        if target == "REFL_ONLY":
            return frozenset({ThoughtType.REFLECTION})
        # "ALL"
        return frozenset({ThoughtType.OBSERVATION, ThoughtType.REFLECTION})

    async def _create_edges_for_promoted(
        self,
        store: DreamingStoreProtocol,
        promoted_ids: list[str],
        current_cycle: int,
        partition: ScopeKey = DEFAULT_SCOPE_KEY,
        *,
        filter_neighbours: bool = True,
    ) -> int:
        """Create ``ASSOCIATED`` edges from promoted thoughts to neighbours.

        For each promoted thought that has a stored embedding, find the
        ``top_k`` most similar thoughts of the same scope (above
        ``min_similarity``) and create an ``ASSOCIATED`` edge with
        ``source=DREAMING``. The neighbour search carries the partition's scope
        filter, applied before ``top_k``, so a closer thought of another scope
        neither becomes a neighbour nor takes a slot from one of this scope. A
        filter makes the store scan every vector exactly, so a run over a store
        that holds only the default scope passes ``filter_neighbours=False`` and
        uses the unfiltered search.

        Idempotent: skips edges that already exist (``UNIQUE``
        constraint on ``(from_thought_id, to_thought_id, edge_type)``).
        Also skips if an edge between the two thoughts already exists
        with any type to avoid overriding user-created edges.

        Args:
            store: The store instance to create edges in.
            promoted_ids: IDs of thoughts just promoted.
            current_cycle: Current cognitive cycle.
            partition: The scope partition the promoted thoughts belong to.
            filter_neighbours: Whether the neighbour search carries the
                partition's scope filter.

        Returns:
            Number of edges successfully created.

        """
        import struct  # noqa: PLC0415

        from engrava.domain.enums import EdgeType, KnowledgeSource  # noqa: PLC0415
        from engrava.domain.models.edge import EdgeRecord  # noqa: PLC0415

        edge_cfg = self._config.edges
        created = 0

        # The stage is one unit and writes nothing when it meets a damaged record, so
        # every promoted thought's edges are read before the first edge is written, and
        # the loop below reads none again: it keeps this adjacency up to date with the
        # edges it adds, so a thought sees the edges written for the thoughts before it.
        embeddings, adjacency = await _read_promoted_links(store, promoted_ids)

        async with store.suspend_auto_commit():
            for thought_id in promoted_ids:
                embedding = embeddings.get(thought_id)
                if embedding is None:
                    continue

                vector = list(
                    struct.unpack(f"{embedding.dimension}f", embedding.vector_blob),
                )

                # Intentionally at the default archived-exclusion: a forgotten
                # (archived) thought must not accrue new dreaming edges, so we do
                # NOT pass include_archived=True here. Only live neighbours are
                # eligible edge endpoints.
                neighbours = await store.search_similar(
                    vector,
                    top_k=edge_cfg.top_k + 1,
                    threshold=edge_cfg.min_similarity,
                    filters=partition.selector() if filter_neighbours else None,
                )

                connected_ids = adjacency[thought_id]

                for neighbour_id, similarity in neighbours:
                    if neighbour_id == thought_id:
                        continue
                    if neighbour_id in connected_ids:
                        continue
                    if created >= edge_cfg.top_k * len(promoted_ids):
                        break

                    edge = EdgeRecord(
                        edge_id=str(uuid.uuid4()),
                        from_thought_id=thought_id,
                        to_thought_id=neighbour_id,
                        edge_type=EdgeType.ASSOCIATED,
                        weight=min(edge_cfg.edge_weight_factor * similarity, 1.0),
                        created_cycle=current_cycle,
                        source=KnowledgeSource.DREAMING,
                    )
                    try:
                        await store.create_edge(edge)
                        created += 1
                        connected_ids.add(neighbour_id)
                        if neighbour_id in adjacency:
                            adjacency[neighbour_id].add(thought_id)
                    except DuplicateEdgeError:
                        # Only an exact directed-endpoint + type duplicate is a
                        # benign skip. Any other integrity failure (CHECK,
                        # trigger, FK) propagates rather than being silenced.
                        logger.debug(
                            "Edge %s→%s already exists, skipping",
                            thought_id,
                            neighbour_id,
                        )

        return created

    # ------------------------------------------------------------------
    # Clustering / Early-stop guard
    # ------------------------------------------------------------------

    async def _run_clustering_if_needed(
        self,
        store: DreamingStoreProtocol,
        current_cycle: int,
        partition: ScopeKey = DEFAULT_SCOPE_KEY,
    ) -> list[frozenset[str]]:
        """Apply the early-stop guard before delegating to ``_build_clusters``.

        Counts the current number of eligible (ACTIVE, OBSERVATION)
        candidates of the partition and compares with the count remembered for
        that partition from the previous run that clustered it.
        When the delta is below ``DreamingGates.clustering_min_new_candidates``
        the partition's clustering phase is skipped entirely and an empty list
        is returned; signals, promotion, and edge creation are unaffected.
        Each partition has its own remembered count, so another scope's growth
        neither triggers nor suppresses this one's clustering.

        The guard is bypassed on a partition's very first run (no previous
        count is stored for it yet) and when ``clustering_min_new_candidates``
        is ``0`` (opt-out).

        Args:
            store: The store instance to read candidate counts from.
            current_cycle: Current cognitive cycle.
            partition: The scope partition to cluster.

        Returns:
            Clusters from ``_build_clusters``, or an empty list if the
            early-stop guard fires.

        """
        min_new = self._config.gates.clustering_min_new_candidates

        # Count eligible candidates using the same type filter as _build_clusters.
        allowed_types = self._config.gates.cluster_allowed_types
        selector = partition.selector()
        current_count = 0
        for ttype in allowed_types:
            current_count += await store.count_thoughts(
                lifecycle_status="ACTIVE",
                thought_type=ttype,
                filters=selector,
            )

        last_count = self._last_clustering_candidate_counts.get(partition)
        if min_new > 0 and last_count is not None:
            new_count = current_count - last_count
            if new_count < min_new:
                logger.info(
                    "Skipping clustering in cycle %d: only %d new candidates "
                    "(< %d threshold). Signals and promotion still executed.",
                    current_cycle,
                    new_count,
                    min_new,
                )
                return []

        self._last_clustering_candidate_counts[partition] = current_count
        return await self._build_clusters(store, current_cycle, partition=partition)

    async def _build_clusters(
        self,
        store: DreamingStoreProtocol,
        current_cycle: int,
        partition: ScopeKey = DEFAULT_SCOPE_KEY,
    ) -> list[frozenset[str]]:
        """Build thought clusters of one scope partition using ASSOCIATED edges.

        Runs Label Propagation (LPA) over the ASSOCIATED edge graph.
        Falls back to cosine-similarity agglomerative clustering when
        the graph is explicitly configured to use it. When
        ``cold_start_clustering`` is enabled and the LPA edge graph is
        empty, the same agglomerative path runs within this cycle so
        clustering still succeeds on a fresh or sparse graph.

        Only the partition's own thoughts take part: the agglomerative and
        cold-start paths cluster the partition's candidates, and the LPA path
        reads only the edges whose two endpoints are in the partition (the
        endpoint filter is applied before the edge read's limit), so a legacy
        edge across scopes bridges nothing and a thought of another scope cannot
        join two components of this one.

        The LPA edge read returns at most ``_CLUSTER_EDGE_READ_LIMIT`` edges,
        newest first. When it returns exactly that many, older edges of the
        partition may be missing from the graph, and one WARNING per call
        names the partition and the limit.

        Args:
            store: The store instance to read edges and embeddings from.
            current_cycle: Current cognitive cycle (named in this method's
                log messages; the clustering does not depend on it).
            partition: The scope partition to cluster.

        Returns:
            List of disjoint clusters, each a frozen set of thought IDs.
            Only clusters with at least ``min_cluster_size`` members are
            returned.

        """
        logger.debug("_build_clusters called at cycle %d", current_cycle)
        gates = self._config.gates
        min_size = gates.min_cluster_size
        algorithm = gates.cluster_algorithm

        from engrava.domain.enums import EdgeType, KnowledgeSource  # noqa: PLC0415

        if algorithm == "agglomerative":
            # Graph-independent path: cluster ACTIVE candidates of the
            # allowed types (default: OBSERVATION only). See
            # ``_cold_start_agglomerative_clusters`` for the pool build.
            clusters = await self._cold_start_agglomerative_clusters(store, partition)
        else:
            # LPA path: operates over the dream-created ASSOCIATED edge graph.
            all_edges = await store.list_edges(
                edge_type=EdgeType.ASSOCIATED,
                source=KnowledgeSource.DREAMING,
                endpoint_filters=partition.selector(),
                limit=_CLUSTER_EDGE_READ_LIMIT,
            )
            if len(all_edges) >= _CLUSTER_EDGE_READ_LIMIT:
                logger.warning(
                    "Dreaming clustering: the edge read of %s returned its limit of %d edges at "
                    "cycle %d; older edges may have been left out of clustering",
                    _scope_label(partition),
                    _CLUSTER_EDGE_READ_LIMIT,
                    current_cycle,
                )

            adjacency: dict[str, set[str]] = {}
            for edge in all_edges:
                a, b = edge.from_thought_id, edge.to_thought_id
                adjacency.setdefault(a, set()).add(b)
                adjacency.setdefault(b, set()).add(a)

            if not adjacency:
                if gates.cold_start_clustering:
                    logger.info(
                        "Dreaming clustering: LPA edge graph empty at cycle %d; "
                        "falling back to cold-start agglomerative clustering.",
                        current_cycle,
                    )
                    clusters = await self._cold_start_agglomerative_clusters(store, partition)
                else:
                    return []
            else:
                clusters = _lpa_clusters(adjacency)

        # Reject oversized clusters (single-link chaining guard).
        # Clusters exceeding max_cluster_size are dropped entirely — their
        # member thoughts remain as ungrouped OBSERVATIONs with no REFLECTION.
        max_size = gates.max_cluster_size
        if max_size is not None:
            oversized = [c for c in clusters if len(c) > max_size]
            if oversized:
                logger.info(
                    "Rejected %d cluster(s) exceeding max_cluster_size=%d at cycle %d (sizes: %s)",
                    len(oversized),
                    max_size,
                    current_cycle,
                    sorted((len(c) for c in oversized), reverse=True)[:5],
                )
                clusters = [c for c in clusters if len(c) <= max_size]

        return [c for c in clusters if len(c) >= min_size]

    async def _cold_start_agglomerative_clusters(
        self,
        store: DreamingStoreProtocol,
        partition: ScopeKey = DEFAULT_SCOPE_KEY,
    ) -> list[frozenset[str]]:
        """Cluster the eligible candidate pool of a partition with agglomerative clustering.

        Builds the candidate pool from ``ACTIVE`` thoughts of the partition's scope
        and of the configured ``cluster_allowed_types`` (default: ``OBSERVATION``
        only) and runs the cosine-similarity agglomerative backend over it. This path is
        graph-independent, so it produces clusters even when no dream
        ``ASSOCIATED`` edges exist yet — the shared mechanism behind both the
        explicit ``cluster_algorithm="agglomerative"`` mode and the opt-in
        ``cold_start_clustering`` fallback for the ``"lpa"`` path.

        Excluding ``REFLECTION`` from the default pool prevents the
        meta-reflection cascade where REFLECTIONs created in cycle N get
        re-clustered into even more abstract meta-REFLECTIONs in cycle N+1.

        The candidate query is bounded by ``candidates_limit`` so a large
        active set cannot make the O(n^2) similarity matrix unbounded. The bound
        applies to the partition's own candidates.

        Args:
            store: The store instance to read candidates and embeddings from.
            partition: The scope partition whose candidates are clustered.

        Returns:
            List of disjoint clusters, each a frozen set of thought IDs. An
            empty list when no eligible candidates have stored embeddings.

        """
        gates = self._config.gates
        allowed_types = gates.cluster_allowed_types
        selector = partition.selector()
        if len(allowed_types) == 1:
            candidates = await store.list_thoughts(
                lifecycle_status="ACTIVE",
                thought_type=allowed_types[0],
                filters=selector,
                limit=self._config.candidates_limit,
            )
        else:
            # Union over multiple types (rare path; keeps behaviour
            # correct if operator opts into meta-consolidation).
            candidates = []
            for ttype in allowed_types:
                candidates.extend(
                    await store.list_thoughts(
                        lifecycle_status="ACTIVE",
                        thought_type=ttype,
                        filters=selector,
                        limit=self._config.candidates_limit,
                    )
                )
        cluster_fn = (
            self._agglomerative_clusters
            if self._config.clustering_backend == "numpy"
            else self._agglomerative_clusters_python_legacy
        )
        return await cluster_fn(
            store=store,
            node_ids=[t.thought_id for t in candidates],
            threshold=gates.cluster_similarity_threshold,
        )

    @staticmethod
    async def _agglomerative_clusters(  # noqa: C901
        store: DreamingStoreProtocol,
        node_ids: list[str],
        threshold: float,
    ) -> list[frozenset[str]]:
        """Cosine-similarity agglomerative clustering (single-linkage).

        Groups thoughts whose cosine similarity exceeds ``threshold``.
        Only thoughts with stored embeddings are considered; others are
        dropped silently.

        **Implementation:** similarity matrix computed with
        numpy matmul. For N candidates with embedding dim D, memory
        footprint of the N x N float32 similarity matrix is ``4 * N**2``
        bytes. For N greater than ``_VECTORIZED_CLUSTERING_CHUNK_SIZE``
        a chunked mode processes rows in blocks to bound peak RAM.
        Mathematically identical to the pure-Python loop (modulo
        float32 accumulation noise).

        Args:
            store: Store to read embeddings from.
            node_ids: Candidate thought IDs to cluster.
            threshold: Minimum cosine similarity to link two thoughts.

        Returns:
            List of clusters as frozen sets of thought IDs.

        """
        import struct  # noqa: PLC0415

        import numpy as np  # noqa: PLC0415

        # --- Load embeddings -------------------------------------------
        vectors: dict[str, list[float]] = {}
        for tid in node_ids:
            emb = await store.get_embedding(tid)
            if emb is None:
                continue
            vec = list(struct.unpack(f"{emb.dimension}f", emb.vector_blob))
            # Drop all-zero vectors (the pure-Python path skips them
            # via the ``norm == 0.0`` guard).
            if any(vec):
                vectors[tid] = vec

        ids = list(vectors)
        if not ids:
            return []

        # --- Union-Find ------------------------------------------------
        parent: dict[str, str] = {tid: tid for tid in ids}

        def find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x: str, y: str) -> None:
            ra, rb = find(x), find(y)
            if ra != rb:
                parent[ra] = rb

        # --- Build similarity matrix (numpy, vectorized) --------------
        mat = np.asarray(
            [vectors[tid] for tid in ids],
            dtype=np.float32,
        )
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.clip(norms, 1e-12, None)
        mat_n = mat / norms

        n = len(ids)
        chunk = _VECTORIZED_CLUSTERING_CHUNK_SIZE

        if n <= chunk:
            # Single-shot matmul — N x N sim matrix fits in RAM.
            sim = mat_n @ mat_n.T
            # Upper triangle (k=1 excludes the diagonal / self-pairs).
            mask = np.triu(sim >= threshold, k=1)
            pair_rows, pair_cols = np.where(mask)
            for i, j in zip(pair_rows.tolist(), pair_cols.tolist(), strict=False):
                union(ids[i], ids[j])
        else:
            # Chunked mode: process rows in blocks to bound memory.
            for start in range(0, n, chunk):
                end = min(start + chunk, n)
                block = mat_n[start:end]
                sim_block = block @ mat_n.T
                mask = sim_block >= threshold
                local_rows, cols = np.where(mask)
                for lr, c in zip(local_rows.tolist(), cols.tolist(), strict=False):
                    global_i = start + lr
                    # Skip diagonal + lower triangle to preserve the
                    # "upper-triangle once" semantics of the single-shot
                    # path. (Duplicates would be idempotent under union
                    # but wasted work.)
                    if c <= global_i:
                        continue
                    union(ids[global_i], ids[c])

        # --- Group by root --------------------------------------------
        groups: dict[str, set[str]] = {}
        for tid in ids:
            root = find(tid)
            groups.setdefault(root, set()).add(tid)

        return [frozenset(members) for members in groups.values()]

    @staticmethod
    async def _agglomerative_clusters_python_legacy(  # noqa: C901
        store: DreamingStoreProtocol,
        node_ids: list[str],
        threshold: float,
    ) -> list[frozenset[str]]:
        """Pure-Python O(N²) cosine-similarity clustering (escape hatch).

        Mathematically equivalent to ``_agglomerative_clusters`` but
        uses a nested Python loop instead of numpy matmul.  Provided
        as a debugging escape hatch via
        ``DreamingConfig.clustering_backend = "python"`` — useful if
        a float32 numerical discrepancy between backends is ever
        suspected.

        **Do not use in production** -- this path is the O(N^2)
        pure-Python loop.

        Args:
            store: Store to read embeddings from.
            node_ids: Candidate thought IDs to cluster.
            threshold: Minimum cosine similarity to link two thoughts.

        Returns:
            List of clusters as frozen sets of thought IDs.

        """
        import math  # noqa: PLC0415
        import struct  # noqa: PLC0415

        # --- Load embeddings ------------------------------------------
        vectors: dict[str, list[float]] = {}
        for tid in node_ids:
            emb = await store.get_embedding(tid)
            if emb is None:
                continue
            vec = list(struct.unpack(f"{emb.dimension}f", emb.vector_blob))
            if any(vec):
                vectors[tid] = vec

        ids = list(vectors)
        if not ids:
            return []

        # --- Union-Find -----------------------------------------------
        parent: dict[str, str] = {tid: tid for tid in ids}

        def find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x: str, y: str) -> None:
            ra, rb = find(x), find(y)
            if ra != rb:
                parent[ra] = rb

        # --- Pure-Python nested loop ----------------------------------
        norms = {tid: math.sqrt(sum(v * v for v in vectors[tid])) for tid in ids}
        for i, a in enumerate(ids):
            na = norms[a]
            if na == 0.0:
                continue
            for b in ids[i + 1 :]:
                nb = norms[b]
                if nb == 0.0:
                    continue
                dot = sum(x * y for x, y in zip(vectors[a], vectors[b], strict=False))
                sim_val = dot / (na * nb)
                if sim_val >= threshold:
                    union(a, b)

        # --- Group by root --------------------------------------------
        groups: dict[str, set[str]] = {}
        for tid in ids:
            groups.setdefault(find(tid), set()).add(tid)

        return [frozenset(members) for members in groups.values()]

    # ------------------------------------------------------------------
    # REFLECTION creation
    # ------------------------------------------------------------------

    async def _create_reflections(  # noqa: C901, PLR0912, PLR0915
        self,
        store: DreamingStoreProtocol,
        clusters: list[frozenset[str]],
        current_cycle: int,
        candidate_corpus: list[str] | None = None,
        *,
        override_valid_from: str | None = None,
        override_valid_until: str | None = None,
        partition: ScopeKey = DEFAULT_SCOPE_KEY,
        corpus_index: KeyphraseCorpusIndex | None = None,
    ) -> int:
        """Create REFLECTION thoughts from clustered thought sets of one scope partition.

        Every reflection belongs to the partition: it carries the partition's scope
        in ``metadata["scope"]`` (absent for the default scope), and the idempotence
        lookup sees only reflections of that scope. The clusters are the partition's
        own (see ``_build_clusters``), so this method does not check the members'
        scope again.

        A member that already has an inbound ``CONSOLIDATED_FROM`` edge from an
        ``ACTIVE`` REFLECTION of its own scope is left out of the cluster before
        the steps below, so the REFLECTION summarises only what is new, provided
        that still leaves ``min_cluster_size`` members. When it would leave
        none, the cluster is skipped. When it would leave fewer than
        ``min_cluster_size`` but at least one, the excluded members stay and
        the whole cluster is processed, so a lone newcomer is not orphaned.

        For each cluster:

        1. Compute centroid embedding (mean of member vectors).
        2. Build structured content (top-N keywords + member IDs).
        3. Derive an idempotence hash from the sorted, eligibility-filtered
           member IDs (a cluster member the metadata filter rejects does not
           feed the hash). Outside the default scope the hash covers the scope
           too; a default-scope hash is the hash of the member IDs alone.
        4. Skip if a REFLECTION of the same scope with the same hash already
           exists (in any lifecycle status).
        5. Derive the REFLECTION's valid-time extent from its members
           (see ``derive_reflection_extent``), unless the caller pins an
           explicit override.
        6. Persist the REFLECTION thought, centroid embedding, and
           ``CONSOLIDATED_FROM`` edges to each cluster member.

        Args:
            store: Store to read embeddings from and write to.
            clusters: Disjoint clusters returned by ``_build_clusters()``.
            current_cycle: Cycle used for created/updated_cycle fields.
            candidate_corpus: Content strings of the parent candidate
                set the clusters were drawn from.  Forwarded to the v2
                content builder as the IDF document set so
                ``top_keyphrases`` get meaningful TF-IDF scores.  When
                omitted the builder degenerates to a
                tie-broken-by-phrase ordering — that is the documented
                empty-corpus behaviour, but production callsites should
                always supply the corpus to keep the enrichment
                substantive.
            override_valid_from: When non-``None``, every REFLECTION
                created in this call takes this ISO-8601 ``valid_from``
                instead of the value derived from its members.  ``None``
                (the default) means "derive from members" — it does
                **not** force an open lower bound; an open lower bound is
                only produced when the derivation itself yields ``None``.
            override_valid_until: When non-``None``, every REFLECTION
                created in this call takes this ISO-8601 ``valid_until``
                instead of the derived value.  ``None`` (the default)
                means "derive from members", mirroring
                ``override_valid_from``.
            partition: The scope partition the clusters belong to. Its filter
                scopes the idempotence lookup; its name is the reflections'
                scope.
            corpus_index: The run's keyphrase index, so a text the run has
                already tokenised, and a corpus it has already counted, are
                not done again. ``None`` (a direct call) uses an index that
                lives for this call only. The reflections are the same either way.

        Returns:
            Number of new REFLECTION thoughts persisted.

        """
        import hashlib  # noqa: PLC0415
        import json  # noqa: PLC0415
        import struct  # noqa: PLC0415

        from engrava.domain.enums import (  # noqa: PLC0415
            EdgeType,
            KnowledgeSource,
            LifecycleStatus,
            Priority,
            ThoughtType,
        )
        from engrava.domain.models.edge import EdgeRecord  # noqa: PLC0415
        from engrava.domain.models.thought import ThoughtRecord  # noqa: PLC0415
        from engrava.extensions.dreaming_cluster_quality import (  # noqa: PLC0415
            cosine_refusal_reason,
            has_consistent_entities,
            has_contradictory_members,
            has_duplicate_content_members,
            has_meaningful_keyphrases,
            is_external_source_homogeneous,
            is_low_cohesion,
            is_persona_only_cluster,
        )
        from engrava.extensions.dreaming_reflection_content import (  # noqa: PLC0415
            build_reflection_content_v2,
        )
        from engrava.extensions.dreaming_reflection_extent import (  # noqa: PLC0415
            derive_reflection_extent,
        )

        # Resolve cluster algorithm at the callsite — the dreaming
        # extension does not retain it as instance state, but the v2
        # content builder needs it for the ``cluster_algorithm``
        # field.
        algorithm = self._config.gates.cluster_algorithm

        created = 0
        # Per-gate rejection counters — populated by the cluster quality
        # gating loop below and emitted via a single summary ``INFO`` log
        # line once the consolidation pass is over (zero counts stay
        # silent).
        gating_rejections: dict[str, int] = {
            "duplicate_members": 0,
            "persona_only": 0,
            "contradictory_members": 0,
            "low_cohesion": 0,
            "external_source_mixed": 0,
            "named_entity_inconsistent": 0,
            "generic_keyphrases": 0,
        }

        # ----------------------------------------------------------
        # PRE-PASS — compute cross-cluster phrase document frequency
        # ----------------------------------------------------------
        #
        # The pre-pass enumerates every cluster's raw TF-IDF
        # keyphrases ahead of the main loop so the boilerplate filter
        # has a corpus-wide phrase-frequency picture before any
        # REFLECTION is materialised.  The map produced here is fed
        # to ``build_reflection_content_v2`` as the
        # ``cluster_phrase_df`` / ``total_clusters`` pair — the
        # in-builder filter is the actual decision point, the
        # pre-pass merely collects the statistics.  Clusters that
        # would be dropped by the eligibility filter on the main
        # loop are still counted here intentionally: the document-
        # frequency signal is more robust when computed over every
        # cluster the run considered, not just the survivors.
        from engrava.extensions.dreaming_keyphrases import (  # noqa: PLC0415 -- local import keeps the top-of-file import surface stable
            KeyphraseCorpusIndex,
            compute_cluster_phrase_frequency,
            top_keyphrases_tfidf,
        )

        if corpus_index is None:
            corpus_index = KeyphraseCorpusIndex()
        prepass_corpus: list[str] = []
        prepass_cluster_thoughts: list[list[ThoughtRecord]] = []
        for cluster in clusters:
            cluster_members: list[ThoughtRecord] = []
            for tid in sorted(cluster):
                try:
                    thought = await store.get_thought(tid)
                except CorruptRecordError:
                    raise
                except Exception:  # noqa: BLE001
                    logger.debug(
                        "pre-pass: could not retrieve thought %s for "
                        "phrase-frequency tally; skipping",
                        tid,
                    )
                    continue
                if thought is not None:
                    cluster_members.append(thought)
                    prepass_corpus.append(thought.content)
            prepass_cluster_thoughts.append(cluster_members)

        raw_keyphrases_per_cluster: list[list[dict[str, float | str]]] = [
            top_keyphrases_tfidf(
                members,
                corpus=prepass_corpus,
                top_n=self._config.top_keyphrases_count,
                corpus_index=corpus_index,
            )
            if members
            else []
            for members in prepass_cluster_thoughts
        ]
        cluster_phrase_df = compute_cluster_phrase_frequency(
            raw_keyphrases_per_cluster,
        )
        total_clusters = len(clusters)

        # Reflections read while checking members for an active reflection, by id
        # (``None`` for a dangling edge), so each is read once per pass.
        reflection_cache: dict[str, ThoughtRecord | None] = {}

        # The stage is one unit and writes nothing when it meets a damaged record, so
        # every read of a stored record happens before its first write, and the write
        # loop below reads none again. The member reads are the pre-pass above (the
        # loop uses the records it returned); this is the other half: each eligible
        # member's links (its inbound edges, and the reflection each names) across ALL
        # clusters. Clusters are disjoint, so a reflection written for one cluster
        # never links a member of another and the answers cannot change once the
        # writes begin.
        linked_to_active_reflection: dict[str, bool] = {}
        for members in prepass_cluster_thoughts:
            for member in members:
                if _is_eligible_for_dreaming(member, self._config):
                    linked_to_active_reflection[member.thought_id] = await _is_in_active_reflection(
                        store, member, reflection_cache
                    )

        async with store.suspend_auto_commit():
            for cluster, prepass_members in zip(clusters, prepass_cluster_thoughts, strict=True):
                raw_member_ids = sorted(cluster)

                # --- Resolve cluster members (thoughts + embeddings keyed by id) ---
                # The thoughts are the ones the pre-pass read: a member is read from
                # the store once per pass, never again inside the write loop, so no
                # damage that appears after that read can be met after the first write.
                resolved_thoughts: dict[str, ThoughtRecord] = {
                    member.thought_id: member for member in prepass_members
                }
                resolved_vectors: dict[str, list[float]] = {}
                for tid in raw_member_ids:
                    emb = await store.get_embedding(tid)
                    if emb is not None:
                        vec = list(struct.unpack(f"{emb.dimension}f", emb.vector_blob))
                        resolved_vectors[tid] = vec

                # --- Metadata-aware eligibility filter ---
                # Filtered subset feeds the cluster hash, the centroid
                # embedding, the structured content payload and the
                # CONSOLIDATED_FROM lineage edges.  A cluster with too few
                # eligible members is dropped entirely — the threshold
                # parameter lives on DreamingGates.
                eligible_member_ids = [
                    tid
                    for tid in raw_member_ids
                    if tid in resolved_thoughts
                    and _is_eligible_for_dreaming(
                        resolved_thoughts[tid],
                        self._config,
                    )
                ]

                # --- A member of an ACTIVE reflection is not consolidated again ---
                # A reflection summarises its members as they were; new
                # neighbours consolidate among themselves instead of minting a
                # second reflection over largely the same members. Once the
                # reflection is retired the exclusion ends, and the idempotence
                # hash below still finds it for an unchanged member set. The
                # rule applies to whatever ``cluster_allowed_types`` admits.
                #
                # The exclusion applies only when the members it leaves still
                # form a cluster. With none left there is nothing new to
                # summarise and the cluster is skipped. With at least one but
                # fewer than ``min_cluster_size`` left, the excluded members are
                # kept and the whole cluster continues, so a
                # lone newcomer is summarised with its neighbours (in a
                # reflection that overlaps the earlier one) instead of being
                # left out of every reflection for good.
                unreflected_ids = [
                    tid for tid in eligible_member_ids if not linked_to_active_reflection[tid]
                ]
                if not unreflected_ids:
                    continue
                if len(unreflected_ids) >= self._config.gates.min_cluster_size:
                    eligible_member_ids = unreflected_ids
                if len(eligible_member_ids) < self._config.gates.min_cluster_size:
                    continue

                # From here onward only the filtered subset participates.
                member_ids = eligible_member_ids
                member_thoughts: list[ThoughtRecord] = [
                    resolved_thoughts[tid] for tid in member_ids
                ]
                member_vectors: list[list[float]] = [
                    resolved_vectors[tid] for tid in member_ids if tid in resolved_vectors
                ]
                max_priority: Priority = Priority.P4
                for thought in member_thoughts:
                    max_priority = min(max_priority, thought.priority)

                # --- Cluster quality gating ---
                # Six content-quality gates run on the resolved member
                # subset before idempotence + REFLECTION materialisation,
                # skipping clusters that look like dedup escapes, persona
                # dumps, contradictory mixes, loose-cohesion bags,
                # source-mixed clusters, or named-entity-inconsistent
                # groupings.  The seventh gate (meaningful keyphrases)
                # needs the built content payload and fires below.  The
                # whole block is bypassed when the operator flips
                # ``cluster_quality_gating_enabled`` to ``False`` for
                # ablation testing.  First failure rejects the cluster
                # and increments the per-gate counter for the summary
                # log line emitted at the end of the consolidation pass.
                if self._config.gates.cluster_quality_gating_enabled:
                    is_dup, dup_count = has_duplicate_content_members(member_thoughts)
                    if is_dup:
                        gating_rejections["duplicate_members"] += 1
                        logger.info(
                            "Skipping cluster %s: %d duplicate-content member(s)",
                            cluster,
                            dup_count,
                        )
                        continue

                    is_persona, persona_ratio = is_persona_only_cluster(
                        member_thoughts,
                        persona_threshold=(self._config.gates.cluster_quality_persona_threshold),
                    )
                    if is_persona:
                        gating_rejections["persona_only"] += 1
                        logger.info(
                            "Skipping cluster %s: persona-only ratio %.2f",
                            cluster,
                            persona_ratio,
                        )
                        continue

                    is_contradictory, contradiction_reasons = has_contradictory_members(
                        member_thoughts,
                    )
                    if is_contradictory:
                        gating_rejections["contradictory_members"] += 1
                        logger.info(
                            "Skipping cluster %s: contradictory members %s",
                            cluster,
                            contradiction_reasons,
                        )
                        continue

                    is_loose, cohesion_score = is_low_cohesion(
                        member_vectors,
                        cohesion_threshold=(self._config.gates.cluster_quality_cohesion_threshold),
                    )
                    if is_loose:
                        gating_rejections["low_cohesion"] += 1
                        if math.isnan(cohesion_score):
                            # Refused, not scored: say why instead of printing a
                            # score that was never computed.
                            logger.info(
                                "Skipping cluster %s: embeddings cannot be measured (%s)",
                                cluster,
                                cosine_refusal_reason(member_vectors),
                            )
                        else:
                            logger.info(
                                "Skipping cluster %s: cohesion %.3f below threshold",
                                cluster,
                                cohesion_score,
                            )
                        continue

                    is_homogeneous, external_fraction = is_external_source_homogeneous(
                        member_thoughts,
                        min_external_fraction=(
                            self._config.gates.cluster_quality_external_homogeneity_threshold
                        ),
                    )
                    if not is_homogeneous:
                        gating_rejections["external_source_mixed"] += 1
                        logger.info(
                            "Skipping cluster %s: external-source fraction %.2f below threshold",
                            cluster,
                            external_fraction,
                        )
                        continue

                    is_consistent, ne_ratio = has_consistent_entities(
                        member_thoughts,
                        min_shared_ratio=(
                            self._config.gates.cluster_quality_ne_consistency_threshold
                        ),
                    )
                    if not is_consistent:
                        gating_rejections["named_entity_inconsistent"] += 1
                        logger.info(
                            "Skipping cluster %s: named-entity overlap %.2f below threshold",
                            cluster,
                            ne_ratio,
                        )
                        continue

                # --- Idempotence check (content-hash of filtered member IDs) ---
                # Filter-aware hash: same cluster scanned under different
                # eligibility configuration legitimately yields a new
                # REFLECTION, since the filtered members alone form the synthesis.
                # The default scope hashes the member ids alone, so no existing
                # reflection is created again; any other scope hashes the scope
                # with them, in a shape no list of ids can take.
                hashed: object = (
                    member_ids
                    if partition.is_default
                    else {"scope": partition.name, "members": member_ids}
                )
                cluster_hash = hashlib.sha256(
                    json.dumps(hashed).encode(),
                ).hexdigest()[:16]

                if await store.thought_exists_by_source(
                    source=f"dreaming:{cluster_hash}",
                    thought_type_value="REFLECTION",
                    filters=partition.selector(),
                ):
                    logger.debug(
                        "Skipping reflection for cluster %s (already exists)",
                        cluster_hash,
                    )
                    continue

                if not member_vectors:
                    continue

                # The cohesion gate refuses embeddings that cannot be measured
                # (a non-finite component, a zero vector, two widths), but it is
                # switched off by ``cluster_quality_gating_enabled=False``. The
                # centroid must not be built from them either way: a shorter
                # member would raise ``IndexError``, a longer one would be
                # silently truncated.
                unmeasurable = cosine_refusal_reason(member_vectors)
                if unmeasurable is not None:
                    logger.debug(
                        "Skipping cluster %s: embeddings cannot be measured (%s)",
                        cluster,
                        unmeasurable,
                    )
                    continue

                # Centroid = mean of the unit-normalized member vectors, scaled to unit
                # length unless it is zero.
                # Shared with the re-bind path so creation and refresh cannot diverge.
                centroid = compute_centroid(member_vectors)

                # --- Build structured content (schema v2 — additive over legacy v1) ---
                content_obj = build_reflection_content_v2(
                    member_thoughts,
                    algorithm=algorithm,
                    config=self._config,
                    corpus=candidate_corpus,
                    cluster_phrase_df=cluster_phrase_df,
                    total_clusters=total_clusters,
                    corpus_index=corpus_index,
                )
                # Post-build gate — runs once the cross-cluster TF-IDF
                # boilerplate filter has had its say on ``top_keyphrases``,
                # so any cluster left with an entirely generic
                # determiner-noun keyphrase list is rejected here.  Same
                # master switch as the pre-build gates, plus a dedicated
                # ``cluster_quality_require_meaningful_keyphrases`` opt-out
                # for the rare deployment that wants the other gates but
                # not this one.
                if (
                    self._config.gates.cluster_quality_gating_enabled
                    and self._config.gates.cluster_quality_require_meaningful_keyphrases
                    and not has_meaningful_keyphrases(content_obj["top_keyphrases"])
                ):
                    gating_rejections["generic_keyphrases"] += 1
                    logger.info(
                        "Skipping cluster %s: top_keyphrases entirely generic",
                        cluster,
                    )
                    continue
                content_str = json.dumps(content_obj, ensure_ascii=False)
                keywords = content_obj["keywords"]
                essence = f"REFLECTION [{', '.join(keywords[:3])}]"[:200]

                # --- Derive valid-time extent inherited from members ---
                # ``member_thoughts`` is already resolved above (it drives
                # the centroid + content build), so the bounds are read
                # from records already in hand — no extra store round-trip.
                # An explicit caller override wins over the derived value
                # on each axis independently.
                derived_valid_from, derived_valid_until = derive_reflection_extent(
                    (t.valid_from, t.valid_until) for t in member_thoughts
                )
                reflection_valid_from = (
                    override_valid_from if override_valid_from is not None else derived_valid_from
                )
                reflection_valid_until = (
                    override_valid_until
                    if override_valid_until is not None
                    else derived_valid_until
                )

                # --- Create REFLECTION thought ---
                reflection_id = str(uuid.uuid4())
                reflection = ThoughtRecord(
                    thought_id=reflection_id,
                    thought_type=ThoughtType.REFLECTION,
                    essence=essence,
                    content=content_str,
                    priority=Priority(self._config.reflection_default_priority),
                    lifecycle_status=LifecycleStatus.ACTIVE,
                    created_cycle=current_cycle,
                    updated_cycle=current_cycle,
                    source=f"dreaming:{cluster_hash}",
                    source_type=KnowledgeSource.DREAMING,
                    valid_from=reflection_valid_from,
                    valid_until=reflection_valid_until,
                    metadata={} if partition.is_default else {"scope": partition.name},
                )
                try:
                    await store.create_thought(reflection)
                except CorruptRecordError:
                    # A damaged stored record met by the call (a pre-insert seam that
                    # reads one, say) is a store-integrity error, not a failure of this
                    # reflection: it ends the stage, and the stage's window rolls back
                    # what the earlier clusters wrote.
                    raise
                except Exception as exc:  # noqa: BLE001
                    # By the time create_thought can fail here (most often
                    # the provider call behind auto-embed), its row can
                    # already be inserted-but-not-yet-durable: this whole
                    # pass runs inside the suspend_auto_commit() window
                    # opened above, so nothing commits until that window's
                    # own clean exit -- and catching the failure here, then
                    # continuing to the next cluster, is exactly what keeps
                    # it clean. Left at that, the eventual commit would still
                    # make the half-written REFLECTION (no centroid, no
                    # CONSOLIDATED_FROM edges) durable, and its now-persisted
                    # source hash would make every future pass skip the
                    # cluster as "already handled" forever. Undo the partial
                    # insert explicitly instead, so a failed attempt leaves
                    # nothing durable behind and the next pass re-attempts
                    # the same cluster from a clean slate.
                    logger.debug(
                        "Could not create reflection thought %s (%s); rolling back",
                        reflection_id,
                        _exception_type_name(exc),
                    )
                    await _delete_incomplete_reflection(store, reflection_id, "create_thought")
                    continue

                # --- Store centroid embedding ---
                try:
                    await store.store_embedding(
                        reflection_id,
                        centroid,
                        model_name=CENTROID_MODEL_NAME,
                    )
                except CorruptRecordError:
                    # As for create_thought above: never recovered from, never logged away.
                    raise
                except Exception as exc:  # noqa: BLE001
                    # A reflection without the centroid its ranking and
                    # staleness checks expect must not outlive the failure,
                    # and its source hash would make every later pass skip the
                    # cluster. Undo it exactly as a failed create_thought is
                    # undone: delete the one thought (never roll back the
                    # enclosing window, which would also undo earlier clusters
                    # and the caller's own writes), write no lineage edges,
                    # count nothing, and move on, so the next pass tries the
                    # cluster again.
                    logger.debug(
                        "Could not store centroid embedding for %s (%s); rolling back",
                        reflection_id,
                        _exception_type_name(exc),
                    )
                    await _delete_incomplete_reflection(
                        store, reflection_id, "store_embedding of the centroid"
                    )
                    continue

                # --- Create CONSOLIDATED_FROM edges: REFLECTION → each member ---
                for member_id in member_ids:
                    edge = EdgeRecord(
                        edge_id=str(uuid.uuid4()),
                        from_thought_id=reflection_id,
                        to_thought_id=member_id,
                        edge_type=EdgeType.CONSOLIDATED_FROM,
                        weight=1.0,
                        created_cycle=current_cycle,
                        source=KnowledgeSource.DREAMING,
                    )
                    try:
                        await store.create_edge(edge)
                    except DuplicateEdgeError:
                        # Only an exact duplicate is a benign skip. A real
                        # integrity failure (CHECK, trigger, FK) propagates so a
                        # REFLECTION is never counted as created while its
                        # lineage edges are silently missing.
                        logger.debug(
                            "CONSOLIDATED_FROM edge %s→%s already exists",
                            reflection_id,
                            member_id,
                        )

                created += 1
                logger.debug(
                    "Created REFLECTION %s for cluster of %d members",
                    reflection_id,
                    len(member_ids),
                )

        total_rejected = sum(gating_rejections.values())
        if total_rejected > 0:
            logger.info(
                "Cluster quality gating rejected %d cluster(s): %s",
                total_rejected,
                {gate: count for gate, count in gating_rejections.items() if count > 0},
            )

        return created


# ------------------------------------------------------------------
# Module-level helpers (no LLM)
# ------------------------------------------------------------------


async def _read_promoted_links(
    store: DreamingStoreProtocol,
    promoted_ids: list[str],
) -> tuple[dict[str, EmbeddingRecord], dict[str, set[str]]]:
    """Read each promoted thought's embedding and, if it has one, the ids its edges reach.

    The dream-edge stage reads everything it will meet here, before its first write,
    and works from the result: it holds each embedding and keeps the adjacency up to
    date with the edges it adds, so the write loop reads nothing from the store again.

    Args:
        store: The store to read from.
        promoted_ids: IDs of thoughts just promoted.

    Returns:
        The embedding of each promoted thought that has one, and for the same thoughts
        the ids at the other end of their edges, in either direction.

    Raises:
        CorruptRecordError: When one of those edges is damaged.

    """
    embeddings: dict[str, EmbeddingRecord] = {}
    adjacency: dict[str, set[str]] = {}
    for thought_id in promoted_ids:
        embedding = await store.get_embedding(thought_id)
        if embedding is None:
            continue
        embeddings[thought_id] = embedding
        adjacency[thought_id] = {
            e.to_thought_id if e.from_thought_id == thought_id else e.from_thought_id
            for e in await store.get_edges(thought_id, direction="BOTH")
        }
    return embeddings, adjacency


async def _is_in_active_reflection(
    store: DreamingStoreProtocol,
    member: ThoughtRecord,
    reflections: dict[str, ThoughtRecord | None],
) -> bool:
    """Return whether *member* is already consolidated into an ACTIVE reflection.

    True when one of the member's incoming ``CONSOLIDATED_FROM`` edges comes
    from a ``REFLECTION`` whose lifecycle status is ``ACTIVE`` and whose scope
    equals the member's (``metadata["scope"]``, absent meaning the default
    scope). A reflection in another scope, a retired reflection and a dangling
    edge do not count.

    Costs one edge read per call and one thought read per distinct reflection:
    *reflections* caches every reflection read, so the caller keeps one mapping
    for the whole pass.

    Args:
        store: The store to read edges and reflections from.
        member: The cluster member to check.
        reflections: Reflections read so far in this pass, by id; filled here.

    Returns:
        ``True`` when an active reflection of the member's own scope already
        summarises it.

    """
    from engrava.domain.enums import (  # noqa: PLC0415 -- local import keeps the top-of-file import surface stable
        EdgeType,
        LifecycleStatus,
        ThoughtType,
    )

    member_scope = (member.metadata or {}).get("scope")
    for edge in await store.get_edges(member.thought_id, direction="IN"):
        if edge.edge_type != EdgeType.CONSOLIDATED_FROM:
            continue
        reflection_id = edge.from_thought_id
        if reflection_id not in reflections:
            reflections[reflection_id] = await store.get_thought(reflection_id)
        reflection = reflections[reflection_id]
        if (
            reflection is not None
            and reflection.thought_type == ThoughtType.REFLECTION
            and reflection.lifecycle_status == LifecycleStatus.ACTIVE
            and (reflection.metadata or {}).get("scope") == member_scope
        ):
            return True
    return False


async def _delete_incomplete_reflection(
    store: DreamingStoreProtocol,
    reflection_id: str,
    failed_step: str,
) -> None:
    """Delete a reflection whose creation failed part-way, so nothing durable is left.

    The consolidation pass runs inside the store's ``suspend_auto_commit()``
    window, so the thought row inserted before the failed step would otherwise
    become durable when that window commits. Deleting that one thought leaves
    the window, earlier clusters and the caller's own writes untouched. A
    delete that itself fails is logged at ``WARNING`` and not raised: the
    reflection may then be left incomplete. A damaged stored record met by the
    delete is raised.

    Args:
        store: The store the reflection was created in.
        reflection_id: The reflection thought to delete.
        failed_step: Name of the step that failed, for the warning.

    """
    try:
        await store.delete_thought(reflection_id)
    except CorruptRecordError:
        # A store-integrity error ends the stage (and its window rolls the reflection back).
        raise
    except Exception:  # noqa: BLE001
        logger.warning(
            "Could not roll back partially created reflection %s after a failed %s; "
            "it may be left incomplete",
            reflection_id,
            failed_step,
        )


#: Ordinal ranking of the confidence levels recognised on
#: ``metadata["source"]["confidence"]``.  Used by
#: :func:`_is_eligible_for_dreaming` to compare a thought's annotated
#: confidence against the configured ``min_source_confidence`` threshold.
#: Higher integer = stronger evidence the caller had on ingest.
_CONFIDENCE_RANK: dict[str, int] = {"low": 0, "medium": 1, "high": 2}


def _is_eligible_for_dreaming(  # noqa: PLR0911 -- one return per filter axis reads clearer than nested guards
    thought: ThoughtRecord,
    config: DreamingConfig,
) -> bool:
    """Return ``True`` if the thought passes the metadata-aware filters.

    The filter operates on the self-anchored attributes carried under
    ``ThoughtRecord.metadata``:

    * ``metadata["perspective"]`` — caller-reported cognitive axis,
      restricted to ``"percept"`` / ``"utterance"`` / ``"thought"``.
    * ``metadata["source"]["is_self"]`` — agent-vs-world asymmetry.
    * ``metadata["source"]["confidence"]`` — caller certainty,
      ranked ``"low" < "medium" < "high"``.
    * ``metadata["content_type"]`` — orthogonal modality filter.

    Each axis is honoured only when the relevant ``DreamingConfig``
    field opts in (sentinel ``None`` / ``"any"``).  A thought that omits
    the ``perspective``, ``is_self`` or ``content_type`` annotation passes
    that axis, a missing ``confidence`` ranks as ``"low"``, and a thought
    with no metadata at all bypasses every axis; this matches the
    contract documented on the
    ``DreamingConfig`` fields.  Type-/source-level filters such as
    ``ThoughtType.OBSERVATION`` and ``KnowledgeSource.EXPERIENCE``
    remain the caller's responsibility — they are intentionally
    orthogonal to this helper.

    Args:
        thought: Candidate thought being considered for promotion or
            REFLECTION clustering.
        config: Dreaming configuration carrying the filter knobs.

    Returns:
        ``True`` when the thought clears every configured filter axis,
        ``False`` otherwise.

    """
    metadata = thought.metadata or {}

    # Policy: thoughts with NO structured
    # metadata at all bypass
    # every metadata-driven filter.  Once any structured attribute is
    # present the per-axis filters apply, with missing-key semantics
    # documented per field on ``DreamingConfig``.
    if not metadata:
        return True

    source_raw = metadata.get("source")
    source: Mapping[str, object] = source_raw if isinstance(source_raw, dict) else {}

    # Perspective filter (positive list — caller opts in via non-None).
    if config.eligible_perspectives is not None:
        perspective = metadata.get("perspective")
        if perspective is not None and perspective not in config.eligible_perspectives:
            return False

    # Self-filter mode (boolean axis on source.is_self).
    #
    # Identity comparisons (``is True`` / ``is False``) are used here on
    # purpose: ``is_self`` is contractually a strict ``bool`` and any
    # other shape (string ``"false"``, int ``0``, missing key, malformed
    # payload) is treated as an unclassified caller and falls through to
    # the "eligible" branch, exactly like a thought that
    # never carried the annotation in the first place.  A plain truthiness
    # check would let ``"false"`` masquerade as ``True``, silently breaking
    # ``external_only`` deployments.
    if config.self_filter_mode != "any":
        is_self = source.get("is_self")
        if is_self is True and config.self_filter_mode == "external_only":
            return False
        if is_self is False and config.self_filter_mode == "self_only":
            return False

    # Source confidence threshold (ordinal ranking).
    confidence = source.get("confidence", "low")
    confidence_rank = _CONFIDENCE_RANK.get(confidence, 0) if isinstance(confidence, str) else 0
    if confidence_rank < _CONFIDENCE_RANK[config.min_source_confidence]:
        return False

    # Content type — negative filter first, then optional positive list.
    ctype = metadata.get("content_type")
    if ctype is not None and ctype in config.excluded_content_types:
        return False
    return not (
        config.eligible_content_types is not None
        and ctype is not None
        and ctype not in config.eligible_content_types
    )


def _lpa_clusters(
    adjacency: dict[str, set[str]],
    *,
    max_iter: int = 20,
    seed: int = 42,
) -> list[frozenset[str]]:
    """Label Propagation Algorithm over an adjacency graph.

    The node list starts from the sorted node ids and is then shuffled with a
    seeded random generator.  Each node takes the most common label among its
    neighbours; ties broken by smallest label string.  Convergence detected when
    no label changes.  For a given adjacency the result therefore depends only
    on the thought ids and the seed, not on the order the edges were read in.
    That makes a run reproducible when the whole edge set was read: dreaming
    reads at most 5,000 ``ASSOCIATED`` edges per partition, newest first, and
    above that limit which edges are read can still depend on edge ids when
    a creation-cycle tie straddles it.

    Args:
        adjacency: Mapping of node_id → set of neighbour node_ids.
        max_iter: Maximum number of iterations before early stop.
        seed: Random seed for deterministic shuffling.

    Returns:
        List of clusters as frozen sets of node IDs, ordered by each
        cluster's smallest member.

    """
    import random  # noqa: PLC0415

    nodes = sorted(adjacency)
    labels: dict[str, str] = {n: n for n in nodes}
    rng = random.Random(seed)  # noqa: S311

    for _ in range(max_iter):
        rng.shuffle(nodes)
        changed = False
        for node in nodes:
            neighbours = adjacency.get(node, set())
            if not neighbours:
                continue
            # Count labels among neighbours
            counts: dict[str, int] = {}
            for nb in neighbours:
                lbl = labels[nb]
                counts[lbl] = counts.get(lbl, 0) + 1
            max_count = max(counts.values())
            # Among labels with max count, pick lexicographically smallest
            best = min(lbl for lbl, cnt in counts.items() if cnt == max_count)
            if labels[node] != best:
                labels[node] = best
                changed = True
        if not changed:
            break

    # Group by label
    groups: dict[str, set[str]] = {}
    for node, lbl in labels.items():
        groups.setdefault(lbl, set()).add(node)

    return sorted((frozenset(members) for members in groups.values()), key=min)
