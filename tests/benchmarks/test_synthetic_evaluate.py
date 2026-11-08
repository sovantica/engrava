"""Evaluator + runner-CLI tests for the synthetic benchmark.

End-to-end tests use a tiny dataset (3-5 conversations) and the
real ``SqliteEngravaCore`` + ``DreamingExtension`` + sentence-
transformers stack — there is no fictional ``engrava_test_engine``
fixture, and there are no mocks of the embedding provider.  The
trade-off is wall-clock time: a single OFF / ON pair against a
five-conversation dataset takes a few seconds even with the
MiniLM-L6 cold-load cost amortised across the suite.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

import pytest

from engrava.benchmarks.synthetic.evaluate import (
    EvaluationResult,
    PerBreakdown,
    evaluate_run,
    resolve_embedding_provider_or_exit,
    run_evaluation,
)
from engrava.benchmarks.synthetic.generate import (
    SyntheticConversation,
    generate_dataset,
)
from engrava.infrastructure.sqlite.engrava_core import SqliteEngravaCore
from tests._aiosqlite_worker import stop_worker, worker_is_alive

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    import aiosqlite

    from engrava.domain.protocols.embedding_provider import (
        EmbeddingProviderProtocol,
    )


# ---------------------------------------------------------------------------
# Shared session-scoped embedding provider — pays the cold-load cost once.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def embedding_provider() -> EmbeddingProviderProtocol:
    """Shared MiniLM-L6 provider for the whole evaluator test module."""
    return resolve_embedding_provider_or_exit()


# ---------------------------------------------------------------------------
# Tiny datasets — kept small for CI walltime.
# ---------------------------------------------------------------------------


def _tiny_dataset() -> tuple[SyntheticConversation, ...]:
    """5 conversations, mixed scenario library."""
    return generate_dataset(
        seed=20260508,
        n_conversations=5,
        avg_turns_per_conversation=25,
        distraction_density=0.3,
    )


def _neutral_sanity_dataset() -> tuple[SyntheticConversation, ...]:
    """Sanity subset — only anti-cherry-pick neutrals.

    Sized at 24 conversations so the |ON - OFF| <= 0.05 band has
    enough sample-size resolution to be meaningful — at 8 questions
    every difference is at least 1/8 = 0.125 and the band would be
    statistically toothless.
    """
    return generate_dataset(
        seed=20260508,
        n_conversations=24,
        avg_turns_per_conversation=20,
        distraction_density=0.3,
        scenario_mix={
            "single_unique_fact": 1.0,
            "recent_fact_recall": 1.0,
        },
    )


# ---------------------------------------------------------------------------
# Evaluator contracts
# ---------------------------------------------------------------------------


class TestEvaluatorContracts:
    """The evaluator's public surface — keyword-only API, real engrava core."""

    @pytest.mark.asyncio
    async def test_off_run_returns_complete_evaluation_result(
        self,
        embedding_provider: EmbeddingProviderProtocol,
    ) -> None:
        result = await evaluate_run(
            _tiny_dataset(),
            dreaming_enabled=False,
            embedding_provider=embedding_provider,
            retrieval_top_k=5,
        )
        assert isinstance(result, EvaluationResult)
        assert result.dreaming_enabled is False
        assert result.top_k == 5
        assert result.total_questions > 0
        assert 0.0 <= result.aggregate_recall_at_k <= 1.0
        assert 0.0 <= result.aggregate_substring_match_rate <= 1.0
        for breakdown in result.per_scenario.values():
            assert isinstance(breakdown, PerBreakdown)
            assert breakdown.question_count > 0

    @pytest.mark.asyncio
    async def test_on_run_returns_complete_evaluation_result(
        self,
        embedding_provider: EmbeddingProviderProtocol,
    ) -> None:
        result = await evaluate_run(
            _tiny_dataset(),
            dreaming_enabled=True,
            embedding_provider=embedding_provider,
            retrieval_top_k=5,
        )
        assert result.dreaming_enabled is True
        assert result.total_questions > 0

    @pytest.mark.asyncio
    async def test_per_difficulty_breakdown_present(
        self,
        embedding_provider: EmbeddingProviderProtocol,
    ) -> None:
        result = await evaluate_run(
            _tiny_dataset(),
            dreaming_enabled=False,
            embedding_provider=embedding_provider,
        )
        assert result.per_difficulty, "per_difficulty breakdown missing"
        for difficulty_key in result.per_difficulty:
            assert difficulty_key in {"easy", "medium", "hard"}

    @pytest.mark.asyncio
    async def test_empty_dataset_yields_zero_aggregates(
        self,
        embedding_provider: EmbeddingProviderProtocol,
    ) -> None:
        result = await evaluate_run(
            (),
            dreaming_enabled=False,
            embedding_provider=embedding_provider,
        )
        assert result.total_questions == 0
        assert result.aggregate_recall_at_k == 0.0
        assert result.aggregate_substring_match_rate == 0.0


# ---------------------------------------------------------------------------
# Self-anchored metadata coverage — every ingested thought MUST carry
# perspective + source.is_self per the schema the dreaming filter consumes.
# ---------------------------------------------------------------------------


class TestSelfAnchoredMetadata:
    """Every persisted ``ThoughtRecord`` carries the v0.3 self-anchored shape."""

    @pytest.mark.asyncio
    async def test_evaluator_passes_perspective_and_source_metadata(
        self,
        embedding_provider: EmbeddingProviderProtocol,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Patch ``create_thought`` to capture the metadata of every
        # ingested record; assert each carries the expected keys.
        captured: list[dict[str, object]] = []

        from engrava.infrastructure.sqlite import engrava_core

        original = engrava_core.SqliteEngravaCore.create_thought

        async def _capturing_create_thought(
            self: engrava_core.SqliteEngravaCore,
            thought: object,
            **kwargs: object,
        ) -> object:
            captured.append(dict(thought.metadata))  # type: ignore[attr-defined]
            return await original(self, thought, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(
            engrava_core.SqliteEngravaCore,
            "create_thought",
            _capturing_create_thought,
        )

        await evaluate_run(
            generate_dataset(
                seed=42,
                n_conversations=2,
                avg_turns_per_conversation=10,
                distraction_density=0.2,
            ),
            dreaming_enabled=False,
            embedding_provider=embedding_provider,
        )

        assert captured, "evaluator must call create_thought for every turn"
        for metadata in captured:
            assert metadata.get("perspective") in {"percept", "utterance", "thought"}
            source = metadata.get("source")
            assert isinstance(source, dict)
            assert isinstance(source.get("is_self"), bool)
            assert source.get("confidence") == "high"
            assert metadata.get("lang") == "en"
            assert metadata.get("content_type") == "natural_language"


# ---------------------------------------------------------------------------
# OFF / ON pair contracts — used by the synthesis-coverage / direct-neutrality
# floors and the sanity band.
# ---------------------------------------------------------------------------


class TestOffOnPair:
    """OFF and ON arms behave like independent passes that share no state."""

    @pytest.mark.asyncio
    async def test_off_and_on_run_independently(
        self,
        embedding_provider: EmbeddingProviderProtocol,
    ) -> None:
        # OFF then ON: ON must report ``dreaming_enabled=True`` and the
        # two arms must not share retrieved-ID state (no cross-call leak).
        off = await evaluate_run(
            _tiny_dataset(),
            dreaming_enabled=False,
            embedding_provider=embedding_provider,
        )
        on = await evaluate_run(
            _tiny_dataset(),
            dreaming_enabled=True,
            embedding_provider=embedding_provider,
        )
        assert off.dreaming_enabled is False
        assert on.dreaming_enabled is True
        assert off.total_questions == on.total_questions

    @pytest.mark.asyncio
    async def test_sanity_subset_dreaming_neutral(
        self,
        embedding_provider: EmbeddingProviderProtocol,
    ) -> None:
        # Sanity subset: dreaming OFF vs ON changes recall@k by at most
        # 0.05.  The ceiling is not zero because REFLECTIONs still take
        # part in retrieval at ``reflection_boost=1.0`` -- the boost is
        # a multiplier on top of the intrinsic vector / FTS score, not
        # an enable/disable toggle -- so a REFLECTION can displace a
        # direct observation from the top-K.  The dataset holds 24
        # questions, so one changed answer moves recall by 1/24 = 0.042
        # (inside the ceiling) and two changed the same way by 0.083 (outside it).
        dataset = _neutral_sanity_dataset()
        off = await evaluate_run(
            dataset,
            dreaming_enabled=False,
            embedding_provider=embedding_provider,
        )
        on = await evaluate_run(
            dataset,
            dreaming_enabled=True,
            embedding_provider=embedding_provider,
        )
        delta = abs(on.aggregate_recall_at_k - off.aggregate_recall_at_k)
        assert delta <= 0.05, f"AC-8 v0.3.0 tolerance (0.05) exceeded: {delta:.3f}."


# ---------------------------------------------------------------------------
# Public-export discipline
# ---------------------------------------------------------------------------


# Baseline of the legitimate package-level ``__all__``.  Any *accidental*
# new export through ``engrava/__init__.py`` (e.g. benchmark code leaking
# out) will surface as a non-empty diff on this set. Deliberate public-API
# additions are recorded here when they ship.
#
# Baseline captured at the v0.3.0 release line, then extended
# with the metadata-filter query surface (FieldOp / FieldPredicate /
# MetadataFilter / VisibilityQueryFilter + the two typed filter errors), an
# intentional, ratified public-API addition. Later extended with the
# opt-in asymmetric embedding-prefix surface (RoleAwareEmbeddingProvider
# capability protocol + EmbeddingQueryPrefixMismatchError), an additive,
# default-off public-API addition. Later extended with JournalIntegrityError,
# raised by the opt-in on-open journal integrity check — an additive,
# default-off public-API addition. Later extended with EmbeddingGenerationError,
# the typed error surfaced by the additive ingest-ergonomics / embedding-
# robustness surface (bulk_store / get_or_create / upsert_by_hash + the opt-in
# require_embedding fail-fast), also additive and default-off. Later extended
# with ActionNotFoundError (raised by the new update_action lifecycle write) and
# ActionOutcomeSignal (the action-outcome dreaming signal) — the additive,
# default-off action-outcome feedback surface (inactive in any store that never
# records a terminal action outcome). Later extended with ProvenanceContext
# (the typed, bounded, opt-in write-time provenance sub-model captured at
# create_thought and made queryable but never consumed) — an additive,
# default-off public-API addition (a thought with no provenance is byte-identical
# to before it existed). Later extended with the Memory Hygiene forgetting-loop
# surface (HygienePolicyConfig / HygieneResult / EvictionReason), an additive,
# default-off public-API addition (a store that never enables hygiene_policy is
# unchanged on every read/write path). Later extended with the derived-records
# extension-seam surface (DerivedRecordProducerProtocol / DerivedRecord /
# DeriveContext / DeriveGates / DerivedRecordError, plus the StructuralSplitProducer
# reference consumer), an additive, default-off public-API addition (with the seam
# disabled, or the hooks object not a producer, every write path is byte-identical).
# Later extended with ConnectionQuarantinedError, the typed error raised only when a
# derived-child compensating rollback could not be guaranteed to complete under
# cancellation (the connection is quarantined so a later operation cannot run on an
# indeterminate transaction) — an additive, default-off public-API addition never
# raised on any normal read/write path.
# Later extended with the opt-in cycle-provider seam (the CycleProvider capability
# protocol + StaticCycleProvider / CallableCycleProvider / MaxCycleProvider reference
# providers + the typed CycleProviderError), an additive, default-off public-API
# addition — a store that configures no cycle_provider pulls no cycle and is
# unchanged on every read/write path.
# Later extended with the second, separately-typed transaction-time recency axis
# (the opt-in keyword-only recency_now / recency_now_half_life on search_hybrid /
# recall + the protocol), which adds two typed public exceptions:
# RecencyModeConflictError (raised only when a query supplies both explicit recency
# references — the cognitive current_cycle and the transaction-time recency_now)
# and InvalidRecencyArgumentError (raised only for a malformed recency_now or a
# non-positive recency_now_half_life). Both are additive and default-off — never
# raised on any single-axis (or no-recency) read/write path.
# Later extended with the explicit derived-records backfill entry point
# (derive_existing on the writable core, returning DeriveResult, raising
# SourceThoughtNotFoundError for a missing source) — the explicit counterpart of
# the on-store derived-records trigger, an additive public-API addition that runs
# only when a producer capability is registered (a clean no-op otherwise).
# Later extended with SplitMode, the enum selecting the StructuralSplitProducer's
# deterministic, dependency-free segmentation strategy (paragraph / fixed-window) —
# an additive public-API addition; the default (paragraph) leaves the shipped
# producer byte-identical, and the producer stays inert unless the seam is enabled.
# Later extended with VectorDimensionMismatchError, the typed error the vector-arm
# no-silent-degradation guard raises when a search_similar query vector's length
# differs from the store's embedding dimension — an additive public-API addition.
# Later extended with EngravaReadProtocol, the runtime-checkable read (non-mutating)
# half of EngravaCoreProtocol — extracted so the write-blocking ReadOnlyEngrava view
# declares and is type-checked against exactly the capabilities it forwards. An
# additive, non-breaking public-API addition: EngravaCoreProtocol now inherits from it
# and every full store satisfies it by construction, so no existing consumer changes.
# Later extended with EmbeddingProviderContractError, raised when a configured
# embedding provider omits a required EmbeddingProviderProtocol member (today:
# a public ``dimension``). The protocol has always required it, so the error is
# additive and unreachable for any conformant provider.
# Later extended with EmbeddingDimensionUnknownError, raised by a built-in provider's
# ``dimension`` until its first embedding when it was built without one. It also
# derives from RuntimeError, so the error that property used to raise is still caught
# by the same handlers, an additive public-API addition.
# Later extended with WriteContentionError, raised when the content-hash dedup
# probe-and-insert window (create_thought(deduplicate=True), get_or_create,
# upsert_by_hash) cannot acquire its cross-connection BEGIN IMMEDIATE write lock
# after retrying — an additive public-API addition, unrelated to this benchmark
# suite, raised only under genuine write contention on that specific path.
# Later extended with WriteLockTimeoutError, raised when a task cannot acquire
# the store's in-process write lock within a configurable bound — an additive
# public-API addition, unrelated to this benchmark suite, raised only when a
# different task is spawned and awaited from inside another task's own
# suspend_auto_commit() window (an out-of-contract deadlock this store cannot
# otherwise resolve) or when that bound is configured too small for a
# legitimately slow embedding provider.
# Later extended with SchemaVersionError, raised by ensure_schema() when a
# database is a populated sub-floor schema (below the bootstrap floor but
# already carrying a row, rather than genuinely empty) or is stamped above
# this build's head version — cases that were previously either silently
# mislabelled current or silently opened with every migration step skipped.
# An additive public-API addition, unreachable for any database that is
# either genuinely empty or already at or below this build's head version;
# reachable through EngravaManager.get_store() and any other caller of
# ensure_schema() / from_config(), not only the CLI.
# Later extended with ReferentialIntegrityError and DuplicateEdgeError, raised
# by the existing public create_edge() on a missing endpoint and on an
# existing (from_thought_id, to_thought_id, edge_type) relationship
# respectively. Unlike the entries above, neither is new behaviour: both were
# already reachable through a documented public method and named in the
# documentation as the thing to catch — only the export from __all__ was
# missing. Also extended with CoreMigrationError, raised from the existing
# public ensure_schema() when a migration step's postcondition (a required
# column, table, index, foreign key, or trigger) is not met after running —
# likewise a pre-existing gap: the method was already public and the error
# already reachable, just unexported and, until now, undocumented.
#
# Extended again with DedupLockReentryError. This one *is* new behaviour,
# and the update is deliberate rather than an accommodation: the
# dedup lock used to hang forever on a same-task second acquisition, which
# `concurrency.md` already forbade ("what it must not become is a silent,
# unattributable hang"), so the store now raises instead. This guard exists to
# stop *benchmark* code leaking into `__all__`; a core exception is not that,
# and the correct response to it firing here is a deliberate update to this
# baseline, not a silenced test.
#
# Extended with Versioned, RevisionToken and InvalidRevisionTokenError:
# deliberate core exports, the envelope and token a caller holds across calls
# and the error for a token that cannot belong to the call. Not benchmark code.
#
# Extended with MalformedRestoreEpochError: a deliberate core export, raised by
# the versioned read and by a write given a token when the stored restore epoch
# is corrupt. Not benchmark code.
#
# Extended with EngineOwnedFieldError: a deliberate core export, raised by
# update_thought() and update_edge() when a call names an engine-owned field
# (confirmation_count, access_count, last_accessed_at or action_outcome_score).
# Not benchmark code.
#
# Extended with ReadOnlyAccessor and ReadOnlyCursor: deliberate core exports,
# the types a MindQL extension handler receives instead of the live
# connection. Not benchmark code.
#
# Extended with open_store, open_read_only and ReadOnlyOpenError: deliberate
# core exports, the two openers that open a store from a database path in one
# ``async with`` (read-write and read-only) and the error the read-only opener
# raises for a missing file or an unwritable WAL directory. Not benchmark code.
#
# Extended with CorruptRecordError: a deliberate core export, the typed error that
# names a stored thought or edge whose payload cannot be decoded, where the reads
# used to fail with a bare decoding error. Not benchmark code.
#
# Extended with ValidTime: the typed valid-time predicate that search and listing
# take as ``valid_time=``. A deliberate additive export. Not benchmark code.
#
# Extended with MindQLAssignment: a deliberate core export, the ``path = value`` pair
# of a MindQL mutation plan, which a caller builds by hand beside ``MindQLQuery``.
# Not benchmark code.
_ALL_BASELINE = frozenset(
    {
        "ActionNotFoundError",
        "ActionOutcomeSignal",
        "ActionRecord",
        "ActionStatus",
        "ActionType",
        "CallableCycleProvider",
        "CallbackProvider",
        "CleanupResult",
        "CleanupStrategy",
        "ConfidenceSignal",
        "ConfigError",
        "ConfirmationSignal",
        "ConnectionQuarantinedError",
        "ConsolidationResult",
        "CoreMigrationError",
        "CoreThoughtRecord",
        "CorruptRecordError",
        "CycleProvider",
        "CycleProviderError",
        "DedupLockReentryError",
        "DefaultEngravaHooks",
        "DefaultMindStoreHooks",
        "DeriveContext",
        "DeriveGates",
        "DeriveResult",
        "DerivedRecord",
        "DerivedRecordError",
        "DerivedRecordProducerProtocol",
        "DreamingConfig",
        "DreamingContext",
        "DreamingExtension",
        "DreamingGates",
        "DreamingSignalProtocol",
        "DuplicateEdgeError",
        "EdgeCounts",
        "EdgeNotFoundError",
        "EdgeRecord",
        "EdgeType",
        "EmbeddingBackfillResult",
        "EmbeddingConfig",
        "EmbeddingCoverage",
        "EmbeddingDimensionUnknownError",
        "EmbeddingGenerationError",
        "EmbeddingModelMismatchError",
        "EmbeddingProviderContractError",
        "EmbeddingProviderProtocol",
        "EmbeddingQueryPrefixMismatchError",
        "EmbeddingRecord",
        "EngineOwnedFieldError",
        "EngravaConfig",
        "EngravaCoreProtocol",
        "EngravaError",
        "EngravaHooksProtocol",
        "EngravaManager",
        "EngravaMetrics",
        "EngravaReadProtocol",
        "EvictionReason",
        "ExtensionManifest",
        "ExtensionMigrationError",
        "FieldOp",
        "FieldPredicate",
        "FrequencySignal",
        "HuggingFaceProvider",
        "HybridSearchResult",
        "HygienePolicyConfig",
        "HygieneResult",
        "InvalidFilterError",
        "InvalidFilterPathError",
        "InvalidRecencyArgumentError",
        "InvalidRevisionTokenError",
        "InvalidTransitionError",
        "JournalConfig",
        "JournalEntry",
        "JournalIntegrityError",
        "JournalIntegrityResult",
        "JournalWriter",
        "KnowledgeSource",
        "LatencyHistogram",
        "LifecycleStatus",
        "MalformedRestoreEpochError",
        "MaxCycleProvider",
        "MetadataFilter",
        "MetricsConfig",
        "MindQLAssignment",
        "MindQLCommand",
        "MindQLExecutor",
        "MindQLExtension",
        "MindQLParseError",
        "MindQLQuery",
        "MindQLResult",
        "MindStoreConfig",
        "MindStoreCoreProtocol",
        "MindStoreError",
        "MindStoreHooksProtocol",
        "MindStoreManager",
        "MutationType",
        "OllamaProvider",
        "OpenAICompatibleProvider",
        "Priority",
        "ProvenanceContext",
        "ReadOnlyAccessor",
        "ReadOnlyCursor",
        "ReadOnlyEngrava",
        "ReadOnlyMindStore",
        "ReadOnlyOpenError",
        "ReadOnlyViolationError",
        "RecencyModeConflictError",
        "RecencySignal",
        "ReferentialIntegrityError",
        "RevisionToken",
        "RoleAwareEmbeddingProvider",
        "SchemaVersionError",
        "ScoringContext",
        "SearchConfig",
        "SentenceTransformerProvider",
        "ServiceConfig",
        "ServicesConfig",
        "SourceThoughtNotFoundError",
        "SplitMode",
        "SqliteEngravaCore",
        "SqliteMindStoreCore",
        "SqliteVecSearchBackend",
        "StaleDataError",
        "StalenessSignal",
        "StaticCycleProvider",
        "StorageFootprint",
        "StructuralSplitProducer",
        "SupersessionError",
        "SupersessionResult",
        "TTLConfig",
        "ThoughtCounts",
        "ThoughtNotFoundError",
        "ThoughtRecord",
        "ThoughtType",
        "ThoughtVisibility",
        "ValidTime",
        "VectorDimensionMismatchError",
        "VerificationStatus",
        "Versioned",
        "VisibilityQueryFilter",
        "WriteContentionError",
        "WriteLockTimeoutError",
        "discover_manifests",
        "load_config",
        "open_read_only",
        "open_store",
        "parse",
        "percept",
        "resolve_embedding_provider",
        "resolve_hooks",
        "resolve_manifests",
        "thought",
        "utterance",
    },
)


class TestPublicSurfaceDiscipline:
    """Benchmark code MUST NOT leak through the package-level ``__all__``."""

    def test_no_new_public_exports(self) -> None:
        import engrava

        current = frozenset(engrava.__all__)
        new_exports = current - _ALL_BASELINE
        assert not new_exports, f"benchmark suite leaked new public exports: {sorted(new_exports)}"
        # Also fail when a public export is quietly removed.
        dropped = _ALL_BASELINE - current
        assert not dropped, (
            f"benchmark suite accidentally dropped public exports: {sorted(dropped)}"
        )


# ---------------------------------------------------------------------------
# Runner CLI tests — argparse + dataset deserialisation + summary formatting.
# ---------------------------------------------------------------------------


class TestRunnerCli:
    """argparse contracts + bundled-dataset loader behaviour."""

    def test_unknown_scenarios_arg_exits(self) -> None:
        from engrava.benchmarks.synthetic.runner import main

        with pytest.raises(SystemExit):
            main(["--scenarios", "definitely-not-a-scenario"])


class TestRunnerDeserialisation:
    """The frozen JSON round-trip — covers code paths used by C4 freeze."""

    def test_dataset_round_trip_via_runner_loader(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import importlib.resources

        from engrava.benchmarks.synthetic import runner
        from engrava.benchmarks.synthetic.generate import dataset_to_json

        data = generate_dataset(
            seed=20260508,
            n_conversations=3,
            avg_turns_per_conversation=15,
            distraction_density=0.3,
        )
        json_blob = dataset_to_json(data)

        # Patch ``importlib.resources.files`` so the runner loader
        # reads our tmp file instead of the (non-existent at this
        # point in the branch) bundled dataset.
        class _FakeTraversable:
            def __init__(self, path: Path) -> None:
                self._path = path

            def is_file(self) -> bool:
                return self._path.is_file()

            def read_text(self, encoding: str = "utf-8") -> str:
                return self._path.read_text(encoding=encoding)

        class _FakeAnchor:
            def __init__(self, path: Path) -> None:
                self._path = path

            def joinpath(self, _name: str) -> _FakeTraversable:
                return _FakeTraversable(self._path)

        fake_file = tmp_path / "synthetic-v1.json"
        fake_file.write_text(json_blob, encoding="utf-8", newline="\n")
        monkeypatch.setattr(
            importlib.resources,
            "files",
            lambda _pkg: _FakeAnchor(fake_file),
        )

        loaded = runner._load_frozen_dataset()
        assert len(loaded) == len(data)
        for original_conv, round_trip_conv in zip(data, loaded, strict=True):
            assert original_conv == round_trip_conv

    def test_deserialise_rejects_non_dict_payload(self) -> None:
        from engrava.benchmarks.synthetic.runner import _checked_dict

        with pytest.raises(SystemExit):
            _checked_dict([1, 2, 3])

    def test_deserialise_rejects_non_list_payload(self) -> None:
        from engrava.benchmarks.synthetic.runner import _checked_list

        with pytest.raises(SystemExit):
            _checked_list({"not": "a list"})

    def test_as_int_rejects_bool(self) -> None:
        from engrava.benchmarks.synthetic.runner import _as_int

        with pytest.raises(SystemExit):
            _as_int(True)

    def test_as_bool_rejects_string(self) -> None:
        # A string is not a boolean: ``bool("false")`` is ``True``, so a
        # coercing loader would silently flip the self-anchored
        # provenance flag.  ``_as_bool`` rejects it instead.
        from engrava.benchmarks.synthetic.runner import _as_bool

        with pytest.raises(SystemExit):
            _as_bool("false")

    def test_as_bool_rejects_int(self) -> None:
        from engrava.benchmarks.synthetic.runner import _as_bool

        with pytest.raises(SystemExit):
            _as_bool(0)

    def test_as_bool_rejects_none(self) -> None:
        from engrava.benchmarks.synthetic.runner import _as_bool

        with pytest.raises(SystemExit):
            _as_bool(None)

    def test_as_bool_accepts_real_booleans(self) -> None:
        from engrava.benchmarks.synthetic.runner import _as_bool

        assert _as_bool(True) is True
        assert _as_bool(False) is False

    def test_as_perspective_rejects_unknown(self) -> None:
        from engrava.benchmarks.synthetic.runner import _as_perspective

        with pytest.raises(SystemExit):
            _as_perspective("weird")

    def test_as_difficulty_rejects_unknown(self) -> None:
        from engrava.benchmarks.synthetic.runner import _as_difficulty

        with pytest.raises(SystemExit):
            _as_difficulty("impossible")


class TestScoreRetrieval:
    """``_score_retrieval`` unit tests covering both (a) OBS and (b) REFL paths.

    These tests do not go through ``evaluate_run`` — they exercise the
    helper directly against a fresh in-memory store so the
    REFLECTION-as-answer-carrier semantics are pinned independently of
    the rest of the evaluator's wiring.
    """

    @pytest.mark.asyncio
    async def test_direct_obs_hit(
        self,
    ) -> None:
        from engrava.benchmarks.synthetic.evaluate import _score_retrieval

        async with _fresh_store() as store:
            expected = await _make_observation(store, content="planted fact", cycle=0)
            decoy = await _make_observation(store, content="other thought", cycle=1)
            retrieved = [(expected, 0.9), (decoy, 0.7)]
            recalled = await _score_retrieval(
                store=store,
                retrieved=retrieved,
                expected_thought_ids={expected},
            )
            assert recalled is True

    @pytest.mark.asyncio
    async def test_no_match_returns_false(
        self,
    ) -> None:
        from engrava.benchmarks.synthetic.evaluate import _score_retrieval

        async with _fresh_store() as store:
            expected = await _make_observation(store, content="planted fact", cycle=0)
            decoy_a = await _make_observation(store, content="decoy 1", cycle=1)
            decoy_b = await _make_observation(store, content="decoy 2", cycle=2)
            retrieved = [(decoy_a, 0.8), (decoy_b, 0.7)]
            recalled = await _score_retrieval(
                store=store,
                retrieved=retrieved,
                expected_thought_ids={expected},
            )
            assert recalled is False

    @pytest.mark.asyncio
    async def test_empty_expected_returns_false(
        self,
    ) -> None:
        from engrava.benchmarks.synthetic.evaluate import _score_retrieval

        async with _fresh_store() as store:
            stray = await _make_observation(store, content="anything", cycle=0)
            recalled = await _score_retrieval(
                store=store,
                retrieved=[(stray, 0.9)],
                expected_thought_ids=set(),
            )
            assert recalled is False

    @pytest.mark.asyncio
    async def test_reflection_carrying_expected_fact_counts_as_hit(
        self,
    ) -> None:
        # The REFLECTION-as-answer-carrier branch (b): a retrieved
        # REFLECTION whose ``consolidated_from`` list intersects the
        # expected_thought_ids is a hit, even when no expected OBS is
        # itself in the retrieved set.
        from engrava.benchmarks.synthetic.evaluate import _score_retrieval

        async with _fresh_store() as store:
            obs_a = await _make_observation(store, content="facet A", cycle=0)
            obs_b = await _make_observation(store, content="facet B", cycle=1)
            refl = await _make_reflection(
                store,
                content="cluster summary",
                consolidated_from=[obs_a, obs_b],
                cycle=2,
            )
            decoy = await _make_observation(store, content="unrelated", cycle=3)
            # Note: neither obs_a nor obs_b is in ``retrieved`` — only
            # the REFLECTION and a decoy.  This is exactly the
            # situation synthesis scenarios produce.
            retrieved = [(refl, 0.85), (decoy, 0.40)]
            recalled = await _score_retrieval(
                store=store,
                retrieved=retrieved,
                expected_thought_ids={obs_a, obs_b},
            )
            assert recalled is True

    @pytest.mark.asyncio
    async def test_reflection_with_empty_consolidated_from_does_not_match(
        self,
    ) -> None:
        from engrava.benchmarks.synthetic.evaluate import _score_retrieval

        async with _fresh_store() as store:
            obs = await _make_observation(store, content="planted", cycle=0)
            refl = await _make_reflection(
                store,
                content="legacy summary",
                consolidated_from=None,
                cycle=1,
            )
            retrieved = [(refl, 0.9)]
            recalled = await _score_retrieval(
                store=store,
                retrieved=retrieved,
                expected_thought_ids={obs},
            )
            assert recalled is False

    @pytest.mark.asyncio
    async def test_reflection_consolidated_from_disjoint_does_not_match(
        self,
    ) -> None:
        from engrava.benchmarks.synthetic.evaluate import _score_retrieval

        async with _fresh_store() as store:
            expected_obs = await _make_observation(store, content="A", cycle=0)
            other_obs = await _make_observation(store, content="B", cycle=1)
            refl = await _make_reflection(
                store,
                content="summary over unrelated facts",
                consolidated_from=[other_obs],
                cycle=2,
            )
            retrieved = [(refl, 0.9)]
            recalled = await _score_retrieval(
                store=store,
                retrieved=retrieved,
                expected_thought_ids={expected_obs},
            )
            assert recalled is False

    @pytest.mark.asyncio
    async def test_missing_retrieved_thought_is_skipped_not_raised(
        self,
    ) -> None:
        # A retrieved thought_id that no longer resolves (e.g. raced
        # against a delete) should not crash the helper — the loop just
        # continues to the next entry.
        from engrava.benchmarks.synthetic.evaluate import _score_retrieval

        async with _fresh_store() as store:
            obs = await _make_observation(store, content="actually-recalled", cycle=0)
            retrieved = [("ghost-id-not-in-store", 0.95), (obs, 0.5)]
            recalled = await _score_retrieval(
                store=store,
                retrieved=retrieved,
                expected_thought_ids={obs},
            )
            assert recalled is True


# ---------------------------------------------------------------------------
# Helpers for ``_score_retrieval`` unit tests — small async-context
# wrappers that hide aiosqlite boilerplate and produce real records the
# helper inspects via ``get_thought``.
# ---------------------------------------------------------------------------


@asynccontextmanager
async def _fresh_store() -> AsyncIterator[SqliteEngravaCore]:
    """Minimal in-memory ``SqliteEngravaCore`` with schema applied."""
    import aiosqlite

    async with aiosqlite.connect(":memory:") as db:
        db.row_factory = aiosqlite.Row
        store = SqliteEngravaCore(db=db)
        await store.ensure_schema()
        yield store


async def _make_observation(store: SqliteEngravaCore, *, content: str, cycle: int) -> str:
    from engrava.domain.enums import LifecycleStatus, Priority, ThoughtType
    from engrava.domain.models.thought import ThoughtRecord

    thought = ThoughtRecord(
        thought_id=f"obs-{cycle:04d}",
        thought_type=ThoughtType.OBSERVATION,
        essence=content[:80],
        content=content,
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=cycle,
        updated_cycle=cycle,
        source="unit-test",
        confirmation_count=0,
        confidence=0.9,
    )
    persisted = await store.create_thought(thought)
    return persisted.thought_id


async def _make_reflection(
    store: SqliteEngravaCore,
    *,
    content: str,
    consolidated_from: list[str] | None,
    cycle: int,
) -> str:
    from engrava.domain.enums import LifecycleStatus, Priority, ThoughtType
    from engrava.domain.models.thought import ThoughtRecord

    thought = ThoughtRecord(
        thought_id=f"refl-{cycle:04d}",
        thought_type=ThoughtType.REFLECTION,
        essence=content[:80],
        content=content,
        priority=Priority.P2,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=cycle,
        updated_cycle=cycle,
        source="dreaming",
        confirmation_count=0,
        confidence=0.9,
        consolidated_from=consolidated_from,
    )
    persisted = await store.create_thought(thought)
    return persisted.thought_id


class TestMeasureSynthesisCoverageCleanupClose:
    """``measure_synthesis_coverage`` must not let a close failure replace the body's.

    ``aiosqlite.Connection.__aexit__`` is an unconditional ``await
    close()`` and cannot distinguish a cleanup close (something in the
    body already raised) from a success-path one, so a bare ``async
    with aiosqlite.connect(...) as db:`` would let a failure in that
    close replace whatever the body actually raised. The function opens
    the connection with ``await aiosqlite.connect(...)`` and closes it
    through ``_close_quietly`` when the body raised, as ``evaluate_run``
    does.
    """

    async def test_body_failure_survives_a_failing_cleanup_close(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A close failure during cleanup must not replace the body's own failure.

        Forces ``ensure_schema()`` to raise a ``ValueError`` and the
        subsequent cleanup close to also raise. The ``ValueError`` the
        caller actually needs to see propagates; the close's
        ``RuntimeError`` is only logged.
        """
        import engrava.benchmarks.synthetic.evaluate as evaluate_module

        close_calls = {"n": 0}
        real_connect = evaluate_module.aiosqlite.connect

        def _spy_connect(*args: object, **kwargs: object) -> object:
            # ``aiosqlite.connect()`` itself is synchronous -- it returns
            # a ``Connection`` proxy immediately without opening anything;
            # the real connect happens lazily on ``await``/``async with``.
            # Patching ``close`` here (before either) keeps the returned
            # object a genuine ``Connection`` that still supports both
            # calling conventions, so this spy works whether the caller
            # does ``await aiosqlite.connect(...)`` or
            # ``async with aiosqlite.connect(...) as db:``.
            conn = real_connect(*args, **kwargs)
            real_close = conn.close

            async def _close_blows_up() -> None:
                # Still performs the real close -- only its own failure
                # report afterward is what this test is about.
                close_calls["n"] += 1
                await real_close()
                msg = "close blew up during cleanup"
                raise RuntimeError(msg)

            conn.close = _close_blows_up
            return conn

        monkeypatch.setattr(evaluate_module.aiosqlite, "connect", _spy_connect)

        async def _ensure_schema_blows_up(self: SqliteEngravaCore) -> None:
            msg = "original body failure"
            raise ValueError(msg)

        monkeypatch.setattr(SqliteEngravaCore, "ensure_schema", _ensure_schema_blows_up)

        with pytest.raises(ValueError, match="original body failure"):
            await evaluate_module.measure_synthesis_coverage(
                [object()],  # never inspected -- ensure_schema raises first
                embedding_provider=object(),  # type: ignore[arg-type]
            )

        assert close_calls["n"] == 1, (
            "the cleanup close was never attempted -- a regression that "
            "drops the close call entirely would also let the original "
            "ValueError escape untouched, so that alone is not enough"
        )

    async def test_body_failure_survives_a_close_that_never_releases_anything(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A cleanup close that fails before releasing anything must not win either.

        The spy in ``test_body_failure_survives_a_failing_cleanup_close`` above
        performs the real close and only then raises, so the connection is
        already released when the failure is reported. This spy raises first and
        never touches the real close: the body's failure still propagates, and
        the connection and its non-daemon worker are still alive afterwards. A
        failed cleanup close is reported, not papered over by a forced release.
        """
        import engrava.benchmarks.synthetic.evaluate as evaluate_module

        opened: list[aiosqlite.Connection] = []
        real_connect = evaluate_module.aiosqlite.connect

        def _spy_connect(*args: object, **kwargs: object) -> object:
            conn = real_connect(*args, **kwargs)
            opened.append(conn)

            async def _close_raises_before_releasing_anything() -> None:
                msg = "close blew up before releasing anything"
                raise RuntimeError(msg)

            conn.close = _close_raises_before_releasing_anything
            return conn

        monkeypatch.setattr(evaluate_module.aiosqlite, "connect", _spy_connect)

        async def _ensure_schema_blows_up(self: SqliteEngravaCore) -> None:
            msg = "original body failure"
            raise ValueError(msg)

        monkeypatch.setattr(SqliteEngravaCore, "ensure_schema", _ensure_schema_blows_up)

        try:
            with pytest.raises(ValueError, match="original body failure"):
                await evaluate_module.measure_synthesis_coverage(
                    [object()],  # never inspected -- ensure_schema raises first
                    embedding_provider=object(),  # type: ignore[arg-type]
                )

            assert opened, "the connect() spy never observed a connection being opened"
            for conn in opened:
                assert conn._connection is not None, (
                    "the connection was released although the close spy never "
                    "touched the real close -- a failed close was papered over"
                )
                assert worker_is_alive(conn), (
                    "the worker thread stopped although the close spy raised "
                    "before releasing anything"
                )
        finally:
            # The spy never lets the real close run, so the worker would
            # otherwise outlive the test and block interpreter shutdown.
            for conn in opened:
                await stop_worker(conn)


class TestRunEvaluationWrapper:
    """``run_evaluation`` drives asyncio for synchronous callers."""

    def test_sync_wrapper_runs(
        self,
        embedding_provider: EmbeddingProviderProtocol,
    ) -> None:
        result = run_evaluation(
            generate_dataset(
                seed=20260508,
                n_conversations=2,
                avg_turns_per_conversation=10,
                distraction_density=0.3,
            ),
            dreaming_enabled=False,
            embedding_provider=embedding_provider,
        )
        assert result.total_questions > 0


class TestImportErrorUx:
    """Missing extras → exit code 2 with actionable message."""

    def test_resolve_embedding_provider_exits_on_missing_extras(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        # Simulate a vanilla install without the embeddings extras.
        # The helper probes the third-party ``sentence_transformers``
        # package via ``importlib.util.find_spec`` — patch that to
        # return ``None`` so the helper takes the missing-extras branch
        # even when the package is installed in the test environment.
        import importlib.util

        original_find_spec = importlib.util.find_spec

        def fake_find_spec(name: str, *args: object, **kwargs: object) -> object:
            if name == "sentence_transformers":
                return None
            return original_find_spec(name, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)

        with pytest.raises(SystemExit) as excinfo:
            resolve_embedding_provider_or_exit()
        assert excinfo.value.code == 2
        err = capsys.readouterr().err
        assert "embeddings-local" in err


# ---------------------------------------------------------------------------
# JSON summary smoke
# ---------------------------------------------------------------------------


class TestSummaryFormats:
    """Both text and JSON summary writers run cleanly on real results."""

    @pytest.mark.asyncio
    async def test_json_summary_writes_payload_to_path(
        self,
        embedding_provider: EmbeddingProviderProtocol,
        tmp_path: Path,
    ) -> None:
        from engrava.benchmarks.synthetic.runner import (
            _BindingResult,
            _CliArgs,
            _CliReport,
            _write_json_report,
        )

        off = await evaluate_run(
            _tiny_dataset(),
            dreaming_enabled=False,
            embedding_provider=embedding_provider,
        )
        on = off  # smoke — payload shape is what we are checking, not numerics.
        target = tmp_path / "summary.json"
        args = _CliArgs(
            regenerate=False,
            seed=0,
            n_conversations=0,
            avg_turns_per_conversation=0,
            distraction_density=0.0,
            scenarios=frozenset(),
            output_format="json",
            output_path=target,
            top_k=5,
            with_reproducibility=True,
        )
        report = _CliReport(
            binding_results=(
                _BindingResult(
                    label="AC-9a synthesis coverage",
                    value=0.85,
                    threshold=0.80,
                    passed=True,
                    rule_text=">= 0.80",
                ),
            ),
            reproducibility_off=off,
            reproducibility_on=on,
        )
        _write_json_report(report=report, passed=True, args=args)
        payload = json.loads(target.read_text(encoding="utf-8"))
        assert "reproducibility" in payload
        assert "binding" in payload
        assert payload["passed"] is True
        assert payload["binding"][0]["label"] == "AC-9a synthesis coverage"

    @pytest.mark.asyncio
    async def test_text_summary_writes_to_stdout(
        self,
        embedding_provider: EmbeddingProviderProtocol,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        from engrava.benchmarks.synthetic.runner import (
            _BindingResult,
            _CliReport,
            _write_text_report,
        )

        off = await evaluate_run(
            _tiny_dataset(),
            dreaming_enabled=False,
            embedding_provider=embedding_provider,
        )
        on = off
        report = _CliReport(
            binding_results=(
                _BindingResult(
                    label="AC-9a synthesis coverage",
                    value=0.85,
                    threshold=0.80,
                    passed=True,
                    rule_text=">= 0.80",
                ),
            ),
            reproducibility_off=off,
            reproducibility_on=on,
        )
        _write_text_report(report=report, passed=True)
        out = capsys.readouterr().out
        assert "Engrava Synthetic Benchmark Suite" in out
        assert "Binding acceptance measurements" in out
        assert "Reproducibility snapshot" in out
        assert "AC-9a synthesis coverage" in out
