"""SqliteEngravaCore — core SQLite thought-graph persistence.

Provides async CRUD for thoughts, edges, actions, and brute-force
embedding similarity search.  All SQL uses parameterized queries.

The ``_row_to_thought`` method is an overridable template method —
subclasses can override it to produce richer model types while
reusing all core SQL logic.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import datetime
import enum
import functools
import hashlib
import inspect
import json
import logging
import math
import re
import reprlib
import sqlite3
import struct
import time
import unicodedata
import uuid as _uuid
from dataclasses import dataclass
from itertools import islice
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Final,
    Literal,
    NamedTuple,
    NoReturn,
    ParamSpec,
    Self,
    TypeVar,
    cast,
)

import aiosqlite
import numpy as np
from pydantic import TypeAdapter, ValidationError

from engrava.config_validation import (
    ConfigError,
    own_str,
    require_exact_type,
    require_exact_type_or_none,
    require_int,
    require_int_or_none,
    require_nonneg_int,
    require_positive_int,
)
from engrava.domain._page_bounds import require_non_negative_bound
from engrava.domain.dreaming import (
    CENTROID_MODEL_NAME,
    ConsolidationResult,
    compute_centroid,
)
from engrava.domain.enums import (
    ActionStatus,
    ActionType,
    EdgeType,
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    ThoughtType,
    ThoughtVisibility,
    VerificationStatus,
)
from engrava.domain.exceptions import (
    ActionNotFoundError,
    ConnectionQuarantinedError,
    CorruptRecordError,
    CycleProviderError,
    DedupLockReentryError,
    DerivedRecordError,
    DuplicateEdgeError,
    EdgeNotFoundError,
    EmbeddingDimensionUnknownError,
    EmbeddingGenerationError,
    EmbeddingModelMismatchError,
    EmbeddingProviderContractError,
    EmbeddingQueryPrefixMismatchError,
    EngineOwnedFieldError,
    EngravaError,
    InvalidRevisionTokenError,
    JournalIntegrityError,
    ReferentialIntegrityError,
    SchemaVersionError,
    SourceThoughtNotFoundError,
    StaleDataError,
    SupersessionError,
    ThoughtNotFoundError,
    VectorDimensionMismatchError,
    WriteContentionError,
    WriteLockTimeoutError,
)
from engrava.domain.models._revision_token import (
    DecodedRevisionToken,
    decode_revision_token,
    encode_revision_token,
)
from engrava.domain.models._temporal import canonical_timestamp, parse_iso8601_to_utc
from engrava.domain.models.action import ActionRecord
from engrava.domain.models.edge import EdgeRecord
from engrava.domain.models.embedding import EmbeddingBackfillResult, EmbeddingRecord
from engrava.domain.models.filters import compile_effective_predicate
from engrava.domain.models.journal import JournalIntegrityResult
from engrava.domain.models.provenance import ProvenanceContext
from engrava.domain.models.supersession import SupersessionResult
from engrava.domain.models.thought import MetadataValue, ThoughtRecord
from engrava.domain.models.ttl import CleanupResult
from engrava.domain.models.versioned import Versioned
from engrava.domain.protocols.derived_records import (
    DeriveContext,
    DerivedRecord,
    DerivedRecordProducerProtocol,
    DeriveGates,
    DeriveResult,
)
from engrava.domain.protocols.dreaming import DreamingConsolidatorProtocol
from engrava.domain.protocols.embedding_provider import RoleAwareEmbeddingProvider
from engrava.domain.protocols.hooks import DefaultEngravaHooks, EngravaHooksProtocol
from engrava.domain.scope import (
    DEFAULT_SCOPE_KEY,
    MALFORMED_SCOPE_KEY,
    SCOPE_KEY,
    ScopeKey,
    first_pair_wins,
    scope_key_of_json,
    scope_key_of_value,
    scope_of,
)
from engrava.infrastructure.exception_text import (
    _describe_for_log,
    _exception_text,
    _exception_type_name,
    _frame_only_stack,
)
from engrava.infrastructure.sqlite.aiosqlite_connect import (
    connect,
    read_only_uri,
    read_write_existing_uri,
    read_write_target,
)
from engrava.infrastructure.sqlite.connection_revocation import ConnectionRevocationToken
from engrava.infrastructure.sqlite.contention import (
    CONNECTION_SETUP_STEP,
    SCHEMA_SETUP_STEP,
    VECTOR_INDEX_SETUP_STEP,
    ContentionBudget,
    is_busy_error,
)
from engrava.infrastructure.sqlite.core._cleanup import (
    _close_failed_open,
    _close_provider,
    _ProviderClose,
    _Recovery,
)
from engrava.infrastructure.sqlite.core._cleanup import (
    _close_quietly as _close_quietly,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core._cleanup import (
    _run_cleanup_step_quietly as _run_cleanup_step_quietly,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core._task_flags import _SUPPRESS_NESTED_AUTO_COMMIT
from engrava.infrastructure.sqlite.core._task_flags import (
    _SUPPRESS_SEARCH_METRICS as _SUPPRESS_SEARCH_METRICS,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.collapse import (
    _collapse_ranked_by_unit as _collapse_ranked_by_unit,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.collapse import (
    _normalize_collapse_key as _normalize_collapse_key,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.collapse import (
    _retain_ranked_by_unit as _retain_ranked_by_unit,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.embedding_coverage import (
    BackfillCandidate,
    count_missing,
    read_backfill_page,
    read_if_still_missing,
    read_stored_identity,
)
from engrava.infrastructure.sqlite.core.embedding_roles import (
    _embed_query as _embed_query,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.fts_query import (
    _FTS_BOOLEAN_OPERATORS as _FTS_BOOLEAN_OPERATORS,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.fts_query import (
    _FTS_FIELD_FILTER_RE as _FTS_FIELD_FILTER_RE,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.fts_query import (
    _FTS_UNSAFE_CHAR_RE as _FTS_UNSAFE_CHAR_RE,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.fts_query import (
    _collapse_fts_wildcards as _collapse_fts_wildcards,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.fts_query import (
    _format_fts_bare_fragment as _format_fts_bare_fragment,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.fts_query import (
    _fragment_exposes_fts_operator as _fragment_exposes_fts_operator,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.fts_query import (
    _has_balanced_quoted_phrase as _has_balanced_quoted_phrase,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.fts_query import (
    _normalize_fts_query as _normalize_fts_query,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.fts_query import (
    _normalize_fts_query_bare as _normalize_fts_query_bare,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.fts_query import (
    _normalize_fts_token as _normalize_fts_token,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.fts_query import (
    _query_is_expert_syntax as _query_is_expert_syntax,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.fts_query import (
    _sanitize_fts_bare_token as _sanitize_fts_bare_token,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.fts_query import (
    _strip_fts_boundary_punctuation as _strip_fts_boundary_punctuation,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.lifecycle import (
    _ORPHAN_SWEEP_PAGE_SIZE as _ORPHAN_SWEEP_PAGE_SIZE,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.lifecycle import LifecycleService
from engrava.infrastructure.sqlite.core.lifecycle import (
    _clamp_decay as _clamp_decay,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.lifecycle import (
    _ensure_utc as _ensure_utc,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.lifecycle import (
    _hygiene_inactive_enough as _hygiene_inactive_enough,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.lifecycle import (
    _hygiene_protected as _hygiene_protected,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.lifecycle import (
    _HygieneGcOutcome as _HygieneGcOutcome,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.lifecycle import (
    _split_expired_by_pinned as _split_expired_by_pinned,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.metrics import (
    _LatencyRingBuffer as _LatencyRingBuffer,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.migrator import CoreSchemaMigrator
from engrava.infrastructure.sqlite.core.payload_indexes import refuse_unparseable_provenance
from engrava.infrastructure.sqlite.core.restore_epoch import (
    RESTORE_EPOCH_FINGERPRINT_SQL,
    RESTORE_EPOCH_METADATA_KEY,
    MalformedRestoreEpochError,
    interpret_restore_epoch,
)
from engrava.infrastructure.sqlite.core.retrieval import (
    _DEFAULT_RECENCY_NOW_HALF_LIFE_SECONDS as _DEFAULT_RECENCY_NOW_HALF_LIFE_SECONDS,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.retrieval import (
    _MIN_RECENCY_SCORE as _MIN_RECENCY_SCORE,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.retrieval import (
    _RECENCY_NUDGE_THRESHOLD as _RECENCY_NUDGE_THRESHOLD,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.retrieval import (
    _SQLITE_MAX_VARS as _SQLITE_MAX_VARS,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.retrieval import (
    _VEC0_OVERFETCH_CAP as _VEC0_OVERFETCH_CAP,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.retrieval import (
    RetrievalEngine,
    _resolve_thought_visibility,
)
from engrava.infrastructure.sqlite.core.retrieval import (
    _archived_exclusion_sql as _archived_exclusion_sql,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.retrieval import (
    _query_vector_is_degenerate as _query_vector_is_degenerate,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.schema_constants import (
    _CANONICAL_FRACTION_GLOB as _CANONICAL_FRACTION_GLOB,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.schema_constants import (
    _CANONICAL_TIMESTAMP_COLUMNS as _CANONICAL_TIMESTAMP_COLUMNS,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.schema_constants import (
    _CANONICAL_WHOLE_SECOND_GLOB as _CANONICAL_WHOLE_SECOND_GLOB,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.schema_constants import (
    _CORE_SCHEMA_BOOTSTRAP_FLOOR as _CORE_SCHEMA_BOOTSTRAP_FLOOR,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.schema_constants import (
    _CORE_TABLE_NAMES as _CORE_TABLE_NAMES,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.schema_constants import (
    _FK_RECREATE_TARGET_VERSION as _FK_RECREATE_TARGET_VERSION,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.schema_constants import (
    _TIMESTAMP_NORMALISATION_BATCH_SIZE as _TIMESTAMP_NORMALISATION_BATCH_SIZE,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.schema_constants import (
    _ZERO_FRACTION_GLOB as _ZERO_FRACTION_GLOB,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.schema_constants import (
    CORE_SCHEMA_HEAD_VERSION as CORE_SCHEMA_HEAD_VERSION,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.scoring import (
    _normalize_min_max as _normalize_min_max,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.scoring import (
    _parse_recency_now as _parse_recency_now,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.scoring import (
    _parse_row_timestamp as _parse_row_timestamp,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.scoring import (
    _sort_scored_descending as _sort_scored_descending,  # noqa: PLC0414
)
from engrava.infrastructure.sqlite.core.update_sql import _build_update_sql
from engrava.infrastructure.sqlite.hygiene import (
    HygieneResult,
)
from engrava.infrastructure.sqlite.journal_writer import JournalWriter
from engrava.infrastructure.sqlite.json_depth import sqlite_json_max_depth
from engrava.infrastructure.sqlite.scope_partitions import (
    DEFAULT_ROW,
    NAME_ROW,
    metadata_transport,
    partition_order,
    scope_partition_query,
)

if TYPE_CHECKING:
    from collections.abc import (
        AsyncIterator,
        Awaitable,
        Callable,
        Coroutine,
        Iterable,
        Iterator,
        Mapping,
        Sequence,
    )
    from pathlib import Path

    from engrava.config import (
        EmbeddingConfig,
        EngravaConfig,
        HygienePolicyConfig,
        MetricsConfig,
        SearchConfig,
    )
    from engrava.domain.exceptions import SupersessionReason
    from engrava.domain.manifest import ExtensionManifest
    from engrava.domain.models.filters import MetadataFilter, ValidTime, VisibilityQueryFilter
    from engrava.domain.models.metrics import EngravaMetrics
    from engrava.domain.models.search import HybridSearchResult
    from engrava.domain.models.versioned import RevisionToken
    from engrava.domain.protocols.cycle_provider import CycleProvider
    from engrava.domain.protocols.embedding_provider import EmbeddingProviderProtocol
    from engrava.domain.protocols.hooks import MindQLExtension
    from engrava.infrastructure.sqlite.core._cleanup import _Settled
    from engrava.infrastructure.sqlite.vector_sqlite_vec import SqliteVecSearchBackend
    from engrava.mindql.executor import MindQLResult
    from engrava.mindql.mutation import MutationPlan
    from engrava.mindql.parser import MindQLQuery

logger = logging.getLogger(__name__)

#: Recursion guard for the derived-records extension seam. Set for the duration
#: of a ``derive_records`` dispatch and its per-child inserts; the dispatch paths
#: consult it, so a write issued *during* derivation (including one a
#: contract-violating producer performs) does not dispatch a nested derivation.
#: Depth is thereby bounded to at most one. A ``ContextVar`` (not a plain
#: attribute) so the flag is task-local and safe under concurrent stores.
_IN_DERIVATION: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "engrava_in_derivation",
    default=False,
)

#: The thought ids a running deduplicating write has already named in a by-hash
#: WARNING (see :func:`_warn_once_per_candidate`); ``None`` outside such a write.
#: A ``ContextVar`` so the set is task-local and a nested write has its own.
_WARNED_CANDIDATES: contextvars.ContextVar[set[str] | None] = contextvars.ContextVar(
    "engrava_warned_candidates",
    default=None,
)

_Params = ParamSpec("_Params")
_Result = TypeVar("_Result")


def _warn_once_per_candidate(
    method: Callable[_Params, Coroutine[Any, Any, _Result]],
) -> Callable[_Params, Coroutine[Any, Any, _Result]]:
    """Give each call of a by-hash writer its own record of the candidates it has named.

    The by-hash lookup skips a damaged candidate and names one whose metadata is valid
    JSON in one WARNING. A write that
    looks twice (``get_or_create`` and ``upsert_by_hash`` probe before and after
    the pre-insert seam; ``bulk_store`` looks once per item) would name the same
    damaged row on every look, so the call remembers the ids it has named and
    :meth:`SqliteEngravaCore._warn_candidate_skipped` logs each once per call.
    A call nested in another (a hook that writes) starts its own record and the
    outer one comes back when it ends.
    """

    @functools.wraps(method)
    async def run(*args: _Params.args, **kwargs: _Params.kwargs) -> _Result:
        token = _WARNED_CANDIDATES.set(set())
        try:
            return await method(*args, **kwargs)
        finally:
            _WARNED_CANDIDATES.reset(token)

    return run


#: Informational label naming the write operation that triggered derivation.
#: Purely descriptive (surfaced on ``DeriveContext.origin``); never consulted
#: for recursion control or authorization.
_DERIVATION_ORIGIN: contextvars.ContextVar[str] = contextvars.ContextVar(
    "engrava_derivation_origin",
    default="create_thought",
)

#: Informational ``DeriveContext.origin`` label for the explicit backfill entry
#: point (``derive_existing``), distinguishing a retroactive backfill from the
#: automatic on-store write operations. Purely descriptive — never consulted for
#: recursion control or gating.
_ORIGIN_DERIVE_EXISTING = "derive_existing"


@dataclass(frozen=True)
class _DerivationOutcome:
    """Per-source tally of derived-child persistence outcomes for one dispatch.

    Returned by the shared per-child dispatch loop so the explicit backfill
    entry point can report counts; the automatic on-store path computes the same
    tally but discards it (its callers observe derivation only through the store
    state). Private to this module — the public counterpart is
    :class:`~engrava.domain.protocols.derived_records.DeriveResult`.

    Attributes:
        created: Children newly inserted this dispatch.
        reused: Children that already existed and were reused (conflict-as-reuse).
        skipped: Children whose persistence failed under ``on_error="log"``.

    """

    created: int = 0
    reused: int = 0
    skipped: int = 0


@dataclass(frozen=True)
class _DeleteAtomicResult:
    """Outcome of :meth:`SqliteEngravaCore._delete_thought_atomic`.

    Two independent questions, not one: whether the *parent* thought was
    removed, and whether the call wrote *anything at all*. They can diverge —
    a ``thought_id`` that never matched a row still triggers an unconditional
    orphan sweep of any child rows a schema without FK enforcement is
    carrying, which is a real write even though ``deleted`` is ``False``.
    ``delete_thought`` / ``cleanup_expired`` need ``wrote_anything`` to decide
    whether they have anything of their own to commit; a per-branch boolean
    that only tracked ``deleted`` would silently roll back that sweep instead.

    Attributes:
        deleted: Whether the parent thought row was actually removed.
        wrote_anything: Whether the connection's ``total_changes`` rose across
            the parent delete and the child sweep. A vetoed parent delete,
            whose savepoint this call rolls back (see
            :meth:`SqliteEngravaCore._delete_thought_atomic`), reports
            ``False``, even though a trigger may have written a row for part
            of the call's execution.

    """

    deleted: bool
    wrote_anything: bool


class _DeleteExpectation(NamedTuple):
    """What a conditional delete requires of the row at the moment it deletes.

    Built from the caller's token and the fingerprint the call's own early read
    fetched, and put into the ``DELETE``'s ``WHERE`` clause: by
    :meth:`SqliteEngravaCore._delete_thought_atomic` for a thought, by
    :meth:`SqliteEngravaCore.delete_edge` for an edge. An unconditional delete
    passes none.

    Attributes:
        revision: The ``revision`` the token names.
        epoch_fingerprint: The lossless fingerprint of the restore epoch the
            early read saw (see
            :data:`~engrava.infrastructure.sqlite.core.restore_epoch.RESTORE_EPOCH_FINGERPRINT_SQL`).

    """

    revision: int
    epoch_fingerprint: str


#: Fixed namespaces for the deterministic identities the derived-records seam
#: assigns. A derived thought's ``thought_id`` is ``uuid5`` over its content (in
#: the default scope) or over its scope and content (in any other scope, in a
#: namespace of its own), so byte-identical derived content in one scope maps to
#: one stored thought and re-running derivation is idempotent; the provenance
#: edge id is ``uuid5`` over its endpoints + type, so a re-run reuses the same
#: edge row.
_DERIVED_THOUGHT_NAMESPACE = _uuid.UUID("d1f5e6a2-3b4c-5d6e-8f90-a1b2c3d4e5f6")
_DERIVED_SCOPED_THOUGHT_NAMESPACE = _uuid.UUID("c4a8d9e1-6f70-5b82-9a13-d5e6f7a8b9c0")
_DERIVED_EDGE_NAMESPACE = _uuid.UUID("e2a6f7b3-4c5d-6e7f-9a01-b2c3d4e5f6a7")

#: Upper bound on a derived thought's ``essence`` (matches the
#: ``ThoughtRecord.essence`` field constraint).
_DERIVED_ESSENCE_MAX_CHARS = 200


def _essence_from_content(content: str) -> str:
    """Derive a compact ``essence`` preview from a derived record's content.

    The persisted thought stores the full ``content`` verbatim; the ``essence``
    is only a short preview (the ``ThoughtRecord.essence`` bound is
    :data:`_DERIVED_ESSENCE_MAX_CHARS` characters), so no information is lost by
    truncating it. Truncation is **best-effort combining-mark-aware**, not full
    Unicode grapheme-cluster segmentation: when the truncation boundary falls on
    a combining mark, it backs off past the base+mark run so a base character is
    not left without its mark. Multi-code-point graphemes beyond simple
    base+combining sequences (e.g. emoji ZWJ sequences, regional-indicator pairs)
    are not specially handled. ``content`` is guaranteed non-empty by
    ``DerivedRecord`` validation, so the result is always a valid non-empty
    essence.

    Args:
        content: The derived record's (non-empty) content.

    Returns:
        A non-empty essence preview of at most ``_DERIVED_ESSENCE_MAX_CHARS``
        code points.

    """
    if len(content) <= _DERIVED_ESSENCE_MAX_CHARS:
        # Short enough to preview verbatim — no truncation, nothing to sever.
        return content
    end = _DERIVED_ESSENCE_MAX_CHARS
    while end > 0 and unicodedata.combining(content[end]):
        end -= 1
    if end == 0:
        # Degenerate: a run of combining marks spans the whole boundary window,
        # so there is no base character to cut after. Fall back to a raw
        # code-point truncation — non-empty and no worse than the input's own
        # structure — rather than emitting a single detached combining mark.
        return content[:_DERIVED_ESSENCE_MAX_CHARS]
    return content[:end]


def _derived_thought_id(content: str) -> str:
    """Return the deterministic identity of a derived thought for *content*.

    A ``uuid5`` over the content, so byte-identical derived content maps to a
    single stored thought (intra-family duplicates collapse; a re-run reuses the
    same row).

    Args:
        content: The derived thought's full content.

    Returns:
        A canonical UUID string usable as a ``thought_id``.

    """
    return str(_uuid.uuid5(_DERIVED_THOUGHT_NAMESPACE, content))


def _scoped_derived_thought_id(scope: str, content: str) -> str:
    """Return the deterministic identity of a derived thought in a non-default scope.

    A ``uuid5`` over the scope, a NUL character and the content, in a namespace of
    its own. The scope grammar has no NUL character, so the name splits
    unambiguously, and the separate namespace keeps this domain apart from
    :func:`_derived_thought_id`: default-scope content that reads ``a``, NUL,
    ``body`` and the content ``body`` in scope ``a`` cannot collide.

    Args:
        scope: The scope, a name within the scope grammar (never the default).
        content: The derived thought's full content.

    Returns:
        A canonical UUID string usable as a ``thought_id``.

    """
    return str(_uuid.uuid5(_DERIVED_SCOPED_THOUGHT_NAMESPACE, f"{scope}\x00{content}"))


def _derived_child_id(scope: str | None, content: str) -> str:
    """Return a derived child's identity: content-addressed, and scoped outside the default.

    Args:
        scope: The child's scope (its source's), or ``None`` for the default
            scope.
        content: The derived thought's full content.

    Returns:
        :func:`_derived_thought_id` for the default scope, so no existing id
        changes, and :func:`_scoped_derived_thought_id` for any other scope.

    """
    if scope is None:
        return _derived_thought_id(content)
    return _scoped_derived_thought_id(scope, content)


def _has_derived_identity(thought_id: str, content: str, scope_key: ScopeKey) -> bool:
    """Return whether ``thought_id`` is the content address of ``content``.

    A derived child's id is the content address of its content: the default one
    for a child in the default scope, and the scoped one, computed for the
    thought's own scope, for a child in any other scope. The default content
    address is accepted whatever the scope, so a child a pre-0.8.0 store wrote
    into a non-default scope is still recognised.

    Args:
        thought_id: The stored thought's id.
        content: The stored thought's content.
        scope_key: The stored thought's partition key (see
            :func:`_scope_key_of_stored`).

    Returns:
        ``True`` when the id equals either content address.

    """
    if thought_id == _derived_thought_id(content):
        return True
    key = scope_key
    if not key.is_valid or key.is_default:
        return False
    scope = key.name
    return scope is not None and thought_id == _scoped_derived_thought_id(scope, content)


def _derived_scope(source: ThoughtRecord, record: DerivedRecord) -> str | None:
    """Return the scope a derived child takes, which is its source's.

    Args:
        source: The source thought.
        record: The producer's derived record.

    Returns:
        The source's scope, or ``None`` for the default scope.

    Raises:
        DerivedRecordError: If the source holds a scope outside the scope
            grammar, or the record sets a ``metadata.scope`` other than its
            source's.

    """
    try:
        scope = scope_of(source.metadata)
    except ValueError as exc:
        msg = "source thought holds a scope outside the scope grammar"
        raise DerivedRecordError(source.thought_id, msg) from exc
    if SCOPE_KEY in record.metadata and record.metadata[SCOPE_KEY] != scope:
        msg = "derived record sets a scope other than its source's"
        raise DerivedRecordError(source.thought_id, msg)
    return scope


def _derived_edge_id(from_thought_id: str, to_thought_id: str) -> str:
    """Return the deterministic identity of a ``DERIVED_FROM`` provenance edge.

    A ``uuid5`` over the endpoints and edge type, so re-running derivation
    reuses the same edge row (conflict-safe on both the primary key and the
    ``(from, to, type)`` unique constraint).

    Args:
        from_thought_id: The derived (source-of-edge) thought id.
        to_thought_id: The originating source thought id.

    Returns:
        A canonical UUID string usable as an ``edge_id``.

    """
    key = f"{from_thought_id}|{to_thought_id}|{EdgeType.DERIVED_FROM.value}"
    return str(_uuid.uuid5(_DERIVED_EDGE_NAMESPACE, key))


#: SQLite extended result codes that identify an identity collision the
#: derived-records seam treats as conflict-as-reuse: a ``UNIQUE`` constraint
#: (2067) or a ``PRIMARY KEY`` constraint (1555). Classified structurally via
#: :attr:`sqlite3.Error.sqlite_errorcode` rather than by inspecting the message
#: text, so the check is locale/driver-independent and never misclassifies a
#: differently-worded constraint (e.g. a ``CHECK`` or ``FOREIGN KEY`` failure).
_UNIQUE_CONSTRAINT_ERRORCODES: frozenset[int] = frozenset(
    {
        getattr(sqlite3, "SQLITE_CONSTRAINT_UNIQUE", 2067),
        getattr(sqlite3, "SQLITE_CONSTRAINT_PRIMARYKEY", 1555),
    },
)


def _is_unique_violation(exc: aiosqlite.IntegrityError) -> bool:
    """Return ``True`` when *exc* is a UNIQUE / PRIMARY KEY constraint violation.

    Used by the derived-records seam to treat an identity collision as reuse
    (conflict-as-reuse) rather than an error, while letting other integrity
    failures (e.g. FOREIGN KEY, CHECK) propagate. Classification uses SQLite's
    extended result code (:attr:`sqlite3.Error.sqlite_errorcode`, available on
    Python 3.11+) — a UNIQUE (2067) or PRIMARY KEY (1555) code — instead of
    matching the message text, which is locale/driver-fragile and could
    misclassify (e.g. a ``CHECK`` constraint whose name contains ``"unique"``).

    Args:
        exc: The raised SQLite integrity error.

    Returns:
        ``True`` for a UNIQUE/PK violation, ``False`` otherwise (a FOREIGN KEY,
        CHECK, or other integrity failure is *not* treated as a unique
        violation and re-raises upstream).

    """
    errorcode = getattr(exc, "sqlite_errorcode", None)
    if not isinstance(errorcode, int):
        # Unreachable on the supported floor (Python >= 3.11 always exposes
        # ``sqlite_errorcode``). Fail safe rather than guessing from fragile
        # message text: "not a recognised unique violation" lets the caller
        # propagate the original error instead of misclassifying it.
        return False  # pragma: no cover
    return errorcode in _UNIQUE_CONSTRAINT_ERRORCODES


#: The extended result code for a ``FOREIGN KEY`` constraint violation (787).
#: Classified structurally via :attr:`sqlite3.Error.sqlite_errorcode` so a
#: user-defined trigger that merely mentions "foreign key" in its ``RAISE(ABORT,
#: ...)`` message (a ``SQLITE_CONSTRAINT_TRIGGER``, 1811) is never misread as a
#: real referential-integrity failure.
_FOREIGN_KEY_CONSTRAINT_ERRORCODE: int = getattr(sqlite3, "SQLITE_CONSTRAINT_FOREIGNKEY", 787)


def _is_foreign_key_violation(exc: aiosqlite.IntegrityError) -> bool:
    """Return ``True`` when *exc* is a genuine ``FOREIGN KEY`` constraint failure.

    Uses SQLite's extended result code (Python 3.11+) rather than a message
    substring, so a differently-sourced abort whose text happens to contain
    "foreign key" (e.g. a trigger ``RAISE(ABORT, ...)``) is not misclassified.

    Args:
        exc: The raised SQLite integrity error.

    Returns:
        ``True`` for a FOREIGN KEY violation, ``False`` otherwise.

    """
    errorcode = getattr(exc, "sqlite_errorcode", None)
    if not isinstance(errorcode, int):
        # Unreachable on the supported floor (Python >= 3.11 always exposes
        # ``sqlite_errorcode``). Fail safe rather than guessing from fragile
        # message text: "not a recognised FK violation" lets the caller
        # propagate the original error instead of misclassifying it.
        return False  # pragma: no cover
    return errorcode == _FOREIGN_KEY_CONSTRAINT_ERRORCODE


#: SQLite result codes that identify lock contention: the primary ``SQLITE_BUSY``
#: (5) plus its extended forms — a busy signal raised specifically during hot
#: journal recovery (261) or when a snapshot cannot be maintained (517), and
#: the equivalent of the primary code once extended result codes are in force
#: (773). Classified structurally via :attr:`sqlite3.Error.sqlite_errorcode`,
#: matching :data:`_UNIQUE_CONSTRAINT_ERRORCODES` above, so contention is never
#: confused with an unrelated ``OperationalError`` (a locked schema, a missing
#: table) that happens to share the generic "database is locked" wording.
_BUSY_ERRORCODES: frozenset[int] = frozenset(
    {
        getattr(sqlite3, "SQLITE_BUSY", 5),
        getattr(sqlite3, "SQLITE_BUSY_RECOVERY", 261),
        getattr(sqlite3, "SQLITE_BUSY_SNAPSHOT", 517),
        getattr(sqlite3, "SQLITE_BUSY_TIMEOUT", 773),
    },
)


def _is_busy_error(exc: sqlite3.OperationalError) -> bool:
    """Return ``True`` when *exc* is ``SQLITE_BUSY`` (or an extended busy code).

    Used to decide whether a failed ``BEGIN IMMEDIATE`` is lock contention —
    worth retrying — or some other ``OperationalError`` that retrying cannot
    fix. Classification uses the extended result code rather than matching the
    message text, which is locale/driver-fragile.

    Args:
        exc: The raised SQLite operational error.

    Returns:
        ``True`` for a busy/lock-contention error, ``False`` otherwise.

    """
    errorcode = getattr(exc, "sqlite_errorcode", None)
    if not isinstance(errorcode, int):
        # Unreachable on the supported floor (Python >= 3.11 always exposes
        # ``sqlite_errorcode``). Fail safe rather than guessing from fragile
        # message text: "not a recognised busy error" lets the caller
        # propagate the original error instead of misclassifying it.
        return False  # pragma: no cover
    return errorcode in _BUSY_ERRORCODES


#: Maximum number of ``BEGIN IMMEDIATE`` attempts the dedup probe-and-insert
#: window makes before giving up and raising :class:`WriteContentionError`.
#: ``PRAGMA busy_timeout`` already makes each individual attempt wait for the
#: lock; this bounds how many times the store tries again *after* an attempt
#: has exhausted that wait, for the case where contention outlasts it.
_DEDUP_BEGIN_MAX_ATTEMPTS: Final = 3

#: Delay, in seconds, before each retry of a busy ``BEGIN IMMEDIATE``, doubling
#: per attempt (0.05s before the 2nd attempt, 0.1s before the 3rd). Kept short
#: relative to the default 5s ``busy_timeout``: each attempt has already waited
#: out normal contention by the time it fails, so the retry delay only needs to
#: let a sibling transaction that is *between* statements finish, not to
#: substitute for the busy wait itself.
_DEDUP_BEGIN_RETRY_BASE_SECONDS: Final = 0.05


class _QuarantinedConnection:
    """Terminal stand-in installed on a quarantined store's ``_db`` slot.

    Once a store is quarantined its real connection is *detached* and this proxy
    takes the ``_db`` slot. Every attribute access other than an idempotent
    ``close`` raises :class:`ConnectionQuarantinedError`, so a quarantined store
    fails hard on **any** core-initiated DB operation — ``commit``, ``execute``,
    ``cursor``, a read, or one of the direct-commit sites that bypass the
    :meth:`SqliteEngravaCore._maybe_commit` flag guard — **independent of whether
    the physical connection actually closed**.

    ``close`` is a no-op so store shutdown stays graceful after quarantine.
    Private to this module; never part of the public API.

    Args:
        reason: Human-readable cause, surfaced on every raised error.

    """

    def __init__(self, reason: str) -> None:
        self._reason = reason

    async def close(self) -> None:
        """Idempotent no-op — the real connection is already detached."""

    def __getattr__(self, name: str) -> NoReturn:
        """Reject every other attribute access on a quarantined connection.

        Args:
            name: The attribute being accessed (e.g. ``execute``/``commit``).

        Raises:
            ConnectionQuarantinedError: Always.

        """
        raise ConnectionQuarantinedError(self._reason)


#: Terminal action statuses — the only statuses that contribute to a thought's
#: ``action_outcome_score`` aggregate. Non-terminal statuses (PLANNED,
#: EXECUTING, BLOCKED) are excluded because their outcome is not yet decided.
_TERMINAL_ACTION_STATUSES: frozenset[ActionStatus] = frozenset(
    {ActionStatus.CONFIRMED, ActionStatus.FAILED}
)

#: Field names the engine owns: ``update_thought`` and ``update_edge`` refuse
#: them with :class:`~engrava.domain.exceptions.EngineOwnedFieldError`.
#: Confirmations are recorded by :meth:`SqliteEngravaCore.confirm_thought` (or
#: a deduplication hit), accesses by ``record_access`` and the retrieval paths,
#: and ``action_outcome_score`` is recomputed from the thought's actions. The
#: store's own writers use their own SQL, so none of them goes through the
#: update methods this guards.
_ENGINE_OWNED_FIELDS: Final[frozenset[str]] = frozenset(
    {"confirmation_count", "access_count", "last_accessed_at", "action_outcome_score"}
)


def _refuse_engine_owned_fields(entity_type: str, changes: Mapping[str, object]) -> None:
    """Refuse an update whose arguments name an engine-owned field.

    The check reads only the names in ``changes``, never their values, so it
    holds for a value equal to the stored one too.

    Args:
        entity_type: ``"ThoughtRecord"`` or ``"EdgeRecord"``, carried onto the
            error.
        changes: The keyword arguments the update call received.

    Raises:
        EngineOwnedFieldError: If ``changes`` names any engine-owned field.

    """
    owned = _ENGINE_OWNED_FIELDS.intersection(changes)
    if owned:
        raise EngineOwnedFieldError(entity_type=entity_type, fields=tuple(sorted(owned)))


class _VersionedThoughtRow(NamedTuple):
    """A thought row read together with the restore epoch, from one snapshot.

    Attributes:
        row: The ``thought`` row (the epoch columns ride along under private
            names, which every row mapper ignores).
        epoch: The restore epoch, validated by
            :func:`~engrava.infrastructure.sqlite.core.restore_epoch.interpret_restore_epoch`.
        fingerprint: The lossless fingerprint of the stored epoch value, to be
            bound into a guarded write that must prove the epoch did not move.

    """

    row: aiosqlite.Row
    epoch: int
    fingerprint: str


class _VersionedRow(NamedTuple):
    """An edge or action row read together with the restore epoch, from one snapshot.

    The counterpart of :class:`_VersionedThoughtRow` for the two other
    entities that carry a ``revision``.

    Attributes:
        row: The ``edge`` or ``action`` row (the epoch columns ride along under
            private names, which every row mapper ignores).
        epoch: The restore epoch, validated by
            :func:`~engrava.infrastructure.sqlite.core.restore_epoch.interpret_restore_epoch`.
        fingerprint: The lossless fingerprint of the stored epoch value, to be
            bound into a guarded write that must prove the epoch did not move.

    """

    row: aiosqlite.Row
    epoch: int
    fingerprint: str


#: Outcome value contributed by a CONFIRMED action, keyed by its verification
#: status. A CONFIRMED action that verification later contradicts (FAILED)
#: scores ``0.0``; a fully-verified success scores ``1.0``; every intermediate
#: or not-yet-verified state is neutral (``0.5``) — succeeded-but-unverified is
#: deliberately not rewarded as a full success. These numbers are the documented
#: mapping; they live here as a single named table so they stay tunable and
#: directly testable.
_CONFIRMED_VERIFICATION_OUTCOME: dict[VerificationStatus, float] = {
    VerificationStatus.CONFIRMED: 1.0,
    VerificationStatus.PARTIAL: 0.5,
    VerificationStatus.PENDING: 0.5,
    VerificationStatus.UNVERIFIABLE: 0.5,
    VerificationStatus.FAILED: 0.0,
}


def _action_outcome_value(action: ActionRecord) -> float | None:
    """Return the outcome value of a single action, or ``None`` when undecided.

    The value is defined only for a **terminal** action; a non-terminal
    status (PLANNED, EXECUTING, BLOCKED) returns ``None`` and is excluded
    from the aggregate.

    For a terminal action:

    * ``FAILED`` scores ``0.0`` regardless of verification.
    * ``CONFIRMED`` is adjusted by verification via
      :data:`_CONFIRMED_VERIFICATION_OUTCOME` — ``CONFIRMED`` verification
      scores ``1.0``, ``FAILED`` verification (a contradiction) scores
      ``0.0``, and every other verification state is a neutral ``0.5``.

    Args:
        action: The action to score.

    Returns:
        A float in ``[0.0, 1.0]`` for a terminal action, or ``None`` when
        the action is non-terminal.

    """
    if action.status not in _TERMINAL_ACTION_STATUSES:
        return None
    if action.status is ActionStatus.FAILED:
        return 0.0
    # CONFIRMED status — adjusted by verification.
    return _CONFIRMED_VERIFICATION_OUTCOME[action.verification_status]


def _aggregate_action_outcome(actions: list[ActionRecord]) -> float | None:
    """Return the mean outcome value over the terminal actions, or ``None``.

    The aggregate is the arithmetic mean of :func:`_action_outcome_value`
    over the actions whose status is terminal. A thought with no terminal
    actions has no defined outcome and yields ``None`` (an all-non-terminal
    or empty action set).

    Args:
        actions: All actions linked to one thought.

    Returns:
        The mean terminal outcome value in ``[0.0, 1.0]``, or ``None`` when
        there are no terminal actions.

    """
    values = [v for v in (_action_outcome_value(a) for a in actions) if v is not None]
    if not values:
        return None
    return sum(values) / len(values)


def _build_embed_input(essence: str, content: str) -> str:
    r"""Build the text payload to embed for a thought, avoiding duplication.

    A common client (and benchmark) convention is to derive ``essence`` from
    the opening of ``content`` (e.g. ``essence = content[:200]``). Naively
    embedding ``f"{essence}\\n{content}"`` then encodes the turn's opening
    twice, letting it dominate the vector and dilute the discriminative tail.

    The rule is deliberately conservative: when the stripped ``essence`` is a
    leading *prefix* of the stripped ``content`` it carries no new information,
    so ``content`` is embedded alone. In every other case — including partial
    overlaps that are not a clean prefix — the joined ``essence`` + ``content``
    form is preserved, because a distinct essence is signal worth encoding.

    Args:
        essence: The thought's short summary / essence field.
        content: The thought's full body text.

    Returns:
        ``content`` alone when ``essence`` is a prefix of it; otherwise the
        newline-joined ``f"{essence}\\n{content}"`` payload.

    """
    if content.strip().startswith(essence.strip()):
        return content
    return f"{essence}\n{content}"


#: ``_metadata`` key recording the fingerprint of the ``document_prefix`` the
#: corpus was embedded with. Present only when a non-empty document prefix is
#: active -- an unprefixed corpus (the default) never writes it, so such a
#: corpus's ``_metadata`` carries no extra key and an unprefixed store never
#: false-trips the lock.
_METADATA_DOCUMENT_PREFIX_FINGERPRINT = "embedding_document_prefix_fingerprint"

#: ``_metadata`` key recording the literal ``query_prefix`` the corpus was
#: built to pair with. Present only when a non-empty query prefix is active.
#: A divergent active query prefix raises a loud search-time mismatch; the
#: stored document vectors are unaffected, so this never forces a re-embed.
_METADATA_QUERY_PREFIX = "embedding_query_prefix"


def _role_prefixes(provider: object) -> tuple[str, str]:
    """Return the ``(query_prefix, document_prefix)`` a provider declares.

    The role capability is treated as **all-or-nothing**: only a provider
    that satisfies the full :class:`RoleAwareEmbeddingProvider` capability
    (both prefixes *and* every role method) declares prefixes. A provider
    without it — a user callback, a third-party class, the symmetric OpenAI
    provider, or one that implements the capability only partially — reports
    empty prefixes. Detecting the
    prefixes and dispatching the role methods (see :func:`_embed_document` /
    :func:`_embed_query`) therefore key off the *same* capability check, so a
    partial provider can never be prefixed on one path yet recorded as
    unprefixed in ``_metadata``.

    Args:
        provider: The embedding provider to inspect.

    Returns:
        The ``(query_prefix, document_prefix)`` pair, each ``""`` when the
        provider does not fully declare the role-aware capability.

    """
    if isinstance(provider, RoleAwareEmbeddingProvider):
        return provider.query_prefix, provider.document_prefix
    return "", ""


def _document_prefix_fingerprint(document_prefix: str) -> str | None:
    """Return a deterministic fingerprint of a non-empty document prefix.

    An empty prefix maps to ``None`` (no stored key), so the lock records
    nothing extra and an unprefixed store is untouched.
    A non-empty prefix hashes to a stable hex digest that changes whenever
    the prefix changes, which is exactly when every stored vector would
    change and the corpus needs re-embedding.

    Args:
        document_prefix: The active document-role prefix.

    Returns:
        A hex SHA-256 digest of the prefix, or ``None`` when the prefix is
        empty.

    """
    if not document_prefix:
        return None
    return hashlib.sha256(document_prefix.encode("utf-8")).hexdigest()


async def _embed_document(provider: object, text: str) -> list[float]:
    """Embed a document, using the role-aware path when the provider has it.

    Dispatches by the full :class:`RoleAwareEmbeddingProvider` capability: a
    provider that satisfies it encodes ``text`` with its document-role
    prefix; any other provider (including one that implements the capability
    only partially) falls back to plain ``embed`` with ``text`` unchanged.
    Using the whole-capability check keeps dispatch consistent with
    :func:`_role_prefixes`, so a provider can never be prefixed here yet
    reported as unprefixed to the model lock.

    Args:
        provider: The embedding provider.
        text: The document text to embed.

    Returns:
        The embedding vector.

    """
    if isinstance(provider, RoleAwareEmbeddingProvider):
        return await provider.embed_document(text)
    return await provider.embed(text)  # type: ignore[attr-defined,no-any-return]  # the non-role-aware branch: an untyped provider protocol


async def _embed_documents_batch(provider: object, texts: list[str]) -> list[list[float]]:
    """Embed several documents in one provider call, role-aware when available.

    The batch analogue of :func:`_embed_document`: a provider satisfying the
    full :class:`RoleAwareEmbeddingProvider` capability encodes every text with
    its document-role prefix via ``embed_document_batch``; any other provider
    (including one that implements the capability only partially) falls back to
    plain ``embed_batch``. Dispatch keys off the same whole-capability check as
    :func:`_embed_document`, so the single-item and batch paths can never
    disagree about whether a provider is prefixed.

    The number of vectors returned is compared with the number of texts once,
    here, before any caller pairs vectors with rows.

    Args:
        provider: The embedding provider.
        texts: The document texts to embed, in order.

    Returns:
        One embedding vector per input text, in the same order.

    Raises:
        EmbeddingProviderContractError: When the provider returns a number of
            vectors different from ``len(texts)``.

    """
    if isinstance(provider, RoleAwareEmbeddingProvider):
        member = "embed_document_batch"
        vectors = await provider.embed_document_batch(texts)
    else:
        member = "embed_batch"
        vectors = await provider.embed_batch(texts)  # type: ignore[attr-defined]  # the non-role-aware branch: an untyped provider protocol
    if len(vectors) != len(texts):
        raise EmbeddingProviderContractError(
            provider_class=type(provider).__name__,
            member=member,
            expected_count=len(texts),
            returned_count=len(vectors),
        )
    return vectors


# Sentinel for :func:`_provider_dimension`'s absence check. ``None`` will not do:
# a provider may legitimately hold ``dimension = None`` in its class dictionary.
_MEMBER_ABSENT: Final = object()


def _provider_dimension(provider: EmbeddingProviderProtocol) -> int:
    """Read a provider's ``dimension``, or say which member it is missing.

    ``dimension`` is a required member of
    :class:`~engrava.domain.protocols.embedding_provider.EmbeddingProviderProtocol`,
    but the protocol is structural and nothing enforces it at construction: a
    provider holding the value privately (``self._dimension``) with no public
    property is accepted and then fails when the core reads it — on the search
    path, from library internals, as a bare ``AttributeError``. Translate that
    into the typed error: a catchable engrava type, structured fields, and a
    message that says the attribute is a required protocol member and what to
    add.

    A conformant provider is read **exactly once** — the member is
    accessed in the ``try`` and everything else lives in the ``except``.
    ``hasattr(provider, ...)`` would be the shorter spelling and is deliberately
    not used: it evaluates the property to answer, so the read would happen twice
    and a provider whose ``dimension`` is stateful, expensive, or single-use
    would behave differently.

    Only a *missing* member is translated. A provider that declares ``dimension``
    and whose own property raises ``AttributeError`` has not violated the
    protocol — it has failed at something else, possibly transiently — so its
    exception propagates unchanged rather than being relabelled as a contract
    error and handed remediation advice that does not apply. The two are told
    apart with :func:`inspect.getattr_static`, which resolves the attribute
    through the class dictionaries without invoking any descriptor, so the
    already-failed property is not entered a second time.

    Args:
        provider: The store's configured embedding provider.

    Returns:
        The provider's declared embedding dimension.

    Raises:
        EmbeddingProviderContractError: When the provider exposes no public
            ``dimension``.
        AttributeError: Unchanged, when the provider declares ``dimension`` and
            its own property raised.

    """
    try:
        return provider.dimension
    except AttributeError as exc:
        if inspect.getattr_static(provider, "dimension", _MEMBER_ABSENT) is not _MEMBER_ABSENT:
            raise
        raise EmbeddingProviderContractError(
            provider_class=type(provider).__name__,
            member="dimension",
        ) from exc


def _provider_dimension_if_declared(provider: EmbeddingProviderProtocol) -> int | None:
    """Read a provider's ``dimension``, or ``None`` when it declares none.

    A provider declares none in two cases: it has no public ``dimension`` member
    at all (the protocol breach :func:`_provider_dimension` reports), or it has
    not learned its dimension yet and says so with
    :class:`~engrava.domain.exceptions.EmbeddingDimensionUnknownError`. Anything
    else raised while reading it is a failure of the provider and propagates
    unchanged, including an :class:`EmbeddingProviderContractError` raised from
    inside a ``dimension`` property that does exist. The two are told apart
    without reading the property a second time, with the same
    :func:`inspect.getattr_static` check :func:`_provider_dimension` uses.

    Args:
        provider: The store's embedding provider.

    Returns:
        The provider's declared dimension, or ``None``.

    Raises:
        EmbeddingProviderContractError: Unchanged, when the provider has a
            ``dimension`` property and that property raised it.

    """
    try:
        return _provider_dimension(provider)
    except EmbeddingDimensionUnknownError:
        return None
    except EmbeddingProviderContractError:
        if inspect.getattr_static(provider, "dimension", _MEMBER_ABSENT) is _MEMBER_ABSENT:
            return None
        raise


#: Default hard cap on the number of *distinct* thought ids the in-process
#: access buffer holds before it evicts. The buffer is deliberately small — it
#: only bridges reads to the next consolidation-cycle flush, and the counts are
#: regenerable telemetry — so a modest cap bounds memory without losing
#: material signal (a genuinely hot thought is re-accessed and re-buffered after
#: an eviction). Deterministic FIFO eviction keeps behaviour reproducible.
_ACCESS_BUFFER_DEFAULT_CAP = 10_000

#: Minimum seconds between two eviction WARNINGs of one buffer. Evictions inside
#: the window are counted and reported by the next WARNING after it.
_ACCESS_EVICTION_WARNING_INTERVAL_SECONDS = 60.0

#: Seconds a background flush that deferred to a caller's open transaction waits
#: before another one may be scheduled.
_ACCESS_FLUSH_DEFER_SECONDS = 1.0


def _monotonic_now() -> float:
    """Return the monotonic clock reading the access buffer rate-limits against.

    A module-level seam so a test can move the clock without sleeping.

    Returns:
        Seconds on :func:`time.monotonic`.

    """
    return time.monotonic()


class _AccessBuffer:
    """Bounded, instance-scoped buffer of pending thought-access deltas.

    Retrieval paths append an access event here instead of issuing a
    per-result ``UPDATE`` on the hot read path (which would turn a read into a
    write). The buffer coalesces repeated accesses of the same thought into a
    single ``(count_delta, last_seen_ts)`` entry and is drained by a single
    batched ``UPDATE`` at the consolidation-cycle boundary (and on an explicit
    flush or store close; the store also schedules a background flush once the
    buffer is three quarters full).

    **Bounded with deterministic eviction.** At most ``cap`` distinct thought
    ids are held. When a *new* id would exceed the cap, the oldest-inserted id
    is evicted (FIFO). The first eviction since open logs one WARNING; later
    evictions inside the next 60 seconds are only counted, and the first one
    after that window logs one WARNING carrying the number evicted since the
    previous WARNING and the total since open. Coalescing an access into an id
    already in the buffer never triggers eviction.

    **No lock, and none needed.** Every mutation of the buffer happens inside a
    synchronous method with no ``await`` in it, so no other task can interleave
    part-way through one. Concurrent tasks on the same store record accesses
    safely; the buffer does not rely on a single writer.

    Access counts are high-volume regenerable telemetry: they are **not**
    journaled, and a crash before a flush simply undercounts — the signal
    self-heals as access continues.

    Args:
        cap: Maximum number of distinct thought ids retained before eviction.

    """

    def __init__(self, cap: int = _ACCESS_BUFFER_DEFAULT_CAP) -> None:
        self._cap = max(1, cap)
        # Insertion-ordered so eviction is a deterministic FIFO pop.
        self._pending: dict[str, tuple[int, str]] = {}
        self._evicted_total = 0
        # Evictions the last WARNING has not reported, and when it was logged.
        self._evicted_unreported = 0
        self._last_warning_at: float | None = None

    def __len__(self) -> int:
        return len(self._pending)

    def at_high_water(self) -> bool:
        """Report whether the buffer holds at least three quarters of its cap.

        Returns:
            ``True`` when a background flush is due.

        """
        return len(self._pending) * 4 >= self._cap * 3

    def record(self, thought_id: str, *, now: str) -> None:
        """Buffer one access to ``thought_id`` seen at ``now``.

        Coalesces into an existing entry (incrementing its delta and keeping the
        later of the two timestamps) or inserts a new entry, evicting the
        oldest-inserted id first when the cap would be exceeded.

        Args:
            thought_id: The retrieved thought's id.
            now: ISO-8601 timestamp of this access.

        """
        existing = self._pending.get(thought_id)
        if existing is not None:
            self._pending[thought_id] = (existing[0] + 1, max(existing[1], now))
            return
        if len(self._pending) >= self._cap:
            evicted_id, _ = next(iter(self._pending.items()))
            del self._pending[evicted_id]
            self._evicted_total += 1
            self._evicted_unreported += 1
            clock = _monotonic_now()
            if (
                self._last_warning_at is None
                or clock - self._last_warning_at >= _ACCESS_EVICTION_WARNING_INTERVAL_SECONDS
            ):
                logger.warning(
                    "access buffer full (cap=%d); evicted pending access for %d thought(s) "
                    "since the last warning (%d evicted since open), the latest is %s - "
                    "access counts are best-effort telemetry",
                    self._cap,
                    self._evicted_unreported,
                    self._evicted_total,
                    evicted_id,
                )
                self._last_warning_at = clock
                self._evicted_unreported = 0
        self._pending[thought_id] = (1, now)

    def drain(self) -> list[tuple[str, int, str]]:
        """Empty the buffer, returning ``(thought_id, count_delta, last_seen)``.

        Returns:
            The pending deltas as a list; the buffer is cleared. An empty list
            when nothing was buffered.

        """
        drained = [(tid, delta, ts) for tid, (delta, ts) in self._pending.items()]
        self._pending.clear()
        return drained

    def snapshot(self) -> dict[str, tuple[int, str]]:
        """Copy the pending deltas without draining them.

        Returns:
            A new mapping of ``thought_id`` to ``(count_delta, last_seen)``. The
            buffer is left as it was, so a caller can read what a flush would
            apply without applying it.

        """
        return dict(self._pending)


def _validate_provider_cycle(value: object) -> int:
    """Validate a value pulled from a ``CycleProvider`` at the trust boundary.

    A ``runtime_checkable`` protocol verifies only that a provider *has* a
    ``current_cycle`` method — never that the value it returns is a usable
    cognitive cycle. So the store validates the pulled value here, at the
    resolution boundary: it must be a real ``int`` (``bool`` is rejected even
    though it subclasses ``int``) and non-negative (matching the
    ``created_cycle`` / ``updated_cycle`` ``ge=0`` invariant).

    Args:
        value: The raw value returned by ``cycle_provider.current_cycle()``.

    Returns:
        The validated cycle as an ``int``.

    Raises:
        CycleProviderError: When ``value`` is not an ``int`` (including a
            ``bool``) or is negative.

    """
    # ``type(value) is int`` — deliberately not ``isinstance`` — so a ``bool``
    # (a subclass of ``int``) is rejected rather than silently coerced.
    if type(value) is not int:
        msg = f"expected int, got {type(value).__name__}"
        raise CycleProviderError(msg)
    if value < 0:
        msg = f"expected a non-negative cycle, got {value}"
        raise CycleProviderError(msg)
    return value


#: Bound on how long a task waits to acquire an in-process write lock before
#: :class:`~engrava.domain.exceptions.WriteLockTimeoutError` is raised (see
#: :class:`_TaskReentrantLock`). **Not** a claim that nothing under the lock
#: does network I/O — ``bulk_store``'s batch embedding call runs inside
#: :meth:`SqliteEngravaCore.suspend_auto_commit`, which holds this lock for
#: its whole duration, and that call reaches a real embedding provider over
#: the network. A legitimate hold can genuinely take minutes, so this bound
#: is a backstop that converts an *unrecoverable* deadlock (a task spawned
#: and awaited from inside another task's own window — see the class
#: docstring) into an attributable, catchable error — not a policy against
#: slow legitimate work, though it **can** still misfire on one if this
#: value is too small for your own provider or batch sizes, which is exactly
#: why it is a per-instance parameter rather than a hardcoded constant.
#:
#: A configured provider may have its own timeout and retry budget, which the
#: lock cannot see, and a large batch can legitimately take long to process.
#: Tune it via
#: ``SqliteEngravaCore(..., write_lock_acquire_timeout_seconds=...)`` for a
#: slower configured provider or a larger batch ceiling than this covers.
_WRITE_LOCK_ACQUIRE_TIMEOUT_SECONDS = 600.0

#: How long :meth:`SqliteEngravaCore.close` waits for the aiosqlite worker
#: thread to answer the physical close before giving up on it. Without a
#: bound, a worker that never answers -- busy with something
#: legitimately slow, or genuinely wedged inside a call nothing can
#: interrupt -- leaves ``close()`` queued behind it forever. See ``close``'s own
#: docstring for what happens once this bound expires.
#:
#: **Not a per-call budget.** ``close()`` applies this same value,
#: independently, to the access-buffer flush it runs before the physical
#: close, and again to the cancelled flush's wait for its queued statement --
#: so one call can wait up to *three times* this figure (90s at the default)
#: when the worker never answers at all, and up to *four times* (120s) for a
#: store that owns its embedding provider, whose close is awaited for one more
#: bound, not this figure as a ceiling on the whole call. See
#: :meth:`SqliteEngravaCore.close` for why the flush needs
#: its own bound rather than sharing one with the close. The same value also
#: bounds each write unit's recovery from a cancellation or a failure (see
#: :meth:`SqliteEngravaCore._new_recovery`).
#:
#: Derived from a number already in this file, not an unrelated one:
#: :meth:`SqliteEngravaCore.from_config` sets ``PRAGMA busy_timeout=5000`` on
#: every connection it opens — five seconds is already this product's own
#: line between "the database is legitimately busy" and "something is
#: wrong", at the level SQLite itself can see. ``close()`` is waiting on the
#: same worker thread from one layer above that PRAGMA, so its bound uses a
#: small integer multiple of that figure for headroom (the close's own WAL
#: bookkeeping, plus whatever the worker was already doing when the stop
#: request was queued behind it) rather than inventing an unrelated number:
#: **30 seconds, six times the busy-timeout floor.**
#:
#: This is deliberately much shorter than
#: :data:`_WRITE_LOCK_ACQUIRE_TIMEOUT_SECONDS` (600s) — that bound covers a
#: *different* task waiting through a legitimate, network-bound embedding
#: round trip that never touches the worker thread at all (the wait happens
#: on the Python/asyncio side, while the connection itself is idle). This
#: bound covers a caller waiting on the worker thread itself. That caller is
#: plausibly a short-lived command-line invocation through
#: the ``--config`` tier (``SqliteEngravaCore.from_config``): the CLI's
#: other, bare-connection tier calls
#: ``aiosqlite.Connection.close()`` directly and does not go through this
#: method at all, so it does not inherit this bound regardless of the
#: default chosen here.
#: Tune it via ``SqliteEngravaCore(..., close_timeout_seconds=...)`` /
#: ``from_config(..., close_timeout_seconds=...)`` for a deployment whose
#: legitimate closes run slower than this covers.
_CLOSE_TIMEOUT_SECONDS: Final = 30.0


class _TaskReentrantLock:
    """An ``asyncio``-compatible lock that the *same task* may re-acquire freely.

    A plain :class:`asyncio.Lock` is not reentrant: a task that calls
    ``acquire`` twice — e.g. a write issued from inside its own
    :meth:`SqliteEngravaCore.suspend_auto_commit` window — blocks on itself and
    hangs forever. This wrapper tracks the *owning task* and a nesting depth so
    the owning task's own nested acquisitions are free, while every other task
    blocks on the underlying lock. Getting this wrong
    turns a silent data loss into a hang, which is not an improvement — so the
    identity check is on the task object itself (``asyncio.current_task()``),
    never on anything the caller could pass or forge.

    Deliberately task-scoped, not store-scoped: two genuinely concurrent tasks
    still serialise against each other (the second call to ``acquire`` blocks
    until the first task's matching, outermost ``release``), which is exactly
    what makes a read-modify-write critical section atomic across tasks. This
    mirrors the shape of :attr:`SqliteEngravaCore._dedup_lock` (:class:`_DedupLock`,
    itself wrapping an ``asyncio.Lock`` to guard one instance-wide critical
    section — see that class for why a *same-task* second acquisition raises
    there instead of blocking, unlike this lock's free same-task recursion)
    plus the
    task-local ``ContextVar``s already in this file
    (:attr:`SqliteEngravaCore._suppress_access_tracking`), with no bespoke
    primitive: an ``asyncio.Lock`` for the store-wide serialisation, task
    identity for the reentrancy.

    **Re-entrancy is keyed on the task, and a task boundary is a hard edge.**
    A task spawned from inside a :meth:`SqliteEngravaCore.suspend_auto_commit`
    window — via ``asyncio.create_task``, ``gather``, ``wait_for``, or one
    spawned inside an ``on_store`` hook or embedding provider callback — is a
    *different* task, however it was created. If the window's own task then
    awaits that spawned task (directly, or transitively) before its window
    closes, the spawned task can never get the lock the window's task is
    holding, and the window's task can never release it while still awaiting
    the spawned task: an unrecoverable deadlock this store cannot resolve.
    This is already out of the documented contract — every guarded write on a
    given store instance while a ``suspend_auto_commit`` window is open must
    come from the one task that opened it — so ``acquire`` bounds a
    *different* task's wait at :data:`_WRITE_LOCK_ACQUIRE_TIMEOUT_SECONDS` and
    raises :class:`~engrava.domain.exceptions.WriteLockTimeoutError` past it,
    trading a silent, unattributable hang for a typed, catchable failure that
    also ends the deadlock (the spawned task's failure lets whatever awaited
    it unwind, freeing the window's task to finish and release the lock).

    **That bound is not "ordinary contention never gets close to it" —
    ``bulk_store``'s batch embedding call runs inside its own
    ``suspend_auto_commit`` window, holding this lock for the whole,
    genuinely network-bound embedding round trip**, which can legitimately
    take minutes for a large batch. The bound has to clear that legitimate
    case with real margin, not merely clear "ordinary" contention — see
    :data:`_WRITE_LOCK_ACQUIRE_TIMEOUT_SECONDS` for how its default is
    derived and why a caller with a slower provider or larger batches should
    raise it via ``SqliteEngravaCore(...,
    write_lock_acquire_timeout_seconds=...)`` rather than accept a false
    timeout on correct usage.
    """

    def __init__(
        self, *, acquire_timeout_seconds: float = _WRITE_LOCK_ACQUIRE_TIMEOUT_SECONDS
    ) -> None:
        self._lock = asyncio.Lock()
        self._owner: asyncio.Task[object] | None = None
        self._depth = 0
        self._acquire_timeout_seconds = acquire_timeout_seconds

    async def acquire(self) -> None:
        """Acquire the lock, or recurse for free if this task already holds it.

        Raises:
            WriteLockTimeoutError: When a *different* task cannot acquire the
                lock within :attr:`_acquire_timeout_seconds` — see the class
                docstring for why this bound exists and what tripping it means.

        """
        current = asyncio.current_task()
        if current is not None and current is self._owner:
            self._depth += 1
            return
        try:
            await asyncio.wait_for(self._lock.acquire(), timeout=self._acquire_timeout_seconds)
        except TimeoutError:
            raise WriteLockTimeoutError(timeout_seconds=self._acquire_timeout_seconds) from None
        self._owner = current
        self._depth = 1

    def release(self) -> None:
        """Release one level of nesting; only the outermost release unblocks others.

        Raises:
            RuntimeError: When called by a task that is not the current holder
                (including a task that never acquired it).

        """
        if self._depth <= 0 or asyncio.current_task() is not self._owner:
            msg = "_TaskReentrantLock.release() called by a task that does not hold it"
            raise RuntimeError(msg)
        self._depth -= 1
        if self._depth == 0:
            self._owner = None
            self._lock.release()

    async def __aenter__(self) -> None:
        """Support ``async with self._write_lock:``, matching ``asyncio.Lock``."""
        await self.acquire()

    async def __aexit__(self, *exc_info: object) -> None:
        """Release on block exit, including on exception."""
        self.release()


class _DedupLock:
    """A dedup-window lock that raises on same-task re-entry instead of hanging.

    ``_dedup_lock`` guards the dedup probe-and-insert window
    (``create_thought(deduplicate=True)``, ``get_or_create``,
    ``upsert_by_hash``) and, unlike :class:`_TaskReentrantLock`, has no
    legitimate reentrant use: nothing this store does needs the *same* task
    to hold it twice. A second acquisition by the same task is always a bug
    — the concrete shape is ``upsert_by_hash``'s hit branch, when it updates
    the row, calling the overridable ``update_thought`` while still holding
    this lock (see ``docs/extension-hooks.md`` §1B.3); an ``update_thought``
    override that calls back into ``create_thought(deduplicate=True)`` /
    ``get_or_create`` / ``upsert_by_hash`` / ``bulk_store(deduplicate=True)``
    on that same task tries to acquire this lock again while its own outer acquisition
    has not yet released it.

    A plain :class:`asyncio.Lock` blocks that second acquisition on itself
    forever, with nothing in any log to point at why — exactly the silent,
    unattributable hang ``docs/concurrency.md`` ("A deadlock this store
    cannot resolve raises, it does not hang") forbids for the write lock's
    own different-task case. This wrapper extends that same policy here:
    whether the current task already owns the lock is known synchronously,
    with no race to bound, so the second acquisition raises
    :class:`~engrava.domain.exceptions.DedupLockReentryError` immediately
    instead of awaiting the underlying lock at all.

    A *different* task still waits on the underlying :class:`asyncio.Lock`
    exactly as it would with no wrapper at all — only a same-task second
    acquisition changes behaviour.
    """

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._owner: asyncio.Task[object] | None = None

    async def acquire(self) -> None:
        """Acquire the lock, or raise if this task already holds it.

        Raises:
            DedupLockReentryError: When the current task already holds this
                lock — waiting for the underlying :class:`asyncio.Lock` would
                block on itself forever, since only this same task's own
                matching :meth:`release` can ever free it.

        """
        current = asyncio.current_task()
        if current is not None and current is self._owner:
            raise DedupLockReentryError
        await self._lock.acquire()
        self._owner = current

    def release(self) -> None:
        """Release the lock so a waiting task (or a later call) can acquire it."""
        self._owner = None
        self._lock.release()

    async def __aenter__(self) -> None:
        """Support ``async with self._dedup_lock:``, matching ``asyncio.Lock``."""
        await self.acquire()

    async def __aexit__(self, *exc_info: object) -> None:
        """Release on block exit, including on exception."""
        self.release()


#: How many thought ids ``bulk_store`` looks up for leftover vector rows in one
#: statement. A leftover is an ``embedding`` row, and the ``vec0`` vector that
#: shares its rowid, which still names a thought id the store has just inserted
#: afresh. Kept below SQLite's smallest default bound-parameter limit (999), so
#: one lookup is always one statement.
_RESIDUE_LOOKUP_CHUNK: Final = 500

#: REFLECTION ids per query of :meth:`SqliteEngravaCore._refuse_damaged_scope_documents`: each
#: id is bound twice, and SQLite before 3.32 allows 999 bound values.
_SCOPE_CHECK_CHUNK: Final = 400


class SqliteEngravaCore:
    """Core SQLite persistence backend for thought-graph CRUD.

    Uses manual SQL with parameterized queries — no ORM.

    Supports transaction-aware commit control: when ``_skip_auto_commit``
    is ``True`` (set via :meth:`suspend_auto_commit`), individual methods
    skip ``db.commit()`` so the caller manages the commit boundary.

    Subclasses can override ``_row_to_thought`` to produce extended model
    types (template method pattern), and ``prepare_thought_for_insert`` to
    validate or enrich a candidate thought before the decisive probe for a
    duplicate, or — when ``deduplicate=False`` skips that probe — before the
    unconditional write instead; that choice hinges on ``deduplicate``, not on
    which entry point was called, since ``create_thought``, ``bulk_store``,
    and ``remember`` each default to ``deduplicate=False`` — the pre-insert
    seam that ``create_thought``, ``get_or_create``, ``upsert_by_hash``,
    ``bulk_store`` and ``remember`` call, when it runs at all (two of those
    skip it entirely on a stable hit); see that method's docstring for its
    exact invocation-count and locking contract per entry point.

    Args:
        db: An open aiosqlite connection (WAL mode, FK enabled). It must not be
            used by another task while a store call is in flight, because the
            store commits and rolls back on that connection; give each
            concurrent task its own store, or share one store.
        hooks: Optional extension hooks; defaults to ``DefaultEngravaHooks``.
        embedding_provider: Optional async embedding provider for auto-embed.
            It stays the caller's: :meth:`close` never closes a provider passed
            here, so the caller closes it (``await provider.aclose()`` on the
            remote providers) when it is done with it.
        auto_embed: Whether to auto-embed on ``create_thought``, and on
            ``update_thought`` when ``essence`` or ``content`` changes.
            Governs writes only: with a provider configured and ``auto_embed``
            off, a non-blank search query is still sent to the provider whenever
            the vector weight is above 0 and no query vector is supplied.
        require_embedding: When ``False`` (default), an auto-embed provider
            failure logs a ``WARNING`` naming the thought and re-raises the
            provider's own exception. When
            ``True``, that failure is normalised into a typed
            :class:`~engrava.domain.exceptions.EmbeddingGenerationError` — the
            opt-in fail-fast. This flag decides the exception *type*, not
            whether the call that raised it already committed its own row.
            When a single-item call (``create_thought``/``update_thought``)
            owns its own transaction, that row is already durable by the
            time auto-embed runs regardless of this flag, and a standalone
            :meth:`bulk_store` rolls its whole batch back regardless of this
            flag too (see that exception's docstring for the full per-path
            outcome, including the nested case, where nothing is durable
            yet on either flag setting until the caller's own outermost
            window exits). But the exception type this flag picks *can*
            affect durability when the failure happens nested inside a
            caller's own ``suspend_auto_commit()`` window — only when the
            caller's own exception handling distinguishes the two types: an
            ``except EmbeddingGenerationError`` clause around the failing
            call catches the strict-mode error and lets that outer window
            exit cleanly (so it commits), while the same clause does not
            catch the untyped provider exception this flag raises by
            default, which escapes the window and rolls it back — same
            provider failure, same caller code, opposite durable outcome. A
            caller whose ``except`` clause instead catches both types (a
            bare ``except Exception``) or neither sees the same outcome
            regardless of this flag; only type-discriminating handling makes
            the flag's choice of exception type observable in durability. No
            effect unless ``auto_embed`` is on.
        search_config: Optional default hybrid-search weights from config.
        journal_enabled: Whether to record mutations in the hash-chain
            journal.  Defaults to ``False``.
        ttl_strategy: Cleanup strategy for expired thoughts.
            ``"archive"`` (default) or ``"delete"``.
        ttl_check_every_n: Auto-cleanup cadence.  ``0`` disables.
        ttl_default_seconds: Default TTL for new thoughts.  ``None``
            means thoughts do not expire unless explicitly set.
        manifests: Extension manifests whose ``schema_migrations`` will be
            applied after core schema bootstrap.  Pass an empty
            sequence (default) to skip extension migrations entirely.
        cycle_provider: Optional, **runtime-only** opt-in cognitive-cycle
            source (a live
            :class:`~engrava.domain.protocols.cycle_provider.CycleProvider`
            object, never serialized config). When configured, the read /
            eligibility paths (``search_hybrid`` / ``recall`` recency,
            ``consolidate``, ``run_hygiene``) pull ``current_cycle`` from it
            **only** when the caller did not pass one explicitly — an explicit
            ``current_cycle`` (including ``0``) always wins. ``None`` (default):
            no cycle is pulled and
            recency / age-gating stay off unless a cycle is passed per call. The
            provider is **read-time only** — it never stamps ``created_cycle`` /
            ``updated_cycle`` on writes.
        write_lock_acquire_timeout_seconds: How long a *different* task may
            wait to acquire this instance's in-process write lock before
            :class:`~engrava.domain.exceptions.WriteLockTimeoutError` is
            raised. A backstop that converts an unrecoverable deadlock (a
            task spawned and awaited from inside another task's own
            ``suspend_auto_commit`` window — see
            :class:`_TaskReentrantLock`) into an attributable, catchable
            error — not a policy against ordinary contention or slow
            legitimate work, though it **can** still fire on a legitimate
            hold longer than this value, which is exactly why it is
            configurable rather than fixed. The default covers
            ``bulk_store``'s batch-embedding call through the shipped
            default provider with margin (see
            :data:`_WRITE_LOCK_ACQUIRE_TIMEOUT_SECONDS` for the derivation).
            Raise this if your embedding provider's own worst-case latency
            for the batches you actually send is close to or above the
            default; lower it only for a deployment that never runs
            ``bulk_store`` with network-bound embedding under load, since a
            legitimate hold longer than this value fails loudly instead
            of completing.
        close_timeout_seconds: How long :meth:`close` waits for the aiosqlite
            worker thread to answer the physical close before giving up on
            it and quarantining the store — see :meth:`close` and
            :data:`_CLOSE_TIMEOUT_SECONDS` for what expiry does and how the
            default is derived. Raise this for a deployment whose legitimate
            closes (a large WAL checkpoint, a busy worker finishing real
            work) routinely run slower than the default covers; lower it to
            get control back sooner when the worker is wedged and will
            never answer. The same shorter bound is all a merely-slow close
            gets to prove itself in, though:
            :meth:`_finish_close_wait` cannot tell a slow worker from a wedged
            one, so a lower value also raises the odds of quarantining a store
            whose close was healthy and would have finished. The close itself
            runs to completion either way — the bound stops this call's
            observation of it, never the close. The same value bounds each
            write unit's recovery from a cancellation or a failure: how long
            the unit waits for its queued statements before it quarantines
            the store (see :meth:`_new_recovery`).

    """

    #: Whether every write path of this class keeps the sqlite-vec index current:
    #: a change to an ``embedding`` row is mirrored into ``embedding_vec`` in the
    #: same unit, and a thought delete mirrors every ``embedding`` row the thought
    #: owned. Only a class that does declares it, and a subclass inherits the
    #: declaration. The vector backend counts the changes it mirrors, rebuilds a
    #: stale index and lets a read-only open bind sqlite-vec only for such a
    #: class; any other class that opens a database with the counters in it
    #: leaves the backend untracked.
    _KEEPS_VECTOR_INDEX_CURRENT: ClassVar[bool] = True

    #: Pause, in seconds, before the second attempt of a ``revision``-guarded
    #: ``UPDATE`` that failed busy, doubling per attempt up to
    #: :attr:`_GUARDED_RETRY_MAX_SECONDS` and never past the time left in the
    #: connection's busy timeout (see :meth:`_execute_revision_guarded_write`).
    _GUARDED_RETRY_BASE_SECONDS: ClassVar[float] = 0.002

    #: Longest pause between two attempts of a ``revision``-guarded ``UPDATE``.
    _GUARDED_RETRY_MAX_SECONDS: ClassVar[float] = 0.05

    class _DerivedRowOutcome(enum.Enum):
        """What one derived child's row insert came to.

        ``VETOED`` is a child a ``BEFORE INSERT`` trigger on ``thought`` skipped:
        nothing of it was stored and it is in no tally.

        Attributes:
            INSERTED: A new row was stored.
            REUSED: The content-addressed identity already existed (conflict-as-reuse).
            VETOED: A trigger skipped the insert and the unit unwound.

        """

        INSERTED = "inserted"
        REUSED = "reused"
        VETOED = "vetoed"

    class _SavepointDisposition:
        """What became of a savepoint unit's write, for a caller that must clean up after it.

        Filled in by :meth:`_write_readback_savepoint`. ``released`` is ``True`` once the
        unit's ``RELEASE`` completed: the write then belongs to the enclosing transaction
        and a failure after that point does not undo it. It stays ``False`` when the unit
        was unwound (``ROLLBACK TO`` and ``RELEASE``) or never opened its savepoint, so
        nothing of the unit is pending.
        """

        __slots__ = ("released",)

        def __init__(self) -> None:
            self.released = False

    class _WriteUnit(NamedTuple):
        """What a guarded update needs to re-enter its own failure-atomic unit.

        Published through ``_current_write_unit`` for the duration of
        :meth:`_write_readback_savepoint`'s body. ``recovery`` is a one-item
        box that the unit's own ``RELEASE`` and unwind read, so a retry that
        unwinds and re-enters the unit gives the re-entered unit a fresh
        recovery (the unwind starts the old one's deadline for good).
        """

        name: str
        begin: Literal["DEFERRED", "IMMEDIATE"]
        opened_transaction: bool
        recovery: list[_Recovery]

    def __init__(  # noqa: PLR0915 -- one statement per collaborator it constructs; the
        # constructor wires them one line at a time. Splitting this body would not shrink
        # the class, only hide the count from this one rule.
        self,
        db: aiosqlite.Connection,
        hooks: EngravaHooksProtocol | None = None,
        *,
        embedding_provider: EmbeddingProviderProtocol | None = None,
        auto_embed: bool = False,
        require_embedding: bool = False,
        search_config: SearchConfig | None = None,
        journal_enabled: bool = False,
        ttl_strategy: str = "archive",
        ttl_check_every_n: int = 0,
        ttl_default_seconds: int | None = None,
        metrics_config: MetricsConfig | None = None,
        manifests: Sequence[ExtensionManifest] = (),
        access_tracking_enabled: bool = False,
        hygiene_policy: HygienePolicyConfig | None = None,
        derive_gates: DeriveGates | None = None,
        cycle_provider: CycleProvider | None = None,
        write_lock_acquire_timeout_seconds: float = _WRITE_LOCK_ACQUIRE_TIMEOUT_SECONDS,
        close_timeout_seconds: float = _CLOSE_TIMEOUT_SECONDS,
    ) -> None:
        self._db = db
        self._hooks: EngravaHooksProtocol = hooks or DefaultEngravaHooks()
        # Nesting depth of open `suspend_auto_commit` windows on this task's
        # current critical section — an ``int``, not a ``bool``, precisely so a
        # *nested* window cannot commit the *outer* one early or clear the flag
        # out from under it (see `suspend_auto_commit` and `_skip_auto_commit`
        # below). Only the outermost `suspend_auto_commit` call ever commits,
        # rolls back, or brings this back to 0.
        self._skip_auto_commit_depth: int = 0
        # Every open `suspend_auto_commit` window (nested or not) registers a
        # fresh identity here for its duration — see `suspend_auto_commit` and
        # `_dispatch_derivation`. Paired with `_current_auto_commit_window`
        # below, this lets the derivation gate ask "is *this task's own*
        # window still open?" instead of "is *some* window open on this
        # store?", which `_skip_auto_commit_depth` alone cannot answer: that
        # counter is instance-wide, so a task with no window of its own would
        # otherwise read another task's open window as if it were its own.
        self._open_auto_commit_windows: set[object] = set()
        # Task-local marker naming the innermost `suspend_auto_commit` window
        # THIS task currently has open on THIS store, or `None` if it has none
        # open. A `contextvars.ContextVar`, created per-instance rather than
        # at module level — the same choice already made for
        # `_suppress_access_tracking` below — so a task holding windows on two
        # different store instances at once keeps each store's marker
        # independent: opening a window on store B must not overwrite store
        # A's own still-open window's identity for a task that holds both.
        # Set with a token at each window's entry and reset in its `finally`,
        # where the identity is also unregistered from
        # `_open_auto_commit_windows` — see `suspend_auto_commit`.
        self._current_auto_commit_window: contextvars.ContextVar[object | None] = (
            contextvars.ContextVar("engrava_current_auto_commit_window", default=None)
        )
        # The write unit THIS task is inside on THIS store, set by
        # `_write_readback_savepoint` for its body, so a revision-guarded
        # `UPDATE` that fails busy can unwind and re-enter that unit between
        # attempts. Per-instance, like `_current_auto_commit_window` above.
        self._current_write_unit: contextvars.ContextVar[SqliteEngravaCore._WriteUnit | None] = (
            contextvars.ContextVar("engrava_current_write_unit", default=None)
        )
        # Terminal quarantine state. Set only when a guarded write's own unit
        # (e.g. ``_write_readback_savepoint``, including a derived child's row
        # or edge insert) could not unwind its savepoint after it failed
        # (raised or was cancelled), so the long-lived connection may still
        # hold an open transaction. Quarantine has three parts:
        #   * the flag makes guarded entry points + ``_maybe_commit`` fail fast;
        #   * ``_db`` is swapped for a ``_QuarantinedConnection`` proxy so every
        #     database access through the proxy raises regardless of physical
        #     close; and
        #   * the shared revocation token (below) is revoked, so the
        #     JournalWriter's methods that check it raise.
        # Never cleared — recovery requires a fresh connection + store.
        self._connection_quarantined: bool = False
        self._quarantine_reason: str | None = None
        # Shared with the JournalWriter so quarantine can revoke the token
        # synchronously, independent of the best-effort physical close.
        self._revocation = ConnectionRevocationToken()
        # The task performing the real connection's *physical* close, however
        # it started -- quarantine's own detached best-effort close, or an
        # ordinary close() call that got there first. Doubles as the "a
        # physical close is already in progress" marker close() and
        # _quarantine_connection each check before starting a second,
        # independent one on the same underlying connection (see close()).
        # Also retains quarantine's own close task so it is neither GC'd
        # while pending nor reported as an unretrieved-exception task.
        self._quarantine_close_task: asyncio.Task[None] | None = None
        # Bound on how long close() waits for the worker to answer the
        # physical close before quarantining the store instead -- see
        # close() and _CLOSE_TIMEOUT_SECONDS for the derivation and what
        # expiry does.
        self._close_timeout_seconds: float = close_timeout_seconds
        self._fts_available: bool = False
        self._fts_probed: bool = False
        # The by-hash lookup's select list (see ``_candidate_select_list``),
        # built from the table's own columns on first use and dropped when the
        # schema is (re)ensured.
        self._candidate_columns_sql: str | None = None
        # The same for the ``edge`` table (see ``_edge_select_list``).
        self._edge_columns_sql: str | None = None
        # The codec that reads the bytes of a stored payload, read from the
        # database encoding once (see ``_database_codec``), before the first row
        # is fetched for hydration, and dropped with the select list above.
        # ``None`` until then.
        self._payload_codec: str | None = None
        # Count of primary FTS5 ``MATCH`` executions that raised an
        # ``OperationalError`` (a malformed MATCH expression) before the
        # bare-mode fallback retry ran. Surfaced read-only via
        # :attr:`fts_match_failure_count` so an operator can detect that any
        # query is silently taking the sanitizing fallback path rather than
        # matching its normalized expression.
        self._fts_match_failure_count: int = 0
        # Count of vector-arm searches that degraded to an empty result because
        # the query vector had no usable cosine direction (empty, all-zero, or
        # non-finite — see :func:`_query_vector_is_degenerate`). Surfaced
        # read-only via :attr:`vector_arm_degradation_count` so an operator can
        # detect that some queries are silently returning nothing because of a
        # bad query embedding rather than a genuinely empty neighbourhood. A
        # wrong-*dimension* vector is NOT counted here — it is a structural
        # contract violation raised as :class:`VectorDimensionMismatchError`.
        # The length is checked first, so an empty vector is counted only when
        # the store declares no dimension; with one, an empty vector raises.
        self._vector_arm_degradation_count: int = 0
        self._vector_backend: SqliteVecSearchBackend | None = None
        self._owns_connection: bool = False
        # True only for a provider engrava resolved from configuration. One handed in by
        # the caller stays the caller's, whoever else holds it, so close() leaves it open.
        self._owns_embedding_provider: bool = False
        self._embedding_provider: EmbeddingProviderProtocol | None = embedding_provider
        self._auto_embed: bool = auto_embed and embedding_provider is not None
        self._require_embedding: bool = require_embedding
        # Scoped to a single ``bulk_store`` call: suppresses ``create_thought``'s
        # per-thought auto-embed so the batch path can embed the collected records
        # in one provider call after the insert loop. False for every other caller.
        self._suppress_auto_embed: bool = False
        # Scoped to a single ``bulk_store`` call: the ``embedding`` rowids that
        # one lookup found for the ids of the chunk being inserted (an id with
        # none maps to an empty list), so each genuine insert purges its own
        # leftovers without a lookup of its own. ``None`` for every other caller.
        self._residue_snapshot: dict[str, list[int]] | None = None
        # Configuration objects are required to be *exactly* their class, not
        # instances of it. A subclass passes ``isinstance`` and is still free to
        # report one set of settings while it is validated and another every
        # time it is read afterwards - which puts a lying hygiene policy back on
        # the deletion path that owning its fields was meant to close. The
        # classes are imported here rather than at module scope because the
        # config module imports this one.
        from engrava.config import (  # noqa: PLC0415 -- deferred: the config module imports this one
            HygienePolicyConfig as _HygienePolicyConfig,
        )
        from engrava.config import (  # noqa: PLC0415 -- deferred: the config module imports this one
            MetricsConfig as _MetricsConfig,
        )
        from engrava.config import (  # noqa: PLC0415 -- deferred: the config module imports this one
            SearchConfig as _SearchConfig,
        )

        self._search_config: SearchConfig | None = require_exact_type_or_none(
            search_config, _SearchConfig, "SqliteEngravaCore.search_config"
        )
        self._journal_enabled: bool = journal_enabled
        self._journal: JournalWriter | None = (
            JournalWriter(db, revocation=self._revocation) if journal_enabled else None
        )
        # The TTL strategy decides archive-versus-physical-delete, and it is
        # resolved by value lookup against ``CleanupStrategy``, which consults
        # the value's own ``__hash__`` / ``__eq__``. A ``str`` subclass can
        # therefore read as ``archive`` everywhere it is inspected and still
        # select ``DELETE`` here, so the store owns the text it was handed.
        if not isinstance(ttl_strategy, str):
            msg = "ttl_strategy must be a string"
            raise ConfigError(msg)
        self._ttl_strategy: str = own_str(ttl_strategy)
        # These arrive as raw constructor arguments, not through a config
        # object, so nothing has decoded them. The cadence decides whether an
        # automatic cleanup runs at all, and under the ``delete`` strategy that
        # cleanup destroys rows: an ``int`` subclass whose real value is ``0``
        # ("off") but which answers ``< 1`` as false turns the feature on.
        self._ttl_check_every_n: int = require_int(
            ttl_check_every_n, "SqliteEngravaCore.ttl_check_every_n"
        )
        self._ttl_default_seconds: int | None = require_int_or_none(
            ttl_default_seconds, "SqliteEngravaCore.ttl_default_seconds"
        )
        if metrics_config is not None:
            self._metrics_config = require_exact_type(
                metrics_config, _MetricsConfig, "SqliteEngravaCore.metrics_config"
            )
        else:
            self._metrics_config = _MetricsConfig()
        from engrava.infrastructure.sqlite.core.metrics import (  # noqa: PLC0415
            MetricsCollector,
        )

        self._metrics = MetricsCollector(self)
        self._migrator = CoreSchemaMigrator(self)
        # The contention budget of the open in progress: set by the factory
        # before its connection setup, taken over by ``ensure_schema`` and
        # visible to the migrator and the extension runner while it runs.
        self._open_budget: ContentionBudget | None = None
        self._retrieval = RetrievalEngine(self)
        self._lifecycle = LifecycleService(self)
        self._operation_count: int = 0
        self._manifests: tuple[ExtensionManifest, ...] = tuple(manifests)
        # Serialises the dedup ``check existing -> INSERT or UPDATE``
        # sequence so concurrent ``create_thought(deduplicate=True)`` calls
        # converge on a single row even though aiosqlite does not expose
        # row-level locking.  Acquired only on the dedup branch — the
        # ``deduplicate=False`` path stays lock-free.
        self._dedup_lock: _DedupLock = _DedupLock()
        # Task-reentrant lock around every write path on the instance. Held
        # for the duration of each read-validate-write critical section —
        # for a single-item call (create_thought, update_thought, ...) not
        # nested in the same task's own suspend_auto_commit() window, never
        # across a slow/arbitrary step such as an embedding provider
        # request, an `on_store` hook, or a derived-records producer,
        # matching the discipline `_serialize_dedup_probe` already
        # established (see its own docstring). `bulk_store` is one
        # exception, by design: its batch embedding call runs *inside*
        # `suspend_auto_commit`'s window (the batch's atomicity spans
        # insert + embed + commit as one unit), so this lock is held
        # for that whole, genuinely network-bound round trip too. A
        # single-item call nested in an outer, already-open
        # suspend_auto_commit() window on the same task is a second
        # exception, incidentally rather than by design: this lock is
        # task-reentrant, so the outer window's hold never actually drops
        # while this call's own follow-up work (auto-embed, on_store,
        # derivation) runs — see `_finish_create_thought` — and a
        # *different* task's write still waits behind it for the whole
        # window, same as `bulk_store`'s case. See `_TaskReentrantLock` and
        # `_WRITE_LOCK_ACQUIRE_TIMEOUT_SECONDS` for what that means for the
        # acquisition bound. Blocks a *different*
        # task's write for the duration; the *same* task re-enters for free
        # (see `_TaskReentrantLock`), which is what lets a write issued from
        # inside `suspend_auto_commit` complete instead of deadlocking on
        # itself.
        self._write_lock: _TaskReentrantLock = _TaskReentrantLock(
            acquire_timeout_seconds=write_lock_acquire_timeout_seconds
        )
        # Fires the recency-off nudge in ``recall`` at most once per instance.
        self._recency_nudge_emitted: bool = False
        # Live access substrate (feeds the dreaming ``frequency`` signal).
        # When enabled, retrieval paths buffer access events here — O(1), no DB
        # write on the read path — and the buffer is flushed in one batched
        # UPDATE at the consolidation-cycle boundary (and on explicit flush /
        # close). Off by default; ``from_config`` turns it on when
        # ``dreaming.enabled`` and ``dreaming.access_tracking_enabled``.
        self._access_tracking_enabled: bool = access_tracking_enabled
        self._access_buffer: _AccessBuffer = _AccessBuffer()
        # The one background flush a full-enough buffer schedules (strong
        # reference, cleared when the task ends), the monotonic time before which
        # none is scheduled after one deferred to a caller's transaction, and
        # whether ``close`` has begun (no new background flush then).
        self._access_flush_task: asyncio.Task[None] | None = None
        self._access_flush_not_before: float = -math.inf
        self._access_flush_closing: bool = False
        # Suppresses access buffering for reads issued *by* consolidation
        # itself (its candidate scans / reflection-member resolution) and by a
        # read-only view. Those are not caller retrievals, so they must not feed
        # the frequency signal. Task-local (a ``ContextVar``, not a plain bool)
        # so overlapping suppressed reads on this store cannot clobber each
        # other's flag: each async task carries its own value and nesting is
        # token-scoped. Set only inside ``suppress_access_tracking``.
        self._suppress_access_tracking: contextvars.ContextVar[bool] = contextvars.ContextVar(
            "engrava_suppress_access_tracking",
            default=False,
        )
        # The backend-independent dreaming consolidator, supplied by the
        # composition root when enabled. ``None`` for a manually built store or
        # dreaming-off configuration. The private attribute name is kept stable
        # for diagnostic integrations. This is the one
        # slot every wiring route targets: ``from_config`` and every other
        # caller go through ``attach_dreaming_extension`` (below), the
        # supported door onto this state.
        self._dreaming_extension: DreamingConsolidatorProtocol | None = None
        # Memory Hygiene (deterministic forgetting) policy. ``None`` (default)
        # or ``enabled=False`` ⇒ the forgetting loop never runs and no existing
        # read/write path changes. ``run_hygiene`` and the ``consolidate()``
        # convenience invocation both no-op when this is ``None``/disabled.
        self._hygiene_policy: HygienePolicyConfig | None = require_exact_type_or_none(
            hygiene_policy, _HygienePolicyConfig, "SqliteEngravaCore.hygiene_policy"
        )
        # Derived-records extension seam. ``enabled=False`` (the default) ⇒ the
        # seam is inert and every write path is byte-identical to a store
        # without it. When enabled *and* the hooks object implements
        # ``DerivedRecordProducerProtocol``, a successful source store is
        # followed by a core-controlled, guarded, per-child persistence of the
        # producer's derived records (see ``_dispatch_derivation``).
        self._derive_gates: DeriveGates = (
            require_exact_type_or_none(derive_gates, DeriveGates, "SqliteEngravaCore.derive_gates")
            or DeriveGates()
        )
        # Opt-in, runtime-only cognitive-cycle source. When set, the read /
        # eligibility paths pull ``current_cycle`` from it only when the caller
        # omitted one (an explicit ``current_cycle`` — including ``0`` — wins);
        # the pulled value is validated (``_validate_provider_cycle``). It is
        # never consulted for write-side cycle stamping and is never serialized
        # into config (a live object). ``None`` means no provider.
        self._cycle_provider: CycleProvider | None = cycle_provider

    @property
    def fts_match_failure_count(self) -> int:
        """Return how many primary FTS5 ``MATCH`` executions have failed.

        Incremented once each time :meth:`search_fts` runs a normalized query
        whose ``MATCH`` raises an ``OperationalError`` (in practice, a malformed
        FTS5 expression), *before* the bare-mode fallback retry. A non-zero, growing
        value signals that some queries are silently degrading to the
        sanitizing fallback path instead of matching their normalized expression,
        which makes it an operational health signal. The fallback retries once
        when the bare normalization of the query leaves a term; when it leaves
        none (``"?"?``), or the retry fails too, the search returns no results,
        and the count still rose.

        Returns:
            The cumulative primary-``MATCH`` failure count for this store
            instance (monotonically non-decreasing, reset only by
            constructing a new store).

        """
        return self._fts_match_failure_count

    @property
    def vector_arm_degradation_count(self) -> int:
        """Return how many vector-arm searches degraded to an empty result.

        Incremented once each time :meth:`search_similar` is called with a
        *degenerate* query vector — one with no usable cosine direction: empty,
        all-zero (the canonical shape produced by auto-embedding empty or
        stop-word-only text), or carrying a non-finite (``NaN``/``inf``)
        component. Such a query cannot rank anything, so the arm returns ``[]``;
        this counter surfaces that silent degradation as an operational health
        signal, exactly mirroring :attr:`fts_match_failure_count` for the FTS
        arm. A non-zero, growing value means some queries are producing bad
        embeddings, not that the corpus is empty.

        A wrong-*dimension* query vector is deliberately **not** counted here: it
        is a structural caller-contract violation and is raised loudly as
        :class:`~engrava.domain.exceptions.VectorDimensionMismatchError` rather
        than degraded. The length is checked first, so an empty vector is
        counted only on a store that declares no embedding dimension (no vector
        backend and no embedding provider); where a dimension is declared, an
        empty vector is a wrong-length vector and raises.

        Returns:
            The cumulative degenerate-query-vector count for this store instance
            (monotonically non-decreasing, reset only by constructing a new
            store).

        """
        return self._vector_arm_degradation_count

    @property
    def journal(self) -> JournalWriter | None:
        """Return the ``JournalWriter`` if journaling is enabled, else ``None``.

        **A direct call to the returned writer's own ``append()`` is not a
        guarded write path.** Every mutation this store itself journals runs
        the append under the same in-process write lock as the write it
        describes (see the concurrency documentation). ``JournalWriter`` does
        not hold that lock itself — it only serialises its own
        ``sequence_number`` allocation against other appends on the same
        connection — so a caller appending directly through this property,
        outside of any guarded write this store performs, can still land
        inside another task's open transaction-deferral window and be rolled
        back with it. Prefer letting the store journal its own mutations;
        treat a direct ``append()`` call the same as any other unmediated use
        of the underlying connection.

        Returns:
            The active journal writer, or ``None``.

        """
        return self._journal

    @property
    def _skip_auto_commit(self) -> bool:
        """Return whether a ``suspend_auto_commit`` window is currently open.

        Backed by :attr:`_skip_auto_commit_depth` rather than a bare ``bool`` so
        a *nested* ``suspend_auto_commit`` call cannot make this ``False`` while
        an enclosing one is still open — see that method's docstring for the two
        failures a plain ``bool`` produced under nesting.

        Returns:
            ``True`` while at least one ``suspend_auto_commit`` window — nested
            or not — is open on this task's current critical section.

        """
        return self._skip_auto_commit_depth > 0

    async def verify_journal(self) -> JournalIntegrityResult:
        """Verify the persisted hash-chain journal on disk.

        Walks every ``journal_entry`` row in ``sequence_number`` order,
        recomputes each SHA-256 hash, and checks the parent-hash linkage,
        delegating to :meth:`JournalWriter.verify_integrity`.

        The check reads the recorded chain **independent of whether
        journaling is currently enabled**. Entries may have been written in
        an earlier session with journaling on and the store reopened with it
        off (:attr:`journal` is then ``None``); those recorded entries must
        still be auditable, so when there is no active writer this constructs
        a transient, read-only :class:`JournalWriter` over the same
        connection to run the walk. An absent or empty chain verifies as
        ``valid=True`` with ``entries_checked=0``.

        The walk verifies **linkage, not length**: a hash chain cannot detect a
        truncated *tail* (the newest entries removed, or a crash before the
        final flush), because the remaining prefix stays internally consistent.
        Detecting a missing tail needs an external high-water-mark and is out of
        scope here. An edit that changes the hash preimage, a deletion in the
        middle and a reordering are caught.

        An entry written by 0.8.0 or later (the second hash format) is bound in every
        column: ``entry_id`` and ``created_at`` included, the field boundaries
        encoded, the stored ``delta`` text bound. An entry written before 0.8.0
        verifies as it did (the first format, whose limits are in
        :meth:`JournalWriter.compute_hash`) and is counted in
        ``legacy_entries``. A ``journal.get_entries(since=...)`` window still
        filters on the stored timestamps without checking a hash, so verify first.

        A row the walk cannot read (a text column that is not text or does not
        decode, a ``delta`` that is not JSON) is a failed verification at that
        row's sequence, never an exception.

        Returns:
            A :class:`JournalIntegrityResult` describing chain validity:
            ``valid`` plus ``entries_checked`` and ``legacy_entries``, and on a
            break the ``first_invalid_sequence`` and ``error_message``. A failed
            result can carry ``entries_checked=0`` (a ``sequence_number`` that is
            not an integer): read ``valid`` first.

        Examples:
            >>> result = await store.verify_journal()  # doctest: +SKIP
            >>> result.valid  # doctest: +SKIP
            True

        """
        journal = (
            self._journal
            if self._journal is not None
            else JournalWriter(self._db, revocation=self._revocation)
        )
        return await journal.verify_integrity()

    async def metrics(self) -> EngravaMetrics:
        """Return a point-in-time snapshot of store health and workload metrics."""
        return await self._metrics.snapshot()

    async def max_cycle(self) -> int:
        """Return the store's cognitive-cycle high-water mark.

        The maximum cognitive cycle across **every** cycle-bearing record —
        ``MAX(thought.updated_cycle)`` unioned with ``MAX(edge.created_cycle)``
        — i.e. the true store high-water mark. It is *not* thought-only: an edge
        created at a higher cycle than any thought would otherwise under-report
        the mark, so both record kinds are unioned.

        A read-only recovery accessor: a consumer that advances its own
        cognitive cycle can resume its counter from this value across process
        restarts (and it backs
        :class:`~engrava.cycle_providers.MaxCycleProvider`). On an empty store —
        or one where every record is stamped cycle ``0`` (the chicken-and-egg
        case: a writer that never advances the cycle recovers ``0``) — it
        returns ``0``.

        Returns:
            The maximum cognitive cycle stored, or ``0`` when the store holds no
            cycle-bearing records.

        """
        # COALESCE folds the all-NULL empty-store case (and a store with no
        # edges, whose MAX(created_cycle) is NULL) to 0. Fixed SQL, no params.
        cursor = await self._db.execute(
            "SELECT COALESCE(MAX(high), 0) FROM ("
            "  SELECT MAX(updated_cycle) AS high FROM thought"
            "  UNION ALL"
            "  SELECT MAX(created_cycle) AS high FROM edge"
            ")"
        )
        row = await cursor.fetchone()
        return int(row[0]) if row is not None else 0

    def _resolve_current_cycle(self, current_cycle: int | None) -> int | None:
        """Resolve the effective cognitive cycle for a read / eligibility path.

        The **single** resolution point for the cycle-consuming paths, so the
        rule lives in one place. Order (never truthiness — an explicit ``0`` is
        a valid cycle and must win, never fall through):

        1. ``current_cycle is not None`` → use it as passed (unchanged).
        2. else, a ``cycle_provider`` is configured → pull and **validate** its
           value (:func:`_validate_provider_cycle`). An ``Exception`` the pull
           raises becomes a ``CycleProviderError`` chained to it, except a
           ``CycleProviderError`` or a ``CorruptRecordError``, which propagates
           unchanged.
        3. else ``None`` -- recency signal off; no
           age-gating. No invented default.

        Args:
            current_cycle: The cycle the caller passed for this call, or
                ``None`` to defer to the configured provider (if any).

        Returns:
            The resolved cycle, or ``None`` when no cycle was passed and no
            provider is configured.

        Raises:
            CycleProviderError: When a configured provider returns an invalid
                value (not an ``int``, a ``bool``, or negative) or its
                ``current_cycle()`` raises an ``Exception`` (the original is the
                ``__cause__``). A ``CycleProviderError`` or a
                ``CorruptRecordError`` the provider raises propagates unchanged.

        """
        if current_cycle is not None:
            return current_cycle
        provider = self._cycle_provider
        if provider is None:
            return None
        try:
            value = provider.current_cycle()
        except CycleProviderError:
            # Already the typed error; wrapping it again would bury its message.
            raise
        except CorruptRecordError:
            # A provider may read the store; a damaged record stays named, from every path.
            raise
        except Exception as exc:
            # A third party's exception never leaves the store unlabelled. The
            # message names the provider's type only: the original's text stays
            # reachable through ``__cause__``. A ``BaseException`` that is not an
            # ``Exception`` (a cancellation, ``KeyboardInterrupt``) is not caught.
            # The name is read through ``type``'s own descriptor, so a metaclass
            # cannot run code (or raise) on the way to it, and re-owned as an
            # exact ``str``, so a ``str`` subclass cannot run its own formatting.
            type_name = own_str(type.__dict__["__name__"].__get__(type(provider)))
            msg = f"{type_name}.current_cycle() raised instead of returning a cycle"
            raise CycleProviderError(msg) from exc
        return _validate_provider_cycle(value)

    def _require_current_cycle(self, current_cycle: int | None, *, operation: str) -> int:
        """Resolve a cycle for a path that cannot run without one.

        Wraps :meth:`_resolve_current_cycle` for ``consolidate`` / ``run_hygiene``,
        whose age-gating arithmetic genuinely needs a cycle. When neither an
        explicit ``current_cycle`` nor a configured provider yields one, it
        raises rather than inventing a default (``0`` would silently make every
        record look equally fresh).

        Args:
            current_cycle: The cycle the caller passed, or ``None``.
            operation: The public method name, for the error message.

        Returns:
            The resolved cycle as an ``int``.

        Raises:
            ValueError: When no cycle is available (no explicit argument and no
                configured provider).
            CycleProviderError: When a configured provider returns an invalid
                value or its ``current_cycle()`` raises an ``Exception`` (the
                original is the ``__cause__``). A ``CycleProviderError`` or a
                ``CorruptRecordError`` the provider raises propagates unchanged.

        """
        resolved = self._resolve_current_cycle(current_cycle)
        if resolved is None:
            msg = (
                f"{operation} requires a cognitive cycle: pass current_cycle=... "
                f"or configure a cycle_provider on the store."
            )
            raise ValueError(msg)
        return resolved

    # ------------------------------------------------------------------
    # Factory + async context manager
    # ------------------------------------------------------------------

    @classmethod
    async def _build_configured_store(  # noqa: C901, PLR0912, PLR0915 -- one fixed wiring order
        # for every caller (see the docstring); each step is a few lines and splitting
        # them would hide the order this method exists to keep in one place.
        cls,
        config: EngravaConfig,
        db_path: Path,
        *,
        migrate: bool = True,
        read_only: bool = False,
        embeddings: EmbeddingConfig | None,
        embedding_provider: EmbeddingProviderProtocol | None,
        cycle_provider: CycleProvider | None,
        write_lock_acquire_timeout_seconds: float,
        close_timeout_seconds: float,
        prepare_vector_index: bool = True,
        manifests: Sequence[ExtensionManifest] | None = None,
        must_exist: bool = False,
        preflight: Callable[[aiosqlite.Connection], Awaitable[None]] | None = None,
    ) -> Self:
        """Open *db_path* and wire every setting *config* carries.

        The shared builder behind :meth:`from_config`.

        :meth:`from_config` and ``EngravaManager`` (see
        ``engrava.infrastructure.service_manager``) both need to open a store
        from an :class:`~engrava.config.EngravaConfig` with the full set of
        settings wired — hooks, the embedding provider, the journal, TTL,
        metrics, extension manifests, access tracking, the hygiene policy,
        derive gates, dreaming, and the vector backend. This is the one place
        that does it, in one fixed order, so a setting added here reaches
        every caller instead of only the one someone remembered to update.

        Two of its callers pass different things in: ``from_config``
        always resolves its own embedding provider from ``config.embeddings``
        and never skips the schema migration; the manager resolves a
        possibly per-service ``embeddings`` override, may substitute a
        caller-supplied ``embedding_provider`` instead of resolving one from
        config, and may pass ``migrate=False`` for a read against an
        existing, previously initialized database.

        Args:
            config: The full configuration to wire. ``config.database_path``
                is never read here — *db_path* is the file this call opens,
                which lets a caller (the manager) target a path of its own
                choosing while applying the rest of *config* unchanged.
            db_path: The SQLite database file to open. Always a file name,
                never a URI: a name that starts with ``file:`` opens that file.
            migrate: When ``True`` (the default), calls ``ensure_schema()`` —
                a fresh database is bootstrapped and an existing behind one is
                brought to head, and any manifest's extension migrations run
                with it. When ``False``, the database is opened exactly as
                stored and neither runs. ``config.journal.verify_on_open``
                still applies in that case, but only when the core schema the
                ``journal_entry`` table depends on is already at head
                (:data:`CORE_SCHEMA_HEAD_VERSION`); otherwise it is skipped
                with a debug log line rather than walking a chain whose
                prerequisite schema may not even be there yet.
            read_only: When ``True``, *db_path* is opened on a ``mode=ro``
                connection and the database is never written: no
                ``journal_mode`` switch, no ``ensure_schema()`` or extension
                migration, no ``verify_embedding_model()``, access tracking and
                the TTL cadence off, and a vector backend that never writes
                (no ``ensure_index()``, ``sync_embeddings()`` or ``upsert_embedding()``):
                NumPy, or, when ``config.vector_backend`` is ``sqlite-vec`` and
                the database has a sqlite-vec index of the configured width and
                the counters that tell whether it is current, that index, which
                every search checks and leaves for NumPy when it is behind. The stamped
                ``user_version`` is read first: a database above head raises
                ``SchemaVersionError.newer_than_head`` and one below head
                raises ``SchemaVersionError.behind_head_read_only``. A missing
                file raises ``sqlite3.OperationalError`` (a read-only open never
                creates one); ``engrava.open_read_only`` turns that into a
                ``ReadOnlyOpenError``. Every other setting is wired as
                configured, since the write paths it feeds are unreachable
                through the read-only view. Implies ``migrate=False``.
            embeddings: The embedding configuration backing ``auto_embed`` /
                ``require_embedding`` and, absent an explicit
                *embedding_provider*, the config a provider is resolved from.
                Kept independent of ``config.embeddings`` so a caller can
                supply a per-service override without constructing a second
                ``EngravaConfig`` just to vary it.
            embedding_provider: A pre-built provider to use verbatim instead
                of resolving one from *embeddings* — the seam a caller-supplied
                provider object goes through. ``None`` resolves one from
                *embeddings* the way ``from_config`` does. A provider
                passed in stays the caller's and is never closed by the store; one
                resolved here is the store's, closed by :meth:`close`, and by
                this builder when the open fails after it was resolved.
            cycle_provider: Forwarded verbatim to the constructor — see its
                own docstring.
            write_lock_acquire_timeout_seconds: Forwarded verbatim to the
                constructor.
            close_timeout_seconds: Forwarded verbatim to the constructor and
                to :meth:`close`.
            prepare_vector_index: ``False`` leaves the sqlite-vec index uncreated
                and unfilled (see :meth:`_configure_vector_backend_without_index`); the caller
                prepares it. The provider and configuration checks above are not
                affected.
            manifests: The extension manifests to wire. ``None`` resolves them
                from *config*, as :meth:`from_config` does. A sequence, an empty
                one included, is used as given and no factory is called again,
                so a caller that has already resolved them (to check them before
                opening) builds the store from the very same objects.
            must_exist: ``True`` opens *db_path* with a read-write URI
                (``mode=rw``), so a file that is not there is an error and is
                never created.
            preflight: An async callable run on the new connection right after
                its busy timeout is set and before any statement that can write
                (the WAL switch, the schema, the vector index). Whatever it
                raises fails the open: the connection, and a provider this open
                resolved, are closed as for any failed open.

        Returns:
            A configured ``SqliteEngravaCore``, with its schema applied
            unless *migrate* is ``False``.

        Raises:
            ConfigError: If a dotted ``hooks_class`` / manifest path cannot be
                resolved, ``extension_discover`` is set and an installed
                extension fails to load or yields a non-manifest, an embedding
                provider cannot be instantiated, or the
                backend is ``sqlite-vec`` and its configured dimension differs
                from the provider's declared ``dimension`` (checked before the
                file is written to; see
                :meth:`_require_provider_to_match_vector_dimension`).
            JournalIntegrityError: If ``config.journal.verify_on_open`` is
                enabled, the schema is at head, and the persisted hash chain
                fails verification.

        """
        from engrava.config import resolve_hooks  # noqa: PLC0415

        # A migrating open draws every wait on a busy database from one budget,
        # which starts here and carries into ``ensure_schema``. A pragma that
        # reads the database can meet ``SQLITE_BUSY`` in rollback-journal mode
        # while a peer holds the file exclusively; only a migrating open retries.
        budget = ContentionBudget() if migrate and not read_only else None

        if read_only:
            # ``mode=ro`` without ``immutable``: a reader still takes SQLite's
            # locks, so a writer that appears later is read consistently.
            db = await connect(read_only_uri(db_path), uri=True)
        elif must_exist:
            # ``mode=rw`` opens the file as it is and never creates it.
            db = await connect(read_write_existing_uri(db_path), uri=True)
        else:
            # An absolute name, so no SQLite build reads a ``file:`` prefix as a URI.
            db = await connect(read_write_target(db_path))
        # The provider this open resolved from configuration, which a failed open closes. A
        # provider the caller passed in is never recorded here: it is not engrava's to close.
        resolved_provider: EmbeddingProviderProtocol | None = None
        try:
            await db.execute("PRAGMA foreign_keys=ON")
            # synchronous=NORMAL is the documented-safe companion to WAL: the
            # database stays durable across an application crash and is only at
            # risk of losing the most recent transactions on an OS crash or
            # power loss, which is the standard recommendation for WAL.
            await cls._run_setup_statement(db, "PRAGMA synchronous=NORMAL", budget)
            # busy_timeout makes a second connection wait (up to 5s) for a lock
            # instead of failing immediately with SQLITE_BUSY.
            await db.execute("PRAGMA busy_timeout=5000")
            if read_only:
                # A second guard behind the ``mode=ro`` connection: SQLite itself
                # refuses any statement that would write.
                await db.execute("PRAGMA query_only=ON")
            db.row_factory = aiosqlite.Row

            if preflight is not None:
                await preflight(db)

            if read_only:
                await cls._require_head_schema_for_read_only(db)

            hooks = resolve_hooks(config.hooks_class)

            from engrava.config import (  # noqa: PLC0415
                EmbeddingConfig,
                resolve_embedding_provider,
            )

            emb_provider = embedding_provider
            if emb_provider is None:
                emb_provider = resolve_embedding_provider(embeddings)
                # Recorded the moment it exists, so every failure below closes it.
                resolved_provider = emb_provider
            embedding_settings = embeddings or EmbeddingConfig()
            auto_embed = embedding_settings.auto_embed
            require_embedding = embedding_settings.require_embedding

            # The first step that can write to the file comes after this check
            # (the WAL switch below, then the schema), so a configuration whose
            # sqlite-vec width disagrees with its provider leaves nothing behind.
            # A read-only open uses the NumPy backend whatever is configured.
            cls._require_provider_to_match_vector_dimension(
                backend_name="numpy" if read_only else config.vector_backend,
                embedding_dimension=config.embedding_dimension,
                provider=emb_provider,
            )

            # Switching to WAL writes the database header, so a read-only open
            # never issues it; it reads whatever mode the writer chose.
            if config.wal_mode and not read_only:
                await cls._run_setup_statement(db, "PRAGMA journal_mode=WAL", budget)

            wired_manifests = cls._resolve_manifests(config) if manifests is None else manifests

            # Access tracking feeds the dreaming ``frequency`` signal. It is on
            # only when dreaming is enabled AND its ``access_tracking_enabled``
            # flag is set (the default). With dreaming off, tracking stays off,
            # so the retrieval and scoring paths take no access-tracking step.
            # A read-only open never stages an access-count write.
            access_tracking_enabled = (
                not read_only
                and config.dreaming is not None
                and config.dreaming.enabled
                and config.dreaming.access_tracking_enabled
            )

            store = cls(
                db,
                hooks=hooks,
                embedding_provider=emb_provider,
                auto_embed=auto_embed,
                require_embedding=require_embedding,
                search_config=config.search,
                journal_enabled=config.journal.enabled,
                ttl_strategy=config.ttl.strategy,
                ttl_check_every_n=0 if read_only else config.ttl.check_every_n_operations,
                ttl_default_seconds=config.ttl.default_ttl_seconds,
                metrics_config=config.metrics,
                manifests=wired_manifests,
                access_tracking_enabled=access_tracking_enabled,
                hygiene_policy=config.hygiene_policy,
                derive_gates=config.derive,
                cycle_provider=cycle_provider,
                write_lock_acquire_timeout_seconds=write_lock_acquire_timeout_seconds,
                close_timeout_seconds=close_timeout_seconds,
            )
            store._owns_connection = True
            store._owns_embedding_provider = resolved_provider is not None

            # The composition root owns concrete optional implementations; the
            # SQLite facade retains only the inward consolidator contract. Keep
            # construction after the store, matching the established error and
            # cleanup ordering, and avoid importing Dreaming when it is disabled.
            # Attached through the public seam rather than by writing the
            # private attribute directly.
            if config.dreaming is not None and config.dreaming.enabled:
                from engrava._composition import (  # noqa: PLC0415
                    compose_dreaming_consolidator,
                )

                store.attach_dreaming_extension(compose_dreaming_consolidator(config.dreaming))

            if read_only:
                # The head stamp was checked above, and a read-only open never
                # runs ``ensure_schema()`` or an extension migration.
                schema_at_head = True
            elif migrate:
                store._open_budget = budget
                await store.ensure_schema()
                schema_at_head = True
            else:
                cursor = await db.execute("PRAGMA user_version")
                row = await cursor.fetchone()
                schema_at_head = (int(row[0]) if row else 0) == CORE_SCHEMA_HEAD_VERSION

            # Opt-in on-open integrity check. With migrate=True the schema has
            # just been ensured, so this runs unconditionally when enabled.
            # With migrate=False (a caller that deliberately opened the database
            # exactly as stored) the chain is walked only when the core schema
            # journal_entry depends on is already at head, and skipped with a
            # debug line otherwise rather than failing a read this call was
            # explicitly told not to migrate.
            if config.journal.verify_on_open:
                if schema_at_head:
                    integrity = await store.verify_journal()
                    if not integrity.valid:
                        # Raised inside the try so the enclosing handler closes the
                        # connection before propagating — a leaked handle on a
                        # rejected open would otherwise pin the WAL.
                        raise JournalIntegrityError(  # noqa: TRY301
                            integrity.first_invalid_sequence,
                            integrity.error_message,
                        )
                else:
                    logger.debug(
                        "Skipping journal.verify_on_open for %s: core schema is "
                        "not at head (migrate=False)",
                        db_path,
                    )

            if read_only:
                await store._configure_read_only_vector_backend(
                    configured=config.vector_backend,
                    embedding_dimension=config.embedding_dimension,
                )
            elif prepare_vector_index:
                await store._configure_vector_backend(
                    backend_name=config.vector_backend,
                    embedding_dimension=config.embedding_dimension,
                    budget=budget,
                )
            else:
                await store._configure_vector_backend_without_index(
                    backend_name=config.vector_backend,
                    embedding_dimension=config.embedding_dimension,
                    budget=budget,
                )
        except BaseException:
            # Not ``except Exception``: ``asyncio.CancelledError`` derives
            # from ``BaseException``, and a cancellation during any await
            # above must close ``db`` exactly like an ordinary failure does
            # -- otherwise it leaks aiosqlite's connection worker
            # thread just as an uncaught error during open would. Routed
            # through ``_close_quietly`` rather than a direct
            # ``await db.close()`` so a failure in the close itself cannot
            # replace this exception -- see that function's docstring. The provider
            # this open resolved is closed after the connection, by the one bounded
            # rule ``close()`` uses; a failure of that close does not replace this
            # exception either.
            await _close_failed_open(db, resolved_provider, timeout_seconds=close_timeout_seconds)
            raise

        return store

    @staticmethod
    async def _run_setup_statement(
        db: aiosqlite.Connection, sql: str, budget: ContentionBudget | None
    ) -> None:
        """Run one connection-setup statement, retrying it under *budget* while it is busy.

        Args:
            db: The connection being set up.
            sql: The pragma to run.
            budget: The migrating open's contention budget, or ``None`` for an
                open that does not migrate, which runs the statement once.

        """
        if budget is None:
            await db.execute(sql)
        else:
            await budget.run(CONNECTION_SETUP_STEP, lambda: db.execute(sql), db=db)

    @staticmethod
    def _resolve_manifests(config: EngravaConfig) -> list[ExtensionManifest]:
        """Return the manifests a store built from *config* is wired with.

        The declared ``extension_manifest_paths`` come first. With
        ``extension_discover`` set, the installed extensions follow: this is
        where discovery runs, at store creation and nowhere earlier, and a
        broken installed extension fails the build instead of being skipped
        with a warning.

        Args:
            config: The configuration being wired.

        Returns:
            The declared manifests, then the discovered ones.

        Raises:
            ConfigError: If a declared path cannot be resolved, or discovery
                is on and an installed extension fails to load or yields a
                non-manifest.

        """
        from engrava.config import resolve_manifests  # noqa: PLC0415

        manifests = resolve_manifests(config.extension_manifest_paths)
        if config.extension_discover:
            from engrava.infrastructure.extension_discovery import (  # noqa: PLC0415
                discover_manifests,
            )

            manifests = [*manifests, *discover_manifests(strict=True)]
        return manifests

    @staticmethod
    async def _require_head_schema_for_read_only(db: aiosqlite.Connection) -> None:
        """Refuse a database whose stamped schema is not this build's head.

        The first read of the file in a read-only open. The library's reads
        assume the head schema and a read-only open never migrates, so any other
        stamp is refused before anything is wired.

        Args:
            db: The open ``mode=ro`` connection.

        Raises:
            SchemaVersionError: With reason ``"newer_than_head"`` when the
                stamp is above head, or ``"behind_head_read_only"`` when it is
                below.

        """
        cursor = await db.execute("PRAGMA user_version")
        row = await cursor.fetchone()
        stamped = int(row[0]) if row else 0
        if stamped > CORE_SCHEMA_HEAD_VERSION:
            raise SchemaVersionError.newer_than_head(stamped, CORE_SCHEMA_HEAD_VERSION)
        if stamped < CORE_SCHEMA_HEAD_VERSION:
            raise SchemaVersionError.behind_head_read_only(stamped, CORE_SCHEMA_HEAD_VERSION)

    async def _configure_read_only_vector_backend(
        self,
        *,
        configured: str,
        embedding_dimension: int,
    ) -> None:
        """Choose the vector backend of a read-only open, without writing anything.

        A store configured for NumPy uses it. A store configured for ``sqlite-vec``
        binds the existing index when every one of these holds, and uses NumPy,
        with one log line saying why, when one does not:

        * this class keeps the index current and the database carries both counters
          (see :meth:`_tracks_vector_index_currency`), so each search can tell for
          itself whether the index is current;
        * the ``embedding_vec`` table exists and was created at
          *embedding_dimension*;
        * the sqlite-vec extension loads.

        A database still busy after the connection's busy timeout while these are
        read is the same as one that fails them: the store uses NumPy, without a
        retry, and the log line says so. NumPy reads the ``embedding`` table itself,
        so that direction never serves a stale vector. The line gives the reason
        only: it names neither the database file nor its directory.

        Nothing here creates, fills or repairs the index: a bound index that is
        behind its table is not used, because every search of a tracked backend
        checks the counters in the same statement and answers with NumPy when they
        differ.

        Args:
            configured: The backend name the configuration asks for.
            embedding_dimension: The vector width the configuration asks for.

        """
        if not (isinstance(configured, str) and own_str(configured) == "sqlite-vec"):
            await self._configure_numpy_vector_backend(embedding_dimension)
            return
        from engrava.infrastructure.sqlite.vector_sqlite_vec import (  # noqa: PLC0415
            SqliteVecSearchBackend,
            load_sqlite_vec,
        )

        reason = await self._read_only_index_problem(embedding_dimension)
        if reason is None and not await load_sqlite_vec(self._db):
            reason = "the sqlite-vec extension cannot be loaded"
        if reason is not None:
            logger.info(
                "Read-only open uses the NumPy vector backend, not the "
                "configured sqlite-vec index: %s",
                reason,
            )
            await self._configure_numpy_vector_backend(embedding_dimension)
            return
        self._vector_backend = SqliteVecSearchBackend(embedding_dimension, tracked=True)

    async def _read_only_index_problem(self, embedding_dimension: int) -> str | None:
        """Say why a read-only open cannot bind the sqlite-vec index, or ``None`` if it can.

        Reads only; the extension is not needed to read the table's declaration.

        Args:
            embedding_dimension: The vector width the configuration asks for.

        Returns:
            A short reason, or ``None`` when the index can be bound.

        """
        try:
            if not await self._tracks_vector_index_currency():
                return "the store cannot tell whether the index is current"
            cursor = await self._db.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'embedding_vec'"
            )
            row = await cursor.fetchone()
        except sqlite3.OperationalError as exc:
            # A busy database is not an answer. NumPy reads the ``embedding`` table itself,
            # so it is right whatever state the index is in, and a read-only open has no
            # budget to wait under. Any other failure is not contention and is raised.
            if not is_busy_error(exc):
                raise
            return "the database was busy while the open looked for the index"
        if row is None:
            return "the database has no index"
        declared = re.search(r"float\[(\d+)\]", str(row[0]))
        if declared is None or int(declared.group(1)) != embedding_dimension:
            return f"the index is not {embedding_dimension} wide"
        return None

    @classmethod
    async def from_config(
        cls,
        config_path: str | Path,
        *,
        cycle_provider: CycleProvider | None = None,
        write_lock_acquire_timeout_seconds: float = _WRITE_LOCK_ACQUIRE_TIMEOUT_SECONDS,
        close_timeout_seconds: float = _CLOSE_TIMEOUT_SECONDS,
    ) -> Self:
        """Create a fully configured instance from a YAML config file.

        The returned instance **owns** the database connection and should
        be used as an async context manager to ensure proper cleanup::

            async with await SqliteEngravaCore.from_config("engrava.yaml") as store:
                thought = await store.get_thought("abc")

        The manual constructor ``SqliteEngravaCore(db, hooks=...)``
        leaves the connection with the caller.

        Args:
            config_path: Filesystem path to ``engrava.yaml``.
            cycle_provider: Optional, **runtime-only** opt-in cognitive-cycle
                source, forwarded verbatim to the constructor. A provider is a
                live object, so it is **never** read from (or written to) the
                config file — it is supplied here as a runtime keyword. ``None``
                (default) pulls no cycle. See the constructor's
                ``cycle_provider`` for the resolution and read-time-only rules.
            write_lock_acquire_timeout_seconds: Forwarded verbatim to the
                constructor — see its own docstring. Not read from the config
                file (it is a runtime tuning knob, not corpus-affecting
                configuration).
            close_timeout_seconds: Forwarded verbatim to the constructor —
                see its own and :meth:`close`'s docstrings. Not read from the
                config file, for the same reason as
                ``write_lock_acquire_timeout_seconds`` above.

        Returns:
            A configured ``SqliteEngravaCore`` with schema applied.

        Raises:
            ConfigError: If the config file is invalid, the vector backend
                is ``sqlite-vec`` and its configured dimension differs from
                the embedding provider's declared ``dimension``, or
                ``manifests.discover`` is set and an installed extension
                fails to load.
            JournalIntegrityError: If ``journal.verify_on_open`` is enabled
                and the persisted hash chain fails verification.

        """
        from engrava.config import load_config  # noqa: PLC0415

        config = load_config(config_path)
        # A loaded configuration always names its database, so this only guards
        # the type: the field is optional for callers that build one by hand.
        database_path = config.database_path
        if database_path is None:
            msg = "'database.path' is required"
            raise ConfigError(msg)
        return await cls._build_configured_store(
            config,
            database_path,
            embeddings=config.embeddings,
            embedding_provider=None,
            cycle_provider=cycle_provider,
            write_lock_acquire_timeout_seconds=write_lock_acquire_timeout_seconds,
            close_timeout_seconds=close_timeout_seconds,
        )

    async def close(self) -> None:
        """Close the database connection if owned by this instance.

        Flushes any pending access-buffer events first (best-effort — a flush
        failure never blocks the close, and neither does a cancellation
        arriving while the flush is in flight, nor does the flush's own
        bound expiring — see the bounded-wait paragraph below), then closes
        the connection when this instance owns it. On a caller-managed
        connection (i.e. created via the manual constructor) it closes
        nothing itself: it only waits for a physical close that a quarantine
        has already started, if there is one, as the next paragraphs say.

        **A background access flush is waited for.** When the buffer reached three
        quarters of its cap, a background flush may be in flight. The flush phase
        waits for it and then runs this call's own flush, both inside one deadline
        of ``close_timeout_seconds`` from the start of the phase (the own flush
        gets what remains, and is skipped when nothing does). The background flush
        is not cancelled earlier, because a cancelled flush rolls its batch back
        and the drained entries are not restored; at the deadline it is cancelled
        and the close goes on, after the cancelled flush has rolled back (one more
        ``close_timeout_seconds`` at most; the store is quarantined if it has not
        by then). A cancellation of this call while it waits is deferred the same
        way: the flush is still joined first, and the cancellation is raised after
        the close has finished. No new background flush starts once ``close`` has
        begun.

        **Coordinates with a concurrent or prior quarantine.**
        :meth:`_quarantine_connection` schedules its own physical close of
        the real connection, detached and un-awaited, so that it can return
        promptly even if that close hangs. If this call finds
        :attr:`_quarantine_close_task` already set — quarantine got here
        first, or does so while this call is in flight — it awaits that
        same task instead of issuing a second, independent ``close()`` on
        the same underlying connection: two concurrent closes on the pinned
        aiosqlite version can each enqueue their own stop sentinel to the
        worker thread, which exits on the first and can leave the other
        caller's future unresolved forever. Only one physical close is ever
        entered, whichever caller (this one, or quarantine) gets there
        first.

        **A caller-managed store joins that close too.** Quarantine closes the
        real connection even when the store was built on the caller's own
        connection, and on aiosqlite 0.22 a ``close()`` of that connection by
        the caller that overlaps quarantine's never returns. So on a
        caller-managed store this call waits for the close quarantine started,
        in the piggybacking branch below and under the same bound, and a
        caller closes its own connection only after this call returned
        normally. This call never starts a physical close of its own on such
        a store, and a store with no quarantine close in flight is left as it
        was: nothing is waited for and the connection stays open and usable.

        **Both branches drain the task under :meth:`_drain_shielded`,
        symmetrically** — the branch that creates the task is not exempt
        just because it is the one that "owns" it. A bare ``await`` on the
        task would propagate *this call's own* cancellation into the task
        (unlike a shielded await), which can cancel the physical close
        before ``_db.close()`` has meaningfully run at all — and that
        half-run, cancelled task would still be ``done()``, so it would sit
        in :attr:`_quarantine_close_task` looking exactly like a completed
        close to every later caller that drains it, none of them any wiser
        that the real connection was never actually closed. Draining under
        ``_drain_shielded`` closes that off structurally rather than
        detecting it afterwards: it re-shields on every repeated
        cancellation of the awaiting coroutine, so this call's own
        cancellation — however many times it happens — never reaches the
        task itself. It returns once the task is genuinely ``done()``, or
        once the bound below expires with the task still pending, whichever
        comes first; either way, draining never cancels the task, so the
        physical close keeps running toward real completion — success or a
        real failure — in the background.

        **What differs between the two branches is what happens next, not
        how safely they wait.** When this call is the one that created the
        task (the ordinary, non-quarantined close), its outcome is
        actionable: a genuine close failure propagates via
        :meth:`asyncio.Task.result`, exactly as an unshielded direct
        ``await`` would have surfaced it. When this call is piggybacking on
        a task quarantine already started, the outcome is discarded instead
        — the connection is already terminally unusable via the quarantine
        proxy, so nothing about how its close turned out is actionable to
        this caller. Either way, a cancellation of *this specific await* —
        whoever is awaiting ``close()`` being itself cancelled — is never
        discarded and always propagates first, ahead of whatever the task
        itself resolved to; the shared task keeps running to completion
        regardless, so nothing is left half-closed by letting the
        cancellation through. When this call created the task and the task
        finishes within the wait bound, a failure it ends with under such a
        cancellation is logged, not raised and not left as an unretrieved
        task exception.

        **The wait on the worker is bounded, not indefinite -- applied
        in sequence to the flush above, to the cancelled flush's recovery and
        to the physical close below, not once as a shared budget for the
        whole call.** The
        access-buffer flush awaits the same worker directly (through
        ``_write_lock`` and a raw ``executemany``), so it is wrapped in its
        own ``asyncio.wait_for(..., timeout=self._close_timeout_seconds)``
        immediately above; an unresponsive worker would otherwise hang
        there first, before the physical-close bound described next is
        ever reached, silently defeating it for every store with access
        tracking on. A flush timeout is just another flush failure to this
        call -- caught the same way, for the same reason (the buffered
        counts are documented best-effort telemetry, self-healing after a
        lost flush). It cancels the flush, whose ``UPDATE`` is then still
        queued behind the silent worker: the flush waits for it, bounded by
        the same :attr:`_close_timeout_seconds` once more (see
        :meth:`flush_access_buffer`), and quarantines the store if the
        worker still has not answered. **Because each wait gets the full
        :attr:`_close_timeout_seconds` independently, one call to this
        method can take up to three times that value** (90s at the default)
        when the worker never answers at all -- up to the full bound stuck
        in the flush, up to the full bound again while the cancelled flush
        waits for its queued statement, then up to the full bound again
        stuck in the close -- not :attr:`_close_timeout_seconds` itself as a
        per-call ceiling. For a store that owns its embedding provider (see
        below) a provider close that never finishes adds one more bound, so
        the call can take up to four times that value (120s at the default).

        **Closes the embedding provider the store built, and only that one.**
        A provider resolved from configuration (``from_config``, ``open_store``
        and ``open_read_only`` with a ``config``, ``EngravaManager``) is closed
        after the physical close, also when that close failed or quarantined
        the store. A provider the caller passed in is never closed here: it is
        the caller's, and a manager factory may hand one object to several
        services. The close is the provider's ``aclose()``, run as a task of its
        own and awaited for at most :attr:`_close_timeout_seconds`. A
        cancellation of this call, once or repeatedly, neither cancels it nor
        shortens the wait; it is raised when the wait ends, after the cleanup it
        interrupted. A task still running at the bound is not cancelled: it is
        kept until it finishes and an ordinary failure of it is logged once, by its
        description; a ``KeyboardInterrupt`` or ``SystemExit`` raised that late is not
        logged, it is re-raised from the task's completion callback, which hands it to
        the event loop. An ordinary failure of ``aclose()`` within the bound is logged
        and does not change the outcome of this call; a ``KeyboardInterrupt`` or
        ``SystemExit`` raised within the bound propagates.

        The physical close is bounded the same way: both branches drain
        the task under :attr:`_close_timeout_seconds` (default
        :data:`_CLOSE_TIMEOUT_SECONDS`, configurable via the constructor /
        :meth:`from_config`) rather than forever. A worker that is merely
        slow still gets that whole window to answer — the task itself is
        never cancelled by the bound, only *this call's observation of it*
        stops, so a slow-but-finite close keeps running to completion behind
        the scenes exactly as it would without a bound. A worker that never
        answers at all leaves the task not ``done()`` when the bound
        expires; this call then hands off to :meth:`_quarantine_connection`
        with that same task already installed in
        :attr:`_quarantine_close_task`, so quarantine's own coordination
        (above) sees a physical close already in flight and defers to it
        rather than starting a second one — an expired bound never causes a
        second physical close, whether this is the first ``close()`` on this
        store or a later one piggybacking on an earlier expiry. The store is
        left terminally unusable either way (the same
        :class:`~engrava.domain.exceptions.ConnectionQuarantinedError` every
        other quarantine path raises, not a sibling state of its own), because the
        worker's last operation never reported and the connection's true
        state is unknown from here. This call itself raises that same error
        once the hand-off completes — unless a cancellation of this call's
        own await was already pending (from the flush above, or from
        draining the task), which outranks a *discovered* expiry exactly as
        it outranks a discovered close failure elsewhere in this method: the
        expiry is logged instead, and the pending cancellation is what
        propagates.

        **Bounding this wait does not bound what happens after this method
        returns.** A genuinely wedged worker leaves its thread running
        indefinitely even after this method has abandoned the wait and
        raised :class:`ConnectionQuarantinedError`. aiosqlite creates the
        worker thread without a ``daemon`` argument, so the thread takes the
        daemon status of the thread that opened the connection; a live
        non-daemon thread is what keeps a Python process from exiting. That
        is not something this method, or any bound it applies, can fix; see
        ``docs/deployment.md`` for what a caller can do about it.

        Raises:
            ConnectionQuarantinedError: When this call's own wait for the
                worker exceeds :attr:`_close_timeout_seconds` before a
                cancellation of this call does. On a caller-managed store
                that is the wait for the close a quarantine started. The
                store is unusable from this point on regardless of whether
                the worker eventually does answer.
            CorruptRecordError: When the access-buffer flush (an overridable
                method), or the close of an owned embedding provider, read a
                damaged stored record. The close itself still ran; a
                cancellation, if one was pending, outranks it.

        """
        # A cancellation during the flush must not skip the close below --
        # that would strand the connection's worker thread exactly like
        # an uncaught error would, contradicting this method's own "a flush
        # failure never blocks the close" promise (a cancellation is a kind
        # of failure too). Caught here and re-raised only once the close
        # below has actually run, mirroring
        # :meth:`EngravaManager.close_all`: every required cleanup step
        # still runs, and the cancellation is deferred, never discarded.
        pending_cancellation: asyncio.CancelledError | None = None
        # The flush is an overridable method, so it can read a damaged record. That is
        # a store-integrity error: the close below still runs, then it is raised.
        pending_corrupt_record: CorruptRecordError | None = None
        database_phase_done = False
        interrupted = False
        # No background flush starts from here on; one already running is waited for below.
        self._access_flush_closing = True
        try:
            if self._access_tracking_enabled:
                try:
                    # Bounded on the same budget as the physical close below --
                    # this also awaits the worker directly (via ``_write_lock``
                    # + ``self._db.executemany``), so an unresponsive worker
                    # would otherwise hang here before the close-task bound is
                    # ever reached, defeating it for every store with access
                    # tracking on. A timeout is just another flush failure to
                    # this call: caught by the same ``except Exception`` below,
                    # exactly as "a flush failure never blocks the close"
                    # already promises, since the buffered counts are
                    # documented best-effort telemetry a lost flush self-heals
                    # from -- there is nothing here worth preserving in the
                    # background the way the physical close is preserved.
                    await self._flush_access_buffer_for_close()
                except asyncio.CancelledError as exc:
                    pending_cancellation = exc
                except CorruptRecordError as error:
                    pending_corrupt_record = error
                except Exception:  # noqa: BLE001
                    logger.debug("access-buffer flush on close failed; counts are best-effort")
            # A caller-managed store joins only: it never starts a physical close of its
            # own, so it enters this block only for a close a quarantine already started.
            if self._owns_connection or self._quarantine_close_task is not None:
                task, is_new_task = self._resolve_close_task()
                cancel_error = await self._drain_shielded(
                    task, timeout_seconds=self._close_timeout_seconds
                )
                pending_cancellation = await self._finish_close_wait(
                    task,
                    is_new_task=is_new_task,
                    cancel_error=cancel_error,
                    pending_cancellation=pending_cancellation,
                )
            database_phase_done = True
        except (KeyboardInterrupt, SystemExit):
            # An interrupt outranks everything cleanup finds: it propagates as it is,
            # and the provider close below runs first.
            interrupted = True
            raise
        finally:
            # After the physical close, also when it failed or quarantined, and also when
            # the flush before it was interrupted: an owned provider is closed whatever
            # became of the connection.
            provider_close = await self._close_owned_provider(
                database_failed=not database_phase_done, interrupted=interrupted
            )
        pending_cancellation, pending_corrupt_record = await provider_close.join(
            pending_cancellation, pending_corrupt_record
        )
        if pending_cancellation is not None:
            raise pending_cancellation
        if pending_corrupt_record is not None:
            raise pending_corrupt_record

    async def _flush_access_buffer_for_close(self) -> None:
        """Run the flush phase of :meth:`close` inside one ``close_timeout_seconds`` deadline.

        The deadline covers the wait for a background flush already in flight and
        this call's own flush; the flush gets what is left and is skipped when
        nothing is. A background flush that has drained the buffer is not
        cancelled before the deadline, because a cancelled flush rolls its batch
        back and the drained entries are not restored; at the deadline it is
        cancelled and the close goes on.

        A cancellation of this call during the wait is deferred: the background
        flush is still joined, within the deadline and then within one more
        ``close_timeout_seconds`` for the rollback of a flush cancelled at the
        deadline, and the cancellation is raised afterwards. If the rollback does
        not settle in that time the store is quarantined, so that the flush's
        unwind meets the quarantine proxy and never a closed connection.

        Raises:
            asyncio.CancelledError: If this call is cancelled.
            TimeoutError: If this call's own flush outlasts what is left of the
                deadline.

        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._close_timeout_seconds
        background = self._access_flush_task
        cancellation: asyncio.CancelledError | None = None
        if background is not None and not background.done():
            # The join is shielded from a cancellation of this call: abandoning it would
            # let the physical close run under a flush that is still writing. The
            # cancellation is kept and raised once the flush is settled.
            cancellation = await self._drain_shielded(
                background, timeout_seconds=self._close_timeout_seconds
            )
            if not background.done():
                background.cancel()
                # The cancelled flush rolls its batch back; wait for that under the
                # recovery bound, so that no unwind runs against a closed connection.
                recovered = await self._drain_shielded(
                    background, timeout_seconds=self._close_timeout_seconds
                )
                cancellation = recovered if recovered is not None else cancellation
                if not background.done():
                    await self._quarantine_connection(
                        "the background access-buffer flush could not settle its rollback"
                    )
        if cancellation is not None:
            raise cancellation
        remaining = deadline - loop.time()
        # A store quarantined before this call still runs its own flush, as before. The
        # quarantine above leaves nothing of the deadline, so no flush follows it.
        if remaining > 0:
            await asyncio.wait_for(self.flush_access_buffer(), timeout=remaining)

    async def _close_owned_provider(
        self, *, database_failed: bool, interrupted: bool = False
    ) -> _ProviderClose:
        """Close the embedding provider this store resolved from configuration, if it did.

        A provider the caller passed in is never closed here. The close is bounded by
        :attr:`_close_timeout_seconds` and shielded from the caller's cancellation, by the
        rule in :func:`~engrava.infrastructure.sqlite.core._cleanup._close_provider`, which
        the failed open and the CLI's ``restore`` use too.

        Args:
            database_failed: Whether the database phase of :meth:`close` ended in an
                exception that is propagating. Then a damaged record the provider close met
                is logged, not returned, and a cancellation that arrived while it was
                awaited, or while that record was logged, is raised, since it outranks any
                error cleanup finds.
            interrupted: Whether that exception is a ``KeyboardInterrupt`` or a
                ``SystemExit``. It outranks a cancellation, so none is raised over it.

        Returns:
            What the close left for :meth:`close` to act on.

        Raises:
            asyncio.CancelledError: Per *database_failed*.

        """
        if not self._owns_embedding_provider:
            return _ProviderClose()
        outcome = await _close_provider(
            self._embedding_provider, timeout_seconds=self._close_timeout_seconds
        )
        if database_failed:
            cancellation = await outcome.log_corrupt_record()
            if cancellation is not None and not interrupted:
                raise cancellation
        return outcome

    def _resolve_close_task(self) -> tuple[asyncio.Task[None], bool]:
        """Return the physical-close task for this call to drain.

        Reuses :attr:`_quarantine_close_task` when a physical close is
        already in flight -- started by a concurrent quarantine, or by a
        prior ``close()`` call this one is piggybacking on -- rather than
        ever starting a second, independent close on the same connection
        (see :meth:`close` for why two concurrent closes on the pinned
        aiosqlite version can leave a caller's future unresolved forever).
        Only when nothing is in flight yet does this start the real,
        non-quarantined close and install it.

        Returns:
            The task to drain, and whether this call is the one that just
            created it (``True``) versus piggybacking on one that already
            existed (``False``) -- :meth:`_finish_close_wait` uses this to
            decide whether the task's outcome is actionable to this caller.

        """
        existing_task = self._quarantine_close_task
        if existing_task is not None:
            return existing_task, False
        task = asyncio.ensure_future(self._db.close())
        self._quarantine_close_task = task
        return task, True

    async def _finish_close_wait(
        self,
        task: asyncio.Task[None],
        *,
        is_new_task: bool,
        cancel_error: asyncio.CancelledError | None,
        pending_cancellation: asyncio.CancelledError | None,
    ) -> asyncio.CancelledError | None:
        """Interpret one drain of the physical-close task and act on it.

        The state transition in outcome 1 always happens when the bound has
        expired, regardless of any cancellation -- cancellation precedence
        (outcomes 1 and 2) only decides which exception ultimately
        propagates, never whether the store gets quarantined. Three
        outcomes, most-authoritative first for that reason:

        1. **The bound expired before the worker answered** (``task`` still
           not ``done()``): quarantines via :meth:`_abandon_expired_close`
           (never a second physical close -- see that method) unconditionally,
           whether or not a cancellation is also pending -- including a
           cancellation of *this call's own await while draining the task*
           (``cancel_error``), which does not short-circuit the quarantine.
           Then either raises
           :class:`~engrava.domain.exceptions.ConnectionQuarantinedError`, or,
           if a cancellation was already pending -- ``cancel_error`` from
           draining just now, or ``pending_cancellation`` deferred earlier in
           :meth:`close` (the access-buffer flush), ``cancel_error`` preferred
           when both are set -- only logs the expiry and returns that
           cancellation instead.
        2. **The task finished within the bound, but this call's own await
           was cancelled while draining it** (``cancel_error`` set): returned
           as the new ``pending_cancellation`` -- it outranks whatever the
           task itself resolved to. When this call created the task, that
           outcome is still observed (a failure is logged, never raised),
           so it is not reported as an unretrieved task exception.
        3. **The task finished within the bound, with no cancellation of this
           call's own drain**: a genuine outcome is surfaced only when this
           call is the one that created the task (``is_new_task``) -- a
           piggybacked task's outcome is never actionable to this caller.

        Args:
            task: The physical-close task that was just drained.
            is_new_task: Whether this call created ``task`` itself, per
                :meth:`_resolve_close_task`.
            cancel_error: Whatever :meth:`_drain_shielded` returned for this
                drain.
            pending_cancellation: Any cancellation already deferred earlier
                in :meth:`close` (the access-buffer flush).

        Returns:
            The cancellation that should ultimately propagate from
            :meth:`close`, if any.

        Raises:
            ConnectionQuarantinedError: Per outcome 1 above.

        """
        if not task.done():
            # The bound expired before the worker answered -- slow or
            # genuinely wedged, this call cannot tell which and does not
            # need to. See close()'s own docstring for why this always
            # quarantines (never a second physical close) and raises the
            # same error every other quarantined path already raises.
            # This runs even when `cancel_error` is set: `_drain_shielded`
            # re-shields and keeps waiting out its own bound on a
            # cancellation of our await, so a cancelled drain and a genuine
            # expiry can coincide -- cancellation only decides which
            # exception propagates next, never whether this transition
            # happens.
            await self._abandon_expired_close(task)
            propagating_cancellation = (
                cancel_error if cancel_error is not None else pending_cancellation
            )
            if propagating_cancellation is None:
                raise ConnectionQuarantinedError(
                    self._quarantine_reason
                    or f"close() did not complete within {self._close_timeout_seconds:.1f}s"
                )
            logger.warning(
                "close() exceeded its %.1fs bound while a cancellation was "
                "already pending; the store is now quarantined",
                self._close_timeout_seconds,
            )
            return propagating_cancellation
        if cancel_error is not None:
            if is_new_task:
                # The cancellation outranks the outcome, but this call owns
                # the task, so nobody else will ever retrieve a failure from
                # it: observe it (log, never raise) instead of leaving it to
                # be reported as an unretrieved task exception.
                self._log_close_failure_over_pending_cancellation(task)
            return cancel_error
        if is_new_task:
            # This is the real, non-quarantined close -- unlike the
            # piggyback case, its own outcome is actionable, so it is
            # surfaced (not discarded): a clean close returns None, an
            # ordinary failure or an independent cancellation of the task
            # itself both raise via result().
            if pending_cancellation is None:
                task.result()
            else:
                # A cancellation was already deferred above (from the
                # flush) -- see :meth:`_log_close_failure_over_pending_cancellation`
                # for the rule this follows.
                self._log_close_failure_over_pending_cancellation(task)
        # else: piggybacking on a task that finished within this call's own
        # bound -- outcome discarded.
        return pending_cancellation

    async def __aenter__(self) -> Self:
        """Enter the async context manager.

        Returns:
            This store instance.

        """
        return self

    async def __aexit__(self, *exc: object) -> None:
        """Exit the async context manager and close if owned.

        When the ``async with`` body already raised, that is what the
        caller needs to see, so a failure from :meth:`close` here is
        secondary: logged rather than allowed to replace it, the same rule
        :func:`_close_quietly` applies to a bare ``await conn.close()``
        during cleanup, applied here to :meth:`close` itself since this
        call has no raw connection of its own to route through that
        helper. A cancellation reaching this ``__aexit__`` call is a
        distinct signal, not a mere close failure, and is never swallowed.
        On a clean exit (no exception from the body), a close failure is
        not secondary to anything -- it is the only error there is, so it
        propagates normally. A damaged stored record met by the close
        (``close()`` is overridable) is logged by its fixed text alone while the
        body's exception is propagating, and propagates on a clean exit.

        Args:
            *exc: Exception info (type, value, traceback).

        """
        if exc[1] is None:
            await self.close()
            return
        try:
            await self.close()
        except asyncio.CancelledError:
            raise
        except CorruptRecordError as error:
            # The body's exception still wins. A damaged record the close met is
            # reported by its fixed text alone: no ``exc_info``, no stored text.
            logger.warning(
                "Error closing connection in __aexit__ while the context "
                "body's exception was propagating: %s",
                str(error),
            )
        except Exception as close_exc:  # noqa: BLE001
            logger.warning(
                "Error closing connection in __aexit__ while the context "
                "body's exception was propagating: %s; stack (file:line in function, "
                "not a full exception-chain rendering):\n%s",
                _describe_for_log(close_exc),
                _frame_only_stack(close_exc),
            )

    @staticmethod
    def _require_provider_to_match_vector_dimension(
        *,
        backend_name: str,
        embedding_dimension: int,
        provider: EmbeddingProviderProtocol | None,
    ) -> None:
        """Refuse a sqlite-vec dimension that differs from the provider's.

        The ``vec0`` table is built with the configured dimension, so a provider
        that declares another width would fail on its first write. This turns
        that into a configuration error at open, before anything is written. The
        NumPy backend ignores the configured dimension, so nothing is checked for
        it; neither is anything checked when there is no provider, the provider
        declares no public ``dimension`` (a protocol breach that surfaces where
        the core reads the member), or the provider does not know its dimension
        yet (:class:`EmbeddingDimensionUnknownError`, as a provider built from a
        configuration file without a ``dimension`` raises until its first
        embedding): there is nothing declared to compare, and the first write is
        checked against the index instead. Any other failure reading the
        dimension propagates, including a contract error raised by a
        ``dimension`` property that exists.

        Args:
            backend_name: The vector backend the configuration asks for.
            embedding_dimension: The dimension the ``vec0`` table is built with.
            provider: The store's embedding provider, if any.

        Raises:
            ConfigError: When the backend is ``sqlite-vec`` and the provider's
                declared ``dimension`` differs from *embedding_dimension*. The
                message names both.

        """
        if (
            provider is None
            or not isinstance(backend_name, str)
            or own_str(backend_name) != "sqlite-vec"
        ):
            return
        provider_dimension = _provider_dimension_if_declared(provider)
        if provider_dimension is None:
            return
        if provider_dimension != embedding_dimension:
            msg = (
                f"The sqlite-vec vector index is configured for dimension "
                f"{embedding_dimension}, but embedding provider "
                f"{type(provider).__name__!r} declares dimension {provider_dimension}. "
                f"Set the vector dimension (extensions.vector.dimension) to "
                f"{provider_dimension}, or use the numpy backend."
            )
            raise ConfigError(msg)

    async def _configure_vector_backend(
        self,
        *,
        backend_name: str,
        embedding_dimension: int,
        budget: ContentionBudget | None = None,
    ) -> None:
        """Configure the requested vector backend with graceful fallback.

        Args:
            backend_name: Backend identifier from config.
            embedding_dimension: Expected embedding vector dimension.
            budget: The open's contention budget, what is left of it after the
                schema upgrade. The sqlite-vec backend waits under it for a busy
                database: for the read that tells whether the database counts index
                currency and, when it does, for the write lock taken to make the
                index current; ``None`` gives them a budget of their own.

        Raises:
            WriteContentionError: When a peer holds the database busy past the
                budget while the sqlite-vec backend is configured.

        """
        backend_handlers: dict[str, Callable[[int], Coroutine[Any, Any, None]]] = {
            "numpy": self._configure_numpy_vector_backend,
            "sqlite-vec": functools.partial(
                self._configure_sqlite_vec_vector_backend, budget=budget
            ),
        }
        # Which handler runs is decided by ``__hash__`` / ``__eq__`` on the name,
        # so a ``str`` subclass can read as one backend everywhere it is checked
        # and select the other here. Both entry points reach this line — the
        # config, which validates the name, and the manager, which does not — so
        # the choke point owns the text rather than either of them.
        if not isinstance(backend_name, str):
            msg = "vector_backend must be a string"
            raise ConfigError(msg)
        await backend_handlers[own_str(backend_name)](embedding_dimension)

    async def _configure_numpy_vector_backend(self, embedding_dimension: int) -> None:
        """Use the default numpy brute-force vector search backend.

        Args:
            embedding_dimension: Expected embedding vector dimension.

        """
        del embedding_dimension
        self._vector_backend = None

    async def _configure_sqlite_vec_vector_backend(
        self, embedding_dimension: int, *, budget: ContentionBudget | None = None
    ) -> None:
        """Configure the sqlite-vec backend when the extension is available.

        Falls back to numpy when the extension cannot be loaded.

        Args:
            embedding_dimension: Expected embedding vector dimension.
            budget: The contention budget that the read telling whether the
                database counts index currency, and taking and ending the write
                lock of the index preparation, wait under; see
                :meth:`_configure_vector_backend`. A wait SQLite makes inside that
                unit once the lock is held uses the connection's own busy timeout
                and is not charged. ``None`` gives it a budget of its own. The busy
                timeout the budget cut is put back when this returns, whichever way
                it ends.

        Raises:
            WriteContentionError: When a peer holds the database busy past the
                budget. The store never falls back to the mode that does not count
                index currency because of contention.

        """
        from engrava.infrastructure.sqlite.vector_sqlite_vec import (  # noqa: PLC0415
            SqliteVecSearchBackend,
            load_sqlite_vec,
        )

        loaded = await load_sqlite_vec(self._db)
        if not loaded:
            logger.warning("sqlite-vec requested but unavailable — using numpy fallback")
            self._vector_backend = None
            return

        waiting = budget if budget is not None else ContentionBudget()
        try:
            backend = SqliteVecSearchBackend(
                embedding_dimension, tracked=await self._tracks_vector_index_currency(waiting)
            )
            await backend.prepare_index(self._db, waiting)
        finally:
            await waiting.restore()
        self._vector_backend = backend

    async def _configure_vector_backend_without_index(
        self,
        *,
        backend_name: str,
        embedding_dimension: int,
        budget: ContentionBudget | None = None,
    ) -> None:
        """Configure the vector backend and leave its sqlite-vec index uncreated and unfilled.

        Used only by ``engrava restore --clear --re-embed`` on a service, which creates and
        fills the index itself from the replacement corpus inside its restore transaction:
        the old corpus may have another width, and building the index from it at open would
        fail before the replacement is written. Every other open goes through
        :meth:`_configure_vector_backend`. The NumPy backend has no index and is configured
        as there. When sqlite-vec cannot be loaded the backend stays ``None``, as there.

        Args:
            backend_name: Backend identifier from config.
            embedding_dimension: Expected embedding vector dimension.
            budget: The open's contention budget, for the read that tells whether the
                database counts index currency.

        Raises:
            ConfigError: When *backend_name* is not a string.
            WriteContentionError: When a peer holds the database busy past the budget.

        """
        if not isinstance(backend_name, str):
            msg = "vector_backend must be a string"
            raise ConfigError(msg)
        if own_str(backend_name) != "sqlite-vec":
            await self._configure_vector_backend(
                backend_name=backend_name, embedding_dimension=embedding_dimension, budget=budget
            )
            return
        from engrava.infrastructure.sqlite.vector_sqlite_vec import (  # noqa: PLC0415
            SqliteVecSearchBackend,
            load_sqlite_vec,
        )

        if not await load_sqlite_vec(self._db):
            logger.warning("sqlite-vec requested but unavailable — using numpy fallback")
            self._vector_backend = None
            return
        waiting = budget if budget is not None else ContentionBudget()
        try:
            self._vector_backend = SqliteVecSearchBackend(
                embedding_dimension, tracked=await self._tracks_vector_index_currency(waiting)
            )
        finally:
            await waiting.restore()

    async def _tracks_vector_index_currency(self, budget: ContentionBudget | None = None) -> bool:
        """Say whether the vector backend of this store counts and checks index currency.

        Two conditions must hold, and both are read once per store: this class
        declares that its write paths keep the index current
        (:attr:`_KEEPS_VECTOR_INDEX_CURRENT`), and the database carries both
        counters. A database without them (one that has not been migrated)
        leaves the backend untracked, and so does a class without the
        declaration, even on a database that carries them.

        **Contention never decides this.** The counters are absent when the
        ``_metadata`` table is not in the catalog or does not hold both keys, and only
        then. The read is a single transaction-free attempt, issued again under
        *budget* while the database is busy, so a store whose counters exist is never
        taken for one that has none because a peer held the file for a moment.

        Args:
            budget: The open's contention budget. ``None`` reads once, and a busy
                database raises ``sqlite3.OperationalError``.

        Returns:
            ``True`` when the backend is to run tracked.

        Raises:
            WriteContentionError: When *budget* is spent and the database is still
                busy.
            sqlite3.OperationalError: For a busy database when no *budget* is given,
                and for any other failure of the read.

        """
        from engrava.infrastructure.sqlite.vector_sqlite_vec import (  # noqa: PLC0415
            _EMBEDDING_GENERATION_KEY,
            _VECTOR_INDEX_GENERATION_KEY,
        )

        if not type(self)._KEEPS_VECTOR_INDEX_CURRENT:  # noqa: SLF001
            return False

        async def _counters_are_there() -> bool:
            cursor = await self._db.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = '_metadata'"
            )
            if await cursor.fetchone() is None:
                return False
            cursor = await self._db.execute(
                "SELECT COUNT(*) FROM _metadata WHERE key IN (?, ?)",
                (_EMBEDDING_GENERATION_KEY, _VECTOR_INDEX_GENERATION_KEY),
            )
            row = await cursor.fetchone()
            return row is not None and int(row[0]) == 2  # noqa: PLR2004 -- both counters

        if budget is None:
            return await _counters_are_there()
        return await budget.run(VECTOR_INDEX_SETUP_STEP, _counters_are_there, db=self._db)

    # ------------------------------------------------------------------
    # Schema bootstrap (standalone usage)
    # ------------------------------------------------------------------

    async def ensure_schema(self) -> None:
        """Create core tables if they don't already exist.

        **Write-lock classification: deliberately outside `_write_lock`,
        bucket 2 — schema bootstrap, not a guarded runtime write path.**
        Every write this method performs directly, or reaches through the
        schema migrator's ``_run_pending_core_migrations`` / ``_core_migration_steps`` /
        each ``_migrate_core_v*_to_v*`` step / ``_rebuild_fts_index`` /
        ``_recreate_child_tables_with_fk_atomically`` and the three
        ``_recreate_*_with_fk`` helpers it calls / ``_purge_orphan_children``
        / the ``PRAGMA user_version`` stamps, is schema DDL (plus, in a
        handful of migrations, a one-time data backfill tied to that DDL) run
        while the store is being opened — before ``ensure_schema`` returns,
        the schema this store depends on for every other guarded write does
        not yet reliably exist, so no concurrent guarded write can be
        meaningfully in flight yet. This is a property of *when* these calls
        happen (once, at open, awaited to completion before the store is
        handed to any other caller), not a habit — engrava does not support
        calling ``ensure_schema`` concurrently with itself or with guarded
        writes on the same instance, and nothing about ``_write_lock`` would
        make that safe even if it held it (schema DDL under a data-row lock
        is a different problem this lock does not solve). See
        ``docs/deployment.md`` for the "open once, then share" contract this
        relies on.

        Applies the full ``schema_core.sql`` (including the FTS5 virtual table
        and sync triggers) only when the database predates the
        migration-ladder floor **and no core table holds a row yet** (see
        :meth:`CoreSchemaMigrator._has_any_core_table` — this is row presence, not mere table
        existence, so an empty table an interrupted bootstrap left behind
        does not itself count as "populated") — a sub-floor database that
        already has a populated core table refuses instead (see
        :class:`SchemaVersionError`). Before that script runs, whichever core
        tables already exist there (necessarily still empty, or the refusal
        above already fired) are also checked against it (see
        :meth:`CoreSchemaMigrator._existing_core_tables_match_bootstrap_shape`): one already
        carrying an older shape the script's ``CREATE ... IF NOT EXISTS``
        statements would leave untouched is refused up front, before
        anything is written, rather than only discovered after a stamp the
        script's own last statement already committed. A database at or
        above the floor is upgraded incrementally through the ordered
        core-migration registry (see :meth:`CoreSchemaMigrator._core_migration_steps`) up to the
        head version (:data:`CORE_SCHEMA_HEAD_VERSION`). A database stamped
        **above** head also refuses rather than silently skipping every
        migration step and opening as though it were current.

        After core schema creation or upgrade, probes for the ``thought_fts``
        table and then runs any pending extension schema migrations for each
        manifest supplied via the ``manifests`` constructor parameter.

        **Several processes may open one database at once.** The bootstrap,
        every core migration step and every extension migration decide under
        the write lock, from a state read after it was taken, so two openers
        of an older database both succeed and every step runs once: the one
        that takes the lock migrates, the other waits and finds the work done.
        Waiting for a peer's lock is bounded by one cumulative budget per open
        (60 seconds, counting the time spent in the factory's connection
        setup, and including the time SQLite itself waits inside one
        statement: each attempt's ``PRAGMA busy_timeout`` is cut to what is
        left of the budget, and the connection's own value is put back when
        this call ends); a peer that holds the lock past it makes the open raise
        :class:`~engrava.domain.exceptions.WriteContentionError` naming the
        step, with nothing left open, and a later open converges. SQLite gives
        no fairness between waiters, so a peer that takes the lock again and
        again can use the budget up across several steps of one open.

        Raises:
            SchemaVersionError: When the database is a sub-floor schema with
                a populated core table this build cannot bootstrap, is a
                sub-floor schema whose zero-row core tables already exist
                under an older shape the bootstrap script would leave
                untouched, or is stamped newer than this build's head
                version.
            WriteContentionError: When a peer holds the write lock past the
                open's contention budget.

        """
        # One contention budget covers the whole open. The factory starts it
        # before its connection setup; a store built directly starts it here.
        budget = self._open_budget if self._open_budget is not None else ContentionBudget()
        self._open_budget = budget
        try:
            await self._migrator.ensure_core()
            self._candidate_columns_sql = None
            self._edge_columns_sql = None
            self._payload_codec = None

            # Ensure referential integrity is enforced for the lifetime of this
            # connection. SQLite ships with foreign_keys=OFF by default, so any
            # caller that constructs SqliteEngravaCore directly (rather than via
            # the from_config factory) would otherwise miss FK enforcement even
            # though the schema declares the constraints (core-12).
            await self._db.execute("PRAGMA foreign_keys=ON")

            # A read outside any transaction, retried under the open's budget
            # when a peer's lock makes it meet ``SQLITE_BUSY``.
            await budget.run(SCHEMA_SETUP_STEP, self._probe_fts, db=self._db)

            # Apply extension schema migrations.
            if self._manifests:
                from engrava.infrastructure.sqlite.extension_migrations import (  # noqa: PLC0415
                    ExtensionMigrationRunner,
                )

                runner = ExtensionMigrationRunner(budget)
                for _manifest in self._manifests:
                    await runner.apply_pending(_manifest, self._db)
        finally:
            self._open_budget = None
            # The open is over, whichever way it ended: the connection's own
            # busy timeout, which the budget cut while it waited, comes back.
            await budget.restore()

    async def _probe_fts(self) -> None:
        """Detect whether the ``thought_fts`` FTS5 table exists.

        Sets ``_fts_available`` to ``True`` when the virtual table is
        present, ``False`` otherwise.  Called once during schema bootstrap
        to avoid repeated introspection on every ``search_fts()`` call.
        """
        cursor = await self._db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='thought_fts'"
        )
        self._fts_available = (await cursor.fetchone()) is not None
        self._fts_probed = True

    async def _identify_orphan_endpoint(self, edge: EdgeRecord) -> tuple[str, str]:
        """Return the offending ``(column, referenced_id)`` pair after a FK reject.

        SQLite reports a generic "FOREIGN KEY constraint failed" without
        naming the column or value. The endpoints are checked in left-
        to-right order (``from_thought_id`` first); when both endpoints
        are missing the function reports the first one — sufficient
        signal for callers, and consistent with how SQLite itself
        reports a single constraint violation per row.
        """
        if not await self._thought_exists(edge.from_thought_id):
            return "from_thought_id", edge.from_thought_id
        return "to_thought_id", edge.to_thought_id

    async def _thought_exists(self, thought_id: str) -> bool:
        """Return ``True`` when a thought with ``thought_id`` is persisted."""
        cursor = await self._db.execute(
            "SELECT 1 FROM thought WHERE thought_id = ? LIMIT 1",
            (thought_id,),
        )
        return await cursor.fetchone() is not None

    # ------------------------------------------------------------------
    # Embedding model immutability
    # ------------------------------------------------------------------

    async def _ensure_embedding_model_lock(
        self, model_name: str, dimension: int, *, commit: bool = True
    ) -> None:
        """Lock the embedding model on first ``store_embedding()``, verify on every call.

        On first call (no ``embedding_model_name`` in ``_metadata``), writes
        the model name, dimension, and — only when the active provider
        applies a non-empty ``document_prefix`` — the deterministic
        fingerprint of that prefix and the ``query_prefix`` the corpus is
        built to pair with. On this and every later call, the stored values
        are read back and compared against the arguments — there is no
        instance-level cache that lets a later call skip the comparison, so a
        store instance that is handed a different model, dimension, or
        document prefix on a later call is refused just as reliably as one
        constructed fresh with the mismatched provider.

        The document-prefix fingerprint is part of the *corpus identity*:
        changing the ``document_prefix`` changes what every stored vector
        would be, so it must trigger a re-embed via
        :class:`EmbeddingModelMismatchError`. The ``query_prefix`` does not
        change stored vectors, so it is recorded for pairing but is verified
        separately at search time (see :meth:`_ensure_query_prefix_pairs`),
        never here.

        Empty prefixes (the default) write nothing extra, so ``_metadata``
        carries no extra key and an unprefixed store never false-trips the
        lock.

        ``model_name == CENTROID_MODEL_NAME`` is exempt from all of the
        above: a REFLECTION centroid is a computed mean of member vectors,
        not something a configured embedding provider produced, so its
        sentinel tag is bookkeeping rather than a corpus identity. It must
        never be compared against the locked identity, and it must never
        itself lock the corpus identity either — including the edge case
        where a centroid write happens to be the very first
        ``store_embedding()`` call ever made on a store.

        **The first-call identity write is committed here only when
        ``commit`` is true.** ``verify_embedding_model`` wants exactly that:
        it establishes identity on an empty corpus on its own account,
        independent of any write, so its call keeps the default and this
        method ends with :meth:`_maybe_commit`. That call commits
        immediately unless the caller already has a
        :meth:`suspend_auto_commit` window open on this task, in which case
        the write joins that window's transaction and only becomes durable
        when the outer window's own exit commits it. ``store_embedding``
        wants the opposite — its call passes
        ``commit=False`` and makes the identity write itself, from inside
        the same :meth:`_write_readback_savepoint` span as the base/vec0
        write it exists to gate: a rejected first vector (wrong dimension,
        an invalid owner) then unwinds the identity write along with it,
        instead of leaving a wrongly-locked identity behind for a corrected
        retry to fail against.

        Args:
            model_name: Model identifier from the current provider.
            dimension: Vector dimensionality from the current provider.
            commit: Whether the first-call identity write commits on its own
                account. ``True`` (the default, used by
                ``verify_embedding_model``) calls :meth:`_maybe_commit`,
                which commits immediately unless a caller's own
                :meth:`suspend_auto_commit` window is already open, in
                which case the commit is deferred to that window's exit.
                ``False`` (used by
                ``store_embedding``) leaves the write pending for the
                caller's own enclosing savepoint/commit to resolve, so it
                rolls back together with a failed write it was meant to
                gate rather than surviving it.

        Raises:
            EmbeddingModelMismatchError: When the configured model, its
                dimension, or its ``document_prefix`` fingerprint differs
                from the one stored in ``_metadata``.

        """
        if model_name == CENTROID_MODEL_NAME:
            # Bookkeeping tag, not a provider identity: skip the comparison
            # and the metadata write in both directions.
            return

        # Held for this whole method, not just by callers that happen to
        # already have it: ``store_embedding`` holds it for its entire body
        # (a free re-entrant no-op here), but ``verify_embedding_model`` — a
        # public entry point — does not, and without the lock two concurrent
        # first-callers could both see no stored model and both write the lock
        # row.
        async with self._write_lock:
            # Ensure _metadata table exists (idempotent).
            await self._migrator.migrate_core_v4_to_v5()

            _query_prefix, document_prefix = _role_prefixes(self._embedding_provider)
            active_fingerprint = _document_prefix_fingerprint(document_prefix)

            cursor = await self._db.execute(
                "SELECT value FROM _metadata WHERE key = 'embedding_model_name'"
            )
            row = await cursor.fetchone()

            if row is None:
                # First embedding -- lock the model. The identity rows are one
                # implicit write: a cancellation settled on any of them leaves
                # none of the rows behind when this call owns the transaction.
                recovery = self._new_recovery()
                owns_transaction = not self._db.in_transaction and not self._skip_auto_commit
                identity = [
                    ("embedding_model_name", model_name),
                    ("embedding_dimension", str(dimension)),
                    # Only a non-empty document prefix records a fingerprint -- an
                    # unprefixed corpus gets no extra _metadata key.
                    *(
                        [(_METADATA_DOCUMENT_PREFIX_FINGERPRINT, active_fingerprint)]
                        if active_fingerprint is not None
                        else []
                    ),
                    *([(_METADATA_QUERY_PREFIX, _query_prefix)] if _query_prefix else []),
                ]
                for key, value in identity:
                    await self._run_implicit_write(
                        recovery,
                        functools.partial(
                            self._db.execute,
                            "INSERT OR REPLACE INTO _metadata (key, value) VALUES (?, ?)",
                            (key, value),
                        ),
                        unit="ensure_embedding_model_lock",
                        what="INSERT",
                        owns_transaction=owns_transaction,
                    )
                if commit:
                    await self._maybe_commit()
            else:
                stored_model = row["value"]
                dim_cursor = await self._db.execute(
                    "SELECT value FROM _metadata WHERE key = 'embedding_dimension'"
                )
                dim_row = await dim_cursor.fetchone()
                stored_dimension = int(dim_row["value"]) if dim_row else 0

                fp_cursor = await self._db.execute(
                    "SELECT value FROM _metadata WHERE key = ?",
                    (_METADATA_DOCUMENT_PREFIX_FINGERPRINT,),
                )
                fp_row = await fp_cursor.fetchone()
                stored_fingerprint = fp_row["value"] if fp_row else None

                if (
                    stored_model != model_name
                    or stored_dimension != dimension
                    or stored_fingerprint != active_fingerprint
                ):
                    raise EmbeddingModelMismatchError(
                        stored_model=self._describe_corpus_model(stored_model, stored_fingerprint),
                        configured_model=self._describe_corpus_model(
                            model_name, active_fingerprint
                        ),
                        stored_dimension=stored_dimension,
                        configured_dimension=dimension,
                    )

    @staticmethod
    def _describe_corpus_model(model_name: str, fingerprint: str | None) -> str:
        """Render a model identity that includes any document-prefix fingerprint.

        Keeps the plain model name for an unprefixed corpus (matching the
        value stored in ``_metadata``) and appends a short fingerprint tag
        when a document prefix is active, so a prefix-only mismatch produces a
        self-explanatory error rather than two identical model names.

        Args:
            model_name: The embedding model identifier.
            fingerprint: The document-prefix fingerprint, or ``None`` when no
                document prefix is active.

        Returns:
            The model name, suffixed with the document-prefix fingerprint when
            one is present.

        """
        if fingerprint is None:
            return model_name
        return f"{model_name}+doc_prefix:{fingerprint[:12]}"

    async def _ensure_query_prefix_pairs(self) -> None:
        """Verify the active query prefix pairs with the stored corpus.

        For an asymmetric model the query must be embedded with the
        ``query_prefix`` the corpus was built to pair with. Because the query
        prefix does not change any stored vector, a query-only change never
        forces a re-embed — but a *divergent* active query prefix would
        silently degrade ranking, so it is surfaced loudly here at search
        time. Empty prefixes map to no stored key, so an unprefixed store or
        a symmetric provider never trips this check.
        Until the corpus has locked an embedding model (its first stored
        embedding), there is nothing to pair against, so the check is a
        no-op — searching a not-yet-populated store with a query prefix
        configured never trips.

        Raises:
            EmbeddingQueryPrefixMismatchError: When the provider's active
                ``query_prefix`` differs from the one the corpus records.

        """
        active_query_prefix, _document_prefix = _role_prefixes(self._embedding_provider)

        # No corpus locked yet (no embedding ever stored) → there is no
        # recorded pairing to diverge from, so a configured query prefix on an
        # empty store must not false-trip. Pairing is meaningful only once a
        # corpus exists.
        lock_cursor = await self._db.execute(
            "SELECT value FROM _metadata WHERE key = 'embedding_model_name'"
        )
        if await lock_cursor.fetchone() is None:
            return

        cursor = await self._db.execute(
            "SELECT value FROM _metadata WHERE key = ?",
            (_METADATA_QUERY_PREFIX,),
        )
        row = await cursor.fetchone()
        stored_query_prefix = row["value"] if row else ""

        if stored_query_prefix != active_query_prefix:
            raise EmbeddingQueryPrefixMismatchError(
                stored_query_prefix=stored_query_prefix,
                configured_query_prefix=active_query_prefix,
            )

    async def verify_embedding_model(self) -> None:
        """Explicit eager check for embedding model compatibility.

        Callers that want fail-fast behaviour at startup can invoke this
        after construction.  When no ``embedding_provider`` is set, this
        is a no-op.

        Raises:
            EmbeddingModelMismatchError: When the configured model differs
                from the one stored in ``_metadata``.
            EmbeddingProviderContractError: When the configured provider
                exposes no public ``dimension``.

        """
        if self._embedding_provider is None:
            return
        # Read ``model_name`` first, then the dimension. Only ``dimension`` is
        # translated into a typed error, so a provider missing ``model_name``
        # as well fails on that member rather than being told about a different
        # one. Reversing the order to catch that case would change what a
        # conformant provider with stateful properties observes.
        model_name = self._embedding_provider.model_name
        await self._ensure_embedding_model_lock(
            model_name,
            _provider_dimension(self._embedding_provider),
        )

    # ------------------------------------------------------------------
    # Transaction control
    # ------------------------------------------------------------------

    @contextlib.asynccontextmanager
    async def suppress_access_tracking(self) -> AsyncIterator[None]:
        """Context manager that suppresses access buffering for reads inside it.

        Reads that a component issues as internal machinery — dreaming's own
        candidate scans and reflection-member resolution — or reads routed
        through a read-only view are not caller retrievals and must not feed the
        ``frequency`` signal. Wrapping those reads in this block keeps them out
        of the access buffer. No effect when access tracking is disabled.

        The suppression flag is a task-local ``ContextVar`` and this block scopes
        it with a reset token, so the guarantee holds under **overlapping**
        suppressed reads: two concurrent async tasks each carry their own value
        (neither task's exit clears the other's), and nested suppression on one
        task restores exactly the enclosing state on exit — even on error.

        Yields:
            None — access buffering is suppressed for the duration of the block.

        """
        token = self._suppress_access_tracking.set(True)
        try:
            yield
        finally:
            self._suppress_access_tracking.reset(token)

    @contextlib.asynccontextmanager
    async def suspend_auto_commit(self) -> AsyncIterator[None]:
        """Context manager that disables per-method auto-commit.

        Batches every write in the block into one transaction. Clean exit
        commits once; an escaping exception attempts an outermost rollback.
        If rollback fails, quarantine revokes database access for further core
        operations.

        **One writer for the duration of the window.** This method takes
        :attr:`_write_lock` for its entire duration, so a *different* task
        calling any guarded write path on this instance blocks until the
        window closes instead of joining its transaction. The *same* task may
        still write freely inside its own window — the lock is task-reentrant
        (see :class:`_TaskReentrantLock`) — which is what lets ``bulk_store``'s
        insert loop, and a caller's own writes issued inside its own
        ``suspend_auto_commit`` block, complete rather than deadlock on
        themselves. Note that opening a *second* store on the same database
        file is not the way out: only one store may write a given file (see
        the concurrency documentation) — the lock is per-instance, not
        cross-connection.

        **Reentrant nesting is supported and safe.** A nested
        ``suspend_auto_commit`` call — on the same task, which is the only way
        to reach one, since the lock above blocks any other task before it
        could nest — shares the *same* transaction as the outermost call:
        :attr:`_skip_auto_commit_depth` counts the nesting, and only the
        **outermost** call's clean exit commits or its exception rolls back;
        an inner call's own exit does neither, and its ``finally`` only
        decrements the depth rather than clearing it outright.

        Note on the derived-records seam: a create issued inside this block does
        **not** auto-derive (the source is not yet durable and this block owns
        the transaction). ``bulk_store`` dispatches derivation itself, locally,
        once its batch window has exited; a caller writing inside its own
        ``suspend_auto_commit`` window triggers derivation via an explicit
        re-run/backfill (see :meth:`_dispatch_derivation`).

        **Cancellation is caught alongside every other exception**
        (``except BaseException``, not ``except Exception``):
        :class:`asyncio.CancelledError` derives from ``BaseException``, and this
        block is the thing that closes the transaction while
        ``_skip_auto_commit`` is set — a nested guard such as
        :meth:`_serialize_dedup_probe` never commits here, and rolls back only
        a transaction it opened itself for a call that failed having written
        nothing, leaving every other decision to this method (see its own
        docstring). A cancellation, a failure after a write, and a store that
        replaces ``update_thought`` are among the cases it leaves to this
        method. If this method only caught ``Exception``, a
        cancellation landing inside a ``bulk_store`` batch (or any other
        ``suspend_auto_commit`` caller) would skip the rollback entirely, the
        ``finally`` below would still clear ``_skip_auto_commit`` (at the
        outermost level), and the RESERVED lock would be left stranded on the
        connection — ``in_transaction`` stuck ``True`` — blocking every other
        writer on the file until something else eventually commits, rolls
        back, or closes it.

        Both the commit and the rollback are also guarded on
        ``self._db.in_transaction`` — read fresh at that point rather than
        assumed — so a window that happened to do no writes at all (or one
        cancelled before its first write) does not issue a pointless commit or
        rollback call on a connection with nothing open. That guard is skipped
        entirely when :attr:`_connection_quarantined` is already set: a guarded
        write inside the window (e.g. :meth:`_write_readback_savepoint`) can
        itself quarantine the connection while unwinding its own unit, and
        `self._db` is by then a terminal proxy on which even reading
        ``.in_transaction`` raises — checking the flag first, before touching
        `self._db` again, is what keeps that from replacing the original error
        or cancellation with :class:`ConnectionQuarantinedError`.

        **A failed commit ends its own transaction, one way or another.** The
        clean-exit commit above goes through :meth:`_commit_or_recover`, not a
        bare ``self._db.commit()``: a ``COMMIT`` can itself fail (e.g. a
        concurrent reader still holding a lock when ``busy_timeout`` expires)
        while leaving the write transaction open on the connection. Left
        alone, that open transaction would sit there until some later,
        unrelated write on the same connection committed it too — publishing
        this window's work despite the reported failure. See
        :meth:`_commit_or_recover` for the recovery it performs.

        **A failed rollback retires this store before another writer enters.**
        If the body fails and its outer rollback also fails, the existing
        quarantine mechanism revokes core and journal admission immediately,
        without waiting for the detached physical close. The identical body
        failure is raised from an ordinary rollback error, unless a cancellation
        of the caller arrived meanwhile and the body failure is ordinary (see
        below). A second
        ``KeyboardInterrupt`` or ``SystemExit`` raised by the rollback, or a
        ``CancelledError`` it raised itself, is raised as itself instead. A
        queued writer cannot publish the failed window through a later commit.
        Raw SQL through a separately retained caller-owned connection is
        outside this guarantee.

        **A cancellation that settles is not a failure.** The rollback goes through
        :meth:`_Recovery.settle`, which waits, bounded by the unit's recovery deadline, for the
        statement to run. A caller cancelled while the rollback is queued still gets the rollback:
        when it completes the store is not retired, and the cancellation propagates in place of
        an ordinary body error (an original ``KeyboardInterrupt`` or ``SystemExit`` still
        propagates as itself). A rollback that has not finished by the deadline retires the store
        (``"suspend_auto_commit could not settle its rollback"``) and the cancellation propagates on
        the same terms.
        A cancellation that lands during the outermost window's own ``commit()`` is the one
        indeterminate case: the commit may have run (see :meth:`_commit_or_recover`).

        This outer window owns the whole active transaction even if the caller
        opened it before entry. Nested windows still leave recovery to the
        outermost owner; no independent savepoint or BEGIN ownership is implied.

        Yields:
            None — the store operates in deferred-commit mode.

        """
        async with self._write_lock:
            self._skip_auto_commit_depth += 1
            is_outermost = self._skip_auto_commit_depth == 1
            # Fresh identity for THIS window (nested or not) — see
            # `_open_auto_commit_windows` / `_current_auto_commit_window` for
            # why this is separate from `_skip_auto_commit_depth`.
            window_id = object()
            self._open_auto_commit_windows.add(window_id)
            window_token = self._current_auto_commit_window.set(window_id)
            try:
                yield
            except BaseException as exc:
                if self._connection_quarantined:
                    # A guarded write inside this window already quarantined
                    # the connection while unwinding its own unit and left
                    # `self._db` a terminal proxy — touching it again here
                    # (even just reading `.in_transaction`) would replace the
                    # in-flight exception or cancellation with
                    # ConnectionQuarantinedError instead of letting it
                    # propagate. See _write_readback_savepoint for the same
                    # guard.
                    raise
                if is_outermost and self._db.in_transaction:
                    recovery = self._new_recovery()
                    recovery.observe()
                    await self._unwind_unit(
                        recovery,
                        exc,
                        [("rollback", self._db.rollback)],
                        unit="suspend_auto_commit",
                        failure_reason=(
                            "outer transaction rollback failed; "
                            "replace this store and inspect durable state"
                        ),
                    )
                raise
            else:
                if is_outermost and self._db.in_transaction:
                    await self._commit_or_recover()
            finally:
                self._skip_auto_commit_depth -= 1
                # Unregister this window's identity and restore the marker
                # this task had before this window opened (the enclosing
                # window's identity, if nested, else `None`) — on every exit
                # path, including cancellation: see `_dispatch_derivation`.
                self._open_auto_commit_windows.discard(window_id)
                self._current_auto_commit_window.reset(window_token)

    async def _open_write_unit(
        self,
        name: str,
        *,
        begin: Literal["DEFERRED", "IMMEDIATE"],
        opened_transaction: bool,
        recovery: _Recovery | None = None,
    ) -> None:
        """Open :meth:`_write_readback_savepoint`'s own transaction and ``SAVEPOINT``.

        Kept separate from that method purely to hold its own cyclomatic
        complexity in check. Also what :meth:`_delete_thought_children_explicit` and
        :meth:`_delete_thought_atomic` open their own units with.

        **What this reconciles from.** ``BEGIN`` and ``SAVEPOINT`` each go through
        :meth:`_Recovery.settle`, which keeps what the statement did apart from the
        caller's cancellation. aiosqlite runs a statement on a worker thread, from a FIFO
        queue, so a task cancelled while its statement is still queued stops waiting at
        once while the statement runs later. Reading ``self._db.in_transaction`` at the
        moment of the cancellation would then be wrong, and nothing could observe the
        statement afterwards. Settling waits, bounded by the unit's recovery deadline,
        until the statement has finished, and the unwind follows from what ran:

        * a ``BEGIN`` this call issued that completed is rolled back with a plain
          ``rollback()``, which also ends a ``SAVEPOINT`` that completed after it;
        * a ``SAVEPOINT`` that completed inside a transaction the caller held is rolled
          back to and released, so a savepoint of this call's is never left on the
          caller's transaction. The caller's transaction itself is not ended and none of
          the caller's own writes is touched;
        * a statement that failed, or never ran, is not unwound;
        * a statement that had not finished by the deadline quarantines the connection
          and the cancellation propagates.

        A cancellation that arrives while a statement settles is raised once the unwind
        is done, in place of an ordinary failure of the statement; an original
        ``KeyboardInterrupt`` or ``SystemExit`` the statement raised propagates as itself,
        after a completed or an expired unwind alike. A failed unwind quarantines the
        connection, as the other write units' compensating rollbacks do.
        Already-quarantined is a no-op here,
        the same guard :meth:`_write_readback_savepoint`'s own unwind applies to itself:
        touching ``self._db`` again would replace the original exception with
        :class:`ConnectionQuarantinedError` instead of letting it propagate.

        Args:
            name: Savepoint name -- see :meth:`_write_readback_savepoint`.
            begin: ``"IMMEDIATE"`` or ``"DEFERRED"`` -- see
                :meth:`_write_readback_savepoint`.
            opened_transaction: Whether this call is the one opening the
                transaction, sampled by the caller before either statement
                below ran.
            recovery: The unit's recovery, shared with the rest of the unit so that
                it has one deadline. A fresh one when ``None``.

        Raises:
            asyncio.CancelledError: The caller's cancellation, once the unit is
                reconciled or its recovery deadline has passed (which quarantines the
                connection), unless the statement raised a ``KeyboardInterrupt`` or a
                ``SystemExit``.
            BaseException: The statement's own failure, or a second interrupt raised by an
                unwind statement, which outranks it.

        """
        recovery = recovery if recovery is not None else self._new_recovery()
        began = False
        savepointed = False
        try:
            if opened_transaction:
                settled = await recovery.settle(lambda: self._db.execute(f"BEGIN {begin}"))
                began = settled.completed
                await self._conclude_statement(settled, unit=name, what="BEGIN")
            settled = await recovery.settle(lambda: self._db.execute(f"SAVEPOINT {name}"))
            savepointed = settled.completed
            await self._conclude_statement(settled, unit=name, what="SAVEPOINT")
        except BaseException as exc:
            if self._connection_quarantined:
                raise
            recovery.observe()
            steps: list[tuple[str, Callable[[], Awaitable[object]]]] = []
            reason = f"{name} could not unwind its savepoint"
            if opened_transaction and (began or savepointed):
                steps.append(("rollback", self._db.rollback))
                reason = f"{name} could not roll back after failing to open its own unit"
            elif savepointed:
                steps.append(("ROLLBACK TO", lambda: self._db.execute(f"ROLLBACK TO {name}")))
                steps.append(("RELEASE", lambda: self._db.execute(f"RELEASE {name}")))
            await self._unwind_unit(recovery, exc, steps, unit=name, failure_reason=reason)
            raise

    @contextlib.asynccontextmanager
    async def _write_readback_savepoint(
        self,
        name: str,
        *,
        begin: Literal["DEFERRED", "IMMEDIATE"],
        disposition: SqliteEngravaCore._SavepointDisposition | None = None,
    ) -> AsyncIterator[None]:
        """Make a journaled write one failure-atomic unit, with its journal entry.

        The store's journaled insert, update and delete paths use this to
        make their own row write(s) and their own journal append recover
        together. ``update_thought``, ``restore_thought``, ``update_edge``
        and ``update_action`` additionally re-read the row to report and
        journal the state actually stored, so for those the unit also covers
        that read-back. Without this wrapper, a failure inside the unit (a
        vanished row, a driver error, the row mapper rejecting a stored
        value, a failed or cancelled journal append) propagated while the
        write itself stayed pending in the connection's transaction — a
        later, unrelated commit on the same connection would then publish a
        mutation whose own operation had reported failure.

        The journal append runs inside this same block, not after it, for
        the identical reason: ``JournalWriter.append`` awaits a chain-tail
        read before its own ``INSERT``, and a failure or cancellation in
        that await must unwind the row write too — a mutation the journal
        never recorded must never be the one thing that survives. Releasing
        the savepoint before the append ran would leave that same failure
        window with no savepoint protecting the row write, guarded only by
        :attr:`_write_lock` -- a lock, not a transaction guard -- so a later,
        unrelated commit on the same connection could publish the row write
        with no matching journal entry.

        A bare ``self._db.rollback()`` on that failure is the wrong
        instrument: a caller may already hold this connection's transaction
        open (see :meth:`suspend_auto_commit`), with its own writes pending
        that must not be discarded by a sibling call's unrelated failure.
        This uses a ``SAVEPOINT`` instead, mirroring the established pattern
        in :meth:`_delete_thought_children_explicit` /
        :meth:`_delete_thought_atomic`: a transaction is opened first only
        when :attr:`self._db.in_transaction <aiosqlite.Connection.in_transaction>`
        is not already ``True`` (tracked as ``opened_transaction``).

        **``begin`` is required, with no default, precisely because the two
        modes serve different, incompatible contracts, and a call site must
        say which one it means rather than inherit a silent house default:**

        * ``"IMMEDIATE"`` — for a body that reads before it writes (an FTS5
          trigger reading its own config on insert, an existence check
          before a delete, a before-image or a vector rowid a caller
          deliberately reads after taking this lock). A deferred
          transaction's read takes a WAL snapshot that the later write must
          then upgrade; SQLite refuses that upgrade while another connection
          holds the write lock and returns ``SQLITE_BUSY`` *without ever
          invoking the busy handler*, so the unit would fail at once under
          contention instead of waiting out ``PRAGMA busy_timeout`` like an
          ordinary write. ``BEGIN IMMEDIATE`` takes the write lock up front,
          through the busy handler, before anything in the body gets to
          read — correctness, not a documented retry contract, is what this
          buys. Used by every create and delete path, and by the two delete
          paths that read their before-image / vector rowid after taking
          this same lock.
        * ``"DEFERRED"`` — for the four ``revision``-guarded update paths
          (:meth:`update_thought`, :meth:`restore_thought`,
          :meth:`update_edge`, :meth:`update_action`), which read *before*
          opening this unit. Their guarded ``UPDATE`` always goes through
          :meth:`_execute_revision_guarded_write`:

          * It can fail busy at once, without the busy handler having
            waited, when a second connection is writing the same row at the
            same moment (measured on ``update_thought``, content-changing or
            not; the SQLite-level cause was not established). If another writer is
            still holding the lock once the busy handler's wait is exhausted,
            or the call is inside a caller's transaction or a
            :meth:`suspend_auto_commit` window, this surfaces as typed
            :class:`WriteContentionError`. Otherwise
            :meth:`_execute_revision_guarded_write` runs the statement again
            within the connection's busy timeout, and once the other writer
            has committed it raises ``StaleDataError`` because this row's
            ``revision`` no longer matches.

          What ``DEFERRED`` actually buys, for all four uniformly, is
          narrower and does not depend on how that contention resolves:
          the read that determines ``expected_revision`` happens
          *before* this unit ever competes for the write lock, never after
          waiting for it. Reading only after such a wait — which an
          ``IMMEDIATE`` unit here would do — lets a write guard a revision
          it read *after* another process's edit had already landed,
          rejecting a disjoint-column edit as falsely stale instead of the
          lost update the guard exists to catch.

        The body then runs inside a named ``SAVEPOINT``, and on any failure
        it is unwound with ``ROLLBACK TO`` + ``RELEASE`` — undoing only what
        this call itself wrote — before the original exception propagates.
        Only when this call is also the one that opened the transaction does
        it end that transaction (with a rollback, never a commit); a
        transaction a caller already held stays open, with only this call's
        own write undone.

        Cancellation is handled the same way: caught alongside every other
        exception (``except BaseException``, not ``except Exception``) so a
        cancellation delivered mid-body still unwinds the savepoint rather
        than leaving it — and the write it guards — dangling on the
        connection.

        **Every boundary statement is settled, not just awaited.** ``BEGIN``,
        ``SAVEPOINT`` and ``RELEASE`` go through :meth:`_Recovery.settle` (see
        :meth:`_open_write_unit` for the first two), which keeps what the statement did
        apart from the caller's cancellation. A task cancelled while its statement is
        still queued on aiosqlite's worker stops waiting at once, but the statement still
        runs; settling waits, bounded by the unit's one recovery deadline, and the unwind
        follows from what ran instead of from the connection's state at the moment of the
        cancellation:

        * A ``RELEASE`` that completed has already removed the savepoint, so no
          ``ROLLBACK TO`` is issued. A transaction this call opened is rolled back, so
          the cancelled call leaves nothing behind and the store stays usable. Inside a
          caller's transaction the write stays there and the cancellation propagates; the
          outermost :meth:`suspend_auto_commit` window rolls it back unless the caller
          catches the cancellation and commits, which publishes it.
        * A cancellation that arrives while an unwind statement settles, and the
          statement completes, is not a failure: the remaining unwind statements run and
          the cancellation propagates, without a quarantine.
        * A statement that had not finished by the deadline quarantines the connection
          and the cancellation propagates, or the original error when there was none.

        In both of these cases the cancellation takes the place of an ordinary error only: an
        original ``KeyboardInterrupt`` or ``SystemExit`` propagates as itself.

        **When the unwind itself cannot be trusted, this refuses rather than
        guesses.** If a ``RAISE(ROLLBACK)`` trigger already ended the whole
        transaction (``self._db.in_transaction`` is already ``False`` on the
        failure path), there is nothing left to unwind and the original
        exception propagates unchanged. If an unwind statement fails, recovery
        cannot be proven, so the connection is quarantined via
        :meth:`_quarantine_connection` -- every later write that reaches the
        database then fails fast
        with :class:`ConnectionQuarantinedError` instead of ever reaching a
        commit that could make the dangling write durable. The original error
        still propagates, chained from the failure, unless the failure is a
        ``KeyboardInterrupt``, a ``SystemExit`` or a ``CancelledError`` the
        statement raised itself: a second interrupt outranks the error being
        unwound and propagates as itself.

        Args:
            name: Savepoint name, unique among the guarded update paths (a
                fixed literal at every call site, never caller-controlled —
                interpolated directly into the SQL since SQLite does not
                accept savepoint names as bound parameters).
            begin: ``"IMMEDIATE"`` or ``"DEFERRED"`` — see above. Required,
                with no default, so every call site states its own contract
                rather than inheriting one.
            disposition: Optional record the unit fills in: ``released`` becomes ``True``
                once the unit's ``RELEASE`` completed, so a caller that cleans up after
                a failure can tell a write that joined the enclosing transaction from
                one the unit unwound.

        Yields:
            None. The caller performs its write, read-back, and journal
            append inside the block; a failure raised anywhere in it is
            unwound as described above and then re-raised unchanged.

        Raises:
            asyncio.CancelledError: When the call is cancelled, after the
                unit has reconciled from what its statements did. Also
                raised when a statement had not finished by the unit's
                recovery deadline and a cancellation was pending, unless the
                body's failure is a ``KeyboardInterrupt`` or ``SystemExit``. Also
                a ``CancelledError`` an unwind statement raised itself, ahead of
                any body failure.
            BaseException: The body's own failure, after the unwind, also when
                the unwind quarantined the connection (an unwind statement
                failed, or a statement had not finished by the deadline) and no
                cancellation was pending, or the failure is a ``KeyboardInterrupt``
                or ``SystemExit``, which no cancellation of the caller outranks.
                A ``KeyboardInterrupt`` or ``SystemExit`` an unwind statement
                raises itself propagates in place of the body's failure. The call that
                triggers a quarantine never raises
                :class:`ConnectionQuarantinedError` itself; this store's later
                guarded calls do.

        """
        recovery = [self._new_recovery()]
        opened_transaction = not self._db.in_transaction
        await self._open_write_unit(
            name, begin=begin, opened_transaction=opened_transaction, recovery=recovery[0]
        )
        released = False
        unit_token = self._current_write_unit.set(
            self._WriteUnit(name, begin, opened_transaction, recovery)
        )
        try:
            yield
            # The release lives inside this guarded region, deliberately --
            # so that a failure or cancellation delivered while awaiting it
            # reaches the unwind below.
            settled = await recovery[0].settle(lambda: self._db.execute(f"RELEASE {name}"))
            released = settled.completed
            if disposition is not None:
                disposition.released = released
            await self._conclude_statement(settled, unit=name, what="RELEASE")
        except BaseException as exc:
            await self._unwind_savepoint(
                recovery[0], exc, name, opened_transaction=opened_transaction, released=released
            )
            raise
        finally:
            self._current_write_unit.reset(unit_token)

    async def _execute_revision_guarded_write(
        self,
        sql: str,
        params: tuple[object, ...],
        *,
        operation: str,
    ) -> aiosqlite.Cursor:
        """Execute a ``revision``-guarded ``UPDATE``, typing lock contention.

        ``update_thought``, ``restore_thought``, ``update_edge`` and
        ``update_action`` all execute their guarded write through this, so a
        lock timeout on any of them surfaces as :class:`WriteContentionError`
        rather than a raw :class:`sqlite3.OperationalError` — the same
        conversion :meth:`_begin_dedup_write_lock` performs for the
        dedup window's own ``BEGIN IMMEDIATE``. An ordinary ``UPDATE`` from a
        second connection or process can hit the write lock and time out; this
        method makes that a *typed* error on all four paths, which would
        otherwise propagate a raw :class:`sqlite3.OperationalError`.

        **A busy failure is retried, within the connection's busy timeout.** The
        guarded statement can fail busy at once, without SQLite's busy handler
        having waited (measured: two connections racing the same row after a
        barrier, a good share of the losers failed within 2 to 3 ms), while the
        winner commits a moment later. Reporting that as contention would
        invite a retry of the whole call, and a caller that passed no
        ``expected_revision`` would re-read the winner's row and overwrite it:
        the lost update this guard exists to prevent. So when this call is the
        one that opened the unit's transaction, a busy failure runs the same
        statement again with the same parameters, which still compare against
        the revision the caller read before the unit. If the winner has committed
        meanwhile, the next attempt matches no row and the caller raises
        :class:`StaleDataError`.

        The budget is the connection's ``PRAGMA busy_timeout`` (``T``), read
        before the first attempt; ``0`` means one attempt. Another
        attempt starts only while less than ``T`` has elapsed since the first
        began, with a short, growing pause between attempts; otherwise
        :class:`WriteContentionError` is raised with ``attempts`` set to the
        number made. Each attempt can itself wait up to ``T`` in SQLite's busy
        handler, so this method returns or raises in under ``2 * T``. That
        bound covers this method only, not what the caller does after its own
        commit (an auto-embed provider call, for example). The pragma is never
        changed: other tasks' reads on this connection do not take the write
        lock and would inherit a lowered value.

        Before the next attempt the unit is unwound (``ROLLBACK TO`` and
        ``RELEASE``, then a ``ROLLBACK`` of the transaction this call opened)
        and entered again: a busy failure can leave the unit holding a read
        snapshot older than the winner's commit (``SQLITE_BUSY_SNAPSHOT``),
        and repeating the statement inside it would fail the same way at once.

        **No retry inside a caller's transaction or a window.** When the call
        found a transaction already open, or runs inside a
        :meth:`suspend_auto_commit` window, the transaction is the caller's:
        unwinding it would discard the caller's own writes. There the statement
        runs once and a busy failure is :class:`WriteContentionError` with
        ``attempts == 1``; the caller owns its retry. Only a busy/lock error
        converts; any other :class:`sqlite3.OperationalError` (a genuine I/O
        failure, a schema problem) is never mistaken for contention and
        propagates unchanged on the first attempt.

        Args:
            sql: The guarded ``UPDATE`` statement, as built by
                :func:`_build_update_sql`.
            params: The statement's bound parameters, in order.
            operation: Name of the calling public method, carried onto
                :class:`WriteContentionError` for a caller that logs or
                branches on it.

        Returns:
            The cursor from the executed statement.

        Raises:
            WriteContentionError: The write could not proceed because the
                connection kept reporting lock contention; ``attempts`` is the
                number of attempts made.
            sqlite3.OperationalError: Some other, non-busy failure.

        """
        unit = self._current_write_unit.get()
        owns_unit = unit is not None and unit.opened_transaction and not self._skip_auto_commit
        clock = asyncio.get_running_loop().time
        # The budget is the busy timeout in force when the first attempt starts.
        budget = await self._busy_timeout_seconds() if unit is not None and owns_unit else 0.0
        started = clock()
        delay = self._GUARDED_RETRY_BASE_SECONDS
        attempts = 0
        while True:
            attempts += 1
            try:
                return await self._db.execute(sql, params)
            except sqlite3.OperationalError as exc:
                if not _is_busy_error(exc):
                    raise
                if unit is None or not owns_unit:
                    raise WriteContentionError(operation=operation, attempts=attempts) from exc
                remaining = budget - (clock() - started)
                if remaining <= 0:
                    raise WriteContentionError(operation=operation, attempts=attempts) from exc
                await self._unwind_savepoint(
                    unit.recovery[0], exc, unit.name, opened_transaction=True, released=False
                )
                await asyncio.sleep(min(delay, remaining))
                delay = min(delay * 2, self._GUARDED_RETRY_MAX_SECONDS)
                unit.recovery[0] = self._new_recovery()
                await self._open_write_unit(
                    unit.name, begin=unit.begin, opened_transaction=True, recovery=unit.recovery[0]
                )
                # Re-checked after the pause: an attempt starts only while the
                # budget has time left.
                if clock() - started >= budget:
                    raise WriteContentionError(operation=operation, attempts=attempts) from exc

    async def _busy_timeout_seconds(self) -> float:
        """Return the connection's ``PRAGMA busy_timeout`` in seconds, without changing it."""
        cursor = await self._db.execute("PRAGMA busy_timeout")
        try:
            row = await cursor.fetchone()
        finally:
            await cursor.close()
        return int(row[0]) / 1000 if row is not None else 0.0

    async def _rollback_self_opened_transaction(
        self,
        *,
        opened_transaction: bool,
        exc: BaseException,
        recovery: _Recovery | None = None,
    ) -> None:
        """Undo a transaction this call itself opened, on a failure before any write.

        ``delete_thought`` and ``delete_edge`` each open their own ``BEGIN
        IMMEDIATE`` *before* reading their journal before-image (and, for
        ``delete_thought``, the embedding rowid the vector purge needs) — see
        those methods' docstrings for why the write lock is taken before that
        read. A failure raised while performing that read strikes before
        :meth:`_write_readback_savepoint`'s own ``SAVEPOINT`` is ever
        created, so there is nothing to unwind with ``ROLLBACK TO`` — only
        the transaction itself, and only when this call is the one that
        opened it. A transaction a caller already held when this call
        started (``opened_transaction`` is ``False``) is left exactly as it
        was.

        Deliberately a plain ``rollback()``, not the savepoint-aware unwind
        :meth:`_write_readback_savepoint` uses: at this point nothing has
        been written, so undoing the whole transaction and undoing "only
        this call's own write" are the same thing. The rollback goes through
        :meth:`_Recovery.settle` with the rest of the unit, so a ``BEGIN`` that was
        still queued when the call was cancelled has run by the time this reads
        ``in_transaction``, and the whole recovery shares one deadline. Mirrors that
        method's own compensating-rollback failure handling: when the rollback itself
        fails, the connection's state cannot be trusted, so it is
        quarantined via :meth:`_quarantine_connection` instead of leaving an
        indeterminate transaction for a later, unrelated commit to publish.
        Already-quarantined is also a no-op here — :meth:`_write_readback_savepoint`
        may have quarantined the connection on its own unwind failure before
        this ever runs, and touching ``self._db`` again would replace ``exc``
        with :class:`ConnectionQuarantinedError` instead of letting it
        propagate, the same guard that method's own handler applies to
        itself.

        Args:
            opened_transaction: Whether this call is the one that opened the
                active transaction, sampled before this call touched the
                connection.
            exc: The exception that triggered this cleanup — chained onto a
                rollback failure, or left untouched when the rollback
                succeeds (the caller re-raises it when this returns).
            recovery: The unit's recovery, so that its deadline is shared with the
                statements the unit already ran. A fresh one when ``None``.

        Raises:
            asyncio.CancelledError: A cancellation that arrived while the rollback
                settled, which outranks ``exc`` when ``exc`` is an ordinary error; an
                original ``KeyboardInterrupt`` or ``SystemExit`` outranks it.
            BaseException: A second interrupt raised by the rollback, which outranks
                ``exc``.

        """
        if self._connection_quarantined:
            return
        if not opened_transaction or not self._db.in_transaction:
            return
        recovery = recovery if recovery is not None else self._new_recovery()
        recovery.observe()
        await self._unwind_unit(
            recovery,
            exc,
            [("rollback", self._db.rollback)],
            unit="rollback_self_opened_transaction",
            failure_reason="the rollback of a transaction this call opened also failed",
        )

    def _ensure_connection_usable(self) -> None:
        """Fail fast when the connection has been quarantined.

        Called at the start of public operations so a caller cannot run against
        a connection whose transaction state is indeterminate (see
        :attr:`_connection_quarantined`). It is also the universal write
        backstop: :meth:`_maybe_commit` calls it before every commit, so no code
        path — guarded entry point or not — can flush an orphaned transaction on
        a quarantined connection.

        Raises:
            ConnectionQuarantinedError: When the connection has been quarantined.

        """
        if self._connection_quarantined:
            raise ConnectionQuarantinedError(self._quarantine_reason or "connection unusable")

    @staticmethod
    async def _drain_shielded(
        task: asyncio.Task[None], *, timeout_seconds: float | None = None
    ) -> asyncio.CancelledError | None:
        """Await a shielded task, up to an optional bound, returning any cancellation of us.

        The task is observed via a **single** :func:`asyncio.wait` waiter that is
        awaited under :func:`asyncio.shield` and reused across every cancellation
        of our await (no new waiter is spawned per cancellation). ``asyncio.wait``
        surfaces the task's outcome without raising it, and the shielded waiter
        keeps observing the task to the end no matter how many times *our* await
        is cancelled. A cancellation of our await is captured and returned (never
        swallowed) so the caller can honor it once the task is safely complete;
        the task's own success/failure is left on the task for the caller.

        ``timeout_seconds`` bounds *our own observation*, never the task: it is
        forwarded straight to the single ``asyncio.wait`` call above, so the
        deadline is set once, when this is first called, and does not restart on
        a repeated cancellation of our await (the same "one waiter, reused"
        property the unbounded case already relies on). ``task`` is never
        cancelled by a timeout — the caller decides what an unanswered task means
        by checking ``task.done()`` once this returns; a task that has not
        answered keeps running afterwards exactly as it would have without a
        bound, which is what lets a later drain (a piggybacking ``close()``, or
        :meth:`_quarantine_connection`) keep observing the very same task rather
        than a cancelled one.

        Args:
            task: The already-scheduled task to drain.
            timeout_seconds: Maximum time to wait for ``task``. ``None`` (the
                default) waits without a bound.

        Returns:
            The last ``CancelledError`` raised into our await, or ``None``. Check
            ``task.done()`` after this returns to tell a real bound expiry
            (``False``) apart from the task actually finishing (``True``).

        """
        waiter = asyncio.ensure_future(asyncio.wait({task}, timeout=timeout_seconds))
        cancelled: asyncio.CancelledError | None = None
        while not waiter.done():
            try:
                await asyncio.shield(waiter)
            except asyncio.CancelledError as cancel_exc:
                cancelled = cancel_exc
        # Consume the waiter's result so it is never an unretrieved exception.
        with contextlib.suppress(BaseException):
            waiter.result()
        return cancelled

    @staticmethod
    def _log_close_failure_over_pending_cancellation(task: asyncio.Task[None]) -> None:
        """Consume a close task's result when a cancellation already outranks it.

        The rule, stated generally so the next cleanup path here can reuse
        it rather than re-derive it: **the caller's own cancellation
        outranks anything the cleanup discovers about itself.** When
        a cancellation is already pending -- deferred from the access-buffer
        flush earlier in ``close()``, or caught while draining the task --
        the connection's physical close still runs to completion, but its
        own outcome must not replace the cancellation the caller actually
        needs to see. ``task.result()`` is still called so a close failure
        is never an unretrieved task exception, and a genuine failure is
        logged with the exception itself -- the only trace of it that will
        exist -- rather than raised in front of the cancellation.

        Args:
            task: The completed close task.

        """
        try:
            task.result()
        except BaseException as close_exc:  # noqa: BLE001
            logger.warning(
                "close() failed while a cancellation was already pending: %s; stack "
                "(file:line in function, not a full exception-chain rendering):\n%s",
                _describe_for_log(close_exc),
                _frame_only_stack(close_exc),
            )

    async def _abandon_expired_close(self, task: asyncio.Task[None]) -> None:
        """Quarantine the store after :meth:`close`'s own bound expires unanswered.

        Called only when a caller of :meth:`close` stops waiting on the
        physical close task because :attr:`_close_timeout_seconds` elapsed
        with the task still not ``done()``. The task itself is never
        cancelled here or anywhere upstream — it keeps running (or not) in
        the background exactly as :meth:`_quarantine_connection`'s own
        detached close already does; this only stops *this call* from
        waiting on it any longer.

        Delegates to :meth:`_quarantine_connection`, which is idempotent, so
        a concurrent quarantine (a prior compensating-rollback failure, a
        different caller's own ``close()`` also timing out on this same
        task, or a second ``close()`` after this one already gave up)
        collapses onto whichever caller gets there first. Because ``task``
        is already installed in :attr:`_quarantine_close_task` by the time
        this runs, :meth:`_quarantine_connection`'s own physical-close step
        finds it non-``None`` and defers to it rather than starting a second
        one — the same coordination :meth:`close` already relies on for a
        concurrent quarantine, reused here so an expired bound does not
        cause a second physical close on the pinned connection.

        That deferral also means :meth:`_quarantine_connection` will *not*
        attach its own done-callback to ``task`` (it only does that for a
        task it creates itself), so this method attaches
        :meth:`_consume_quarantine_close` directly — otherwise the task's
        eventual outcome, whenever the worker finally answers, if ever,
        would be reported as an unretrieved task exception instead of
        quietly discarded. Attaching it more than once (a second caller
        hitting this same path for the same task) is harmless: the callback
        only reads the outcome, which is safe to read repeatedly.

        Args:
            task: The in-flight physical-close task this call gave up
                waiting on.

        """
        task.add_done_callback(self._consume_quarantine_close)
        await self._quarantine_connection(
            f"close() did not complete within {self._close_timeout_seconds:.1f}s "
            "-- the connection worker has not answered"
        )

    @staticmethod
    def _consume_quarantine_close(task: asyncio.Task[None]) -> None:
        """Done-callback that consumes the detached best-effort close outcome.

        Retrieves any exception so the task is never reported as an
        unretrieved-exception; a *cancelled* close task carries no exception to
        retrieve and is left alone (``exception()`` would raise on it). The
        outcome is not re-raised.

        Args:
            task: The completed detached close task.

        """
        if not task.cancelled():
            # Retrieve (and discard) any close failure so it is not logged as an
            # unretrieved task exception.
            task.exception()

    async def _quarantine_connection(self, reason: str) -> None:
        """Quarantine the store's connection without waiting for its physical close.

        Kept ``async`` for call-site symmetry with the compensating-rollback flow
        and so the "returns promptly even if close hangs" liveness contract is
        awaitable in tests; it intentionally **awaits nothing** — every step is
        synchronous and the physical close is *detached*.

        Three synchronous steps (nothing here can be
        cancelled or blocked, so a caller-frame cancellation is never swallowed —
        it is simply delivered at the caller's next await and propagates):

        1. Set the flag — guarded entry points and :meth:`_maybe_commit` fail fast
           with a typed :class:`ConnectionQuarantinedError`.
        2. Revoke the shared :class:`ConnectionRevocationToken` — the
           :class:`JournalWriter`'s ``append``, ``verify_integrity`` and
           ``get_entries`` check it and raise :class:`ConnectionQuarantinedError`.
        3. Detach the real connection, swap in a :class:`_QuarantinedConnection`
           proxy (so every database access through it raises), and schedule a **bounded,
           detached** best-effort close for resource cleanup — unless
           :meth:`close` already started (or is starting) that same physical
           close, in which case this step defers to it entirely rather than
           entering ``real_conn.close()`` a second time (see :meth:`close`
           for the race two concurrent closes on the same connection can
           hit). Quarantine returns promptly even if that close hangs
           forever. A done-callback consumes
           the close outcome so a failure/cancellation is never an
           unretrieved-task warning, and the task is retained so it is not
           GC'd while pending.

        Idempotent: a second call is a no-op (already quarantined).

        Guarantee / limitation: quarantine synchronously revokes *admission* —
        the core's connection access raises :class:`ConnectionQuarantinedError`
        through the proxy, and so do the :class:`JournalWriter`'s ``append``,
        ``verify_integrity`` and ``get_entries`` — so a write or commit does not
        flush an orphaned transaction whether or not the physical close
        succeeds. It does NOT retract an operation already admitted before revocation: a reader
        admitted just before revocation may complete its in-flight read on the
        pre-revocation connection — a possibly-stale read, never a commit.

        Args:
            reason: Human-readable cause, surfaced on every raised error.

        """
        if self._connection_quarantined:
            return
        self._connection_quarantined = True
        self._quarantine_reason = reason
        self._revocation.revoke(reason)
        real_conn = self._db
        self._db = _QuarantinedConnection(reason)  # type: ignore[assignment]  # terminal proxy: every later use must fail
        # Detached best-effort close: schedule and return; do NOT await it, so a
        # hung close does not block quarantine. Retain the task and consume its
        # result via callback.
        # But only schedule it if nothing has already initiated the physical
        # close of this same real connection -- self._quarantine_close_task
        # doubles as that shared "already in progress" marker, checked and set
        # here with no await in between, which is what makes this race-free
        # against a concurrent close() under cooperative scheduling: only one
        # of the two ever wins the check.
        if self._quarantine_close_task is None:
            close_task = asyncio.get_running_loop().create_task(real_conn.close())
            self._quarantine_close_task = close_task
            close_task.add_done_callback(self._consume_quarantine_close)

    def _new_recovery(self) -> _Recovery:
        """Return the recovery of one write unit, bounded by :attr:`_close_timeout_seconds`.

        A unit makes one and runs every boundary and unwind statement of its own through
        it, so the whole of its recovery shares one deadline (see :class:`_Recovery`). Its
        deadline starts only when the unit first sees a cancellation or a failure, so a
        unit that sees neither runs as if this were not there.

        Returns:
            A recovery that has not started its deadline.

        """
        return _Recovery(self._close_timeout_seconds)

    async def _conclude_statement(self, settled: _Settled, *, unit: str, what: str) -> None:
        """Return after a clean statement; otherwise raise what the unit must propagate.

        The entry and exit statements of a unit go through :meth:`_Recovery.settle`, which
        reports a statement apart from the caller's cancellation and raises neither. This
        turns that report back into control flow at one place:

        * the statement completed and no cancellation arrived while it ran: return;
        * it completed but the caller was cancelled meanwhile: raise the cancellation.
          What the statement did is known to the caller of this method, which unwinds
          from it (a ``BEGIN`` that ran is rolled back, a ``RELEASE`` that ran is not
          rolled back to);
        * it failed: raise its exception, or the cancellation when the caller was also
          cancelled and the failure is an ordinary ``Exception``. A ``KeyboardInterrupt``,
          a ``SystemExit`` and a ``CancelledError`` the statement raised itself are
          raised as they are;
        * it had not finished by the unit's deadline: quarantine the connection, whose
          worker has not answered, and raise the cancellation.

        Args:
            settled: How the statement ended.
            unit: The unit the statement belongs to, named in the quarantine reason. A
                literal at every call site.
            what: The statement, named in the quarantine reason. A literal.

        Raises:
            asyncio.CancelledError: The caller's cancellation.
            TimeoutError: The statement had not finished by the deadline although no
                cancellation arrived. Reachable only when a unit started its deadline
                before this statement.
            BaseException: Whatever the statement raised.

        """
        cancellation = settled.cancellation
        failure = settled.failure
        if settled.completed:
            if cancellation is not None:
                raise cancellation
            return
        if failure is None:
            await self._quarantine_connection(f"{unit} could not settle its {what}")
            if cancellation is None:
                msg = f"{unit} could not settle its {what}"
                raise TimeoutError(msg)
            raise cancellation
        if cancellation is not None and isinstance(failure, Exception):
            raise cancellation
        raise failure

    async def _run_settled(
        self,
        recovery: _Recovery,
        step: Callable[[], Awaitable[object]],
        *,
        unit: str,
        what: str,
    ) -> object:
        """Run one statement of a unit through its recovery and return what it returned.

        Settles the statement and concludes it in one step (see :meth:`_conclude_statement`),
        for a caller that does not need to know afterwards whether the statement ran.

        Args:
            recovery: The unit's recovery.
            step: Zero-argument callable returning the awaitable to run.
            unit: The unit, named in the quarantine reason. A literal at every call site.
            what: The statement, named in the quarantine reason. A literal.

        Returns:
            What the statement returned.

        Raises:
            asyncio.CancelledError: The caller's cancellation.
            BaseException: Whatever the statement raised; see :meth:`_conclude_statement`.

        """
        settled = await recovery.settle(step)
        await self._conclude_statement(settled, unit=unit, what=what)
        return settled.value

    async def _run_implicit_write(
        self,
        recovery: _Recovery,
        step: Callable[[], Awaitable[object]],
        *,
        unit: str,
        what: str,
        owns_transaction: bool,
    ) -> aiosqlite.Cursor:
        """Run a write whose transaction the driver opens, and close that transaction if it fails.

        ``record_access``, ``flush_access_buffer`` and the first-call embedding identity write
        have no ``BEGIN`` of their own: the driver opens a write transaction when the ``UPDATE``
        or ``INSERT`` runs. A task cancelled while that statement is still queued on
        aiosqlite's worker stops waiting at once, and the statement then runs, leaves a write
        transaction open that holds the write reservation, and is committed by whatever
        unrelated write comes next. A statement that fails midway (a batch whose second update
        a trigger aborts) leaves the part already applied in the transaction it opened, with
        the same result. The statement goes through :meth:`_Recovery.settle`:

        * it completed and no cancellation arrived: its cursor is returned;
        * it failed, or a cancellation arrived while it ran and it finished, whether it
          completed or failed: a transaction this call owns is rolled back
          (:meth:`_roll_back_owned`), so a batch cut short does not survive in part, and then
          the error, or the cancellation, propagates. A rollback that fails, or that has not
          finished by the deadline, quarantines the connection. Inside a caller's window
          (*owns_transaction* is false) the transaction is the window's: nothing is rolled
          back, and a caller that catches the cancellation and commits publishes what
          completed;
        * it had not finished by the deadline: the connection is quarantined and the
          cancellation propagates.

        Args:
            recovery: The unit's recovery.
            step: Zero-argument callable returning the awaitable to run.
            unit: The unit, named in a quarantine reason. A literal at every call site.
            what: The statement, named in a quarantine reason. A literal.
            owns_transaction: Whether no transaction was open before this call, and no
                caller window is: the transaction the statement opens is this call's.

        Returns:
            The statement's cursor.

        Raises:
            asyncio.CancelledError: The caller's cancellation.
            BaseException: Whatever the statement raised.

        """
        settled = await recovery.settle(step)
        if settled.unfinished:
            await self._conclude_statement(settled, unit=unit, what=what)
        exc = settled.failure if settled.failure is not None else settled.cancellation
        if exc is None:
            return cast("aiosqlite.Cursor", settled.value)
        if settled.cancellation is not None and isinstance(settled.failure, Exception):
            exc = settled.cancellation
        await self._roll_back_owned(recovery, exc, unit=unit, owns_transaction=owns_transaction)
        raise exc

    async def _roll_back_owned(
        self,
        recovery: _Recovery,
        exc: BaseException,
        *,
        unit: str,
        owns_transaction: bool,
    ) -> None:
        """End the transaction an implicit write opened, before *exc* propagates.

        Called by an implicit write (see :meth:`_run_implicit_write`) that is about to raise
        *exc* while a transaction it owns may still be open: the statement failed or was
        cancelled, or the caller found, after a completed ``UPDATE``, that it matched no row.
        The rollback goes through *recovery*, so it shares the unit's deadline. It is skipped
        when the call does not own the transaction (a caller's window, or a transaction the
        caller held), when the connection is already quarantined, and when no transaction is
        open, as after a ``RAISE(ROLLBACK)`` trigger. A rollback that fails quarantines the
        connection. A cancellation that arrives while it settles outranks an ordinary *exc*.

        Args:
            recovery: The unit's recovery.
            exc: The exception the caller is about to raise.
            unit: The unit, named in a quarantine reason. A literal at every call site.
            owns_transaction: Whether the transaction, if open, is this call's.

        Raises:
            asyncio.CancelledError: A cancellation that arrived while the rollback settled,
                which outranks an ordinary *exc*.
            BaseException: See :meth:`_unwind_unit`.

        """
        if not owns_transaction or self._connection_quarantined or not self._db.in_transaction:
            return
        recovery.observe()
        await self._unwind_unit(
            recovery,
            exc,
            [("rollback", self._db.rollback)],
            unit=unit,
            failure_reason=f"{unit} could not roll back its write",
        )

    async def _unwind_unit(
        self,
        recovery: _Recovery,
        exc: BaseException,
        steps: Sequence[tuple[str, Callable[[], Awaitable[object]]]],
        *,
        unit: str,
        failure_reason: str | None,
    ) -> None:
        """Run a unit's unwind statements after *exc*, and raise unless *exc* is still the answer.

        Called from the unit's handler for *exc*, which re-raises it when this returns.
        Every statement in *steps* goes through *recovery*, so they share the unit's one
        deadline, and what each did is read from its outcome instead of guessed:

        * A statement that completed is not a failure, whether or not the caller was
          cancelled while it ran. The remaining statements still run; then a cancellation
          that arrived outranks an ordinary error and is raised, without a quarantine.
        * A statement that failed quarantines the connection with *failure_reason*, since
          recovery cannot be proven. A ``KeyboardInterrupt``, a ``SystemExit`` or a
          ``CancelledError`` the statement raised itself is then raised as it is, ahead of
          *exc*. A caller's cancellation outranks an ordinary failure, and outranks *exc*
          when *exc* is an ordinary error or a cancellation; it does not outrank an *exc*
          that is itself a ``KeyboardInterrupt`` or a ``SystemExit``, which is raised
          chained from the failure. Any other failure leaves *exc* the error raised,
          chained from the failure. With no *failure_reason* nothing is quarantined and an
          ordinary failure is raised in place of *exc*.
        * A statement that had not finished by the deadline quarantines the connection
          (``"<unit> could not settle its <statement>"``) and raises what
          :meth:`_outranking` picks: the cancellation, or *exc* when there was none or *exc*
          is a ``KeyboardInterrupt`` or a ``SystemExit``.

        Nothing is quarantined here when the unit is already quarantined; callers check
        that first.

        Args:
            recovery: The unit's recovery.
            exc: The exception the unit is unwinding from.
            steps: The statements to run, in order, each as a short literal name and a
                zero-argument callable returning the awaitable.
            unit: The unit, named in the quarantine reason. A literal at every call site.
            failure_reason: The quarantine reason for a statement that failed, or ``None``
                for a unit whose failed statement is raised without a quarantine.

        Raises:
            asyncio.CancelledError: The caller's cancellation, which outranks an
                ordinary error.
            BaseException: A second interrupt raised by a statement, the original
                error chained from a failed statement, or *exc* itself when a statement
                had not finished by the deadline and no cancellation outranks it.

        """
        for what, step in steps:
            settled = await recovery.settle(step)
            if settled.completed:
                continue
            failure = settled.failure
            pending = recovery.cancellation
            if failure is None:
                await self._quarantine_connection(f"{unit} could not settle its {what}")
                raise self._outranking(pending, exc)
            if failure_reason is not None:
                await self._quarantine_connection(failure_reason)
            if not isinstance(failure, Exception):
                raise failure
            if pending is not None and self._outranking(pending, exc) is pending:
                raise pending
            if failure_reason is None:
                raise failure
            raise exc from failure
        outcome = self._outranking(recovery.cancellation, exc)
        if outcome is not exc:
            raise outcome

    @staticmethod
    def _outranking(pending: asyncio.CancelledError | None, exc: BaseException) -> BaseException:
        """Return what a unit that unwound from *exc* propagates: a pending cancellation, or *exc*.

        A cancellation of the caller outranks an ordinary error and a cancellation seen
        earlier. It does not outrank a ``KeyboardInterrupt`` or a ``SystemExit``.

        Args:
            pending: The last cancellation the unit's statements received, or ``None``.
            exc: The exception the unit unwound from.

        Returns:
            The exception to raise.

        """
        if pending is not None and isinstance(exc, Exception | asyncio.CancelledError):
            return pending
        return exc

    async def _unwind_savepoint(
        self,
        recovery: _Recovery,
        exc: BaseException,
        name: str,
        *,
        opened_transaction: bool,
        released: bool,
    ) -> None:
        """Unwind a savepoint unit that *exc* ended, from what its statements did.

        The handler body shared by :meth:`_write_readback_savepoint`,
        :meth:`_delete_thought_children_explicit` and :meth:`_delete_thought_atomic`.
        Called from their handler for *exc*, which re-raises it when this returns.

        * A transaction that is no longer open (a ``RAISE(ROLLBACK)`` trigger ended it,
          savepoint included) has nothing to unwind.
        * A savepoint whose ``RELEASE`` completed is gone; ``ROLLBACK TO`` would fail on
          it, so none is issued and the write has joined the enclosing transaction.
          Otherwise the savepoint is rolled back to and released.
        * A transaction this call opened is rolled back, so the call leaves nothing and
          the store stays usable. A transaction the caller held stays open with only this
          call's own write undone, or, after a completed ``RELEASE``, with the write in
          it; the caller's window rolls it back unless the caller catches the
          cancellation and commits.

        An already quarantined connection is left alone: touching it would replace *exc*
        with :class:`ConnectionQuarantinedError`.

        Args:
            recovery: The unit's recovery.
            exc: The exception the unit is unwinding from.
            name: The savepoint, which is also the unit's name.
            opened_transaction: Whether this call opened the transaction.
            released: Whether the savepoint's ``RELEASE`` completed.

        Raises:
            asyncio.CancelledError: The caller's cancellation, which outranks an
                ordinary error.
            BaseException: See :meth:`_unwind_unit`.

        """
        if self._connection_quarantined:
            return
        recovery.observe()
        steps: list[tuple[str, Callable[[], Awaitable[object]]]] = []
        if self._db.in_transaction:
            if not released:
                steps.append(("ROLLBACK TO", lambda: self._db.execute(f"ROLLBACK TO {name}")))
                steps.append(("RELEASE", lambda: self._db.execute(f"RELEASE {name}")))
            if opened_transaction:
                steps.append(("rollback", self._db.rollback))
        await self._unwind_unit(
            recovery,
            exc,
            steps,
            unit=name,
            failure_reason=f"{name} could not unwind its savepoint",
        )

    async def _commit_or_recover(self) -> None:
        """Commit the current transaction; unwind or quarantine when the commit itself fails.

        Both runtime commit call sites — this one (via :meth:`_maybe_commit`)
        and :meth:`suspend_auto_commit`'s own clean-exit commit — go through
        this method rather than a bare ``self._db.commit()``. A ``COMMIT`` can
        fail on its own account (most concretely: a concurrent connection
        still holding a read lock when ``busy_timeout`` expires, reported as
        ``SQLITE_BUSY``) while the write transaction stays open on the
        connection in that case. Left alone, that open transaction would sit there
        until some later, unrelated write on the *same* connection committed
        it too, silently publishing the failed operation's changes alongside
        its own.

        On a commit failure, a rollback of the now-known-bad transaction is
        attempted:

        * If the transaction already closed on its own (``self._db.in_transaction``
          is already ``False`` — some commit failures do end it, e.g. a
          trigger-raised ``RAISE(ROLLBACK)`` surfacing at commit time), there is
          nothing left to unwind and the commit failure propagates unchanged.
        * If the rollback succeeds, the transaction is gone and the commit
          failure propagates — nothing from this window can become durable via
          a later commit.
        * If the rollback *also* fails, the connection's state cannot be
          trusted, so it is quarantined via :meth:`_quarantine_connection` —
          mirroring :meth:`_write_readback_savepoint`'s own unwind-failure
          handling -- so every later write that reaches the database fails
          fast with :class:`ConnectionQuarantinedError` instead of ever reaching a
          commit that could flush the orphaned transaction. A second
          interrupt raised by the rollback propagates as itself, ahead of the
          commit failure, exactly as in :meth:`_write_readback_savepoint`. A
          cancellation of the caller that arrives while the rollback runs, and
          the rollback completes, is not a failure: the store is not retired and
          the cancellation propagates in place of an ordinary commit failure (an
          original ``KeyboardInterrupt`` or ``SystemExit`` propagates as itself).

        **A cancellation during the commit itself is indeterminate.** The commit is
        not settled, so a call cancelled while its ``COMMIT`` is queued stops waiting at
        once and the statement still runs: the write may be durable although the call
        raised ``CancelledError``. This holds for a single call's own auto-commit as it
        does for the outermost window's. Treat the outcome as unknown and reconcile
        from a new store before repeating anything.

        Not weakened, and deliberately not retried: no application-level retry
        is added here, so a caller sees the real failure instead of it being
        silently absorbed — ``PRAGMA busy_timeout`` has already given SQLite
        every chance to succeed before this runs at all.

        Raises:
            BaseException: The original commit failure (chained to the
                rollback failure, via ``__cause__``, when the rollback also
                fails), a cancellation raised by the rollback itself, or the
                caller's cancellation, which takes the place of an ordinary
                commit failure only.

        """
        try:
            await self._db.commit()
        except BaseException as exc:
            if not self._db.in_transaction:
                raise
            recovery = self._new_recovery()
            recovery.observe()
            await self._unwind_unit(
                recovery,
                exc,
                [("rollback", self._db.rollback)],
                unit="commit_or_recover",
                failure_reason="commit failed and the compensating rollback also failed",
            )
            raise

    async def _maybe_commit(self) -> None:
        """Commit if auto-commit is not suspended.

        Fails fast with a typed error on a quarantined connection. This flag
        check is the fast path for the common commit; the hard backstop is the
        ``_QuarantinedConnection`` proxy on ``self._db`` — even a commit that
        skipped this check would raise on ``self._db.commit()``.

        The commit itself goes through :meth:`_commit_or_recover`, so a commit
        that fails on its own account (rather than the transaction body having
        already raised) is unwound — rolled back, or the connection quarantined
        if the rollback also fails — instead of leaving an open transaction for
        a later, unrelated commit on this connection to publish by accident.

        **Write-lock classification: relies on every caller, not on its own
        body.** Every one of this method's call sites is the last step of a
        guarded write already running under ``_write_lock`` — its own
        acquisition (``_insert_new_thought_row``, ``update_thought``,
        ``restore_thought``, ``delete_thought``, ``create_edge``,
        ``update_edge``, ``delete_edge``, ``store_embedding``,
        ``record_access``, ``flush_access_buffer``, ``create_action``,
        ``update_action``, ``cleanup_expired``, ``_insert_derived_row``,
        ``_insert_derived_edge``, ``_ensure_embedding_model_lock``) or a named
        caller's (``_increment_confirmation`` via ``_create_thought_with_dedup``
        / ``get_or_create`` / ``confirm_thought``; ``run_hygiene`` holds it
        directly). ``upsert_by_hash``
        reaches this method only via ``update_thought``'s own call on its
        matched-and-changed branch — its unchanged-match branch writes nothing
        and does not call this method at all. This method never acquires the
        write lock itself.

        **Nested-commit suppression, task-local.** ``run_hygiene`` sets
        :data:`_SUPPRESS_NESTED_AUTO_COMMIT` for the duration of its
        archive+GC unit so a nested public write it makes itself
        (``retire_orphan_reflections`` -> ``update_thought``) does not end
        that unit early with its own commit here — see that ContextVar's
        module-level docstring for why it is task-local rather than the
        instance-wide :attr:`_skip_auto_commit_depth`.

        Raises:
            ConnectionQuarantinedError: When the connection was already
                quarantined before this call.
            BaseException: Whatever :meth:`_commit_or_recover` raises when the
                ``COMMIT`` fails; its docstring says which failure wins. When its
                recovery quarantines the connection, the next call raises
                ``ConnectionQuarantinedError``.

        """
        self._ensure_connection_usable()
        if not self._skip_auto_commit and not _SUPPRESS_NESTED_AUTO_COMMIT.get():
            await self._commit_or_recover()

    async def _commit_if_written(self, *, wrote_anything: bool, opened_transaction: bool) -> None:
        """Commit what a write call wrote, else close only a transaction it opened.

        The shared finalization of a guarded write that may turn out to have
        written nothing (a conflict-as-reuse insert, a delete that matched no
        row, a flush of stale ids, a cleanup or hygiene pass whose candidates
        were all vetoed). The caller keeps its own computation of
        ``wrote_anything``; this method decides only what to do with it.

        **A call commits only what it wrote.** When ``wrote_anything`` is true
        the commit goes through :meth:`_maybe_commit`, so it is still deferred
        inside a :meth:`suspend_auto_commit` window and still recovers through
        :meth:`_commit_or_recover` when the ``COMMIT`` itself fails. When it is
        false there is nothing of this call's own to make durable, and a commit
        would durably apply whatever unrelated work the caller already had
        pending on the connection.

        **A call closes only a transaction it opened.** With nothing written,
        the transaction is rolled back -- never committed -- but only when the
        call itself opened it (``opened_transaction``, sampled by the caller
        before it touched the connection) and one is still open. A transaction
        the caller already held when the call started is left exactly as it
        was, inside or outside a :meth:`suspend_auto_commit` window. Both
        conditions are needed: ``opened_transaction`` alone does not say the
        transaction is still open, because an earlier step may already have
        ended it.

        The connection is read from ``self._db`` at call time, never cached:
        the slot is replaced when the connection is quarantined. A failing commit
        is recovered inside :meth:`_maybe_commit`. The rollback is settled
        (:meth:`_Recovery.settle`): a failing rollback propagates unchanged, and a
        cancellation that arrives while it is queued waits, bounded by a recovery
        deadline, for it to run before it propagates, quarantining the store only
        when the worker does not answer in time. Call it under the write lock, as
        the last step of the write.

        Args:
            wrote_anything: Whether this call wrote anything that must be made
                durable.
            opened_transaction: Whether this call, not its caller, opened the
                transaction it is finishing.

        Raises:
            ConnectionQuarantinedError: When the connection has been quarantined.

        """
        if wrote_anything:
            await self._maybe_commit()
        elif opened_transaction and self._db.in_transaction:
            await self._run_settled(
                self._new_recovery(), self._db.rollback, unit="commit_if_written", what="rollback"
            )

    # ------------------------------------------------------------------
    # Row -> Domain mappers (template methods — override in subclasses)
    # ------------------------------------------------------------------

    def _row_to_thought(self, row: aiosqlite.Row) -> ThoughtRecord:
        """Map a SQLite row to a ThoughtRecord.

        Override in subclasses to produce extended model types.

        Args:
            row: A row from the thought table.

        Returns:
            A ThoughtRecord domain model.

        """
        keys = row.keys()
        source_type_raw = row["source_type"] if "source_type" in keys else None
        confirmation_raw = row["confirmation_count"] if "confirmation_count" in keys else 0
        consolidated_raw = row["consolidated_from"] if "consolidated_from" in keys else None
        visibility_raw = row["visibility"] if "visibility" in keys else "selective"
        access_count_raw = row["access_count"] if "access_count" in keys else 0
        action_outcome_raw = row["action_outcome_score"] if "action_outcome_score" in keys else None
        last_accessed_at_raw = row["last_accessed_at"] if "last_accessed_at" in keys else None
        created_at_raw = row["created_at"] if "created_at" in keys else None
        updated_at_raw = row["updated_at"] if "updated_at" in keys else None
        expires_at_raw = row["expires_at"] if "expires_at" in keys else None
        valid_from_raw = row["valid_from"] if "valid_from" in keys else None
        valid_until_raw = row["valid_until"] if "valid_until" in keys else None
        metadata_json_raw = row["metadata_json"] if "metadata_json" in keys else "{}"
        provenance_raw = row["provenance"] if "provenance" in keys else None
        payloads = _read_stored_payloads(
            metadata_json_raw, provenance_raw, codec=self._payload_codec
        )
        _refuse_if_damaged("thought", row["thought_id"], payloads)
        pinned_raw = row["pinned"] if "pinned" in keys else 0
        archived_at_cycle_raw = row["archived_at_cycle"] if "archived_at_cycle" in keys else None
        archived_at_raw = row["archived_at"] if "archived_at" in keys else None
        return ThoughtRecord(
            thought_id=row["thought_id"],
            thought_type=ThoughtType(row["thought_type"]),
            essence=row["essence"],
            content=row["content"],
            priority=Priority(row["priority"]),
            lifecycle_status=LifecycleStatus(row["lifecycle_status"]),
            created_cycle=row["created_cycle"],
            updated_cycle=row["updated_cycle"],
            source=row["source"],
            confidence=row["confidence"],
            embedding_ref=row["embedding_ref"],
            source_type=(
                KnowledgeSource(source_type_raw) if source_type_raw else KnowledgeSource.EXPERIENCE
            ),
            confirmation_count=int(confirmation_raw) if confirmation_raw else 0,
            consolidated_from=_decode_consolidated(consolidated_raw),
            visibility=(
                ThoughtVisibility(visibility_raw) if visibility_raw else ThoughtVisibility.SELECTIVE
            ),
            access_count=int(access_count_raw) if access_count_raw else 0,
            action_outcome_score=(
                float(action_outcome_raw) if action_outcome_raw is not None else None
            ),
            last_accessed_at=last_accessed_at_raw,
            created_at=created_at_raw,
            updated_at=updated_at_raw,
            expires_at=expires_at_raw,
            valid_from=valid_from_raw,
            valid_until=valid_until_raw,
            metadata=payloads.metadata,
            provenance=payloads.provenance,
            pinned=bool(pinned_raw),
            archived_at_cycle=(
                int(archived_at_cycle_raw) if archived_at_cycle_raw is not None else None
            ),
            archived_at=archived_at_raw,
        )

    async def _get_thought_row(self, thought_id: str) -> aiosqlite.Row | None:
        """Fetch a raw thought row without applying retrieval hooks.

        Args:
            thought_id: UUID of the thought.

        Returns:
            Raw SQLite row, or ``None`` if not found.

        """
        columns = await self._candidate_select_list()
        cursor = await self._db.execute(
            f"SELECT {columns} FROM thought WHERE thought_id = ?",  # noqa: S608 -- columns come from the schema
            (thought_id,),
        )
        return await cursor.fetchone()

    async def _fetch_thought_rows(
        self, sql: str, params: Sequence[object]
    ) -> Iterable[aiosqlite.Row]:
        """Fetch rows of ``thought`` that the caller will hydrate.

        Reads the database encoding first (see :meth:`_database_codec`), which the
        synchronous mapper cannot do itself.

        Args:
            sql: A ``SELECT`` over the ``thought`` table, with ``?`` placeholders.
            params: The values bound to the placeholders.

        Returns:
            The rows.

        """
        await self._database_codec()
        cursor = await self._db.execute(sql, params)
        return await cursor.fetchall()

    async def _get_thought_row_versioned(self, thought_id: str) -> _VersionedThoughtRow | None:
        """Fetch a raw thought row together with the restore epoch, in one statement.

        The row, whether the epoch key exists, its raw value and its
        fingerprint all come from a single ``SELECT``, so they describe one
        snapshot of the database: a restore cannot land between the row and
        the epoch a token built from them would carry. Presence and value are
        separate columns because a scalar subquery cannot tell an absent key
        from a stored ``NULL``, and the value is validated in Python, by the
        rule the CLI's reader uses, because a SQL ``CAST`` would turn a
        malformed value into a number silently.

        Args:
            thought_id: UUID of the thought.

        Returns:
            The row with its epoch, or ``None`` if there is no such thought
            (then nothing about the epoch is read or validated).

        Raises:
            MalformedRestoreEpochError: If the row exists and the stored epoch
                is not a non-negative integer.

        """
        columns = await self._candidate_select_list()
        cursor = await self._db.execute(
            f"SELECT {columns}, "  # noqa: S608 -- the interpolated SQL is a module constant; every value is bound
            "EXISTS(SELECT 1 FROM _metadata WHERE key = ?) AS _epoch_present, "
            "(SELECT value FROM _metadata WHERE key = ?) AS _epoch_raw, "
            f"{RESTORE_EPOCH_FINGERPRINT_SQL} AS _epoch_fingerprint "
            "FROM thought WHERE thought_id = ?",
            (
                RESTORE_EPOCH_METADATA_KEY,
                RESTORE_EPOCH_METADATA_KEY,
                RESTORE_EPOCH_METADATA_KEY,
                thought_id,
            ),
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        epoch = interpret_restore_epoch(present=bool(row["_epoch_present"]), raw=row["_epoch_raw"])
        return _VersionedThoughtRow(row=row, epoch=epoch, fingerprint=row["_epoch_fingerprint"])

    @staticmethod
    def _decode_thought_token(
        expected_revision: RevisionToken | None, *, thought_id: str | None
    ) -> DecodedRevisionToken | None:
        """Read the ``expected_revision`` a thought write was given, as an argument check.

        Called before anything is read, so a token that cannot belong to the
        call is refused without touching storage.

        Args:
            expected_revision: The token the caller passed, or ``None``.
            thought_id: The thought the call targets, or ``None`` when the
                target is not known yet (``upsert_by_hash`` learns it from its
                content-hash probe and compares the id afterwards).

        Returns:
            The decoded token, or ``None`` when no expectation was given.

        Raises:
            InvalidRevisionTokenError: If the token is malformed, has an
                unknown version prefix, or was issued for another entity type
                or, when ``thought_id`` is given, another id.

        """
        if expected_revision is None:
            return None
        decoded = decode_revision_token(expected_revision)
        decoded.require_target(entity="thought", entity_id=thought_id)
        return decoded

    async def _read_thought_row_for_write(
        self, thought_id: str, expectation: DecodedRevisionToken | None
    ) -> tuple[aiosqlite.Row, str | None]:
        """Read the thought row a guarded write starts from, applying the early check.

        Without an expectation this is the plain row read of the thought.
        With one, the row is read together with the
        restore epoch (one statement), and the token must name exactly that
        epoch and the row's ``revision``. This runs before any validation of
        the stored state, so a caller whose token is stale hears
        ``StaleDataError`` rather than whatever the changed row would have
        tripped. It runs outside any write unit: nothing is open to unwind, and
        a caller's own transaction is left as it was.

        Args:
            thought_id: UUID of the thought.
            expectation: The decoded ``expected_revision``, or ``None``.

        Returns:
            The raw row, and the fingerprint of the stored epoch the read saw
            (to be bound into the guarded write), or ``None`` for it when no
            expectation was given.

        Raises:
            ThoughtNotFoundError: If the thought does not exist.
            MalformedRestoreEpochError: If an expectation was given and the
                stored restore epoch is not a non-negative integer.
            StaleDataError: If the token's epoch or revision is not the
                current one.

        """
        if expectation is None:
            row = await self._get_thought_row(thought_id)
            if row is None:
                raise ThoughtNotFoundError(thought_id)
            return row, None
        read = await self._get_thought_row_versioned(thought_id)
        if read is None:
            raise ThoughtNotFoundError(thought_id)
        if expectation.epoch != read.epoch or expectation.revision != int(read.row["revision"]):
            raise StaleDataError(
                entity_type="ThoughtRecord",
                entity_id=thought_id,
                expected_version=expectation.revision,
            )
        return read.row, read.fingerprint

    async def _read_thought_row_for_delete(
        self, thought_id: str, expectation: DecodedRevisionToken
    ) -> tuple[aiosqlite.Row, str]:
        """Read the thought row a conditional delete starts from, applying the early check.

        Unlike a conditional update, a conditional delete has no
        ``ThoughtNotFoundError``: the caller holds a token for a row, and a row
        that is gone is a row that moved, so an absent thought is stale too.
        The row and the restore epoch come from one statement, read inside the
        transaction the delete itself opened (or the caller's own), so the
        journal's before image and the epoch fingerprint bound into the
        ``DELETE`` are the ones the check was made on. The read happens whether
        journaling is on or not.

        Args:
            thought_id: UUID of the thought.
            expectation: The decoded ``expected_revision``.

        Returns:
            The raw row, and the fingerprint of the stored epoch the read saw.

        Raises:
            StaleDataError: If the thought is absent, or the token's epoch or
                revision is not the current one.
            MalformedRestoreEpochError: If the thought exists and the stored
                restore epoch is not a non-negative integer.

        """
        read = await self._get_thought_row_versioned(thought_id)
        if (
            read is None
            or expectation.epoch != read.epoch
            or expectation.revision != int(read.row["revision"])
        ):
            raise StaleDataError(
                entity_type="ThoughtRecord",
                entity_id=thought_id,
                expected_version=expectation.revision,
            )
        return read.row, read.fingerprint

    def _thought_write_guard(
        self, thought_id: str, revision: int, epoch_fingerprint: str | None
    ) -> tuple[str, tuple[object, ...]]:
        """Build the guard clause of a thought ``UPDATE``, with its parameters.

        Without an expectation this is the row identity plus the ``revision``
        the call read. With one, the same statement also
        requires the stored restore epoch to still be what the early read saw,
        compared through its lossless fingerprint, so a restore (or any change
        to the stored value, a malformed one included) that commits after the
        early check makes the guard match nothing.

        Args:
            thought_id: UUID of the thought.
            revision: The ``revision`` read at the start of the call.
            epoch_fingerprint: The fingerprint the early read fetched, or
                ``None`` when no expectation was given.

        Returns:
            The ``WHERE`` clause and the parameters for its placeholders.

        """
        guard = self._CORE_UPDATE_GUARD
        params: tuple[object, ...] = (thought_id, revision)
        if epoch_fingerprint is not None:
            guard = f"{guard} AND {RESTORE_EPOCH_FINGERPRINT_SQL} = ?"
            params = (*params, RESTORE_EPOCH_METADATA_KEY, epoch_fingerprint)
        return guard, params

    async def _get_edge_row(self, edge_id: str) -> aiosqlite.Row | None:
        # Write-lock classification: not a write path at all -- a plain SELECT.
        """Fetch a raw edge row without applying transformations.

        Args:
            edge_id: UUID of the edge.

        Returns:
            Raw SQLite row, or ``None`` if not found.

        """
        columns = await self._edge_select_list()
        cursor = await self._db.execute(
            f"SELECT {columns} FROM edge WHERE edge_id = ?",  # noqa: S608 -- columns come from the schema
            (edge_id,),
        )
        return await cursor.fetchone()

    async def _get_row_versioned(
        self, table: Literal["edge", "action"], entity_id: str
    ) -> _VersionedRow | None:
        """Fetch a raw edge or action row together with the restore epoch, in one statement.

        The counterpart of :meth:`_get_thought_row_versioned` for the two other
        entities: the row, whether the epoch key exists, its raw value and its
        fingerprint all come from a single ``SELECT``, so they describe one
        snapshot of the database, and the value is validated in Python by the
        rule the CLI's reader uses.

        Args:
            table: ``"edge"`` or ``"action"``; the id column is ``<table>_id``.
            entity_id: UUID of the edge or action.

        Returns:
            The row with its epoch, or ``None`` if there is no such row (then
            nothing about the epoch is read or validated).

        Raises:
            MalformedRestoreEpochError: If the row exists and the stored epoch
                is not a non-negative integer.

        """
        columns = await self._edge_select_list() if table == "edge" else f"{table}.*"
        cursor = await self._db.execute(
            f"SELECT {columns}, "  # noqa: S608 -- table is one of two literals; every value is bound
            "EXISTS(SELECT 1 FROM _metadata WHERE key = ?) AS _epoch_present, "
            "(SELECT value FROM _metadata WHERE key = ?) AS _epoch_raw, "
            f"{RESTORE_EPOCH_FINGERPRINT_SQL} AS _epoch_fingerprint "
            f"FROM {table} WHERE {table}_id = ?",
            (
                RESTORE_EPOCH_METADATA_KEY,
                RESTORE_EPOCH_METADATA_KEY,
                RESTORE_EPOCH_METADATA_KEY,
                entity_id,
            ),
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        epoch = interpret_restore_epoch(present=bool(row["_epoch_present"]), raw=row["_epoch_raw"])
        return _VersionedRow(row=row, epoch=epoch, fingerprint=row["_epoch_fingerprint"])

    # ------------------------------------------------------------------
    # ThoughtRecord CRUD
    # ------------------------------------------------------------------

    _CORE_INSERT_SQL = (
        "INSERT INTO thought "
        "(thought_id, thought_type, essence, content, content_hash, priority, "
        " lifecycle_status, created_cycle, updated_cycle, source, "
        " confidence, embedding_ref, source_type, confirmation_count, "
        " consolidated_from, visibility, access_count, action_outcome_score, "
        " last_accessed_at, created_at, updated_at, expires_at, "
        " valid_from, valid_until, "
        " metadata_json, provenance, pinned, archived_at_cycle, archived_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, "
        "?, ?, ?)"
    )

    async def _execute_thought_insert(self, thought: ThoughtRecord) -> bool:
        """Run the single-row thought ``INSERT`` and say whether a row was stored.

        A ``BEFORE INSERT`` trigger that ends in ``RAISE(IGNORE)`` skips the row
        without an error, and the statement then reports no changed row. The answer
        is the statement's own cursor, read here, before anything else runs on the
        connection: ``changes()`` is displaced by the next statement, and
        ``total_changes`` moves for a trigger's own audit insert even when the row
        was skipped. A connection with ``PRAGMA count_changes=ON`` hands the count
        back as a result row and reports ``rowcount`` 0 until that row is consumed,
        so the cursor is drained first. Every package-owned thought insert is one
        ``execute`` of one row; this is never an ``executemany``.

        Args:
            thought: The record to insert.

        Returns:
            ``True`` when the row was stored, ``False`` when a trigger skipped it.

        """
        cursor = await self._db.execute(
            self._CORE_INSERT_SQL, self._thought_to_core_params(thought)
        )
        await cursor.fetchall()
        return cursor.rowcount != 0

    @staticmethod
    def _vetoed_insert_error(thought_id: str) -> EngravaError:
        """Build the error for a thought insert that a ``BEFORE INSERT`` trigger skipped.

        Args:
            thought_id: The id of the thought that was not stored.

        Returns:
            The error to raise from inside the insert's own savepoint, so that the
            unwind removes whatever the trigger wrote.

        """
        return EngravaError(
            "create_thought: a BEFORE INSERT trigger on thought skipped the insert of "
            f"{thought_id}; nothing was stored."
        )

    def _thought_to_core_params(self, thought: ThoughtRecord) -> tuple[object, ...]:
        """Extract core SQL parameters from a ThoughtRecord.

        Computes ``content_hash`` deterministically from
        ``thought.content`` (SHA-256 of the UTF-8 bytes, no normalization),
        so duplicate detection is always based on byte-exact content.

        Serializes ``thought.metadata`` with ``ensure_ascii=False`` so
        non-ASCII attribute values (speaker names, language strings,
        ...) survive a write/read round trip byte-exact.

        Serializes ``thought.provenance`` via ``model_dump_json`` when
        present, or ``None`` (a SQL NULL) when absent — so a thought with no
        provenance writes a NULL column.

        Args:
            thought: The thought record.

        Returns:
            Tuple of parameter values for ``_CORE_INSERT_SQL``.

        """
        return (
            thought.thought_id,
            thought.thought_type.value,
            thought.essence,
            thought.content,
            _compute_content_hash(thought.content),
            thought.priority.value,
            thought.lifecycle_status.value,
            thought.created_cycle,
            thought.updated_cycle,
            thought.source,
            thought.confidence,
            thought.embedding_ref,
            thought.source_type.value,
            thought.confirmation_count,
            _encode_consolidated(thought.consolidated_from),
            thought.visibility.value,
            thought.access_count,
            thought.action_outcome_score,
            thought.last_accessed_at,
            thought.created_at,
            thought.updated_at,
            thought.expires_at,
            thought.valid_from,
            thought.valid_until,
            json.dumps(thought.metadata, ensure_ascii=False),
            _encode_provenance(thought.provenance),
            int(thought.pinned),
            thought.archived_at_cycle,
            thought.archived_at,
        )

    #: Guard clause every core thought UPDATE carries: the row identity plus the
    #: ``revision`` this call read. The engine itself increments ``revision`` by
    #: one on every guarded write, while the result fits a signed 64-bit integer
    #: (``revision = revision + 1`` in the same
    #: statement that checks it — see :func:`_build_update_sql`'s
    #: ``bump_column``), so a write is rejected whenever *any* other guarded
    #: write landed since this call's own read, or the row was deleted — the two
    #: cases ``rowcount == 0`` cannot tell apart. Being on *every* update, it
    #: also rejects an edit that shares no column with the row-version-moving
    #: one; the public docstrings say both rather than implying a general
    #: staleness check. ``updated_cycle`` is not this guard's column: it is a
    #: cognitive-recency signal nothing in this store advances on its own, and
    #: is not safe to overload as a write counter.
    _CORE_UPDATE_GUARD = "thought_id = ? AND revision = ?"

    def _thought_to_core_columns(self, thought: ThoughtRecord) -> dict[str, object]:
        """Map a ThoughtRecord to the column values an UPDATE may write.

        Mirrors :py:meth:`_thought_to_core_params` for the value encoding of
        every column, but keyed by column name rather than positional so an
        update can write a **subset**. That is what keeps an edit from
        rewriting columns it does not own: high-volume telemetry
        (``access_count``, ``last_accessed_at``) and ``confirmation_count`` are
        maintained by other operations, and a whole-record write would silently
        roll back whatever they stored since the row was read.

        Two columns are absent, for different reasons. ``thought_id``
        identifies the row being updated, so it is correctly not assignable
        here. ``content_hash`` is not written by any update, so editing
        ``content`` leaves the stored hash pointing at the superseded text and
        content-hash deduplication then matches the row on content it no
        longer holds.

        Args:
            thought: The thought record to encode.

        Returns:
            Mapping of column name to the SQL value for that column.

        """
        return {
            "thought_type": thought.thought_type.value,
            "essence": thought.essence,
            "content": thought.content,
            "priority": thought.priority.value,
            "lifecycle_status": thought.lifecycle_status.value,
            "created_cycle": thought.created_cycle,
            "updated_cycle": thought.updated_cycle,
            "source": thought.source,
            "confidence": thought.confidence,
            "embedding_ref": thought.embedding_ref,
            "source_type": thought.source_type.value,
            "confirmation_count": thought.confirmation_count,
            "consolidated_from": _encode_consolidated(thought.consolidated_from),
            "visibility": thought.visibility.value,
            "access_count": thought.access_count,
            "action_outcome_score": thought.action_outcome_score,
            "last_accessed_at": thought.last_accessed_at,
            "created_at": thought.created_at,
            "updated_at": thought.updated_at,
            "expires_at": thought.expires_at,
            "valid_from": thought.valid_from,
            "valid_until": thought.valid_until,
            "metadata_json": json.dumps(thought.metadata, ensure_ascii=False),
            "provenance": _encode_provenance(thought.provenance),
            "pinned": int(thought.pinned),
            "archived_at_cycle": thought.archived_at_cycle,
            "archived_at": thought.archived_at,
        }

    def _thought_update_columns(
        self,
        current: ThoughtRecord,
        updated: ThoughtRecord,
    ) -> dict[str, object]:
        """Return the columns an edit owns: what it changed, plus the stamp.

        A column is owned when the operation gave it a new value; everything
        else keeps whatever is in storage, including values written by another
        writer since ``current`` was read. ``updated_at`` is always owned
        because :py:meth:`ThoughtRecord.evolve` restamps it on every edit.

        Args:
            current: The record as it was read at the start of the operation.
            updated: The record the operation wants to persist.

        Returns:
            Mapping of column name to SQL value, never empty.

        """
        before = self._thought_to_core_columns(current)
        after = self._thought_to_core_columns(updated)
        columns = {name: value for name, value in after.items() if before[name] != value}
        columns["updated_at"] = after["updated_at"]
        return columns

    async def _read_back_thought(self, thought_id: str) -> ThoughtRecord:
        """Re-read a thought a write just landed on.

        The record handed back to the caller — and the ``after`` image written
        to the journal — must be the row that is actually stored, not the
        in-memory picture the operation intended to store. Only a read after
        the write can tell the two apart once updates are partial.

        Args:
            thought_id: UUID of the thought.

        Returns:
            The thought as it is stored now.

        Raises:
            ThoughtNotFoundError: If the row no longer exists, so the write
                cannot be confirmed and no record may be reported for it.

        """
        row = await self._get_thought_row(thought_id)
        if row is None:
            raise ThoughtNotFoundError(thought_id)
        return self._row_to_thought(row)

    async def _get_thought_by_content_hash(
        self,
        content_hash: str,
        *,
        scope: str | None,
    ) -> ThoughtRecord | None:
        """Return the first usable thought of ``scope`` whose ``content_hash`` matches.

        Used by opt-in ingest deduplication to detect existing rows
        with identical content *in the candidate's own scope*: identical
        content in two scopes is two rows. The scope is the string at
        ``metadata["scope"]``; the default scope (an absent key or a JSON
        ``null``) matches only rows of the default scope, through SQL ``IS``.
        A row holding an off-grammar scope, or a ``metadata_json`` that is not
        valid JSON, is never a match, because every candidate's scope is
        grammar-valid or the default. Text with a NUL byte is not valid JSON
        here either: SQLite reads the part before the NUL and calls it valid,
        but the row cannot be decoded, so the scan skips it like any other row
        whose payloads do not decode.
        Pre-core-10 thoughts whose hash has not been backfilled have
        ``content_hash IS NULL`` and are therefore not eligible for deduplication.

        The query narrows by the indexed ``content_hash`` first and tests the
        scope on the few rows that remain, with the same exact key match the
        scope's own selector uses (see
        :meth:`~engrava.domain.models.filters.FieldPredicate.compile`), so the
        scope SQL reads is the scope the decoded record carries. The candidates
        are fetched **one at a time**, in the order SQLite yields them, and the
        scan stops at the first usable one: a row is usable when its two stored
        payloads, ``metadata_json`` and ``provenance``, decode and validate
        (see :meth:`_candidate_decodes`). In a UTF-8 database those two columns
        travel as bytes (see :meth:`_candidate_select_list`), so text the driver
        could not decode reaches that check instead of failing the fetch. A
        candidate whose payloads do not decode is skipped; the mapper
        :meth:`_row_to_thought` then runs on the usable row **outside** that
        check, so its own errors, and a failure in any other column, propagate.

        Args:
            content_hash: Lowercase hex SHA-256 digest of the candidate
                thought's content.
            scope: The candidate's scope, or ``None`` for the default scope.

        Returns:
            The first usable matching ``ThoughtRecord``, or ``None`` if no row
            matches or none has payloads that decode.

        """
        columns = await self._candidate_select_list()
        scope_clause = compile_effective_predicate(
            scope_key_of_value(scope).selector(), None, column="metadata_json"
        )
        if scope_clause is None:
            msg = f"scope must be None or a name within the scope grammar, got {scope!r}"
            raise ValueError(msg)
        scope_sql, scope_params = scope_clause
        cursor = await self._db.execute(
            f"SELECT {columns} FROM thought WHERE content_hash = ? AND {scope_sql}",  # noqa: S608 - columns come from the schema
            (content_hash, *scope_params),
        )
        try:
            while (row := await cursor.fetchone()) is not None:
                if self._candidate_decodes(row):
                    return self._row_to_thought(row)
                self._warn_candidate_skipped(row)
        finally:
            await cursor.close()
        return None

    def _warn_candidate_skipped(self, row: aiosqlite.Row) -> None:
        """Log one WARNING naming a by-hash candidate the lookup skipped as undecodable.

        The lookup is the one read that skips a damaged record instead of
        refusing it (a read whose skip is safe: the candidate is only a possible
        match). The record is named so the damage does not stay silent. The text
        is :class:`~engrava.domain.exceptions.CorruptRecordError`'s fixed message
        (kind, id, columns, cause types): no stored text, and no ``exc_info``.
        A row is named once per write call, however many times the call looks
        (see :func:`_warn_once_per_candidate`); a lookup outside a write names it
        on every look.

        Args:
            row: The skipped candidate row, with its id and both payloads.

        """
        warned = _WARNED_CANDIDATES.get()
        if warned is not None:
            if row["thought_id"] in warned:
                return
            warned.add(row["thought_id"])
        found = _read_stored_payloads(
            row["metadata_json"], row["provenance"], codec=self._payload_codec
        )
        logger.warning(
            "by-hash lookup skipped a candidate: %s",
            str(CorruptRecordError("thought", row["thought_id"], found.columns, found.cause_types)),
        )

    async def _candidate_select_list(self) -> str:
        """Return the by-hash lookup's select list: every column, the payloads safe to read.

        In a **UTF-8** database ``metadata_json`` and ``provenance`` are selected
        as ``CAST(... AS BLOB)`` under their own names, so the driver never
        converts their text: bytes that are not valid UTF-8 would otherwise fail
        the fetch of the row, before the lookup could decide to skip it. A cast
        TEXT value arrives as UTF-8 bytes and a BLOB value as the bytes stored,
        which are read as UTF-8 too.

        In a **UTF-16** database a cast would hand back UTF-16 bytes, so the two
        columns are selected as they are, and a TEXT payload arrives as text, as
        everywhere else. A BLOB value arrives as the bytes stored, which
        :func:`_stored_text` reads as UTF-16 text there. The database encoding
        is read once (see :meth:`_database_codec`); the column list is kept until
        the schema is ensured again.

        Returns:
            A comma-separated select list for the ``thought`` table.

        """
        await self._database_codec()
        if self._candidate_columns_sql is None:
            self._candidate_columns_sql = await self._payload_safe_select_list("thought")
        return self._candidate_columns_sql

    async def _edge_select_list(self) -> str:
        """Return the select list of a read that hydrates ``edge`` rows.

        The edge counterpart of :meth:`_candidate_select_list`: every column of
        ``edge``, with ``metadata_json`` read as bytes in a UTF-8 database, so an
        invalid UTF-8 payload reaches the payload check and is named instead of
        failing inside the driver with an error that quotes the stored text.

        Returns:
            A comma-separated select list for the ``edge`` table.

        """
        await self._database_codec()
        if self._edge_columns_sql is None:
            self._edge_columns_sql = await self._payload_safe_select_list("edge")
        return self._edge_columns_sql

    async def _payload_safe_select_list(self, table: Literal["thought", "edge"]) -> str:
        """Build the select list of ``table`` with its payload columns read safely.

        Args:
            table: ``"thought"`` or ``"edge"``.

        Returns:
            A comma-separated select list in the table's own column order.

        """
        return await _payload_safe_columns(self._db, table, await self._database_codec())

    async def _database_codec(self) -> str:
        """Return the codec that reads this database's stored payload bytes.

        SQLite reads a BLOB as text in the database encoding, so a payload stored
        as one is read here in that encoding: ``utf-8``, ``utf-16-le`` or
        ``utf-16-be``. ``PRAGMA encoding`` is read once per store and kept until
        the schema is ensured again (first reads that overlap may each read it;
        they agree); a database's encoding is fixed once it has a table. Every
        async path that fetches a row for hydration awaits this first (the row
        fetchers do), because the mapper that decodes the row is synchronous and
        cannot read it.

        Returns:
            The Python codec name for the database encoding.

        """
        if self._payload_codec is None:
            self._payload_codec = await _read_payload_codec(self._db)
        return self._payload_codec

    def _candidate_decodes(self, row: aiosqlite.Row) -> bool:
        """Return whether a by-hash candidate row's two stored payloads can become a record.

        Decodes and validates ``metadata_json`` and ``provenance`` exactly as
        hydration does (see :func:`_validate_stored_payloads`) and nothing else:
        the overridable mapper is not called here, and no other column is read.
        Hand-written SQL can leave a row that SQLite accepts but whose payloads
        no record can hold: invalid UTF-8, an integer past Python's digit
        limit, an array in the metadata, nesting past the recursion limit, or
        provenance that is not a provenance object.

        Args:
            row: A candidate row from :meth:`_get_thought_by_content_hash`.

        Returns:
            ``True`` when both payloads decode and validate, ``False`` when
            either raises one of the decoding or validation errors (a
            ``UnicodeDecodeError``, any ``ValueError`` -- which covers
            ``JSONDecodeError`` and the integer digit limit --, a pydantic
            ``ValidationError``, or a ``RecursionError``).

        """
        try:
            _validate_stored_payloads(
                row["metadata_json"], row["provenance"], codec=self._payload_codec
            )
        except _PAYLOAD_ERRORS:
            return False
        return True

    def _row_payloads(self, row: aiosqlite.Row | Mapping[str, object]) -> _StoredPayloads:
        """Read the two stored payloads of a fetched ``thought`` row and report the damage.

        The row must come from a read that fetched the payloads safely (see
        :meth:`_candidate_select_list`) after the database encoding was read.

        Args:
            row: A ``thought`` row with its ``metadata_json`` and ``provenance``.

        Returns:
            What :func:`_read_stored_payloads` found.

        """
        names = row.keys()
        return _read_stored_payloads(
            cast("str | bytes | None", row["metadata_json"] if "metadata_json" in names else "{}"),
            cast("str | bytes | None", row["provenance"] if "provenance" in names else None),
            codec=self._payload_codec,
        )

    def _repair_view(
        self, row: aiosqlite.Row, payloads: _StoredPayloads
    ) -> tuple[aiosqlite.Row, tuple[str, ...]]:
        """Return the row a repair builds on, and the payload columns that were damaged.

        A row with no damaged column is returned as it is. Otherwise each damaged
        column reads as empty, so the record can be hydrated for the repair's
        write and journal before-image without any text the store could not read.

        Args:
            row: The stored row, from a read that fetched the payloads safely.
            payloads: What :func:`_read_stored_payloads` found in it.

        Returns:
            The row to hydrate, and the damaged columns (empty when none).

        """
        if not payloads.columns:
            return row, ()
        return cast("aiosqlite.Row", _SanitizedRow(row, payloads.columns)), payloads.columns

    async def _refuse_unparseable_provenance(self, thought_id: str) -> None:
        """Raise :class:`CorruptRecordError` if SQLite itself cannot parse a thought's provenance.

        The error has ``repair_blocked=True``. Run inside the repair's transaction,
        before its write: an ``UPDATE`` that sets ``provenance``, a ``DELETE`` or an
        ``INSERT OR REPLACE`` of a row whose stored ``provenance`` the expression
        indexes cannot evaluate fails inside SQLite (see
        :mod:`~engrava.infrastructure.sqlite.core.payload_indexes`). The check
        evaluates those expressions and returns no content.

        Args:
            thought_id: The thought the repair would change or delete.

        Raises:
            CorruptRecordError: With ``repair_blocked=True``, naming the thought and
                ``provenance``.

        """
        await refuse_unparseable_provenance(self._db, [thought_id])

    async def _refuse_damaged_thoughts(self, thought_ids: Sequence[str]) -> None:
        """Raise :class:`CorruptRecordError` if any of these stored thoughts is damaged.

        The check a unit makes before its first write, for the records it would
        write (see :func:`_refuse_damaged_stored_thoughts`).

        Args:
            thought_ids: The ids of the thoughts the unit would write, in the
                order it would meet them.

        Raises:
            CorruptRecordError: Naming the first damaged thought.

        """
        await _refuse_damaged_stored_thoughts(self._db, thought_ids)

    async def _increment_confirmation(
        self,
        existing: ThoughtRecord,
    ) -> ThoughtRecord:
        """Record a confirmation in ``confirmation_count`` for an existing thought.

        **Write-lock classification: under the lock via callers, not its own
        body.** Called only from ``_create_thought_with_dedup``,
        ``get_or_create`` and :meth:`confirm_thought`, all of which hold
        ``_write_lock`` for their whole window.

        Implements the dedup-hit branch of ``create_thought`` and the write
        of :meth:`confirm_thought`.  The bump is
        **relative** — ``confirmation_count = confirmation_count + 1``
        evaluated by SQLite against the stored row — so a confirmation
        recorded by another writer since ``existing`` was read is counted
        too, instead of being overwritten by an absolute value derived from
        a stale read.  ``updated_at`` is not written and ``revision`` is not
        bumped: a confirmation is engine telemetry, not an edit of the
        record, so a caller-set ``updated_at`` survives it.
        The row is read back so the returned record and the journal ``after``
        image carry the count that is actually stored.

        **Commits once, after the journal append, not before it.**
        ``self._journal.append()`` does not commit on its own (see its
        docstring: the caller is responsible, via ``_maybe_commit``) — writing
        the UPDATE, committing, and only then appending to the journal would
        leave that append's own INSERT permanently uncommitted whenever this
        call runs inside :meth:`_serialize_dedup_probe`'s window, since that
        guard takes no commit responsibility of its own (see its docstring).
        Ordering the write, the read-back and the journal append *before* the
        single ``_maybe_commit()`` call makes this method — the thing actually
        doing the writing — responsible for making all of it durable in one
        step, rather than depending on a caller several frames up to notice a
        write it cannot see.

        **The write, its confirming read-back, and its journal entry are one
        failure-atomic unit**, via :meth:`_write_readback_savepoint` — see
        :meth:`update_thought` for what that protects against. A failed or
        cancelled journal append here unwinds this call's own ``UPDATE`` too.

        Args:
            existing: The thought already in the database.

        Returns:
            The stored thought, read back after the bump.

        Raises:
            ThoughtNotFoundError: If the row disappeared between the
                read of ``existing`` and this bump, so no confirmation was
                recorded.

        """
        async with self._write_readback_savepoint("increment_confirmation", begin="IMMEDIATE"):
            cursor = await self._db.execute(
                "UPDATE thought SET confirmation_count = confirmation_count + 1 "
                "WHERE thought_id = ?",
                (existing.thought_id,),
            )
            if cursor.rowcount == 0:
                raise ThoughtNotFoundError(existing.thought_id)

            after = await self._read_back_thought(existing.thought_id)

            if self._journal is not None:
                await self._journal.append(
                    mutation_type="UPDATE_THOUGHT",
                    target_id=existing.thought_id,
                    delta={
                        "before": existing.model_dump(mode="json"),
                        "after": after.model_dump(mode="json"),
                    },
                )

        await self._maybe_commit()
        return after

    async def _begin_dedup_write_lock(
        self, *, operation: str, recovery: _Recovery | None = None
    ) -> None:
        # Write-lock classification: under _write_lock via callers, not its
        # own body -- reached only from _serialize_dedup_probe, itself only
        # called from _create_thought_with_dedup / get_or_create /
        # upsert_by_hash / confirm_thought, all four of which hold _write_lock
        # for their whole window. (This method's own name coincidentally
        # contains the substring "_write_lock" -- it does not touch that
        # attribute; it implements the *separate*, cross-connection BEGIN
        # IMMEDIATE lock.)
        """Open the dedup probe-and-insert window with ``BEGIN IMMEDIATE``.

        Issued in place of letting the probe's ``SELECT`` open an implicit
        *deferred* transaction, so the write lock is acquired **before** the
        probe runs rather than only when the eventual ``INSERT``/``UPDATE``
        needs it. A deferred transaction lets two connections both pass the
        probe unlocked and then discover the conflict only at the write —
        ``SQLITE_BUSY`` mid-transaction, the classic embedded-SQLite deadlock
        shape. Immediate mode surfaces contention at the boundary a caller can
        actually act on: before anything has been read for this call.

        ``PRAGMA busy_timeout`` already makes SQLite wait for the lock inside
        a single ``BEGIN IMMEDIATE`` call. This adds a bounded number of
        further attempts, with a short backoff between them, for contention
        that outlasts that wait — and converts the final failure into
        :class:`WriteContentionError` instead of leaking the raw
        :class:`sqlite3.OperationalError`. An ``OperationalError`` that is
        *not* busy/lock contention (e.g. a genuine I/O failure) is never
        retried and propagates unchanged — retrying could not fix it, and
        mislabelling it as contention would hide the real cause.

        Each attempt is settled (:meth:`_Recovery.settle`): a cancellation that arrives
        while an attempt is queued waits, bounded by the unit's recovery deadline, for the
        statement to run, so :meth:`_serialize_dedup_probe` sees a transaction this call
        opened and rolls it back. A cancellation never starts another attempt.

        Args:
            operation: Name of the calling public method, carried onto
                :class:`WriteContentionError` for a caller that logs or
                branches on it.
            recovery: The unit's recovery, shared with the probe's own unwind so that the
                whole has one deadline. A fresh one when ``None``.

        Raises:
            WriteContentionError: The write lock could not be acquired after
                :data:`_DEDUP_BEGIN_MAX_ATTEMPTS` attempts.
            sqlite3.OperationalError: Some other, non-busy failure opening the
                transaction.
            asyncio.CancelledError: The caller's cancellation, once the statement that
                was queued has run, or once the unit's recovery deadline has passed
                without it finishing, which quarantines the connection.

        """
        recovery = recovery if recovery is not None else self._new_recovery()
        attempt = 0
        while True:
            attempt += 1
            settled = await recovery.settle(lambda: self._db.execute("BEGIN IMMEDIATE"))
            failure = settled.failure
            if (
                isinstance(failure, sqlite3.OperationalError)
                and settled.cancellation is None
                and _is_busy_error(failure)
            ):
                if attempt >= _DEDUP_BEGIN_MAX_ATTEMPTS:
                    raise WriteContentionError(operation=operation, attempts=attempt) from failure
                await asyncio.sleep(_DEDUP_BEGIN_RETRY_BASE_SECONDS * (2 ** (attempt - 1)))
                continue
            await self._conclude_statement(settled, unit=operation, what="BEGIN")
            return

    @contextlib.asynccontextmanager
    async def _serialize_dedup_probe(self, *, operation: str) -> AsyncIterator[bool]:
        # Write-lock classification: under _write_lock via callers, not its
        # own body -- see _begin_dedup_write_lock's note; the same four
        # callers hold _write_lock around this method's whole window too.
        """Take the cross-connection write lock for a probe-and-row window.

        Opens ``BEGIN IMMEDIATE`` (via :meth:`_begin_dedup_write_lock`) when
        ``not self._db.in_transaction`` — and *only* that; ``self._skip_auto_commit``
        (set by :meth:`suspend_auto_commit`) is not consulted here. This is
        what protects :meth:`bulk_store` too: its insert loop runs entirely
        inside one ``suspend_auto_commit`` window, so ``_skip_auto_commit`` is
        ``True`` for every row, but only the *first* row that reaches this
        method finds ``in_transaction`` still ``False`` — that row opens the
        lock up front, before its own hash probe runs, closing the same
        probe-then-insert race on the bulk path. Every later row in the same
        batch sees ``in_transaction`` already ``True`` and correctly takes no
        further lock of its own — it is already covered by the one still open.

        **This method commits nothing, on any path.** Whoever
        actually does the write — :meth:`_insert_new_thought_row`,
        :meth:`_increment_confirmation` (also reached from
        :meth:`confirm_thought`), :meth:`update_thought` (via
        ``upsert_by_hash``'s matched-row path) — commits its own work, in the
        same call, after everything that call itself needs durable (including
        its own journal append — see each of those methods for why the
        ordering matters there). This method never decides that on their
        behalf. The no-op branch of ``upsert_by_hash`` writes nothing despite
        having opened this lock, and correspondingly commits nothing — but it
        does not leave the window open either: see
        :meth:`_end_exploratory_probe`, which that branch calls to roll back
        its own, still-empty transaction (never a caller's) before returning.

        **A rollback is kept, for the exception path only**, gated on having
        taken the lock and on ``self._db.in_transaction`` being ``True`` at
        that point. Outside a ``suspend_auto_commit`` window it always rolls
        back. Inside one the caller's own block owns the rollback decision,
        exactly as it owns the commit decision on the normal path, with one
        exception: a failure that wrote nothing closes the transaction this
        window opened, because nothing pending in it can belong to the
        caller's block, and a caller who catches the failure would otherwise
        hold the write reservation until the block exits. That needs all of:

        * the exception is an ``Exception``: a cancellation of the body keeps
          the transaction for the block (one that landed while the opening
          ``BEGIN IMMEDIATE`` was still queued never reached the body, and is
          closed whatever its type);
        * ``total_changes`` equals what it was when this window took the lock,
          so a failure after a write (an auto-embed failure under
          ``require_embedding``, say) leaves that write pending for the
          block's exit;
        * the store's effective ``update_thought`` is the core's own function,
          captured when the class is built (so a subclass, a patch on the
          instance and a patch on the class all count as overrides): an
          override may have run a write ``total_changes`` does not count, a
          ``CREATE TABLE`` for one, so a store that replaces it keeps the
          transaction for the block, a write-free refusal included.

        The rollback goes through :meth:`_rollback_self_opened_transaction`,
        so one that fails quarantines the store and the refusal propagates,
        chained to the failure; only a second interrupt raised by the rollback,
        or a cancellation of the caller that arrives while it settles, outranks
        it. The ``BEGIN IMMEDIATE`` goes through the same unit's recovery
        (:meth:`_begin_dedup_write_lock`), so a call cancelled while it is queued
        waits for it, and the rollback above then ends the transaction it opened.
        A failure whose savepoint unwound a real statement moved
        ``total_changes``, so the empty transaction stays open until the
        block's exit. In that and the two cases above, a write still pending
        stays for the block's exit; with none pending, they cost a held write
        reservation inside a window the caller opened, nothing more.
        Cancellation is caught alongside every other exception
        (``except BaseException``, not ``except Exception``):
        :class:`asyncio.CancelledError` derives from ``BaseException``, and
        without catching it here a cancellation landing while this call still
        holds an open transaction would strand the RESERVED lock —
        ``in_transaction`` stuck ``True`` — blocking every other writer on the
        connection until something else eventually commits, rolls back, or
        closes it.

        **This rollback does not discard another task's guarded write.** A
        connection has exactly one transaction, so a rollback here would take
        down any other task's write that had joined it. Every caller of this
        method (:meth:`_create_thought_with_dedup`, :meth:`get_or_create`,
        :meth:`upsert_by_hash`) holds :attr:`_write_lock` — the same
        task-reentrant lock every other guarded write path on this instance
        holds — for the whole probe-and-row window, so a different task cannot
        take that lock until this window has closed. See
        ``docs/concurrency.md`` ("What is guaranteed" under "Many async
        tasks, one store") for the caller-facing statement.
        :meth:`confirm_thought` holds it too.

        **Known residual gap.** If a caller already holds an open transaction
        on this connection through means this store does not control — a raw
        ``BEGIN`` issued directly against it, with nothing written yet —
        ``self._db.in_transaction`` is already
        ``True`` when this method is entered, so no ``BEGIN IMMEDIATE`` is
        taken: SQLite refuses a ``BEGIN`` inside an already-open transaction,
        so there is no way to acquire the *cross-connection* write lock up
        front in that case. The window then falls back to whatever atomicity
        the caller's own transaction provides — it still gets the in-process
        :attr:`_write_lock` (every caller of this method holds it already)
        and, for the dedup callers, ``_dedup_lock`` (:meth:`confirm_thought`
        takes the write lock alone), so a *different task on this instance*
        still cannot land inside the window; only the cross-connection
        ordering is unavailable here. This is not something ``bulk_store`` or
        ``suspend_auto_commit`` trigger (neither issues a bare ``BEGIN`` with
        no write): it can only happen through direct, unmediated use of the
        underlying connection, which is outside what this store manages.

        Args:
            operation: Forwarded to :meth:`_begin_dedup_write_lock` for
                :class:`WriteContentionError`.

        Yields:
            Whether this window opened the transaction it runs in (``True``: none
            was open when it began, so the open one is this window's own; ``False``:
            the caller's). The probe-and-row body runs inside the method and is
            responsible for committing its own write, if any. A body that refuses
            before writing anything passes the flag to :meth:`_end_exploratory_probe`
            to close its own transaction explicitly. The exception path below
            does so itself for a failure that wrote nothing, but not for the
            cases the rule above leaves open inside a ``suspend_auto_commit``
            window.

        """
        took_lock = not self._db.in_transaction
        changes_at_lock = 0
        entered = False
        recovery = self._new_recovery()
        try:
            if took_lock:
                await self._begin_dedup_write_lock(operation=operation, recovery=recovery)
                # Sampled once the lock is held, so nothing this window does
                # can land before it.
                changes_at_lock = self._db.total_changes
            entered = True
            yield took_lock
        except BaseException as exc:
            if self._connection_quarantined:
                # The dedup write inside this window (e.g. _insert_new_thought_row,
                # _increment_confirmation) already quarantined the connection
                # while unwinding its own unit and left `self._db` a terminal
                # proxy — touching it again here would replace the in-flight
                # exception with ConnectionQuarantinedError instead of letting
                # it propagate. See _write_readback_savepoint for the same guard.
                raise
            if took_lock and self._db.in_transaction:
                recovery.observe()
                if not self._skip_auto_commit:
                    await self._unwind_unit(
                        recovery,
                        exc,
                        [("rollback", self._db.rollback)],
                        unit=operation,
                        failure_reason=None,
                    )
                elif not entered or (
                    isinstance(exc, Exception)
                    and self._db.total_changes == changes_at_lock
                    and getattr(self.update_thought, "__func__", None)
                    is SqliteEngravaCore._CORE_UPDATE_THOUGHT
                ):
                    # Inside a caller's suspend_auto_commit window the window's
                    # block owns the transaction, but this one is empty: the
                    # failure came before anything was written, so nothing
                    # pending belongs to the window. Close it, so a caller who
                    # catches the refusal does not hold the write reservation
                    # until the window exits. A call that never got past the
                    # opening ``BEGIN IMMEDIATE`` (a cancellation that landed
                    # while it was queued, whose statement then ran) is such a
                    # failure too, whatever its type. A failure after a write,
                    # a cancellation of the body, and a store whose
                    # update_thought is not the core's (it may have written
                    # something total_changes does not count) keep the
                    # transaction for the window's exit.
                    await self._rollback_self_opened_transaction(
                        opened_transaction=took_lock, exc=exc, recovery=recovery
                    )
            raise

    async def _end_exploratory_probe(self, *, opened_transaction: bool) -> None:
        """Close a probe's own transaction without touching a caller's.

        Two callers reach this, and both leave a read-only ``BEGIN IMMEDIATE``
        that nothing else would close:

        * the miss branch of :meth:`get_or_create` / :meth:`upsert_by_hash`'s
          **exploratory** probe — the first of their two-phase miss path (see
          either method's docstring) — before the preparation seam runs; and
        * :meth:`upsert_by_hash`'s no-change branch, where a matched row whose
          mutable fields already equal the incoming record's writes nothing at
          all: no ``UPDATE``, no journal entry.

        Both call it from *inside* the ``async with self._write_lock,
        self._dedup_lock:`` block, so both locks are still held while this
        runs; they release only afterward, when that block exits following
        this call's return. What this closes is the cross-connection
        ``BEGIN IMMEDIATE`` :meth:`_serialize_dedup_probe` may have opened,
        which nothing else would ever close — those paths only read, so the
        "whoever writes, commits" rule that normally ends this window (see
        :meth:`_serialize_dedup_probe`) never fires on them.

        **Ownership test: `opened_transaction` alone.** It is computed by the
        caller as ``not self._db.in_transaction``, read *before* this probe's
        own window began — so when it is ``True``, no transaction of any
        kind, the caller's or anyone else's, was open at that point, and the
        ``BEGIN IMMEDIATE`` that may now be open can only be the one this
        probe itself opened. There is nothing ambiguous left to protect, so
        no test on ``self._skip_auto_commit`` (whether this call happens to
        be nested inside a caller's own :meth:`suspend_auto_commit` window)
        is made: "nested" does not imply "someone else's transaction" — a
        caller's window can be open with *nothing yet written to it* (e.g.
        before its first guarded write), in which case ``opened_transaction``
        is still ``True`` and the transaction is still this probe's own.
        When ``opened_transaction`` is ``False`` instead
        (a transaction was already open before this probe began — e.g. this
        call is itself nested inside the *same* task's own
        :meth:`suspend_auto_commit` window, where an earlier guarded write
        already opened one), the still-open transaction is
        unambiguously the *caller's*: rolling it back would discard writes
        this call knows nothing about, and committing it early would end the
        batch's atomicity mid-flight — that case is excluded by
        ``opened_transaction`` on its own, with no need for a second test.

        Always a rollback, never a commit, when it does act: the probe only
        read, so there is nothing of its own to make durable — rollback is
        also what :meth:`_serialize_dedup_probe`'s own exception path uses to
        end an aborted probe. The rollback is settled (:meth:`_Recovery.settle`),
        as in :meth:`_commit_if_written`.

        Args:
            opened_transaction: Whether *this* call's own window opened the
                ``BEGIN IMMEDIATE`` that may still be open. Computed by the
                caller as ``not self._db.in_transaction``, read at the same
                point in the call — immediately after acquiring
                ``_write_lock`` and ``_dedup_lock``, before entering
                :meth:`_serialize_dedup_probe` — that method reads it for its
                own ``took_lock``, so the two can never disagree.

        """
        if opened_transaction and self._db.in_transaction:
            await self._run_settled(
                self._new_recovery(),
                self._db.rollback,
                unit="end_exploratory_probe",
                what="rollback",
            )

    async def _insert_in_probe_window(
        self,
        thought: ThoughtRecord,
        *,
        expires_after_seconds: int | None,
        opened_transaction: bool,
    ) -> ThoughtRecord:
        """Insert a new row in a dedup probe window, closing its own transaction on a failure.

        The insert half of the three dedup entry points' miss branch
        (:meth:`_create_thought_with_dedup`, :meth:`get_or_create`,
        :meth:`upsert_by_hash`). A failure of :meth:`_insert_new_thought_row` that left
        nothing of the insert pending closes the transaction this window's probe opened,
        here, while both locks are held, through
        :meth:`_rollback_self_opened_transaction`: a refusal before anything was written (a
        repeated id, or an ``expires_after_seconds`` whose expiry, counted from the
        insert's own clock, falls outside the ``datetime`` range), a vetoed insert
        (``EngravaError``), a failed journal append, and a cancellation delivered while the
        INSERT or the savepoint's ``ROLLBACK TO`` was awaited. A rollback that itself
        fails quarantines the connection, and the original error propagates chained to
        that failure. This is by ownership, not by what the failure wrote: outside a
        ``suspend_auto_commit`` window :meth:`_serialize_dedup_probe`'s exception path
        would roll back too, but inside one a vetoing trigger's own audit insert moves
        ``total_changes`` and would leave the empty write reservation held until the
        window exits. A transaction the caller already held is left untouched.

        When the insert's savepoint was released before the failure (a cancellation that
        landed while ``RELEASE`` was awaited, say), the accepted write belongs to the
        enclosing transaction: this window leaves it as it was found, so outside a window
        :meth:`_serialize_dedup_probe` rolls it back and inside one it stays for the
        window's exit, the documented cancellation contract.

        Args:
            thought: The prepared record to insert.
            expires_after_seconds: Forwarded to :meth:`_insert_new_thought_row`.
            opened_transaction: What :meth:`_serialize_dedup_probe` yielded: whether
                this window opened the transaction it runs in.

        Returns:
            The inserted record, as :meth:`_insert_new_thought_row` returns it.

        Raises:
            ValueError: As :meth:`_insert_new_thought_row` raises it; the window's own
                transaction is already closed when it propagates, unless the failure
                quarantined the connection, which is left to the quarantine.
            EngravaError: A ``BEFORE INSERT`` trigger skipped the insert; the same rule.

        """
        disposition = self._SavepointDisposition()
        try:
            return await self._insert_new_thought_row(
                thought, expires_after_seconds=expires_after_seconds, disposition=disposition
            )
        except BaseException as exc:
            # A failure that left the connection quarantined is the quarantine's: touching
            # ``self._db`` would replace this error with ConnectionQuarantinedError (the
            # guard :meth:`_serialize_dedup_probe` applies too).
            if self._connection_quarantined:
                raise
            if not disposition.released:
                # Nothing of the insert is pending: it was refused before the savepoint, or
                # the savepoint unwound (a vetoed insert, a failed journal append, a
                # cancellation while the INSERT or the ``ROLLBACK TO`` was awaited). The
                # probe finalizes the transaction it opened, here, while both locks are
                # held, and a failing rollback quarantines and chains to ``exc``. Left to
                # :meth:`_serialize_dedup_probe`, an empty ``suspend_auto_commit`` window
                # would keep the write reservation, because a trigger's own audit insert
                # moved ``total_changes``. A transaction the caller held is left alone.
                await self._rollback_self_opened_transaction(
                    opened_transaction=opened_transaction, exc=exc
                )
            # After a completed ``RELEASE`` the accepted write belongs to the enclosing
            # transaction, as it did before this window existed: outside a window the probe's
            # exception path rolls it back, inside one it stays for the window's exit.
            raise

    async def prepare_thought_for_insert(self, thought: ThoughtRecord) -> ThoughtRecord:
        """Override point: prepare or validate a candidate before it is stored.

        **The pre-insert seam**: override this in a subclass to run
        validation or persisted enrichment on every candidate that might
        become a new row, before this store commits to inserting it or treats
        it as a duplicate sighting. The default implementation is a
        pass-through that returns ``thought`` unchanged.

        This exists because ``on_store`` cannot fill this role — it runs
        *after* the row is written, so a rejection there does not stop the
        write unless the exception leaves an enclosing ``suspend_auto_commit()``
        window and rolls it back, and an enrichment there reaches the caller's
        returned record but never the stored one. Overriding
        ``create_thought`` itself does not cover ``get_or_create`` /
        ``upsert_by_hash``, whose miss branch calls the internal insertion
        step directly instead of the public, overridable method. This seam is
        the uniform override point for all of them.

        **Invocation count — pinned per entry point, not "once per row":**

        * :meth:`create_thought` — once per call that passes its initial
          metadata and provenance validation, *before* the dedup branch:
          whether the call goes on to insert, to record
          a confirmation on an existing row (``deduplicate=True`` hit),
          or (``deduplicate=False``) always inserts. A direct call has no way
          to know in advance which of those it will be, so it runs once
          either way.
        * :meth:`get_or_create` / :meth:`upsert_by_hash` — **zero** times on a
          stable, pre-existing hit (their exploratory probe resolves the call
          before this method is ever reached — an idempotent "ensure it
          exists" call that turns out to be a hit costs nothing extra), and
          **once** when the call reaches this method after a miss. That
          includes the race where a second writer wins between the
          exploratory probe and the mandatory decisive re-probe, turning the
          miss into a hit: the seam already ran once for this call and does
          not run again just because the outcome changed underneath it.
        * :meth:`bulk_store` — once per item, in input order until one call
          raises, run for the *whole batch*, holding no lock this call itself
          acquires, before ``bulk_store`` takes any lock for its insert
          transaction — not "through" a per-item :meth:`create_thought` call
          the way the other counts might suggest. A dedup hit inside the
          batch still costs one seam call, the same "still runs once" rule
          a direct call follows.
        * :meth:`remember` — through its own :meth:`create_thought` call, so the
          :meth:`create_thought` count above applies.
        * :meth:`supersede_thought`: once per call that passes its argument
          checks, on the successor, before the call takes its write lock. The
          successor checks (its id, ``valid_from`` and ``valid_until``) are made
          on the record this method returns, and a rejection here stops the
          call before anything is read or written.

        **Never one this call itself acquires — on any entry point — but not
        "never any lock at all".** Neither ``_dedup_lock`` nor ``_write_lock``
        nor a ``BEGIN IMMEDIATE`` this call's own dedup machinery opened is
        held while this method is awaited. :meth:`create_thought` calls this
        before taking any lock at all; :meth:`get_or_create` /
        :meth:`upsert_by_hash` release ``_write_lock``, ``_dedup_lock``, and
        (via :meth:`_end_exploratory_probe`) their own ``BEGIN IMMEDIATE``
        *before* calling this, and only reacquire everything afterward, from
        scratch, for the decisive probe. This is deliberate: a call to the
        public ``create_thought()`` from *inside* an already-locked dedup
        window would run auto-embed, cleanup, ``on_store`` and derivation
        while still holding ``_dedup_lock`` — a plain lock with no
        legitimate reentrant use — so a hook that calls back into a dedup
        entry point on the *same task* would raise
        :class:`~engrava.domain.exceptions.DedupLockReentryError` rather
        than blocking on it. This call's own machinery does not hold
        ``_dedup_lock`` while it awaits this seam, so a recursive call *from
        inside this method* does not contend for a ``_dedup_lock`` this call
        took. The same lock's reentry guard exists for a different call site:
        ``upsert_by_hash``'s hit branch (see ``docs/extension-hooks.md`` §1B.3)
        calls the separately overridable ``update_thought`` while still
        holding ``_dedup_lock``,
        and an override of that method which recurses into a dedup entry
        point on the same task raises ``DedupLockReentryError``.

        **That is a statement about locks this call itself takes, not about
        every lock that can be held while it runs.** If you call
        :meth:`create_thought` / :meth:`get_or_create` / :meth:`upsert_by_hash`
        / :meth:`bulk_store` from *inside your own*
        :meth:`suspend_auto_commit` window, that window's ``_write_lock`` is
        still held while this seam runs underneath it — it is *your* lock,
        acquired before you ever reached this call, not one this call took
        for itself. A plain in-process ``asyncio.Lock`` cannot distinguish
        "the caller's own reentrant hold" from "a lock this call should
        release", so a pre-insert override cannot close this on its own; it
        is not specific to the seam either -- it applies identically to a raw
        :meth:`create_thought` call inside your own
        :meth:`suspend_auto_commit` block, seam or no seam.

        **One residual exposure this does not close, because it is out of
        this seam's scope: a *different, spawned* task calling back in from
        inside a caller's own** :meth:`suspend_auto_commit` **window** (for
        example, from inside an override invoked by ``bulk_store``'s insert
        loop). That window's contract already requires every
        guarded write on the instance to come from the one task that opened
        it; a spawned task's write times out on ``_write_lock`` there exactly
        as it would for any other code violating that same contract — not a
        gap this seam introduces, and not one a pre-insert hook could
        close without breaking that contract's own atomicity guarantee.

        **The returned record is revalidated, and its content is decisive.**
        The caller re-runs metadata and provenance validation on whatever this
        method returns (not just the original candidate) — so an override that
        introduces invalid ``metadata`` or ``provenance`` makes the call raise
        here, before the decisive probe or any row write (for
        :meth:`get_or_create` / :meth:`upsert_by_hash`, this revalidation runs
        *after* their own exploratory probe already came up empty, not before
        any probe at all). For :meth:`get_or_create`
        and :meth:`upsert_by_hash`, the *returned* record's ``content`` — not
        the original candidate's — supplies the hash for the decisive probe
        that follows, so an override that changes ``content`` changes what
        counts as a duplicate for this call.

        **Raising aborts the create.** This call inserts no row and appends no
        journal entry: the seam runs before either.

        **Out of the ``revision`` contract, on the path where it matters
        most.** This seam postdates the revision guard's design and is not
        part of it. On :meth:`bulk_store`'s path in particular, this call runs
        for the whole batch *before* ``bulk_store`` takes its own write lock
        (see the invocation-count note above) — so a subclass override that
        persists a write of its own here does so before that lock is taken. A
        write it makes straight on the connection is a mutation this store
        neither guards nor bumps; treat it as unmediated use of the
        connection, in the same sense the concurrency documentation uses that
        phrase for a caller's own raw transaction.

        Args:
            thought: The candidate record, already validated (metadata,
                provenance) in its pre-seam form — on every entry point
                *except* :meth:`bulk_store`, which runs this call, batch-wide,
                before its own per-item validation (see
                :meth:`_bulk_store_inner`'s docstring for why); a
                ``bulk_store`` override sees whatever was passed to it,
                unvalidated. Its ``created_at`` / ``updated_at`` /
                ``expires_at`` are not yet resolved — that happens
                afterward, in :meth:`_insert_new_thought_row`, only if this
                call ends up inserting.

        Returns:
            The record to use from here on for the probe and (on a miss) the
            insert. The default implementation returns ``thought`` unchanged.

        """
        return thought

    async def _create_thought_with_dedup(
        self,
        thought: ThoughtRecord,
        *,
        expires_after_seconds: int | None,
    ) -> ThoughtRecord:
        """Lock-protected dedup branch of ``create_thought``.

        Called only after the pre-insert seam has already run on ``thought``
        — via :meth:`_prepare_for_create` for a direct :meth:`create_thought`
        call, or via :meth:`_bulk_store_inner`'s own batch-wide phase 1 for a
        ``bulk_store(deduplicate=True)`` item reaching this through
        :meth:`_create_thought_from_prepared` — unlike :meth:`get_or_create` /
        :meth:`upsert_by_hash`, this branch takes no two-phase detour of its
        own: the seam already ran before this method was ever entered,
        whichever of the hit/miss branches below it resolves to.

        Acquires ``self._dedup_lock`` for the entire ``check existing
        → INSERT or UPDATE`` window so concurrent calls **on this store
        instance** with identical ``content`` never race past the existence
        probe, and additionally serialises that same window across
        *connections* with :meth:`_serialize_dedup_probe` (``BEGIN
        IMMEDIATE``), so a second store on the same database file cannot
        insert between this call's probe and its insert — see that
        method's docstring for its one residual gap (a caller
        holding a raw, unmediated transaction on the connection). The other
        exposure that docstring describes — a different task's write joining
        this call's transaction — is closed here by :attr:`_write_lock`
        (below). On a miss, the row is inserted
        directly via
        :meth:`_insert_new_thought_row` (not by recursing into
        ``create_thought``) so only the probe and the insert run inside the
        window; when the content has been seen, a confirmation is recorded
        and the existing record returned.

        **The write lock is released, and the row made durable, before
        auto-embed / ``on_store`` run — unless this call is itself nested in
        the caller's own** :meth:`suspend_auto_commit` **window.** On a miss,
        only the probe and the row insert happen inside
        :meth:`_serialize_dedup_probe`'s window; :meth:`_insert_new_thought_row`
        calls :meth:`_maybe_commit`, which — at the top level — ends the
        ``BEGIN IMMEDIATE`` transaction there and then, so
        :meth:`_finish_create_thought` (auto-embed, hygiene cleanup,
        ``on_store``, derivation dispatch) runs *after* the ``async with``
        block has already exited, with the row already durable and no
        transaction or write lock left open — so a slow or hanging embedding
        call cannot stall every other writer on the file. Nested inside the
        caller's own :meth:`suspend_auto_commit` window, :meth:`_maybe_commit`
        is a no-op by design (the caller owns the commit boundary), so the
        row is *not yet durable* and :meth:`_finish_create_thought` runs
        while the outer transaction — and, below, the outer ``_write_lock``
        hold — are still open: an ``on_store`` override reached this way must
        not assume the row survives a crash yet, and a slow follow-up step
        can block other writers for that whole extra span (see
        ``docs/concurrency.md``'s nesting note for the general rule this is
        an instance of).

        **Also under the in-process task-reentrant write lock, at the top
        level:** the probe-then-insert/bump window is held under
        :attr:`_write_lock` in
        addition to ``_dedup_lock`` — the latter blocks a *second* call to one
        of the three dedup methods, the former blocks *every* other guarded
        write on this instance, closing the exposure
        :meth:`_serialize_dedup_probe` describes (a different task's write
        joining this call's transaction): that other task's write cannot even
        start until this window's lock is released. Released before
        :meth:`_finish_create_thought`, except when this call is nested in the
        caller's own :meth:`suspend_auto_commit` window, where ``_write_lock``
        is task-reentrant and the outer hold never actually drops, so it stays
        held through :meth:`_finish_create_thought` too.
        """
        async with (
            self._write_lock,
            self._dedup_lock,
            self._serialize_dedup_probe(operation="create_thought") as opened_transaction,
        ):
            existing = await self._get_thought_by_content_hash(
                _compute_content_hash(thought.content),
                scope=scope_of(thought.metadata),
            )
            if existing is not None:
                return await self._increment_confirmation(existing)
            persisted = await self._insert_in_probe_window(
                thought,
                expires_after_seconds=expires_after_seconds,
                opened_transaction=opened_transaction,
            )
        return await self._finish_create_thought(persisted)

    @_warn_once_per_candidate
    async def create_thought(
        self,
        thought: ThoughtRecord,
        *,
        expires_after_seconds: int | None = None,
        deduplicate: bool = False,
    ) -> ThoughtRecord:
        # Write-lock classification: under _write_lock via callees, not its
        # own body -- the dedup branch delegates to _create_thought_with_dedup
        # (holds it) and the plain-insert branch to _insert_new_thought_row
        # (holds it); this method does no SQL of its own.
        """Persist a new thought record.

        Automatically sets ``created_at`` and ``updated_at`` to the
        current UTC time when they are ``None``.  When
        ``expires_after_seconds`` is given (or a default TTL is
        configured), ``expires_at`` is computed as an absolute ISO-8601
        timestamp.

        Content-hash deduplication is opt-in via ``deduplicate=True``:
        when an existing thought with the same SHA-256 hash of
        ``content`` **in the same scope** (``metadata["scope"]``; an absent
        key and ``null`` are the default scope) is found, a confirmation
        is recorded on it and the existing record is
        returned instead of creating a duplicate.  Identical content in two
        scopes is two rows.  The default ``deduplicate=False`` stores identical
        content again as a new row.

        Args:
            thought: The thought record to create.
            expires_after_seconds: Optional relative TTL in seconds: a
                positive ``int`` (not a ``bool``) whose expiry fits a
                ``datetime``.  Overrides the store-level default when
                provided.  It applies only to a row this call inserts: a
                ``deduplicate=True`` hit returns the existing row with its own
                ``expires_at`` unchanged (only the confirmation bump happens),
                so a caller who wants a TTL on that row updates it.  The
                argument is checked on the hit path too.
            deduplicate: When True, check for an existing thought of the same
                scope with identical ``content`` (via the indexed SHA-256
                ``content_hash`` column).  If a match is found, that
                thought gets a confirmation recorded (its
                ``updated_at`` and ``revision`` are left alone) and the
                updated record is returned without inserting a new row.
                When False (default) a new thought is always inserted.

        Returns:
            The persisted thought record (with timestamps populated).
            When ``deduplicate=True`` collides with an existing thought,
            records a confirmation and returns the existing record with its
            own ``expires_at``.

        Provenance capture (opt-in, untrusted hint):
            When ``thought.provenance`` is set, its typed, bounded fields are
            persisted alongside the thought and journaled with it — enabling
            provenance *stores* these values (there is no silent capture).
            **Provenance is an untrusted hint — never identity, authentication,
            or authorization.** The engine grants it zero authority: it is
            captured verbatim and consulted for no access, ranking, or
            consolidation decision.  ``actor_id`` is *not* a tenant boundary
            (tenant isolation is the store's file boundary), and the engine
            never infers provenance — the caller passes it explicitly.  A
            thought with ``provenance=None`` (the default) writes a NULL column.

        Raises:
            EngravaError: If a ``BEFORE INSERT`` trigger on ``thought`` skipped the insert
                (``RAISE(IGNORE)``). The insert unit is undone: no row, journal entry or
                write the trigger made, and no embedding, ``on_store`` call or derived
                child follows. A write a ``prepare_thought_for_insert`` override made before
                the insert savepoint opened is not part of that unit and can survive.
            ValueError: If a thought with the same ID already exists, if
                ``thought.metadata`` violates the metadata-shape or size
                invariants enforced by :func:`_validate_metadata`, if its
                ``scope`` is outside the scope grammar (per
                :func:`_validate_thought_scope`), if
                ``thought.provenance`` is not a
                :class:`~engrava.domain.models.provenance.ProvenanceContext`
                (per :func:`_validate_provenance`), or if
                ``expires_after_seconds`` is not a positive ``int`` whose
                expiry fits a ``datetime`` (per
                :func:`_validate_expires_after_seconds`, before any lookup or
                write, on the hit path as on the miss path).
            ThoughtNotFoundError: When ``deduplicate=True`` matched an existing
                thought that was then deleted before its ``confirmation_count``
                could be bumped — the sighting was not recorded, so no record
                is returned for it.
            WriteContentionError: When ``deduplicate=True`` and the
                cross-connection write lock could not be acquired after
                retrying (see :meth:`_begin_dedup_write_lock`).
            ConnectionQuarantinedError: When the connection has been quarantined.

        """
        self._ensure_connection_usable()
        _validate_expires_after_seconds(expires_after_seconds)
        # Pre-insert seam, then insert/dedup -- split into two helpers so
        # bulk_store can run every item's seam call holding no lock this
        # call itself acquires, for the whole batch, before taking
        # _write_lock for its one insert transaction
        # (see _prepare_for_create / _create_thought_from_prepared). A direct
        # call here just runs both halves back to back.
        thought = await self._prepare_for_create(thought)
        return await self._create_thought_from_prepared(
            thought,
            expires_after_seconds=expires_after_seconds,
            deduplicate=deduplicate,
        )

    async def _prepare_for_create(self, thought: ThoughtRecord) -> ThoughtRecord:
        """Pre-seam validation, the seam itself, and its revalidation.

        The first of :meth:`create_thought`'s two halves (see
        :meth:`_create_thought_from_prepared` for the second): validates the
        candidate, runs :meth:`prepare_thought_for_insert` on it — once,
        after that validation and before the dedup branch, since a
        direct call cannot know in advance whether it will hit or miss — and
        revalidates whatever the seam returns. **Not called by**
        :meth:`_bulk_store_inner`: that method calls
        :meth:`prepare_thought_for_insert` directly, batch-wide, holding no
        lock this call itself acquires, and runs ordinary validation
        separately, per item, in its own insert phase — see its docstring for
        why bundling this helper's validate-seam-revalidate sequence across
        the whole batch would let a later item's validation failure pre-empt
        an earlier item's own outcome. See
        :meth:`prepare_thought_for_insert`'s docstring for the full
        per-entry-point invocation-count contract.

        Args:
            thought: The candidate record to validate and run through the
                seam.

        Returns:
            The prepared, revalidated record — ready for
            :meth:`_create_thought_from_prepared`.

        """
        self._ensure_connection_usable()
        _validate_metadata(thought.metadata)
        _validate_thought_scope(thought.metadata)
        _validate_provenance(thought.provenance)

        thought = await self.prepare_thought_for_insert(thought)
        _validate_metadata(thought.metadata)
        _validate_thought_scope(thought.metadata)
        _validate_provenance(thought.provenance)
        return thought

    async def _create_thought_from_prepared(
        self,
        thought: ThoughtRecord,
        *,
        expires_after_seconds: int | None,
        deduplicate: bool,
    ) -> ThoughtRecord:
        """Insert (or dedup-resolve) a record the seam has already run on.

        The second of :meth:`create_thought`'s two halves (see
        :meth:`_prepare_for_create` for the first). Must never call
        :meth:`prepare_thought_for_insert` itself: :meth:`_bulk_store_inner`
        also calls this method directly, per item, once its own per-item
        validation has run — not through :meth:`_prepare_for_create`, which
        it never calls (see that method's docstring); the seam already ran,
        holding no lock this call itself acquires, over the whole batch in
        :meth:`_bulk_store_inner`'s own
        phase 1. Either caller relies on this method not running the seam a
        second time for an already-prepared item.

        Args:
            thought: An already-prepared, already-(re)validated record — for
                a direct :meth:`create_thought` call, the value
                :meth:`_prepare_for_create` returned; for a
                :meth:`_bulk_store_inner` item, the seam's output, validated
                inline by that method's own per-item loop instead.
            expires_after_seconds: Forwarded to :meth:`_insert_new_thought_row`.
            deduplicate: Forwarded to :meth:`_create_thought_with_dedup`.

        Returns:
            The persisted record, or the existing record on a dedup hit.

        """
        if deduplicate:
            return await self._create_thought_with_dedup(
                thought,
                expires_after_seconds=expires_after_seconds,
            )

        persisted = await self._insert_new_thought_row(
            thought,
            expires_after_seconds=expires_after_seconds,
        )
        return await self._finish_create_thought(persisted)

    async def _insert_new_thought_row(
        self,
        thought: ThoughtRecord,
        *,
        expires_after_seconds: int | None,
        disposition: SqliteEngravaCore._SavepointDisposition | None = None,
    ) -> ThoughtRecord:
        """Insert-only half of ``create_thought``: row, journal, commit.

        Separate from ``create_thought`` so the dedup entry points
        (:meth:`_create_thought_with_dedup`, :meth:`get_or_create`,
        :meth:`upsert_by_hash`) can run **only this** inside
        :meth:`_serialize_dedup_probe`'s ``BEGIN IMMEDIATE`` window, and run
        :meth:`_finish_create_thought` (auto-embed, cleanup, ``on_store``,
        derivation) afterwards, outside it. This method's own
        :meth:`_maybe_commit` call is what ends that window on the normal
        path -- deliberately before any of the slower, I/O-bound follow-up work
        that :meth:`_finish_create_thought` does. The journal append runs *before* that
        commit, not after: :meth:`_serialize_dedup_probe` takes no commit
        responsibility of its own, so whoever writes here is the one that
        must make the journal entry durable too.

        The existence check, the insert, and the commit run under
        :attr:`_write_lock`: a different task's guarded write
        cannot land between the existence probe and the insert, or between the
        insert and its commit.

        **The insert and its journal entry are one failure-atomic unit**, via
        :meth:`_write_readback_savepoint` — see :meth:`update_thought` for what
        that protects against. A failed or cancelled journal append here
        unwinds the insert too, rather than leaving it pending for a later,
        unrelated commit to publish without the journal entry that documents
        it.

        **Vector rows a reused id still owns are removed in the same unit**,
        right after the insert: see :meth:`_purge_embedding_residue`. The
        insert is what proves the id is new, so this runs only on a row that
        was really inserted.

        Args:
            thought: The thought record to create.
            expires_after_seconds: Optional relative TTL in seconds; overrides
                the store-level default when given.
            disposition: Optional record of what became of the insert's savepoint
                (see :meth:`_write_readback_savepoint`), for the dedup probe window.

        Returns:
            The persisted thought record, with timestamps and expiry resolved
            — the value the create paths pass on to
            :meth:`_finish_create_thought`.

        **A vetoed insert raises.** A ``BEFORE INSERT`` trigger on ``thought`` that skips
        the row with ``RAISE(IGNORE)`` raises no error of its own, and the statement then
        reports no changed row. That is read from the insert's own cursor
        (:meth:`_execute_thought_insert`) inside the savepoint, before the residue purge
        and the journal append, and raised as :class:`EngravaError`; the savepoint unwind
        removes whatever the trigger wrote, so no journal entry, embedding, ``on_store``
        call or derived child follows.

        Raises:
            ValueError: If a thought with the same ID already exists.
            EngravaError: If a ``BEFORE INSERT`` trigger skipped the insert; nothing of
                this call was stored.

        """
        self._ensure_connection_usable()
        async with self._write_lock:
            existing_row = await self._get_thought_row(thought.thought_id)
            if existing_row is not None:
                msg = f"Thought already exists: {thought.thought_id}"
                raise ValueError(msg)

            now = datetime.datetime.now(datetime.UTC)
            now_iso = now.isoformat()
            updates: dict[str, object] = {}
            if thought.created_at is None:
                updates["created_at"] = now_iso
            if thought.updated_at is None:
                updates["updated_at"] = now_iso

            # Resolve expiry: explicit param > thought field > store default.
            if expires_after_seconds is not None:
                # Recomputed from this ``now``, taken after the preparation seam and the
                # locks: a TTL the up-front check let through can overflow here.
                updates["expires_at"] = _expiry_instant(now, expires_after_seconds).isoformat()
            elif thought.expires_at is None and self._ttl_default_seconds is not None:
                updates["expires_at"] = (
                    now + datetime.timedelta(seconds=self._ttl_default_seconds)
                ).isoformat()

            if updates:
                thought = type(thought).model_validate(
                    {**thought.model_dump(), **updates},
                )

            async with self._write_readback_savepoint(
                "insert_new_thought_row", begin="IMMEDIATE", disposition=disposition
            ):
                if not await self._execute_thought_insert(thought):
                    raise self._vetoed_insert_error(thought.thought_id)
                await self._purge_embedding_residue(thought.thought_id)

                if self._journal is not None:
                    await self._journal.append(
                        mutation_type="INSERT_THOUGHT",
                        target_id=thought.thought_id,
                        delta={"before": None, "after": thought.model_dump(mode="json")},
                    )

            await self._maybe_commit()
        return thought

    async def _purge_embedding_residue(self, thought_id: str) -> None:
        # Write-lock classification: under _write_lock via its callers, which
        # call it inside their insert's own savepoint (this method takes no
        # lock and opens no unit of its own).
        """Remove the vector rows a thought id still owns right after it was inserted.

        Call this only after the thought's ``INSERT`` succeeded: the insert is
        proof that the id did not exist, so no legitimate vector can belong to
        it yet, and any ``embedding`` row naming it is residue. Residue is what
        a delete leaves when it cannot reach the child rows: a delete made by
        an older build on a schema without ``ON DELETE CASCADE``, one made with
        foreign-key enforcement off, or one on a database whose schema stamp
        claims more than its tables have. Left in place, the new thought would
        own that row, and :meth:`SqliteVecSearchBackend.sync_embeddings` would
        index the old vector for it, so a search would return the new thought
        for a deleted thought's meaning.

        One indexed ``SELECT`` finds the rows; only when it finds some are they
        deleted, one rowid at a time: the ``embedding`` row first, constrained
        to the id that was looked up, then the ``embedding_vec`` vector at that
        rowid, and only when the ``embedding`` delete removed a row. A rowid
        that names another thought's row by now (a lookup made before the
        insert can be stale) is therefore never touched. Nothing is written
        otherwise. The vector is deleted only through the active vector
        backend. The deletes belong to the caller's unit: they are undone with
        the insert, and they write no journal entry (they remove rows the
        journal never described).

        Inside a ``bulk_store`` batch the lookup for the id may already have
        been made, for a whole chunk of ids at once
        (:meth:`_snapshot_embedding_residue`); that result is used, and no
        second lookup runs. An id outside the chunk (a thought a hook creates
        mid-batch) is looked up on its own, as everywhere else.

        Args:
            thought_id: The id of the thought row that was just inserted.

        """
        snapshot = self._residue_snapshot
        if snapshot is not None and thought_id in snapshot:
            rowids = snapshot.pop(thought_id)
        else:
            rowids = (await self._embedding_residue_rowids((thought_id,))).get(thought_id, [])
        if not rowids:
            return
        async with self._vector_mirror():
            for rowid in rowids:
                carrier = await self._db.execute(
                    "DELETE FROM embedding WHERE rowid = ? "
                    "AND owner_type = 'THOUGHT' AND owner_id = ?",
                    (rowid, thought_id),
                )
                if carrier.rowcount == 1 and self._vector_backend is not None:
                    await self._vector_backend.delete_embedding(self._db, rowid=rowid)

    async def _embedding_residue_rowids(self, thought_ids: Sequence[str]) -> dict[str, list[int]]:
        # Write-lock classification: read-only; its callers hold _write_lock.
        """Look up, in one statement, the ``embedding`` rows that name any of these ids.

        Written as ``owner_id IN (...)`` so that it uses ``idx_embedding_owner``;
        the predicate is ``owner_type = 'THOUGHT'`` in upper case, as
        :meth:`store_embedding` writes it.

        Args:
            thought_ids: The thought ids to look up. At most
                :data:`_RESIDUE_LOOKUP_CHUNK` of them, so that the statement
                stays under SQLite's bound-parameter limit.

        Returns:
            The ``embedding`` rowids per thought id; an id with no row is absent.

        """
        placeholders = ",".join("?" * len(thought_ids))
        cursor = await self._db.execute(
            "SELECT rowid, owner_id FROM embedding "  # noqa: S608 -- placeholders only
            f"WHERE owner_type = 'THOUGHT' AND owner_id IN ({placeholders})",
            tuple(thought_ids),
        )
        found: dict[str, list[int]] = {}
        for row in await cursor.fetchall():
            found.setdefault(str(row["owner_id"]), []).append(int(row["rowid"]))
        return found

    async def _snapshot_embedding_residue(self, thought_ids: Sequence[str]) -> None:
        # Write-lock classification: read-only; called from _bulk_store_inner,
        # whose suspend_auto_commit window holds _write_lock.
        """Look up the leftover ``embedding`` rows of the next chunk of a batch, once.

        ``bulk_store`` calls this at the start of every chunk of
        :data:`_RESIDUE_LOOKUP_CHUNK` ids, so a batch costs one lookup per chunk
        instead of one per row. The lookup runs *before* the chunk's rows are
        inserted and deletes nothing: each genuine insert later purges exactly
        the rows found for its own id (:meth:`_purge_embedding_residue`). A
        vector that a hook stores for a just-inserted thought, while the chunk
        is still being inserted, therefore cannot be mistaken for residue, and
        a row that is not inserted (a deduplication hit or a conflict) never
        loses anything.

        Args:
            thought_ids: The ids of the next chunk, at most
                :data:`_RESIDUE_LOOKUP_CHUNK` of them.

        """
        snapshot = self._residue_snapshot
        if snapshot is None:
            return
        snapshot.clear()
        found = await self._embedding_residue_rowids(thought_ids)
        for thought_id in thought_ids:
            snapshot[thought_id] = found.get(thought_id, [])

    async def _finish_create_thought(self, thought: ThoughtRecord) -> ThoughtRecord:
        """Follow-up half of ``create_thought``: auto-embed through derivation.

        Runs everything ``create_thought`` does *after* the row is inserted:
        auto-embed, hygiene cleanup, the ``on_store`` hook and derived-record
        dispatch. Separate so the dedup entry points can call it once
        :meth:`_serialize_dedup_probe`'s window has already closed — see
        :meth:`_insert_new_thought_row`.

        **"Post-commit" only at the top level.** :meth:`_insert_new_thought_row`
        calls :meth:`_maybe_commit`, which actually commits — making
        ``thought`` durable before this method ever runs — only when this
        call is not itself nested inside the caller's own
        :meth:`suspend_auto_commit` window. Nested, ``_maybe_commit`` is a
        no-op by design (the caller owns the commit boundary), so this
        method runs on a row that is inserted but not yet durable, inside
        the outer transaction, and — because ``_write_lock`` is
        task-reentrant — still under the outer window's hold of it too. Two
        consequences follow for an override reached from here: an
        ``on_store`` implementation must not assume the row survives a
        crash yet in that case, and a slow or hanging step (an embedding
        provider call, a derived-records producer) can block a *different*
        task's guarded write for this whole extra span, not just for the
        insert itself. :meth:`bulk_store` calls this method from *inside* its
        own batch transaction deliberately, with per-row auto-embed
        suppressed: it embeds the batch's new rows in one call still inside
        that transaction, and dispatches derivation only once its batch
        window has exited (inside an enclosing ``suspend_auto_commit()`` window the
        batch commits nothing and derivation is not dispatched there; see its
        own docstring and :meth:`_dispatch_derivation`). See
        ``docs/concurrency.md``'s nesting note for the general rule this is
        one instance of.

        Args:
            thought: The just-inserted, but not necessarily yet durable,
                thought record, as returned by :meth:`_insert_new_thought_row`.

        Returns:
            The enriched record returned by the ``on_store`` hook.

        """
        # Auto-embed when a provider is configured and auto_embed is on.
        # ``_suppress_auto_embed`` lets ``bulk_store`` defer embedding to a
        # single batch call after the insert loop without changing this path
        # for any other caller (the flag is False in every non-bulk call).
        if (
            self._auto_embed
            and self._embedding_provider is not None
            and not self._suppress_auto_embed
        ):
            await self._auto_embed_thought(thought)

        await self._maybe_auto_cleanup(exclude_id=thought.thought_id)
        enriched = await self._hooks.on_store(thought)
        # Derived-records seam. Dispatched inline only after the source's own
        # commit and ``on_store`` have completed; the committed source
        # (``thought``, the input to ``on_store`` — not its possibly-different
        # return value) is what the producer derives from.
        # ``_dispatch_derivation`` returns early (after at most a cheap
        # enabled/capability check) unless the seam is enabled, the source's own
        # commit actually happened (it does not dispatch inside a suspended-commit
        # window; ``bulk_store`` dispatches once its batch window has exited), and the
        # hooks object is a producer; so the disabled/absent path above yields
        # byte-identical persisted results (DB + journal). If ``on_store`` raised,
        # we never reach here and derivation does not run.
        await self._dispatch_derivation(thought)
        return enriched

    @_warn_once_per_candidate
    async def get_or_create(
        self,
        thought: ThoughtRecord,
        *,
        expires_after_seconds: int | None = None,
    ) -> tuple[ThoughtRecord, bool]:
        """Fetch an existing thought by content hash, or create it.

        A thin convenience over the existing content-hash deduplication that
        removes the check-then-create round trip (and its TOCTOU window)
        callers otherwise write by hand. That window is closed against other
        callers of **this store instance** by the in-process deduplication
        lock, and additionally against a second store on the same database
        file by ``BEGIN IMMEDIATE`` around the probe and the row insert (see
        :meth:`_serialize_dedup_probe`) — see that method's docstring for its
        one remaining residual gap (a caller holding a raw, unmediated
        transaction on this connection). The other gap that docstring
        documents — a genuinely concurrent, unrelated task's write riding
        along with this call's own commit — cannot happen here either: this
        call holds ``_write_lock`` for the same probe-and-row window (see
        :meth:`_create_thought_with_dedup`'s docstring for why that closes
        it). At the top level, the write lock is released as
        soon as the row is written, before auto-embed or the ``on_store`` hook
        run; nested in the caller's own :meth:`suspend_auto_commit` window,
        that hold stays through the follow-up work instead — see
        :meth:`_insert_new_thought_row` / :meth:`_finish_create_thought`'s
        docstring for both cases.
        A hit or a miss is decided inside the candidate's scope
        (``metadata["scope"]``; an absent key and ``null`` are the default
        scope): a thought of another scope with the same content is not a hit.
        The content hash is the same byte-exact SHA-256 of ``content`` used by
        ``create_thought(deduplicate=True)``:

        * **Hit** — a thought with that hash already exists: it is returned
          with ``created=False``. No new row is inserted; its
          confirmation is recorded and ``updated_at`` is left alone,
          identical to ``create_thought(deduplicate=True)`` so the two APIs
          stay consistent. **The pre-insert seam
          (:meth:`prepare_thought_for_insert`) does not run on this branch**
          — a stable hit costs zero seam calls.
        * **Miss** — no such thought exists: a **two-phase** path runs from
          here. The exploratory probe above found nothing, so this call
          releases ``_write_lock``, ``_dedup_lock`` and any ``BEGIN IMMEDIATE``
          it opened for that probe, then calls
          :meth:`prepare_thought_for_insert` — holding no lock this call
          itself acquires (a lock an *enclosing* caller took is a different
          matter; see :meth:`prepare_thought_for_insert`'s own docstring) —
          and
          revalidates what it returns. It then **reacquires** everything for a
          **decisive** probe keyed on the *prepared* record's content: if that
          still misses, the row is inserted (running the regular journal /
          auto-embed / cleanup pipeline) and returned with ``created=True``;
          if a second writer won the race in between, this call takes the hit
          branch instead — the seam already ran for this call. See
          :meth:`prepare_thought_for_insert` for why the seam runs holding no
          lock this call itself acquires, on either probe.

        The returned boolean is the value ``create_thought(deduplicate=True)``
        cannot give back: it tells the caller *whether it created*, so an
        idempotent "ensure this thought exists" call needs no follow-up query.

        This does not modify the matched row's mutable fields from ``thought``
        (metadata, priority, essence): a hit returns the stored record
        unchanged apart from the confirmation bump. Use :meth:`upsert_by_hash`
        when a match should adopt the incoming record's fields.

        Args:
            thought: The candidate thought. On a miss it is passed through
                :meth:`prepare_thought_for_insert` and inserted verbatim (with
                timestamps populated); on a hit only its ``content`` was used,
                via the hash.
            expires_after_seconds: Optional relative TTL in seconds, a positive
                ``int`` (not a ``bool``) whose expiry fits a ``datetime``,
                applied only when the thought is created. A hit never re-arms
                TTL: it returns the existing row with its own ``expires_at``
                unchanged. The value is checked on the hit path too. Mirrors
                ``create_thought``'s parameter.

        Returns:
            A ``(record, created)`` tuple. ``created`` is ``True`` when a new
            row was inserted, ``False`` when an existing thought was returned.

        Raises:
            EngravaError: If a ``BEFORE INSERT`` trigger skipped the insert on the miss path.
                The dedup insert's own savepoint is the rollback boundary: its row, journal
                entry and any write the trigger made are undone, and a reservation the
                probe opened itself is released. A write a ``prepare_thought_for_insert``
                override made before that savepoint opened is not part of it and can
                survive.
            ValueError: If ``thought.metadata`` violates the metadata-shape or
                size invariants, or names a ``scope`` outside the scope grammar
                (validated up front on both the hit and miss
                paths, matching ``create_thought(deduplicate=True)`` which
                validates before it branches), if ``expires_after_seconds`` is
                not a positive ``int`` whose expiry fits a ``datetime``
                (checked at the same point, before the hash probe), or if
                :meth:`prepare_thought_for_insert` returns a record that
                fails that same revalidation on a miss.
            ThoughtNotFoundError: If a matched thought was deleted before its
                ``confirmation_count`` could be written — the sighting was not
                recorded, so no record is returned for it.
            WriteContentionError: The cross-connection write lock could not be
                acquired after retrying (see :meth:`_begin_dedup_write_lock`).
            ConnectionQuarantinedError: When the connection has been quarantined.

        """
        self._ensure_connection_usable()
        # Validate up front — before the hash probe — so an invalid-metadata
        # candidate raises on a hit too, exactly as ``create_thought`` does
        # (it validates at the top, ahead of the dedup branch). ``create_thought``
        # re-validates on the miss/insert path; that is cheap and harmless.
        _validate_metadata(thought.metadata)
        _validate_thought_scope(thought.metadata)
        _validate_provenance(thought.provenance)
        _validate_expires_after_seconds(expires_after_seconds)

        # Phase 1 -- exploratory probe: a stable hit resolves right here, at
        # zero seam calls, and never reaches phase 2 below.
        async with self._write_lock, self._dedup_lock:
            opened_transaction = not self._db.in_transaction
            async with self._serialize_dedup_probe(operation="get_or_create"):
                existing = await self._get_thought_by_content_hash(
                    _compute_content_hash(thought.content),
                    scope=scope_of(thought.metadata),
                )
                if existing is not None:
                    return await self._increment_confirmation(existing), False
                await self._end_exploratory_probe(opened_transaction=opened_transaction)
        # _write_lock, _dedup_lock and any BEGIN IMMEDIATE this call's own
        # probe opened are all released above -- the seam below runs holding
        # no lock this call itself acquires (an enclosing caller's own lock
        # is a different matter -- see prepare_thought_for_insert's docstring).

        thought = await self.prepare_thought_for_insert(thought)
        _validate_metadata(thought.metadata)
        _validate_thought_scope(thought.metadata)
        _validate_provenance(thought.provenance)

        # Phase 2 -- decisive probe: reacquired from scratch, keyed on the
        # prepared record's content. Insert only if this still misses.
        async with (
            self._write_lock,
            self._dedup_lock,
            self._serialize_dedup_probe(operation="get_or_create") as opened_transaction,
        ):
            existing = await self._get_thought_by_content_hash(
                _compute_content_hash(thought.content),
                scope=scope_of(thought.metadata),
            )
            if existing is not None:
                # Another writer won the race between the two probes -- the
                # seam already ran once for this call; take the hit branch
                # instead of inserting.
                return await self._increment_confirmation(existing), False
            persisted = await self._insert_in_probe_window(
                thought,
                expires_after_seconds=expires_after_seconds,
                opened_transaction=opened_transaction,
            )
        # Write lock released above, at the top level; nested in the
        # caller's own suspend_auto_commit() window, the outer hold stays
        # through auto-embed / on_store / derivation below too -- see
        # _finish_create_thought's docstring for the durability and
        # lock-hold implications of that case.
        origin_token = _DERIVATION_ORIGIN.set("get_or_create")
        try:
            created = await self._finish_create_thought(persisted)
        finally:
            _DERIVATION_ORIGIN.reset(origin_token)
        return created, True

    #: Mutable ``ThoughtRecord`` fields a content-hash upsert copies from the
    #: incoming record onto a matched row. ``content`` is deliberately excluded
    #: — it is the hash key, so a match already has byte-identical content —
    #: as are identity/system-managed fields (ids, cycles, timestamps,
    #: ``confirmation_count``, ``access_count``, valid-time bounds).
    _UPSERT_MUTABLE_FIELDS = (
        "thought_type",
        "essence",
        "priority",
        "lifecycle_status",
        "source",
        "confidence",
        "source_type",
        "visibility",
        "metadata",
    )

    @_warn_once_per_candidate
    async def upsert_by_hash(
        self,
        thought: ThoughtRecord,
        *,
        expires_after_seconds: int | None = None,
        expected_revision: RevisionToken | None = None,
    ) -> ThoughtRecord:
        """Insert a thought, or update the matching row's mutable fields in place.

        A content-hash upsert with genuine **update-on-match** semantics,
        deliberately distinct from ``create_thought(deduplicate=True)``:

        * ``create_thought(deduplicate=True)`` treats a hash hit as a *sighting*
          of already-known content — it returns the stored record unchanged
          apart from recording a confirmation, and
          discards the incoming record's other fields.
        * ``upsert_by_hash`` treats a hash hit as a *newer version of the same
          content* — it overwrites the stored row's mutable fields
          (``essence``, ``priority``, ``metadata``, ``visibility``,
          ``lifecycle_status``, ``source``, ``confidence``, ``source_type``,
          ``thought_type``) from ``thought`` and returns the updated record. It
          does **not** bump ``confirmation_count``: the call expresses "make the
          stored thought look like this", not "I saw this again".

        The match is scoped: only a row of the candidate's own scope
        (``metadata["scope"]``; an absent key and ``null`` are the default
        scope) with the same content hash is updated. A row of another scope is
        never matched and never re-tagged, so identical content in two scopes
        is two rows.

        ``content`` itself is never written on the match branch — it is the hash
        key, so a match already has byte-identical content. Identity and
        system-managed fields (ids, cycles, timestamps, ``access_count``,
        valid-time bounds) are also preserved. Only fields that *differ* from
        the stored row are written, so an upsert whose mutable fields already
        match the stored thought is a no-op that returns it untouched (and, in
        particular, an unchanged ``lifecycle_status`` is never re-asserted,
        which would otherwise be rejected as a same-state transition). The
        update reuses :meth:`update_thought`, so it carries the same
        ``revision`` guard (which covers that call's own read-to-write window,
        and no more) and re-embeds when ``essence`` changed, exactly like any
        other edit.
        A miss runs the same **two-phase** path as :meth:`get_or_create`: the
        exploratory probe above found nothing, so this call releases
        ``_write_lock``, ``_dedup_lock`` and any ``BEGIN IMMEDIATE`` it opened,
        calls :meth:`prepare_thought_for_insert` holding no lock this call
        itself acquires,
        revalidates what it returns, then reacquires everything for a
        decisive probe keyed on the *prepared* record's content. If that
        still misses, the row is inserted (regular journal pipeline, via
        :meth:`_insert_new_thought_row`) and auto-embed / ``on_store`` /
        derivation run afterwards — at the top level, once the write lock is
        released; nested in the caller's own :meth:`suspend_auto_commit`
        window, while that outer hold stays in place instead (see
        :meth:`_finish_create_thought`'s docstring for both cases); if a
        second writer won the race in
        between, this call takes the hit (update-on-match) branch instead —
        the seam already ran for this call. **A stable hit costs zero seam
        calls**, exactly like :meth:`get_or_create`. See
        :meth:`prepare_thought_for_insert` for why the seam runs holding no
        lock this call itself acquires, on either probe.

        Choose :meth:`get_or_create` for "ensure it exists, don't touch it if it
        does"; choose ``upsert_by_hash`` for "make the stored thought match this
        record"; choose ``create_thought(deduplicate=True)`` for
        confirmation-counting of repeated sightings.

        **A token held across calls (opt-in).** With ``expected_revision`` the
        caller asserts that a row holding this content exists and its
        ``revision`` has not moved since the token was read, so only the
        exploratory probe runs
        and the call never inserts. In order: a token that is malformed, of an
        unknown version or for another entity type is refused before anything
        is read; the candidate's own metadata and provenance are validated as
        always; the probe finds no row with this content, and the call raises
        :class:`~engrava.domain.exceptions.StaleDataError` without running
        :meth:`prepare_thought_for_insert` or the decisive probe, and inserts
        nothing; the probe finds a row that is not the one the token names, and
        the call raises :class:`~engrava.domain.exceptions.InvalidRevisionTokenError`;
        the matched row's revision or the restore epoch is not the token's,
        and the call raises ``StaleDataError`` (a no-op upsert is refused under
        a stale token too: it cannot go stale silently); otherwise the call
        proceeds as above, and a matched row that already equals the candidate
        is returned unchanged. Every early token refusal listed here (no row
        has this content, another row, a stale revision or epoch) closes the
        probe's own transaction before raising, and leaves a caller's
        untouched. A refusal that comes later, from the update's own validation
        of the matched row (an invalid lifecycle transition, say), is not one
        of those: it relies on the probe's exception handler, which rolls back
        a transaction the probe opened, inside a caller's
        :meth:`suspend_auto_commit` window too when the failure wrote nothing
        (see :meth:`_serialize_dedup_probe` for the cases it leaves open). A
        failure after the update's own write, a cancellation, and a store that
        replaces ``update_thought`` keep the transaction for the window's
        exit, so a caller who catches such an error inside an otherwise empty
        window holds the write reservation until the window ends. Without
        ``expected_revision`` both probes, the preparation seam and the insert
        behave exactly as described above.

        Args:
            thought: The desired thought state. On a miss it is passed through
                :meth:`prepare_thought_for_insert` and inserted verbatim; on a
                hit its mutable fields are copied onto the existing row (keyed
                by ``content``).
            expires_after_seconds: Optional relative TTL in seconds, a positive
                ``int`` (not a ``bool``) whose expiry fits a ``datetime``,
                applied only when the thought is created. A hit does not re-arm
                TTL (``expires_at`` is a system-managed field left unchanged),
                matching :meth:`get_or_create`. The value is checked on the hit
                path too, and with ``expected_revision`` as well.
            expected_revision: Keyword-only. A token from
                :meth:`get_thought_versioned` for the row this content is
                expected to match. ``None`` (the default) skips the check.

        Returns:
            The persisted thought record: the freshly inserted row on a miss, or
            the updated existing row on a hit.

        Raises:
            EngravaError: If a ``BEFORE INSERT`` trigger skipped the insert on the miss path.
                The dedup insert's own savepoint is the rollback boundary: its row, journal
                entry and any write the trigger made are undone, and a reservation the
                probe opened itself is released. A write a ``prepare_thought_for_insert``
                override made before that savepoint opened is not part of it and can
                survive.
            ValueError: If ``thought.metadata`` violates the metadata-shape or
                size invariants, or names a ``scope`` outside the scope grammar
                (validated up front on both the hit and miss
                paths), if ``expires_after_seconds`` is not a positive ``int``
                whose expiry fits a ``datetime`` (checked at the same point,
                before the probe), or if :meth:`prepare_thought_for_insert`
                returns a record that fails that same revalidation on a miss.
            StaleDataError: If the matched row's guarded update writes no row:
                another guarded write bumped the row's ``revision`` between
                :meth:`update_thought`'s own read and its write, or deleted the
                row. The probe and the update are **not** one atomic step, and
                the guard is :meth:`update_thought`'s: it covers that one
                read-to-write window, so a competing edit to a field this
                upsert also writes that landed earlier is overwritten silently
                rather than reported here, unless ``expected_revision`` is
                given, which reports a moved ``revision`` or restore epoch since
                the token was read.
            WriteContentionError: The cross-connection write lock could not be
                acquired after retrying (see :meth:`_begin_dedup_write_lock`).
            ConnectionQuarantinedError: When the connection has been quarantined.
            InvalidRevisionTokenError: If ``expected_revision`` is malformed, has
                an unknown version prefix, or was issued for another entity
                type (raised before anything is read), or names a row other
                than the one the content hash matched (raised after the
                probe, with nothing written).

        With ``expected_revision``, ``StaleDataError`` also means the content
        matched no row, or the matched row's revision or the restore epoch is
        not the token's; ``MalformedRestoreEpochError`` means the stored
        restore epoch is not a non-negative integer.

        """
        expectation = self._decode_thought_token(expected_revision, thought_id=None)
        self._ensure_connection_usable()
        # Validate up front so an invalid-metadata candidate raises consistently
        # on both the hit (update) and miss (insert) branches.
        _validate_metadata(thought.metadata)
        _validate_thought_scope(thought.metadata)
        _validate_provenance(thought.provenance)
        _validate_expires_after_seconds(expires_after_seconds)

        # Phase 1 -- exploratory probe: a stable hit resolves right here, at
        # zero seam calls, and never reaches phase 2 below. With an expected
        # revision it is the only probe there is: a miss is refused here.
        async with self._write_lock, self._dedup_lock:
            opened_transaction = not self._db.in_transaction
            async with self._serialize_dedup_probe(operation="upsert_by_hash"):
                existing = await self._get_thought_by_content_hash(
                    _compute_content_hash(thought.content),
                    scope=scope_of(thought.metadata),
                )
                if expectation is not None:
                    await self._check_upsert_expectation(
                        expectation, existing, opened_transaction=opened_transaction
                    )
                if existing is not None:
                    return await self._upsert_matched_row(
                        thought,
                        existing,
                        opened_transaction=opened_transaction,
                        expected_revision=expected_revision,
                    )
                await self._end_exploratory_probe(opened_transaction=opened_transaction)
        # _write_lock, _dedup_lock and any BEGIN IMMEDIATE this call's own
        # probe opened are all released above -- the seam below runs holding
        # no lock this call itself acquires (an enclosing caller's own lock
        # is a different matter -- see prepare_thought_for_insert's docstring).

        thought = await self.prepare_thought_for_insert(thought)
        _validate_metadata(thought.metadata)
        _validate_thought_scope(thought.metadata)
        _validate_provenance(thought.provenance)

        # Phase 2 -- decisive probe: reacquired from scratch, keyed on the
        # prepared record's content. Insert only if this still misses.
        async with self._write_lock, self._dedup_lock:
            # Sampled again, not carried over from phase 1: the seam (or
            # anything else on this connection) may have left a transaction
            # open in between, and this window opened nothing then.
            opened_transaction = not self._db.in_transaction
            async with self._serialize_dedup_probe(operation="upsert_by_hash"):
                existing = await self._get_thought_by_content_hash(
                    _compute_content_hash(thought.content),
                    scope=scope_of(thought.metadata),
                )
                if existing is None:
                    # Insert-only, inside the window; auto-embed / on_store /
                    # derivation run afterwards -- at the top level, once the
                    # write lock is released; nested in the caller's own
                    # suspend_auto_commit() window, while that outer hold stays
                    # in place instead (see _insert_new_thought_row /
                    # _finish_create_thought's docstring for both cases).
                    persisted = await self._insert_in_probe_window(
                        thought,
                        expires_after_seconds=expires_after_seconds,
                        opened_transaction=opened_transaction,
                    )
                else:
                    # Another writer won the race between the two probes -- the
                    # seam already ran once for this call; take the hit branch
                    # instead of inserting.
                    return await self._upsert_matched_row(
                        thought, existing, opened_transaction=opened_transaction
                    )
        origin_token = _DERIVATION_ORIGIN.set("upsert_by_hash")
        try:
            return await self._finish_create_thought(persisted)
        finally:
            _DERIVATION_ORIGIN.reset(origin_token)

    async def _check_upsert_expectation(
        self,
        expectation: DecodedRevisionToken,
        existing: ThoughtRecord | None,
        *,
        opened_transaction: bool,
    ) -> None:
        """Refuse an ``upsert_by_hash`` whose token does not hold, closing the probe first.

        Runs inside the exploratory probe's window, after it looked the content
        hash up. The three refusals -- no row has this content, the matched row
        is not the one the token names, the matched row's revision or the
        restore epoch has moved -- all happen with the probe's own ``BEGIN
        IMMEDIATE`` possibly open. Each ends that transaction itself, through
        :meth:`_end_exploratory_probe` (a rollback of a transaction this call
        opened, never a caller's), before raising. The explicit cleanup is needed
        although :meth:`_serialize_dedup_probe`'s exception handler closes
        an empty transaction inside a caller's :meth:`suspend_auto_commit`
        window too: the handler leaves it open for a store that replaces
        ``update_thought`` and for a cancellation, and a caller who caught the
        refusal in an otherwise empty window would then be left holding the
        probe's transaction.

        Args:
            expectation: The decoded ``expected_revision``, already checked for
                syntax, version and entity type.
            existing: The row the content hash matched, or ``None``.
            opened_transaction: Whether this call's own window opened the
                transaction that may still be open, forwarded to
                :meth:`_end_exploratory_probe`.

        Raises:
            StaleDataError: If no row has this content, or the matched row's
                revision or the restore epoch is not the token's.
            InvalidRevisionTokenError: If the token names another row than the
                matched one.
            MalformedRestoreEpochError: If the stored restore epoch is not a
                non-negative integer.

        """
        if existing is None:
            await self._end_exploratory_probe(opened_transaction=opened_transaction)
            raise StaleDataError(
                entity_type="ThoughtRecord",
                entity_id=expectation.entity_id,
                expected_version=expectation.revision,
            )
        try:
            expectation.require_target(entity="thought", entity_id=existing.thought_id)
            await self._read_thought_row_for_write(existing.thought_id, expectation)
        except (StaleDataError, InvalidRevisionTokenError, MalformedRestoreEpochError):
            await self._end_exploratory_probe(opened_transaction=opened_transaction)
            raise

    async def _upsert_matched_row(
        self,
        thought: ThoughtRecord,
        existing: ThoughtRecord,
        *,
        opened_transaction: bool,
        expected_revision: RevisionToken | None = None,
    ) -> ThoughtRecord:
        """Hit branch shared by both of ``upsert_by_hash``'s probes.

        Applies whichever of ``thought``'s :attr:`_UPSERT_MUTABLE_FIELDS`
        differ from ``existing`` onto the stored row, or leaves the row
        untouched if none differ. Used identically whether the match was found
        on the first (exploratory) probe or the second (decisive) probe of
        :meth:`upsert_by_hash`'s two-phase miss path — the two probes share
        this one implementation so they cannot drift.

        Only the fields that actually differ are forwarded to
        :meth:`update_thought`. This keeps the update minimal (no spurious OCC
        churn or re-embed when a field is unchanged) and, critically, never
        re-asserts an identical ``lifecycle_status`` — ``evolve`` rejects
        same-state lifecycle transitions, so passing the stored value back
        verbatim would raise ``InvalidTransitionError``. ``update_thought``
        commits its own write (after its own journal append), the same
        "whoever writes, commits" rule :meth:`_insert_new_thought_row` and
        :meth:`_increment_confirmation` follow — this method needs no special
        handling for that case.

        Args:
            thought: The candidate whose mutable fields may overwrite ``existing``.
            existing: The stored row the content-hash probe matched.
            opened_transaction: Whether *this* call's own window opened the
                ``BEGIN IMMEDIATE`` that may still be open, forwarded from the
                caller so the no-change branch can end its own transaction
                without touching a caller's. See
                :meth:`_end_exploratory_probe`.
            expected_revision: The caller's token, already checked against
                ``existing`` by :meth:`_check_upsert_expectation`, forwarded to
                :meth:`update_thought` so its own early check and epoch-atomic
                guard protect the write. Passed on only when given, so an
                ``update_thought`` override that does not accept the keyword
                is called without it.

        Returns:
            ``existing`` unchanged when no field differs, or the record
            :meth:`update_thought` returns otherwise.

        """
        changes = {
            field: getattr(thought, field)
            for field in self._UPSERT_MUTABLE_FIELDS
            if getattr(thought, field) != getattr(existing, field)
        }
        if not changes:
            # No write happens on this branch at all, but the window that
            # found this match still holds the transaction that was open
            # before the probe ran -- its own `BEGIN IMMEDIATE` when this
            # call opened one, or an already-open outer transaction when it
            # reused one instead (it cannot know in advance that the match
            # needs no change) -- and the guard itself does not commit on a
            # clean exit. Closing
            # what nothing else here will, *without committing*: a
            # `_maybe_commit()` here would commit whatever the caller already
            # had pending, so their own later `rollback()` would find nothing
            # to undo -- a call that writes nothing must not commit somebody
            # else's work. `_end_exploratory_probe` rolls back instead, and
            # only the transaction this call itself opened, so the write
            # reservation is released without touching a caller's.
            await self._end_exploratory_probe(opened_transaction=opened_transaction)
            return existing
        if expected_revision is None:
            return await self.update_thought(existing.thought_id, **changes)
        return await self.update_thought(
            existing.thought_id, expected_revision=expected_revision, **changes
        )

    @_warn_once_per_candidate
    async def bulk_store(
        self,
        thoughts: list[ThoughtRecord],
        *,
        deduplicate: bool = False,
    ) -> list[ThoughtRecord]:
        # Write-lock classification: under _write_lock via _bulk_store_inner's
        # own suspend_auto_commit() window, which holds the lock for its whole
        # duration (own body has no direct SQL).
        """Persist many thoughts in a single transaction, all-or-nothing when this call owns it.

        The batch analogue of :meth:`create_thought` for ingest paths that
        would otherwise loop ``create_thought`` (one commit — and, under
        auto-embed, one embedding round trip — per thought). The whole loop
        runs under :meth:`suspend_auto_commit`, so:

        * **One commit** — every row commits together when the batch finishes,
          not once per row.
        * **All-or-nothing when this call owns the transaction** — if any row
          raises (duplicate id, metadata violation, an embedding failure under
          ``require_embedding=True``, …) the entire transaction is rolled back
          and *nothing* is persisted; the exception propagates. Partial
          batches never land this way — **provided this call's own**
          :meth:`suspend_auto_commit` **window is the outermost one.** Nested
          inside a caller's own :meth:`suspend_auto_commit` window, only the
          outermost window's exit decides commit or rollback (see that
          method's docstring): this call's own raise does not roll anything
          back at the inner level, so a caller that catches the error and lets
          its own window exit cleanly commits the batch's successful prefix
          along with the rest of its work.
        * **Order preserved** — the returned list is in input order, element
          *i* corresponding to ``thoughts[i]`` (or, under ``deduplicate=True``,
          the existing record that ``thoughts[i]`` collapsed onto).

        When auto-embed is active, the per-thought embed is suppressed during
        the insert loop. After the loop has completed, the collected records are
        embedded in **one** batch provider call (role-aware
        ``embed_document_batch`` when the provider implements
        :class:`RoleAwareEmbeddingProvider`, else
        ``embed_batch``; dispatched exactly like the single-item path), still
        inside the same transaction; an error in the loop means no call, and an
        empty collection makes none. A record is collected when its returned id
        was not stored before the batch (a snapshot taken before the loop) and
        was not returned earlier in it.

        **A vetoed row fails the batch.** A row whose insert a ``BEFORE INSERT`` trigger on
        ``thought`` skipped (``RAISE(IGNORE)``) raises :class:`EngravaError`, like any
        other failing row. The rollback covers the writes owned by the unit that raised:
        the row's insert savepoint, and the whole batch when this call owns the outermost
        :meth:`suspend_auto_commit` window (which also owns a raw transaction opened
        before entry). It does not cover writes a ``prepare_thought_for_insert`` override
        made before that unit, nor effects of hooks outside the database; and a nested
        batch whose caller catches the error can commit its successful prefix.

        When the derived-records seam is active, derivation is dispatched
        **locally once the batch window has exited**, for each returned record
        whose id the batch had not seen, in order until an error propagates, off
        the batch transaction.

        Like :meth:`suspend_auto_commit`, this call briefly toggles
        store-instance state (the deferred-commit flag, and a flag that defers
        per-thought embedding to the batch). The store owns a single
        connection, but a *second* writer does not need to be kept off it
        by convention: :attr:`_write_lock` covers this whole call the same
        way it covers :meth:`suspend_auto_commit`, so a concurrent task's
        guarded write on this instance simply waits for the batch to finish
        (or times out, per :attr:`_WRITE_LOCK_ACQUIRE_TIMEOUT_SECONDS`)
        instead of racing its toggled state. Submitting ``bulk_store`` from
        one task at a time is still the simplest mental model, not a
        requirement for correctness.

        Args:
            thoughts: The thoughts to persist, in order. An empty list is a
                no-op returning ``[]`` (no transaction is opened).
            deduplicate: Applied per row exactly like
                ``create_thought(deduplicate=True)`` — a row whose ``content``
                hash already exists records a confirmation on that record
                and yields the existing record instead of inserting.

        Returns:
            The persisted records in input order.

        Raises:
            ValueError: If any thought has a duplicate id, metadata that
                violates the shape/size invariants, or a ``scope`` outside the
                scope grammar. Rolls the whole batch
                back when this call's own :meth:`suspend_auto_commit` window
                is the outermost one; nested inside a caller's own window,
                only that outermost window's exit decides commit or rollback
                (see above).
            EmbeddingGenerationError: If batch auto-embed fails and
                ``require_embedding`` is ``True``. Same outermost-window
                caveat as above.
            EngravaError: If a ``BEFORE INSERT`` trigger skipped a row's insert.
                Same outermost-window caveat as above.
            ConnectionQuarantinedError: When the connection has been quarantined.

        """
        self._ensure_connection_usable()
        if not thoughts:
            return []

        embed_active = self._auto_embed and self._embedding_provider is not None
        derivation_active = self._derive_gates.enabled and isinstance(
            self._hooks,
            DerivedRecordProducerProtocol,
        )

        origin_token = _DERIVATION_ORIGIN.set("bulk_store")
        try:
            return await self._bulk_store_inner(
                thoughts,
                deduplicate=deduplicate,
                embed_active=embed_active,
                derivation_active=derivation_active,
            )
        finally:
            _DERIVATION_ORIGIN.reset(origin_token)

    async def _bulk_store_inner(
        self,
        thoughts: list[ThoughtRecord],
        *,
        deduplicate: bool,
        embed_active: bool,
        derivation_active: bool,
    ) -> list[ThoughtRecord]:
        """Run the ``bulk_store`` insert loop under the derivation-origin label.

        This helper runs the insert loop; the ``bulk_store`` public method is
        the thin wrapper that sets the informational ``DeriveContext.origin``
        for the batch.

        **Two phases: only the seam runs holding no lock this call itself
        acquires, and batch-wide; ordinary
        validation stays per-item, in the insert phase.** A batch has every
        one of its records up front, so phase 1 runs :meth:`prepare_thought_for_insert`
        — the seam itself, nothing else — over the *whole* batch before
        phase 2 ever takes ``_write_lock``. Phase 2 then runs under
        ``suspend_auto_commit`` (one transaction) and, for each
        already-seamed record in order, revalidates it (metadata,
        provenance) and inserts it (or dedup-resolves it) via
        :meth:`_create_thought_from_prepared`, which does not call the seam
        again.

        **Why the split is this narrow.** Running :meth:`_prepare_for_create`
        — validate, seam, revalidate — for the whole batch in phase 1, the way
        :meth:`create_thought` does it for one item, would keep the seam from
        holding any lock this call itself acquires, but it would change the
        caller-visible failure ordering: because *every* item's validation,
        not only its seam call, would run before *any* item's insert, a later
        item's ordinary (non-seam) validation error — invalid ``metadata`` or
        ``provenance``, either on the original candidate or on what the seam
        returned — could raise *before* an earlier item's own duplicate-id
        failure or ``on_store`` call was ever reached, silently replacing that
        earlier outcome and suppressing that earlier ``on_store``. A bare loop
        of :meth:`create_thought` calls does not do this: item *n* is fully
        finished — validated, seamed, inserted, ``on_store`` dispatched —
        before item *n + 1* is even looked at. Moving *only* the seam call to
        phase 1 and revalidating in phase 2, per item, immediately before
        that item's own insert, gives that same ordering: item *n*'s
        ordinary validation, insert, and ``on_store`` all happen within the
        same iteration of phase 2's loop, before item *n + 1*'s iteration
        begins, and a later item's validation failure cannot pre-empt an
        earlier one's insert-time or ``on_store`` outcome.

        **One difference from the other entry points: the seam itself, in
        phase 1, does not receive pre-validated input for the bulk path.** The
        other entry points (:meth:`create_thought`, :meth:`get_or_create`,
        :meth:`upsert_by_hash`) validate the candidate's ``metadata`` /
        ``provenance`` before calling the seam, so an override
        can rely on that precondition — see :meth:`prepare_thought_for_insert`'s
        ``Args`` — but here the seam call in phase 1 runs before phase 2's
        revalidation, on whatever ``thoughts`` was given, unvalidated. A
        seam call for item *m* raising anywhere in phase 1 (a validated
        precondition or not) stops the whole batch there. Only returned
        records whose id was absent before the batch and not returned earlier
        in it are collected as ``newly_created``. **After** the batch window
        has exited (the ``async with``), derivation is dispatched locally, for
        each collected record in order until an error propagates, off the batch
        transaction, each child its own guarded durable unit; a
        producer/child failure there can never roll back a committed source
        or child. There is no shared instance buffer —
        ``newly_created`` is a local variable of this call.

        **Leftover vector rows of a reused id** are handled per chunk of
        :data:`_RESIDUE_LOOKUP_CHUNK` ids: one lookup before the chunk's rows
        are inserted (:meth:`_snapshot_embedding_residue`), then each genuine
        insert purges the rows found for its own id, in its own unit, through
        :meth:`_insert_new_thought_row`. A deduplication hit inserts nothing
        and purges nothing.

        Args:
            thoughts: The thoughts to persist, in order.
            deduplicate: Per-row content-hash deduplication toggle.
            embed_active: Whether auto-embed is active for this batch.
            derivation_active: Whether the derived-records seam is active (used to
                collect the records to derive once the batch window has exited).

        Returns:
            The persisted records in input order.

        """
        # Phase 1 -- *only* the pre-insert seam itself, over the whole batch,
        # holding no lock this call itself acquires. Deliberately not
        # _prepare_for_create: that helper
        # also validates (before and after the seam), and running validation
        # here, batched across the whole input ahead of phase 2, would let a
        # later item's ordinary validation error pre-empt an earlier item's
        # duplicate-id or on_store outcome (see this method's docstring). Only
        # the seam -- the one piece of overridable code that must run without
        # holding a lock this call itself acquires -- runs here; ordinary
        # validation runs in phase 2, per item, at the point the base loop of
        # create_thought() calls would have run it.
        prepared_thoughts = [await self.prepare_thought_for_insert(thought) for thought in thoughts]

        newly_created: list[ThoughtRecord] = []
        async with self.suspend_auto_commit():
            # Phase 2 -- ``_write_lock`` held for this whole window. Snapshot
            # the ids that already exist, to compare each record's returned id
            # with them, never by instance identity. (Instance identity is
            # unreliable: ``create_thought`` rebuilds the record to populate
            # timestamps.) Taken here, inside this ``suspend_auto_commit``
            # window — which holds ``_write_lock`` for its whole duration —
            # so no concurrent task's insert can land between this read and
            # the loop below that relies on it. Only a record whose returned id is
            # absent here — and was not returned earlier in this same batch — is
            # collected for embedding and for derivation. Taken whenever embedding OR the
            # derived-records seam is active, so a returned id that existed
            # before the batch does not derive, even with auto-embed off.
            pre_existing_ids: set[str] = set()
            if embed_active or derivation_active:
                pre_existing_ids = await self._existing_thought_ids()
            # Saved here, inside the locked window and next to the residue snapshot, and
            # restored below: a batch started from inside this one (an ``on_store``
            # hook may do that) must not re-enable per-row auto-embed for the outer
            # batch when it ends or fails.
            outer_suppress_auto_embed = self._suppress_auto_embed
            self._suppress_auto_embed = embed_active
            # Leftover vector rows of a reused id are looked up once per chunk
            # of ids (see _snapshot_embedding_residue); each genuine insert then
            # purges its own. Saved and restored so that a batch started from
            # inside this one (an ``on_store`` hook may do that) leaves the
            # outer batch's chunk intact.
            outer_residue_snapshot = self._residue_snapshot
            self._residue_snapshot = {}
            try:
                persisted: list[ThoughtRecord] = []
                inserted: list[ThoughtRecord] = []
                seen_before: set[str] = set(pre_existing_ids)
                for index, thought in enumerate(prepared_thoughts):
                    if index % _RESIDUE_LOOKUP_CHUNK == 0:
                        await self._snapshot_embedding_residue(
                            [
                                chunk_thought.thought_id
                                for chunk_thought in prepared_thoughts[
                                    index : index + _RESIDUE_LOOKUP_CHUNK
                                ]
                            ]
                        )
                    # Ordinary validation, per item, at the point the base
                    # per-item create_thought() loop would have run it --
                    # right before *this* item's own insert, not batched
                    # ahead of the whole loop (see this method's docstring).
                    # Validates what the seam returned; the seam already ran,
                    # holding no lock this call itself acquires, in phase 1
                    # above.
                    _validate_metadata(thought.metadata)
                    _validate_thought_scope(thought.metadata)
                    _validate_provenance(thought.provenance)
                    record = await self._create_thought_from_prepared(
                        thought,
                        expires_after_seconds=None,
                        deduplicate=deduplicate,
                    )
                    persisted.append(record)
                    if record.thought_id not in seen_before:
                        if embed_active:
                            inserted.append(record)
                        if derivation_active:
                            newly_created.append(record)
                    seen_before.add(record.thought_id)
                if embed_active and inserted:
                    await self._batch_embed_thoughts(inserted)
            finally:
                self._suppress_auto_embed = outer_suppress_auto_embed
                self._residue_snapshot = outer_residue_snapshot
        # The batch window has exited: dispatch derivation locally, off the
        # transaction, for each returned record whose id the batch had not seen;
        # an error that propagates stops the loop.
        for record in newly_created:
            await self._dispatch_derivation(record)
        return persisted

    async def _existing_thought_ids(self) -> set[str]:
        """Return the set of ``thought_id`` values currently in the table.

        Used by :meth:`bulk_store` to snapshot the stored ids before a batch, so
        each record's returned id can be compared with them, independent of
        Pydantic instance identity.

        Returns:
            Every ``thought_id`` currently stored.

        """
        cursor = await self._db.execute("SELECT thought_id FROM thought")
        rows = await cursor.fetchall()
        return {str(row[0]) for row in rows}

    # ------------------------------------------------------------------
    # Derived-records extension seam
    # ------------------------------------------------------------------

    async def derive_existing(self, thought_id: str) -> DeriveResult:
        """Run the registered derived-records producer over a stored thought.

        The explicit backfill counterpart of the automatic on-store derived-
        records trigger (:meth:`_dispatch_derivation`): for an already-stored
        source thought it invokes the configured producer capability and persists
        every returned child through the **same** core-owned per-child lifecycle
        the on-store path uses (:meth:`_derive_and_persist` →
        :meth:`_persist_derived_child`). Because backfilled children share the
        on-store path's exact content-addressed identity, guarded lifecycle, and
        optional ``DERIVED_FROM`` edge, a backfill **converges** with the on-store path:
        its output is byte-identical to what an on-store write would have produced
        for the same content, so backfilled and auto-derived records dedup against
        one another. This convergence holds for producers that respect the
        informational-``origin`` contract: ``DeriveContext.origin`` is **not part
        of the content-hash identity** and a producer must not derive a child's
        content or identity from it. ``origin`` already varies across the on-store
        entry points (``create_thought`` / ``bulk_store`` / ``get_or_create`` /
        ``upsert_by_hash``) and again here, so a producer that keyed its output off
        ``origin`` would already diverge between two on-store writes — this is the
        seam contract, not a limitation specific to backfill. ``derive_existing`` can
        retry eligible sources.
        A child a ``BEFORE INSERT`` trigger on ``thought`` vetoes is not "already present":
        the veto fires before the identity conflict, so the child is stored nowhere and is
        in none of the three tallies (reused included), even when its identity exists.

        Gating (independent of ``DeriveGates.enabled``): this runs whenever a
        producer capability is present, honouring ``DeriveGates.on_error`` and
        ``max_derived_per_source`` — but **not** ``DeriveGates.enabled``, which
        governs only the automatic on-store trigger. So an existing base can be
        backfilled once without committing to automatic derivation on every future
        write. With no producer capability registered it is a clean no-op for a readable
        source; a damaged source raises either way.

        Recursion guard: it consults and sets the same :data:`_IN_DERIVATION`
        guard as the on-store path, so a producer's own nested public write
        (including a nested ``derive_existing``) never re-dispatches — depth stays
        at most one — and a ``derive_existing`` invoked from within a derivation is
        a no-op. A source recognised as a derived record is not re-derived: it
        carries an outgoing ``DERIVED_FROM`` edge, or (a child persisted without
        that edge, ``DerivedRecord.attach_provenance_edge=False``) its id equals
        the content address of its own content. The content-address check costs
        no query and holds for a child as the seam wrote it: once the child's
        content is edited its id no longer matches, and a backfill treats it as
        a source again, which is right for new content. A thought an application
        gave its content address on purpose is skipped by a backfill the same way;
        the automatic on-store trigger consults no such marker.

        Unlike :meth:`_dispatch_derivation` it does **not** early-return inside a
        caller-held ``suspend_auto_commit`` window (or a caller-held raw
        ``BEGIN``): the source is already stored by an earlier call, so there is
        no source-durability reason to defer. If a caller
        wraps it in an open transaction, the children simply join that
        transaction like any other write — but who then decides *when* that
        becomes durable depends on which kind of transaction it is. A
        ``suspend_auto_commit`` window suppresses every write's own
        auto-commit for its whole duration, so the caller genuinely owns the
        children's durability: nothing commits until the window's own single,
        final commit. A raw ``BEGIN`` does **not** suppress it: a child's own
        successful step still calls its own ``_maybe_commit()``, which — since
        nothing told it to defer — actually commits the shared transaction
        (the caller's own pending write included) as soon as that step
        succeeds, well before the caller's own explicit commit. See
        :meth:`_insert_derived_row` and :meth:`_insert_derived_edge` for the
        two steps that can trigger this.

        Core attempts to roll a failed child step back to its own savepoint unit
        while that savepoint exists (see :meth:`_persist_derived_child`); SQLite
        can still end the whole transaction. Under ``DeriveGates.on_error="log"``
        the dispatch logs and continues in the cases :meth:`_run_derivation` lists
        (a ``CorruptRecordError`` or a quarantine propagates under either
        policy). Under ``on_error="raise"`` the error
        propagates: if the caller lets it escape the outermost open
        ``suspend_auto_commit`` window uncaught, the window rolls back
        everything it holds (its own normal atomicity, not a behaviour unique
        to backfill) unless the connection is quarantined. Outside a suspend
        window each child commits as its own durable unit (per-child
        isolation).

        Args:
            thought_id: The already-stored source thought to derive from.

        Returns:
            A :class:`~engrava.domain.protocols.derived_records.DeriveResult`
            tallying children created / reused / skipped for this run (all zero
            for a clean skip or no-op of a readable source).

        Raises:
            SourceThoughtNotFoundError: If ``thought_id`` does not exist.
            DerivedRecordError: If the producer's return violates the seam's
                deterministic contract (over cap, an identity collision, a record
                naming a scope other than its source's, or a source holding a
                scope outside the scope grammar) and
                ``DeriveGates.on_error="raise"``.
            ConnectionQuarantinedError: When the connection has been quarantined.
            CorruptRecordError: If the source, or a stored row a derived child would reuse, is
                damaged; raised before the producer runs or before any child is written, whatever
                ``on_error`` says, and also when no producer is registered or the call is nested
                in a derivation (a no-op never hides a damaged source).

        """
        self._ensure_connection_usable()
        row = await self._get_thought_row(thought_id)
        if row is None:
            # A missing source is a precondition failure (an error), distinct from
            # the clean empty result returned for an ineligible source below.
            raise SourceThoughtNotFoundError(thought_id)
        # A damaged source is refused before every no-op below (a nested call, no
        # producer registered, a source that is itself a derived record), so none of
        # them reports a clean result for a record that cannot be read.
        _refuse_if_damaged("thought", thought_id, self._row_payloads(row))
        # Nested no-op: a derive_existing issued from within an active derivation
        # (e.g. by a contract-violating producer) must not re-dispatch (depth ≤ 1).
        if _IN_DERIVATION.get():
            return DeriveResult(thought_id=thought_id)
        # Capability-present gate — deliberately independent of DeriveGates.enabled
        # (that master switch governs only the automatic on-store trigger).
        if not isinstance(self._hooks, DerivedRecordProducerProtocol):
            return DeriveResult(thought_id=thought_id)
        producer: DerivedRecordProducerProtocol = self._hooks
        # A source recognised as a derived record is not re-derived. A derived
        # child's id is the content address of its content (scoped, outside the
        # default scope), which marks one stored without its provenance edge and
        # costs no query; an outgoing DERIVED_FROM edge is the structural marker
        # for the rest.
        if _has_derived_identity(
            thought_id,
            row["content"],
            _scope_key_of_stored(row["metadata_json"], codec=self._payload_codec),
        ):
            return DeriveResult(thought_id=thought_id)
        if await self._has_outgoing_derived_edge(thought_id):
            return DeriveResult(thought_id=thought_id)
        # Derive from the raw stored row (never on_retrieve-transformed). This also
        # avoids buffering an access.
        source = self._row_to_thought(row)
        outcome = await self._derive_and_persist(producer, source, _ORIGIN_DERIVE_EXISTING)
        return DeriveResult(
            thought_id=thought_id,
            created=outcome.created,
            reused=outcome.reused,
            skipped=outcome.skipped,
        )

    async def _has_outgoing_derived_edge(self, thought_id: str) -> bool:
        """Return whether *thought_id* is itself a derived record.

        A derived child whose record asks for it is linked to its source by an
        outgoing ``DERIVED_FROM`` edge (derived -> source), so an outgoing edge of
        that type is the structural marker that a thought was produced by the
        derived-records seam. The explicit backfill entry point consults this to
        skip a source that is itself a derived record. The query is index-backed
        (``idx_edge_type_from``) and short-circuits on the first match.

        Args:
            thought_id: The candidate source thought id.

        Returns:
            ``True`` when at least one outgoing ``DERIVED_FROM`` edge exists.

        """
        cursor = await self._db.execute(
            "SELECT 1 FROM edge WHERE from_thought_id = ? AND edge_type = ? LIMIT 1",
            (thought_id, EdgeType.DERIVED_FROM.value),
        )
        return await cursor.fetchone() is not None

    async def _dispatch_derivation(self, source: ThoughtRecord) -> None:
        """Persist an extension's derived records for a source thought.

        Runs only when the seam is enabled, auto-commit is not suspended, the
        recursion guard is clear, and the configured hooks
        object implements
        :class:`~engrava.domain.protocols.derived_records.DerivedRecordProducerProtocol`.
        When any of those does not hold it returns without touching the store, so
        the disabled/absent path produces byte-identical persisted results (DB +
        journal) — it does at most a single cheap capability/enabled check before
        returning, not zero extra work.

        When called while **the current task's own** auto-commit window is still
        open it returns without dispatching: that source is not yet durable and
        derivation must never run inside a transaction. This is asked of the
        current task only — via a task-local marker, not the instance-wide
        ``_skip_auto_commit_depth`` — so a *different* task's open window (which
        holds no transaction this source's insert belongs to) is invisible here;
        see ``_current_auto_commit_window`` and ``_open_auto_commit_windows``.
        ``bulk_store`` instead dispatches derivation locally, *after* its batch
        window exits, for each returned record whose id the batch had not seen, in
        order until an error propagates; a
        caller writing inside its own
        ``suspend_auto_commit`` window triggers derivation via an explicit
        re-run/backfill -- recoverability, not automatic recovery. In
        ``create_thought`` a dedup / hash hit returns before the dispatch call.

        The recursion guard (:data:`_IN_DERIVATION`) is set for the whole
        dispatch — including any nested public write a (contract-violating)
        producer might issue — so derivation depth never exceeds one.

        Args:
            source: The source record to derive from.

        """
        if not self._derive_gates.enabled:
            return
        if _IN_DERIVATION.get():
            return
        window_id = self._current_auto_commit_window.get()
        if window_id is not None and window_id in self._open_auto_commit_windows:
            # Not yet durable inside THIS TASK's own suspended-commit window —
            # asked of the current task only (see `_current_auto_commit_window`),
            # so another task's open window never trips this. Do not dispatch
            # and do not buffer; bulk_store dispatches locally after its window, and
            # a caller writing inside a window triggers derivation via explicit backfill.
            return
        if not isinstance(self._hooks, DerivedRecordProducerProtocol):
            return
        # Share the exact per-child dispatch path with the explicit backfill
        # entry point (:meth:`derive_existing`). The returned tally is only
        # meaningful to that caller, so the on-store trigger discards it (callers
        # observe on-store derivation through the store state, not a return).
        await self._derive_and_persist(self._hooks, source, _DERIVATION_ORIGIN.get())

    async def _derive_and_persist(
        self,
        producer: DerivedRecordProducerProtocol,
        source: ThoughtRecord,
        origin: str,
    ) -> _DerivationOutcome:
        """Build the context, set the recursion guard, and run derivation.

        The single code path shared by the automatic on-store trigger
        (:meth:`_dispatch_derivation`) and the explicit backfill entry point
        (:meth:`derive_existing`), so both produce byte-identical children and
        edges: the source content-hash identity, the guarded per-child lifecycle,
        and the recursion guard are all computed here in exactly one place. The
        two callers differ only in their *gating* (the on-store trigger honours
        ``DeriveGates.enabled``; backfill runs on capability-present alone) and in
        the informational ``origin`` label — never in how a child is persisted.

        The context's ``cycle_at_derivation`` is the source's own
        ``updated_cycle`` (the cycle observed on the source thought), so a
        backfilled child is stamped with exactly the cycle its on-store
        counterpart would receive — the property that makes backfill converge
        byte-identically with the on-store path.

        The caller MUST have already confirmed the producer capability and that
        the source is eligible; this method unconditionally dispatches.

        Args:
            producer: The derived-record producer capability.
            source: The source record to derive from.
            origin: Informational ``DeriveContext.origin`` label for this path.

        Returns:
            The per-source tally of created / reused / skipped children.

        """
        ctx = DeriveContext(
            source_thought_id=source.thought_id,
            source_content_hash=_compute_content_hash(source.content),
            cycle_at_derivation=source.updated_cycle,
            origin=origin,
        )
        token = _IN_DERIVATION.set(True)
        try:
            return await self._run_derivation(producer, source, ctx)
        finally:
            _IN_DERIVATION.reset(token)

    async def _run_derivation(
        self,
        producer: DerivedRecordProducerProtocol,
        source: ThoughtRecord,
        ctx: DeriveContext,
    ) -> _DerivationOutcome:
        """Invoke the producer and persist its derived records per-child.

        ``CancelledError`` and ``CorruptRecordError`` always propagate (they are
        not ``on_error`` cases), as does any ``BaseException`` that is not an
        ``Exception``. Under ``on_error="log"`` any other producer exception is
        logged and skipped, and any other ``Exception`` that
        :meth:`_persist_derived_child` raises is logged and the remaining
        children continue, unless it quarantined the connection (see below);
        under ``on_error="raise"`` the error re-raises, aborting the remaining
        children.

        **A quarantined connection is non-continuable under either policy.**
        Persisting a child uses failure-atomic units (:meth:`_write_readback_savepoint`
        via :meth:`_insert_derived_row`, :meth:`_insert_derived_edge` and
        :meth:`store_embedding`); when a unit's own unwind cannot be trusted it
        quarantines the connection and re-raises the child's original error. Seeing
        the connection quarantined after a child failure means every later write
        that reaches the database would fail fast anyway, so the remaining children
        are never attempted and the original error always propagates -- logged first
        under ``"log"``, since that policy would otherwise swallow it.

        Args:
            producer: The derived-record producer capability.
            source: The source record.
            ctx: The derivation context.

        Returns:
            The per-source tally of children created / reused / skipped. A child
            is *created* when its content-addressed row is newly inserted,
            *reused* when it collided with an existing row (conflict-as-reuse),
            and *skipped* when its persistence failed under ``on_error="log"``.

        """
        on_error = self._derive_gates.on_error
        records = await self._collect_derived(producer, source, ctx, on_error)
        if records is None:
            return _DerivationOutcome()
        # The run is one unit: every existing row a child would reuse is checked
        # before the first child is written. A damaged one is a store-integrity
        # error, not a producer error, so it is raised whatever ``on_error`` says
        # and is never counted as a skipped child.
        await self._refuse_damaged_thoughts(self._reused_child_ids(source, records))
        row_outcomes = dict.fromkeys(self._DerivedRowOutcome, 0)
        skipped = 0
        for record in records:
            try:
                outcome = await self._persist_derived_child(source, record, ctx)
            except (asyncio.CancelledError, CorruptRecordError):
                # A damaged stored record is a store-integrity error, not a
                # failure of this child: it is never skipped or logged away.
                raise
            except Exception as child_exc:
                if self._connection_quarantined:
                    # Non-continuable regardless of on_error: a unit's own
                    # unwind failed while persisting this child (see
                    # _write_readback_savepoint), so the connection can no
                    # longer be trusted and every later write would fail fast
                    # anyway. Abort the remaining children and let the
                    # original error through -- logged first under "log",
                    # which would otherwise swallow it.
                    if on_error == "log":
                        logger.error(  # noqa: TRY400 -- exception() would render the exception again
                            "derived-record persistence quarantined the connection "
                            "for source %s; aborting remaining children: %s; stack "
                            "(file:line in function, not a full exception-chain rendering):\n%s",
                            ctx.source_thought_id,
                            _describe_for_log(child_exc),
                            _frame_only_stack(child_exc),
                        )
                    raise
                if on_error == "raise":
                    raise
                logger.warning(
                    "derived-record persistence failed for source %s; continuing: %s; stack "
                    "(file:line in function, not a full exception-chain rendering):\n%s",
                    ctx.source_thought_id,
                    _describe_for_log(child_exc),
                    _frame_only_stack(child_exc),
                )
                skipped += 1
            else:
                # A vetoed child is in none of the three tallies.
                row_outcomes[outcome] += 1
        return _DerivationOutcome(
            created=row_outcomes[self._DerivedRowOutcome.INSERTED],
            reused=row_outcomes[self._DerivedRowOutcome.REUSED],
            skipped=skipped,
        )

    @staticmethod
    def _reused_child_ids(source: ThoughtRecord, records: Sequence[DerivedRecord]) -> list[str]:
        """Return the content-addressed ids the derived records would be stored under.

        A record whose scope the seam rejects has no id here; its own persistence
        step reports that, per ``on_error``.

        Args:
            source: The source record.
            records: The producer's bounded result.

        Returns:
            The child ids, in the producer's order.

        """
        ids: list[str] = []
        for record in records:
            try:
                ids.append(_derived_child_id(_derived_scope(source, record), record.content))
            except DerivedRecordError:
                continue
        return ids

    async def _collect_derived(
        self,
        producer: DerivedRecordProducerProtocol,
        source: ThoughtRecord,
        ctx: DeriveContext,
        on_error: str,
    ) -> list[DerivedRecord] | None:
        """Invoke the producer, consume its sequence, and enforce the cap.

        Both the ``derive_records`` call **and** the consumption of its returned
        sequence run inside one fail-open guard: an exception raised while
        producing *or while iterating* the result (e.g. a lazy sequence that
        raises mid-iteration) is, under ``on_error="log"``, logged and swallowed;
        under ``on_error="raise"`` it re-raises. ``CancelledError`` and
        ``CorruptRecordError`` always propagate. At most
        ``max_derived_per_source + 1`` items are pulled, so a lazy or unbounded
        sequence cannot flood the store; an over-cap return is rejected — before
        any child is written — per ``on_error``.

        Args:
            producer: The derived-record producer capability.
            source: The source record.
            ctx: The derivation context.
            on_error: The active failure policy (``"raise"`` / ``"log"``).

        Returns:
            The bounded list of derived records, or ``None`` when the producer
            failed, iteration failed, or an over-cap return was rejected under
            ``on_error="log"``.

        Raises:
            DerivedRecordError: When the return is over-cap and
                ``on_error="raise"``.

        """
        cap = self._derive_gates.max_derived_per_source
        try:
            raw = await producer.derive_records(source, ctx)
            collected = list(islice(raw, cap + 1))
        except (asyncio.CancelledError, CorruptRecordError):
            # A producer that reads a damaged stored record fails the run whatever
            # ``on_error`` says (nothing has been written yet): it is a store-integrity
            # error, not a producer failure.
            raise
        except Exception as producer_exc:
            if on_error == "raise":
                raise
            logger.warning(
                "derive_records failed for source %s; skipping derivation: %s; stack "
                "(file:line in function, not a full exception-chain rendering):\n%s",
                ctx.source_thought_id,
                _describe_for_log(producer_exc),
                _frame_only_stack(producer_exc),
            )
            return None
        if len(collected) > cap:
            msg = f"producer returned more than max_derived_per_source={cap} records"
            if on_error == "raise":
                raise DerivedRecordError(source.thought_id, msg)
            logger.warning("%s for source %s; skipping derivation", msg, ctx.source_thought_id)
            return None
        return collected

    async def _persist_derived_child(
        self,
        source: ThoughtRecord,
        record: DerivedRecord,
        ctx: DeriveContext,
    ) -> SqliteEngravaCore._DerivedRowOutcome:
        """Persist a single derived record as an ordinary thought, per-child.

        Runs the same lifecycle an ordinary thought gets — insert →
        ``_maybe_commit`` → auto-embed → (optional) ``DERIVED_FROM`` edge — but
        without re-entering ``on_store`` (derived records are core-persisted).
        Insertion and the edge are conflict-safe at the DB level, so a child
        colliding with an existing row is reused, not re-inserted.

        Enrichment (embedding + edge) is completion-driven, not insert-driven:
        the embedding is generated only when the persisted row has none yet, and
        the edge insert is conflict-safe. So a re-run over a child that committed
        but never got enriched — e.g. a crash or cancellation between the child's
        commit and its post-commit embedding/edge -- can complete the enrichment
        idempotently -- recoverability, not atomic enrichment.

        Enrichment always targets the **stored** row's own content, never the
        producer's content. On a conflict-as-reuse hit the stored row may differ
        from the producer's record (a caller can pre-create a thought whose id
        equals a derived child's deterministic id but with different content), so
        the embedding is computed from the re-read stored row — a producer-content
        vector is never attached to a row whose content differs.

        Per-child transaction isolation: outside a ``suspend_auto_commit`` window, a
        child's **row** commits as its own durable unit; its enrichment
        (any embedding, and the ``DERIVED_FROM`` edge if the record asks for it) completes
        afterward, so a child may be durably present yet not-yet-enriched — a
        partial state, not atomic enrichment. Core attempts to roll a
        failed step back to its own savepoint unit while that savepoint exists, in
        a caller's
        ``suspend_auto_commit`` window or raw ``BEGIN`` too. The row
        insert and its journal append (:meth:`_insert_derived_row`) are one
        :meth:`_write_readback_savepoint` unit; the ``DERIVED_FROM`` edge insert
        and its append (:meth:`_insert_derived_edge`) are another. The embed step
        needs no unit of its own: a provider failure writes nothing, and a failed
        :meth:`store_embedding` unwinds through that method's own unit. SQLite
        can still end the whole transaction (a failed commit, a trigger's
        ``RAISE(ROLLBACK)``, an ``ON CONFLICT ROLLBACK`` constraint), and then
        every pending write goes, the caller's included.

        Args:
            source: The source record.
            record: The producer-owned derived record.
            ctx: The derivation context.

        Returns:
            ``INSERTED`` when the child's row was newly inserted (created),
            ``REUSED`` when an existing row with the same content-addressed identity
            was reused (conflict-as-reuse), ``VETOED`` when a ``BEFORE INSERT``
            trigger on ``thought`` skipped the insert. A vetoed child is stored
            nowhere (no row, no journal entry, no embedding, no provenance edge)
            and is in no tally, not even skipped: derivation goes on with the next
            child under either ``on_error`` policy. A skipped child never returns —
            it raises (surfaced per ``on_error`` by the caller).

        **Scope.** A child takes its **source's** scope, and its identity includes
        it (see :func:`_derived_child_id`): the default scope keeps the plain
        content address, any other scope a scoped one. On every reuse, with or
        without a provenance edge, the stored row's scope must equal the
        source's; otherwise it is a collision. The content comparison below runs
        only for a record that attaches the edge.

        Raises:
            DerivedRecordError: When the source holds a scope outside the scope
                grammar, when the record sets a ``metadata.scope`` other than
                its source's, when the derived identity would collide with the
                source thought itself, or when a conflict-as-reuse hit lands on
                a pre-existing row of another scope, or (for a record that
                attaches the edge) whose stored content differs from the derived
                record (a foreign-identity collision — no provenance edge is
                attached and the collision is surfaced per ``on_error``).
            ConnectionQuarantinedError: When a step's own unit could not unwind
                its failure and quarantined the connection (see
                :meth:`_write_readback_savepoint`).

        """
        scope = _derived_scope(source, record)
        child_id = _derived_child_id(scope, record.content)
        if child_id == source.thought_id:
            # Pure pre-check — no database work has happened yet, nothing to undo.
            raise DerivedRecordError(
                source.thought_id,
                "derived record identity collides with its source thought",
            )
        child = self._build_derived_thought(record, child_id, ctx, source, scope)
        reused_foreign = False
        collision = "derived record identity collides with an unrelated stored thought"
        # Each step below relies on its own savepoint on failure; no compensating
        # rollback here at all. `_insert_derived_row` and `_insert_derived_edge`
        # each wrap their own insert + journal append in their own
        # `_write_readback_savepoint` unit (see their docstrings), which attempts to
        # roll a failed step back while its savepoint exists, in a caller's own
        # `suspend_auto_commit` window or raw `BEGIN` too (SQLite can still end
        # the whole transaction). The embed step below needs no unit of its own: a
        # provider failure raises before writing anything, and a failed
        # `store_embedding` unwinds through that method's own unit. Every
        # `async with self._write_lock:` here is a re-entrant no-op once
        # acquired (`_insert_derived_row` / `_insert_derived_edge` /
        # `store_embedding` each take it themselves too), so a failing step's
        # own unwind always runs under the same lock hold its write did.
        async with self._write_lock:
            row_outcome = await self._insert_derived_row(child)
        if row_outcome is self._DerivedRowOutcome.VETOED:
            # Nothing of the child exists: no enrichment, no edge, no tally.
            return row_outcome
        inserted = row_outcome is self._DerivedRowOutcome.INSERTED
        async with self._write_lock:
            # Re-read the stored row once: it is both the enrichment
            # target (its own content, never the producer's) and the
            # basis for the provenance identity-collision check below. On
            # a conflict-as-reuse hit it may be a foreign row a caller
            # pre-created at this deterministic id.
            stored_row = await self._get_thought_row(child_id)
            # Scope guard, on every reuse and whether or not an edge is
            # attached: a child moved to another scope after it was derived, or
            # a row of another scope pre-created at this identity, is not this
            # source's child. Its row is left untouched (not even embedded), and
            # no edge joins two scopes.
            foreign_scope = (
                not inserted
                and stored_row is not None
                and _scope_key_of_stored(stored_row["metadata_json"], codec=self._payload_codec)
                != scope_key_of_value(scope)
            )
            if (
                self._auto_embed
                and self._embedding_provider is not None
                and not self._suppress_auto_embed
                and stored_row is not None
                and not foreign_scope
                and await self.get_embedding(child_id) is None
            ):
                # Embed the persisted row's actual content — not the
                # producer's — so a reused foreign row never receives a
                # producer-content vector.
                await self._auto_embed_thought(self._row_to_thought(stored_row))
        if foreign_scope:
            reused_foreign = True
            collision = "derived record identity collides with a stored thought of another scope"
        if record.attach_provenance_edge and not reused_foreign:
            # Provenance guard: only attach the ``DERIVED_FROM`` edge when the
            # stored row's content actually matches the derived record. A
            # caller can pre-create a thought whose id equals
            # ``uuid5(record.content)`` but with DIFFERENT content; reusing
            # that row and still attaching the edge would assert a false
            # "derived from source" provenance. On a mismatch treat it as an
            # identity collision: skip the edge and surface it per
            # ``on_error`` (mirroring the source-id collision above).
            if stored_row is None or stored_row["content"] != record.content:
                reused_foreign = True
            else:
                async with self._write_lock:
                    await self._insert_derived_edge(
                        child_id,
                        source.thought_id,
                        ctx.cycle_at_derivation,
                    )
        if reused_foreign:
            # Foreign-identity collision: the conflict-as-reuse hit landed on a
            # pre-existing row whose content differs from this derived record, so
            # no provenance edge was attached. Surface it outside any unwind path
            # — no uncommitted mutation is pending (the reuse insert aborted
            # cleanly and any stored-row embedding already committed) — so
            # ``_run_derivation`` applies ``on_error`` (log→skip this child /
            # raise→abort remaining), exactly like the source-id collision.
            raise DerivedRecordError(source.thought_id, collision)
        return row_outcome

    def _build_derived_thought(
        self,
        record: DerivedRecord,
        child_id: str,
        ctx: DeriveContext,
        source: ThoughtRecord,
        scope: str | None,
    ) -> ThoughtRecord:
        """Assemble the core ``ThoughtRecord`` for a derived child.

        Core owns every system-managed field: identity (the deterministic
        content hash), the ``essence`` (derived from content), timestamps, cycle
        (from ``ctx``), and a ``CREATED`` lifecycle status. Provenance origin
        (``source``/``source_type``) and the scope are inherited from the source
        thought. The producer contributes only content, type, priority, and the
        metadata payload.

        Args:
            record: The producer-owned derived record.
            child_id: The deterministic child identity.
            ctx: The derivation context (supplies the cycle).
            source: The source thought (supplies provenance origin fields).
            scope: The source's scope, which the child takes; ``None`` for the
                default scope.

        Returns:
            A fully-populated core :class:`ThoughtRecord`.

        """
        now_iso = datetime.datetime.now(datetime.UTC).isoformat()
        metadata = dict(record.metadata)
        if scope is not None:
            metadata[SCOPE_KEY] = scope
        return ThoughtRecord(
            thought_id=child_id,
            thought_type=record.thought_type,
            essence=_essence_from_content(record.content),
            content=record.content,
            priority=record.priority,
            lifecycle_status=LifecycleStatus.CREATED,
            created_cycle=ctx.cycle_at_derivation,
            updated_cycle=ctx.cycle_at_derivation,
            source=source.source,
            source_type=source.source_type,
            metadata=metadata,
            created_at=now_iso,
            updated_at=now_iso,
        )

    async def _insert_derived_row(  # noqa: C901 -- one unit with its three outcomes
        self, child: ThoughtRecord
    ) -> SqliteEngravaCore._DerivedRowOutcome:
        """Insert a derived child row conflict-safely (conflict-as-reuse).

        A child whose deterministic identity already exists (a pre-existing row
        or a concurrent/repeat derivation) is reused, not re-inserted — the
        ``UNIQUE`` / primary-key violation is caught and treated as reuse.
        Enrichment of a reused row is handled by the caller against the stored
        row's own content. The conflicting ``INSERT`` statement is aborted by
        SQLite itself (its own changes rolled back, the transaction preserved),
        so the reuse leaves no pending uncommitted mutation behind: the unit
        below (the ``INSERT`` is what raises) still exits normally -- a clean
        ``RELEASE``, never an unwind -- because nothing of this attempt is left
        for the unit to undo. On that reuse exit, a transaction this call
        opened for itself is then rolled back (never committed -- nothing was
        written); a transaction a caller already held when this call started
        is left exactly as it was, mirroring :meth:`delete_thought` and
        :meth:`cleanup_expired`'s own write-free exits.

        **The insert and its journal entry are one failure-atomic unit**, via
        :meth:`_write_readback_savepoint` — see :meth:`update_thought` for what
        that protects against. A failed or cancelled journal append here unwinds
        the insert too, in every transaction context (including inside a
        caller's ``suspend_auto_commit`` window or raw ``BEGIN``), instead of
        leaving it pending for a later, unrelated commit to publish without the
        journal entry that documents it.

        **Vector rows a reused id still owns are removed in the same unit**,
        and only when the row was really inserted (see
        :meth:`_purge_embedding_residue`): a conflict-as-reuse exit leaves the
        reused child's own ``embedding`` and ``embedding_vec`` rows alone.

        **A vetoed insert is a third outcome, not an error.** A ``BEFORE INSERT``
        trigger on ``thought`` that skips the row with ``RAISE(IGNORE)`` leaves the
        insert's cursor at zero changed rows. That is recognised inside the unit, which
        unwinds (whatever the trigger wrote goes with it, also inside a caller's
        transaction); only after the unwind succeeded does it become ``VETOED``, with no
        residue purge, journal entry or commit. When the unwind itself failed, the
        connection is quarantined and the error propagates, so no further child is
        attempted.

        Args:
            child: The derived thought to persist.

        Returns:
            ``INSERTED`` when a new row was inserted, ``REUSED`` when an existing row
            with the same content-addressed identity was reused (conflict-as-reuse),
            ``VETOED`` when a trigger skipped the insert. The caller tallies created and
            reused children from this; a vetoed child is in no tally.

        Raises:
            ConnectionQuarantinedError: When the connection has been quarantined.
            CorruptRecordError: When a damaged stored record is met; it is never
                taken for a veto.

        """
        async with self._write_lock:
            # Sampled before the unit below opens anything -- mirrors
            # delete_thought / cleanup_expired: whether this call is the one
            # that opened the transaction it may need to close on the reuse
            # exit below.
            opened_transaction = not self._db.in_transaction
            inserted = True
            veto: EngravaError | None = None
            try:
                async with self._write_readback_savepoint("insert_derived_row", begin="IMMEDIATE"):
                    try:
                        inserted = await self._execute_thought_insert(child)
                    except aiosqlite.IntegrityError as exc:
                        if not _is_unique_violation(exc):
                            raise
                        inserted = False
                    else:
                        if not inserted:
                            veto = self._vetoed_insert_error(child.thought_id)
                            raise veto
                    if inserted:
                        # Only a row this call really inserted proves its id is
                        # new; a conflict-as-reuse hit keeps the reused child's
                        # own vector rows.
                        await self._purge_embedding_residue(child.thought_id)
                    if inserted and self._journal is not None:
                        await self._journal.append(
                            mutation_type="INSERT_THOUGHT",
                            target_id=child.thought_id,
                            delta={"before": None, "after": child.model_dump(mode="json")},
                        )
            except CorruptRecordError:
                # A damaged record is never a veto, whatever an override of
                # `_vetoed_insert_error` returns: it reaches the caller.
                raise
            except EngravaError as exc:
                # The veto is recognised by identity, and counts as an outcome only once
                # the unit unwound: a quarantined connection means the unwind failed
                # (the veto is then re-raised chained from that failure).
                if exc is not veto or self._connection_quarantined:
                    raise
                inserted = False
            # Conflict-as-reuse and a veto leave `inserted` False: nothing was written.
            await self._commit_if_written(
                wrote_anything=inserted, opened_transaction=opened_transaction
            )
            if veto is not None:
                return self._DerivedRowOutcome.VETOED
            return self._DerivedRowOutcome.INSERTED if inserted else self._DerivedRowOutcome.REUSED

    async def _insert_derived_edge(
        self,
        from_thought_id: str,
        to_thought_id: str,
        cycle: int,
    ) -> None:
        """Attach the single ``DERIVED_FROM`` provenance edge, conflict-safely.

        Records content-level provenance (derived → source). The edge is
        conflict-safe on both its deterministic id and the ``(from, to, type)``
        unique constraint, so a re-run or a concurrent derivation reuses the
        existing edge rather than failing; SQLite itself aborts the conflicting
        ``INSERT`` (rolling back only its own changes), so the reuse leaves no
        pending uncommitted mutation: the unit below (the ``INSERT`` is what
        raises) still exits normally -- a clean ``RELEASE``, never an unwind --
        because nothing of this attempt is left for the unit to undo. On that
        reuse exit, a transaction this call opened for itself is then rolled
        back (never committed -- nothing was written); a transaction a caller
        already held when this call started is left exactly as it was,
        mirroring :meth:`delete_thought` and :meth:`cleanup_expired`'s own
        write-free exits.

        **The insert and its journal entry are one failure-atomic unit**, via
        :meth:`_write_readback_savepoint` — see :meth:`update_thought` for what
        that protects against. A failed or cancelled journal append here unwinds
        the edge insert too, in every transaction context (including inside a
        caller's ``suspend_auto_commit`` window or raw ``BEGIN``): the child's
        row (and any embedding) survives untouched, per-child isolation.

        Args:
            from_thought_id: The derived child id (edge origin).
            to_thought_id: The source thought id (edge target).
            cycle: The cycle to stamp on the edge.

        Raises:
            ConnectionQuarantinedError: When the connection has been quarantined.

        """
        edge = EdgeRecord(
            edge_id=_derived_edge_id(from_thought_id, to_thought_id),
            from_thought_id=from_thought_id,
            to_thought_id=to_thought_id,
            edge_type=EdgeType.DERIVED_FROM,
            weight=1.0,
            created_cycle=cycle,
            source=KnowledgeSource.EXPERIENCE,
        )
        async with self._write_lock:
            # Sampled before the unit below opens anything -- see
            # _insert_derived_row for the same reasoning.
            opened_transaction = not self._db.in_transaction
            inserted = True
            async with self._write_readback_savepoint("insert_derived_edge", begin="IMMEDIATE"):
                try:
                    await self._db.execute(
                        "INSERT INTO edge "
                        "(edge_id, from_thought_id, to_thought_id, edge_type, weight, "
                        " created_cycle, source, decay_multiplier, valid_from, valid_until, "
                        " metadata_json) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            edge.edge_id,
                            edge.from_thought_id,
                            edge.to_thought_id,
                            edge.edge_type.value,
                            edge.weight,
                            edge.created_cycle,
                            edge.source.value,
                            edge.decay_multiplier,
                            edge.valid_from,
                            edge.valid_until,
                            # Derived edges never carry caller metadata, so bind the
                            # empty ``'{}'`` object literal rather than serializing
                            # the in-memory record. This provenance-only path
                            # therefore cannot smuggle unvalidated (e.g. non-finite)
                            # metadata into the column — it bypasses
                            # ``_validate_metadata`` by writing a trivially valid
                            # empty object, matching the fresh-DDL / ALTER
                            # ``DEFAULT '{}'``.
                            "{}",
                        ),
                    )
                except aiosqlite.IntegrityError as exc:
                    if not _is_unique_violation(exc):
                        raise
                    inserted = False
                if inserted and self._journal is not None:
                    await self._journal.append(
                        mutation_type="INSERT_EDGE",
                        target_id=edge.edge_id,
                        delta={"before": None, "after": edge.model_dump(mode="json")},
                    )
            # Conflict-as-reuse leaves `inserted` False: nothing was written.
            await self._commit_if_written(
                wrote_anything=inserted, opened_transaction=opened_transaction
            )

    async def _batch_embed_thoughts(self, inserted: list[ThoughtRecord]) -> None:
        """Embed the collected records of a batch in one provider call.

        Called from :meth:`bulk_store` after the insert loop has completed,
        inside the same transaction, with the records the caller collected: those
        whose returned id was not stored before the batch and not returned earlier
        in it.

        The embed payloads are built with :func:`_build_embed_input` (same as
        the single-item path) and encoded with :func:`_embed_documents_batch`
        (one provider call, role-aware when the provider supports it). A provider
        failure is routed through :meth:`_on_auto_embed_failure` so it is logged
        and either re-raised or converted to :class:`EmbeddingGenerationError`
        under ``require_embedding=True``. A returned vector the store refuses
        because its width differs from the dimension the store declares
        (:class:`VectorDimensionMismatchError` from :meth:`store_embedding`)
        takes the same route, naming the first refused thought; a batch whose
        length differs from the number of texts is an
        :class:`EmbeddingProviderContractError` from the provider call and takes
        it too. Because this runs inside
        ``suspend_auto_commit``, that raise rolls the whole batch back
        **provided this call's own window is the outermost one** — nested
        inside a caller's own ``suspend_auto_commit()`` window, the raise
        does not roll anything back at this level, and the outer window's
        clean exit commits the batch's successful prefix instead.

        Args:
            inserted: The collected records to embed, in input order.

        """
        provider = self._embedding_provider
        if provider is None:
            return  # pragma: no cover
        if not inserted:
            return  # pragma: no cover -- caller already guards on emptiness
        texts = [_build_embed_input(t.essence, t.content) for t in inserted]
        try:
            vectors = await _embed_documents_batch(provider, texts)
        except CorruptRecordError:
            # The provider is user code and may read the store: a damaged record it meets
            # is a store-integrity error, never a provider failure.
            raise
        except Exception as exc:  # noqa: BLE001 -- provider may raise any type; re-raised in handler
            # Attribute the whole-batch failure to the first collected id — a
            # representative, valid lookup key, not a promise that the row
            # is gone. The raise rolls the entire batch back only when this
            # call's own suspend_auto_commit window is outermost; nested in
            # a caller's own window, that window's clean exit can still
            # commit every row named here.
            self._on_auto_embed_failure(inserted[0].thought_id, exc)
        for record, vector in zip(inserted, vectors, strict=True):
            try:
                await self.store_embedding(
                    record.thought_id,
                    vector,
                    model_name=provider.model_name,
                )
            except VectorDimensionMismatchError as exc:
                # A vector the store refuses for its width is a provider fault
                # like a failed call: logged, and raised as is or as
                # EmbeddingGenerationError. The first refused row is the one named.
                self._on_auto_embed_failure(record.thought_id, exc)

    async def backfill_embeddings(
        self,
        *,
        batch_size: int = 64,
        limit: int | None = None,
    ) -> EmbeddingBackfillResult:
        """Embed the thoughts that have no vector, oldest first, in bounded batches.

        When auto-embed fails (a provider outage, a rate limit), an eligible thought
        can be left without a vector, and semantic search misses it.
        ``metrics().embeddings`` counts the eligible thoughts without one; this
        method embeds them. It is idempotent: a thought that has a vector is never embedded
        again, so a second run does not repeat what the first embedded.

        **Which thoughts.** Every thought that owns no ``embedding`` row with
        ``owner_type = 'THOUGHT'``, except a REFLECTION whose ``source_type`` is
        ``DREAMING`` or that has an outgoing
        ``CONSOLIDATED_FROM`` edge). Any other REFLECTION, and a thought created
        with ``auto_embed=False``, are embedded like any other. Candidates are
        read a page at a time, oldest ``created_at`` first, never as a whole
        table; each page scans the thought table, since ``created_at`` has no
        index.

        **How.** The text of each thought is built as auto-embed builds it, each
        batch is embedded through the document-role route, and each vector is
        stored through :meth:`store_embedding`: the model identity lock, the
        width check and the vector index apply to it as to any stored vector.
        Backfill itself takes the write lock only for each thought's
        check-and-store. Immediately before storing, the
        thought is read again, as auto-embed does: one that is missing, is no longer
        eligible, has a vector, or differs in essence or content from the batch's
        read is skipped and stores nothing (the skip adds nothing to ``embedded`` or
        ``failed``). With journaling on, a stored vector journals as
        :meth:`store_embedding` does, which is not at all.

        **A stored model that differs ends the run first.** Before the first
        provider call the model name recorded in ``_metadata`` is compared with
        the provider's; a different name raises
        :class:`~engrava.domain.exceptions.EmbeddingModelMismatchError` with no
        provider call and nothing written. A store with no recorded identity is
        not checked, and the check does not need the provider's ``dimension``,
        which a lazy provider cannot answer before its first embedding.

        **Outcomes are per item: a failed provider call or store call is
        recorded, and the run goes on.** A provider failure
        fails every thought of its batch, and the run continues with the next
        batch. A store refusal (a vector of the wrong width, a stored
        dimension or document-prefix fingerprint that differs) fails that
        thought only; the batch's other vectors are stored. A failed thought is
        not tried again by the same run. Outside a caller's transaction each
        stored vector is committed on its own, so an exception or a
        cancellation ends the run with what it had stored kept; inside a
        ``suspend_auto_commit()`` window, that window's exit decides. A closed
        connection, a quarantined connection the store call meets, a damaged
        record, and an error outside those two calls (the provider's
        ``model_name``, for one) end the run with
        their own error instead of being reported thought by thought.

        Args:
            batch_size: How many thoughts go to the provider in one call; at
                least 1.
            limit: The most thoughts the run tries, embedded or failed or
                skipped, or ``None`` to try every candidate. ``0`` tries none.

        Returns:
            An :class:`~engrava.domain.models.embedding.EmbeddingBackfillResult`
            with the IDs embedded, the IDs that failed with their error type,
            and how many eligible thoughts still have no vector.

        Raises:
            ConfigError: If ``batch_size`` is not an integer of at least 1,
                ``limit`` is neither ``None`` nor a non-negative integer (the
                error is a :class:`ValueError`, so ``except ValueError`` catches
                it), or the store has no embedding provider.
            EmbeddingModelMismatchError: When the model name stored in
                ``_metadata`` is not the provider's; raised before the first
                provider call.
            ConnectionQuarantinedError: When the connection is quarantined; one that
                the embedding call itself raises fails its batch instead.
            CorruptRecordError: When a provider, or a ``store_embedding`` override, reads a
                damaged stored record. It propagates; it is never counted in ``failed``.

        Examples:
            >>> result = await store.backfill_embeddings(limit=500)  # doctest: +SKIP
            >>> result.remaining  # doctest: +SKIP
            0

        """
        # Write-lock classification: backfill calls the provider before taking
        # _write_lock itself; each thought's re-read and store runs under it.
        batch_size = require_positive_int(batch_size, "batch_size")
        max_attempts = None if limit is None else require_nonneg_int(limit, "limit")
        provider = self._embedding_provider
        if provider is None:
            msg = "no embedding provider is configured"
            raise ConfigError(msg)
        self._ensure_connection_usable()
        await self._refuse_a_stored_model_that_differs(provider)

        embedded: list[str] = []
        failed: dict[str, str] = {}
        attempted = 0
        last: BackfillCandidate | None = None
        while max_attempts is None or attempted < max_attempts:
            page_size = (
                batch_size if max_attempts is None else min(batch_size, max_attempts - attempted)
            )
            page = await read_backfill_page(self._db, after=last, size=page_size)
            if not page:
                break
            last = page[-1]
            attempted += len(page)
            await self._backfill_batch(provider, page, embedded, failed)
        return EmbeddingBackfillResult(
            embedded=embedded,
            failed=failed,
            remaining=await count_missing(self._db),
        )

    async def _refuse_a_stored_model_that_differs(
        self, provider: EmbeddingProviderProtocol
    ) -> None:
        """Raise when the model name recorded in ``_metadata`` is not the provider's.

        Compares the name only. Unlike :meth:`verify_embedding_model` this
        writes nothing when no identity is stored, and it does not require the
        provider to know its ``dimension`` (a lazy provider does not before its
        first embedding): the dimension and the document-prefix fingerprint stay
        checked per vector by :meth:`store_embedding`.

        Args:
            provider: The store's embedding provider.

        Raises:
            EmbeddingModelMismatchError: When a model name is stored and
                differs from ``provider.model_name``.

        """
        stored_model, stored_dimension = await read_stored_identity(self._db)
        if stored_model is None:
            return
        configured_model = provider.model_name
        if stored_model != configured_model:
            raise EmbeddingModelMismatchError(
                stored_model=stored_model,
                configured_model=configured_model,
                stored_dimension=0 if stored_dimension is None else stored_dimension,
                configured_dimension=_provider_dimension_if_declared(provider),
            )

    async def _backfill_batch(
        self,
        provider: EmbeddingProviderProtocol,
        page: list[BackfillCandidate],
        embedded: list[str],
        failed: dict[str, str],
    ) -> None:
        """Embed one page of backfill candidates and store each vector on its own.

        Args:
            provider: The store's embedding provider.
            page: The candidates to embed, in order.
            embedded: Collects the IDs of the vectors stored.
            failed: Collects each failed ID with the name of its error's class.

        """
        texts = [_build_embed_input(c.essence, c.content) for c in page]
        try:
            vectors = await _embed_documents_batch(provider, texts)
        except CorruptRecordError:
            # The provider is user code and may read the store: a damaged record it meets
            # is a store-integrity error, not a failure to count against these thoughts.
            raise
        except Exception as exc:  # noqa: BLE001 -- provider may raise any type; recorded per thought
            error_type = _exception_type_name(exc)
            logger.warning(
                "Embedding backfill: the provider failed for a batch of %d thoughts: %s",
                len(page),
                error_type,
            )
            failed.update(dict.fromkeys((c.thought_id for c in page), error_type))
            return
        model_name = provider.model_name
        for candidate, vector in zip(page, vectors, strict=True):
            async with self._write_lock:
                current = await read_if_still_missing(self._db, candidate.thought_id)
                if current != (candidate.essence, candidate.content):
                    logger.debug(
                        "Skipping backfill of %s: its text changed since it was read, or it no "
                        "longer qualifies for backfill.",
                        candidate.thought_id,
                    )
                    continue
                try:
                    await self.store_embedding(candidate.thought_id, vector, model_name=model_name)
                except (ConnectionQuarantinedError, CorruptRecordError):
                    # A damaged record is not a refusal of this vector (a subclass of the
                    # store may read the store in its own ``store_embedding``).
                    raise
                except Exception as exc:  # noqa: BLE001 -- the store may refuse in several ways; recorded per thought
                    error_type = _exception_type_name(exc)
                    logger.warning(
                        "Embedding backfill: the store refused the vector of thought %s: %s",
                        candidate.thought_id,
                        error_type,
                    )
                    failed[candidate.thought_id] = error_type
                    continue
            embedded.append(candidate.thought_id)

    async def remember(
        self,
        text: str,
        *,
        thought_type: ThoughtType = ThoughtType.OBSERVATION,
        priority: Priority = Priority.P2,
        lifecycle_status: LifecycleStatus = LifecycleStatus.ACTIVE,
        source: str = "agent",
        metadata: dict[str, MetadataValue] | None = None,
        deduplicate: bool = False,
    ) -> ThoughtRecord:
        """Store a string as a thought with one call.

        Ergonomic shorthand over :meth:`create_thought` for the common case
        of persisting a bare string. A :class:`ThoughtRecord` is built with a
        fresh UUID, ``content=text`` and ``essence=text[:200]`` (a preview of
        the text), then handed to ``create_thought``.
        Unless told otherwise the thought is an ``ACTIVE`` ``OBSERVATION`` at
        priority ``P2`` with source ``"agent"``: the type that default
        dreaming promotes and clusters, so a thought stored this way takes
        part in consolidation.

        The thought is created at the store's default cognitive cycle
        (``created_cycle == updated_cycle == 0``); callers that track cognitive
        cycles should build a :class:`ThoughtRecord` explicitly and call
        ``create_thought`` so the cycle is recorded.

        Args:
            text: The content to remember. Becomes the thought's ``content``;
                its opening (capped at 200 characters) becomes the ``essence``.
            thought_type: The thought's type. Default ``OBSERVATION``. A
                string equal to a :class:`ThoughtType` value is accepted.
            priority: The thought's priority. Default ``P2``. A string equal
                to a :class:`Priority` value is accepted.
            lifecycle_status: The thought's lifecycle status. Default
                ``ACTIVE``. A string equal to a :class:`LifecycleStatus` value
                is accepted.
            source: Free-text label for where the thought came from. Default
                ``"agent"``. Must not be empty.
            metadata: Optional structured attributes (e.g. ``speaker``,
                ``lang``, ``session_id``). Defaults to an empty mapping.
            deduplicate: When ``True`` and a thought with byte-identical
                ``content`` already exists, a confirmation is recorded in its
                ``confirmation_count`` and the existing record is returned instead of
                inserting a duplicate (forwarded to
                ``create_thought(deduplicate=True)``). The stored row is not
                changed otherwise: the type, priority, status, source and
                metadata of the second call are ignored. Default ``False``
                inserts a new row on every call.

        Returns:
            The persisted thought record (or the existing record with a
            confirmation recorded when deduplication hits).

        Raises:
            pydantic.ValidationError: If ``thought_type``, ``priority``,
                ``lifecycle_status`` or ``source`` is not accepted by
                :class:`ThoughtRecord`. Nothing is written.

        """
        thought = ThoughtRecord(
            thought_id=str(_uuid.uuid4()),
            thought_type=thought_type,
            essence=text[:200],
            content=text,
            priority=priority,
            lifecycle_status=lifecycle_status,
            source=source,
            metadata=metadata or {},
        )
        return await self.create_thought(thought, deduplicate=deduplicate)

    async def recall(
        self,
        query: str,
        *,
        top_k: int = 10,
        current_cycle: int | None = None,
        recency_now: str | None = None,
        recency_now_half_life: int | None = None,
        thought_type: str | None = None,
        lifecycle_status: str | None = None,
        priority: str | None = None,
        filters: MetadataFilter | None = None,
        visibility: VisibilityQueryFilter | None = None,
        valid_time: ValidTime | None = None,
        thought_visibility: ThoughtVisibility | str | None = None,
        exclude_thought_visibility: ThoughtVisibility | str | None = None,
        collapse_key: str | Sequence[str] | None = None,
        collapse_max_per_unit: int | None = None,
        include_archived: bool = False,
    ) -> HybridSearchResult:
        """Retrieve thoughts relevant to a query with one call.

        Ergonomic shorthand over :meth:`search_hybrid` for the common
        retrieval case: the query text is passed straight through with the
        given ``top_k`` and recency reference.

        When ``current_cycle`` is ``None`` the recency signal is inactive
        (see ``search_hybrid``) — **unless** a ``cycle_provider`` is configured
        on the store, in which case ``search_hybrid`` pulls the cycle from it. A
        store that holds more than ``_RECENCY_NUDGE_THRESHOLD`` thoughts and
        recalls without a cycle *and without a provider* emits a single
        DEBUG-level breadcrumb on the module logger — once per store instance —
        pointing out that passing ``current_cycle`` would let recent thoughts
        rank higher. It is never a warning, never repeats, and is suppressed when
        a provider is configured (recency is already active through it).

        Args:
            query: Natural-language text to search for.
            top_k: Maximum number of results to return. An ``int`` that is
                ``>= 0`` (not a ``bool``); ``0`` returns an empty result.
            current_cycle: Current cognitive cycle for **cognitive-cycle**
                recency. When provided, the recency signal is blended into
                ranking; when ``None`` (and no ``recency_now``), cycle recency is
                skipped — unless a ``cycle_provider`` is configured, which then
                supplies the cycle. Mutually exclusive with ``recency_now``:
                passing an **explicit** ``current_cycle`` together with
                ``recency_now`` ⇒ :class:`RecencyModeConflictError`.
            recency_now: Optional caller-supplied "now" instant (ISO-8601)
                selecting **transaction-time** recency (age by ``updated_at`` /
                ``created_at`` in wall-clock seconds); delegated to
                :meth:`search_hybrid`. Takes precedence over a passive
                ``cycle_provider`` (when supplied with no explicit
                ``current_cycle``, the provider is not consulted). Because
                ``recall`` carries no per-call recency weight, this axis only
                affects ranking when the store's ``default_recency_weight`` is
                ``> 0`` (exactly like the cycle case). The store reads no host
                clock to rank by recency -- omitting it leaves the axis off. The
                call's expiry filters judge ``expires_at`` at this instant too:
                a thought counts as expired when its ``expires_at`` is at or
                before it, whatever the recency weight; without ``recency_now``
                they compare with one host-clock instant read when the call begins.
            recency_now_half_life: Optional per-call transaction-time half-life
                override, **in seconds** (default
                ``SearchConfig.recency_now_half_life_seconds`` = 604800);
                consulted only with ``recency_now``. Delegated to
                :meth:`search_hybrid`.
            thought_type: Optional exact-equality filter on ``thought_type``;
                delegated to :meth:`search_hybrid`. ``None`` leaves the
                candidate set unchanged.
            lifecycle_status: Optional exact-equality filter on
                ``lifecycle_status``; delegated to :meth:`search_hybrid`.
                ``"ARCHIVED"`` requires ``include_archived=True``.
            priority: Optional exact-equality filter on ``priority``;
                delegated to :meth:`search_hybrid`.
            filters: Optional :class:`~engrava.domain.models.filters.MetadataFilter`
                — an ``AND`` of typed field predicates over ``metadata``;
                delegated to :meth:`search_hybrid`. ``None`` (or an empty
                filter) leaves the candidate set unchanged.
            visibility: Optional
                :class:`~engrava.domain.models.filters.VisibilityQueryFilter`
                for the "public-or-mine" pattern; delegated to
                :meth:`search_hybrid`. **This is a query filter, not access
                control** — it performs no authentication, authorization,
                ownership validation, or write enforcement; the caller can
                forge ``owner``; it is bypassable by passing
                ``visibility=None``, by using another API, or by issuing raw
                SQL; it must not be used to protect tenant data.
            valid_time: Optional :class:`~engrava.domain.models.filters.ValidTime`
                valid-time predicate (``ValidTime.at``, ``.within`` or
                ``.between``) over the thought's own ``valid_from`` /
                ``valid_until``; delegated to :meth:`search_hybrid`. ``None``
                leaves the candidate set unchanged.
            thought_visibility: Optional filter on the thought's own
                ``visibility`` column, a ``ThoughtVisibility`` or its string
                value; delegated to :meth:`search_hybrid`. Not the metadata
                ``visibility`` filter above. ``None`` leaves the candidate set
                unchanged.
            exclude_thought_visibility: Optional exclusion on the ``visibility``
                column, with the same type and semantics; delegated to
                :meth:`search_hybrid`.
            collapse_key: Optional de-fragmentation unit key (a single
                metadata path or an ordered sequence forming a composite key);
                delegated to :meth:`search_hybrid`. When set, only the single
                best-ranked row per caller-defined unit reaches the result and
                the freed slots are backfilled by deeper distinct units. This
                is a **presentation / de-dup convenience, not a filter and not
                isolation** — it does not change which rows are *eligible*, and
                the collapse step itself mutates no score (it only drops
                lower-ranked same-unit members). Note that *setting*
                ``collapse_key`` also widens the internal candidate pool, which
                — because the keyword arm is min-max normalized over the
                candidate set — can rescale normalized fusion scores and shift
                order among units; only ``collapse_key=None`` is byte-identical
                to the unfiltered path. It is only as meaningful as the unit
                metadata the application writes.
            collapse_max_per_unit: Optional intra-unit retention depth for
                ``collapse_key``; delegated to :meth:`search_hybrid`. ``None``
                (the default) keeps one best row per unit; an integer ``>= 1``
                keeps up to that many of a unit's highest-ranked rows and lets
                the freed slots backfill deeper distinct units. Only takes
                effect together with ``collapse_key``; a value ``< 1`` is
                rejected.
            include_archived: When ``False`` (the default) archived thoughts are
                excluded from every retrieval path; delegated to
                :meth:`search_hybrid`. When ``True`` archived rows are re-admitted
                for this call (the "recall something I forgot" escape hatch)
                without restoring them.

        Returns:
            A ``HybridSearchResult`` with the ranked matches and the set of
            backends that contributed.

        Raises:
            TypeError: If ``top_k`` is a ``bool`` or not an ``int``.
            ValueError: If ``top_k`` is negative or above 9223372036854775807
                (SQLite's largest integer), or ``thought_visibility`` /
                ``exclude_thought_visibility`` is a string that is not a
                ``ThoughtVisibility`` value.
            RecencyModeConflictError: If both an **explicit** ``current_cycle``
                and ``recency_now`` are supplied.
            InvalidRecencyArgumentError: If ``recency_now`` is not a valid
                ISO-8601 timestamp, or ``recency_now_half_life`` is not ``> 0``
                while ``recency_now`` is given (without ``recency_now`` the
                half-life is ignored).

        """
        return await self._retrieval.recall(
            query=query,
            top_k=top_k,
            current_cycle=current_cycle,
            recency_now=recency_now,
            recency_now_half_life=recency_now_half_life,
            thought_type=thought_type,
            lifecycle_status=lifecycle_status,
            priority=priority,
            filters=filters,
            visibility=visibility,
            valid_time=valid_time,
            thought_visibility=thought_visibility,
            exclude_thought_visibility=exclude_thought_visibility,
            collapse_key=collapse_key,
            collapse_max_per_unit=collapse_max_per_unit,
            include_archived=include_archived,
        )

    async def cleanup_expired(
        self,
        now: str | None = None,
        *,
        exclude_id: str | None = None,
    ) -> CleanupResult:
        """Remove or archive thoughts whose ``expires_at`` is in the past.

        The strategy used (``archive`` or ``delete``) is determined by
        the store's ``ttl_strategy`` setting.

        * **archive**: Sets ``lifecycle_status`` to ``ARCHIVED`` and clears
          ``expires_at`` so the thought is no longer subject to TTL. It also
          clears the hygiene-archival markers (``archived_at_cycle`` /
          ``archived_at``) — a TTL archival is *not* a hygiene archival, so the
          markers (which mean "archived by hygiene at this cycle/instant" and back
          the GC restore windows) must be ``NULL``. This keeps TTL-archived rows
          out of hygiene GC and prevents a stale marker from an earlier hygiene
          episode (left behind by a low-level un-archive) from making a
          later TTL re-archival GC-eligible on the earlier, already-elapsed
          restore windows. A row that is **already** ``ARCHIVED`` is the
          exception: only its ``expires_at`` is cleared, and it keeps
          ``archived_at_cycle`` and ``archived_at``, so a hygiene-archived row
          that is given an expiry stays collectable by hygiene garbage
          collection. The library has no call that reclaims TTL-archived rows
          (their ``NULL`` markers keep them out of hygiene garbage collection);
          the CLI ``gc`` command is the bulk reclaim. This write also bumps
          ``revision`` (while the result fits a signed 64-bit integer) -- unconditionally,
          not enforced against a caller's read — for the same reason
          :meth:`_hygiene_archive` does: the lifecycle just changed underneath
          any caller-held token, so that token must not survive it.
        * **delete**: Physically deletes the expired thought rows (cascading
          to edges, embeddings, and actions via ON DELETE CASCADE). Each delete
          also retires the unprotected ``ACTIVE`` REFLECTIONs the thought fed,
          as :meth:`delete_thought` does. A trigger that refuses such a
          retirement vetoes that thought's delete, which this batch counts in
          ``expired_count`` all the same, as it counts any vetoed delete.

        **A pinned row is never expired.** A past-TTL thought with
        ``pinned = True`` is skipped by both strategies — neither archived nor
        deleted — and counted in the returned ``pinned_kept_count`` instead of
        ``expired_count``. ``pinned`` is the row's own durable keep-intent
        marker; a store-wide default TTL (``ttl.default_ttl_seconds``) must not
        override it. This holds whether this method is reached directly,
        through the auto-cleanup cadence (:meth:`_maybe_auto_cleanup`), or
        through the CLI's ``gc --expired``. **A protected priority (Memory
        Hygiene's ``protected_priorities``, default ``P1``) is *not* exempt
        here** — that protection is a Memory Hygiene concept, and a TTL is the
        row's own explicit lifetime; only ``pinned`` is a TTL exemption.

        Mutations are recorded in the journal when journaling is enabled.

        **Batches.** When the call opens its own transaction (none is open on
        the connection and it is not inside a :meth:`suspend_auto_commit`
        window), it works in batches of at most 500 candidates, read in
        ``thought_id`` order. Each batch is one failure-atomic unit, committed
        before the next, and the write lock is released between batches, so
        another writer can land between them. A call made while its task
        already holds the write lock (the cadence cleanup a matched
        ``upsert_by_hash`` runs) still commits batch by batch, but keeps the
        lock until it returns. A batch that fails unwinds itself and its error
        propagates; the batches committed before it stay committed. Inside a
        caller's transaction or window the call is one unit over every
        candidate, and the caller owns the commit. ``now`` is fixed once for
        the whole call, and the result sums every batch.

        Args:
            now: Optional ISO-8601 timestamp to use as "current time", in any
                form the timestamp validator accepts; a value without an offset
                is read as UTC. It is compared in the canonical UTC form, so a
                row is taken exactly when its ``expires_at`` instant is at or
                before this one. Defaults to ``datetime.now(UTC).isoformat()``
                when omitted. Useful for deterministic testing.
            exclude_id: Optional thought ID to skip during cleanup.
                Used by auto-cleanup to protect a just-written thought.

        Returns:
            A ``CleanupResult`` with the count of processed thoughts, the
            strategy that was applied, the canonical UTC form of the instant
            it cleaned up to, the number of pinned rows left untouched, and
            how many expired rows were actually archived or deleted
            (``applied_count``) and how many a trigger or a refused REFLECTION
            retirement left as they were (``vetoed_count``).

        Raises:
            ValueError: If ``now`` is not a valid ISO-8601 timestamp, or has no
                UTC form within the supported ``datetime`` range. Nothing is
                read or written in that case.
            CorruptRecordError: If an expired thought it would archive or delete is damaged. The
                batch that met it is refused before its first write; batches committed before it
                stay (inside a caller's transaction or window the whole call is one batch). The
                cadence auto-cleanup that rides on ``create_thought()`` or ``update_thought()``
                logs a WARNING instead.

        """
        return await self._lifecycle.cleanup_expired(
            now=now,
            exclude_id=exclude_id,
        )

    async def _maybe_auto_cleanup(self, *, exclude_id: str | None = None) -> None:
        """Run auto-cleanup of expired thoughts if cadence threshold is met.

        Args:
            exclude_id: Optional thought ID to exclude from cleanup.
                Prevents archiving/deleting a thought that was just
                created or updated in the current operation.

        """
        if self._ttl_check_every_n < 1:
            return
        self._operation_count += 1
        if self._operation_count >= self._ttl_check_every_n:
            self._operation_count = 0
            try:
                await self.cleanup_expired(exclude_id=exclude_id)
            except CorruptRecordError as error:
                # The call this rides on has already succeeded, so the cleanup
                # unit that met a damaged record (it wrote nothing) is reported
                # instead of raised. The message is the error's fixed text; no
                # ``exc_info``, so no traceback carries the original failure.
                logger.warning("auto-cleanup of expired thoughts skipped: %s", str(error))

    async def get_thought(self, thought_id: str) -> ThoughtRecord | None:
        """Retrieve a thought by its ID, or None if not found.

        Args:
            thought_id: UUID of the thought.

        Returns:
            The thought record, or None if not found.

        Raises:
            ConnectionQuarantinedError: When the connection has been quarantined.
            CorruptRecordError: If the stored ``metadata_json`` or ``provenance`` cannot become the
                record (for example a damaged file). The error names the thought and the column,
                never the stored text; no access is staged for it.

        """
        self._ensure_connection_usable()
        row = await self._get_thought_row(thought_id)
        if row is None:
            return None
        # Hydrate first: a record that cannot be read stages no access.
        thought = self._row_to_thought(row)
        self._buffer_accesses([thought_id])
        return await self._hooks.on_retrieve(thought)

    async def get_thoughts(self, thought_ids: Sequence[str]) -> list[ThoughtRecord | None]:
        """Retrieve many thoughts by their IDs in one call, keeping the input's order.

        The batch form of :meth:`get_thought`, for turning the ids a search
        returns into records. The result has the input's length and order: the
        position of an id that has no row holds ``None``, and an id given twice
        is returned twice, each occurrence hydrated on its own before its hook
        runs. Pair it with the
        ids by position, not by ``thought_id``, because ``on_retrieve`` may
        return a record under another id.

        Like :meth:`get_thought` it applies no filter: expired, archived,
        private and other-scope rows come back. Use :meth:`list_thoughts` for a
        filtered listing. It buffers accesses (unless access tracking is off or
        suppressed), runs the ``on_retrieve`` hook, builds each record through
        ``_row_to_thought``, and refuses a damaged record with
        :class:`~engrava.domain.exceptions.CorruptRecordError`.

        It works in phases, which is where it differs from a loop of
        :meth:`get_thought` calls:

        1. **Read.** The distinct ids are read in chunks, one ``SELECT`` per
           chunk of at most 999 ids. No snapshot is shared across chunks.
        2. **Map.** Every found position goes through ``_row_to_thought``, in
           input order.
        3. **Stage.** One call hands every found occurrence, duplicates
           included, to the access buffer, so the whole batch carries one access
           timestamp.
        4. **Hooks.** ``on_retrieve`` runs once per found position, in input
           order, one at a time. The position holds the hook's return value.

        So, compared with the loop:

        * a record reflects its chunk's read: a write that lands after that
          read (by a hook, by another task, or between chunks) is not seen;
        * a failure while reading or mapping (a damaged record, an exception
          from an overriding ``_row_to_thought``) is raised before anything is
          staged and before any hook runs;
        * every found occurrence is submitted to the access buffer before the
          first hook runs, so a hook that raises leaves them all submitted. The
          buffer is the existing bounded, best-effort one (at most 10,000
          distinct ids, oldest evicted first, with a warning): a batch with more
          distinct ids than it holds, or other buffer activity, can evict some
          of them before a hook runs or a flush happens;
        * a mapper or hook whose output depends on what earlier hooks did, or on
          the time, sees a different order;
        * a ``thought_ids`` element that is not a ``str`` is refused, where
          :meth:`get_thought` binds any value.

        When the rows do not change during the call, ``_row_to_thought`` and the
        hooks are pure functions of their arguments (no side effects, and no
        reads of anything the phases change, the access buffer included), and
        every phase completes without an exception, the records and the hook
        call sequence equal those of the loop, and so do the per-id access
        counts while the buffer evicts nothing.

        Args:
            thought_ids: The ids to read, in the order the result should have.
                A ``str`` or ``bytes`` value is refused, as it would read as a
                sequence of characters.

        Returns:
            One entry per input id, in input order: the record, or ``None``
            where the thought is not found.

        Raises:
            ConnectionQuarantinedError: When the connection has been
                quarantined, also for an empty ``thought_ids``.
            TypeError: If ``thought_ids`` is a ``str`` or ``bytes``, or an
                element is not a ``str``. The message names the first offending
                position. Nothing is read.
            CorruptRecordError: If a stored ``metadata_json`` or ``provenance``
                cannot become the record (for example a damaged file). The error names the
                first damaged thought in input order and the column, never the
                stored text; no access is staged and no hook runs.

        """
        self._ensure_connection_usable()
        if isinstance(thought_ids, str | bytes):
            msg = (
                f"thought_ids must be a sequence of str, not a single {type(thought_ids).__name__}"
            )
            raise TypeError(msg)
        ids = list(thought_ids)
        for position, thought_id in enumerate(ids):
            if not isinstance(thought_id, str):
                msg = f"thought_ids[{position}] must be a str, got {type(thought_id).__name__}"
                raise TypeError(msg)
        if not ids:
            return []
        distinct = list(dict.fromkeys(ids))
        columns = await self._candidate_select_list()
        rows: dict[str, aiosqlite.Row] = {}
        for start in range(0, len(distinct), _SQLITE_MAX_VARS):
            chunk = distinct[start : start + _SQLITE_MAX_VARS]
            placeholders = ", ".join("?" for _ in chunk)
            for row in await self._fetch_thought_rows(
                f"SELECT {columns} FROM thought WHERE thought_id IN ({placeholders})",  # noqa: S608 -- columns come from the schema; the ids are bound
                chunk,
            ):
                rows[str(row["thought_id"])] = row
        # Map every found position in input order before anything is staged: a
        # record that cannot be read stages no access and runs no hook.
        mapped: list[ThoughtRecord | None] = []
        for thought_id in ids:
            found = rows.get(thought_id)
            mapped.append(None if found is None else self._row_to_thought(found))
        self._buffer_accesses(
            [
                thought_id
                for thought_id, record in zip(ids, mapped, strict=True)
                if record is not None
            ]
        )
        return [
            None if record is None else await self._hooks.on_retrieve(record) for record in mapped
        ]

    async def get_thought_versioned(self, thought_id: str) -> Versioned[ThoughtRecord] | None:
        """Retrieve a thought together with a token for the version read.

        The caller-held half of optimistic concurrency: keep the token, and pass
        it back as ``expected_revision`` to a later write on this thought. The
        write is then refused with :class:`~engrava.domain.exceptions.StaleDataError`
        if the thought's ``revision`` moved in between (a confirmation or a
        recorded access does not move it), instead of only guarding the window
        inside one call.

        Behaves like :meth:`get_thought` in every other respect: it buffers an
        access (unless access tracking is off or suppressed), and runs the
        ``on_retrieve`` hook, so the record is the one ``get_thought`` returns.
        The token describes the stored row, not the hook's result: a hook that
        returns an enriched record, even one with another id, does not change
        it. The row, the restore epoch and the token's revision are read in
        one statement, so they come from one snapshot.

        Args:
            thought_id: UUID of the thought.

        Returns:
            The record and its token, or ``None`` if the thought is not found.

        Raises:
            MalformedRestoreEpochError: If the thought exists and the stored
                restore epoch is not a non-negative integer.
            ConnectionQuarantinedError: When the connection has been quarantined.
            CorruptRecordError: As :meth:`get_thought`.

        """
        self._ensure_connection_usable()
        read = await self._get_thought_row_versioned(thought_id)
        if read is None:
            return None
        # Hydrate first: a record that cannot be read stages no access.
        thought = self._row_to_thought(read.row)
        self._buffer_accesses([thought_id])
        record = await self._hooks.on_retrieve(thought)
        token = encode_revision_token(
            epoch=read.epoch,
            entity="thought",
            entity_id=read.row["thought_id"],
            revision=int(read.row["revision"]),
        )
        return Versioned(record=record, token=token)

    async def _read_revision_token(
        self, entity: Literal["thought", "edge", "action"], entity_id: str
    ) -> RevisionToken | None:
        """Build the token a versioned getter would build, without reading the record.

        The private read behind the outcome row of a MindQL mutation. It reads the
        stored ``revision`` and the restore epoch in one statement and builds the same
        token :meth:`get_thought_versioned`, :meth:`get_edge_versioned` and
        :meth:`get_action_versioned` build. Unlike them it hydrates no record, runs no
        retrieval hook and buffers no access.

        Args:
            entity: ``"thought"``, ``"edge"`` or ``"action"``; the table, and the
                prefix of its id column.
            entity_id: The id of the row.

        Returns:
            The token, or ``None`` if there is no such row.

        Raises:
            MalformedRestoreEpochError: If the row exists and the stored restore epoch
                is not a non-negative integer.

        """
        cursor = await self._db.execute(
            f"SELECT revision, "  # noqa: S608 -- entity is one of three literals; every value is bound
            "EXISTS(SELECT 1 FROM _metadata WHERE key = ?) AS _epoch_present, "
            "(SELECT value FROM _metadata WHERE key = ?) AS _epoch_raw "
            f"FROM {entity} WHERE {entity}_id = ?",
            (RESTORE_EPOCH_METADATA_KEY, RESTORE_EPOCH_METADATA_KEY, entity_id),
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        epoch = interpret_restore_epoch(present=bool(row["_epoch_present"]), raw=row["_epoch_raw"])
        return encode_revision_token(
            epoch=epoch, entity=entity, entity_id=entity_id, revision=int(row["revision"])
        )

    @staticmethod
    def _refuse_unknown_fields(
        record: ThoughtRecord | EdgeRecord, changes: Mapping[str, object]
    ) -> None:
        """Refuse an update whose arguments name a field the stored record does not have.

        The accepted names are the fields of the record's own type, the one the
        store just read, so a store subclass whose ``_row_to_thought`` returns a
        record subclass keeps the extra fields of that subclass. Names only are
        read and reported, never values. An input alias is not a field name and
        is refused too.

        Args:
            record: The record the update starts from.
            changes: The keyword arguments the update call received.

        Raises:
            ValueError: If ``changes`` names anything that is not a field of
                ``type(record)``. The message carries the record type and every
                unknown name, sorted.

        """
        known = type(record).model_fields
        unknown = sorted(name for name in changes if name not in known)
        if unknown:
            label = "field" if len(unknown) == 1 else "fields"
            names = ", ".join(repr(name) for name in unknown)
            msg = f"{type(record).__name__} has no {label} named {names}"
            raise ValueError(msg)

    async def update_thought(
        self,
        thought_id: str,
        *,
        expected_revision: RevisionToken | None = None,
        **changes: object,
    ) -> ThoughtRecord:
        """Update a thought's fields in place.

        Writes **only the columns this edit owns** — the fields ``changes``
        gives a new value to, plus the ``updated_at`` stamp ``evolve`` always
        refreshes. Columns the caller did not touch keep whatever is in
        storage, so an access recorded by :meth:`record_access` or a
        confirmation counted since the row was read is not rolled back.

        The record returned is read back from storage after the write, so it is
        the row that exists rather than the one the call intended to write; the
        journal ``after`` image is the same read-back.

        **What the version guard does and does not catch.** The write carries a
        guard on ``revision`` as read at the start of the call, and the engine
        itself increments ``revision`` by one on every guarded write to this
        row while the result fits a signed 64-bit integer — atomically, in the same ``UPDATE``
        that checks it — so no caller
        action is needed to arm it. Without ``expected_revision``,
        ``StaleDataError`` therefore means the guarded ``UPDATE`` matched no
        row, which happens when **any** other guarded write landed on this row
        since it was read here **or the row was deleted**; it does not
        distinguish the two, and the guard covers this one call's
        read-to-write window only. With ``expected_revision`` there is a second,
        earlier cause, described under the token paragraph below: the token is
        compared with the row right after it is read, before any ``UPDATE`` is
        attempted, so the error is raised for a stale token even when the row
        is unchanged and only the restore epoch moved.

        **The read, the validation, and the write are one critical section
        with respect to every other task on this instance:** the whole span
        from the initial read to the commit runs
        under :attr:`_write_lock`, a task-reentrant lock, so a second task
        calling any guarded write path on this store blocks until this call's
        own write has committed — it cannot land *between* this call's
        read and its write. Concretely: a competing edit to the **same** field
        cannot be silently discarded by an interleaved write racing this
        one (each such call runs to completion before the next one's own
        read), another task's write cannot land between this call's read and
        its write and make it fail with ``StaleDataError``, and a
        ``lifecycle_status`` transition is validated against a row that no
        concurrent call on this instance can move out from under it mid-check.
        This governs concurrent calls **on this store instance** only — a
        second store on the same database file, or a caller mutating the row
        through a raw connection this store does not mediate, is outside what
        any in-process lock can reach (see the concurrency documentation).

        **The write, its confirming read-back, and its journal entry are one
        failure-atomic unit.** All three run inside
        :meth:`_write_readback_savepoint`: if the read-back raises — the row
        vanished, or the mapper rejects a stored value — or the journal
        append itself fails or is cancelled, this call's own ``UPDATE`` is
        unwound before the exception propagates, so it can never be
        published by a later, unrelated commit on this connection without
        the journal entry that documents it. A caller-owned transaction (a
        :meth:`suspend_auto_commit` window already in progress) is
        unaffected: only this call's write is undone, not the caller's
        earlier ones.

        **Engine-owned fields are refused.** ``confirmation_count``,
        ``access_count``, ``last_accessed_at`` and ``action_outcome_score`` are
        maintained by the engine, so a ``changes`` that names any of them raises
        :class:`~engrava.domain.exceptions.EngineOwnedFieldError`, whatever the
        value. The refusal is about the call's arguments, so it is raised
        before anything else: before the connection check, the write lock, the
        row read and every other validation, with nothing read, written or
        journaled. Use :meth:`confirm_thought` to record a confirmation.
        ``updated_at`` stays caller-settable.

        **A name the record does not have is refused.** ``changes`` may name
        only fields of the record this call read (the fields of its own type,
        so a store subclass whose ``_row_to_thought`` returns a record subclass
        keeps that subclass's extra fields). Anything else, a misspelled
        ``prioritty`` for example, raises :class:`ValueError` naming the record
        type and every unknown name, sorted, never a value. An input alias is
        not a field name and is refused too. The check runs as soon as the
        record is built, before it is evolved or validated, so nothing is
        written or journaled and no transaction is opened. A call that
        replaces every damaged column reaches the check, and an unknown name
        refuses that repair.

        **A token held across calls (opt-in).** ``expected_revision`` takes the
        token a :meth:`get_thought_versioned` read returned. The update is then
        refused with :class:`~engrava.domain.exceptions.StaleDataError` if the
        thought's ``revision`` moved since that read, or if ``engrava restore``
        completed on the database since then, whatever the call itself would have
        done. The
        order of refusals is fixed: the engine-owned fields, then a token that
        cannot belong to this call
        (:class:`~engrava.domain.exceptions.InvalidRevisionTokenError`), then
        an absent thought, then a stale token (the token's revision or restore
        epoch is not the current one, compared right after the row is read and
        before any ``UPDATE`` is attempted), and only then everything the
        update validates against the stored row (first the field names, then
        the ``created_at`` guard, the lifecycle transition, the field and
        metadata checks). A stale token is therefore reported even for an
        update the stored row would have refused, but an engine-owned field
        still wins over it. The
        write also requires, in the same ``UPDATE`` statement that checks the
        ``revision``, that the stored restore epoch is still the one the
        token's check saw, so a restore that commits between the check and the
        write cannot slip through. Without ``expected_revision`` the call
        behaves as described above.

        Args:
            thought_id: UUID of the thought to update.
            expected_revision: Keyword-only. A token from
                :meth:`get_thought_versioned` for this thought. ``None``
                (the default) skips the check.
            **changes: Fields to update.

        Returns:
            The stored thought record, as persisted by this update.

        Raises:
            EngineOwnedFieldError: If ``changes`` names ``confirmation_count``,
                ``access_count``, ``last_accessed_at`` or
                ``action_outcome_score``.
            InvalidRevisionTokenError: If ``expected_revision`` is malformed,
                has an unknown version prefix, or was issued for another
                entity type or another id. Raised before anything is read.
            ThoughtNotFoundError: If the thought does not exist when the call
                starts, or if the row was deleted before the write could be read
                back.
            StaleDataError: If the guarded write matches no row — another
                guarded write landed on this row since it was read here, or it
                was deleted, or, with ``expected_revision``, the token's
                revision or restore epoch is not the current one. Nothing of
                this update is written when it is raised.
            MalformedRestoreEpochError: With ``expected_revision``, if the
                stored restore epoch is not a non-negative integer.
            ValueError: If ``changes`` names a field the stored record does
                not have (raised first, ahead of every other check in this
                list), if the post-``evolve`` metadata violates the
                metadata-shape or size invariants enforced by
                :func:`_validate_metadata`, if the call supplies ``metadata``
                whose ``scope`` is outside the scope grammar (per
                :func:`_validate_thought_scope`; a call that does not supply
                ``metadata`` leaves a legacy off-grammar scope as it is), or if
                the post-``evolve``
                provenance is not a
                :class:`~engrava.domain.models.provenance.ProvenanceContext`
                (per :func:`_validate_provenance`).
            WriteContentionError: The guarded write could not proceed because
                the connection reported lock contention.
            ConnectionQuarantinedError: When the connection has been quarantined.
            CorruptRecordError: If the stored thought is damaged (its ``metadata_json`` or
                ``provenance`` cannot be decoded) and ``changes`` does not replace every damaged
                column (``metadata=`` and/or ``provenance=``). Replacing them is the repair: each
                damaged column supplied is written whatever its value. Raised before anything is
                written.

        """
        _refuse_engine_owned_fields("ThoughtRecord", changes)
        expectation = self._decode_thought_token(expected_revision, thought_id=thought_id)
        self._ensure_connection_usable()
        async with self._write_lock:
            current_row, epoch_fingerprint = await self._read_thought_row_for_write(
                thought_id, expectation
            )

            # A damaged record is changed only by a repair: this call must replace
            # every damaged column (``metadata=`` and/or ``provenance=``), and then
            # builds on the record with those columns empty.
            payloads = self._row_payloads(current_row)
            if payloads.columns and not _replaces_every_damaged_column(payloads, changes):
                _refuse_if_damaged("thought", thought_id, payloads)
            view_row, damaged = self._repair_view(current_row, payloads)
            current = self._row_to_thought(view_row)
            self._refuse_unknown_fields(current, changes)

            guarded_revision = int(current_row["revision"])
            updated = current.evolve(**changes)

            _validate_metadata(updated.metadata)
            if "metadata" in changes:
                # Only a call that writes metadata is held to the scope grammar: a
                # priority change, or the orphan sweep's archive, leaves a legacy
                # off-grammar scope as it is.
                _validate_thought_scope(updated.metadata)
            _validate_provenance(updated.provenance)

            columns = self._thought_update_columns(current, updated)
            if damaged:
                # Every damaged column the caller supplied is written, never compared:
                # ``metadata={}`` and ``provenance=None`` equal the emptied old value.
                replacement = self._thought_to_core_columns(updated)
                columns.update({name: replacement[name] for name in damaged})
            guard, guard_params = self._thought_write_guard(
                thought_id, guarded_revision, epoch_fingerprint
            )
            async with self._write_readback_savepoint("update_thought_readback", begin="DEFERRED"):
                if "provenance" in damaged:
                    await self._refuse_unparseable_provenance(thought_id)
                cursor = await self._execute_revision_guarded_write(
                    _build_update_sql("thought", columns, guard, bump_column="revision"),
                    (*columns.values(), *guard_params),
                    operation="update_thought",
                )
                # Drained before the count is read: a connection with
                # ``PRAGMA count_changes=ON`` reports 0 until its result row is consumed.
                await cursor.fetchall()
                if cursor.rowcount == 0:
                    raise StaleDataError(
                        entity_type="ThoughtRecord",
                        entity_id=thought_id,
                        expected_version=guarded_revision,
                    )

                persisted = await self._read_back_thought(thought_id)

                if self._journal is not None:
                    delta: dict[str, object] = {
                        "before": current.model_dump(mode="json"),
                        "after": persisted.model_dump(mode="json"),
                    }
                    if damaged:
                        delta["damaged_columns"] = list(damaged)
                    await self._journal.append(
                        mutation_type="UPDATE_THOUGHT",
                        target_id=thought_id,
                        delta=delta,
                    )

            await self._maybe_commit()

        # Re-embed when essence or content changed. Deliberately outside the
        # write lock (released above): auto-embed is a slow, arbitrary provider
        # call, and holding a per-instance lock across it would turn every
        # other task's unrelated write into a bottleneck on this one's network
        # round trip — exactly what this section rules out (the lock protects a
        # critical section, not this call's entire lifetime).
        if (
            self._auto_embed
            and self._embedding_provider is not None
            and (persisted.essence != current.essence or persisted.content != current.content)
        ):
            await self._auto_embed_thought(persisted)
            # The member's vector moved (unless a stale embed completion
            # installed none), so any REFLECTION that summarizes it must
            # re-bind to the current cluster instead of scoring on a frozen
            # centroid. Strictly on the essence/content path — a metadata-only
            # edit never reaches here, so it cannot re-bind.
            await self._rebind_after_write(thought_id)

        await self._maybe_auto_cleanup(exclude_id=thought_id)
        return persisted

    # The function above, bound when the class is built: a later patch of the class
    # attribute cannot move it. _serialize_dedup_probe compares the store's effective
    # update_thought with this one to tell the core's own from an override.
    _CORE_UPDATE_THOUGHT = update_thought

    async def restore_thought(
        self,
        thought_id: str,
        *,
        current_cycle: int | None = None,
        expected_revision: RevisionToken | None = None,
    ) -> ThoughtRecord:
        """Restore an archived thought to ``ACTIVE``, clearing its archive stamp.

        The reversible counterpart to archival — whether the thought was
        archived by the memory-hygiene loop (:meth:`run_hygiene`), TTL cleanup,
        or a manual lifecycle change: an ``ARCHIVED`` thought transitions back to
        ``ACTIVE`` through the lifecycle state machine and **both** hygiene
        archival markers (``archived_at_cycle`` and the wall-clock ``archived_at``)
        are cleared, so an archive round-trips with no data loss. The move is
        journaled as an ``UPDATE_THOUGHT`` when journaling is enabled.

        This is the **canonical** un-archive path — the only one that clears the
        archival markers. The ``ARCHIVED -> ACTIVE`` edge is also reachable
        through a raw ``update_thought(lifecycle_status=ACTIVE)``, but that
        low-level write leaves ``archived_at_cycle`` / ``archived_at`` set. That
        is harmless while the thought stays ``ACTIVE`` (the markers are only
        consulted for ``ARCHIVED`` rows). The hygiene archive path and TTL
        archival both refresh or clear the markers, so a normal re-archival is
        safe; only a *raw* ``update_thought(lifecycle_status=ARCHIVED)`` that
        bypasses both would carry the stale markers into a new archival episode —
        another reason to prefer this method (and the hygiene / TTL flows) over
        low-level lifecycle writes.

        Like :meth:`update_thought`, this writes only the columns the restore
        owns and returns the row read back from storage after the write. It
        shares the same task-reentrant :attr:`_write_lock` critical section,
        so the read, the transition check, and the write are atomic with
        respect to every other guarded write on this instance. It also shares
        :meth:`update_thought`'s :meth:`_write_readback_savepoint` protection:
        a read-back failure, or a failed or cancelled journal append, unwinds
        this call's own write instead of leaving it pending for a later,
        unrelated commit to publish without the journal entry that documents
        it, without disturbing a caller-owned transaction already in
        progress.

        **A token held across calls (opt-in).** With ``expected_revision`` the
        restore is refused with
        :class:`~engrava.domain.exceptions.StaleDataError` if the thought's
        ``revision`` moved (or ``engrava restore`` completed) since the token was read.
        The check
        follows the argument checks and comes before the ``ARCHIVED`` check, so
        a thought that is no longer archived because it changed reports
        ``StaleDataError``, not
        ``InvalidTransitionError``. See :meth:`update_thought` for the order of
        refusals and the epoch-atomic guard, which apply here as well.

        Args:
            thought_id: UUID of the archived thought to restore.
            current_cycle: Optional cycle to stamp as the new ``updated_cycle``;
                when omitted the ``updated_cycle`` is left unchanged.
            expected_revision: Keyword-only. A token from
                :meth:`get_thought_versioned` for this thought. ``None``
                (the default) skips the check.

        Returns:
            The restored thought record (``lifecycle_status`` is ``ACTIVE``).

        Raises:
            InvalidRevisionTokenError: If ``expected_revision`` is malformed,
                has an unknown version prefix, or was issued for another
                entity type or another id. Raised before anything is read.
            ThoughtNotFoundError: If the thought does not exist, or if the row
                was deleted before the write could be read back.
            InvalidTransitionError: If the thought is not currently ``ARCHIVED``.
            StaleDataError: If the guarded write matches no row — another
                guarded write landed on this row since it was read here, or it
                was deleted (see :meth:`update_thought` for what that guard
                does and does not catch), or, with ``expected_revision``, the
                token's revision or restore epoch is not the current one.
                Nothing of the restore is written when it is raised.
            MalformedRestoreEpochError: With ``expected_revision``, if the
                stored restore epoch is not a non-negative integer.
            WriteContentionError: The guarded write could not proceed because
                the connection reported lock contention.

        """
        return await self._lifecycle.restore_thought(
            thought_id=thought_id,
            current_cycle=current_cycle,
            expected_revision=expected_revision,
        )

    async def invalidate_thought(
        self,
        thought_id: str,
        valid_until: str,
        *,
        expected_revision: RevisionToken | None = None,
    ) -> ThoughtRecord:
        """Close a thought's valid-time interval at the given instant.

        Sets the thought's ``valid_until`` to ``valid_until``, marking the
        end of the window during which the fact is considered true in the
        world. This is a deterministic, valid-time-only operation:

        * It is **not** a delete — the row and all of its history remain
          stored and retrievable; only the valid-time upper bound changes.
        * It performs **no** similarity search, automatic invalidation, or
          model inference of any kind.
        * It does **not** cascade to the thought's edges — invalidating a
          thought leaves every connected edge's valid-time interval
          untouched.
        * It is **idempotent**: invalidating with the same ``valid_until``
          twice converges to the same stored value.

        **A token held across calls (opt-in).** With ``expected_revision`` the
        call is refused with
        :class:`~engrava.domain.exceptions.StaleDataError` if the thought's
        ``revision`` moved (or ``engrava restore`` completed) since the token was
        read. The token is checked at this method's first read, before the interval
        ordering, which depends on the stored row, and is then forwarded to
        :meth:`update_thought`, whose own check and epoch-atomic guard catch a
        change between the two reads and the write. The malformed-token and
        malformed-``valid_until`` refusals are argument checks and come
        first, in that order.

        Args:
            thought_id: UUID of the thought to invalidate.
            valid_until: ISO-8601 instant at which the fact stops being
                valid. Stored as the thought's ``valid_until`` bound.
            expected_revision: Keyword-only. A token from
                :meth:`get_thought_versioned` for this thought. ``None``
                (the default) skips the check.

        Returns:
            The updated thought record.

        Raises:
            InvalidRevisionTokenError: If ``expected_revision`` is malformed,
                has an unknown version prefix, or was issued for another
                entity type or another id. Raised before anything is read.
            ThoughtNotFoundError: If the thought does not exist.
            StaleDataError: If the guarded write matches no row (another
                guarded write bumped the row's ``revision``, or deleted it; see
                :meth:`update_thought`), or, with ``expected_revision``, the
                token's revision or restore epoch is not the current one.
            ValueError: If ``valid_until`` is not a valid ISO-8601 timestamp,
                or is earlier than the thought's existing ``valid_from`` (an
                inverted validity interval), or either bound has no UTC form
                within the supported ``datetime`` range.
            MalformedRestoreEpochError: With ``expected_revision``, if the
                stored restore epoch is not a non-negative integer.

        """
        return await self._lifecycle.invalidate_thought(
            thought_id=thought_id,
            valid_until=valid_until,
            expected_revision=expected_revision,
        )

    async def supersede_thought(
        self,
        predecessor_id: str,
        successor: ThoughtRecord,
        *,
        at: str | None = None,
        expected_revision: RevisionToken | None = None,
    ) -> SupersessionResult:
        # Write-lock classification: under _write_lock, taken here for the whole
        # graph write; the successor's preparation and follow-up run outside it.
        """Replace a thought with its successor at one instant, in one transaction.

        Three writes, made together: the predecessor's ``valid_until`` becomes
        the instant ``at``, the successor is stored with its ``valid_from`` set
        to ``at``, and a ``SUPERSEDES`` edge links the successor to the
        predecessor (weight ``1.0``, ``valid_from = at``, ``created_cycle`` and
        ``source`` the successor's). Valid-time intervals are half open, so a
        query ``valid_at`` just before ``at`` finds the predecessor and one at
        ``at`` finds the successor, with no gap between them. An empty interval
        is allowed: ``at`` equal to the predecessor's ``valid_from``, or a
        successor whose ``valid_until`` equals ``at``.

        The writes go through the store's own update, insert and edge paths, so
        each makes its journal entry (``UPDATE_THOUGHT``, ``INSERT_THOUGHT``,
        ``INSERT_EDGE``, in that order) and the successor passes through the
        same pre-insert seam, :meth:`prepare_thought_for_insert`, as
        :meth:`create_thought`, once, before this call takes the write lock.
        The successor is always inserted as a new row: there is no
        deduplication.

        **Atomic, with a savepoint of its own.** The three writes and their
        journal entries run inside one savepoint under the write lock. A
        failure in any of them rolls the savepoint back and is re-raised: the
        predecessor is open again at its old revision, there is no successor,
        no edge and no journal entry of this call. Inside a caller's
        :meth:`suspend_auto_commit` window the caller's earlier writes stay
        pending and are untouched, whether or not the caller catches the error
        and commits. Outside a window the call commits once, after the
        savepoint is released; inside one it joins the window and commits
        nothing.

        **The successor's follow-up is create_thought's.** After the writes, in
        the same context as :meth:`create_thought`: auto-embedding, expired
        cleanup, the ``on_store`` hook and, at the top level only, derived
        records. At the top level these run after the commit, a failure in them
        leaves the supersession durable and is reported as
        :meth:`create_thought` reports it. Inside a caller's window they run
        before the caller's commit and derivation is skipped; an error that
        escapes the window rolls the whole window back, supersession included,
        and one the caller catches leaves the supersession in the window with
        whatever follow-up effects completed before the error.

        **One writer, no more.** This is a single-caller atomicity guarantee
        on this store's documented transaction behaviour. It adds no claim
        about concurrent writers to the same file.

        **Lineage edges are ordinary edges.** :meth:`update_edge` and
        :meth:`delete_edge` can change or remove the ``SUPERSEDES`` edge, and
        a thought has at most one successor only while callers leave lineage
        edges alone. When automatic expiry cleanup is
        enabled, it can run during the close, as after any
        :meth:`update_thought`, and then belongs to the same savepoint.

        Args:
            predecessor_id: UUID of the thought to replace.
            successor: The new thought. Its ``valid_from`` must be unset or
                equal to ``at``; its ``valid_until``, if set, must not be before
                ``at``. Its id must be new.
            at: ISO-8601 instant of the replacement, read like every valid-time
                value (an offset is converted to UTC, no offset means UTC).
                ``None`` (the default) means now.
            expected_revision: Keyword-only. A token from
                :meth:`get_thought_versioned` for the predecessor. The call is
                refused if the predecessor's ``revision`` moved (or ``engrava
                restore`` completed) since the token was read. ``None`` (the
                default) skips the check.

        Returns:
            A frozen :class:`~engrava.domain.models.supersession.SupersessionResult`
            with the predecessor as stored, the successor (the record
            :meth:`create_thought` would return) and the lineage edge.

        Raises:
            EngravaError: If a ``BEFORE INSERT`` trigger skipped the successor's insert.
                The supersession savepoint is the rollback boundary: the predecessor's
                close, the lineage and the journal entries are undone and unchanged. A write
                a ``prepare_thought_for_insert`` override made before that savepoint opened
                is not part of it and can survive.
            InvalidRevisionTokenError: If ``expected_revision`` is malformed,
                has an unknown version prefix, or was issued for another entity
                type or another id. Raised before anything is read.
            ValueError: If ``at`` is not a valid ISO-8601 timestamp, has no UTC
                form within the supported ``datetime`` range, or if the
                successor's metadata or provenance is invalid.
            ThoughtNotFoundError: If the predecessor does not exist.
            StaleDataError: With ``expected_revision``, if the token's revision
                or restore epoch is not the current one; or if the guarded close
                matches no row. Nothing is written when it is raised.
            SupersessionError: If the replacement is refused; ``reason`` says
                why (see the error's own documentation). Raised before any
                write.
            MalformedRestoreEpochError: With ``expected_revision``, if the
                stored restore epoch is not a non-negative integer.
            WriteContentionError: The guarded write could not proceed because
                the connection reported lock contention.
            ConnectionQuarantinedError: When the connection has been quarantined.

        """
        expectation = self._decode_thought_token(expected_revision, thought_id=predecessor_id)
        instant = None if at is None else canonical_timestamp(at)
        self._ensure_connection_usable()
        # Preparation first, once, holding no lock this call acquires: the seam
        # may run arbitrary caller code, and what it returns is what gets checked
        # and stored.
        prepared = await self._prepare_for_create(successor)
        async with self._write_lock:
            async with self._write_readback_savepoint("supersede_thought", begin="IMMEDIATE"):
                # The composed update, insert and edge paths each call
                # ``_maybe_commit``; suppressing it task-locally keeps all three
                # inside this one savepoint. The single commit is below.
                suppress_token = _SUPPRESS_NESTED_AUTO_COMMIT.set(True)
                try:
                    closed, stored, lineage = await self._write_supersession(
                        predecessor_id, prepared, instant, expectation
                    )
                finally:
                    _SUPPRESS_NESTED_AUTO_COMMIT.reset(suppress_token)
            await self._maybe_commit()
        # The successor's follow-up, in the context ``create_thought`` would run
        # it in: after the commit at the top level, inside the window otherwise.
        enriched = await self._finish_create_thought(stored)
        return SupersessionResult(predecessor=closed, successor=enriched, lineage=lineage)

    async def _write_supersession(
        self,
        predecessor_id: str,
        prepared: ThoughtRecord,
        instant: str | None,
        expectation: DecodedRevisionToken | None,
    ) -> tuple[ThoughtRecord, ThoughtRecord, EdgeRecord]:
        # Write-lock classification: runs under the _write_lock and the savepoint
        # that supersede_thought holds; it opens neither.
        """Check a supersession against the stored predecessor, then write its three parts.

        Args:
            predecessor_id: UUID of the thought to replace.
            prepared: The successor as the pre-insert seam returned it.
            instant: The caller's normalized ``at``, or ``None`` for now.
            expectation: The caller's ``expected_revision`` decoded, or ``None``;
                checked when the predecessor is read, under the write lock, in the
                transaction the close then writes in.

        Returns:
            The closed predecessor, the stored successor (before its follow-up)
            and the lineage edge.

        Raises:
            ThoughtNotFoundError: If the predecessor does not exist.
            StaleDataError: If the token is stale or the guarded close matches
                no row.
            SupersessionError: If the replacement is refused.

        """
        predecessor_row, _ = await self._read_thought_row_for_write(predecessor_id, expectation)
        if instant is None:
            instant = datetime.datetime.now(datetime.UTC).isoformat()
        await self._refuse_unsupersedable(predecessor_row, prepared, instant)

        closed = await self.update_thought(predecessor_id, valid_until=instant)
        successor = prepared
        if successor.valid_from is None:
            successor = type(prepared).model_validate(
                {**prepared.model_dump(), "valid_from": instant}
            )
        stored = await self._insert_new_thought_row(successor, expires_after_seconds=None)
        lineage = await self.create_edge(
            EdgeRecord(
                edge_id=str(_uuid.uuid4()),
                from_thought_id=stored.thought_id,
                to_thought_id=predecessor_id,
                edge_type=EdgeType.SUPERSEDES,
                weight=1.0,
                created_cycle=stored.created_cycle,
                source=stored.source_type,
                valid_from=instant,
            )
        )
        return closed, stored, lineage

    async def _refuse_unsupersedable(
        self,
        predecessor_row: aiosqlite.Row,
        prepared: ThoughtRecord,
        instant: str,
    ) -> None:
        # Write-lock classification: read-only; its caller holds _write_lock.
        """Raise :class:`SupersessionError` when the replacement may not be written.

        The checks run in a fixed order, each on the stored predecessor or the
        prepared successor, and none writes: self-supersession, a predecessor
        that already has a successor, a predecessor closed at or before the
        instant, an instant before the predecessor's start, a successor whose
        ``valid_from`` is another instant, a successor that ends before the
        instant, and a successor id that is already stored.

        Args:
            predecessor_row: The stored predecessor row.
            prepared: The successor as the pre-insert seam returned it.
            instant: The canonical instant of the replacement.

        Raises:
            SupersessionError: With the ``reason`` of the first check that fails.
            ValueError: If a stored bound of the predecessor cannot be read as
                an instant.

        """
        predecessor_id = str(predecessor_row["thought_id"])
        successor_id = prepared.thought_id

        def refuse(reason: SupersessionReason, message: str) -> NoReturn:
            raise SupersessionError(reason, predecessor_id, successor_id, message)

        if successor_id == predecessor_id:
            refuse("self_supersession", f"Thought {predecessor_id} cannot supersede itself")
        cursor = await self._db.execute(
            "SELECT 1 FROM edge WHERE to_thought_id = ? AND edge_type = ? LIMIT 1",
            (predecessor_id, EdgeType.SUPERSEDES.value),
        )
        if await cursor.fetchone() is not None:
            refuse(
                "predecessor_superseded",
                f"Thought {predecessor_id} already has a successor: a SUPERSEDES edge points at it",
            )
        moment = parse_iso8601_to_utc(instant)
        valid_until = predecessor_row["valid_until"]
        if valid_until is not None and parse_iso8601_to_utc(valid_until) <= moment:
            refuse(
                "predecessor_closed",
                f"Thought {predecessor_id} is already valid only until {valid_until}, "
                f"at or before {instant}",
            )
        valid_from = predecessor_row["valid_from"]
        if valid_from is not None and moment < parse_iso8601_to_utc(valid_from):
            refuse(
                "instant_before_start",
                f"The instant {instant} is before thought {predecessor_id} became valid "
                f"({valid_from})",
            )
        if prepared.valid_from is not None and parse_iso8601_to_utc(prepared.valid_from) != moment:
            refuse(
                "successor_valid_from_mismatch",
                f"The successor's valid_from ({prepared.valid_from}) is not the instant {instant}",
            )
        if prepared.valid_until is not None and parse_iso8601_to_utc(prepared.valid_until) < moment:
            refuse(
                "successor_interval_inverted",
                f"The successor's valid_until ({prepared.valid_until}) is before the instant "
                f"{instant}",
            )
        if await self._get_thought_row(successor_id) is not None:
            refuse(
                "successor_exists",
                f"Thought {successor_id} already exists; a supersession inserts a new thought",
            )

    async def list_thoughts(  # noqa: C901, PLR0915
        self,
        *,
        priority: str | None = None,
        lifecycle_status: str | None = None,
        thought_type: str | None = None,
        min_cycle: int | None = None,
        max_cycle: int | None = None,
        visibility: str | None = None,
        exclude_visibility: str | None = None,
        include_expired: bool = False,
        provenance_filter: MetadataFilter | None = None,
        filters: MetadataFilter | None = None,
        valid_time: ValidTime | None = None,
        order_by: Literal["updated_cycle", "updated_at", "created_at"] = "updated_cycle",
        limit: int = 50,
        offset: int = 0,
    ) -> list[ThoughtRecord]:
        """List thoughts matching the given filters.

        Provenance querying reuses the same typed
        :class:`~engrava.domain.models.filters.MetadataFilter` machinery as
        metadata filtering, pointed at the ``provenance`` column instead of
        ``metadata_json`` -- so provenance is queryable **read-only** with no
        verb of its own. This is a **query capability, not a security boundary**:
        provenance is an untrusted hint (see
        :class:`~engrava.domain.models.provenance.ProvenanceContext`) and is
        consulted for no access decision.

        Args:
            priority: Filter by priority level.
            lifecycle_status: Filter by lifecycle status.
            thought_type: Filter by thought type.
            min_cycle: Minimum updated_cycle (inclusive).
            max_cycle: Maximum updated_cycle (inclusive).
            visibility: Include only thoughts with this visibility: a
                ``ThoughtVisibility`` or its string value.
            exclude_visibility: Exclude thoughts with this visibility: a
                ``ThoughtVisibility`` or its string value.
            include_expired: If True, include expired thoughts. Defaults to False.
            provenance_filter: Optional
                :class:`~engrava.domain.models.filters.MetadataFilter` — an
                ``AND`` of typed field predicates over the ``provenance`` JSON
                column (e.g. ``FieldPredicate("$.session_id", FieldOp.EQ,
                "sess-1")``). ``None`` (or an empty filter) leaves the result
                unchanged. Rows whose ``provenance`` is NULL or malformed JSON
                never match a non-empty filter (the predicate is
                ``json_valid``-guarded).
            filters: Optional
                :class:`~engrava.domain.models.filters.MetadataFilter` — an
                ``AND`` of typed field predicates over the thought's own
                ``metadata`` column (the same machinery ``search_hybrid``'s
                ``filters`` uses). ``None`` (or an empty filter) leaves the
                result unchanged. Applied in the ``WHERE`` clause, before
                ``ORDER BY``/``LIMIT``/``OFFSET``, so it never starves a page.
                A row whose ``metadata_json`` is malformed JSON never matches
                a non-empty filter (the predicate is ``json_valid``-guarded).
            valid_time: Optional :class:`~engrava.domain.models.filters.ValidTime`:
                a valid-time predicate over the thought's own ``valid_from`` /
                ``valid_until`` columns, built with ``ValidTime.at``,
                ``ValidTime.within`` or ``ValidTime.between`` and meaning what the
                MindQL predicate of that name means. ``None`` leaves the result
                unchanged. Applied in the ``WHERE`` clause, before
                ``ORDER BY``/``LIMIT``/``OFFSET``, so
                ``count_thoughts(valid_time=...)`` counts the rows the listing
                pages over.
            order_by: What the listing is ordered by, newest first.
                ``"updated_cycle"`` (the default) orders by the cognitive
                cycle of the last update; ``"updated_at"`` and ``"created_at"``
                order by wall time. Every order ends with ``thought_id``
                descending, so, given non-``NULL`` ids, rows that tie on the
                order key come back in a fixed order and consecutive
                ``limit``/``offset`` pages partition the selected rows with no
                gap or overlap while those
                rows and their order do not change between calls (rows, not
                returned records: a page that holds an unreadable row raises, an
                ``on_retrieve`` hook can return the same id twice, and without
                ``include_expired`` a row that expires in between leaves the
                set). A row whose
                ``updated_at`` or ``created_at`` is ``NULL`` (a legacy row)
                sorts after every row that has one. The default
                ``updated_cycle`` order is read through an index that holds
                both of its keys, with no sort, when the filter is none, a
                ``thought_type`` equality, a ``min_cycle`` / ``max_cycle``
                range, or an equality and a range. A filter on another column
                is applied to the rows read in order, and the rows ``offset``
                skips are read too. The wall-time orders are not indexed and
                sort the filtered rows.
            limit: Maximum number of results to return. An ``int`` that is
                ``>= 0`` (not a ``bool``); ``0`` returns an empty list.
            offset: Number of results to skip. An ``int`` that is ``>= 0``
                (not a ``bool``); ``0`` starts at the first page.

        Returns:
            List of matching thought records, in the order ``order_by`` names.

        Raises:
            TypeError: If ``limit`` or ``offset`` is a ``bool`` or not an
                ``int``.
            ValueError: If ``limit`` or ``offset`` is negative or above 9223372036854775807
                (SQLite's largest integer), ``order_by`` is not one of the
                three values above, or ``visibility`` or ``exclude_visibility``
                is neither a ``ThoughtVisibility`` nor one of its string values
                (``"private"``, ``"selective"``, ``"public"``). Nothing is read first.
            CorruptRecordError: If a payload of a thought on the page cannot be decoded (for
                example a damaged file). The error names it; nothing is skipped.

        """
        visibility_value = _resolve_thought_visibility(visibility, argument="visibility")
        exclude_visibility_value = _resolve_thought_visibility(
            exclude_visibility, argument="exclude_visibility"
        )
        require_non_negative_bound("limit", limit)
        require_non_negative_bound("offset", offset)

        clauses: list[str] = []
        params: list[object] = []

        if not include_expired:
            clauses.append("(expires_at IS NULL OR expires_at > ?)")
            params.append(datetime.datetime.now(datetime.UTC).isoformat())

        if priority is not None:
            clauses.append("priority = ?")
            params.append(priority)
        if lifecycle_status is not None:
            clauses.append("lifecycle_status = ?")
            params.append(lifecycle_status)
        if thought_type is not None:
            clauses.append("thought_type = ?")
            params.append(thought_type)
        if min_cycle is not None:
            clauses.append("updated_cycle >= ?")
            params.append(min_cycle)
        if max_cycle is not None:
            clauses.append("updated_cycle <= ?")
            params.append(max_cycle)
        if visibility_value is not None:
            clauses.append("visibility = ?")
            params.append(visibility_value)
        if exclude_visibility_value is not None:
            clauses.append("visibility != ?")
            params.append(exclude_visibility_value)

        # Provenance filtering reuses the generic json_extract predicate
        # machinery, pointed at the ``provenance`` column. ``None`` / empty
        # filter contributes nothing, leaving the query path unchanged. The
        # whole predicate is json_valid-guarded, so a NULL or malformed
        # provenance row is non-matching for a non-empty filter.
        provenance_clause = compile_effective_predicate(
            provenance_filter, None, column="provenance"
        )
        if provenance_clause is not None:
            fragment, provenance_params = provenance_clause
            clauses.append(fragment)
            params.extend(provenance_params)

        # Metadata filtering reuses the same generic json_extract predicate
        # machinery, pointed at the thought's own ``metadata_json`` column
        # (search_hybrid's ``filters`` points it at the same column too). A
        # None / empty filter contributes nothing, leaving the query path
        # unchanged; the whole predicate is json_valid-guarded, so a
        # malformed metadata row is non-matching for a non-empty filter.
        metadata_clause = compile_effective_predicate(filters, None, column="metadata_json")
        if metadata_clause is not None:
            fragment, metadata_params = metadata_clause
            clauses.append(fragment)
            params.extend(metadata_params)

        # The valid-time predicate tests the thought's own valid_from / valid_until
        # columns, so it needs no json_valid guard and sits in the same WHERE as
        # every other filter, ahead of ORDER BY / LIMIT / OFFSET.
        if valid_time is not None:
            valid_time_fragment, valid_time_params = valid_time.compile()
            clauses.append(valid_time_fragment)
            params.extend(valid_time_params)

        # The sort column is interpolated, so it is looked up here and the
        # statement carries this table's own literal, never the caller's object.
        order_columns = {
            "updated_cycle": "updated_cycle",
            "updated_at": "updated_at",
            "created_at": "created_at",
        }
        order_column = order_columns.get(order_by)
        if order_column is None:
            msg = f"order_by must be one of {', '.join(map(repr, order_columns))}, got {order_by!r}"
            raise ValueError(msg)

        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        columns = await self._candidate_select_list()
        sql = (
            f"SELECT {columns} FROM thought{where} "  # noqa: S608
            f"ORDER BY {order_column} DESC, thought_id DESC LIMIT ? OFFSET ?"
        )
        params.extend([limit, offset])

        rows = await self._fetch_thought_rows(sql, params)
        thoughts = [self._row_to_thought(r) for r in rows]
        return [await self._hooks.on_retrieve(t) for t in thoughts]

    async def count_thoughts(
        self,
        *,
        lifecycle_status: str | None = None,
        thought_type: str | None = None,
        priority: str | None = None,
        visibility: str | None = None,
        exclude_visibility: str | None = None,
        include_expired: bool = False,
        filters: MetadataFilter | None = None,
        valid_time: ValidTime | None = None,
    ) -> int:
        """Count thoughts matching the given filters.

        A lightweight alternative to ``list_thoughts`` when only the
        total count is needed (e.g. for a consolidator's early-stop clustering
        guard).

        Args:
            lifecycle_status: Filter by lifecycle status.
            thought_type: Filter by thought type.
            priority: Filter by priority level (e.g. ``"P1"``).
            visibility: Include only thoughts with this visibility, the same
                filter ``list_thoughts(visibility=...)`` takes: a
                ``ThoughtVisibility`` or its string value.
            exclude_visibility: Exclude thoughts with this visibility, the same
                filter ``list_thoughts(exclude_visibility=...)`` takes: a
                ``ThoughtVisibility`` or its string value.
            include_expired: If True, include expired thoughts. Defaults to False.
            filters: Optional
                :class:`~engrava.domain.models.filters.MetadataFilter` — the
                same metadata predicate ``list_thoughts(filters=...)`` takes.
                ``None`` (or an empty filter) leaves the count unchanged.
                ``count_thoughts(filters=f, ...)`` counts the matching rows across
                every page of ``list_thoughts(filters=f, ...)``, not just one page's
                length; for the same supported filters it equals the sum of the page
                lengths when the matching rows do not change, the whole listing
                succeeds and an ``on_retrieve`` hook returns one record per row. Only
                ``filters``,
                ``valid_time``, ``visibility`` and ``exclude_visibility`` are
                accepted here; parity with ``list_thoughts``'s other keyword
                arguments (``min_cycle``, ``max_cycle``, ``provenance_filter``)
                is out of scope.
            valid_time: Optional :class:`~engrava.domain.models.filters.ValidTime`:
                the same valid-time predicate ``list_thoughts(valid_time=...)``
                takes: the count covers the rows that listing pages over.
                ``None`` leaves the count
                unchanged.

        Returns:
            Number of thoughts matching the filters.

        Raises:
            ValueError: If ``visibility`` or ``exclude_visibility`` is neither a
                ``ThoughtVisibility`` nor one of its string values
                (``"private"``, ``"selective"``, ``"public"``). Nothing is read first.

        """
        visibility_value = _resolve_thought_visibility(visibility, argument="visibility")
        exclude_visibility_value = _resolve_thought_visibility(
            exclude_visibility, argument="exclude_visibility"
        )
        clauses: list[str] = []
        params: list[object] = []

        if not include_expired:
            clauses.append("(expires_at IS NULL OR expires_at > ?)")
            params.append(datetime.datetime.now(datetime.UTC).isoformat())

        if lifecycle_status is not None:
            clauses.append("lifecycle_status = ?")
            params.append(lifecycle_status)
        if thought_type is not None:
            clauses.append("thought_type = ?")
            params.append(thought_type)
        if priority is not None:
            clauses.append("priority = ?")
            params.append(priority)
        if visibility_value is not None:
            clauses.append("visibility = ?")
            params.append(visibility_value)
        if exclude_visibility_value is not None:
            clauses.append("visibility != ?")
            params.append(exclude_visibility_value)

        # Metadata filtering: the same machinery and column as
        # list_thoughts(filters=...) (see there for the json_valid-guard
        # note). A None / empty filter contributes nothing.
        metadata_clause = compile_effective_predicate(filters, None, column="metadata_json")
        if metadata_clause is not None:
            fragment, metadata_params = metadata_clause
            clauses.append(fragment)
            params.extend(metadata_params)

        # The same valid-time predicate list_thoughts(valid_time=...) applies.
        if valid_time is not None:
            valid_time_fragment, valid_time_params = valid_time.compile()
            clauses.append(valid_time_fragment)
            params.extend(valid_time_params)

        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        sql = f"SELECT COUNT(*) FROM thought{where}"  # noqa: S608

        cursor = await self._db.execute(sql, params)
        row = await cursor.fetchone()
        return int(row[0]) if row else 0

    async def scope_partitions(self, *, lifecycle_status: str = "ACTIVE") -> list[ScopeKey]:
        """Return the distinct scope partition keys of the thoughts in a lifecycle status.

        One key per scope, from one query: the default scope (the absent key and a
        JSON ``null``), each scope name, each legacy value outside the scope
        grammar (a number, a boolean, an object, an array, an off-grammar
        string, kept apart by the key's JSON type), and one malformed key for
        every thought whose ``metadata_json`` is not valid JSON. The default and
        the valid keys carry the filter that selects their thoughts
        (:meth:`~engrava.domain.scope.ScopeKey.selector`); the others carry none,
        so a caller that reads a partition skips them, and discovery itself never
        fails on them.

        SQL decides a thought's key only for the default scope and for a name inside
        the scope grammar, read with the exact reader the scope filter uses. Every other
        thought's whole document is decoded in Python by the same decoder the stored
        record is read with, so a number keeps its identity (``1.0000000000000002``
        stays apart from ``1.0``, ``-0.0`` from ``0.0``) and a document Python cannot
        read is the malformed key.

        A document that cannot become metadata (not JSON, JSON that is not an object,
        text after a NUL character, an integer past Python's digit limit, bytes that are
        not valid text) is a damaged record. When SQLite still reads it as text and its
        ``scope`` member is absent, ``null`` or a name inside the grammar, it is reported
        under the partition its filter reader names, which is the partition a read meets it
        in, and that read raises. Every other damaged document is decoded here, and
        raises :class:`~engrava.domain.exceptions.CorruptRecordError` naming a thought
        that holds it. A document that decodes but whose ``scope`` lies outside the
        grammar (a number, an object, a string outside the grammar) is not damaged: it
        keeps its own partition, which a run skips.

        Expired thoughts are included: the answer depends on the lifecycle status alone.

        Args:
            lifecycle_status: The lifecycle status whose thoughts are grouped.
                Defaults to ``"ACTIVE"``.

        Returns:
            The distinct keys: the default key first, then the valid names in
            name order, then the off-grammar keys by JSON type and text, then the
            malformed key (an empty document, or one holding a ``NaN`` or infinity
            constant: SQLite does not read either as JSON, and metadata accepts both).
            Empty when no thought has the status.

        Raises:
            CorruptRecordError: If a document discovery decodes in Python cannot
                become metadata. It names a thought that holds the document, and never
                the stored text.

        """
        codec = await self._database_codec()
        sql, params = scope_partition_query(utf8=codec == _PAYLOAD_CODECS["UTF-8"])
        cursor = await self._db.execute(sql, (*params, lifecycle_status))
        keys: set[ScopeKey] = set()
        for kind, name, document, thought_id in await cursor.fetchall():
            if kind == DEFAULT_ROW:
                keys.add(DEFAULT_SCOPE_KEY)
            elif kind == NAME_ROW:
                keys.add(scope_key_of_value(_stored_text(name, codec=codec)))
            else:
                keys.add(_checked_scope_key(str(thought_id), document, codec=codec))
        return sorted(keys, key=partition_order)

    async def delete_thought(
        self, thought_id: str, *, expected_revision: RevisionToken | None = None
    ) -> bool:
        """Delete a thought by its ID.

        **The write lock is taken before the journal before-image and the
        embedding rowid are read, not after.** This call opens its own
        ``BEGIN IMMEDIATE`` first (unless a transaction is already open — a
        caller's :meth:`suspend_auto_commit` window, or a raw ``BEGIN``), so
        a concurrent holder of the write lock is waited out first, and only
        then does this call read the before-image and the rowid the delete
        depends on — instead of a snapshot taken before that wait, which
        could carry a since-superseded before-image or target a since-freed
        rowid. Without ``expected_revision`` there is no ``revision`` guard
        here to preserve either way: a delete then has nothing to compare a
        stale read against, only a row to remove, so reading fresh is a pure
        correctness improvement, not a contract change. A failure while
        reading either value rolls back a transaction this call itself
        opened, never a caller's, via
        :meth:`_rollback_self_opened_transaction`.

        **A token held across calls (opt-in).** ``expected_revision`` takes
        the token a :meth:`get_thought_versioned` read returned. The delete
        then removes the thought only if it is still the version that token
        names: the row and the restore epoch are read in one statement inside
        the transaction this call holds (whether journaling is on or not), and
        the ``DELETE`` itself repeats the ``revision`` and the epoch in its
        ``WHERE`` clause. The order of refusals is fixed: a token that cannot
        belong to this call
        (:class:`~engrava.domain.exceptions.InvalidRevisionTokenError`) is
        refused before anything is read or opened; then a thought that is
        absent, or whose ``revision`` or restore epoch is not the token's,
        raises :class:`~engrava.domain.exceptions.StaleDataError`. **With an
        expectation an absent thought is stale, not ``False``:** the row the
        caller holds is gone. Nothing is deleted, swept for orphaned children
        or journaled when a delete is refused, and a transaction this call
        opened is rolled back (a caller's own is left as it was). The one
        outcome that is not an error is a ``BEFORE DELETE`` trigger vetoing
        the delete (``RAISE(IGNORE)``) while the thought is still at the
        token's revision and epoch: nothing moved and the token is still
        valid, so ``StaleDataError`` ("read again and retry") could never
        succeed; the call returns ``False``, as an unconditional delete does.
        Without ``expected_revision`` the call behaves
        as described above, and so do the TTL ``delete`` strategy and
        hygiene GC, which delete without an expectation.

        **A hard delete retires the REFLECTIONs the thought fed.** In the same
        atomic unit, after the thought's row is removed, every unprotected
        ``ACTIVE`` REFLECTION with a ``CONSOLIDATED_FROM`` edge to it (any scope,
        whoever created it) is archived: ``lifecycle_status`` becomes ``ARCHIVED``,
        ``updated_at`` is restamped, ``revision`` rises by one (while the
        result fits a signed 64-bit integer), and with journaling on an
        ``UPDATE_THOUGHT`` entry is appended, its ``after`` image read back
        from the row. A REFLECTION whose stored ``pinned`` is
        set, or whose stored ``priority`` is protected (the store's
        ``hygiene_policy``, or its defaults), is left ``ACTIVE``. No hook fires.
        This is retirement, not erasure: the REFLECTION's content, excerpts and
        vector stay, so the deleted thought's text stays in its row; search never
        returns it. The next
        dreaming run can form a new REFLECTION from the remaining members. A
        trigger that refuses a retirement vetoes the delete, exactly as a
        trigger that vetoes the thought's own ``DELETE`` does. A REFLECTION with
        a damaged stored payload is retired like any other, and its journal
        entry lists the damaged column under ``damaged_columns``.

        **A trigger that skips a child delete is not detected.** A trigger on
        ``edge``, ``embedding`` or ``action`` that skips the child delete with
        ``RAISE(IGNORE)`` is not noticed: when the child table has its
        foreign-key constraint and enforcement is on, the call fails with
        ``IntegrityError``; without that constraint (an unmigrated database) or
        with enforcement off, the call returns ``True`` and the skipped child
        rows stay. A trigger that raises (``RAISE(ABORT)`` or ``RAISE(FAIL)``)
        fails the call and keeps the thought.

        Args:
            thought_id: UUID of the thought to delete.
            expected_revision: Keyword-only. A token from
                :meth:`get_thought_versioned` for this thought. ``None``
                (the default) skips the check.

        Returns:
            True if the thought row was deleted. False if it was not found
            (without ``expected_revision`` only), or if it was found but the
            delete removed nothing (a ``RAISE(IGNORE)`` trigger, for one;
            with ``expected_revision``, only while the thought is still at
            the token's revision and the restore epoch is unchanged), or if a
            trigger refused the retirement of a REFLECTION the thought fed.
            This call reports these cases identically, since either way there
            is nothing to purge or journal.

        Raises:
            InvalidRevisionTokenError: If ``expected_revision`` is malformed,
                has an unknown version prefix, or was issued for another
                entity type or another id. Raised before anything is read.
            StaleDataError: With ``expected_revision``, if the thought is
                absent or its ``revision`` or restore epoch is not the
                token's, at the initial read or when the guarded ``DELETE``
                runs (a stored epoch that turns malformed after the initial
                read is stale too). Nothing is deleted when it is raised.
            MalformedRestoreEpochError: With ``expected_revision``, if the
                thought exists and the stored restore epoch is not a
                non-negative integer at the initial read.
            ConnectionQuarantinedError: When the connection has been quarantined.
            CorruptRecordError: With ``repair_blocked`` set, if the stored ``provenance`` is a value
                SQLite itself cannot parse, so the delete would fail inside SQLite; nothing is
                deleted. A damaged thought is otherwise deleted like any other.

        """
        expectation = self._decode_thought_token(expected_revision, thought_id=thought_id)
        self._ensure_connection_usable()
        async with self._write_lock:
            # Sampled before anything below touches the connection — see
            # _delete_thought_atomic's docstring for the ownership test this
            # mirrors. Nothing between this line and the BEGIN IMMEDIATE
            # right after it is anything but a read, so this and that
            # method's own sample cannot disagree.
            opened_transaction = not self._db.in_transaction
            recovery = self._new_recovery()
            try:
                # Taken before either read below, not after — see this
                # method's docstring. "Already open" also covers a
                # same-task call already inside its own unit (the
                # task-reentrant write lock allows that) — this never
                # begins a second transaction there. Inside the try, not
                # before it, and settled: a cancellation delivered while this
                # BEGIN is still queued on the worker waits for it, so the
                # ``except`` below sees the transaction it opened and rolls
                # it back instead of leaving it open.
                if opened_transaction:
                    await self._run_settled(
                        recovery,
                        lambda: self._db.execute("BEGIN IMMEDIATE"),
                        unit="delete_thought",
                        what="BEGIN",
                    )

                delete_expectation: _DeleteExpectation | None = None
                if expectation is None:
                    before_row = (
                        await self._get_thought_row(thought_id)
                        if self._journal is not None
                        else None
                    )
                else:
                    # An expectation reads the row and the epoch whether or
                    # not journaling is on, in this transaction, and refuses
                    # an absent or moved row here -- before anything is
                    # captured, deleted, swept or journaled. The same read is
                    # the journal's before image.
                    before_row, epoch_fingerprint = await self._read_thought_row_for_delete(
                        thought_id, expectation
                    )
                    delete_expectation = _DeleteExpectation(
                        revision=expectation.revision, epoch_fingerprint=epoch_fingerprint
                    )

                # Capture the embedding rowids *before* the delete removes the
                # rows: the vec0 vector table is not reachable by the
                # embedding FK's ON DELETE CASCADE, so the vectors must be
                # purged explicitly to avoid ghosts.
                vec_rowid = await self._embedding_rowid_for_thought(thought_id)
                carrier_rowids = await self._embedding_carrier_rowids(thought_id)

                # Parent delete and explicit child deletes under one
                # savepoint — see _delete_thought_atomic for why the parent goes
                # first (a BEFORE DELETE trigger on thought runs before this
                # code has deleted any child) and why the child
                # deletes still run explicitly rather than trusting ON
                # DELETE CASCADE (a store on a pre-core-12 schema, or a
                # connection with enforcement off, has no cascade to trust).
                #
                # The delete, the vector purge and the journal entry are one
                # further failure-atomic unit on top of the reads above, via
                # _write_readback_savepoint (see update_thought for what
                # that protects against): a failed or cancelled journal
                # append here unwinds the delete too, rather than leaving it
                # pending in the open transaction with no savepoint left to
                # protect it — _delete_thought_atomic's own savepoint has
                # already released by the time this call reaches its
                # append. _delete_thought_atomic nests inside this unit
                # unchanged: since this block already opened the
                # transaction (when one was not already open) before that
                # call runs, its own `opened_transaction` sample sees one
                # already open and never ends it on the veto path itself,
                # leaving that to this call's own cleanup below as usual.
                # A failure here — including inside the savepoint unit —
                # is caught below, which is why that unit's own unwind does
                # not also need to close this call's outer transaction: it
                # sees one already open (`opened_transaction` is `False`
                # there) and correctly leaves that to this `except`.
                async with self._write_readback_savepoint("delete_thought", begin="IMMEDIATE"):
                    # A row whose stored provenance SQLite cannot parse cannot be
                    # deleted while the provenance indexes exist: the check names it
                    # before the write instead of failing inside SQLite.
                    await self._refuse_unparseable_provenance(thought_id)
                    async with self._vector_mirror():
                        result = await self._delete_thought_atomic(
                            thought_id, expectation=delete_expectation
                        )
                        deleted = result.deleted

                        if deleted:
                            await self._purge_orphan_vector(vec_rowid)
                            await self._purge_other_carrier_vectors(
                                carrier_rowids, handled=vec_rowid
                            )

                    if deleted and self._journal is not None and before_row is not None:
                        # A damaged record is a repair target: its before-image has the
                        # damaged columns empty, named under ``damaged_columns``.
                        view_row, damaged = self._repair_view(
                            before_row, self._row_payloads(before_row)
                        )
                        delta: dict[str, object] = {
                            "before": self._row_to_thought(view_row).model_dump(mode="json"),
                            "after": None,
                        }
                        if damaged:
                            delta["damaged_columns"] = list(damaged)
                        await self._journal.append(
                            mutation_type="DELETE_THOUGHT",
                            target_id=thought_id,
                            delta=delta,
                        )
            except BaseException as exc:
                await self._rollback_self_opened_transaction(
                    opened_transaction=opened_transaction, exc=exc, recovery=recovery
                )
                raise

            # ``result.wrote_anything``, not ``deleted`` alone: that would miss
            # the orphan-sweep-only case (see _DeleteAtomicResult). It is False
            # when the id never matched a row and there was nothing orphaned
            # to sweep, or a trigger vetoed the delete. `_delete_thought_atomic`
            # already ends a transaction *it* opened on the veto path; the
            # "never existed, nothing to sweep" path leaves its own self-opened,
            # still-empty transaction open for the helper below to close.
            await self._commit_if_written(
                wrote_anything=result.wrote_anything, opened_transaction=opened_transaction
            )
        return deleted

    # ------------------------------------------------------------------
    # EdgeRecord CRUD
    # ------------------------------------------------------------------

    async def create_edge(self, edge: EdgeRecord) -> EdgeRecord:
        """Persist a new edge record.

        The schema (core-12+) enforces an ``ON DELETE CASCADE`` foreign
        key on both edge endpoints. Inserting an edge whose endpoints
        do not resolve to existing thoughts raises
        :class:`ReferentialIntegrityError` — the raw
        ``sqlite3.IntegrityError`` is intentionally not surfaced.

        Args:
            edge: The edge record to create.

        Returns:
            The persisted edge record.

        Raises:
            DuplicateEdgeError: When the same directed endpoints and edge type
                already identify a persisted relationship.
            ReferentialIntegrityError: When ``from_thought_id`` or
                ``to_thought_id`` does not match any persisted thought.
            ValueError: When ``edge.metadata`` violates the shared metadata
                contract (a non-scalar / list value, a non-finite float, or a
                serialized size over the 64 KiB hard limit), or when
                ``from_thought_id`` and ``to_thought_id`` are the same thought
                (a self-edge is refused before anything is written).

        """
        _validate_metadata(edge.metadata)
        _refuse_self_edge(edge.from_thought_id, edge.to_thought_id)
        async with self._write_lock:
            # The insert and its journal entry are one failure-atomic unit,
            # via _write_readback_savepoint (see update_thought for what that
            # protects against): a failed or cancelled journal append here
            # unwinds the insert too, instead of leaving it pending with no
            # savepoint of its own protecting it.
            async with self._write_readback_savepoint("create_edge", begin="IMMEDIATE"):
                try:
                    await self._db.execute(
                        "INSERT INTO edge "
                        "(edge_id, from_thought_id, to_thought_id, edge_type, weight, "
                        " created_cycle, source, decay_multiplier, valid_from, valid_until, "
                        " metadata_json) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            edge.edge_id,
                            edge.from_thought_id,
                            edge.to_thought_id,
                            edge.edge_type.value,
                            edge.weight,
                            edge.created_cycle,
                            edge.source.value,
                            edge.decay_multiplier,
                            edge.valid_from,
                            edge.valid_until,
                            json.dumps(edge.metadata, ensure_ascii=False),
                        ),
                    )
                except aiosqlite.IntegrityError as exc:
                    # Classify structurally by the extended result code BEFORE any
                    # existence probe: a FOREIGN KEY failure maps to the domain
                    # wrapper, and only a UNIQUE / PRIMARY KEY failure is a
                    # candidate duplicate. A CHECK / NOT NULL / trigger abort (even
                    # one whose message mentions "foreign key") is neither and
                    # propagates unchanged.
                    if _is_foreign_key_violation(exc):
                        column, referenced = await self._identify_orphan_endpoint(edge)
                        raise ReferentialIntegrityError(
                            entity_type="edge",
                            column=column,
                            referenced_id=referenced,
                        ) from exc
                    if _is_unique_violation(exc):
                        # Confirm that a row with this directed-endpoint + type
                        # identity exists (the conflict-as-reuse case). A UNIQUE
                        # failure without one, such as a caller-supplied duplicate
                        # ``edge_id`` on new endpoints, keeps its own contract and
                        # propagates.
                        duplicate_cursor = await self._db.execute(
                            "SELECT 1 FROM edge "
                            "WHERE from_thought_id = ? AND to_thought_id = ? AND edge_type = ? "
                            "LIMIT 1",
                            (edge.from_thought_id, edge.to_thought_id, edge.edge_type.value),
                        )
                        if await duplicate_cursor.fetchone() is not None:
                            raise DuplicateEdgeError(
                                edge.from_thought_id,
                                edge.to_thought_id,
                                edge.edge_type.value,
                            ) from exc
                    # Preserve every other integrity failure (a non-duplicate
                    # UNIQUE, a CHECK, NOT NULL, or trigger abort) for its own
                    # contract.
                    raise

                if self._journal is not None:
                    await self._journal.append(
                        mutation_type="INSERT_EDGE",
                        target_id=edge.edge_id,
                        delta={"before": None, "after": edge.model_dump(mode="json")},
                    )

            await self._maybe_commit()
        return edge

    async def update_edge(
        self,
        edge_id: str,
        *,
        expected_revision: RevisionToken | None = None,
        **changes: object,
    ) -> EdgeRecord:
        """Update an edge by its ID.

        Writes **only the columns whose value this edit changes**, so a field
        another writer set since the row was read is not rolled back. An edit
        that changes nothing (no column differs from the stored row, and no
        damaged column is replaced) is side-effect-free, as :meth:`update_action`'s
        no-op is: it runs no ``UPDATE``, appends no journal entry and commits
        nothing. A call that does write a column appends one ``UPDATE_EDGE``
        entry when journaling is enabled; like the column write above, a
        trigger on the journal table can silently veto that insert
        (``RAISE(IGNORE)``), in which case nothing was journaled. This call
        commits only when the connection's own change counter shows
        something of its own actually landed — a column, a journal entry, or
        both, not merely attempted — and otherwise leaves a caller's own
        open transaction exactly as it found it; see :meth:`delete_thought`
        for the same rule applied to a write-free outcome. The record
        returned is read back from storage after the write — the row that exists, not the
        one the call intended to write — and the journal ``after`` image is the
        same read-back.

        **The write (when there is one) carries a ``revision`` guard**, exactly
        like :meth:`update_thought`'s: the row's ``revision`` at the start of
        this call is checked by the same ``UPDATE`` that assigns ``revision + 1``,
        so any other guarded write that landed on this row since it was read
        here — or a delete — makes the ``UPDATE`` match no row, and this call
        raises ``StaleDataError`` rather than silently overwriting. An edit
        that changes nothing issues no ``UPDATE`` at all (see below), so,
        without ``expected_revision``, it cannot go stale: there is nothing
        for it to be stale against. It is a
        read-modify-write like :meth:`update_thought`, and shares the same
        task-reentrant :attr:`_write_lock` critical section: the
        read, the merge, and the write are atomic with respect to every other
        guarded write on this instance, so a competing edit to a field this
        call also writes cannot land between this call's own read and
        write.

        **The write (when there is one), its confirming read-back, and its
        journal entry are one failure-atomic unit**, via
        :meth:`_write_readback_savepoint` — see :meth:`update_thought` for
        what that protects against and how it treats a caller-owned
        transaction. The ``UPDATE`` captures
        its cursor and rejects a zero-row match immediately, rather than
        trusting the read-back alone: without that check, a row deleted
        after the initial read (so the ``UPDATE`` matches nothing) and
        re-created under the same ``edge_id`` before the read-back runs would
        be reported as though this call had updated it, when it had written
        nothing at all.

        **Engine-owned fields are refused**, as in :meth:`update_thought`: a
        ``changes`` that names ``confirmation_count``, ``access_count``,
        ``last_accessed_at`` or ``action_outcome_score`` raises
        :class:`~engrava.domain.exceptions.EngineOwnedFieldError` before the
        write lock, the row read and ``model_validate``, whatever the value and
        whether or not the edge exists. Nothing is read, written or journaled.

        **A name the record does not have is refused**, as in
        :meth:`update_thought`: a ``changes`` that names anything that is not a
        field of the edge raises :class:`ValueError` naming ``EdgeRecord`` and
        every unknown name, sorted, never a value. The check runs as soon as
        the edge is read, before the merge and its validation, so nothing is
        written or journaled and no transaction is opened.

        **A token held across calls (opt-in).** ``expected_revision`` takes the
        token a :meth:`get_edge_versioned` read returned. The update is then
        refused with :class:`~engrava.domain.exceptions.StaleDataError` if the
        edge's ``revision`` moved since that read, or if ``engrava restore`` completed
        on the database since then, whatever the call itself would have done.
        The order of refusals is fixed, as in :meth:`update_thought`: the
        engine-owned fields, then a token that cannot belong to this call
        (:class:`~engrava.domain.exceptions.InvalidRevisionTokenError`), then
        an absent edge (``EdgeNotFoundError``, as without a token), then a stale
        token (compared right after the row is read and before the merge), and
        only then everything the update validates (first the field names, then
        the field and metadata checks). A stale token is therefore reported
        even for an update the stored row would have refused, and also for an
        edit that changes nothing: with a token, a no-op is not a success when the token is
        stale. A no-op under a current token is a no-op as without a token: no edge
        column changes, the ``revision`` is not bumped, no journal entry is appended and
        nothing is committed. When an ``UPDATE``
        runs, it also requires, in the same statement that checks the ``revision``, that the stored
        restore epoch is still the one the check saw, so a restore that
        commits between the check and the write cannot slip through. Without
        ``expected_revision`` the call behaves as described above.

        Args:
            edge_id: UUID of the edge to update.
            expected_revision: Keyword-only. A token from
                :meth:`get_edge_versioned` for this edge. ``None`` (the
                default) skips the check.
            **changes: Fields to update.

        Returns:
            The stored edge record, as persisted by this update.

        Raises:
            EngineOwnedFieldError: If ``changes`` names ``confirmation_count``,
                ``access_count``, ``last_accessed_at`` or
                ``action_outcome_score``.
            InvalidRevisionTokenError: If ``expected_revision`` is malformed,
                has an unknown version prefix, or was issued for another
                entity type or another id. Raised before anything is read.
            EdgeNotFoundError: If the edge does not exist at the initial read
                (also a ``ValueError``, so a handler for that type still
                catches it).
            ValueError: If ``changes`` names a field the edge does not have
                (raised first, ahead of every other check in this list), if the
                merged ``metadata`` violates the shared metadata contract
                (a non-scalar / list value, a non-finite float, or a
                serialized size over the 64 KiB hard limit), or if a change of
                ``from_thought_id`` or ``to_thought_id`` would leave both
                endpoints on the same thought (a self-edge; one already stored
                keeps taking edits that leave its endpoints alone).
            StaleDataError: If a real change's guarded ``UPDATE`` matches no
                row — another guarded write landed on this row since it was
                read here (including a delete, and including a delete
                followed by a different row recreated under the same
                ``edge_id`` before the read-back could run), or, with
                ``expected_revision``, the token's revision or restore epoch
                is not the current one. Nothing of this update is written
                when it is raised.
            MalformedRestoreEpochError: With ``expected_revision``, if the
                stored restore epoch is not a non-negative integer.
            WriteContentionError: The guarded write could not proceed because
                the connection reported lock contention.
            CorruptRecordError: If the stored edge's ``metadata_json`` cannot be decoded and
                ``changes`` does not replace ``metadata``. Replacing it is the repair; raised before
                anything is written.

        """
        _refuse_engine_owned_fields("EdgeRecord", changes)
        expectation = self._decode_entity_token(expected_revision, entity="edge", entity_id=edge_id)
        async with self._write_lock:
            # Sampled before anything below touches the connection — same
            # ownership test as delete_thought / cleanup_expired.
            opened_transaction = not self._db.in_transaction

            current_row, epoch_fingerprint = await self._read_edge_row_for_write(
                edge_id, expectation
            )

            # As update_thought: a damaged edge is changed only by a call that
            # replaces its ``metadata``, and builds on the edge with it empty.
            payloads = _read_stored_payloads(
                current_row["metadata_json"],
                None,
                codec=self._payload_codec,
                adapter=_EDGE_METADATA_ADAPTER,
                has_provenance=False,
            )
            if payloads.columns and "metadata" not in changes:
                _refuse_if_damaged("edge", edge_id, payloads)
            view_row, damaged = self._repair_view(current_row, payloads)
            current = _row_to_edge(view_row, codec=self._payload_codec)
            self._refuse_unknown_fields(current, changes)
            guarded_revision = int(current_row["revision"])
            updated = type(current).model_validate({**current.model_dump(mode="json"), **changes})
            _validate_metadata(updated.metadata)
            # A change of endpoint must not leave the edge pointing at one
            # thought. An edit that leaves the endpoints alone is not judged
            # here, so a self-edge stored before this check still takes a field
            # edit or an invalidation.
            if (updated.from_thought_id, updated.to_thought_id) != (
                current.from_thought_id,
                current.to_thought_id,
            ):
                _refuse_self_edge(updated.from_thought_id, updated.to_thought_id)

            before = _edge_to_core_columns(current)
            after = _edge_to_core_columns(updated)
            columns = {name: value for name, value in after.items() if before[name] != value}
            columns.update({name: after[name] for name in damaged})
            guard, guard_params = self._revision_write_guard(
                "edge_id", edge_id, guarded_revision, epoch_fingerprint
            )
            async with self._write_readback_savepoint("update_edge_readback", begin="DEFERRED"):
                # Sampled *inside* the savepoint, immediately after its own
                # ``SAVEPOINT`` statement -- not before it. A caller-owned
                # transaction with its own pending write to an FTS-indexed
                # column (``thought.essence`` / ``thought.content``) can
                # leave some of that write's own accounting against
                # ``total_changes`` until the next SAVEPOINT/BEGIN executes
                # on this connection (an FTS5 shadow-table quirk, not
                # anything this call did); sampling after this savepoint's
                # own ``SAVEPOINT`` lets that settle on the caller's side of
                # the line instead of being folded into this call's delta.
                changes_before = self._db.total_changes
                if columns:
                    cursor = await self._execute_revision_guarded_write(
                        _build_update_sql("edge", columns, guard, bump_column="revision"),
                        (*columns.values(), *guard_params),
                        operation="update_edge",
                    )
                    if cursor.rowcount == 0:
                        raise StaleDataError(
                            entity_type="EdgeRecord",
                            entity_id=edge_id,
                            expected_version=guarded_revision,
                        )

                persisted = await self._read_back_edge(edge_id)

                # Journal only what was written: an edit that changes nothing
                # (``columns`` empty) appends no entry.
                if self._journal is not None and columns:
                    delta: dict[str, object] = {
                        "before": current.model_dump(mode="json"),
                        "after": persisted.model_dump(mode="json"),
                    }
                    if damaged:
                        delta["damaged_columns"] = list(damaged)
                    await self._journal.append(
                        mutation_type="UPDATE_EDGE",
                        target_id=edge_id,
                        delta=delta,
                    )
            # An edit that changes nothing (``columns`` empty) writes no column
            # and appends no journal entry. A real change needs a commit for
            # its column write and for the journal entry above (a real row
            # insert; JournalWriter.append docstring: "The caller is
            # responsible for committing... or relying on the store's
            # _maybe_commit"). It is not simply "``columns`` was non-empty"
            # either: a trigger can veto the column write with
            # ``RAISE(IGNORE)``, and ``append`` does not check whether its
            # own INSERT actually inserted, so a trigger on the journal table
            # can veto it while the call still happened. ``total_changes``
            # reflects whether the column write and/or the journal insert
            # actually landed, not merely whether either was attempted.
            wrote_anything = self._db.total_changes > changes_before

            # When nothing was written (no column changed, no journal entry)
            # the read-back savepoint above may still have opened an
            # otherwise-empty transaction.
            await self._commit_if_written(
                wrote_anything=wrote_anything, opened_transaction=opened_transaction
            )
        return persisted

    async def _read_back_edge(self, edge_id: str) -> EdgeRecord:
        """Re-read an edge a write just landed on.

        The counterpart of :py:meth:`_read_back_thought` for edges: once an
        update writes only the columns it owns, the stored row is the only
        thing that can be reported to the caller or journaled.

        Args:
            edge_id: UUID of the edge.

        Returns:
            The edge as it is stored now.

        Raises:
            EdgeNotFoundError: If the row no longer exists, so the write cannot
                be confirmed and no record may be reported for it (also a
                ``ValueError``).

        """
        row = await self._get_edge_row(edge_id)
        if row is None:
            raise EdgeNotFoundError(edge_id)
        return _row_to_edge(row, codec=self._payload_codec)

    @staticmethod
    def _decode_entity_token(
        expected_revision: RevisionToken | None,
        *,
        entity: Literal["edge", "action"],
        entity_id: str,
    ) -> DecodedRevisionToken | None:
        """Read the ``expected_revision`` an edge or action write was given, as an argument check.

        The counterpart of :meth:`_decode_thought_token`. Called before
        anything is read, so a token that cannot belong to the call is refused
        without touching storage.

        Args:
            expected_revision: The token the caller passed, or ``None``.
            entity: The entity type the call targets.
            entity_id: The id the call targets.

        Returns:
            The decoded token, or ``None`` when no expectation was given.

        Raises:
            InvalidRevisionTokenError: If the token is malformed, has an
                unknown version prefix, or was issued for another entity type
                or another id.

        """
        if expected_revision is None:
            return None
        decoded = decode_revision_token(expected_revision)
        decoded.require_target(entity=entity, entity_id=entity_id)
        return decoded

    @staticmethod
    def _require_current_version(
        expectation: DecodedRevisionToken,
        read: _VersionedRow,
        *,
        entity_type: str,
        entity_id: str,
    ) -> None:
        """Refuse a token whose epoch or revision is not the one the row was just read at.

        The early check of an edge or action write, shared by both. It looks
        only at what the single versioned read returned, so it needs no second
        statement.

        Args:
            expectation: The decoded ``expected_revision``.
            read: The row, read together with the restore epoch.
            entity_type: The record type named in the error.
            entity_id: The id named in the error.

        Raises:
            StaleDataError: If the token's epoch or revision is not the
                current one.

        """
        if expectation.epoch != read.epoch or expectation.revision != int(read.row["revision"]):
            raise StaleDataError(
                entity_type=entity_type,
                entity_id=entity_id,
                expected_version=expectation.revision,
            )

    async def _read_edge_row_for_write(
        self, edge_id: str, expectation: DecodedRevisionToken | None
    ) -> tuple[aiosqlite.Row, str | None]:
        """Read the edge row a guarded write starts from, applying the early check.

        The counterpart of :meth:`_read_thought_row_for_write`. Without an
        expectation this is the plain row read every edge write starts
        with. With one, the row is read together with the restore
        epoch (one statement), and the token must name exactly that epoch and
        the row's ``revision``. This runs before the merge and its validation,
        so a caller whose token is stale hears ``StaleDataError`` rather than
        whatever the changed row would have tripped. It runs before any write
        unit opens: nothing is open to unwind, and a caller's own transaction
        is left as it was.

        Args:
            edge_id: UUID of the edge.
            expectation: The decoded ``expected_revision``, or ``None``.

        Returns:
            The raw row, and the fingerprint of the stored epoch the read saw
            (to be bound into the guarded write), or ``None`` for it when no
            expectation was given.

        Raises:
            EdgeNotFoundError: If the edge does not exist (also a
                ``ValueError``).
            MalformedRestoreEpochError: If an expectation was given and the
                stored restore epoch is not a non-negative integer.
            StaleDataError: If the token's epoch or revision is not the
                current one.

        """
        if expectation is None:
            row = await self._get_edge_row(edge_id)
            if row is None:
                raise EdgeNotFoundError(edge_id)
            return row, None
        read = await self._get_row_versioned("edge", edge_id)
        if read is None:
            raise EdgeNotFoundError(edge_id)
        self._require_current_version(
            expectation, read, entity_type="EdgeRecord", entity_id=edge_id
        )
        return read.row, read.fingerprint

    @staticmethod
    def _revision_write_guard(
        id_column: str, entity_id: str, revision: int, epoch_fingerprint: str | None
    ) -> tuple[str, tuple[object, ...]]:
        """Build the guard clause of an edge or action ``UPDATE``, with its parameters.

        The counterpart of :meth:`_thought_write_guard`. Without an expectation
        this is the row identity plus the ``revision`` the call read. With
        one, the same statement also requires the stored
        restore epoch to still be what the early read saw, compared through its
        lossless fingerprint, so a restore (or any change to the stored value,
        a malformed one included) that commits after the early check makes the
        guard match nothing.

        Args:
            id_column: ``"edge_id"`` or ``"action_id"``.
            entity_id: The row's id.
            revision: The ``revision`` read at the start of the call.
            epoch_fingerprint: The fingerprint the early read fetched, or
                ``None`` when no expectation was given.

        Returns:
            The ``WHERE`` clause and the parameters for its placeholders.

        """
        guard = f"{id_column} = ? AND revision = ?"
        params: tuple[object, ...] = (entity_id, revision)
        if epoch_fingerprint is not None:
            guard = f"{guard} AND {RESTORE_EPOCH_FINGERPRINT_SQL} = ?"
            params = (*params, RESTORE_EPOCH_METADATA_KEY, epoch_fingerprint)
        return guard, params

    async def invalidate_edge(
        self,
        edge_id: str,
        valid_until: str,
        *,
        expected_revision: RevisionToken | None = None,
    ) -> EdgeRecord:
        """Close an edge's valid-time interval at the given instant.

        Sets the edge's ``valid_until`` to ``valid_until``, marking the end
        of the window during which the relation is considered true in the
        world. Like :meth:`invalidate_thought`, this is a deterministic,
        valid-time-only operation:

        * It is **not** a delete — the edge row remains stored and
          retrievable; only the valid-time upper bound changes.
        * It performs **no** similarity search, automatic invalidation, or
          model inference of any kind.
        * It is **idempotent**: invalidating with the same ``valid_until``
          twice converges to the same stored value. Repeating the stored
          instant, in any spelling that normalizes to it, changes no column,
          so it bumps no ``revision``, appends no journal entry and leaves a
          held token valid (as for any :meth:`update_edge` that changes
          nothing).

        **A token held across calls (opt-in).** With ``expected_revision`` the
        call is refused with
        :class:`~engrava.domain.exceptions.StaleDataError` if the edge's
        ``revision`` moved (or ``engrava restore`` completed) since the token was
        read. The token is checked at this method's first read, before the
        interval ordering, which depends on the stored row, and is then
        forwarded to :meth:`update_edge`, whose own check and epoch-atomic guard
        catch a change between the two reads and the write. The malformed-token
        and malformed-``valid_until`` refusals are argument checks and come
        first, in that order.

        Args:
            edge_id: UUID of the edge to invalidate.
            valid_until: ISO-8601 instant at which the relation stops being
                valid. Stored as the edge's ``valid_until`` bound.
            expected_revision: Keyword-only. A token from
                :meth:`get_edge_versioned` for this edge. ``None`` (the
                default) skips the check.

        Returns:
            The updated edge record.

        Raises:
            InvalidRevisionTokenError: If ``expected_revision`` is malformed,
                has an unknown version prefix, or was issued for another
                entity type or another id. Raised before anything is read.
            EdgeNotFoundError: If the edge does not exist (also a
                ``ValueError``, so a handler for that type still catches it).
            ValueError: If ``valid_until`` is not a
                valid ISO-8601 timestamp, or ``valid_until`` is earlier than the
                edge's existing ``valid_from`` (an inverted validity interval),
                or either bound has no UTC form within the supported
                ``datetime`` range.
            StaleDataError: If the guarded write matches no row (see
                :meth:`update_edge`, which this delegates to), or, with
                ``expected_revision``, the token's revision or restore epoch
                is not the current one.
            MalformedRestoreEpochError: With ``expected_revision``, if the
                stored restore epoch is not a non-negative integer.
            WriteContentionError: The guarded write could not proceed because
                the connection reported lock contention.

        """
        return await self._lifecycle.invalidate_edge(
            edge_id=edge_id,
            valid_until=valid_until,
            expected_revision=expected_revision,
        )

    async def get_edge_versioned(self, edge_id: str) -> Versioned[EdgeRecord] | None:
        """Retrieve an edge by its ID, together with a token for the version read.

        The caller-held half of optimistic concurrency, for edges: keep the
        token, and pass it back as ``expected_revision`` to a later
        :meth:`update_edge` or :meth:`invalidate_edge` on this edge. The write
        is then refused with :class:`~engrava.domain.exceptions.StaleDataError`
        if the edge's ``revision`` moved in between. See
        :meth:`get_thought_versioned` for what the token is.

        This reads one edge by id; ``get_edges`` and ``list_edges`` return
        lists. Like them it runs no retrieval hook and
        buffers no access. The row, the restore epoch and the token's revision
        are read in one statement, so they come from one snapshot.

        Args:
            edge_id: UUID of the edge.

        Returns:
            The record and its token, or ``None`` if the edge is not found.

        Raises:
            MalformedRestoreEpochError: If the edge exists and the stored
                restore epoch is not a non-negative integer.
            CorruptRecordError: If the edge's stored ``metadata_json`` cannot be decoded.

        """
        read = await self._get_row_versioned("edge", edge_id)
        if read is None:
            return None
        token = encode_revision_token(
            epoch=read.epoch,
            entity="edge",
            entity_id=read.row["edge_id"],
            revision=int(read.row["revision"]),
        )
        return Versioned(record=_row_to_edge(read.row, codec=self._payload_codec), token=token)

    async def get_edges(
        self,
        thought_id: str,
        *,
        direction: str = "BOTH",
        limit: int | None = None,
    ) -> list[EdgeRecord]:
        """Retrieve edges connected to a thought.

        Args:
            thought_id: UUID of the thought.
            direction: 'IN', 'OUT', or 'BOTH'.
            limit: If given, bound the result to this many edges at the SQL
                layer, keeping the highest-``weight`` ones first; edges of
                equal weight are ordered by ``edge_id`` descending, so, given
                non-``NULL`` ids, which of them survive the bound is the same on
                every call. Must be
                an ``int`` that is ``>= 0`` (not a ``bool``); ``0`` returns an
                empty list.
                ``None`` (the default) returns every matching edge, unordered;
                callers that need the complete adjacency (e.g. checking every
                existing connection before creating a new one) must keep
                passing ``None``; only pass a bound where the caller's own
                contract is already "the top-N most relevant neighbours", not
                "all of them".

        Returns:
            List of matching edge records. Ordered by ``weight`` descending,
            then ``edge_id`` descending, when ``limit`` is given, otherwise in
            storage order.

        Raises:
            TypeError: If ``limit`` is a ``bool`` or is not an ``int``.
                ``bool`` is rejected even though it subclasses ``int``: it is
                never a meaningful edge count, only a type mismatch a type
                checker would miss.
            ValueError: If ``limit`` is negative or above 9223372036854775807
                (SQLite's largest integer).
            CorruptRecordError: If an edge's stored ``metadata_json`` cannot become its metadata.

        """
        if limit is not None:
            require_non_negative_bound("limit", limit)

        columns = await self._edge_select_list()
        if direction == "OUT":
            sql = f"SELECT {columns} FROM edge WHERE from_thought_id = ?"  # noqa: S608 -- columns come from the schema
            params: list[object] = [thought_id]
        elif direction == "IN":
            sql = f"SELECT {columns} FROM edge WHERE to_thought_id = ?"  # noqa: S608 -- columns come from the schema
            params = [thought_id]
        else:
            sql = f"SELECT {columns} FROM edge WHERE from_thought_id = ? OR to_thought_id = ?"  # noqa: S608 -- columns come from the schema
            params = [thought_id, thought_id]

        if limit is not None:
            sql += " ORDER BY weight DESC, edge_id DESC LIMIT ?"
            params.append(limit)

        cursor = await self._db.execute(sql, params)
        rows = await cursor.fetchall()
        return [_row_to_edge(r, codec=self._payload_codec) for r in rows]

    async def _read_edge_row_for_delete(
        self, edge_id: str, expectation: DecodedRevisionToken
    ) -> tuple[dict[str, object], str]:
        """Read the edge row a conditional delete starts from, applying the early check.

        The edge counterpart of :meth:`_read_thought_row_for_delete`: the row
        and the restore epoch come from one statement, read inside the
        transaction the delete holds, whether journaling is on or not, and an
        absent edge is stale, not "not found". The epoch columns ride along
        under private names and are dropped from the returned row, so the
        journal's before image is the edge row and nothing else.

        Args:
            edge_id: UUID of the edge.
            expectation: The decoded ``expected_revision``.

        Returns:
            The edge row as a mapping, and the fingerprint of the stored epoch
            the read saw (to be bound into the guarded ``DELETE``).

        Raises:
            StaleDataError: If the edge is absent, or the token's epoch or
                revision is not the current one.
            MalformedRestoreEpochError: If the edge exists and the stored
                restore epoch is not a non-negative integer.

        """
        read = await self._get_row_versioned("edge", edge_id)
        if read is None:
            raise StaleDataError(
                entity_type="EdgeRecord",
                entity_id=edge_id,
                expected_version=expectation.revision,
            )
        self._require_current_version(
            expectation, read, entity_type="EdgeRecord", entity_id=edge_id
        )
        row = read.row
        before = {name: row[name] for name in row.keys() if not name.startswith("_epoch_")}  # noqa: SIM118 -- a sqlite3.Row, not a dict
        return before, read.fingerprint

    def _edge_before_image(
        self, row: aiosqlite.Row | Mapping[str, object]
    ) -> tuple[dict[str, object], tuple[str, ...]]:
        """Build the journal's raw before-image of an edge row, free of stored payload text.

        The image is the row as stored (every column, the epoch columns a
        conditional read adds left out), with ``metadata_json`` as text. A
        ``metadata_json`` that is damaged (see :func:`_read_stored_payloads`) is
        journaled as ``"{}"`` and named in the second part of the result, so the
        journal never keeps text engrava could not read, nor an invalid UTF-8
        byte the journal could not store.

        Args:
            row: The edge row, as ``_get_edge_row`` or ``_read_edge_row_for_delete``
                returned it.

        Returns:
            The image, and the damaged columns (empty or ``("metadata_json",)``).

        """
        names = [name for name in row.keys() if not name.startswith("_epoch_")]  # noqa: SIM118 -- a sqlite3.Row iterates values, not keys
        image = {name: row[name] for name in names}
        raw = cast("str | bytes | None", image.get("metadata_json"))
        found = _read_stored_payloads(
            raw,
            None,
            codec=self._payload_codec,
            adapter=_EDGE_METADATA_ADAPTER,
            has_provenance=False,
        )
        if found.columns:
            image["metadata_json"] = "{}"
        elif isinstance(raw, bytes):
            image["metadata_json"] = _stored_text(raw, codec=self._payload_codec)
        return image, found.columns

    def _edge_delete_guard(
        self, edge_id: str, expectation: _DeleteExpectation | None
    ) -> tuple[str, tuple[object, ...]]:
        """Build the ``WHERE`` clause of an edge ``DELETE``, with its parameters.

        Without an expectation this is the row identity alone. With one, the
        same statement also requires the
        ``revision`` the token names and the stored restore epoch's
        fingerprint, so a restore (or any change to the stored value, a
        malformed one included) that commits after the early check makes the
        guard match nothing.

        Args:
            edge_id: UUID of the edge.
            expectation: The revision and epoch fingerprint a conditional
                delete requires, or ``None``.

        Returns:
            The ``WHERE`` clause and the parameters for its placeholders.

        """
        if expectation is None:
            return "edge_id = ?", (edge_id,)
        return (
            f"edge_id = ? AND revision = ? AND {RESTORE_EPOCH_FINGERPRINT_SQL} = ?",
            (
                edge_id,
                expectation.revision,
                RESTORE_EPOCH_METADATA_KEY,
                expectation.epoch_fingerprint,
            ),
        )

    async def _refuse_an_edge_that_moved(
        self,
        edge_id: str,
        guard: str,
        guard_params: tuple[object, ...],
        expectation: _DeleteExpectation | None,
        *,
        deleted: bool,
    ) -> bool:
        """Tell an edge that moved from a trigger veto, after a guarded ``DELETE`` removed nothing.

        The edge counterpart of :meth:`_refuse_a_thought_that_moved`. Returns
        ``False`` at once for an unconditional delete and for one that removed
        a row. Otherwise it asks whether the very predicate the ``DELETE`` used
        still matches a row: if it does, nothing moved and a trigger vetoed
        the delete, and this returns ``True``; if it does not, the edge is gone
        or its ``revision`` or restore epoch changed, and the caller's token is
        stale. Asked inside the delete's savepoint, before anything is rolled
        back, so the answer is about the state the guard saw.

        Args:
            edge_id: UUID of the edge.
            guard: The ``WHERE`` clause the ``DELETE`` used.
            guard_params: The parameters for its placeholders.
            expectation: What the conditional delete required, or ``None`` for
                an unconditional delete.
            deleted: Whether the ``DELETE`` removed a row.

        Returns:
            ``True`` when a conditional delete removed nothing and the guard
            still matches, which is a trigger veto: the caller undoes the
            trigger's writes. ``False`` otherwise.

        Raises:
            StaleDataError: If no row matches the guard any more.

        """
        if expectation is None or deleted:
            return False
        cursor = await self._db.execute(
            f"SELECT 1 FROM edge WHERE {guard}",  # noqa: S608 -- the guard is SQL this module builds; every value is bound
            guard_params,
        )
        if await cursor.fetchone() is None:
            raise StaleDataError(
                entity_type="EdgeRecord",
                entity_id=edge_id,
                expected_version=expectation.revision,
            )
        return True

    async def delete_edge(
        self, edge_id: str, *, expected_revision: RevisionToken | None = None
    ) -> bool:
        """Delete an edge by its ID.

        **The write lock is taken before the before-image is read, not
        after.** This call opens its own ``BEGIN IMMEDIATE`` first (unless a
        transaction is already open), so a concurrent holder of the write
        lock is waited out first, and only then does this call read the
        before-image the journal records, instead of a snapshot taken
        before that wait, which could carry a since-superseded before-image.
        Without ``expected_revision`` there is no ``revision`` guard here to
        preserve: a delete then has nothing to compare a stale read against,
        only a row to remove, so reading fresh is a pure correctness
        improvement. A failure while reading the before-image rolls back a
        transaction this call itself opened, never a caller's, via
        :meth:`_rollback_self_opened_transaction`.

        **The delete and its journal entry are then a further failure-atomic
        unit**, via :meth:`_write_readback_savepoint`. This call commits
        only when its own ``DELETE`` actually removed a row; on a missing
        id, or on a failure reading the before-image, it rolls back only a
        transaction it opened itself, exactly like :meth:`delete_thought`;
        it never commits a caller's already-open transaction for a call that
        deleted nothing.

        **A delete that removed nothing rolls back to that savepoint on both
        forms**, as :meth:`delete_thought` does: an id that names no edge, or
        a ``BEFORE DELETE`` trigger that writes and then vetoes the delete
        (``RAISE(IGNORE)``). What the trigger wrote is undone, inside a
        caller's transaction too, where the savepoint's release alone would
        leave it for the caller's commit. With no trigger and no row the
        rollback undoes nothing, and the caller's own pending writes are
        untouched. Nothing is journaled.

        **A token held across calls (opt-in).** ``expected_revision`` is a
        token for this edge: the edge is deleted only if it is still the
        version that token names. The row and the restore epoch are read in
        one statement inside the transaction this call holds (whether
        journaling is on or not), and the ``DELETE`` itself repeats the
        ``revision`` and the epoch in its ``WHERE`` clause. The order of
        refusals is fixed: a token that cannot belong to this call
        (:class:`~engrava.domain.exceptions.InvalidRevisionTokenError`) is
        refused before anything is read or opened; then an edge that is
        absent, or whose ``revision`` or restore epoch is not the token's,
        raises :class:`~engrava.domain.exceptions.StaleDataError`. **With an
        expectation an absent edge is stale, not ``False``:** the row the
        caller holds is gone. Nothing is deleted or journaled when a delete
        is refused, and a transaction this call opened is rolled back (a
        caller's own is left as it was). The one outcome that is not an error
        is a ``BEFORE DELETE`` trigger vetoing the delete (``RAISE(IGNORE)``)
        while the edge is still at the token's revision and epoch: nothing
        moved and the token is still valid, so ``StaleDataError`` ("read
        again and retry") could never succeed; the call returns ``False``, as
        an unconditional delete does. Without ``expected_revision`` none of
        the token checks apply.

        Args:
            edge_id: UUID of the edge to delete.
            expected_revision: Keyword-only. A token from
                :meth:`get_edge_versioned` for this edge. ``None`` (the
                default) skips the check.

        Returns:
            True if the edge was deleted. False if it was not found (without
            ``expected_revision`` only), or if a trigger vetoed the delete
            (with ``expected_revision``, only while the edge is still at the
            token's revision and the restore epoch is unchanged). The
            trigger's own writes are undone on both forms, inside a caller's
            transaction too.

        Raises:
            InvalidRevisionTokenError: If ``expected_revision`` is malformed,
                has an unknown version prefix, or was issued for another
                entity type or another id. Raised before anything is read.
            StaleDataError: With ``expected_revision``, if the edge is absent
                or its ``revision`` or restore epoch is not the token's, at
                the initial read or when the guarded ``DELETE`` runs (a stored
                epoch that turns malformed after the initial read is stale
                too). Nothing is deleted when it is raised.
            MalformedRestoreEpochError: With ``expected_revision``, if the
                edge exists and the stored restore epoch is not a
                non-negative integer at the initial read.
            ConnectionQuarantinedError: When the connection has been
                quarantined (checked after the token is decoded and before the
                lock, on both forms).

        """
        expectation = self._decode_entity_token(expected_revision, entity="edge", entity_id=edge_id)
        self._ensure_connection_usable()
        async with self._write_lock:
            # Sampled before anything below touches the connection — same
            # ownership test as delete_thought.
            opened_transaction = not self._db.in_transaction
            recovery = self._new_recovery()
            try:
                # Taken before the read, not after it — see this method's
                # docstring. Inside the try, not before it, and settled: a
                # cancellation delivered while this BEGIN is still queued on
                # the worker waits for it, so the ``except`` below sees the
                # transaction it opened and rolls it back, not leaves it open.
                if opened_transaction:
                    await self._run_settled(
                        recovery,
                        lambda: self._db.execute("BEGIN IMMEDIATE"),
                        unit="delete_edge",
                        what="BEGIN",
                    )

                before_row: aiosqlite.Row | dict[str, object] | None
                delete_expectation: _DeleteExpectation | None = None
                if expectation is None:
                    before_row = (
                        await self._get_edge_row(edge_id) if self._journal is not None else None
                    )
                else:
                    # An expectation reads the row and the epoch whether or
                    # not journaling is on, in this transaction, and refuses
                    # an absent or moved row here, before anything is
                    # deleted or journaled. The same read is the journal's
                    # before image.
                    before_row, epoch_fingerprint = await self._read_edge_row_for_delete(
                        edge_id, expectation
                    )
                    delete_expectation = _DeleteExpectation(
                        revision=expectation.revision, epoch_fingerprint=epoch_fingerprint
                    )
                guard, guard_params = self._edge_delete_guard(edge_id, delete_expectation)

                async with self._write_readback_savepoint("delete_edge", begin="IMMEDIATE"):
                    cursor = await self._db.execute(
                        f"DELETE FROM edge WHERE {guard}",  # noqa: S608 -- the guard is SQL this module builds; every value is bound
                        guard_params,
                    )
                    deleted = cursor.rowcount > 0
                    # Asked inside this savepoint, before anything is rolled
                    # back, so it sees the state the guard saw. It raises for a
                    # moved edge; every other delete that removed nothing is
                    # rolled back below, so the flag it returns is not needed.
                    await self._refuse_an_edge_that_moved(
                        edge_id, guard, guard_params, delete_expectation, deleted=deleted
                    )
                    if not deleted:
                        # A delete that removed nothing: a trigger's veto, or an
                        # id that names no edge, with or without an expectation.
                        # Undo what a trigger wrote before the savepoint is
                        # released, as _delete_thought_atomic does. Inside a
                        # caller's transaction the release alone would leave the
                        # trigger's rows in it for the caller's commit. With no
                        # trigger and no row the rollback undoes nothing.
                        await self._db.execute("ROLLBACK TO delete_edge")

                    if deleted and self._journal is not None and before_row is not None:
                        image, damaged = self._edge_before_image(before_row)
                        delta: dict[str, object] = {"before": image, "after": None}
                        if damaged:
                            delta["damaged_columns"] = list(damaged)
                        await self._journal.append(
                            mutation_type="DELETE_EDGE",
                            target_id=edge_id,
                            delta=delta,
                        )
            except BaseException as exc:
                await self._rollback_self_opened_transaction(
                    opened_transaction=opened_transaction, exc=exc, recovery=recovery
                )
                raise

            # `deleted` is False when the id never matched a row: nothing was
            # written.
            await self._commit_if_written(
                wrote_anything=deleted, opened_transaction=opened_transaction
            )
        return deleted

    async def list_edges(
        self,
        *,
        edge_type: EdgeType | None = None,
        source: KnowledgeSource | None = None,
        filters: MetadataFilter | None = None,
        endpoint_filters: MetadataFilter | None = None,
        limit: int = 5000,
        offset: int = 0,
    ) -> list[EdgeRecord]:
        """List edges matching optional filters.

        Edge-metadata filtering reuses the same typed
        :class:`~engrava.domain.models.filters.MetadataFilter` machinery as
        thought-metadata filtering, pointed at the edge ``metadata_json`` column.
        It is a **query capability, not a security boundary** — it enforces
        nothing and is bypassable.

        Args:
            edge_type: If given, restrict to this edge type.
            source: If given, restrict to this knowledge source.
            filters: Optional
                :class:`~engrava.domain.models.filters.MetadataFilter` — an
                ``AND`` of typed field predicates over the edge ``metadata_json``
                column (e.g. ``FieldPredicate("$.subtype", FieldOp.EQ,
                "supports")``). ``None`` (or an empty filter) leaves the result
                unchanged. Inherits the shipped semantics verbatim: JSONPath
                ``$`` / ``$.key`` / ``$[0]`` only, operators EQ and IN only,
                AND-conjunction, a 250-predicate cap. Edges whose
                ``metadata_json`` is malformed JSON never match a non-empty
                filter (the predicate is ``json_valid``-guarded).
            endpoint_filters: Optional
                :class:`~engrava.domain.models.filters.MetadataFilter` over the
                edge's **endpoints** — an edge is kept only when *both* the
                source and target thought exist and each one's own
                ``metadata_json`` matches the predicate (compiled once per
                endpoint and checked via ``EXISTS``). ``None`` (or an empty
                filter) leaves the result unchanged. Only the endpoint's
                metadata is consulted — its expiry, lifecycle and visibility
                are not. An endpoint whose ``metadata_json`` is malformed JSON
                never matches a non-empty filter (``json_valid``-guarded, same
                as ``filters``).
            limit: Maximum number of edges to return. An ``int`` that is
                ``>= 0`` (not a ``bool``); ``0`` returns an empty list.
            offset: Number of edges to skip, applied with ``limit`` after
                every filter. An ``int`` that is ``>= 0`` (not a ``bool``);
                ``0`` starts at the first page.

        Returns:
            List of matching edge records, ordered by ``created_cycle`` DESC,
            then ``edge_id`` DESC (given non-``NULL`` edge ids, consecutive
            pages partition the filtered edges with no gap or overlap while
            they and their order do not change between calls).

        Raises:
            TypeError: If ``limit`` or ``offset`` is a ``bool`` or not an
                ``int``.
            ValueError: If ``limit`` or ``offset`` is negative or above 9223372036854775807
                (SQLite's largest integer).
            CorruptRecordError: If an edge on the page cannot be decoded, as :meth:`get_edges`.

        """
        require_non_negative_bound("limit", limit)
        require_non_negative_bound("offset", offset)

        clauses: list[str] = []
        params: list[object] = []

        if edge_type is not None:
            clauses.append("edge_type = ?")
            params.append(str(edge_type))
        if source is not None:
            clauses.append("source = ?")
            params.append(str(source))

        # Metadata filtering reuses the generic json_extract predicate
        # machinery, pointed at the edge ``metadata_json`` column. Edges have no
        # visibility axis, so ``visibility=None``. A None / empty filter
        # contributes nothing, leaving the query path unchanged; the whole
        # predicate is json_valid-guarded, so a malformed metadata row is
        # non-matching for a non-empty filter.
        metadata_clause = compile_effective_predicate(filters, None, column="metadata_json")
        if metadata_clause is not None:
            fragment, metadata_params = metadata_clause
            clauses.append(fragment)
            params.extend(metadata_params)

        # Endpoint filtering: the same predicate, compiled once per endpoint
        # alias and checked via EXISTS against the thought table, so an edge
        # is kept only when BOTH endpoints resolve to a thought whose own
        # metadata matches -- an edge with one matching and one non-matching
        # endpoint (or a missing endpoint, e.g. a referentially-orphaned row)
        # is excluded by either EXISTS clause alone.
        from_clause = compile_effective_predicate(endpoint_filters, None, column="f.metadata_json")
        if from_clause is not None:
            from_fragment, from_params = from_clause
            clauses.append(
                "EXISTS (SELECT 1 FROM thought f "  # noqa: S608
                f"WHERE f.thought_id = edge.from_thought_id AND {from_fragment})"
            )
            params.extend(from_params)
        to_clause = compile_effective_predicate(endpoint_filters, None, column="t2.metadata_json")
        if to_clause is not None:
            to_fragment, to_params = to_clause
            clauses.append(
                "EXISTS (SELECT 1 FROM thought t2 "  # noqa: S608
                f"WHERE t2.thought_id = edge.to_thought_id AND {to_fragment})"
            )
            params.extend(to_params)

        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        columns = await self._edge_select_list()
        sql = (
            f"SELECT {columns} FROM edge{where} "  # noqa: S608
            "ORDER BY created_cycle DESC, edge_id DESC LIMIT ? OFFSET ?"
        )
        params.extend([limit, offset])
        cursor = await self._db.execute(sql, params)
        rows = await cursor.fetchall()
        return [_row_to_edge(r, codec=self._payload_codec) for r in rows]

    async def thought_exists_by_source(
        self,
        *,
        source: str,
        thought_type_value: str,
        filters: MetadataFilter | None = None,
    ) -> bool:
        """Check whether any thought with an exact source and thought_type exists.

        Not an O(1) index lookup: the schema indexes ``thought(thought_type)``
        but not ``thought(source)``, so this scans every row of the matched
        ``thought_type`` for the ``source`` filter — O(number of rows of that
        type), not O(1). Called per cluster in ``_create_reflections``, so
        the cost scales with the REFLECTION count on a store with many of
        them.

        Args:
            source: Exact ``source`` field value to match.
            thought_type_value: ``thought_type`` enum string (e.g.
                ``"REFLECTION"``).
            filters: Optional
                :class:`~engrava.domain.models.filters.MetadataFilter` over the
                thought's own ``metadata`` (the same predicate
                ``list_thoughts(filters=...)`` takes). Only a thought that passes
                it counts, so a thought in another scope does not stand in for
                this one. ``None`` (or an empty filter) leaves the check
                unchanged. A row whose ``metadata_json`` is malformed JSON never
                matches a non-empty filter.

        Returns:
            ``True`` if at least one matching thought exists.

        Examples:
            >>> exists = await store.thought_exists_by_source(
            ...     source="dreaming:abc123",
            ...     thought_type_value="REFLECTION",
            ... )  # doctest: +SKIP

        """
        clauses = ["thought_type = ?", "source = ?"]
        params: list[object] = [thought_type_value, source]
        metadata_clause = compile_effective_predicate(filters, None, column="metadata_json")
        if metadata_clause is not None:
            fragment, metadata_params = metadata_clause
            clauses.append(fragment)
            params.extend(metadata_params)
        cursor = await self._db.execute(
            f"SELECT thought_id FROM thought WHERE {' AND '.join(clauses)} LIMIT 1",  # noqa: S608
            params,
        )
        return await cursor.fetchone() is not None

    async def consolidated_source_statuses(self, reflection_id: str) -> list[str]:
        """Return the lifecycle statuses of a REFLECTION's source thoughts.

        Resolves the ``CONSOLIDATED_FROM`` edges leaving ``reflection_id``
        and returns the ``lifecycle_status`` of each source thought, using a
        single indexed join rather than a per-edge lookup. A REFLECTION has no
        ``ACTIVE`` source when this list is non-empty and contains none; the orphan
        sweep also treats a source in another scope as not live.

        Args:
            reflection_id: UUID of the REFLECTION whose sources to inspect.

        Returns:
            One lifecycle-status string per resolvable source thought, in no
            particular order. Empty when the REFLECTION has no
            ``CONSOLIDATED_FROM`` edges (or none resolve to a live thought
            row).

        """
        cursor = await self._db.execute(
            "SELECT t.lifecycle_status AS lifecycle_status "
            "FROM edge e "
            "JOIN thought t ON e.to_thought_id = t.thought_id "
            "WHERE e.from_thought_id = ? AND e.edge_type = 'CONSOLIDATED_FROM'",
            (reflection_id,),
        )
        rows = await cursor.fetchall()
        return [str(row["lifecycle_status"]) for row in rows]

    async def reflections_consolidated_from(self, source_id: str) -> list[str]:
        """Return REFLECTION ids that were consolidated from a source thought.

        Resolves the inbound ``CONSOLIDATED_FROM`` edges of ``source_id`` and
        keeps only the parents whose ``thought_type`` is ``REFLECTION``. Used
        by the re-bind path to find the syntheses that must be refreshed when
        a member's embedding changes.

        Args:
            source_id: UUID of the source thought.

        Returns:
            Distinct REFLECTION ids that consolidated ``source_id`` as a
            member. Empty when the source belongs to no REFLECTION.

        """
        # ``CROSS JOIN`` fixes the order: SQLite never reorders it, so the loop
        # starts at ``edge`` (``idx_edge_type_to`` seeks the inbound edges of one
        # source) and probes ``thought`` by primary key once per edge. A plain
        # ``JOIN`` leaves the order to the planner, and a store never analysed
        # (this engine runs no ``ANALYZE``) makes it start at the covering
        # ``(thought_type, thought_id, ...)`` index instead and probe ``edge``
        # once per REFLECTION, a cost that grows with the number of them.
        cursor = await self._db.execute(
            "SELECT DISTINCT t.thought_id AS thought_id "
            "FROM edge e "
            "CROSS JOIN thought t ON e.from_thought_id = t.thought_id "
            "WHERE e.to_thought_id = ? AND e.edge_type = 'CONSOLIDATED_FROM' "
            "AND t.thought_type = 'REFLECTION'",
            (source_id,),
        )
        rows = await cursor.fetchall()
        return [str(row["thought_id"]) for row in rows]

    async def consolidated_member_ids(self, reflection_id: str) -> list[str]:
        """Return the source-thought ids a REFLECTION was consolidated from.

        Args:
            reflection_id: UUID of the REFLECTION.

        Returns:
            The ``to_thought_id`` of each ``CONSOLIDATED_FROM`` edge leaving
            ``reflection_id``. Empty when the REFLECTION has no such edges.

        """
        cursor = await self._db.execute(
            "SELECT to_thought_id FROM edge "
            "WHERE from_thought_id = ? AND edge_type = 'CONSOLIDATED_FROM'",
            (reflection_id,),
        )
        rows = await cursor.fetchall()
        return [str(row["to_thought_id"]) for row in rows]

    async def _consolidated_member_scope_states(
        self, reflection_id: str
    ) -> list[tuple[str, str, ScopeKey]]:
        """Return each source thought of a REFLECTION with its lifecycle status and scope key.

        The scope-aware counterpart of :meth:`consolidated_source_statuses` and
        :meth:`consolidated_member_ids`, in one indexed join: a REFLECTION lives in
        one scope, and a source counts toward it only while it sits there.

        Args:
            reflection_id: UUID of the REFLECTION.

        Returns:
            ``(thought_id, lifecycle_status, scope_key)`` for each ``CONSOLIDATED_FROM``
            edge leaving ``reflection_id`` whose target row exists; empty when there
            is none. The scope key is the one the decoded ``metadata_json`` of the source
            has (the same decoder as :meth:`scope_partitions` uses), never a value SQLite
            extracted.

        Raises:
            CorruptRecordError: If a source's ``metadata_json`` cannot become metadata;
                it names that source.

        """
        codec = await self._database_codec()
        document = metadata_transport("t.metadata_json", utf8=codec == _PAYLOAD_CODECS["UTF-8"])
        cursor = await self._db.execute(
            "SELECT t.thought_id AS thought_id, t.lifecycle_status AS lifecycle_status, "  # noqa: S608
            f"{document} AS metadata_json "
            "FROM edge e JOIN thought t ON e.to_thought_id = t.thought_id "
            "WHERE e.from_thought_id = ? AND e.edge_type = 'CONSOLIDATED_FROM'",
            (reflection_id,),
        )
        return [
            (
                str(row["thought_id"]),
                str(row["lifecycle_status"]),
                _checked_scope_key(str(row["thought_id"]), row["metadata_json"], codec=codec),
            )
            for row in await cursor.fetchall()
        ]

    async def _refuse_damaged_scope_documents(self, reflection_ids: Sequence[str]) -> None:
        """Raise for a REFLECTION, or a source of one, whose ``metadata_json`` cannot be read.

        The orphan sweep and the centroid rebind decode the scope of each REFLECTION and
        of each of its sources (:meth:`_scope_key_of_thought_id`,
        :meth:`_consolidated_member_scope_states`), and both write between those reads.
        Each calls this first, over every REFLECTION it will visit, so a damaged document
        refuses the whole unit before its first write. A source shared by several
        REFLECTIONs is checked once.

        Args:
            reflection_ids: The REFLECTIONs the caller is about to visit.

        Raises:
            CorruptRecordError: If a document cannot become metadata; it names a thought
                that holds one and never the stored text.

        """
        codec = await self._database_codec()
        document = metadata_transport("t.metadata_json", utf8=codec == _PAYLOAD_CODECS["UTF-8"])
        ids = list(dict.fromkeys(reflection_ids))
        checked: set[str] = set()
        for start in range(0, len(ids), _SCOPE_CHECK_CHUNK):
            chunk = ids[start : start + _SCOPE_CHECK_CHUNK]
            marks = ", ".join("?" for _ in chunk)
            cursor = await self._db.execute(
                f"SELECT t.thought_id AS thought_id, {document} AS metadata_json "  # noqa: S608
                f"FROM thought t WHERE t.thought_id IN ({marks}) "
                f"UNION SELECT t.thought_id, {document} "
                "FROM edge e JOIN thought t ON e.to_thought_id = t.thought_id "
                f"WHERE e.edge_type = 'CONSOLIDATED_FROM' AND e.from_thought_id IN ({marks}) "
                "ORDER BY thought_id",
                [*chunk, *chunk],
            )
            for row in await cursor.fetchall():
                thought_id = str(row["thought_id"])
                if thought_id not in checked:
                    checked.add(thought_id)
                    found = _read_stored_payloads(
                        row["metadata_json"], None, codec=codec, has_provenance=False
                    )
                    _refuse_if_damaged("thought", thought_id, found)

    async def _scope_key_of_thought_id(self, thought_id: str) -> ScopeKey | None:
        """Return the scope partition key of one thought's current ``metadata_json``.

        Args:
            thought_id: UUID of the thought.

        Returns:
            The key the decoded ``metadata_json`` has (see
            :meth:`_consolidated_member_scope_states`), or ``None`` when no such
            thought exists.

        Raises:
            CorruptRecordError: If the thought's ``metadata_json`` cannot become metadata.

        """
        codec = await self._database_codec()
        document = metadata_transport("metadata_json", utf8=codec == _PAYLOAD_CODECS["UTF-8"])
        cursor = await self._db.execute(
            f"SELECT {document} AS metadata_json FROM thought WHERE thought_id = ?",  # noqa: S608
            (thought_id,),
        )
        row = await cursor.fetchone()
        return (
            None
            if row is None
            else _checked_scope_key(thought_id, row["metadata_json"], codec=codec)
        )

    # ------------------------------------------------------------------
    # Auto-embed helper
    # ------------------------------------------------------------------

    def _on_auto_embed_failure(self, thought_id: str, exc: Exception) -> NoReturn:
        """Surface an auto-embed provider failure, never silently.

        What is certain regardless of caller: the embedding was not
        produced. What happens to the thought row itself is two
        independent questions.

        **Is the row durable yet?** If this call does not own the
        outermost transaction — nested inside a caller's own
        ``suspend_auto_commit()`` window — nothing is durable yet, on any
        path. The outermost window's exit decides — if the caller catches
        this and that outer window exits cleanly, the rows commit (for a
        batch, every row it inserted, see :meth:`bulk_store`); uncaught,
        they roll back. This holds for every path, single-item and batch
        alike.

        If this call does own the outermost transaction, the path
        decides:

        * ``create_thought`` and ``update_thought`` have already
          committed by the time this runs, so the failure cannot undo
          them.
        * Called from :meth:`_batch_embed_thoughts` on its own (a
          standalone ``bulk_store``), the insert loop has already
          finished, but the whole batch (inserts plus the trailing embed
          call) shares one transaction, so this failure rolls the
          *entire* batch back instead — every row in it, this one
          included — and none of them persist.

        **What is left behind?** Determined by the path, and only
        meaningful for whatever actually committed: ``create_thought``
        leaves no embedding row at all. ``update_thought`` (only reached
        here when ``essence``/``content`` changed) leaves any embedding
        the row already had in place — if the update committed, that
        embedding is now stale against the new content, and the row is
        still findable by vector search against that outdated vector; if
        the row had no embedding before, it still has none, and remains
        unfindable by vector search. If the update instead rolled back —
        only possible when this call is nested inside a caller's own window
        and the caller lets the failure escape it — the durable state
        reverts to whatever existed when that *outermost* window opened,
        not merely to what this call itself started from: an earlier write
        to the same thought inside the same window is undone right along
        with it. If the thought was created inside that same window, it no
        longer exists at all afterward — there is nothing to be "left
        behind". If it already existed before the window opened, it
        reverts to that pre-window state, and the retained embedding
        matches it only if it already did: an earlier update on the same
        thought, before this window ever opened, whose own re-embed failed
        can already have left that pre-window state stale, and this
        rollback neither detects nor repairs that. A standalone
        ``bulk_store``'s rollback leaves nothing behind at all.

        See ``docs/api-reference.md``'s ``bulk_store`` and
        ``EmbeddingGenerationError`` entries for the fuller treatment. This
        handler makes the certain half of that outcome visible either way:
        it always emits a ``WARNING`` naming the thought id and the
        provider error's type — never its message — then either re-raises
        the provider's own exception (the default) or, under
        ``require_embedding=True``, raises a typed
        :class:`EmbeddingGenerationError` — the opt-in fail-fast.

        Args:
            thought_id: UUID of the thought whose embedding failed.
            exc: The exception raised by the embedding provider, or the
                :class:`VectorDimensionMismatchError` the store raised for the
                vector the provider returned.

        Raises:
            EmbeddingGenerationError: When ``require_embedding`` is ``True``.
            Exception: The provider's original exception otherwise.

        """
        logger.warning(
            "Auto-embed failed for thought %s: %s. The embedding was not "
            "produced. Whether the thought row survives, and in what "
            "state, depends on the call that raised this and its "
            "surrounding transaction — see docs/api-reference.md for the "
            "specific outcomes.",
            thought_id,
            _exception_type_name(exc),
        )
        if self._require_embedding:
            raise EmbeddingGenerationError(thought_id, _exception_text(exc)) from exc
        raise exc

    async def _auto_embed_thought(self, thought: ThoughtRecord) -> None:
        """Generate and store an embedding for a thought via the provider.

        Builds the embed payload via :func:`_build_embed_input` (which drops a
        prefix-redundant ``essence`` to avoid double-counting the opening),
        embeds it via the configured provider, and persists the vector —
        but only if the thought's stored ``essence``/``content`` still match
        what was just embedded (see "Staleness" below).

        An ``Exception`` that escapes the guarded call to
        :func:`_embed_document` below is never silent: it is routed through
        :meth:`_on_auto_embed_failure`, which logs a ``WARNING`` naming the
        thought and the provider error's type, then re-raises the provider
        error (default) or a typed :class:`EmbeddingGenerationError` (when
        ``require_embedding=True``). A vector the store refuses because its
        width differs from the dimension the store declares
        (:class:`VectorDimensionMismatchError` from :meth:`store_embedding`)
        takes the same route; nothing is stored for it.
        That guarantee is scoped to these two calls, not to provider failures
        in general: ``provider.model_name`` is read afterward, outside the
        ``try``/``except``, to pass to :meth:`store_embedding`, so a
        provider whose ``model_name`` property raises skips the routing
        entirely regardless of ``require_embedding`` or exception type — no
        ``WARNING``, no :class:`EmbeddingGenerationError`. A
        ``BaseException`` that is not an ``Exception`` raised *from inside*
        the guarded call — :class:`asyncio.CancelledError` is the one that
        matters in practice — is also not caught by the ``except Exception``
        here, so it skips the routing too: no ``WARNING`` is logged and it
        is never normalised into :class:`EmbeddingGenerationError`. Either
        way it still propagates, so it is not swallowed, only unlogged and
        untyped.
        Whether the thought row is durable yet depends on whether this
        call owns the outermost transaction: on its own, the insert or
        update has already committed by the time this runs, so the
        failure cannot undo it; nested inside the caller's own
        ``suspend_auto_commit()`` window, nothing is durable yet — that
        window's exit decides. What is left behind is path-specific: a
        fresh ``create_thought`` leaves no embedding row at all, so the
        row stays unfindable by vector search; an ``update_thought``
        leaves any embedding the row already had in place — stale and
        still findable by vector search only if the row had one before
        and the update committed.

        **Staleness.** The provider call above is a slow, arbitrary network
        round trip made *outside* :attr:`_write_lock` (see the call sites in
        :meth:`update_thought` and :meth:`_finish_create_thought`), so by the
        time it returns, an unrelated later write may already have changed
        this same thought's ``essence``/``content`` — or deleted the row
        outright — and installed its own, newer vector. Installing this
        call's vector unconditionally would silently overwrite that newer
        vector with one computed from now-superseded content, even though
        the durable text and FTS index already reflect the later write.
        Guarded against here, atomically with the install: immediately
        before calling :meth:`store_embedding`, the thought's *current*
        stored ``essence``/``content`` are re-read under :attr:`_write_lock`
        and compared against what was actually embedded above. A mismatch —
        including the row no longer existing — means this completion is
        stale: it is dropped silently rather than installed, on the
        assumption that either the later write already triggered its own,
        current auto-embed, or (if it did not, e.g. a metadata-only write)
        the vector already in place is the one that write left there, which
        is correct for its content. Comparing content rather than a revision
        counter also covers thought-id reuse after a delete: the *content*
        only matches when it is genuinely the same content — installing in
        that case is correct, not stale, because the vector this call computed
        is valid for whatever row currently holds that content.

        Args:
            thought: The thought to embed.

        Raises:
            EmbeddingGenerationError: When embedding fails, or the store
                refuses the vector's width, and ``require_embedding`` is
                ``True``.
            VectorDimensionMismatchError: When the store refuses the vector's
                width and ``require_embedding`` is ``False``.

        """
        provider = self._embedding_provider
        if provider is None:
            return  # pragma: no cover
        text = _build_embed_input(thought.essence, thought.content)

        try:
            vector = await _embed_document(provider, text)
        except CorruptRecordError:
            # The provider is user code and may read the store: a damaged record it meets
            # is a store-integrity error, never a provider failure.
            raise
        except Exception as exc:  # noqa: BLE001 -- provider may raise any type; re-raised in handler
            self._on_auto_embed_failure(thought.thought_id, exc)

        model_name = provider.model_name
        async with self._write_lock:
            current_row = await self._get_thought_row(thought.thought_id)
            if (
                current_row is None
                or current_row["essence"] != thought.essence
                or current_row["content"] != thought.content
            ):
                logger.debug(
                    "Dropping stale auto-embed completion for %s: essence/content "
                    "changed (or the row was deleted) since this embed was scheduled.",
                    thought.thought_id,
                )
                return
            try:
                await self.store_embedding(
                    thought.thought_id,
                    vector,
                    model_name=model_name,
                )
            except VectorDimensionMismatchError as exc:
                self._on_auto_embed_failure(thought.thought_id, exc)

    async def _rebind_after_write(self, source_id: str) -> None:
        """Rebind the centroids that depend on a member whose write has already succeeded.

        The follow-up of :meth:`update_thought`, like the cadence auto-cleanup: the call it
        rides on has stored its write, so a rebind that meets a damaged REFLECTION or member
        is reported as one WARNING naming the record, instead of
        raised. The text is the error's fixed message (kind, id, columns, cause types), with
        no stored text and no ``exc_info``. :meth:`_rebind_consolidated_reflections`, called
        as a unit of its own, raises.

        Args:
            source_id: UUID of the member whose re-embed step ran.

        """
        try:
            await self._rebind_consolidated_reflections(source_id)
        except CorruptRecordError as error:
            logger.warning("centroid rebind of consolidated reflections skipped: %s", str(error))

    async def _rebind_consolidated_reflections(self, source_id: str) -> int:
        """Recompute the centroids of REFLECTIONs that summarize a source.

        Called after a source thought's essence or content changed and its
        re-embed step ran (a stale completion installs no vector). A REFLECTION is a synthesis
        bound to the live state of its cluster, so when a member's vector changes the
        REFLECTION's centroid must be recomputed from the current member vectors rather
        than stay frozen at its creation-time value. The recompute reuses the same
        deterministic rule as REFLECTION creation (:func:`compute_centroid`: the
        mean of the unit-normalized member vectors, scaled to unit length unless it is
        zero) and overwrites
        the centroid in place via
        the ``store_embedding`` upsert — no schema change, no model call.

        This is intentionally *not* invoked on metadata-only edits: it is
        called only from the essence/content re-embed branch of
        :meth:`update_thought`, so metadata/priority churn leaves dependent
        REFLECTION centroids untouched.

        **Only members in the REFLECTION's scope count.** A REFLECTION lives in
        one scope (``metadata["scope"]``; absent is the default scope), and a
        member that has since moved to another scope no longer feeds its
        centroid, whatever vector it now holds. When no member is left in scope
        the centroid stays as it is.

        **Same asynchronous-completion shape as the auto-embed above, closed
        differently.** Like :meth:`_auto_embed_thought`, this runs outside
        :attr:`_write_lock` (:meth:`update_thought` releases it before
        either call), so two members of the same REFLECTION updated close
        together can each trigger a rebind of that one REFLECTION
        concurrently. Unlike the provider call above, though, nothing here
        is slow, arbitrary network I/O — every step reading a member vector
        is a local, in-process database read — so each reflection's whole
        read-recompute-store span is wrapped in one :attr:`_write_lock`
        acquisition instead of using a captured-then-compared identity. That
        makes the span atomic with respect to every other guarded write,
        including a concurrent rebind of the same REFLECTION: whichever
        rebind actually runs always reads the member vectors as they stand
        at that moment, not a snapshot captured earlier, so there is no
        window in which an earlier-read, now-superseded centroid can land
        after a later one already installed a fresher vector.

        Args:
            source_id: UUID of the source thought that was just re-embedded.

        Returns:
            Number of REFLECTION centroids recomputed.

        Raises:
            CorruptRecordError: If a REFLECTION, or a member of one, has a
                ``metadata_json`` that cannot become metadata. Damage found by the
                initial check is raised before any centroid is replaced.
                :meth:`update_thought`, which runs this
                after its own write, reports it as a WARNING instead (see
                :meth:`_rebind_after_write`).

        """
        reflection_ids = await self.reflections_consolidated_from(source_id)
        if not reflection_ids:
            return 0

        # Read what the loop below reads, before its first write: each REFLECTION's
        # scope and the scope of each of its members, so a damaged one refuses the
        # whole rebind before any centroid is replaced. The loop reads them again, under
        # the lock, because the span must see the members as they stand when it runs.
        await self._refuse_damaged_scope_documents(reflection_ids)

        rebound = 0
        for reflection_id in reflection_ids:
            async with self._write_lock:
                reflection_scope = await self._scope_key_of_thought_id(reflection_id)
                if reflection_scope is None:
                    continue
                members = await self._consolidated_member_scope_states(reflection_id)
                member_vectors: list[list[float]] = []
                for member_id, _status, member_scope in members:
                    if member_scope != reflection_scope:
                        continue
                    embedding = await self.get_embedding(member_id)
                    if embedding is None:
                        continue
                    member_vectors.append(
                        list(struct.unpack(f"{embedding.dimension}f", embedding.vector_blob)),
                    )
                if not member_vectors:
                    continue
                centroid = compute_centroid(member_vectors)
                await self.store_embedding(
                    reflection_id,
                    centroid,
                    model_name=CENTROID_MODEL_NAME,
                )
                rebound += 1
        return rebound

    # ------------------------------------------------------------------
    # EmbeddingRecord CRUD
    # ------------------------------------------------------------------

    async def store_embedding(
        self,
        thought_id: str,
        vector: list[float],
        *,
        model_name: str = "all-MiniLM-L12-v2",
        embedding_id: str | None = None,
    ) -> EmbeddingRecord:
        """Persist an embedding vector for a thought.

        On first call, locks the embedding model in ``_metadata`` — atomically
        with this call's own write, so a first call that fails (wrong
        dimension, an invalid ``thought_id``) locks nothing. Subsequent calls
        verify the model matches the stored one.

        Args:
            thought_id: UUID of the thought that owns this embedding.
            vector: Embedding vector as a list of floats.
            model_name: Embedding model identifier.
            embedding_id: Optional explicit ID; generated if omitted.

        Returns:
            The persisted EmbeddingRecord.

        Raises:
            VectorDimensionMismatchError: When the store declares an embedding
                dimension (its vector backend's, else its provider's) and
                ``len(vector)`` differs from it. Checked first, for every
                ``model_name`` including the dreaming centroid tag, before the
                identity lock or any write, so nothing is written and no
                identity is stored. A store that declares no dimension (no
                vector backend, and a provider that is absent, exposes no
                public ``dimension`` or does not know it yet) skips this check
                for an ordinary embedding and leaves the width to the identity
                lock. A dreaming centroid is exempt from that lock, so on such a
                store it is compared with the width the store already holds
                (see :meth:`_stored_embedding_width`) and refused when it
                differs; with no stored width yet, it is accepted at any width.
            EmbeddingProviderContractError: Unchanged, when the provider's own
                ``dimension`` property raises it.
            EmbeddingModelMismatchError: When model_name, its dimension, or
                its document-prefix fingerprint does not match the one
                already stored in ``_metadata`` — checked on every call, not
                only the first.
            ConnectionQuarantinedError: When the base row write succeeds but
                the vec0 upsert fails and the resulting unwind cannot itself
                be trusted to have undone it cleanly (see
                :meth:`_write_readback_savepoint`).

        """
        async with self._write_lock:
            declared_dimension = self._declared_dimension_for_write()
            if declared_dimension is None and model_name == CENTROID_MODEL_NAME:
                # The centroid tag skips the identity lock, so with no declared
                # dimension nothing else would hold its width to the corpus's.
                declared_dimension = await self._stored_embedding_width()
            if declared_dimension is not None and len(vector) != declared_dimension:
                raise VectorDimensionMismatchError(
                    expected=declared_dimension,
                    actual=len(vector),
                    thought_id=thought_id,
                )
            eid = embedding_id or f"emb-{_uuid.uuid5(_uuid.NAMESPACE_URL, thought_id)}"
            dimension = len(vector)
            blob = struct.pack(f"{dimension}f", *vector)
            created_at = datetime.datetime.now(datetime.UTC).isoformat()

            # The identity lock, the base ``embedding`` row and the ``vec0``
            # upsert are one failure-atomic unit: without this, a first call
            # on an empty corpus that locked the model identity but then
            # failed its own base/vec0 write (a wrong-dimension vector, an
            # invalid owner) left that identity committed regardless — a
            # corrected retry would then fail verification against a corpus
            # identity no write had actually survived to justify. Passing
            # ``commit=False`` keeps the identity write itself inside this
            # same savepoint span, so it unwinds together with a rejected
            # base/vec0 write instead of outliving it; a wrong-dimension
            # vector or vec0 rejection after the base row already succeeded
            # unwinds the same way, leaving nothing pending in the
            # connection's open transaction for a later, unrelated commit to
            # publish. See :meth:`_write_readback_savepoint`.
            async with self._write_readback_savepoint("store_embedding", begin="IMMEDIATE"):
                await self._ensure_embedding_model_lock(model_name, dimension, commit=False)
                cursor = await self._db.execute(
                    "SELECT rowid FROM embedding WHERE embedding_id = ?",
                    (eid,),
                )
                existing_row = await cursor.fetchone()

                # The statements on ``embedding`` and the vector write that mirrors them
                # are one window: the backend counts the index as current afterwards only
                # if every change the table took was mirrored (see ``_vector_mirror``).
                async with self._vector_mirror():
                    rowid: int
                    if existing_row is None:
                        written = await self._db.execute(
                            "INSERT INTO embedding "
                            "(embedding_id, owner_type, owner_id, model_name, "
                            "dimension, vector_blob, created_at) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?)",
                            (eid, "THOUGHT", thought_id, model_name, dimension, blob, created_at),
                        )
                        cursor = await self._db.execute(
                            "SELECT rowid FROM embedding WHERE embedding_id = ?",
                            (eid,),
                        )
                        inserted_row = await cursor.fetchone()
                        if inserted_row is None:
                            msg = f"Embedding row missing after insert: {eid}"
                            raise RuntimeError(msg)
                        rowid = int(inserted_row["rowid"])
                    else:
                        rowid = int(existing_row["rowid"])
                        written = await self._db.execute(
                            "UPDATE embedding SET "
                            "owner_type = ?, owner_id = ?, model_name = ?, dimension = ?, "
                            "vector_blob = ?, created_at = ? "
                            "WHERE embedding_id = ?",
                            ("THOUGHT", thought_id, model_name, dimension, blob, created_at, eid),
                        )

                    # Keep the vec0 vector table in sync when a vector backend is
                    # active, with what the statement above actually wrote: a
                    # trigger of the caller's can veto the write (``RAISE(IGNORE)``),
                    # and then the table still holds the old vector, so the index
                    # must not take the new one. A rejection here (e.g. a
                    # wrong-dimension vector) is unwound together with the base row
                    # write above, by the savepoint this block is nested in.
                    if self._vector_backend is not None and written.rowcount == 1:
                        await self._vector_backend.upsert_embedding(
                            self._db,
                            rowid=rowid,
                            vector=vector,
                        )

            await self._maybe_commit()
        return EmbeddingRecord(
            embedding_id=eid,
            owner_type="THOUGHT",
            owner_id=thought_id,
            model_name=model_name,
            dimension=dimension,
            vector_blob=blob,
            created_at=created_at,
        )

    async def _delete_thought_children_explicit(self, thought_id: str) -> bool:
        """Delete a thought's edge / embedding / action rows without a cascade.

        ``ON DELETE CASCADE`` on these three tables only exists from the
        core-12 schema onward (``_migrate_core_v11_to_v12``); on an older
        schema a plain ``DELETE FROM thought`` leaves them behind, orphaned
        but intact. A dangling ``embedding`` row in particular is what let a
        later reconciliation pass (``sync_embeddings``) treat the thought as
        still live and restore its vector — the resurrection this deletion
        rule exists to close off. Every physical thought-delete path in the
        core (``delete_thought``, the TTL ``delete`` strategy, and hygiene GC)
        reaches this only through :meth:`_delete_thought_atomic`, which calls
        it right after the parent delete, so none of them
        depends on a cascade the database it is running against may not
        have.

        **The three deletes share one savepoint, not three independent
        statements.** A failure of any of them is handled as described under
        **Failure** below, instead of leaving the earlier deletes in an open
        transaction for a later write on this connection to commit. The
        savepoint's ``RELEASE`` runs inside the same guarded region as the
        deletes.

        The savepoint never starts the transaction: releasing a savepoint that
        started one commits it, which would commit ahead of
        :meth:`_delete_thought_atomic`'s own ``RELEASE``, the vector purge and
        the journal entry. So a transaction is opened first when
        :attr:`self._db.in_transaction <aiosqlite.Connection.in_transaction>`
        is not already ``True`` — the same check
        :meth:`_serialize_dedup_probe` uses — with ``BEGIN IMMEDIATE`` rather
        than a deferred ``BEGIN``, mirroring :meth:`_write_readback_savepoint`
        and :meth:`_delete_thought_atomic`, so the write lock is taken up
        front, through the busy handler. This method never commits.

        **Failure.** The savepoint is opened by :meth:`_open_write_unit` and
        released through :meth:`_Recovery.settle`, so a cancellation that lands
        while one of those statements is queued waits for it and unwinds from what
        ran. When a delete or the release raises and
        ``self._db.in_transaction`` is still true, the unwind issues
        ``ROLLBACK TO`` and ``RELEASE`` for the savepoint, and rolls back the
        transaction as well if this call opened it; a transaction the caller
        already held is left open. A ``RELEASE`` that completed has removed the
        savepoint, so no ``ROLLBACK TO`` is issued for it. When the transaction is
        no longer open -- a trigger using
        ``RAISE(ROLLBACK, ...)`` ends the whole transaction, the savepoint and
        any earlier work of the caller's in it included — the exception is
        re-raised with nothing to unwind. If an unwind statement fails, this
        method calls :meth:`_quarantine_connection` instead of guessing at a
        consistent state; one that completes while the caller is cancelled is not
        a failure.

        Args:
            thought_id: UUID of the thought whose children are being removed.

        Returns:
            ``True`` if the connection's own change counter is higher after
            the three deletes than it was before them, ``False`` otherwise.
            This is not the same as "one of the three rowcounts is nonzero":
            a ``BEFORE DELETE`` trigger on any of the three tables can insert
            a row of its own (an audit entry, say) and then veto its own
            statement with ``RAISE(IGNORE)``, leaving every rowcount at zero
            while that insert is still applied. It is also independent of
            whether the *parent* thought existed — a schema (or connection)
            without FK enforcement can carry an orphaned child for a
            ``thought_id`` that was never a live thought at all, and sweeping
            that orphan is itself a real write :meth:`_delete_thought_atomic`
            must account for even when it reports the parent as not deleted.

        Raises:
            aiosqlite.Error: Propagated from any of the three deletes (e.g. a
                trigger that raises).
            asyncio.CancelledError: Propagated when this call is cancelled,
                including a cancellation that lands during the unwind, which
                is raised in preference to an ordinary error being unwound (an
                original ``KeyboardInterrupt`` or ``SystemExit`` propagates as
                itself).
            ConnectionQuarantinedError: From this store's next guarded call
                after the connection was quarantined. This call itself
                raises the original failure (or the cancellation, or a second
                interrupt raised by an unwind statement).

        """
        recovery = self._new_recovery()
        opened_transaction = not self._db.in_transaction
        await self._open_write_unit(
            "delete_thought_children",
            begin="IMMEDIATE",
            opened_transaction=opened_transaction,
            recovery=recovery,
        )
        released = False
        try:
            # `total_changes` (not each cursor's own `rowcount`) is what
            # actually answers "did this write anything": a `BEFORE DELETE`
            # trigger on any of these three tables can insert an audit row
            # of its own and then veto its own statement with
            # `RAISE(IGNORE)`, which leaves that insert applied while the
            # vetoed delete's rowcount is zero. `rowcount` cannot see the
            # trigger's write; `total_changes` counts it.
            changes_before = self._db.total_changes
            await self._db.execute(
                "DELETE FROM edge WHERE from_thought_id = ? OR to_thought_id = ?",
                (thought_id, thought_id),
            )
            await self._db.execute(
                "DELETE FROM embedding WHERE owner_id = ?",
                (thought_id,),
            )
            await self._db.execute(
                "DELETE FROM action WHERE source_thought_id = ?",
                (thought_id,),
            )
            wrote_anything = self._db.total_changes > changes_before
            # The release lives INSIDE this guarded region, deliberately —
            # not after it — so that a failure or cancellation delivered
            # while awaiting it reaches the unwind below.
            settled = await recovery.settle(
                lambda: self._db.execute("RELEASE delete_thought_children")
            )
            released = settled.completed
            await self._conclude_statement(settled, unit="delete_thought_children", what="RELEASE")
        # ``except BaseException`` (not ``Exception``) so a cancellation
        # landing anywhere in the block above — mid-delete or during the
        # release itself — also reaches the unwind below before it
        # propagates.
        except BaseException as exc:
            await self._unwind_savepoint(
                recovery,
                exc,
                "delete_thought_children",
                opened_transaction=opened_transaction,
                released=released,
            )
            raise
        # No ``else`` branch: the release is the last statement inside the
        # ``try`` above, and reaching here means it already succeeded. Never
        # a commit on any path — the parent delete has already run by the time
        # this runs (see ``_delete_thought_atomic``), which still has its own
        # ``RELEASE`` to issue, and the original caller (``delete_thought`` /
        # ``cleanup_expired`` / hygiene GC) still has the vector purge and
        # the journal entry to write before its own ``_maybe_commit()``
        # decides when any of it becomes durable.
        return wrote_anything

    def _thought_delete_guard(
        self, thought_id: str, expectation: _DeleteExpectation | None
    ) -> tuple[str, tuple[object, ...]]:
        """Build the ``WHERE`` clause of the parent ``DELETE``, with its parameters.

        Without an expectation this is the row identity alone. With one, the
        clause is the one a guarded
        thought write uses: the identity, the ``revision`` the token names and
        the stored restore epoch's fingerprint.

        Args:
            thought_id: UUID of the thought.
            expectation: The revision and epoch fingerprint a conditional
                delete requires, or ``None``.

        Returns:
            The ``WHERE`` clause and the parameters for its placeholders.

        """
        if expectation is None:
            return "thought_id = ?", (thought_id,)
        return self._thought_write_guard(
            thought_id, expectation.revision, expectation.epoch_fingerprint
        )

    async def _refuse_a_thought_that_moved(
        self,
        thought_id: str,
        guard: str,
        guard_params: tuple[object, ...],
        expectation: _DeleteExpectation | None,
        *,
        deleted: bool,
    ) -> None:
        """Tell a row that moved from a trigger veto, after a guarded ``DELETE`` removed nothing.

        Returns at once for an unconditional delete and for one that removed a
        row. Otherwise the question is whether the very predicate the
        ``DELETE`` used still matches a row. If it does, nothing moved and the
        token is still valid, so a trigger vetoed the delete and this returns.
        If it does not, the row is gone or its ``revision`` or restore epoch
        changed, and the caller's token is stale.

        The caller asks this inside the delete's savepoint and before it rolls
        that savepoint back or sweeps children, so the answer is about the
        state the guard saw. After a rollback to the savepoint, a write that
        made the guard miss (made on this connection, by a trigger or a seam)
        would be undone, and the mismatch would look like a veto.

        Args:
            thought_id: UUID of the thought.
            guard: The ``WHERE`` clause the ``DELETE`` used.
            guard_params: The parameters for its placeholders.
            expectation: What the conditional delete required, or ``None`` for
                an unconditional delete.
            deleted: Whether the ``DELETE`` removed a row.

        Raises:
            StaleDataError: If no row matches the guard any more.

        """
        if expectation is None or deleted:
            return
        cursor = await self._db.execute(
            f"SELECT 1 FROM thought WHERE {guard}",  # noqa: S608 -- the guard is SQL this module builds; every value is bound
            guard_params,
        )
        if await cursor.fetchone() is None:
            raise StaleDataError(
                entity_type="ThoughtRecord",
                entity_id=thought_id,
                expected_version=expectation.revision,
            )

    async def _collect_fed_reflections(
        self, sources_sql: str, sources_params: Sequence[object]
    ) -> dict[str, tuple[str, ...]]:
        """Collect the ACTIVE REFLECTIONs that were consolidated from the thoughts a delete targets.

        Call it **before** the delete: the ``CONSOLIDATED_FROM`` edges that name
        the REFLECTIONs go with the deleted thought's children. A REFLECTION of
        any scope, created by dreaming or through the API, is collected when it
        has an edge to one of the targeted thoughts and is ``ACTIVE`` now. A pure
        read.

        Args:
            sources_sql: A ``SELECT`` of one column that yields the ids of the
                thoughts the delete targets (``SELECT ?`` for a single id).
            sources_params: The values bound to the placeholders of
                ``sources_sql``.

        Returns:
            Each such REFLECTION's id, in id order, mapped to the targeted
            thoughts it was consolidated from, also in id order. Empty when
            none is fed by them.

        """
        cursor = await self._db.execute(
            "SELECT e.from_thought_id AS reflection_id, e.to_thought_id AS source_id "  # noqa: S608 -- sources_sql is SQL this package builds; every value is bound
            "FROM edge e CROSS JOIN thought r ON r.thought_id = e.from_thought_id "
            "WHERE e.edge_type = 'CONSOLIDATED_FROM' "
            "AND r.thought_type = 'REFLECTION' AND r.lifecycle_status = 'ACTIVE' "
            f"AND e.to_thought_id IN ({sources_sql}) "
            "ORDER BY e.from_thought_id, e.to_thought_id",
            tuple(sources_params),
        )
        sources_by_reflection: dict[str, list[str]] = {}
        for row in await cursor.fetchall():
            sources_by_reflection.setdefault(str(row["reflection_id"]), []).append(
                str(row["source_id"])
            )
        return {
            reflection_id: tuple(source_ids)
            for reflection_id, source_ids in sources_by_reflection.items()
        }

    @staticmethod
    def _is_active_and_unprotected(row: aiosqlite.Row, protected_priorities: Sequence[str]) -> bool:
        """Report whether a stored thought row is ACTIVE and neither pinned nor protected.

        Reads the ``lifecycle_status``, ``pinned`` and ``priority`` columns of the
        row itself, never a mapped record: a store whose row mapper drops
        ``pinned`` must not lose a stored pin.

        Args:
            row: A raw ``thought`` row, as :meth:`_get_thought_row` returns it.
            protected_priorities: Priority values that protect a thought.

        Returns:
            ``True`` when the row is ``ACTIVE``, not pinned and not of a protected
            priority.

        """
        keys = row.keys()
        pinned = row["pinned"] if "pinned" in keys else 0
        return bool(
            row["lifecycle_status"] == LifecycleStatus.ACTIVE.value
            and not pinned
            and row["priority"] not in protected_priorities
        )

    async def _any_thought_gone(self, thought_ids: Sequence[str]) -> bool:
        """Report whether at least one of the thoughts no longer has a row.

        Args:
            thought_ids: UUIDs of the thoughts to look for.

        Returns:
            ``True`` as soon as one of them has no ``thought`` row.

        """
        for thought_id in thought_ids:
            cursor = await self._db.execute(
                "SELECT 1 FROM thought WHERE thought_id = ?", (thought_id,)
            )
            if await cursor.fetchone() is None:
                return True
        return False

    async def _retire_fed_reflections(
        self,
        fed: Mapping[str, tuple[str, ...]],
        *,
        protected_priorities: Sequence[str] | None = None,
    ) -> str | None:
        """Retire the REFLECTIONs a hard delete fed, after the delete removed its rows.

        The one implementation behind every hard-delete path: the single
        delete (:meth:`_delete_thought_atomic`) and ``engrava gc`` both
        collect with :meth:`_collect_fed_reflections` before they delete and
        call this after. For each collected REFLECTION with at least one
        targeted thought actually gone, it re-reads the row and skips one that
        is no longer ``ACTIVE`` or that is pinned or of a protected priority
        now (the columns of the row, not a mapped record). It then flips the
        row ``ACTIVE -> ARCHIVED`` in SQL: ``updated_at`` is restamped,
        ``revision`` rises by one (while the result fits a signed 64-bit integer), and,
        when journaling is on, an
        ``UPDATE_THOUGHT`` entry is appended with the ``before`` image read
        before the flip and the ``after`` image read back from the row. Nothing
        is committed, no hook fires, and the REFLECTION's content, excerpts,
        ``consolidated_from`` and vector stay: this is retirement, not erasure.

        A flip that matches no row is re-read. A REFLECTION that is still
        ``ACTIVE`` and unprotected was refused by a trigger (``RAISE(IGNORE)``):
        this stops at once and returns its id, so the caller can roll back the
        whole unit, the delete included. A REFLECTION that left ``ACTIVE`` or
        became protected meanwhile is skipped.

        Args:
            fed: The REFLECTIONs collected before the delete, as
                :meth:`_collect_fed_reflections` returns them.
            protected_priorities: Priority values that protect a REFLECTION.
                ``None`` uses the store's hygiene policy, or the policy
                defaults when the store has none.

        Returns:
            ``None`` when every collected REFLECTION was retired or skipped; the
            id of the first REFLECTION whose retirement a trigger refused.

        A REFLECTION with a damaged stored payload is retired like any other: the
        flip never touches the payload columns, and with journaling on both
        images read the damaged column as empty and the entry lists it under
        ``damaged_columns``, as a delete's before-image does.

        Raises:
            ThoughtNotFoundError: With journaling on, if a retired REFLECTION has no
                row when its ``after`` image is read back. The caller's unit is
                unwound.

        """
        if not fed:
            return None
        protected_priorities = self._reflection_protected_priorities(protected_priorities)
        for reflection_id, source_ids in fed.items():
            row = await self._reflection_row_to_retire(
                reflection_id, source_ids, protected_priorities
            )
            if row is None:
                continue
            # Each REFLECTION's flip, read-back and journal entry are one
            # failure-atomic unit, as for every journaled write: a failed append
            # unwinds the flip, and the caller's unit unwinds the delete.
            async with self._write_readback_savepoint("retire_fed_reflection", begin="IMMEDIATE"):
                cursor = await self._db.execute(
                    "UPDATE thought SET lifecycle_status = ?, updated_at = ?, "
                    "revision = revision + 1 "
                    "WHERE thought_id = ? AND lifecycle_status = ?",
                    (
                        LifecycleStatus.ARCHIVED.value,
                        datetime.datetime.now(datetime.UTC).isoformat(),
                        reflection_id,
                        LifecycleStatus.ACTIVE.value,
                    ),
                )
                if cursor.rowcount == 0:
                    current = await self._get_thought_row(reflection_id)
                    if current is not None and self._is_active_and_unprotected(
                        current, protected_priorities
                    ):
                        return reflection_id
                    continue
                if self._journal is not None:
                    after_row = await self._get_thought_row(reflection_id)
                    if after_row is None:
                        raise ThoughtNotFoundError(reflection_id)
                    before_image, before_damaged = self._journal_image(row)
                    after_image, after_damaged = self._journal_image(after_row)
                    delta: dict[str, object] = {"before": before_image, "after": after_image}
                    damaged = tuple(dict.fromkeys((*before_damaged, *after_damaged)))
                    if damaged:
                        delta["damaged_columns"] = list(damaged)
                    await self._journal.append(
                        mutation_type="UPDATE_THOUGHT", target_id=reflection_id, delta=delta
                    )
        return None

    def _reflection_protected_priorities(self, given: Sequence[str] | None) -> Sequence[str]:
        """Resolve the priorities that protect a REFLECTION from retirement.

        Args:
            given: A set the caller resolved itself (``engrava gc``), or ``None``.

        Returns:
            ``given`` when there is one, else the store's hygiene policy's
            ``protected_priorities``, else the policy defaults.

        """
        if given is not None:
            return given
        policy = self._hygiene_policy
        if policy is None:
            from engrava.config import (  # noqa: PLC0415 -- deferred: the config module imports this one
                HygienePolicyConfig as _HygienePolicyConfig,
            )

            policy = _HygienePolicyConfig()
        return policy.protected_priorities

    async def _reflection_row_to_retire(
        self, reflection_id: str, source_ids: Sequence[str], protected_priorities: Sequence[str]
    ) -> aiosqlite.Row | None:
        """Re-read a collected REFLECTION and say whether this delete retires it now.

        Args:
            reflection_id: UUID of the collected REFLECTION.
            source_ids: The targeted thoughts it was consolidated from.
            protected_priorities: Priority values that protect a REFLECTION.

        Returns:
            The raw row, read now, when at least one source is gone and the row is
            still ``ACTIVE`` and neither pinned nor of a protected priority;
            otherwise ``None``.

        """
        if not await self._any_thought_gone(source_ids):
            return None
        row = await self._get_thought_row(reflection_id)
        if row is None or not self._is_active_and_unprotected(row, protected_priorities):
            return None
        return row

    def _journal_image(self, row: aiosqlite.Row) -> tuple[dict[str, object], tuple[str, ...]]:
        """Build a thought's journal image from a raw row, the way a delete builds its before-image.

        A payload column that cannot be decoded reads as empty, so a damaged
        record can be journaled without any text the store could not read.

        Args:
            row: A raw ``thought`` row, as :meth:`_get_thought_row` returns it.

        Returns:
            The record as JSON, and the damaged payload columns (empty when none).

        """
        view_row, damaged = self._repair_view(row, self._row_payloads(row))
        return self._row_to_thought(view_row).model_dump(mode="json"), damaged

    async def _delete_thought_atomic(
        self, thought_id: str, *, expectation: _DeleteExpectation | None = None
    ) -> _DeleteAtomicResult:
        """Delete a thought and its children inside one savepoint.

        The parent delete comes first, inside the savepoint that also covers
        :meth:`_delete_thought_children_explicit`'s deletes of the edge,
        embedding and action rows. The parent goes first so that a
        ``BEFORE DELETE`` trigger on ``thought`` runs before this method has
        deleted any child.
        The child deletes are explicit, not left to ``ON DELETE CASCADE``,
        because a schema older than core 12 has no cascade and a connection
        with ``PRAGMA foreign_keys`` off does not apply one.

        A ``DELETE`` that reports no row deleted cannot say why, so the method
        first reads, inside the savepoint, whether the row exists. When this call
        opens the transaction it uses ``BEGIN IMMEDIATE``, so the write lock is
        taken up front, before that read.

        When nothing raises there are three outcomes:

        * The row existed and the parent ``DELETE`` reported a row deleted: the
          child deletes run and the savepoint is released.
        * The row did not exist: the child deletes run anyway, and
          ``deleted`` is ``False``.
        * The row existed and the parent ``DELETE`` reported no row deleted:
          the savepoint is rolled back and the child deletes do not run, so
          the row and its children are as they were, and ``deleted`` is
          ``False``. A transaction this call opened is rolled back as well.

        With an ``expectation`` (a conditional ``delete_thought``) the parent
        ``DELETE`` also requires the row's ``revision`` and the stored restore
        epoch to be what the caller's token named, so a row that moved after
        the caller's early check is not deleted. When that ``DELETE`` removes
        no row, the same predicate is evaluated once more, still inside this
        savepoint and before anything is rolled back or swept, so it sees the
        state the guard saw: if it no longer matches (the row is gone, or its
        ``revision`` or epoch moved) the call raises
        :class:`~engrava.domain.exceptions.StaleDataError`; if it still
        matches, nothing moved and a trigger vetoed the delete, which is
        reported exactly as an unconditional veto is (the third outcome above).
        A refusal never reaches the child sweep. Callers that delete without
        an expectation pass none and see the behaviour above.

        **REFLECTIONs the thought fed are retired in the same unit.** Before the
        parent ``DELETE`` the method collects the ``ACTIVE`` REFLECTIONs with a
        ``CONSOLIDATED_FROM`` edge to the thought
        (:meth:`_collect_fed_reflections`), because the edges go with the
        children. After a ``DELETE`` that removed the row it retires them
        (:meth:`_retire_fed_reflections`): each unprotected one is archived and
        journaled inside this savepoint, so ``wrote_anything`` counts it. A
        retirement that a trigger refuses is reported like a vetoed parent
        ``DELETE``: the savepoint is rolled back (and a transaction this call
        opened with it), the children stay attached, and ``deleted`` is
        ``False``. A delete that removed nothing, or that raised, retires
        nothing.

        Quarantine and cancellation handling wrap
        :meth:`_delete_thought_children_explicit`'s rather than duplicating
        it: if that call already quarantined the connection while unwinding
        its own (nested) savepoint, ``self._db`` is now the terminal
        ``_QuarantinedConnection`` proxy, and touching it again — even just
        reading ``.in_transaction`` — raises
        :class:`ConnectionQuarantinedError`, which would silently replace the
        real error (an ``asyncio.CancelledError``, in the race that provokes
        this) with that one. So ``self._connection_quarantined`` — a plain
        flag on ``self``, never proxied — is checked *first*, before
        ``self._db`` is touched at all, and the original error is left to
        propagate unchanged when it is already set.

        Args:
            thought_id: UUID of the thought to delete, along with its
                edge / embedding / action rows.
            expectation: Keyword-only. The revision and epoch fingerprint a
                conditional delete requires of the row, or ``None`` (the
                default) for an unconditional delete.

        Returns:
            A :class:`_DeleteAtomicResult`. Its ``deleted`` is ``True`` if a
            thought row was deleted, ``False`` if no row matched
            ``thought_id``, or a row matched but the delete removed nothing
            (a ``RAISE(IGNORE)`` trigger, for one), or the row was removed
            but a trigger refused the retirement of a REFLECTION it fed. In
            all these cases the caller must treat this exactly like "nothing
            was deleted": no vector purge, no journal append. Its
            ``wrote_anything`` is
            ``True`` if ``total_changes`` rose across the parent delete and
            the child sweep. Callers use it to decide whether they have
            anything of their own left to commit; ``deleted`` alone is not
            that signal (see the class docstring). A parent delete that matches
            no row although the row existed rolls its own savepoint all the
            way back, so a write a trigger made along the way does not make
            this ``True``.

        Raises:
            StaleDataError: With an ``expectation``, when the parent
                ``DELETE`` removed no row and the row is absent or its
                ``revision`` or restore epoch is no longer the expected one.
                Nothing is deleted or swept, and this savepoint is unwound
                first.
            aiosqlite.Error: Propagated from the parent delete or any of the
                three child deletes (e.g. a trigger that raises), once this
                savepoint's own unwind (if one was needed) has completed.
            asyncio.CancelledError: Propagated on cancellation, in
                preference to an ordinary error an unwind it interrupted was
                trying to recover from (an original ``KeyboardInterrupt`` or
                ``SystemExit`` propagates as itself).
            ConnectionQuarantinedError: On this store's *next* guarded call,
                after an unwind attempt (here, or inside
                :meth:`_delete_thought_children_explicit`) itself failed and
                a consistent state could not be proven.

        """
        recovery = self._new_recovery()
        opened_transaction = not self._db.in_transaction
        await self._open_write_unit(
            "delete_thought_atomic",
            begin="IMMEDIATE",
            opened_transaction=opened_transaction,
            recovery=recovery,
        )
        released = False
        try:
            # Read inside this savepoint, immediately before the parent
            # DELETE, so a DELETE that matches no row can be told apart from
            # a ``thought_id`` that does not exist — see the docstring.
            existence_cursor = await self._db.execute(
                "SELECT 1 FROM thought WHERE thought_id = ?", (thought_id,)
            )
            existed_before = await existence_cursor.fetchone() is not None

            # Collected before the parent DELETE, because the edges that name
            # these REFLECTIONs go with the thought's children.
            fed = (
                await self._collect_fed_reflections("SELECT ?", (thought_id,))
                if existed_before
                else {}
            )

            guard, guard_params = self._thought_delete_guard(thought_id, expectation)
            changes_before = self._db.total_changes
            cursor = await self._db.execute(
                f"DELETE FROM thought WHERE {guard}",  # noqa: S608 -- the guard is SQL this module builds; every value is bound
                guard_params,
            )
            deleted = cursor.rowcount > 0

            # Asked here, inside this savepoint and before the rollback or the
            # sweep below -- see the helper for why that placement.
            await self._refuse_a_thought_that_moved(
                thought_id, guard, guard_params, expectation, deleted=deleted
            )

            # Retirement runs only for a row the parent DELETE removed, and
            # after it: a trigger on ``thought`` saw every REFLECTION as it was.
            # A REFLECTION a trigger refuses to retire vetoes the delete, which
            # then takes the rollback branch below, as a vetoed parent DELETE does.
            deleted = deleted and await self._retire_fed_reflections(fed) is None

            if deleted or not existed_before:
                # Either the parent delete actually succeeded, or
                # ``thought_id`` never matched a row at all: sweep any
                # orphaned edge / embedding / action rows a schema without a
                # cascade could still be carrying. That sweep can itself
                # write real rows even when ``deleted`` is ``False`` — see
                # _DeleteAtomicResult — so its own report is folded in here
                # rather than assumed away. Folded in via ``total_changes``
                # over both statements together, not the child call's return
                # OR'd onto ``deleted``: a trigger anywhere in this span
                # (the parent delete or any of the three child deletes) can
                # write a real row and still veto its own statement with
                # ``RAISE(IGNORE)``, which leaves every rowcount involved at
                # zero. ``total_changes`` counts that write; rowcount cannot.
                await self._delete_thought_children_explicit(thought_id)
                settled = await recovery.settle(
                    lambda: self._db.execute("RELEASE delete_thought_atomic")
                )
                released = settled.completed
                await self._conclude_statement(
                    settled, unit="delete_thought_atomic", what="RELEASE"
                )
                # Sampled last, after the ``RELEASE`` -- not before it. See
                # ``update_edge`` for why: this connection's own
                # ``total_changes`` can lag a write by one further
                # SAVEPOINT-class statement on an FTS-backed table, and
                # ``RELEASE`` is one such statement. Reading it only now
                # means nothing this branch did (the parent delete, the
                # child sweep, and this release) can land uncounted.
                wrote_anything = self._db.total_changes > changes_before
            else:
                # existed_before and not deleted: the row was there and the
                # DELETE still matched zero rows, or a REFLECTION's retirement
                # was refused by a trigger and vetoed the delete. Roll the
                # savepoint back instead of sweeping the children: this
                # discards the DELETE and any write made inside this savepoint
                # since it began (e.g. an audit insert by a trigger), so
                # ``wrote_anything`` is ``False`` here, and skipping the sweep
                # is what keeps the parent's children attached to it.
                wrote_anything = False
                await self._run_settled(
                    recovery,
                    lambda: self._db.execute("ROLLBACK TO delete_thought_atomic"),
                    unit="delete_thought_atomic",
                    what="ROLLBACK TO",
                )
                settled = await recovery.settle(
                    lambda: self._db.execute("RELEASE delete_thought_atomic")
                )
                released = settled.completed
                await self._conclude_statement(
                    settled, unit="delete_thought_atomic", what="RELEASE"
                )
                if opened_transaction:
                    # This call opened the outer transaction (sampled via
                    # ``opened_transaction`` before anything below it ran),
                    # and nothing durable happened inside it
                    # — the parent row is unchanged and the children were
                    # never swept. Ending it here — rather than trusting a
                    # caller to do it — is what keeps a delete that removed nothing from
                    # being indistinguishable, to a second connection, from a
                    # still-open write reservation. This call must not depend
                    # on which caller it came from to end a transaction it
                    # opened itself. A rollback, not a commit — there is
                    # nothing of ours to preserve, and a transaction we opened
                    # ourselves cannot be carrying a caller's pending work for
                    # a commit to risk instead.
                    await self._run_settled(
                        recovery,
                        self._db.rollback,
                        unit="delete_thought_atomic",
                        what="rollback",
                    )
        # ``except BaseException`` for the same reason
        # ``_delete_thought_children_explicit`` uses it: a cancellation must
        # reach the unwind below too, not just an ordinary ``Exception``.
        except BaseException as exc:
            # A connection the nested call already quarantined is left alone:
            # `self._db` is a terminal proxy, and touching it would replace
            # `exc` with ConnectionQuarantinedError instead of propagating it.
            # A RAISE(ROLLBACK) trigger -- on `thought` itself, or propagated up
            # from the nested savepoint -- may also have ended the whole
            # transaction already; then nothing is left open to unwind.
            await self._unwind_savepoint(
                recovery,
                exc,
                "delete_thought_atomic",
                opened_transaction=opened_transaction,
                released=released,
            )
            raise
        return _DeleteAtomicResult(deleted=deleted, wrote_anything=wrote_anything)

    async def _embedding_rowid_for_thought(self, thought_id: str) -> int | None:
        """Resolve the ``embedding`` rowid backing a thought's vector, if any.

        Must be called *before* a thought delete cascades the ``embedding``
        row away, so the caller can subsequently purge the matching vec0
        vector (which the FK cascade cannot reach). Returns ``None`` when no
        vector backend is active (the numpy path needs no purge) or when the
        thought has no embedding, so the caller can skip the purge entirely.

        A thought can own several ``embedding`` rows; this returns the first one
        the lookup finds, and :meth:`_embedding_carrier_rowids` lists them all.

        Args:
            thought_id: UUID of the thought whose embedding rowid to resolve.

        Returns:
            The ``embedding`` rowid, or ``None`` if there is no vector backend
            or no embedding row for the thought.

        """
        if self._vector_backend is None:
            return None
        cursor = await self._db.execute(
            "SELECT rowid FROM embedding WHERE owner_type = 'THOUGHT' AND owner_id = ?",
            (thought_id,),
        )
        row = await cursor.fetchone()
        return int(row["rowid"]) if row is not None else None

    def _vector_mirror(self) -> contextlib.AbstractAsyncContextManager[None]:
        """Bracket the changes a write unit makes to ``embedding`` and mirrors into the index.

        Wrap the unit's statements on ``embedding`` and the vector writes that mirror them
        with ``async with self._vector_mirror():``, inside the unit's transaction. The
        backend then sets its mirrored count from the change count of ``embedding`` when the
        block ends, and only when every change the block made to the table was mirrored (see
        :meth:`SqliteVecSearchBackend.mirror_window`). A store without a vector backend
        gets a block that does nothing.

        Returns:
            An async context manager.

        """
        if self._vector_backend is None:
            return contextlib.nullcontext()
        return self._vector_backend.mirror_window(self._db)

    async def _embedding_carrier_rowids(self, thought_id: str) -> list[int]:
        """Resolve the rowids of every ``embedding`` row a thought owns.

        A thought can own several (``store_embedding`` accepts an ``embedding_id``,
        and each distinct one is its own row), and deleting the thought removes all
        of them. Call this *before* the delete, next to
        :meth:`_embedding_rowid_for_thought`, so that
        :meth:`_purge_other_carrier_vectors` can purge the vectors of the rows the
        delete removed. The rows are matched on ``owner_id`` alone, the way the
        delete removes them.

        Args:
            thought_id: UUID of the thought whose carriers to list.

        Returns:
            The rowids in ascending order; empty if there is no vector backend or no
            ``embedding`` row for the thought.

        """
        if self._vector_backend is None:
            return []
        cursor = await self._db.execute(
            "SELECT rowid FROM embedding WHERE owner_id = ? ORDER BY rowid",
            (thought_id,),
        )
        return [int(row["rowid"]) for row in await cursor.fetchall()]

    async def _purge_orphan_vector(self, rowid: int | None) -> None:
        """Remove a now-orphaned vec0 vector left behind by a thought delete.

        Paired with :meth:`_embedding_rowid_for_thought`: the numpy backend
        yields ``None`` (nothing to do), while an active sqlite-vec backend
        deletes the vec0 vector at ``rowid``, unless an ``embedding`` row still has
        that rowid (see :meth:`_purge_departed_vectors`).

        This is the seam a thought delete calls once, right after the delete, with the
        rowid :meth:`_embedding_rowid_for_thought` returned, whether or not there is one.

        Args:
            rowid: The vec0 rowid to delete, or ``None`` to no-op.

        """
        if self._vector_backend is None or rowid is None:
            return
        await self._purge_departed_vectors((rowid,))

    async def _purge_other_carrier_vectors(
        self, carrier_rowids: Sequence[int], *, handled: int | None
    ) -> None:
        """Remove the vec0 vectors of a deleted thought's other carriers.

        A thought delete calls :meth:`_purge_orphan_vector` for the one rowid
        :meth:`_embedding_rowid_for_thought` found; this removes the vectors of the
        rest of the rows listed by :meth:`_embedding_carrier_rowids`, in the same unit.

        Args:
            carrier_rowids: Every rowid the thought owned before the delete.
            handled: The rowid :meth:`_purge_orphan_vector` was given, which is not
                purged again.

        """
        await self._purge_departed_vectors([rowid for rowid in carrier_rowids if rowid != handled])

    async def _purge_departed_vectors(self, rowids: Sequence[int]) -> None:
        """Remove the vec0 vectors of those ``rowids`` that no ``embedding`` row has any more.

        Only a vector whose ``embedding`` row is gone is orphaned. A trigger of
        the caller's can move a thought's embedding to another thought while the delete
        runs, and then the row, and its vector, are still live; those are left alone.
        A tracked backend counts one mirrored change per vector removed, the same number
        of changes the delete made to ``embedding``. The check and the removal run in the
        delete's own unit.

        Args:
            rowids: Rowids that an ``embedding`` row had before the delete.

        """
        if self._vector_backend is None or not rowids:
            return
        remaining: set[int] = set()
        for first in range(0, len(rowids), _RESIDUE_LOOKUP_CHUNK):
            chunk = rowids[first : first + _RESIDUE_LOOKUP_CHUNK]
            cursor = await self._db.execute(
                f"SELECT rowid FROM embedding WHERE rowid IN ({','.join('?' * len(chunk))})",  # noqa: S608 -- placeholders only
                tuple(chunk),
            )
            remaining.update(int(row["rowid"]) for row in await cursor.fetchall())
        departed = [rowid for rowid in rowids if rowid not in remaining]
        if departed:
            await self._vector_backend.delete_embeddings(self._db, rowids=departed)

    async def get_embedding(self, thought_id: str) -> EmbeddingRecord | None:
        """Retrieve the embedding for a thought, or None if not found.

        Args:
            thought_id: UUID of the thought.

        Returns:
            The EmbeddingRecord, or None if not found.

        """
        cursor = await self._db.execute(
            "SELECT * FROM embedding WHERE owner_type = 'THOUGHT' AND owner_id = ?",
            (thought_id,),
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        return _row_to_embedding(row)

    # ------------------------------------------------------------------
    # Embedding similarity search (brute-force cosine)
    # ------------------------------------------------------------------

    def _declared_embedding_dimension(self) -> int | None:
        """Return the embedding dimension the store declares, if any.

        The dimension a query vector must match, resolved from the store's
        configuration without touching the database: the configured vector
        backend takes precedence (its ``vec0`` table is dimension-typed), then
        the embedding provider. ``None`` when neither is configured — a store
        that only ever received raw vectors via ``store_embedding`` has no
        declared dimension at this level, and the numpy arm validates such a
        vector against the *stored* embedding dimension instead.

        Returns:
            The declared embedding dimension, or ``None`` when the store
            declares none.

        Raises:
            EmbeddingProviderContractError: When the configured embedding
                provider exposes no public ``dimension``.
            EmbeddingDimensionUnknownError: When the configured provider does
                not know its dimension yet (it learns it from its first
                embedding). Search lets it propagate; a write reads the
                dimension through :meth:`_declared_dimension_for_write`, which
                counts it, like a missing member, as no declared dimension.

        """
        if self._vector_backend is not None:
            return self._vector_backend.dimension
        if self._embedding_provider is not None:
            return _provider_dimension(self._embedding_provider)
        return None

    def _declared_dimension_for_write(self) -> int | None:
        """Return the dimension a vector being stored must have, if the store declares one.

        The same answer as :meth:`_declared_embedding_dimension` (the vector
        backend's, else the provider's), except that a provider which declares
        none counts as ``None`` here instead of raising: one with no public
        ``dimension`` member, or one that does not know its dimension yet
        (:class:`EmbeddingDimensionUnknownError`). The identity lock then
        decides the width. Vector
        search keeps raising for such a provider through
        :meth:`_declared_embedding_dimension`. A failure inside an existing
        ``dimension`` property propagates, whatever its type. A sqlite-vec store
        never asks the provider: its index declares the dimension.

        Returns:
            The declared dimension, or ``None`` when the store declares none.

        """
        if self._vector_backend is None and self._embedding_provider is not None:
            return _provider_dimension_if_declared(self._embedding_provider)
        return self._declared_embedding_dimension()

    async def _stored_embedding_width(self) -> int | None:
        """Return the vector width the store's own data already fixes, if any.

        The width reference ``restore`` uses for a store with a complete
        identity lock: first the ``embedding_dimension`` lock in ``_metadata``
        (one keyed read), else the width of one stored ``embedding`` row of any
        kind, a dreaming centroid included (one row read; on a store whose rows
        already disagree the first row decides, and ``restore`` refuses that
        store anyway). A lock value that is not a positive integer is corrupt
        metadata, outside this rule, and is skipped. Used for a write the
        identity lock does not cover, when the store declares no dimension of
        its own.

        Returns:
            The width, or ``None`` when there is no lock and no embedding row.

        """
        cursor = await self._db.execute(
            "SELECT value FROM _metadata WHERE key = 'embedding_dimension'"
        )
        lock_row = await cursor.fetchone()
        if lock_row is not None:
            try:
                locked = int(lock_row["value"])
            except ValueError:
                locked = 0
            if locked > 0:
                return locked
        cursor = await self._db.execute("SELECT dimension FROM embedding LIMIT 1")
        stored_row = await cursor.fetchone()
        return int(stored_row["dimension"]) if stored_row is not None else None

    async def search_similar(
        self,
        query_vector: list[float],
        top_k: int = 10,
        threshold: float = 0.0,
        *,
        include_archived: bool = False,
        filters: MetadataFilter | None = None,
        _filter_clause: tuple[str, list[object]] | None = None,
        _pool_before_collapse: int | None = None,
        _expiry_now: str | None = None,
    ) -> list[tuple[str, float]]:
        """Cosine similarity search — delegates to sqlite-vec if available.

        When a ``SqliteVecSearchBackend`` is configured (via
        ``from_config`` with ``vector_backend: "sqlite-vec"``), the
        ``vec0`` vector table serves the query.  Otherwise falls back to
        brute-force numpy cosine similarity.

        Result completeness (sqlite-vec arm): vec0 applies its ``k``/``LIMIT``
        before expired thoughts and retired REFLECTIONs can be filtered out
        (that filter is a post-``MATCH`` join). The vec0 arm therefore fetches
        a window of the nearest rows, the larger of ``top_k`` and the over-fetch
        of the pool before any collapse widening (``search.vec0_overfetch_factor``
        times that pool, capped by ``_VEC0_OVERFETCH_CAP``), so a request above the
        cap fetches ``top_k`` rows and never fewer. It applies the live-row filter,
        then trims to ``top_k``. When that window was full and fewer than ``top_k``
        live rows remain, the vec0 answer is discarded and the exact numpy arm
        answers, with the same ``top_k``, ``threshold`` and ``include_archived``;
        that costs one scan of the eligible embeddings. A window the index
        exhausted (it held fewer rows than were asked for), or whose farthest row
        the ``threshold`` rejected, is complete as it is, even when short. A
        window above the ``k`` sqlite-vec accepts (4096) goes to the numpy arm
        without a vec0 statement. The numpy arm filters eligibility inside the SQL
        ``WHERE`` before top-k, so it needs none of this.

        The two arms keep the differences they already had, because the check
        that a window was exhausted uses sqlite-vec's own similarity. sqlite-vec
        computes cosine distance in float32 and numpy in float64, so a row within
        float32 rounding of ``threshold`` can be kept by one arm and not the other.
        Overflow or underflow in sqlite-vec's intermediate arithmetic, also on
        finite, nonzero vectors (components near ``1e20`` or ``1e-30``, say), gives
        a null or wrong distance, and its ranking drops or mis-scores the row where
        numpy scores it. A zero vector gets no distance from sqlite-vec, while numpy
        scores it ``0.0``.

        Args:
            query_vector: Query embedding vector.
            top_k: Maximum number of results. An ``int`` that is ``>= 0`` (not
                a ``bool``); ``0`` returns an empty list.
            threshold: Exclusive lower bound on the cosine similarity: a
                candidate is kept only when its similarity is strictly greater
                than ``threshold``. At the default ``0.0`` this drops
                orthogonal and opposite candidates.
            include_archived: When ``False`` (the default) archived thoughts
                (``lifecycle_status = 'ARCHIVED'``) are excluded from the
                candidate set on both the ``vec0`` and the numpy arm — the same
                eligibility class as expired rows. When ``True`` archived rows
                are re-admitted for this call (the "search my archive" escape
                hatch), without restoring them.
            filters: Optional
                :class:`~engrava.domain.models.filters.MetadataFilter` over the
                thought's own ``metadata`` (the predicate ``search_hybrid``'s
                ``filters`` takes). It is applied in the ``WHERE`` before cosine
                and ``top_k``, so a thought it excludes is never returned and never
                takes a slot: a neighbour that passes it is found however many
                closer ones do not. A filter takes the exhaustive numpy path, as
                ``_filter_clause`` does. ``None`` (or an empty filter) leaves the
                search unchanged.
            _filter_clause: Internal. A compiled
                ``(sql_fragment, params)`` metadata predicate (referencing
                ``t.metadata_json``). When supplied the exhaustive numpy path
                is used unconditionally — even when a ``vec0`` backend is
                configured. This is specific to how the predicate is shaped,
                not a blanket ``vec0`` limitation: it is an arbitrary
                ``metadata_json`` expression that can only run as a
                post-``MATCH`` join, and the ``vec0`` table declares no
                metadata columns, so the join would land *after* ``vec0``
                applies its ``k``/``LIMIT`` — yielding wrong neighbours
                (filtering eligible rows must precede cosine and top-k, never
                follow a ``LIMIT``). (``vec0`` *can* apply ``k`` after a filter
                on a *declared*, typed metadata column; this table declares
                none.) Supplied by :meth:`search_hybrid`; not part of the
                public contract.
            _pool_before_collapse: Internal. The pool the caller asked for
                before it widened that pool for a collapse, so that the
                ``vec0`` over-fetch widens the pool once and does not multiply
                a pool that is already widened. ``None`` (the default) means
                ``top_k`` was not widened. Supplied by :meth:`search_hybrid`;
                not part of the public contract.
            _expiry_now: Internal. The instant an ``expires_at`` is compared
                with, as a canonical UTC ISO-8601 string, so a search that
                judges expiry at a caller's ``recency_now`` gives every arm the
                same instant. ``None`` (the default) reads the host clock for
                this call. Supplied by :meth:`search_hybrid`; not part of the
                public contract.

        Returns:
            List of ``(thought_id, similarity_score)`` sorted descending
            (ties broken by ``thought_id`` ascending for a deterministic
            total order).

        Raises:
            TypeError: If ``top_k`` is a ``bool`` or not an ``int``.
            ValueError: If ``top_k`` is negative or above 9223372036854775807
                (SQLite's largest integer).
            VectorDimensionMismatchError: When ``query_vector`` is not the
                dimension the store declares.
            EmbeddingProviderContractError: When the store's embedding provider
                exposes no public ``dimension``, so the store cannot say what
                dimension it declares.
            EmbeddingDimensionUnknownError: When the provider does not know its
                dimension yet because it has not embedded anything.

        """
        return await self._retrieval.search_similar(
            query_vector=query_vector,
            top_k=top_k,
            threshold=threshold,
            include_archived=include_archived,
            filters=filters,
            _filter_clause=_filter_clause,
            _pool_before_collapse=_pool_before_collapse,
            _expiry_now=_expiry_now,
        )

    async def search_fts(
        self,
        query: str,
        top_k: int = 10,
        *,
        include_archived: bool = False,
        _filter_clause: tuple[str, list[object]] | None = None,
        _expiry_now: str | None = None,
    ) -> list[tuple[str, float]]:
        """Full-text search via SQLite FTS5 with BM25 ranking.

        Bare natural-language queries are matched with ``OR`` semantics: a
        document is returned when it shares *any* content word with the query,
        and BM25 generally weighs a rarer word more than a common one (within
        each group below, an added part counting at half among the exact
        matches). Function words ("what", "was", "my") therefore
        never block a match. A hyphenated or underscored word in a bare query
        (``metrics-router``) also matches its parts (``metrics``, ``router``):
        a thought found only through the parts comes after every thought the
        query's own words match, and when both kinds are returned its score is
        at most half of theirs (scaled down when needed, so it may not be a raw
        BM25 value). When the normalization adds parts, a thought the query's
        own words match scores its BM25 over those words plus half its BM25
        over the added parts. Expert syntax (quoted phrases,
        uppercase ``AND``/``OR``/``NOT``, and the ``essence:``/``content:``
        column filters) runs as FTS5 syntax; when the normalized expression
        fails, the search falls back as described below.

        Returns an empty list when the FTS5 index is unavailable (a database
        that predates the migration has none) or when the query normalizes to
        no usable term. A primary ``MATCH`` that raises ``OperationalError``
        (in practice, a malformed FTS5 expression) is logged and counted
        (:attr:`fts_match_failure_count`), not propagated: when the bare
        normalization of the query leaves a term, the search is retried once
        through that bare path and returns the retry's results (none if the retry
        fails too); when it leaves none (``"?"?``) the list is empty and no second
        statement runs. So a
        caller's other search arms can still serve the query.

        Args:
            query: User-facing query string. Bare questions are OR-matched;
                quoted phrases, uppercase ``AND``/``OR``/``NOT`` and
                ``essence:``/``content:`` column filters invoke expert syntax.
            top_k: Maximum number of results. An ``int`` that is ``>= 0`` (not
                a ``bool``); ``0`` returns an empty list.
            include_archived: When ``False`` (the default) archived thoughts
                (``lifecycle_status = 'ARCHIVED'``) are excluded from matches
                before the ``LIMIT``; when ``True`` they are re-admitted for this
                call without restoring them.
            _filter_clause: Internal. A compiled
                ``(sql_fragment, params)`` metadata predicate (referencing
                ``t.metadata_json``) injected into the ``WHERE`` *before* the
                ``LIMIT`` so out-of-filter rows never consume the FTS arm's
                budget. Supplied by :meth:`search_hybrid`; not part of the
                public contract.
            _expiry_now: Internal. The instant an ``expires_at`` is compared
                with, as a canonical UTC ISO-8601 string, so a search that
                judges expiry at a caller's ``recency_now`` gives every arm the
                same instant. ``None`` (the default) reads the host clock for
                this call. Supplied by :meth:`search_hybrid`; not part of the
                public contract.

        Returns:
            List of ``(thought_id, score)`` sorted by relevance (higher = more
            relevant). A score is the BM25 score over the whole expression,
            except when the bare normalization adds parts (on the first
            attempt or on the retry). Then a thought the query's own words
            match scores its BM25 over those words plus half its BM25 over the
            added parts (it keeps its BM25 over the own words when it holds no
            part), so its score can differ from a raw BM25 value. A thought
            found only through the added parts keeps its BM25 over the whole
            expression and, when the returned rows also hold thoughts the
            query's own words match, may carry a scaled-down score (see
            above). Within each group, equal scores are ordered by
            ``thought_id`` ascending, for a deterministic total order: the
            score the statement orders by is the one above among the exact
            matches and the raw one among the part-only thoughts, and the
            scaling keeps that order.

        Raises:
            TypeError: If ``top_k`` is a ``bool`` or not an ``int``.
            ValueError: If ``top_k`` is negative or above 9223372036854775807
                (SQLite's largest integer).

        """
        return await self._retrieval.search_fts(
            query=query,
            top_k=top_k,
            include_archived=include_archived,
            _filter_clause=_filter_clause,
            _expiry_now=_expiry_now,
        )

    # ------------------------------------------------------------------
    # MindQL execution
    # ------------------------------------------------------------------

    async def execute_mindql(
        self,
        query: MindQLQuery,
        *,
        extensions: dict[str, MindQLExtension] | None = None,
    ) -> MindQLResult:
        """Execute an already-parsed MindQL query against this store's connection.

        This is the store-level entry point for the MindQL execution
        contract: it lets a caller whose connection is owned by this store
        run MindQL without reaching into store internals. Parse the query
        first with :func:`engrava.mindql.parse`.

        This method performs **no command-level policy filtering** — it will
        execute whatever command the parsed query carries (``FIND``,
        ``COUNT``, ``SELECT``, a registered extension command, or one of the
        four mutation commands ``CREATE``, ``UPDATE``, ``DELETE`` and
        ``INVALIDATE``). Callers that need to restrict the command set (for
        example an over-the-wire consumer exposing ``FIND`` only) **must**
        validate ``query.command`` *before* calling this method.

        **Mutations.** A mutation names one thought, edge or action by id, and
        this method dispatches it to the store's own public method
        (``create_thought``, ``update_edge``, ``delete_thought``,
        ``invalidate_edge`` and so on), never to SQL. The plan is re-checked
        first, as if no parser had run, because a ``MindQLQuery`` can be built
        by hand; a malformed one raises ``MindQLParseError`` before any call.
        The mutation then behaves exactly as the Python call does: the same
        journal entries, hooks, embedding work, refusals and commit boundary.
        The dispatcher adds no transaction, savepoint or commit of its own, so
        inside ``suspend_auto_commit()`` the write stays in the window. A
        ``DELETE`` of an id that names nothing raises the entity's not-found
        error. The result carries ``command`` and one row,
        ``{"command", "entity", "id", "revision"}``; ``revision`` is the
        entity's token read right after the call, ``None`` for a ``DELETE`` and
        also when that best-effort read fails with an ordinary error (a damaged
        record it meets raises :class:`CorruptRecordError`, after the write). A
        concurrent writer may already have moved it.

        Args:
            query: A parsed MindQL query.
            extensions: Optional registered MindQL extension commands. When
                omitted, no extension commands are available. Callers that
                expose extension commands supply their own map (the store
                holds no extension-command registry of its own).

        Returns:
            The ``MindQLResult`` produced by the executor, carrying
            ``columns``, ``rows``, ``count``, and the executed ``command``; for
            a mutation, the outcome row described above.

        Raises:
            MindQLParseError: If the executor rejects the query at
                execution time (for example a ``SELECT`` whose raw SQL is
                not a ``SELECT`` statement, or a ``FIND`` naming a table,
                column, sort direction or ``LIMIT``/``OFFSET`` outside what
                the executor will interpolate). A directly constructed
                ``MindQLQuery`` is validated here just as a parsed one is.
                Also for a malformed mutation plan, a ``CREATE`` value the
                record model refuses, a field it does not have or its id
                field, an
                ``UPDATE`` that assigns the id field, ``expected_revision`` or
                ``self``, an ``UPDATE ACTION`` field other than ``status`` and
                ``verification_status``, and an
                ``extensions`` map that registers ``CREATE``, ``UPDATE``,
                ``DELETE`` or ``INVALIDATE``, which are reserved.
            ThoughtNotFoundError: A ``DELETE THOUGHT`` that deleted nothing, or
                the Python call's own refusal.
            EdgeNotFoundError: A ``DELETE EDGE`` that deleted nothing, or the
                Python call's own refusal.
            StaleDataError: A mutation whose ``EXPECT REVISION`` token is stale.
            ValueError: An ``UPDATE THOUGHT`` or ``UPDATE EDGE`` that names any
                other field the record does not have, as ``update_thought`` and
                ``update_edge`` raise it.
            Exception: Any other refusal of the domain method a mutation
                dispatches to, as that method raises it.
            CorruptRecordError: If a TEXT value a read query returns is not
                valid UTF-8, so the driver cannot decode it. The error names the
                table and column only for a ``FIND`` or ``COUNT`` whose failing
                column is that table's own payload column; for any other read
                the source is unknown. It never carries the stored text. A
                mutation raises its domain call's own error, naming the record,
                when that call raises it, and its outcome row's revision read
                raises one for a damaged record it meets after the write.

        """
        from engrava.mindql.executor import MindQLExecutor  # noqa: PLC0415
        from engrava.mindql.mutation import refuse_reserved_extension_names  # noqa: PLC0415
        from engrava.mindql.parser import MUTATION_COMMANDS  # noqa: PLC0415

        if query.command in MUTATION_COMMANDS:
            refuse_reserved_extension_names(extensions)
            return await self._execute_mindql_mutation(query)
        executor = MindQLExecutor(self._db, extensions=extensions or {})
        return await executor.execute(query)

    async def _execute_mindql_mutation(self, query: MindQLQuery) -> MindQLResult:
        """Dispatch a MindQL mutation to the store's public method for it.

        Re-checks the plan first (see :func:`engrava.mindql.mutation.validate_mutation_plan`),
        then makes exactly one domain call. It adds no transaction, savepoint or commit:
        the call commits as it does for a Python caller, or leaves its write in a
        caller's ``suspend_auto_commit()`` window.

        Args:
            query: A plan whose command is one of the four mutation verbs.

        Returns:
            A ``MindQLResult`` with one row, ``{"command", "entity", "id", "revision"}``.
            ``revision`` is the entity's token read after the call, ``None`` for a
            ``DELETE`` or when that best-effort read fails with an ordinary error.

        Raises:
            MindQLParseError: If the plan is malformed, the record model refuses a
                ``CREATE`` value, or a field cannot be passed to the domain call
                (see :func:`~engrava.mindql.mutation.validate_mutation_plan`).
                Nothing has been called.
            ThoughtNotFoundError: If ``DELETE THOUGHT`` deleted nothing.
            EdgeNotFoundError: If ``DELETE EDGE`` deleted nothing.
            CorruptRecordError: As the domain method, or the revision read.
            Exception: Whatever the domain method raises.

        """
        from engrava.mindql.executor import MindQLResult  # noqa: PLC0415
        from engrava.mindql.mutation import (  # noqa: PLC0415
            build_record,
            validate_mutation_plan,
        )
        from engrava.mindql.parser import MindQLCommand  # noqa: PLC0415

        plan = validate_mutation_plan(query)
        command = plan.command
        if command is MindQLCommand.CREATE:
            await self._mutate_create(build_record(plan))
        elif command is MindQLCommand.UPDATE:
            await self._mutate_update(plan)
        elif command is MindQLCommand.DELETE:
            await self._mutate_delete(plan)
        else:
            await self._mutate_invalidate(plan)

        revision: str | None = None
        if command is not MindQLCommand.DELETE:
            revision = await self._outcome_revision(plan.entity, plan.entity_id)
        row: dict[str, object] = {
            "command": command.value,
            "entity": plan.entity,
            "id": plan.entity_id,
            "revision": revision,
        }
        return MindQLResult(columns=list(row), rows=[row], command=command.value)

    async def _mutate_create(self, record: ThoughtRecord | EdgeRecord | ActionRecord) -> None:
        """Persist the record of a MindQL ``CREATE`` through the public method for it.

        Args:
            record: The record built from the statement's id and assignments.

        """
        if isinstance(record, ThoughtRecord):
            await self.create_thought(record)
        elif isinstance(record, EdgeRecord):
            await self.create_edge(record)
        else:
            await self.create_action(record)

    async def _mutate_update(self, plan: MutationPlan) -> None:
        """Apply a MindQL ``UPDATE`` through the public method for its entity.

        Args:
            plan: The checked plan.

        """
        expected = cast("RevisionToken | None", plan.expected_revision)
        if plan.entity == "thought":
            await self.update_thought(plan.entity_id, expected_revision=expected, **plan.fields)
        elif plan.entity == "edge":
            await self.update_edge(plan.entity_id, expected_revision=expected, **plan.fields)
        else:
            # The plan holds only these two fields; the domain call checks the values.
            await self.update_action(
                plan.entity_id,
                status=cast("ActionStatus | None", plan.fields.get("status")),
                verification_status=cast(
                    "VerificationStatus | None", plan.fields.get("verification_status")
                ),
                expected_revision=expected,
            )

    async def _mutate_delete(self, plan: MutationPlan) -> None:
        """Apply a MindQL ``DELETE``; a delete that removed nothing is a refusal.

        Args:
            plan: The checked plan.

        Raises:
            ThoughtNotFoundError: If ``DELETE THOUGHT`` deleted nothing.
            EdgeNotFoundError: If ``DELETE EDGE`` deleted nothing.

        """
        expected = cast("RevisionToken | None", plan.expected_revision)
        if plan.entity == "thought":
            if not await self.delete_thought(plan.entity_id, expected_revision=expected):
                raise ThoughtNotFoundError(plan.entity_id)
        elif not await self.delete_edge(plan.entity_id, expected_revision=expected):
            raise EdgeNotFoundError(plan.entity_id)

    async def _mutate_invalidate(self, plan: MutationPlan) -> None:
        """Apply a MindQL ``INVALIDATE`` through the public method for its entity.

        Args:
            plan: The checked plan.

        """
        expected = cast("RevisionToken | None", plan.expected_revision)
        # Validated: an INVALIDATE plan always carries its instant.
        valid_until = cast("str", plan.valid_until)
        if plan.entity == "thought":
            await self.invalidate_thought(plan.entity_id, valid_until, expected_revision=expected)
        else:
            await self.invalidate_edge(plan.entity_id, valid_until, expected_revision=expected)

    async def _outcome_revision(
        self, entity: Literal["thought", "edge", "action"], entity_id: str
    ) -> str | None:
        """Read the revision token for a mutation's outcome row, if it can be read.

        Informational and best-effort: the mutation has already succeeded, so a row
        that is gone, a malformed restore epoch or SQLite contention on ``_metadata``
        leaves the token ``None`` instead of turning a committed write into a failure.
        Only this lookup is covered; the domain call's own errors never reach here.

        Args:
            entity: ``"thought"``, ``"edge"`` or ``"action"``.
            entity_id: The id the mutation named.

        Returns:
            The token, or ``None``.

        Raises:
            CorruptRecordError: If the lookup meets a damaged stored record.

        """
        try:
            return await self._read_revision_token(entity, entity_id)
        except CorruptRecordError:
            raise
        except Exception as exc:  # noqa: BLE001 -- informational read after a successful write
            logger.debug(
                "The revision of a MindQL mutation could not be read: %s", type(exc).__name__
            )
            return None

    # ------------------------------------------------------------------
    # Hybrid search (FTS5 + vector + recency fusion)
    # ------------------------------------------------------------------

    async def search_hybrid(
        self,
        query_text: str,
        query_vector: list[float] | None = None,
        *,
        top_k: int = 10,
        fts_weight: float | None = None,
        vector_weight: float | None = None,
        recency_weight: float | None = None,
        recency_half_life: int | None = None,
        current_cycle: int | None = None,
        recency_now: str | None = None,
        recency_now_half_life: int | None = None,
        fts_top_k: int = 50,
        vector_top_k: int = 50,
        priority_weight: float | None = None,
        graph_weight: float | None = None,
        graph_edge_decay: float | None = None,
        include_reflections: bool = True,
        reflection_boost: float | None = None,
        thought_type: str | None = None,
        lifecycle_status: str | None = None,
        priority: str | None = None,
        filters: MetadataFilter | None = None,
        visibility: VisibilityQueryFilter | None = None,
        valid_time: ValidTime | None = None,
        thought_visibility: ThoughtVisibility | str | None = None,
        exclude_thought_visibility: ThoughtVisibility | str | None = None,
        collapse_key: str | Sequence[str] | None = None,
        collapse_max_per_unit: int | None = None,
        include_archived: bool = False,
    ) -> HybridSearchResult:
        """Hybrid search combining FTS5 + vector + recency + priority + graph signals.

        Calls ``search_fts()`` and ``search_similar()`` independently,
        normalizes the keyword arm's scores to ``[0, 1]`` via min-max,
        computes exponential recency decay, applies priority boost, then adds
        1-hop-weighted graph boost, and returns merged results
        sorted by combined score. The keyword arm's order and scores are
        :meth:`search_fts`'s (BM25, except that when the bare normalization
        adds parts, on the first attempt or the retry, an exact match scores
        its BM25 over the query's own words plus half its BM25 over the added
        parts, and a thought found only through the added parts comes after
        the exact matches, its score scaled down when needed); the final order
        here also weighs the other signals.

        Optional ``filters`` / ``visibility`` scope the ranked query to rows
        whose ``metadata`` satisfies a typed predicate. The predicate is
        applied **in-arm, before each arm's limit** (and re-applied on the
        consolidation-expansion path), so an out-of-filter row never enters
        the candidate set, consumes an arm's budget, or contributes a signal
        — and a narrow filter is not starved by out-of-filter candidates.
        This is a **query capability, not a security boundary** (see
        ``visibility`` below).

        The thought's own columns scope a ranked query the same way: the
        valid-time predicate ``valid_time`` (over ``valid_from`` /
        ``valid_until``) and the ``visibility`` column filters
        ``thought_visibility`` / ``exclude_thought_visibility`` are applied
        at every site the filters above reach (each arm, the query-less
        window, the graph signal's neighbour fetch and the
        ``CONSOLIDATED_FROM`` expansion), before the arm's limit, and combine
        with every other filter by ``AND``.

        Recency has two separately-typed axes; a query selects **exactly one**
        reference (supplying both raises :class:`RecencyModeConflictError`):

            - **Cognitive-cycle recency** — ``current_cycle`` (explicit or
              resolved from a configured ``cycle_provider``); ages rows by
              ``updated_cycle``.
            - **Transaction-time recency** — ``recency_now`` (a caller-supplied
              ISO-8601 instant); ages rows by ``updated_at`` (falling back to
              ``created_at``) in wall-clock seconds. The store reads **no** host
              clock — a missing ``recency_now`` simply leaves this axis off.

        Graceful degradation:
            - If FTS5 unavailable, ``query_text`` empty, or ``fts_weight`` is
              ``0.0`` → FTS skipped: ``search_fts`` is not called, and
              ``"fts5"`` never appears in ``backends_used``.
            - If ``query_vector`` is ``None`` and no provider, or
              ``vector_weight`` is ``0.0`` → vector skipped. A zero weight
              skips more than the score: the query is not embedded (no
              provider call, no query-prefix check), an explicit
              ``query_vector`` is neither read nor checked (a degenerate
              value is not counted, a dimension mismatch does not raise), and
              ``"vector"`` never appears in ``backends_used``.
            - If neither recency reference is present (no ``current_cycle`` /
              ``cycle_provider`` and no ``recency_now``) → recency skipped.
            - If ``priority_weight`` is ``0.0`` → priority skipped.
            - If ``graph_weight`` is ``0.0`` → graph skipped.
            - Disabled weights redistributed proportionally to active signals.
            - If all signals disabled, or neither the FTS nor the vector arm
              is left active (both weights ``0.0``, or one ``0.0`` and the
              other arm unavailable too) → fallback to its own query over
              ``thought`` (see :meth:`RetrievalEngine._fallback_hybrid_results`), not a call
              to ``list_thoughts``. The query text plays no part in this
              fallback, so it does not match the query; when recency is
              active there, its decay is weighted by the same redistributed
              recency weight the active-arm path applies to its own recency
              signal, before priority is added.

        Args:
            query_text: Text query for FTS5 keyword search.
            query_vector: Embedding vector for similarity search. When
                ``None`` and an embedding provider is configured, non-blank
                query text is auto-embedded — but only when ``vector_weight`` is
                positive; at ``0.0`` the vector arm is skipped and neither an
                explicit vector nor the provider is consulted.
            top_k: Maximum number of final merged results. An ``int`` that is
                ``>= 0`` (not a ``bool``); ``0`` returns an empty result.
            fts_weight: Optional FTS5 fusion-weight override. ``0.0`` skips
                the FTS arm entirely (not merely its score contribution).
            vector_weight: Optional vector fusion-weight override. ``0.0``
                skips the vector arm entirely: no query embedding, no
                provider call, and an explicit ``query_vector`` is ignored.
            recency_weight: Optional recency fusion-weight override.
            recency_half_life: Optional recency half-life override.
            current_cycle: Current cycle number for **cognitive-cycle** recency.
                When omitted (``None``) *and* no ``recency_now`` is passed, it is
                pulled from a configured ``cycle_provider`` if one is set — an
                explicit value (including ``0``) always wins, and with neither a
                value nor a provider cycle recency is skipped. Mutually exclusive
                with ``recency_now``: passing an **explicit** ``current_cycle``
                together with ``recency_now`` raises
                :class:`RecencyModeConflictError`.
            recency_now: Caller-supplied "now" instant (ISO-8601) selecting
                **transaction-time** recency, which ages rows by ``updated_at``
                (falling back to ``created_at``) in wall-clock seconds. It takes
                precedence over a **passive** ``cycle_provider``: when
                ``recency_now`` is supplied and no explicit ``current_cycle`` was
                passed, the provider's ``current_cycle()`` is **not** called and
                cycle recency is off. Parsed and UTC-normalised via the shared
                temporal helper (a naive value is interpreted as UTC; the host
                timezone is never consulted); a malformed value raises
                :class:`InvalidRecencyArgumentError`. The store reads no host
                clock to rank by recency: omitting ``recency_now`` simply leaves
                this axis off (there is no "use current time" fallback). A row
                with a missing or malformed timestamp scores the deterministic
                minimum (treated as maximally old). Every ``expires_at`` filter of
                the call (the FTS and vector arms, the query-less window and the
                graph expansion) is judged at this instant too: a thought counts
                as expired when its ``expires_at`` is at or before it, whatever
                the recency weight, so a past ``recency_now`` returns a thought
                that has expired since and hides one that had expired by then.
                Without ``recency_now`` the filters compare with one host-clock
                instant read when the call begins. Edge validity
                (``valid_until``) is the valid-time axis and keeps the host clock.
            recency_now_half_life: Optional per-call override for the
                transaction-time half-life, **in wall-clock seconds** (distinct
                from ``recency_half_life``, which is in cycles). Consulted only
                when ``recency_now`` is supplied; ``None`` uses
                ``SearchConfig.recency_now_half_life_seconds`` (default 604800 =
                7 days). Must be ``> 0`` when consulted; ignored without
                ``recency_now``.
            fts_top_k: Minimum candidate pool from FTS5 before fusion; raised
                to ``top_k`` when smaller, before any collapse-pool widening.
                An ``int`` that is ``>= 0`` (not a ``bool``).
            vector_top_k: Minimum candidate pool from vector search before
                fusion; raised to ``top_k`` when smaller, before any
                collapse-pool widening. An ``int`` that is ``>= 0`` (not a
                ``bool``).
            priority_weight: Optional priority fusion-weight override.
            graph_weight: Optional graph signal fusion-weight override.
            graph_edge_decay: Optional graph edge decay override.
            include_reflections: When ``False``, REFLECTION thoughts are
                excluded from results.
            reflection_boost: Multiplier applied to REFLECTION thought
                scores. ``None`` uses the value from ``SearchConfig``
                (default ``1.0``).
            thought_type: Optional exact-equality filter on the thought's own
                ``thought_type`` column -- the same semantics
                ``list_thoughts(thought_type=...)`` already has. ``None``
                leaves the candidate set unchanged. ``AND``-ed with
                ``lifecycle_status`` / ``priority`` and with ``filters``, and
                applied pre-ranking at every site ``filters`` reaches (both
                arms, the query-less fallback and the ``CONSOLIDATED_FROM``
                expansion): an excluded row is never selected, never takes an
                arm's slot, and is never added by expansion. Combined with
                the metadata predicate **outside** its ``json_valid`` guard,
                so a column-only filter still matches a row whose
                ``metadata_json`` is malformed.
            lifecycle_status: Optional exact-equality filter on
                ``lifecycle_status``, with the same pre-ranking semantics as
                ``thought_type``. ``"ARCHIVED"`` without
                ``include_archived=True`` raises ``ValueError`` at argument
                time, before any query -- every candidate path already
                excludes ``ARCHIVED`` rows by default, so the escape hatch
                must be named explicitly rather than silently returning
                nothing.
            priority: Optional exact-equality filter on ``priority``, with the
                same pre-ranking semantics as ``thought_type``.
            filters: Optional :class:`~engrava.domain.models.filters.MetadataFilter`
                — an ``AND`` of typed field predicates over ``metadata``.
                ``None`` (or an empty filter) leaves the candidate set
                unchanged. The predicate is applied in-arm before each arm's
                limit, so it never starves ``top_k``.
            visibility: Optional
                :class:`~engrava.domain.models.filters.VisibilityQueryFilter`
                — the bounded ``(visibility IN … [OR owner = …])`` shape for
                the "public-or-mine" pattern. **This is a query filter, not
                access control.** It performs no authentication,
                authorization, ownership validation, or write enforcement;
                the caller supplies (and can forge) ``owner``; it is
                bypassable by passing ``visibility=None``, by using another
                API, or by issuing raw SQL. It must **not** be used to protect
                tenant data — use a store per tenant (``EngravaManager``) for
                isolation and the commercial RBAC tier for shared-corpus
                access control.
            valid_time: Optional :class:`~engrava.domain.models.filters.ValidTime`
                -- a valid-time predicate over the thought's own ``valid_from`` /
                ``valid_until`` columns, built with ``ValidTime.at(t)``,
                ``ValidTime.within(start, end)`` or ``ValidTime.between(start,
                end)`` and meaning what the MindQL predicate of that name
                means (see ``docs/bitemporal.md``). ``None`` leaves the
                candidate set and the SQL unchanged. Applied before each arm's
                limit, in the query-less window, in the graph signal's
                neighbour fetch and in the expansion (before its
                per-reflection cap and its ceiling count), so the top-k is
                filled from the thoughts that pass, never cut by ones it
                excludes. On a ``sqlite-vec`` store the vector arm takes the
                exhaustive path, as it does for ``filters``.
            thought_visibility: Optional filter on the thought's own
                ``visibility`` **column**: a ``ThoughtVisibility`` or its string
                value (``"private"``, ``"selective"``, ``"public"``), with the
                semantics of ``list_thoughts(visibility=...)``. **Not** the
                metadata-based ``visibility`` filter above, which reads
                ``$.visibility`` and ``$.owner`` from ``metadata``. ``None``
                leaves the candidate set unchanged. Applied pre-ranking at the
                same sites as ``valid_time``.
            exclude_thought_visibility: Optional exclusion on the
                ``visibility`` column, with the same type, semantics and
                pre-ranking as ``thought_visibility`` and the semantics of
                ``list_thoughts(exclude_visibility=...)``. ``None`` leaves the
                candidate set unchanged.
            collapse_key: Optional de-fragmentation unit key — a single
                metadata path (``"$.session_turn"``) or an ordered sequence of
                paths forming a composite key (``["$.session_id",
                "$.turn_index"]``). When set, among the already-ranked
                candidates only the single highest-ranked row per unit reaches
                the result, and the slots that frees are backfilled by deeper
                *distinct* units — so the prompt sees one best row per
                caller-defined unit plus more distinct units, instead of many
                fragments of the same unit. This is a **presentation / de-dup
                convenience, not a filter and not isolation**: it does not
                change which rows are *eligible* (use ``filters`` /
                ``visibility`` for that). The collapse step itself mutates no
                score and only drops lower-ranked members of the same unit.
                Note, however, that *setting* ``collapse_key`` also widens the
                internal candidate pool (akin to a larger internal ``top_k``)
                to give backfill more depth; because the keyword arm's scores
                are min-max normalized over the candidate set, a wider pool can
                rescale the normalized fusion scores and shift the order among
                units. Only ``collapse_key=None`` leaves the candidate, score,
                and order path byte-identical to the unfiltered query. It is
                only as meaningful as the unit metadata the application writes —
                a row whose key is missing or holds malformed metadata is
                treated as its own unit and is never collapsed with another.
                Each path is validated at call time.
            collapse_max_per_unit: Optional cap on how many rows of a single
                ``collapse_key`` unit may reach the result — the intra-unit
                retention depth. Only takes effect **together with**
                ``collapse_key`` (there is no unit to retain-by otherwise).
                ``None`` (the default) keeps the single-keeper behaviour: at
                most one best row per unit, identical to passing only
                ``collapse_key``. An integer ``>= 1`` admits up to that many of
                a unit's highest-ranked rows and lets the remaining slots
                backfill deeper *distinct* units from the widened pool — so a
                long fragmented unit can keep more than its single top row while
                still surfacing more distinct units. This only relaxes the
                intra-unit retention count; it never adds a row an arm did not
                produce, never mutates a score, and never merges or drops a
                *distinct* unit as a side effect (ordinary ``top_k`` truncation
                still applies unchanged). Key-less rows are unaffected (each is
                already its own unit). Validated at call time; a value ``< 1``
                is rejected.
            include_archived: When ``False`` (the default) archived thoughts
                (``lifecycle_status = 'ARCHIVED'`` — forgotten by the hygiene
                loop or TTL-archived) are excluded from **every** candidate path:
                the FTS arm, the vector arm (``vec0`` post-filter and numpy
                fallback), the query-less fallback, and the ``CONSOLIDATED_FROM``
                graph expansion (so an archived source OBSERVATION is not admitted
                back in via an ACTIVE seed REFLECTION). When ``True`` archived
                rows are re-admitted across all of those paths for this call (the
                "search my archive" / "recall something I forgot" escape hatch),
                without restoring them — use :meth:`restore_thought` to make a
                thought eligible again permanently. The independent
                retired-REFLECTION freshness floor is unaffected either way: a
                retired REFLECTION stays excluded even under
                ``include_archived=True``.

        Returns:
            ``HybridSearchResult`` with ranked results and diagnostics. When the
            keyword or the vector arm ran, tied scores are ordered by canonical
            ``thought_id`` ascending, giving a deterministic total order regardless
            of ``filters``, so equal recency scores (identical timestamps, or
            future-dated rows both clamped to age ``0``) resolve deterministically.
            With neither arm, the order of equal scores is not specified.

        Raises:
            RecencyModeConflictError: If both an **explicit** ``current_cycle``
                and ``recency_now`` are supplied.
            InvalidRecencyArgumentError: If ``recency_now`` is not a valid
                ISO-8601 timestamp, or ``recency_now_half_life`` is not ``> 0``
                while ``recency_now`` is given (without ``recency_now`` the
                half-life is ignored).
            TypeError: If ``top_k``, ``fts_top_k`` or ``vector_top_k`` is a
                ``bool`` or not an ``int``.
            ValueError: If ``top_k``, ``fts_top_k`` or ``vector_top_k`` is
                negative or above 9223372036854775807 (SQLite's largest
                integer), a fusion weight is negative, ``recency_half_life``
                (the cognitive-cycle half-life) is not a positive integer,
                ``lifecycle_status="ARCHIVED"`` is given without
                ``include_archived=True``, or ``thought_visibility`` /
                ``exclude_thought_visibility`` is a string that is not a
                ``ThoughtVisibility`` value.

        """
        return await self._retrieval.search_hybrid(
            query_text=query_text,
            query_vector=query_vector,
            top_k=top_k,
            fts_weight=fts_weight,
            vector_weight=vector_weight,
            recency_weight=recency_weight,
            recency_half_life=recency_half_life,
            current_cycle=current_cycle,
            recency_now=recency_now,
            recency_now_half_life=recency_now_half_life,
            fts_top_k=fts_top_k,
            vector_top_k=vector_top_k,
            priority_weight=priority_weight,
            graph_weight=graph_weight,
            graph_edge_decay=graph_edge_decay,
            include_reflections=include_reflections,
            reflection_boost=reflection_boost,
            thought_type=thought_type,
            lifecycle_status=lifecycle_status,
            priority=priority,
            filters=filters,
            visibility=visibility,
            valid_time=valid_time,
            thought_visibility=thought_visibility,
            exclude_thought_visibility=exclude_thought_visibility,
            collapse_key=collapse_key,
            collapse_max_per_unit=collapse_max_per_unit,
            include_archived=include_archived,
        )

    async def search_reflections_only(
        self,
        query_text: str,
        query_vector: list[float] | None = None,
        *,
        top_k: int = 10,
        current_cycle: int | None = None,
    ) -> HybridSearchResult:
        """Return only REFLECTION thoughts ranked by cosine similarity.

        Directly fetches all ``ThoughtType.REFLECTION`` thoughts and
        scores them against the query vector, whatever the number of
        regular thoughts in the store.

        When ``current_cycle`` is provided, a recency blend is applied
        alongside cosine similarity using the configured
        ``default_recency_weight``.

        When no query vector is available and no embedding provider is
        configured, all eligible REFLECTION thoughts are returned unranked.

        REFLECTIONs whose ``expires_at`` is at or before the single UTC instant
        captured for this call are excluded, matching the general ranked
        retrieval paths.

        Args:
            query_text: Text used for auto-embedding when no
                ``query_vector`` is supplied and a provider is configured.
            query_vector: Embedding vector for cosine similarity ranking.
            top_k: Maximum number of results to return. An ``int`` that is
                ``>= 0`` (not a ``bool``); ``0`` returns an empty result.
            current_cycle: Current cycle for optional recency blending.

        Returns:
            ``HybridSearchResult`` containing only REFLECTION thoughts,
            sorted by cosine similarity (and optionally recency) descending.

        Raises:
            TypeError: If ``top_k`` is a ``bool`` or not an ``int``.
            ValueError: If ``top_k`` is negative or above 9223372036854775807
                (SQLite's largest integer).

        """
        return await self._retrieval.search_reflections_only(
            query_text=query_text,
            query_vector=query_vector,
            top_k=top_k,
            current_cycle=current_cycle,
        )

    # ------------------------------------------------------------------
    # Access tracking
    # ------------------------------------------------------------------

    async def record_access(self, thought_id: str) -> None:
        """Record an explicit access to a thought.

        Increments ``access_count`` by 1 and sets ``last_accessed_at``
        to the current UTC time, unless the stored value is later (the
        timestamp never moves backwards).

        The ``UPDATE`` opens a write transaction implicitly. A call cancelled
        while it is queued on the connection's worker waits, bounded by
        ``close_timeout_seconds``, for it to run; a transaction this call
        opened is then rolled back, so the cancelled call leaves nothing
        behind, and the cancellation propagates. Inside a
        :meth:`suspend_auto_commit` window the transaction is the window's, and
        a caller that catches the cancellation and commits publishes the
        update. A cancellation during the commit itself is indeterminate. A
        missing thought matches no row but the ``UPDATE`` still opened a
        transaction; the same rule closes it before the error is raised.

        Args:
            thought_id: UUID of the thought to mark as accessed.

        Raises:
            ThoughtNotFoundError: If the thought does not exist.
            asyncio.CancelledError: If the call is cancelled.

        """
        async with self._write_lock:
            now = datetime.datetime.now(datetime.UTC).isoformat()
            recovery = self._new_recovery()
            owns_transaction = not self._db.in_transaction and not self._skip_auto_commit
            cursor = await self._run_implicit_write(
                recovery,
                lambda: self._db.execute(
                    "UPDATE thought SET access_count = access_count + 1, "
                    "last_accessed_at = MAX(COALESCE(last_accessed_at, ''), ?) "
                    "WHERE thought_id = ?",
                    (now, thought_id),
                ),
                unit="record_access",
                what="UPDATE",
                owns_transaction=owns_transaction,
            )
            if cursor.rowcount == 0:
                # The UPDATE matched no row but still opened a write transaction.
                missing = ThoughtNotFoundError(thought_id)
                await self._roll_back_owned(
                    recovery, missing, unit="record_access", owns_transaction=owns_transaction
                )
                raise missing
            await self._maybe_commit()

    async def confirm_thought(self, thought_id: str) -> ThoughtRecord:
        """Record one confirmation of a thought.

        Records one confirmation and returns the stored record, read back
        after the write. This is exactly what a deduplication hit records
        (``create_thought(deduplicate=True)``, ``remember``,
        ``get_or_create``, ``bulk_store``), made callable on its own: the
        replacement for passing ``confirmation_count`` to
        :meth:`update_thought`, which refuses it. One call records one
        confirmation; a caller who means two calls twice.

        The bump is **relative** (``confirmation_count = confirmation_count +
        1`` evaluated by SQLite against the stored row), so a confirmation
        recorded by another writer since this call read the row is counted too.
        A confirmation is engine telemetry, not an edit of the record: it does
        not bump ``revision``, does not write ``updated_at`` or
        ``updated_cycle``, and leaves ``lifecycle_status`` and ``valid_until``
        alone. A thought in any lifecycle status can be confirmed, as a
        deduplication hit matches a row whatever its status. The call
        invokes none of ``prepare_thought_for_insert``, ``on_store`` or the
        derivation dispatch, as it has no record to prepare.

        The read and the write are one critical section: the call holds
        ``_write_lock`` and opens the write transaction (``BEGIN IMMEDIATE``)
        before it reads the row, so the journal ``before`` image is read inside
        the transaction that writes the ``UPDATE``. When journaling is
        enabled, one ``UPDATE_THOUGHT`` entry is appended whose ``before`` and
        ``after`` images differ at most in ``confirmation_count``. Inside
        :meth:`suspend_auto_commit` nothing is committed here and the window's
        exit decides.

        Args:
            thought_id: UUID of the thought to confirm.

        Returns:
            The stored thought record, read back after the write.

        Raises:
            ThoughtNotFoundError: If the thought does not exist, at the read or
                at the write. Nothing is written or journaled.
            WriteContentionError: When the cross-connection write lock could
                not be acquired after retrying (see
                :meth:`_begin_dedup_write_lock`).
            ConnectionQuarantinedError: When the connection has been quarantined.
            CorruptRecordError: If the stored thought is damaged; nothing is written.

        """
        self._ensure_connection_usable()
        async with self._write_lock, self._serialize_dedup_probe(operation="confirm_thought"):
            row = await self._get_thought_row(thought_id)
            if row is None:
                raise ThoughtNotFoundError(thought_id)
            return await self._increment_confirmation(self._row_to_thought(row))

    def _buffer_accesses(self, thought_ids: list[str]) -> None:
        """Buffer access events for retrieved thoughts (no DB write).

        Called from the retrieval paths (search / recall / reflection search /
        explicit ``get_thought``) with the ids a caller actually retrieved.
        No-op unless access tracking is enabled. This never touches the
        database — events accumulate in the bounded in-process buffer and are
        applied in one batched ``UPDATE`` by :meth:`flush_access_buffer` at the
        consolidation-cycle boundary (or an explicit flush / store close). The
        existing per-id :meth:`record_access` is intentionally *not* called
        here: batching is what keeps the read path free of per-result writes.

        Args:
            thought_ids: Ids just returned to the caller. Duplicates and empty
                lists are handled by the buffer (coalesced / ignored).

        """
        if (
            not self._access_tracking_enabled
            or self._suppress_access_tracking.get()
            or not thought_ids
        ):
            return
        now = datetime.datetime.now(datetime.UTC).isoformat()
        for thought_id in thought_ids:
            self._access_buffer.record(thought_id, now=now)
        self._schedule_access_flush()

    def _schedule_access_flush(self) -> None:
        """Schedule one background flush when the access buffer is three quarters full.

        Synchronous and without a database call: the read that filled the
        buffer does not wait and writes nothing. The task runs in a fresh
        :class:`contextvars.Context`, so it inherits no write unit, no
        auto-commit window, no suppressed-tracking flag and no derivation state
        of the reading task. Nothing is scheduled while a background flush is
        pending, when tracking is off, once :meth:`close` has begun or the
        connection is quarantined or closing, outside a running event loop, or
        within a second of a flush that deferred to a caller's transaction.

        """
        if not self._access_tracking_enabled or not self._access_buffer.at_high_water():
            return
        pending = self._access_flush_task
        if pending is not None and not pending.done():
            return
        if (
            self._access_flush_closing
            or self._connection_quarantined
            or self._quarantine_close_task is not None
            or _monotonic_now() < self._access_flush_not_before
        ):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(
            self._run_background_access_flush(),
            name="engrava-access-buffer-flush",
            context=contextvars.Context(),
        )
        self._access_flush_task = task

        def _forget(done: asyncio.Task[None]) -> None:
            if self._access_flush_task is done:
                self._access_flush_task = None

        task.add_done_callback(_forget)

    async def _run_background_access_flush(self) -> None:
        """Flush the access buffer from the task :meth:`_schedule_access_flush` started.

        Under the write lock, before anything is drained, a transaction this
        task did not open (a manually constructed store whose caller began one)
        makes it end without draining, and no new background flush is scheduled
        for a second. Every ``Exception`` the flush raises (a lock timeout, a
        quarantine, a damaged record, a trigger) is logged once with its type
        and stays here: counts are best-effort telemetry and no reader is told.
        A cancellation (only :meth:`close` cancels this task) propagates.

        """
        try:
            async with self._write_lock:
                if self._db.in_transaction or self._skip_auto_commit:
                    self._access_flush_not_before = _monotonic_now() + _ACCESS_FLUSH_DEFER_SECONDS
                    return
                await self.flush_access_buffer()
        except asyncio.CancelledError:
            raise
        except Exception as error:  # noqa: BLE001 - nothing to raise into; see above
            logger.warning(
                "background access-buffer flush failed (%s); counts are best-effort telemetry",
                type(error).__name__,
            )

    async def flush_access_buffer(self) -> int:
        """Apply buffered access events in a single batched ``UPDATE``.

        Drains the in-process access buffer and folds every pending
        ``(count_delta, last_seen)`` into the ``thought`` table with one
        ``executemany``, the batched write the read path deferred. A thought's
        ``last_accessed_at`` is set to the later of its stored value and the
        buffered one, so a flush never moves it backwards. Ids whose
        thought no longer exists are silently skipped (the row may have been
        deleted since it was buffered; access counts are best-effort).

        Access counts are high-volume regenerable telemetry, so these updates
        are **not** written to the hash-chain journal, unlike the thought
        writes it records. A crash before a flush undercounts,
        which self-heals as access continues.

        Called automatically at the start of a dreaming consolidation cycle
        (see :meth:`consolidate`), before a real (not dry-run) :meth:`run_hygiene`
        reads its candidates, on :meth:`close`, and in the background when the
        buffer reaches three quarters of its cap (one task at a time, outside
        the read that filled it); also safe to call explicitly. A no-op
        returning ``0`` when tracking is disabled or the buffer is empty.

        The buffer is drained only once the store's write lock is held. When
        the call cannot take the lock within its bound it raises
        :class:`~engrava.domain.exceptions.WriteLockTimeoutError` and has
        taken nothing out of the buffer.

        The batched ``UPDATE`` opens a write transaction implicitly. A call
        cancelled while it is queued waits, bounded by ``close_timeout_seconds``,
        for it to run, whether it then completes or fails; a transaction this
        call opened is rolled back, so no part of the batch survives, and the
        cancellation propagates. The same holds for a batch that fails midway
        with no cancellation (a trigger aborting its second update): the error
        propagates after the part already applied is rolled back. The drained
        entries are not restored. Inside a :meth:`suspend_auto_commit` window
        the transaction is the window's.

        Returns:
            The number of buffered access **entries flushed** — the distinct
            thought ids drained from the buffer. This counts entries submitted
            to the batched ``UPDATE``, which is not necessarily the number of
            rows actually updated: an id whose thought was deleted since it was
            buffered matches no row, so it is flushed but updates nothing (the
            counts are best-effort telemetry, so this is not reconciled). If
            *none* of the batch matched a row, this call wrote nothing at all,
            and — like :meth:`delete_thought` — does not commit a caller's own
            open transaction on the strength of that empty batch.

        Raises:
            WriteLockTimeoutError: If this call cannot take the store's write
                lock within ``write_lock_acquire_timeout_seconds``. It has
                drained nothing.

        """
        if not self._access_tracking_enabled or len(self._access_buffer) == 0:
            return 0
        async with self._write_lock:
            # Drain only now that the lock is held, so a flush that cannot
            # take it has drained nothing.
            pending = self._access_buffer.drain()
            if not pending:
                # Another flush took the events while this one waited.
                return 0
            # (delta, last_seen, thought_id) — matches the UPDATE parameter order.
            params = [(delta, ts, tid) for tid, delta, ts in pending]
            # Sampled before anything below touches the connection — same
            # ownership test as delete_thought.
            opened_transaction = not self._db.in_transaction
            cursor = await self._run_implicit_write(
                self._new_recovery(),
                lambda: self._db.executemany(
                    "UPDATE thought SET access_count = access_count + ?, "
                    "last_accessed_at = MAX(COALESCE(last_accessed_at, ''), ?) "
                    "WHERE thought_id = ?",
                    params,
                ),
                unit="flush_access_buffer",
                what="UPDATE",
                owns_transaction=opened_transaction and not self._skip_auto_commit,
            )
            # sqlite3 (and aiosqlite atop it) sums per-statement row counts
            # into a single ``executemany`` rowcount, so this is exact, not an
            # approximation: 0 here means not one entry in the batch matched a
            # still-existing thought, i.e. this call wrote nothing.
            await self._commit_if_written(
                wrote_anything=cursor.rowcount > 0, opened_transaction=opened_transaction
            )
        logger.debug(
            "flushed access buffer: %d entries drained in one batch "
            "(not necessarily the number of rows updated — a deleted "
            "thought's entry still counts here)",
            len(params),
        )
        return len(params)

    # ------------------------------------------------------------------
    # Memory Hygiene — deterministic forgetting loop
    # ------------------------------------------------------------------

    async def run_hygiene(
        self,
        *,
        current_cycle: int | None = None,
        now: datetime.datetime | None = None,
    ) -> HygieneResult:
        """Run one Memory Hygiene pass — archive cold/low-value thoughts.

        A standalone, deterministic, no-LLM forgetting pass: it scores every
        eligible thought with a keep-score (the dreaming signal library under
        the hygiene weight vector, with active-signal redistribution), multiplies
        by the ``decay_function`` hook, and **archives** — reversibly — the
        thoughts whose eviction-score falls below ``eviction_threshold`` and that
        are not protected. When ``auto_gc_enabled`` it then physically
        garbage-collects previously hygiene-archived thoughts once **both** the
        cycle restore window and the wall-clock restore window have elapsed.

        This is the store's primary forgetting entry point; it runs immediately
        and **bypasses** ``check_every_n_cycles`` (that cadence gates only the
        convenience invocation from :meth:`consolidate`). One run performs at most
        one archive stage and at most one GC stage, each independently bounded by
        ``max_evictions_per_run``.

        Safety by construction (mirrors the config defaults):

        * **Archive-not-delete.** The default action flips ``lifecycle_status``
          to ``ARCHIVED`` (reversible, no data loss) via the same mechanism TTL
          archival uses, and stamps ``archived_at_cycle = current_cycle``.
        * **Protection.** A thought is never archived or GC'd when it is
          ``pinned`` or its priority is in ``protected_priorities`` (default
          ``P1``). ``confidence`` is *not* protection.
        * **All-flat fallback.** When no keep-signal is active, the keep-score
          is uninformative, so the archive stage selects **nothing** (the GC
          stage still runs).
        * **Cold-start guards.** Two run-safe additions that only ever *add*
          protection: a per-thought **minimum-inactivity-age gate**
          (``min_inactivity_age_seconds`` — a thought must be untouched for at
          least that many wall-clock seconds before it is archivable) and a
          run-level **access-gate** (the archive stage selects nothing unless a
          usage-history signal, ``frequency`` / ``confirmation`` /
          ``action_outcome``, is active across the pool; the GC stage is not
          gated). Together they stop a fresh or bulk-imported
          store, where cycle-recency degenerates into ingest order, from
          archiving its earliest-ingested rows.
        * **Decay clamp.** The ``decay_function`` return is clamped to
          ``[0.0, 1.0]`` and a non-finite value is treated as ``1.0`` (no decay).
        * **Ordered capped selection.** Archive orders by ``eviction_score ASC,
          updated_cycle ASC, thought_id ASC`` and GC by ``archived_at_cycle ASC,
          thought_id ASC`` before the per-stage cap.
        * **GC keys off hygiene's own bookkeeping.** Only thoughts with a
          non-NULL ``archived_at_cycle`` (i.e. archived *by hygiene*) are ever
          auto-GC'd — a TTL/manually-archived thought (``archived_at_cycle`` is
          ``None``) is left alone.
        * **GC retires the REFLECTIONs a collected thought fed.** Each delete
          archives the ``ACTIVE`` REFLECTIONs consolidated from the collected
          thought that are not pinned or protected, in the delete's own unit, as
          :meth:`delete_thought` does; a trigger that refuses such a retirement
          keeps the thought, and ``gc_count`` does not count it. This is separate
          from the orphan-REFLECTION sweep that runs before the deletes: the sweep
          retires an orphan REFLECTION (see :meth:`retire_orphan_reflections`), whether or not a
          delete follows, and its retirements stay even when every delete is
          vetoed.
        * **Two restore windows.** GC requires a hygiene-archived thought to
          be old enough *cognitively* (the cycle window,
          ``gc_min_archive_age_cycles``) **and**, while
          ``gc_restore_window_seconds`` is greater than zero, in *real time*
          (the wall-clock window, measured against ``now``). A hygiene-archived
          row that predates the ``archived_at`` column (``archived_at`` is
          ``None``) has no real-time stamp and is never auto-GC'd while the
          wall-clock window is active — the irreversible stage fails closed.
          Setting ``gc_restore_window_seconds = 0`` disables the wall-clock
          window (cycle-only).
        * **Dry run.** When ``dry_run`` is set nothing is mutated and nothing is
          journaled; the would-evict set is returned for preview.
        * **Recent reads count.** With access tracking on, reads are counted in
          an in-process buffer and written in a batch (see
          :meth:`flush_access_buffer`). A real run flushes that buffer before it
          reads the candidates, so a thought read a moment ago counts as
          accessed. A dry run neither writes nor drains the buffer: it scores
          the stored rows with the buffered reads laid over them, so its
          would-evict set is the set an identical real run would archive. A
          disabled policy, or a call refused for want of a cycle, leaves the
          buffer alone.

        This is cognitive hygiene, not compliance deletion: GC is best-effort,
        window-gated, and opt-in — it offers no deletion guarantee, legal hold,
        or erasure receipt. **GC is not erasure:** a GC'd thought's content
        survives in the append-only journal (the ``DELETE_THOUGHT`` entry keeps a
        full ``before`` snapshot); GC reclaims the live/queryable working set, it
        does not purge history.

        Args:
            current_cycle: The current cognitive cycle number, driving the
                cycle-based recency / staleness keep-signals and the GC restore
                window. Optional: when omitted (``None``), it is pulled from a
                configured ``cycle_provider`` (an explicit value — including
                ``0`` — always wins). A disabled / absent policy is a no-op that
                needs no cycle, so the value is only required once a real pass is
                about to run.
            now: The wall-clock instant the minimum-inactivity-age gate (archive
                stage) and the wall-clock restore window (GC stage) both measure
                against. Computed **once per run** and threaded into selection,
                the archive re-check (and ``archived_at`` stamp), and the GC
                eligibility cutoff so a run is internally consistent. Optional:
                defaults to ``datetime.now(UTC)``; inject a fixed timezone-aware
                instant to pin both boundaries deterministically in tests /
                benchmarks.

        Returns:
            A :class:`~engrava.infrastructure.sqlite.hygiene.HygieneResult` with
            the archived / GC'd counts, the number of candidates evaluated, the
            ``dry_run`` flag, the would-evict preview (under ``dry_run``), and the
            signals that were flat this run.

        Raises:
            RuntimeError: When no hygiene policy is configured on this store
                (built without ``hygiene_policy`` / ``hygiene_policy`` is
                ``None``) — there is nothing to run.
            ValueError: When a pass is due but no cycle is available — neither an
                explicit ``current_cycle`` nor a configured ``cycle_provider``.
            CycleProviderError: When a configured provider returns an invalid
                value (not an ``int``, a ``bool``, or negative) or its
                ``current_cycle()`` raises an ``Exception`` (the original is the
                ``__cause__``). A ``CycleProviderError`` or a
                ``CorruptRecordError`` the provider raises propagates unchanged.
            WriteLockTimeoutError: On a real (not dry-run) run, when its first
                step, flushing the access buffer, cannot take the store's write
                lock within ``write_lock_acquire_timeout_seconds``. Nothing was
                drained and nothing was archived or collected.
            ConnectionQuarantinedError: When the connection has been
                quarantined (already, or by this call's own failed-unwind
                recovery inside its archive+GC unit).
            CorruptRecordError: If a thought the pass reads or would archive or collect is damaged;
                raised before the archive stage writes.

        """
        return await self._lifecycle.run_hygiene(
            current_cycle=current_cycle,
            now=now,
        )

    async def retire_orphan_reflections(self) -> int:
        """Retire REFLECTIONs whose entire source cluster has left ACTIVE.

        A REFLECTION is a derived synthesis of a live cluster. Once **every**
        thought it was consolidated from is no longer ``ACTIVE`` (all
        ``ARCHIVED`` / ``DONE`` — i.e. the synthesis now summarises nothing
        live), or has left the REFLECTION's scope, or every ``CONSOLIDATED_FROM``
        edge it had is gone because its sources were hard-deleted (see the
        dreaming-sourced case below), the REFLECTION is retired
        ``ACTIVE -> ARCHIVED``. This is the shared
        store-owned implementation used both by dreaming consolidation and by
        the Memory Hygiene GC stage (run there **before** any delete so no
        REFLECTION is left summarising a cluster the delete would empty).

        **This retirement is not a Memory Hygiene archival.** The write below
        is a direct lifecycle flip — unlike hygiene's own archive stage, it
        does *not* stamp ``archived_at_cycle`` / ``archived_at``. Hygiene GC
        only ever reaps a row that hygiene itself archived (selected on
        ``archived_at_cycle IS NOT NULL``), so a REFLECTION this sweep retires
        is structurally never hygiene-GC-eligible — stamping it would make it
        so, which this method is not permitted to decide on the sweep's
        caller's behalf. A retired REFLECTION can still be removed by any
        of: ``engrava gc``, which keeps it if it is protected (see below)
        unless ``--include-pinned`` is given; an explicit
        :meth:`delete_thought`, whatever its protection; or TTL cleanup under
        the ``delete`` strategy, if it carries an expired TTL and is not
        pinned — protection is a hygiene policy, not a TTL exemption, and
        :meth:`delete_thought` removes a row by id regardless of either.

        **Protection.** A REFLECTION that is itself protected — ``pinned``, or
        at a priority in ``protected_priorities`` — is never retired by this
        sweep, exactly like Memory Hygiene's own archive/GC stages. The active
        policy is the store's configured ``hygiene_policy`` when one is set,
        else the library defaults (pinned, or priority ``P1``). A REFLECTION's
        priority defaults to ``DreamingConfig.reflection_default_priority``
        (``P2``), so default dreaming is unaffected; an operator who wants a
        synthesis kept forever pins it or raises its priority into the
        protected set.

        **Paging.** The sweep pages through the unexpired ACTIVE REFLECTIONs
        that ``list_thoughts`` returns, not just the first page, and checks the ids
        of the records it gets back. ``list_thoughts`` orders by ``updated_cycle DESC``
        and is capped per call, so a long-untouched orphan (low ``updated_cycle``) can
        fall beyond a single capped page and never be seen. The candidate set is
        therefore collected by walking successive pages
        (``limit`` / ``offset``) until the first short page.

        **Collect-then-retire ordering.** All candidate ids are gathered into a
        list *first*, and only then retired in a second pass. Retiring flips a
        REFLECTION ``ACTIVE -> ARCHIVED``, which drops it out of the
        ``lifecycle_status="ACTIVE"`` filter; mutating during pagination would
        shift every later page's offset and silently skip rows. Collecting before
        any retirement keeps the sweep's own writes from doing that. Ids are
        de-duplicated defensively: a write by another task between two pages can
        move a row onto a page already read.

        Guards:

        * **100% threshold**: a REFLECTION with at least one live source is
          kept; the synthesis still summarises live members. A source is live
          when it is ``ACTIVE`` **and** in the REFLECTION's own scope
          (``metadata["scope"]``; absent is the default scope), so a REFLECTION
          whose members all moved to another scope is retired, and so is a legacy
          default-scope REFLECTION whose members all sit in other scopes. A mixed
          legacy REFLECTION that still has one live default-scope member stays.
        * **Deleted-sources retirement** — a REFLECTION has no remaining
          ``CONSOLIDATED_FROM`` edges either because it never had any
          (defensive: malformed / legacy), or because every source it was
          consolidated from was hard-deleted, which cascades the edge away with
          it. The two cases are indistinguishable from this row's own state, so
          they are told apart by *how* the REFLECTION was created: dreaming
          always sets ``source_type=KnowledgeSource.DREAMING`` on a REFLECTION
          it creates, so a dreaming-sourced REFLECTION with zero edges is
          treated as fully orphaned (retired, like one whose sources are all
          non-ACTIVE); one that is not dreaming-sourced (for example created
          directly by a caller) is left alone, as a zero-edge all-non-ACTIVE
          rule firing over an empty set would otherwise wrongly retire it too.
        * **Protection** — see above; checked last so a protected REFLECTION is
          never retired regardless of which rule above would otherwise fire.

        The check is a deterministic set query over each candidate's source
        lifecycle statuses — no model call.

        Returns:
            The number of REFLECTIONs retired during this sweep.

        """
        return await self._lifecycle.retire_orphan_reflections()

    def attach_dreaming_extension(self, extension: DreamingConsolidatorProtocol) -> None:
        """Wire a Dreaming consolidator onto this store.

        This is the supported alternative to writing the private
        ``_dreaming_extension`` attribute directly — the two are the same
        underlying slot, so whichever one last ran wins and :meth:`consolidate`
        cannot tell them apart. :meth:`from_config` attaches the consolidator
        its configuration names through this method; it is also the door for
        every other caller (a hand-built store, a downstream integration,
        third-party code).

        Calling this again **replaces** whatever was attached before,
        including one installed by :meth:`from_config` — the same behaviour
        as re-assigning the private attribute. There is no
        separate "already attached" error: a second call is a deliberate
        re-wiring, not a mistake this method can distinguish from one.

        Detaching is deliberately **not** part of this seam. There is no
        supported way to remove an attached extension.

        Args:
            extension: A consolidator satisfying
                :class:`~engrava.domain.protocols.dreaming.DreamingConsolidatorProtocol`.
                This method checks ``extension`` against that
                ``runtime_checkable`` protocol (which looks for a
                ``run_consolidation`` member) and raises below if that check
                fails. The check does not verify the method's parameters or
                that it is a coroutine function, so a same-named but
                wrong-shaped ``run_consolidation`` — sync instead of async, or
                a different signature — passes this check and only fails
                once :meth:`consolidate` actually calls it.

        Raises:
            TypeError: When ``extension`` fails the ``runtime_checkable``
                protocol check above.

        """
        if not isinstance(extension, DreamingConsolidatorProtocol):
            msg = (
                "attach_dreaming_extension() requires a DreamingConsolidatorProtocol "
                f"implementation (an async run_consolidation(store, current_cycle) "
                f"method); got {type(extension).__name__!r}"
            )
            raise TypeError(msg)
        self._dreaming_extension = extension

    async def consolidate(self, *, current_cycle: int | None = None) -> ConsolidationResult:
        """Run one dreaming consolidation cycle on this store.

        The invocable entry point for a store built via :meth:`from_config`
        with ``dreaming.enabled`` — it lets a YAML-only caller run consolidation
        without constructing a consolidator by hand. It first flushes
        any pending access-buffer events (so the ``frequency`` signal sees the
        latest access counts this cycle), then runs the wired extension's
        consolidation with access tracking suppressed for the extension's own
        internal reads (its candidate scans / member resolution are machinery,
        not caller retrievals, and must not feed the frequency signal). The
        searches the run makes are not sampled into the search-latency metric
        either.

        As an operator convenience, when a hygiene policy is configured with
        ``enabled=True`` **and** this cycle satisfies the cadence
        (``current_cycle % check_every_n_cycles == 0``), one Memory Hygiene pass
        runs at the **end** of the cycle — after promotion and the
        orphan-reflection sweep. The hygiene decision logic is independent of
        whether promotion produced anything; its result is not folded into the
        returned :class:`ConsolidationResult` (a hygiene-off store is unchanged).
        An explicit :meth:`run_hygiene` call bypasses this cadence.

        Args:
            current_cycle: The current cognitive cycle number, driving the
                cycle-based recency / staleness signals and promotion age gates.
                Optional: when omitted (``None``), it is pulled from a configured
                ``cycle_provider`` (an explicit value — including ``0`` — always
                wins).

        Returns:
            The :class:`ConsolidationResult` for the run.

        Raises:
            RuntimeError: When dreaming is not enabled/wired on this store
                (built manually, or ``dreaming.enabled`` is false) — there is
                no extension to run.
            ValueError: When no cycle is available — neither an explicit
                ``current_cycle`` nor a configured ``cycle_provider``.
            CycleProviderError: When a configured provider returns an invalid
                value (not an ``int``, a ``bool``, or negative) or its
                ``current_cycle()`` raises an ``Exception`` (the original is the
                ``__cause__``). A ``CycleProviderError`` or a
                ``CorruptRecordError`` the provider raises propagates unchanged.

        """
        if self._dreaming_extension is None:
            msg = (
                "consolidate() requires dreaming to be enabled: build the store via "
                "from_config with extensions.dreaming.enabled = true"
            )
            raise RuntimeError(msg)
        # Resolve after the wiring guard (nothing to run without an extension) and
        # never invent a default. The resolved int is passed explicitly to the
        # inner run + run_hygiene, so the provider is pulled at most once.
        current_cycle = self._require_current_cycle(current_cycle, operation="consolidate()")
        await self.flush_access_buffer()
        # The searches the run makes are machinery: they must not sample the
        # caller-facing search-latency histogram. Task-local and reset in a
        # ``finally``, so a failure or a cancellation cannot leave it set.
        metrics_token = _SUPPRESS_SEARCH_METRICS.set(True)
        try:
            async with self.suppress_access_tracking():
                result = await self._dreaming_extension.run_consolidation(self, current_cycle)
                if self._hygiene_due(current_cycle):
                    await self.run_hygiene(current_cycle=current_cycle)
        finally:
            _SUPPRESS_SEARCH_METRICS.reset(metrics_token)
        return result

    def _hygiene_due(self, current_cycle: int) -> bool:
        """Report whether the ``consolidate()`` convenience hygiene pass runs.

        The convenience invocation runs only when a hygiene policy is configured
        and enabled and this cycle satisfies ``check_every_n_cycles`` (the cadence
        gate applies **only** to this ``consolidate()``-driven invocation — an
        explicit :meth:`run_hygiene` bypasses it).

        Args:
            current_cycle: The current cognitive cycle number.

        Returns:
            ``True`` when the cadence-gated hygiene pass should run this cycle.

        """
        policy = self._hygiene_policy
        return (
            policy is not None
            and policy.enabled
            and current_cycle % policy.check_every_n_cycles == 0
        )

    # ------------------------------------------------------------------
    # ActionRecord CRUD
    # ------------------------------------------------------------------

    async def create_action(self, action: ActionRecord) -> ActionRecord:
        """Persist a new action record.

        When the created action already has a **terminal** status
        (``CONFIRMED`` / ``FAILED``) it is outcome-affecting, so the source
        thought's ``action_outcome_score`` is recomputed in the same
        transaction (see :meth:`_recompute_action_outcome`). A non-terminal
        create leaves the score untouched, so an action-free -- or
        only-in-flight -- store never writes an outcome score.

        **The action write and the recompute's write + journal entry are one
        failure-atomic unit**, via :meth:`_write_readback_savepoint` — see
        :meth:`update_thought` for what that protects against. The action's
        own ``INSERT`` is not itself journaled (a separate, tracked gap), but
        a failed or cancelled recompute append still unwinds it: wrapping only
        the recompute would leave the action row pending after a failed call.

        Args:
            action: The action record to create.

        Returns:
            The persisted action record.

        Raises:
            CorruptRecordError: If the action's status is terminal and its source thought is
                damaged; the action is not written.

        """
        async with self._write_lock:
            async with self._write_readback_savepoint("create_action", begin="IMMEDIATE"):
                if action.status in _TERMINAL_ACTION_STATUSES:
                    # The recompute below rewrites the source thought, so a
                    # damaged source refuses the call before the action is written.
                    await self._refuse_damaged_thoughts([action.source_thought_id])
                await self._db.execute(
                    "INSERT INTO action "
                    "(action_id, source_thought_id, action_type, intent, "
                    " status, verification_status, raw_metrics_json) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        action.action_id,
                        action.source_thought_id,
                        action.action_type.value,
                        action.intent,
                        action.status.value,
                        action.verification_status.value,
                        action.raw_metrics_json,
                    ),
                )
                if action.status in _TERMINAL_ACTION_STATUSES:
                    await self._recompute_action_outcome(action.source_thought_id)
            await self._maybe_commit()
        return action

    async def update_action(
        self,
        action_id: str,
        *,
        status: ActionStatus | None = None,
        verification_status: VerificationStatus | None = None,
        expected_revision: RevisionToken | None = None,
    ) -> ActionRecord:
        """Advance a stored action's status and/or verification status.

        The action's own state machine governs ``status`` changes: a change
        is validated via :meth:`ActionRecord.evolve` (which calls
        ``can_transition_to``), so an illegal jump (e.g. ``PLANNED`` →
        ``CONFIRMED``) raises :class:`InvalidTransitionError`. Transition
        validation applies **only when ``status`` actually changes** — a
        verification-only update never touches the status machine and is
        therefore permitted in **any** status, including a terminal
        ``CONFIRMED`` / ``FAILED`` action (verification legitimately advances
        while the status stays terminal). The transition is validated against the
        record *this* call read. On a real change the write carries a
        ``revision`` guard exactly like :meth:`update_thought`'s: the row's
        ``revision`` at the start of this call is checked by the same ``UPDATE``
        that assigns ``revision + 1``. A no-op (below) issues no ``UPDATE``
        at all, so, without ``expected_revision``, it cannot go stale. The
        read, the transition check, and the write share the same
        task-reentrant :attr:`_write_lock` critical section every other guarded
        write on this instance uses, so a competing move issued by
        a *different task on this instance* cannot land in that window —
        it is delayed until this call's write has committed, and then it
        validates against the state this call actually left. ``verification_status``
        is not gated
        by the lifecycle state: it may be set on a non-terminal action too, but
        such an action contributes nothing to ``action_outcome_score`` (the
        aggregate counts only terminal actions), so a premature verification
        mark is harmless — it takes effect only once the action is terminal.

        A **no-op** update — every supplied field already equals the stored
        value — returns the unchanged record and is **fully side-effect-free**:
        no persisted write, no journal entry, no feedback recompute, and (since
        it writes nothing) no commit — it never flushes unrelated pending
        writes on the connection. With ``expected_revision`` a no-op is checked
        first: under a stale token it raises ``StaleDataError`` instead of
        returning (see below), and under a current token it is as side-effect
        free as above.

        On a real change **only the column that changed** is written — a
        status-only update does not re-assert the verification column it read a
        moment ago, so a verification recorded by another writer meanwhile is
        not rolled back. The mutation is journaled as ``UPDATE_ACTION`` (only
        when journaling is enabled), and the source thought's
        ``action_outcome_score`` is recomputed when the change is
        **outcome-affecting** — that is, when it lands a terminal status, or
        changes ``verification_status`` on an already-terminal action. A purely
        non-terminal move (e.g. ``PLANNED`` → ``EXECUTING``) is journaled but
        triggers no recompute. The record returned is read back from storage
        after the write, and the journal ``after`` image is the same read-back.

        **The write, its confirming read-back, and its journal entry are one
        failure-atomic unit**, via :meth:`_write_readback_savepoint` — see
        :meth:`update_thought` for what that protects against and how it
        treats a caller-owned transaction. The ``UPDATE`` also captures its
        cursor and rejects a zero-row match immediately: without that check,
        a row deleted after the initial read (so the ``UPDATE`` matches
        nothing) and re-created under the same ``action_id`` before the
        read-back runs would be reported as though this call had updated it,
        when it had written nothing at all.

        **A token held across calls (opt-in).** ``expected_revision`` takes the
        token a :meth:`get_action_versioned` read returned. The update is then
        refused with :class:`~engrava.domain.exceptions.StaleDataError` if the
        action's ``revision`` moved since that read, or if ``engrava restore``
        completed on the database since then, whatever the call itself would have
        done. The order of refusals is fixed, as in :meth:`update_thought`: a
        token that cannot belong to this call
        (:class:`~engrava.domain.exceptions.InvalidRevisionTokenError`), then
        an absent action (``ActionNotFoundError``, as without a token), then a
        stale token (compared right after the row is read), and only then the
        no-op short-circuit and the transition check. A stale token is
        therefore reported even for an update the stored action would have
        refused, and also for one that changes nothing: with a token, a no-op
        is not a success when the token is stale. A no-op under a current token
        returns the stored action, writes nothing, bumps no ``revision`` and
        commits nothing. When an ``UPDATE`` runs, it also requires, in the same
        statement that checks the ``revision``, that the stored restore epoch
        is still the one the check saw, so a restore that commits between the
        check and the write cannot slip through. The source thought's outcome
        score is recomputed only after a successful write, so a refusal
        recomputes nothing. Without ``expected_revision`` the call behaves as
        described above.

        Args:
            action_id: UUID of the action to update.
            status: New status, or ``None`` to leave the status unchanged.
            verification_status: New verification status, or ``None`` to
                leave it unchanged.
            expected_revision: Keyword-only. A token from
                :meth:`get_action_versioned` for this action. ``None`` (the
                default) skips the check.

        Returns:
            The stored action record (or, for a no-op, the unchanged record).

        Raises:
            InvalidRevisionTokenError: If ``expected_revision`` is malformed,
                has an unknown version prefix, or was issued for another
                entity type or another id. Raised before anything is read.
            ActionNotFoundError: If the action does not exist at the initial
                read.
            StaleDataError: If a real change's guarded ``UPDATE`` matches no
                row — another guarded write landed on this row since it was
                read here (including a delete, and including a delete
                followed by a different row recreated under the same
                ``action_id`` before the read-back could run), or, with
                ``expected_revision``, the token's revision or restore epoch
                is not the current one. Nothing of this update is written
                when it is raised.
            InvalidTransitionError: If a real ``status`` change is illegal
                per the action state machine.
            MalformedRestoreEpochError: With ``expected_revision``, if the
                stored restore epoch is not a non-negative integer.
            WriteContentionError: The guarded write could not proceed because
                the connection reported lock contention.
            CorruptRecordError: As :meth:`create_action`, for a change that recomputes the source's
                outcome.

        """
        expectation = self._decode_entity_token(
            expected_revision, entity="action", entity_id=action_id
        )
        async with self._write_lock:
            action_row, epoch_fingerprint = await self._read_action_row_for_write(
                action_id, expectation
            )
            current = _row_to_action(action_row)
            guarded_revision = int(action_row["revision"])

            status_changes = status is not None and status != current.status
            verification_changes = (
                verification_status is not None
                and verification_status != current.verification_status
            )
            if not status_changes and not verification_changes:
                # No-op: nothing to persist, journal, or recompute.
                return current

            changes: dict[str, object] = {}
            if status_changes:
                changes["status"] = status
            if verification_changes:
                changes["verification_status"] = verification_status
            # ``evolve`` validates the status transition when ``status``
            # changes and is a no-op validation-wise for a verification-only
            # change.
            updated = current.evolve(**changes)

            # Write only the column(s) this call moves: a status-only update
            # must not re-assert the verification column it read a moment
            # ago, which would roll back a verification recorded by another
            # writer meanwhile.
            columns: dict[str, object] = {}
            if status_changes:
                columns["status"] = updated.status.value
            if verification_changes:
                columns["verification_status"] = updated.verification_status.value

            guard, guard_params = self._revision_write_guard(
                "action_id", action_id, guarded_revision, epoch_fingerprint
            )
            if updated.status in _TERMINAL_ACTION_STATUSES:
                # An outcome-affecting change recomputes the source thought's score
                # below; a damaged source refuses it before the action is written.
                # Read before the unit opens: its transaction is deferred, and a
                # read inside it would pin a snapshot a competing writer can outdate
                # before this call's guarded write, which then fails busy instead of
                # being refused as stale.
                await self._refuse_damaged_thoughts([current.source_thought_id])
            async with self._write_readback_savepoint("update_action_readback", begin="DEFERRED"):
                cursor = await self._execute_revision_guarded_write(
                    _build_update_sql("action", columns, guard, bump_column="revision"),
                    (*columns.values(), *guard_params),
                    operation="update_action",
                )
                if cursor.rowcount == 0:
                    raise StaleDataError(
                        entity_type="ActionRecord",
                        entity_id=action_id,
                        expected_version=guarded_revision,
                    )

                persisted = await self._read_back_action(action_id)

                if self._journal is not None:
                    await self._journal.append(
                        mutation_type="UPDATE_ACTION",
                        target_id=action_id,
                        delta={
                            "before": {
                                "status": current.status.value,
                                "verification_status": current.verification_status.value,
                            },
                            "after": {
                                "status": persisted.status.value,
                                "verification_status": persisted.verification_status.value,
                            },
                        },
                    )

                # Outcome-affecting iff the change lands a terminal status, or
                # changes verification on an already-terminal action. Because
                # the aggregate reads both status and verification, a
                # verification change on a terminal action IS
                # outcome-affecting. Run inside the same unit as the action's
                # own write and journal entry above: a failed or cancelled
                # recompute append must unwind the action write too, not just
                # its own score write, so wrapping only the recompute is not
                # enough on its own.
                lands_terminal = status_changes and persisted.status in _TERMINAL_ACTION_STATUSES
                verifies_terminal = (
                    verification_changes and persisted.status in _TERMINAL_ACTION_STATUSES
                )
                if lands_terminal or verifies_terminal:
                    await self._recompute_action_outcome(persisted.source_thought_id)

            await self._maybe_commit()
        return persisted

    async def _read_back_action(self, action_id: str) -> ActionRecord:
        """Re-read an action a write just landed on.

        The counterpart of :py:meth:`_read_back_thought` for actions.

        Args:
            action_id: UUID of the action.

        Returns:
            The action as it is stored now.

        Raises:
            ActionNotFoundError: If the row no longer exists, so the write
                cannot be confirmed and no record may be reported for it.

        """
        action = await self._get_action(action_id)
        if action is None:
            raise ActionNotFoundError(action_id)
        return action

    async def _get_action(self, action_id: str) -> ActionRecord | None:
        """Fetch a single action by its ID, or ``None`` when absent.

        Args:
            action_id: UUID of the action.

        Returns:
            The action record, or ``None`` if not found.

        """
        row = await self._get_action_row(action_id)
        return _row_to_action(row) if row is not None else None

    async def _get_action_row(self, action_id: str) -> aiosqlite.Row | None:
        """Fetch the raw ``action`` row by id, or ``None`` when absent.

        The counterpart of :py:meth:`_get_thought_row` / :py:meth:`_get_edge_row`
        for actions: :meth:`update_action` needs the raw ``revision`` column
        for its guard, which :meth:`_get_action`'s mapped
        :class:`~engrava.domain.models.action.ActionRecord` does not carry (it
        is not a domain-model field — see :meth:`update_thought` for why).

        Args:
            action_id: UUID of the action.

        Returns:
            The raw row, or ``None`` if not found.

        """
        cursor = await self._db.execute("SELECT * FROM action WHERE action_id = ?", (action_id,))
        return await cursor.fetchone()

    async def _read_action_row_for_write(
        self, action_id: str, expectation: DecodedRevisionToken | None
    ) -> tuple[aiosqlite.Row, str | None]:
        """Read the action row a guarded write starts from, applying the early check.

        The counterpart of :meth:`_read_thought_row_for_write`. Without an
        expectation this is the plain row read :meth:`update_action` starts
        with. With one, the row is read together with the restore
        epoch (one statement), and the token must name exactly that epoch and
        the row's ``revision``. This runs before the no-op short-circuit and
        the transition check, so a caller whose token is stale hears
        ``StaleDataError`` rather than a silent success or whatever the changed
        row would have tripped. It runs before any write unit opens: nothing is
        open to unwind, and a caller's own transaction is left as it was.

        Args:
            action_id: UUID of the action.
            expectation: The decoded ``expected_revision``, or ``None``.

        Returns:
            The raw row, and the fingerprint of the stored epoch the read saw
            (to be bound into the guarded write), or ``None`` for it when no
            expectation was given.

        Raises:
            ActionNotFoundError: If the action does not exist.
            MalformedRestoreEpochError: If an expectation was given and the
                stored restore epoch is not a non-negative integer.
            StaleDataError: If the token's epoch or revision is not the
                current one.

        """
        if expectation is None:
            row = await self._get_action_row(action_id)
            if row is None:
                raise ActionNotFoundError(action_id)
            return row, None
        read = await self._get_row_versioned("action", action_id)
        if read is None:
            raise ActionNotFoundError(action_id)
        self._require_current_version(
            expectation, read, entity_type="ActionRecord", entity_id=action_id
        )
        return read.row, read.fingerprint

    async def _recompute_action_outcome(self, thought_id: str) -> None:
        """Recompute and persist a thought's denormalised ``action_outcome_score``.

        **Write-lock classification: under the lock via callers.** Called
        only from ``create_action`` and ``update_action``, both of which hold
        ``_write_lock`` around their entire body, including this call.

        Full, idempotent recompute: reads **all** of the thought's actions
        via :meth:`get_actions` (a seek on ``idx_action_source_thought``),
        takes the mean outcome value over its terminal actions (see
        :func:`_aggregate_action_outcome`), and writes the result directly to
        ``thought.action_outcome_score``. Because the new value is a pure
        function of the current action set, running it twice with no
        intervening action change converges to the same score.

        The write is a direct column update (it deliberately does not touch
        ``updated_cycle`` or ``updated_at``, so it is not an optimistic-
        concurrency mutation). When journaling is enabled the change is
        journaled as an ``UPDATE_THOUGHT`` before/after delta over the single
        column. A missing thought (already cascade-deleted) is a silent
        no-op: the ``UPDATE`` simply matches no row.

        Args:
            thought_id: UUID of the thought whose score to recompute.

        """
        before_row = await self._get_thought_row(thought_id) if self._journal is not None else None

        actions = await self.get_actions(thought_id)
        new_score = _aggregate_action_outcome(actions)

        cursor = await self._db.execute(
            "UPDATE thought SET action_outcome_score = ? WHERE thought_id = ?",
            (new_score, thought_id),
        )
        if cursor.rowcount == 0:
            # Thought is gone (cascade-deleted) — nothing to journal.
            return

        if self._journal is not None and before_row is not None:
            before = self._row_to_thought(before_row)
            after = before.model_copy(update={"action_outcome_score": new_score})
            await self._journal.append(
                mutation_type="UPDATE_THOUGHT",
                target_id=thought_id,
                delta={
                    "before": before.model_dump(mode="json"),
                    "after": after.model_dump(mode="json"),
                },
            )

    async def get_action_versioned(self, action_id: str) -> Versioned[ActionRecord] | None:
        """Retrieve an action by its ID, together with a token for the version read.

        The caller-held half of optimistic concurrency, for actions: keep the
        token, and pass it back as ``expected_revision`` to a later
        :meth:`update_action` on this action. The write is then refused with
        :class:`~engrava.domain.exceptions.StaleDataError` if the action's
        ``revision`` moved in between, an update that changes nothing included. See
        :meth:`get_thought_versioned` for what the token is.

        This reads one action by id; :meth:`get_actions` returns the list
        linked to a thought. Like it, this
        runs no retrieval hook and buffers no access. The row, the restore
        epoch and the token's revision are read in one statement, so they come
        from one snapshot.

        Args:
            action_id: UUID of the action.

        Returns:
            The record and its token, or ``None`` if the action is not found.

        Raises:
            MalformedRestoreEpochError: If the action exists and the stored
                restore epoch is not a non-negative integer.

        """
        read = await self._get_row_versioned("action", action_id)
        if read is None:
            return None
        token = encode_revision_token(
            epoch=read.epoch,
            entity="action",
            entity_id=read.row["action_id"],
            revision=int(read.row["revision"]),
        )
        return Versioned(record=_row_to_action(read.row), token=token)

    async def get_actions(self, thought_id: str) -> list[ActionRecord]:
        """Retrieve actions linked to a thought.

        Args:
            thought_id: UUID of the thought.

        Returns:
            List of action records.

        """
        cursor = await self._db.execute(
            "SELECT * FROM action WHERE source_thought_id = ?", (thought_id,)
        )
        rows = await cursor.fetchall()
        return [_row_to_action(r) for r in rows]


# ------------------------------------------------------------------
# Row -> Domain mapper functions (private, module-level)
# ------------------------------------------------------------------


def _row_to_edge(row: aiosqlite.Row, *, codec: str | None) -> EdgeRecord:
    """Map a SQLite row to an EdgeRecord domain model.

    The metadata is decoded and validated as a thought's is (see
    :func:`_read_stored_payloads`), so an edge whose ``metadata_json`` cannot
    become its record is named, not reported as a bare decoding error.

    Args:
        row: A row from the edge table.
        codec: The Python codec of the database encoding, for a payload fetched as
            bytes; ``None`` when the store has not read it.

    Returns:
        An EdgeRecord domain model.

    Raises:
        CorruptRecordError: If the stored ``metadata_json`` cannot become the
            edge's metadata.

    """
    keys = row.keys()
    source_raw = row["source"] if "source" in keys else None
    decay_raw = row["decay_multiplier"] if "decay_multiplier" in keys else 1.0
    valid_from_raw = row["valid_from"] if "valid_from" in keys else None
    valid_until_raw = row["valid_until"] if "valid_until" in keys else None
    # Read + decode metadata mirroring ``_row_to_thought``. The read side is
    # coupled to the ``update_edge`` write: an un-patched reader would yield
    # ``metadata={}`` for ``current``, so ``update_edge``'s merge would silently
    # wipe stored edge metadata on every partial update.
    metadata_json_raw = row["metadata_json"] if "metadata_json" in keys else "{}"
    # First repeat wins, as in SQLite's ``json_extract`` (see ``_row_to_thought``);
    # the decoding and the check are the thought's (see ``_read_stored_payloads``).
    payloads = _read_stored_payloads(
        metadata_json_raw, None, codec=codec, adapter=_EDGE_METADATA_ADAPTER, has_provenance=False
    )
    _refuse_if_damaged("edge", row["edge_id"], payloads)
    return EdgeRecord(
        edge_id=row["edge_id"],
        from_thought_id=row["from_thought_id"],
        to_thought_id=row["to_thought_id"],
        edge_type=EdgeType(row["edge_type"]),
        weight=row["weight"],
        created_cycle=row["created_cycle"],
        source=KnowledgeSource(source_raw) if source_raw else KnowledgeSource.EXPERIENCE,
        # ``is not None``, never truthiness: ``0.0`` is a valid decay (the field
        # is bounded ``ge=0.0``, not ``gt=0.0``) and it is falsy, so a truthiness
        # fallback reports the ``1.0`` default for a row the database says is
        # ``0.0``. The fallback exists only for a row that predates the column.
        decay_multiplier=float(decay_raw) if decay_raw is not None else 1.0,
        valid_from=valid_from_raw,
        valid_until=valid_until_raw,
        metadata=payloads.metadata,
    )


def _refuse_self_edge(from_thought_id: str, to_thought_id: str) -> None:
    """Refuse an edge whose two endpoints are the same thought.

    A self-edge links a thought to itself, which carries no relation between two
    thoughts and counted twice in the graph boost (the adjacency read finds it from
    both ends). It is refused on write; one already stored stays readable.

    Args:
        from_thought_id: The edge's origin thought.
        to_thought_id: The edge's target thought.

    Raises:
        ValueError: If both endpoints are the same thought id.

    """
    if from_thought_id == to_thought_id:
        msg = (
            "An edge cannot connect a thought to itself: from_thought_id and "
            f"to_thought_id are both {from_thought_id!r}"
        )
        raise ValueError(msg)


def _edge_to_core_columns(edge: EdgeRecord) -> dict[str, object]:
    """Map an EdgeRecord to the column values an UPDATE may write.

    The edge counterpart of
    :py:meth:`SqliteEngravaCore._thought_to_core_columns`, keyed by column name
    so an update writes only the columns it owns. ``edge_id`` is absent — it
    identifies the row being updated.

    Args:
        edge: The edge record to encode.

    Returns:
        Mapping of column name to the SQL value for that column.

    """
    return {
        "from_thought_id": edge.from_thought_id,
        "to_thought_id": edge.to_thought_id,
        "edge_type": edge.edge_type.value,
        "weight": edge.weight,
        "created_cycle": edge.created_cycle,
        "source": edge.source.value,
        "decay_multiplier": edge.decay_multiplier,
        "valid_from": edge.valid_from,
        "valid_until": edge.valid_until,
        "metadata_json": json.dumps(edge.metadata, ensure_ascii=False),
    }


def _row_to_action(row: aiosqlite.Row) -> ActionRecord:
    """Map a SQLite row to an ActionRecord domain model.

    Args:
        row: A row from the action table.

    Returns:
        An ActionRecord domain model.

    """
    return ActionRecord(
        action_id=row["action_id"],
        source_thought_id=row["source_thought_id"],
        action_type=ActionType(row["action_type"]),
        intent=row["intent"],
        status=ActionStatus(row["status"]),
        verification_status=VerificationStatus(row["verification_status"]),
        raw_metrics_json=row["raw_metrics_json"],
    )


def _row_to_embedding(row: aiosqlite.Row) -> EmbeddingRecord:
    """Map a SQLite row to an EmbeddingRecord domain model.

    Args:
        row: A row from the embedding table.

    Returns:
        An EmbeddingRecord domain model.

    """
    return EmbeddingRecord(
        embedding_id=row["embedding_id"],
        owner_type=row["owner_type"],
        owner_id=row["owner_id"],
        model_name=row["model_name"],
        dimension=row["dimension"],
        vector_blob=row["vector_blob"],
        created_at=row["created_at"],
    )


def _encode_consolidated(value: list[str] | None) -> str | None:
    """Encode consolidated_from list as JSON string for storage.

    Args:
        value: List of source thought IDs, or None.

    Returns:
        JSON string, or None.

    """
    if value is None:
        return None
    return json.dumps(value)


def _decode_consolidated(raw: str | None) -> list[str] | None:
    """Decode consolidated_from JSON string from storage.

    Args:
        raw: JSON string from database, or None.

    Returns:
        List of source thought IDs, or None.

    """
    if raw is None:
        return None
    result: list[str] = json.loads(raw)
    return result


def _encode_provenance(value: ProvenanceContext | None) -> str | None:
    """Encode the optional provenance sub-model as a JSON string for storage.

    ``None`` maps to ``None`` (a SQL NULL) so a thought with no provenance
    writes a NULL ``provenance`` column.  When present, ``model_dump_json``
    produces a compact JSON document with the ``json_extract`` identity paths
    (``$.session_id`` / ``$.actor_id``) the expression indexes read.

    Args:
        value: The provenance sub-model, or ``None``.

    Returns:
        The JSON-serialised provenance document, or ``None``.

    """
    if value is None:
        return None
    return value.model_dump_json()


#: The two columns of a ``thought`` row whose JSON payloads are checked before
#: hydration (``consolidated_from`` is not one of them). In a UTF-8 database the
#: by-hash lookup selects them as bytes (see
#: :meth:`SqliteEngravaCore._candidate_select_list`).
_STORED_PAYLOAD_COLUMNS: Final = frozenset({"metadata_json", "provenance"})

#: Validates a decoded ``metadata_json`` against the type of the
#: ``ThoughtRecord.metadata`` field itself, so a check made before hydration and
#: the record's own validation cannot disagree.
_THOUGHT_METADATA_ADAPTER: Final[TypeAdapter[Any]] = TypeAdapter(
    cast("Any", ThoughtRecord.model_fields["metadata"].annotation)
)


#: The codec that reads a stored payload's bytes, by the encoding ``PRAGMA
#: encoding`` reports. SQLite reads a BLOB as text in the database encoding, so
#: the bytes are read the same way here.
_PAYLOAD_CODECS: Final = {"UTF-8": "utf-8", "UTF-16LE": "utf-16-le", "UTF-16BE": "utf-16-be"}


async def _read_payload_codec(db: aiosqlite.Connection) -> str:
    """Return the Python codec of the database's text encoding (``PRAGMA encoding``).

    Args:
        db: An open connection.

    Returns:
        ``utf-8``, ``utf-16-le`` or ``utf-16-be``.

    """
    cursor = await db.execute("PRAGMA encoding")
    encoding_row = await cursor.fetchone()
    # ``PRAGMA encoding`` always answers with one row.
    name = str(encoding_row[0]) if encoding_row is not None else "UTF-8"
    return _PAYLOAD_CODECS[name.upper()]


async def _payload_safe_columns(
    db: aiosqlite.Connection, table: Literal["thought", "edge"], codec: str
) -> str:
    """Build a select list of every column of ``table``, its payload columns read safely.

    In a UTF-8 database ``metadata_json`` and ``provenance`` are selected as
    ``CAST(... AS BLOB)`` under their own names, so the driver never converts their
    text: bytes that are not valid UTF-8 would otherwise fail the fetch of the row
    with an error that quotes them. A UTF-16 database converts text for the driver
    and repairs malformed UTF-16 while doing it, so its columns are selected as
    they are. Either way a payload arrives as text or as bytes the caller reads
    with :func:`_stored_text`.

    Args:
        db: An open connection.
        table: ``"thought"`` or ``"edge"``.
        codec: The database's codec, from :func:`_read_payload_codec`.

    Returns:
        A comma-separated select list in the table's own column order.

    """
    is_utf8 = codec == _PAYLOAD_CODECS["UTF-8"]
    cursor = await db.execute(f"PRAGMA table_info({table})")
    names = [str(row[1]) for row in await cursor.fetchall()]
    return ", ".join(
        f'CAST("{name}" AS BLOB) AS "{name}"'
        if is_utf8 and name in _STORED_PAYLOAD_COLUMNS
        else f'"{name}"'
        for name in names
    )


async def _refuse_damaged_stored_thoughts(
    db: aiosqlite.Connection, thought_ids: Sequence[str]
) -> None:
    """Raise :class:`CorruptRecordError` if any of these stored thoughts is damaged.

    Reads only the two payloads of each row, in chunks, and judges them as hydration
    does. The first damaged record in ``thought_ids`` order is named. An id that
    names no row is not an error here (the write that follows reports it).
    Nothing is written, and the error is raised outside every
    handler, so it carries no cause and no context.

    Args:
        db: An open connection.
        thought_ids: The ids of the thoughts a unit would write, in the order it
            would meet them.

    Raises:
        CorruptRecordError: Naming the first damaged thought.

    """
    if not thought_ids:
        return
    codec = await _read_payload_codec(db)
    is_utf8 = codec == _PAYLOAD_CODECS["UTF-8"]
    # A column the table lacks (a schema older than the one that added it) holds no
    # payload; naming it would read as a string literal, so it is selected as NULL.
    cursor = await db.execute("PRAGMA table_info(thought)")
    present = {str(row[1]) for row in await cursor.fetchall()}
    columns = ", ".join(
        (f'CAST("{name}" AS BLOB) AS "{name}"' if is_utf8 else f'"{name}"')
        if name in present
        else f'NULL AS "{name}"'
        for name in ("metadata_json", "provenance")
    )
    found: dict[str, _StoredPayloads] = {}
    for start in range(0, len(thought_ids), _SQLITE_MAX_VARS):
        chunk = list(thought_ids[start : start + _SQLITE_MAX_VARS])
        placeholders = ", ".join("?" for _ in chunk)
        cursor = await db.execute(
            f"SELECT thought_id, {columns} FROM thought WHERE thought_id IN ({placeholders})",  # noqa: S608 -- columns are module constants; the ids are bound
            chunk,
        )
        for row in await cursor.fetchall():
            found[str(row[0])] = _read_stored_payloads(row[1], row[2], codec=codec)
    for thought_id in thought_ids:
        payloads = found.get(thought_id)
        if payloads is not None:
            _refuse_if_damaged("thought", thought_id, payloads)


def _stored_text(raw: str | bytes, *, codec: str | None) -> str:
    """Return a stored payload as text; bytes are decoded strictly in ``codec``.

    SQLite reads a payload stored as a BLOB, or selected with ``CAST(... AS
    BLOB)``, as text in the database encoding, so ``codec`` is the one of the
    database (see :data:`_PAYLOAD_CODECS`): strict UTF-8 in a UTF-8 database,
    strict UTF-16 of the database's byte order in a UTF-16 one. No byte order mark
    is sniffed or skipped, and bytes the codec cannot decode (an odd length, a
    lone surrogate) are an error, not a repaired text. There is no default: text
    needs no codec, and bytes with none are a bug of the caller, which did not read
    the database encoding before it fetched the row.

    Args:
        raw: The column value: text, or bytes when the row was selected with
            ``CAST(... AS BLOB)`` or the value is stored as a BLOB.
        codec: The Python codec of the database encoding, or ``None`` when the
            store has not read it.

    Returns:
        The same text for a ``str``; the decoding for bytes.

    Raises:
        UnicodeDecodeError: If bytes are not valid in ``codec``.
        RuntimeError: If ``raw`` is bytes and ``codec`` is ``None``.

    """
    if not isinstance(raw, bytes):
        return raw
    if codec is None:
        msg = "stored payload bytes reached a decoder before the database encoding was read"
        raise RuntimeError(msg)
    return raw.decode(codec)


def _scope_key_of_stored(raw: str | bytes | None, *, codec: str | None) -> ScopeKey:
    """Return the partition key of a stored ``metadata_json`` column value.

    As :func:`~engrava.domain.scope.scope_key_of_json`, for a value that may be
    bytes: bytes the database encoding cannot decode are not JSON, so they get
    :data:`~engrava.domain.scope.MALFORMED_SCOPE_KEY`, as for SQLite's ``json_valid``.
    The nesting limit is the one measured on the running SQLite (see
    :func:`~engrava.infrastructure.sqlite.json_depth.sqlite_json_max_depth`).

    Args:
        raw: The column value: text, bytes, or ``None``.
        codec: The Python codec of the database encoding, or ``None`` when the
            store has not read it.

    Returns:
        The partition key.

    """
    try:
        text = None if raw is None else _stored_text(raw, codec=codec)
    except UnicodeDecodeError:
        return MALFORMED_SCOPE_KEY
    return scope_key_of_json(text, max_depth=sqlite_json_max_depth())


def _checked_scope_key(thought_id: str, raw: str | bytes | None, *, codec: str | None) -> ScopeKey:
    """Return the partition key of a thought's stored ``metadata_json``, refusing a damaged one.

    A document that cannot become metadata (the check every read of the row makes) is
    a damaged record, not a scope: the key it would get from :func:`_scope_key_of_stored`
    is the malformed one. It raises instead, naming the thought and never the
    stored text. A document that decodes keeps
    the key the decoder gives it, including one outside the scope grammar, and an empty
    document (which hydrates as empty metadata) keeps the malformed key.

    Args:
        thought_id: The id of the thought the document belongs to.
        raw: The ``metadata_json`` column, as text or bytes.
        codec: The Python codec of the database encoding.

    Returns:
        The partition key.

    Raises:
        CorruptRecordError: If the document cannot become metadata.

    """
    found = _read_stored_payloads(raw, None, codec=codec, has_provenance=False)
    _refuse_if_damaged("thought", thought_id, found)
    return _scope_key_of_stored(raw, codec=codec)


def _decode_stored_metadata(
    raw: str | bytes | None, *, codec: str | None
) -> dict[str, MetadataValue]:
    """Decode a stored ``metadata_json`` the way hydration reads it.

    First repeat wins, as in SQLite's ``json_extract``: a hand-written row that
    repeats a key must read the same here as through every filter and lookup.
    An empty or absent column is empty metadata. The result is not yet
    validated; ``ThoughtRecord`` does that when the record is built.

    Args:
        raw: The ``metadata_json`` column, as text or bytes.
        codec: The Python codec of the database encoding, for bytes; ``None``
            when the store has not read it.

    Returns:
        The decoded metadata.

    Raises:
        UnicodeDecodeError: If bytes are not valid in ``codec``.
        RuntimeError: If ``raw`` is bytes and ``codec`` is ``None``.
        ValueError: If the text is not JSON (``JSONDecodeError``) or holds an
            integer past Python's digit limit.
        RecursionError: If the nesting is too deep to decode.

    """
    if not raw:
        return {}
    decoded: dict[str, MetadataValue] = json.loads(
        _stored_text(raw, codec=codec), object_pairs_hook=first_pair_wins
    )
    return decoded


def _decode_provenance(raw: str | bytes | None, *, codec: str | None) -> ProvenanceContext | None:
    """Decode a stored provenance JSON string back into the sub-model.

    A NULL column (``raw is None``) round-trips to ``None`` — the byte-identical
    default for a thought created without provenance.

    Args:
        raw: JSON from the ``provenance`` column, as text or bytes, or ``None``.
        codec: The Python codec of the database encoding, for bytes; ``None``
            when the store has not read it.

    Returns:
        The reconstructed :class:`~engrava.domain.models.provenance.ProvenanceContext`,
        or ``None``.

    Raises:
        UnicodeDecodeError: If bytes are not valid in ``codec``.
        ValidationError: If the text is not a provenance object.

    """
    if raw is None:
        return None
    return ProvenanceContext.model_validate_json(_stored_text(raw, codec=codec))


def _validate_stored_payloads(
    metadata_raw: str | bytes | None, provenance_raw: str | bytes | None, *, codec: str | None
) -> None:
    """Decode and validate a row's two stored payloads, exactly as hydration does.

    Uses the same decoders as :meth:`SqliteEngravaCore._row_to_thought`, then
    validates the metadata against the ``ThoughtRecord.metadata`` field's own
    type and the provenance against its model. It touches nothing else, so an
    error that is not a payload's own cannot come from here.

    Args:
        metadata_raw: The ``metadata_json`` column, as text or bytes.
        provenance_raw: The ``provenance`` column, as text or bytes, or ``None``.
        codec: The Python codec of the database encoding, for bytes; ``None``
            when the store has not read it.

    Raises:
        UnicodeDecodeError: If either payload is bytes that are not valid in
            ``codec``.
        ValueError: If a payload is not JSON, or holds an integer past Python's
            digit limit. A pydantic ``ValidationError`` is one too.
        RecursionError: If the nesting is too deep to decode or validate.

    """
    _validate_stored_metadata(metadata_raw, codec=codec, adapter=_THOUGHT_METADATA_ADAPTER)
    _decode_provenance(provenance_raw, codec=codec)


#: The failures that make a stored payload undecodable: the one definition of a
#: damaged payload. A subclass such as ``ValidationError`` is a ``ValueError``
#: already; it is named for the reader. ``RuntimeError`` (bytes with no codec) is
#: a bug of the caller, not damage, and is not here.
_PAYLOAD_ERRORS: Final = (UnicodeDecodeError, ValueError, ValidationError, RecursionError)

#: As :data:`_THOUGHT_METADATA_ADAPTER`, for an edge's ``metadata_json``.
_EDGE_METADATA_ADAPTER: Final[TypeAdapter[Any]] = TypeAdapter(
    cast("Any", EdgeRecord.model_fields["metadata"].annotation)
)


def _validate_stored_metadata(
    raw: str | bytes | None, *, codec: str | None, adapter: TypeAdapter[Any]
) -> dict[str, MetadataValue]:
    """Decode a stored ``metadata_json`` and validate it against its record's field type.

    Args:
        raw: The ``metadata_json`` column, as text or bytes.
        codec: The Python codec of the database encoding, for bytes.
        adapter: The ``TypeAdapter`` of the owning record's ``metadata`` field.

    Returns:
        The decoded metadata, as hydration builds the record from it.

    Raises:
        UnicodeDecodeError: If bytes are not valid in ``codec``.
        ValueError: If the text is not JSON or does not validate.
        RecursionError: If the nesting is too deep to decode or validate.

    """
    decoded = _decode_stored_metadata(raw, codec=codec)
    adapter.validate_python(decoded)
    return decoded


class _StoredPayloads(NamedTuple):
    """What reading a row's stored payloads found: the decoded values, or the damage.

    ``columns`` and ``cause_types`` are parallel and empty when nothing is
    damaged. ``metadata`` and ``provenance`` hold the decoded value of a column
    that is not damaged (empty metadata and no provenance otherwise).
    """

    metadata: dict[str, MetadataValue]
    provenance: ProvenanceContext | None
    columns: tuple[str, ...]
    cause_types: tuple[str, ...]


def _read_stored_payloads(
    metadata_raw: str | bytes | None,
    provenance_raw: str | bytes | None,
    *,
    codec: str | None,
    adapter: TypeAdapter[Any] = _THOUGHT_METADATA_ADAPTER,
    has_provenance: bool = True,
) -> _StoredPayloads:
    """Decode a row's stored payloads once and report which of them are damaged.

    Each payload is judged on its own, by the check :func:`_validate_stored_payloads`
    makes (see :data:`_PAYLOAD_ERRORS`), so a row with both columns damaged names
    both. Nothing is raised for damage; an error that is not a payload's own (the
    codec was not read) propagates. The failure itself is not kept: only its type
    name, so the stored text it may quote cannot travel further.

    Args:
        metadata_raw: The ``metadata_json`` column, as text or bytes.
        provenance_raw: The ``provenance`` column, as text or bytes, or ``None``.
        codec: The Python codec of the database encoding, for bytes.
        adapter: The ``TypeAdapter`` of the owning record's ``metadata`` field.
        has_provenance: ``False`` for an edge, which has no such column.

    Returns:
        The decoded values and the damage found.

    """
    columns: list[str] = []
    causes: list[str] = []
    metadata: dict[str, MetadataValue] = {}
    provenance: ProvenanceContext | None = None
    try:
        metadata = _validate_stored_metadata(metadata_raw, codec=codec, adapter=adapter)
    except _PAYLOAD_ERRORS as exc:
        columns.append("metadata_json")
        causes.append(type(exc).__name__)
    if has_provenance:
        try:
            provenance = _decode_provenance(provenance_raw, codec=codec)
        except _PAYLOAD_ERRORS as exc:
            columns.append("provenance")
            causes.append(type(exc).__name__)
    return _StoredPayloads(metadata, provenance, tuple(columns), tuple(causes))


def _refuse_if_damaged(
    record_kind: Literal["thought", "edge"], record_id: str, payloads: _StoredPayloads
) -> None:
    """Raise :class:`CorruptRecordError` for a row whose payloads are damaged.

    Called outside every ``except`` block, so the error carries neither the
    original failure as ``__cause__`` nor as ``__context__``.

    Args:
        record_kind: ``"thought"`` or ``"edge"``.
        record_id: The row's id.
        payloads: What :func:`_read_stored_payloads` found.

    Raises:
        CorruptRecordError: If any column is damaged.

    """
    if payloads.columns:
        raise CorruptRecordError(record_kind, record_id, payloads.columns, payloads.cause_types)


def _replaces_every_damaged_column(
    payloads: _StoredPayloads, changes: Mapping[str, object]
) -> bool:
    """Return whether an update's ``changes`` replace every damaged payload column.

    A repair of a damaged record supplies ``metadata`` for a damaged
    ``metadata_json`` and ``provenance`` for a damaged ``provenance``; a column
    left damaged would stay unreadable, so the update is refused instead.

    Args:
        payloads: What :func:`_read_stored_payloads` found in the stored row.
        changes: The update's keyword changes.

    Returns:
        ``True`` when each damaged column has its replacement in ``changes``.

    """
    supplied = {"metadata_json": "metadata", "provenance": "provenance"}
    return all(supplied[column] in changes for column in payloads.columns)


class _SanitizedRow:
    """A fetched row whose damaged payload columns read as empty, for a repair.

    A repair (``update_thought`` or ``update_edge`` that replaces every damaged
    column, ``delete_thought``, ``delete_edge``) still needs the rest of the record
    to build its journal before-image and its write. This is the row with each
    damaged column replaced by an empty payload (``{}`` for ``metadata_json``,
    ``NULL`` for ``provenance``), so the mapper can hydrate it and nothing the
    store could not read is carried along. It answers what the mappers ask of a
    ``sqlite3.Row``: ``keys()``, access by name or position, and iteration over
    the values.
    """

    __slots__ = ("_names", "_values")

    def __init__(self, row: aiosqlite.Row, damaged: tuple[str, ...]) -> None:
        self._names = list(row.keys())
        empty: dict[str, object] = {"metadata_json": "{}", "provenance": None}
        self._values = [empty[n] if n in damaged else row[n] for n in self._names]

    def keys(self) -> list[str]:
        """Return the column names, as ``sqlite3.Row.keys`` does."""
        return list(self._names)

    def __getitem__(self, key: str | int) -> object:
        if isinstance(key, int):
            return self._values[key]
        return self._values[self._names.index(key)]

    def __iter__(self) -> Iterator[object]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)


def _compute_content_hash(content: str) -> str:
    """Compute the SHA-256 hex digest of *content* for ingest deduplication.

    The hash is computed over the UTF-8 encoded bytes of *content* with
    no normalization (no whitespace, casing, or unicode-form folding) so
    that "exact same content" is the well-defined semantic, and any
    deliberate formatting difference is treated as a distinct thought.

    Args:
        content: The thought content string.

    Returns:
        Lowercase hex digest of ``sha256(content.encode("utf-8"))``.

    """
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------
# Metadata validation
# ----------------------------------------------------------------------

#: Soft warning threshold (bytes) for serialized ``ThoughtRecord.metadata``.
#:
#: Crossing this size emits a ``logger.warning`` to flag callers that may
#: be smuggling structured payloads through metadata where the ``content``
#: field would be the appropriate place.
_METADATA_WARN_BYTES = 4 * 1024

#: Hard rejection threshold (bytes) for serialized ``ThoughtRecord.metadata``.
#:
#: Crossing this size raises ``ValueError`` outright.
_METADATA_REJECT_BYTES = 64 * 1024


def _validate_metadata_value(value: MetadataValue, key_path: str) -> None:
    """Recursively validate a metadata value's structure.

    Walks nested ``dict[str, MetadataValue]`` namespaces and rejects
    anything that is not a scalar leaf (``str``, ``int``, ``float``,
    ``bool``, ``None``) or another mapping with string keys.  The
    ``key_path`` argument is dotted so error messages point at the
    offending location inside nested namespaces (e.g.
    ``source.tags``).

    Args:
        value: Candidate value at the current key path.
        key_path: Dot-joined key path from the root for error messages.

    Raises:
        ValueError: If a non-string key, a non-scalar leaf, or a
            list/tuple/set/custom container is encountered at any depth.

    """
    if value is None or isinstance(value, (str, int, bool)):
        # None / str / int / bool (bool is an int subclass) are always valid
        # scalar leaves.
        return
    if isinstance(value, float):
        # A real float must be finite so it round-trips through JSON. NaN and
        # ±Infinity serialise (``json.dumps`` defaults to ``allow_nan=True``) to
        # the bare tokens ``NaN`` / ``Infinity`` / ``-Infinity``, which are
        # invalid JSON: SQLite's ``json_valid()`` then returns 0 and the row
        # becomes silently unmatchable by every metadata filter. Reject them at
        # the write boundary — the same finite-only rule the filter value domain
        # already enforces on the read side.
        if not math.isfinite(value):
            msg = f"metadata value at {key_path} must be a finite number, got {value!r}"
            raise ValueError(msg)
        return
    if isinstance(value, dict):
        for nested_key, nested_value in value.items():
            if not isinstance(nested_key, str):
                msg = f"metadata key at {key_path} must be str, got {type(nested_key).__name__}"
                raise ValueError(msg)  # noqa: TRY004
            _validate_metadata_value(nested_value, f"{key_path}.{nested_key}")
        return
    # Lists, tuples, sets, custom objects -> reject.
    msg = (
        f"metadata value at {key_path} type {type(value).__name__} not allowed; "
        f"allowed: str, int, float, bool, None, dict[str, MetadataValue]"
    )
    raise ValueError(msg)


def _validate_metadata(metadata: dict[str, MetadataValue]) -> None:
    """Validate metadata dict structure and serialized size.

    Caller-supplied metadata must be a ``dict`` keyed by ``str`` with
    leaf values restricted to ``str | int | float | bool | None`` so the
    column can be queried directly via SQLite's JSON1 functions without
    secondary parsing.  Nested ``dict[str, MetadataValue]`` values are
    accepted (structured namespaces per ``ThoughtSource``).
    Lists, tuples, sets and custom objects are rejected at every depth.

    Note that ``bool`` is a subclass of ``int`` in Python — both are
    accepted as scalar values, and the deserialized round trip preserves
    the original type because :func:`json.dumps` and :func:`json.loads`
    distinguish them.

    Size rules:

    * Serialized size > 4 KiB  -> ``logger.warning`` (soft signal).
    * Serialized size > 64 KiB -> :class:`ValueError` (hard rejection).

    Args:
        metadata: Caller-supplied attributes to validate.

    Raises:
        ValueError: If the structure or size invariants are violated.

    """
    # ValueError is the contractual surface for every metadata-validation
    # failure — callers (and tests) catch a single exception type for both
    # shape and size violations.  TRY004 is silenced to preserve that API.
    if not isinstance(metadata, dict):
        msg = f"metadata must be dict, got {type(metadata).__name__}"
        raise ValueError(msg)  # noqa: TRY004
    for key, value in metadata.items():
        if not isinstance(key, str):
            msg = f"metadata key must be str, got {type(key).__name__}"
            raise ValueError(msg)  # noqa: TRY004
        _validate_metadata_value(value, key)
    serialized = json.dumps(metadata, ensure_ascii=False)
    size_bytes = len(serialized.encode("utf-8"))
    if size_bytes > _METADATA_REJECT_BYTES:
        msg = (
            f"metadata serialized size {size_bytes} bytes exceeds maximum "
            f"{_METADATA_REJECT_BYTES} bytes; consider storing large "
            "payloads as `content` or external references"
        )
        raise ValueError(msg)
    if size_bytes > _METADATA_WARN_BYTES:
        logger.warning(
            "metadata size %d bytes exceeds soft limit %d bytes — consider "
            "whether structured data should be in `content` field instead",
            size_bytes,
            _METADATA_WARN_BYTES,
        )


def _validate_thought_scope(metadata: dict[str, MetadataValue]) -> None:
    """Refuse a thought's ``metadata["scope"]`` that is outside the scope grammar.

    A thought's scope is the string at ``metadata["scope"]``, matching
    ``^[a-z0-9][a-z0-9_.:-]{0,63}$``; an absent key and ``null`` are the default
    scope. Run next to :func:`_validate_metadata` by every API write of thought
    metadata. Never run on edge metadata (an edge has no scope), and never on a
    whole-store copy, which restores each row's scope as the snapshot holds it.

    Args:
        metadata: The thought metadata, already shape-checked by
            :func:`_validate_metadata`.

    Raises:
        ValueError: If ``scope`` is a number, boolean, object, array, the empty
            string or a string outside the grammar. The message names the value.

    """
    scope_of(metadata)


def _validate_provenance(provenance: ProvenanceContext | None) -> None:
    """Validate a thought's optional provenance sub-model.

    Provenance is opt-in: ``None`` is the common case and passes trivially
    (the write path is byte-identical to a thought with no provenance).  When
    present, the per-field character caps and the id-list length cap are
    enforced by :class:`~engrava.domain.models.provenance.ProvenanceContext`
    itself at construction; this hook re-asserts the type contract on the
    create / update boundary, mirroring :func:`_validate_metadata` so callers
    catch a single ``ValueError`` for a malformed provenance argument.

    Provenance is an **untrusted hint** — it is captured verbatim and consulted
    for no access, ranking, or consolidation decision (see
    :class:`~engrava.domain.models.provenance.ProvenanceContext`).

    Args:
        provenance: The candidate provenance sub-model, or ``None``.

    Raises:
        ValueError: If ``provenance`` is neither ``ProvenanceContext`` nor
            ``None``.

    """
    if provenance is None:
        return
    if not isinstance(provenance, ProvenanceContext):
        msg = f"provenance must be ProvenanceContext or None, got {type(provenance).__name__}"
        raise ValueError(msg)  # noqa: TRY004


def _validate_expires_after_seconds(expires_after_seconds: int | None) -> None:
    """Validate a relative TTL given to a create, get-or-create or upsert call.

    ``None`` means no per-call TTL. Any other value must be a positive ``int``
    (a ``bool`` is not one) whose expiry, counted from now, is a representable
    ``datetime``: ``0`` and negative values would store an already-expired
    thought, and an oversized one would otherwise surface as a bare
    ``OverflowError`` at the insert. The same check runs on the hit and the miss
    path of every entry point, before any lookup or write, so a call with a bad
    TTL changes nothing whether or not the content already exists.

    Args:
        expires_after_seconds: The caller's relative TTL in seconds, or ``None``.

    Raises:
        ValueError: If the value is not a positive ``int``, or its expiry does
            not fit a ``datetime``.

    """
    if expires_after_seconds is None:
        return
    # ValueError is the contractual surface for every argument-validation
    # failure on these calls, a wrong type included (as for the metadata checks).
    if (
        isinstance(expires_after_seconds, bool)
        or not isinstance(expires_after_seconds, int)
        or expires_after_seconds <= 0
    ):
        msg = (
            "expires_after_seconds must be a positive integer number of seconds, "
            f"got {_describe_ttl_value(expires_after_seconds)}"
        )
        raise ValueError(msg)
    _expiry_instant(datetime.datetime.now(datetime.UTC), expires_after_seconds)


def _expiry_instant(now: datetime.datetime, expires_after_seconds: int) -> datetime.datetime:
    """Return ``now`` plus a relative TTL, or refuse a TTL whose expiry cannot be represented.

    The one place a per-call TTL becomes an instant. :func:`_validate_expires_after_seconds`
    uses it up front, and the insert uses it again with its own ``now`` (taken after
    the preparation seam and the locks, so later than the up-front one): a TTL that
    just fits at the first instant can fall outside the ``datetime`` range at the
    second, and must refuse the same way rather than leak an ``OverflowError``.

    Args:
        now: The instant the expiry is counted from.
        expires_after_seconds: A relative TTL in seconds.

    Returns:
        The expiry instant.

    Raises:
        ValueError: If the expiry is outside the supported ``datetime`` range. The
            message names ``expires_after_seconds``.

    """
    try:
        return now + datetime.timedelta(seconds=expires_after_seconds)
    except OverflowError:
        msg = (
            f"expires_after_seconds ({_describe_ttl_value(expires_after_seconds)}) puts "
            "the expiry beyond the supported date range"
        )
        raise ValueError(msg) from None


#: A TTL wider than this many bits is described by its size, not printed: ``repr`` of
#: a huge ``int`` raises under Python's integer-to-string digit limit.
_TTL_MESSAGE_MAX_BITS: Final = 64


def _describe_ttl_value(value: object) -> str:
    """Render a rejected TTL for an error message without ever raising.

    A huge ``int`` is described by its sign and bit length, because ``repr`` of one
    raises ``ValueError`` once it passes Python's integer-to-string digit limit, which
    would hide the argument's name behind an unrelated message. Any other value goes
    through :func:`reprlib.repr`, which also bounds the length of a long string. The
    whole body is guarded: if anything in it raises (a container holding a huge
    ``int``, an ``int`` subclass whose ``bit_length`` fails, an object whose class
    breaks introspection), the result is a fixed text that reads nothing from the
    value or its type. A ``CorruptRecordError`` raised by such caller code is the one
    exception: it propagates.

    Args:
        value: The value the caller passed as ``expires_after_seconds``.

    Returns:
        A short, bounded description of ``value``.

    """
    try:
        if (
            isinstance(value, int)
            and not isinstance(value, bool)
            and value.bit_length() > _TTL_MESSAGE_MAX_BITS
        ):
            sign = "negative" if value < 0 else "positive"
            return f"a {sign} integer of {value.bit_length()} bits"
        return reprlib.repr(value)
    except CorruptRecordError:
        # ``bit_length`` and ``repr`` of a caller's value are caller code and may read the
        # store: a damaged record it meets is not an unprintable value.
        raise
    except Exception:  # noqa: BLE001 -- formatting a rejected value must not hide the argument's name
        return "an unprintable value"


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors (numpy-accelerated).

    Returns 0.0 for zero-magnitude vectors.

    Args:
        a: First vector.
        b: Second vector.

    Returns:
        Cosine similarity in [-1.0, 1.0], or 0.0 if either vector has zero norm.

    """
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    norm_a = float(np.linalg.norm(va))
    norm_b = float(np.linalg.norm(vb))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (norm_a * norm_b))
