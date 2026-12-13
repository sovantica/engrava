"""ReadOnlyEngrava — write-blocking view over an Engrava store.

Wraps an Engrava store and re-exposes its read surface while typed-rejecting
every write.  The view **implements**
:class:`~engrava.domain.protocols.engrava_read.EngravaReadProtocol` for reads
(so ``isinstance(view, EngravaReadProtocol)`` holds and the delegated read set is
type-checked against the protocol, never able to silently drift), and it defines
a real, signature-compatible method for every writable capability whose sole
behaviour is to raise
:class:`~engrava.domain.exceptions.ReadOnlyViolationError`.

The read-only guarantee is therefore **behavioural, not structural**: because the
write blockers are real methods, the view structurally presents all core method
names too (``isinstance(view, EngravaCoreProtocol)`` is ``True`` — a
``runtime_checkable`` protocol matches on member *names*), so the write methods
must exist precisely so a write call binds and then raises the typed error
instead of an ``AttributeError``.  What makes the view read-only is that every
write *raises* at call time, not that the names are absent.

The view rejects every application write the store offers, whether or not the
protocols declare it: besides the core protocol's writes it blocks
:meth:`invalidate_thought`, :meth:`invalidate_edge`, :meth:`run_hygiene`,
:meth:`backfill_embeddings`, :meth:`consolidate`,
:meth:`retire_orphan_reflections` and :meth:`flush_access_buffer`.  Besides the
read protocol's reads it forwards :meth:`execute_mindql` for a read command without
extension commands (a mutation plan is refused, and so is a non-empty ``extensions``
map: arbitrary caller code the view cannot vouch for) and the reads a read-only
consumer needs that the protocol does not declare: :meth:`count_thoughts`,
:meth:`search_reflections_only`,
:meth:`consolidated_member_ids`, :meth:`consolidated_source_statuses`,
:meth:`reflections_consolidated_from`, :meth:`thought_exists_by_source` and
:meth:`scope_partitions`, plus
the two counters :attr:`fts_match_failure_count` and
:attr:`vector_arm_degradation_count`.  Every forwarded read accepts exactly the
keywords of the store method it forwards.  The sets of names beyond the
protocols are declared below as ``_WRITES_BEYOND_THE_CORE_PROTOCOL``,
``_READS_BEYOND_THE_READ_PROTOCOL`` and
``_READ_PROPERTIES_BEYOND_THE_READ_PROTOCOL``.

Setup and ownership are not part of the view at all: ``close``,
``ensure_schema``, ``from_config``, ``verify_embedding_model``,
``suspend_auto_commit`` and ``verify_journal`` are not exposed, and calling one
raises ``AttributeError``.  ``verify_embedding_model`` writes the embedding
identity on first use; it is a setup step, not an application write, and stays
with the code that owns the store.

Access-tracking policy:
    Some retrieval methods on a concrete backend (e.g. ``get_thought`` and the
    hybrid-search paths on ``SqliteEngravaCore``) buffer a deferred, best-effort
    access-frequency write — a mutation that a later flush would apply.  A
    read-only view must not cause *any* mutation, even a deferred one, so **every
    read delegated through this view runs inside the wrapped store's
    ``suppress_access_tracking`` block**.  That capability is a hard requirement:
    the constructor rejects a store that cannot make its reads side-effect free,
    so the guarantee is enforced rather than best-effort.  Reads never feed the
    access-frequency signal or stage an ``access_count`` write; explicit access
    recording remains available only through the blocked :meth:`record_access`
    write path.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, NoReturn, Protocol, cast, runtime_checkable

from engrava.domain.enums import LifecycleStatus, Priority, ThoughtType
from engrava.domain.exceptions import ReadOnlyViolationError
from engrava.domain.protocols.engrava_read import EngravaReadProtocol
from engrava.mindql.parser import MUTATION_COMMANDS

if TYPE_CHECKING:
    import contextlib
    import datetime
    from collections.abc import Sequence

    from engrava.domain.enums import (
        ActionStatus,
        EdgeType,
        KnowledgeSource,
        ThoughtVisibility,
        VerificationStatus,
    )
    from engrava.domain.models.action import ActionRecord
    from engrava.domain.models.edge import EdgeRecord
    from engrava.domain.models.embedding import EmbeddingRecord
    from engrava.domain.models.filters import MetadataFilter, ValidTime, VisibilityQueryFilter
    from engrava.domain.models.metrics import EngravaMetrics
    from engrava.domain.models.search import HybridSearchResult
    from engrava.domain.models.thought import MetadataValue, ThoughtRecord
    from engrava.domain.models.versioned import RevisionToken, Versioned
    from engrava.domain.protocols.hooks import MindQLExtension
    from engrava.domain.scope import ScopeKey
    from engrava.mindql.executor import MindQLResult
    from engrava.mindql.parser import MindQLCommand, MindQLQuery

# Public store methods that neither ``EngravaCoreProtocol`` nor
# ``EngravaReadProtocol`` declares, and how the view treats each.  The protocols
# stay as they are -- adding members would change ``isinstance`` and type-checking
# for every structural implementer, and three of these are cognitive-layer
# methods the core protocol excludes by design -- so the classification lives
# here, next to the code that enforces it, and the tests read it.
#
# Writes the view blocks beyond the core protocol's.
_WRITES_BEYOND_THE_CORE_PROTOCOL: frozenset[str] = frozenset(
    {
        "invalidate_thought",
        "invalidate_edge",
        "run_hygiene",
        "backfill_embeddings",
        "consolidate",
        "retire_orphan_reflections",
        "flush_access_buffer",
    }
)

# Guarded reads the view forwards beyond the read protocol's.
_READS_BEYOND_THE_READ_PROTOCOL: frozenset[str] = frozenset(
    {
        "execute_mindql",
        "count_thoughts",
        "search_reflections_only",
        "consolidated_member_ids",
        "consolidated_source_statuses",
        "reflections_consolidated_from",
        "thought_exists_by_source",
        "scope_partitions",
    }
)

# Read-only properties the view forwards beyond the read protocol's: in-memory
# health counters of the wrapped store, so they need no suppression block.
_READ_PROPERTIES_BEYOND_THE_READ_PROTOCOL: frozenset[str] = frozenset(
    {"fts_match_failure_count", "vector_arm_degradation_count"}
)


@runtime_checkable
class _SuppressibleReadStore(EngravaReadProtocol, Protocol):
    """A read store that can also make its reads side-effect free.

    The backend contract ``ReadOnlyEngrava`` requires: the full read surface of
    :class:`~engrava.domain.protocols.engrava_read.EngravaReadProtocol` **plus** a
    ``suppress_access_tracking`` async context manager that keeps reads inside its
    block out of any deferred access-frequency write.  A store that cannot offer
    this cannot be wrapped read-only, because a read through the view could
    otherwise stage a mutation.
    """

    def suppress_access_tracking(self) -> contextlib.AbstractAsyncContextManager[None]:
        """Return a context manager that suppresses access buffering for its block."""
        ...


class _MindQLStore(Protocol):
    """The slice of a store that executes a parsed MindQL query.

    Private and narrower than the constructor's requirement on purpose: the
    constructor accepts any :class:`_SuppressibleReadStore`, which does not
    declare ``execute_mindql``, so :meth:`ReadOnlyEngrava.execute_mindql`
    narrows the wrapped store to this protocol at the call.  Every store the
    constructor accepts passes through here; an extension-free read on one without
    ``execute_mindql`` raises the ``AttributeError`` a direct call would, while a
    mutation is refused before the store is looked at.
    """

    async def execute_mindql(
        self,
        query: MindQLQuery,
        *,
        extensions: dict[str, MindQLExtension] | None = None,
    ) -> MindQLResult:
        """Execute an already-parsed MindQL query."""
        ...


class _StoreReadsBeyondTheProtocol(Protocol):
    """The slice of a store that holds what the read protocol does not declare.

    That is the reads it omits, and the keywords it leaves out of
    ``search_hybrid`` and ``get_edges``.  Private and narrower than the
    constructor's requirement on purpose, for the same reason as
    :class:`_MindQLStore`: the constructor accepts any
    :class:`_SuppressibleReadStore`, so each such call narrows the wrapped store
    to this protocol.  Every store the constructor accepts passes through here; a
    call on one without the method or keyword raises the error a direct call would.
    """

    @property
    def fts_match_failure_count(self) -> int:
        """Return the store's cumulative primary-``MATCH`` failure count."""
        ...

    @property
    def vector_arm_degradation_count(self) -> int:
        """Return the store's cumulative degenerate-query-vector count."""
        ...

    async def get_edges(
        self,
        thought_id: str,
        *,
        direction: str = "BOTH",
        limit: int | None = None,
    ) -> list[EdgeRecord]:
        """Retrieve edges connected to a thought."""
        ...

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
        """Hybrid search combining FTS5 + vector + recency + priority + graph signals."""
        ...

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
        """Count thoughts matching the given filters."""
        ...

    async def search_reflections_only(
        self,
        query_text: str,
        query_vector: list[float] | None = None,
        *,
        top_k: int = 10,
        current_cycle: int | None = None,
    ) -> HybridSearchResult:
        """Return only REFLECTION thoughts ranked by cosine similarity."""
        ...

    async def consolidated_member_ids(self, reflection_id: str) -> list[str]:
        """Return the source-thought ids a REFLECTION was consolidated from."""
        ...

    async def consolidated_source_statuses(self, reflection_id: str) -> list[str]:
        """Return the lifecycle statuses of a REFLECTION's source thoughts."""
        ...

    async def reflections_consolidated_from(self, source_id: str) -> list[str]:
        """Return REFLECTION ids that were consolidated from a source thought."""
        ...

    async def thought_exists_by_source(
        self,
        *,
        source: str,
        thought_type_value: str,
        filters: MetadataFilter | None = None,
    ) -> bool:
        """Check whether any thought with an exact source and thought_type exists."""
        ...

    async def scope_partitions(self, *, lifecycle_status: str = "ACTIVE") -> list[ScopeKey]:
        """Return the distinct scope partition keys of the thoughts in a lifecycle status."""
        ...


def _mutation_commands_refused(command: MindQLCommand) -> ReadOnlyViolationError:
    """Build the refusal for an ``execute_mindql`` call that carries a mutation.

    The error is a plain :class:`~engrava.domain.exceptions.ReadOnlyViolationError`
    naming ``execute_mindql``; its message additionally names the command, because the
    operation name alone would read as if every MindQL query were refused.

    Args:
        command: The mutation command of the refused plan.

    Returns:
        The error to raise.

    """
    operation = "execute_mindql"
    error = ReadOnlyViolationError(operation)
    error.message = (
        f"{error.message} ({command!s} is a mutation command; "
        "mutation commands are refused on a read-only view)"
    )
    error.args = (error.message,)
    return error


def _extension_commands_refused() -> ReadOnlyViolationError:
    """Build the refusal for an ``execute_mindql`` call that carries extensions.

    The error is a plain :class:`~engrava.domain.exceptions.ReadOnlyViolationError`
    naming ``execute_mindql``; its message additionally says why, because the
    operation name alone would read as if every MindQL query were refused.

    Returns:
        The error to raise.

    """
    operation = "execute_mindql"
    error = ReadOnlyViolationError(operation)
    error.message = (
        f"{error.message} (extension commands are refused on a read-only view; "
        "call without extensions)"
    )
    error.args = (error.message,)
    return error


class ReadOnlyEngrava(EngravaReadProtocol):
    """Write-blocking view that enforces read-only access to an Engrava store.

    Delegates every read operation to the wrapped store and raises
    :class:`~engrava.domain.exceptions.ReadOnlyViolationError` on every write.
    Implements
    :class:`~engrava.domain.protocols.engrava_read.EngravaReadProtocol` for reads
    (verified at type-check time; ``isinstance(view, EngravaReadProtocol)`` holds
    at runtime) and typed-rejects every write at call time — the read-only
    guarantee is behavioural (writes raise), not structural exclusion of the write
    method names (see the module docstring).

    Reads are delegated inside the wrapped store's ``suppress_access_tracking``
    block, so a read through this view never stages an access-frequency write.
    The constructor requires a store that offers that capability.

    Every application write the wrapped store offers is rejected, including the
    ones neither protocol declares (``invalidate_thought``, ``invalidate_edge``,
    ``run_hygiene``, ``backfill_embeddings``, ``consolidate``,
    ``retire_orphan_reflections`` and ``flush_access_buffer``).  ``execute_mindql``
    is forwarded as a guarded read for a read command without extension commands,
    and refused for a mutation plan or with any extension command.
    The reads a read-only consumer needs beyond the read protocol
    (``count_thoughts``, ``search_reflections_only``, ``consolidated_member_ids``,
    ``consolidated_source_statuses``, ``reflections_consolidated_from``,
    ``thought_exists_by_source``, ``scope_partitions`` and the two health counters)
    are forwarded the
    same way, and every forwarded read accepts the store method's full keyword set.

    Args:
        inner: The Engrava store to wrap.  Must expose the
            :class:`~engrava.domain.protocols.engrava_read.EngravaReadProtocol`
            read surface *and* ``suppress_access_tracking`` (every core store
            does); otherwise a read-only guarantee cannot be enforced.

    Raises:
        TypeError: If ``inner`` lacks a read member of the protocol or the
            ``suppress_access_tracking`` capability; the message names each
            read member missing and, separately, a missing
            ``suppress_access_tracking``.

    Examples:
        >>> ro_store = ReadOnlyEngrava(sqlite_store)
        >>> thought = await ro_store.get_thought("abc-123")  # OK
        >>> await ro_store.create_thought(thought)  # raises ReadOnlyViolationError

    """

    def __init__(self, inner: _SuppressibleReadStore) -> None:
        # Checked on the instance too: ``isinstance`` against a runtime protocol
        # accepts an instance whose member is set to ``None`` over a class that
        # defines it.
        missing_reads = sorted(
            {
                name
                for klass in EngravaReadProtocol.__mro__
                for name in vars(klass)
                if not name.startswith("_") and getattr(inner, name, None) is None
            }
        )
        lacks_suppression = getattr(inner, "suppress_access_tracking", None) is None
        if missing_reads or lacks_suppression or not isinstance(inner, _SuppressibleReadStore):
            lacking: list[str] = []
            if missing_reads:
                names = ", ".join(missing_reads)
                lacking.append(f"the read members {names}")
            if lacks_suppression:
                lacking.append("a suppress_access_tracking() context manager")
            what = " and ".join(lacking) or "the read members and suppress_access_tracking()"
            msg = (
                "ReadOnlyEngrava requires a store with the full read surface and a "
                "suppress_access_tracking() context manager that makes its reads "
                f"side-effect free; {type(inner).__name__} lacks {what}, so a "
                "read-only guarantee cannot be enforced over it."
            )
            raise TypeError(msg)
        self._inner = inner

    def _reading(self) -> contextlib.AbstractAsyncContextManager[None]:
        """Return the read-only delegation context for a single read.

        Suppresses the wrapped store's access tracking for the duration of the
        delegated call, so no read through this view feeds the access-frequency
        signal or stages a deferred access-count write.

        Returns:
            An async context manager to wrap the delegated read call.

        """
        return self._inner.suppress_access_tracking()

    # ── Read operations (delegated, access tracking suppressed) ──────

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
        """Retrieve thoughts relevant to a query (delegated read).

        Args:
            query: Natural-language text to search for.
            top_k: Maximum number of results to return.
                An ``int`` from ``0`` to ``9223372036854775807`` (not a ``bool``); a negative
                or larger value raises ``ValueError``, and a ``bool`` or non-``int``
                raises ``TypeError``.
            current_cycle: Optional cognitive-cycle recency reference.
            recency_now: Optional transaction-time recency instant (ISO-8601); the call's
                expiry filters judge ``expires_at`` at this instant too.
            recency_now_half_life: Optional transaction-time half-life override.
            thought_type: Optional exact-equality filter, forwarded verbatim.
            lifecycle_status: Optional exact-equality filter, forwarded
                verbatim.
            priority: Optional exact-equality filter, forwarded verbatim.
            filters: Optional metadata filter forwarded verbatim.
            visibility: Optional bounded visibility query filter.
            valid_time: Optional valid-time predicate, forwarded verbatim.
            thought_visibility: Optional filter on the ``visibility`` column,
                forwarded verbatim.
            exclude_thought_visibility: Optional exclusion on the ``visibility``
                column, forwarded verbatim.
            collapse_key: Optional de-fragmentation unit key.
            collapse_max_per_unit: Optional intra-unit retention depth.
            include_archived: When ``True``, re-admit archived thoughts.

        Returns:
            A ``HybridSearchResult`` with the ranked matches and contributing
            backends.

        """
        async with self._reading():
            return await self._inner.recall(
                query,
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

    async def get_thought(self, thought_id: str) -> ThoughtRecord | None:
        """Retrieve a thought by its ID.

        Args:
            thought_id: UUID of the thought to retrieve.

        Returns:
            The thought record, or None if not found.

        """
        async with self._reading():
            return await self._inner.get_thought(thought_id)

    async def get_thoughts(self, thought_ids: Sequence[str]) -> list[ThoughtRecord | None]:
        """Retrieve many thoughts by their IDs in one call.

        Delegated like :meth:`get_thought`, inside the wrapped store's
        ``suppress_access_tracking`` block, so the read stages no access write.

        Args:
            thought_ids: The ids to retrieve, in the order the result should have.

        Returns:
            One entry per id, in input order: the record, or None if not found.

        """
        async with self._reading():
            return await self._inner.get_thoughts(thought_ids)

    async def get_thought_versioned(self, thought_id: str) -> Versioned[ThoughtRecord] | None:
        """Retrieve a thought together with a token for the version read.

        Delegated like :meth:`get_thought`, inside the wrapped store's
        ``suppress_access_tracking`` block, so the read stages no access write.
        The token is for the caller to hold; the view rejects every write that
        could use it.

        Args:
            thought_id: UUID of the thought to retrieve.

        Returns:
            The record and its token, or None if not found.

        """
        async with self._reading():
            return await self._inner.get_thought_versioned(thought_id)

    async def list_thoughts(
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

        Args:
            priority: Filter by priority level.
            lifecycle_status: Filter by lifecycle status.
            thought_type: Filter by thought type.
            min_cycle: Minimum updated_cycle (inclusive).
            max_cycle: Maximum updated_cycle (inclusive).
            visibility: Include only thoughts with this visibility, forwarded
                verbatim. An unknown value raises ``ValueError``.
            exclude_visibility: Exclude thoughts with this visibility,
                forwarded verbatim. An unknown value raises ``ValueError``.
            include_expired: If True, include expired thoughts.
            provenance_filter: Optional typed filter over the ``provenance``
                JSON column, forwarded verbatim.
            filters: Optional metadata filter over the thought's own
                ``metadata``, forwarded verbatim.
            valid_time: Optional valid-time predicate, forwarded verbatim.
            order_by: What the listing is ordered by, newest first,
                forwarded verbatim.
            limit: Maximum number of results to return.
                An ``int`` from ``0`` to ``9223372036854775807`` (not a ``bool``); a negative
                or larger value raises ``ValueError``, and a ``bool`` or non-``int``
                raises ``TypeError``.
            offset: Number of results to skip. Same range and errors as ``limit``.

        Returns:
            List of matching thought records.

        """
        async with self._reading():
            return await self._inner.list_thoughts(
                priority=priority,
                lifecycle_status=lifecycle_status,
                thought_type=thought_type,
                min_cycle=min_cycle,
                max_cycle=max_cycle,
                visibility=visibility,
                exclude_visibility=exclude_visibility,
                include_expired=include_expired,
                provenance_filter=provenance_filter,
                filters=filters,
                valid_time=valid_time,
                order_by=order_by,
                limit=limit,
                offset=offset,
            )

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
        """Count thoughts matching the given filters (delegated read).

        Args:
            lifecycle_status: Filter by lifecycle status.
            thought_type: Filter by thought type.
            priority: Filter by priority level.
            visibility: Include only thoughts with this visibility, forwarded
                verbatim. An unknown value raises ``ValueError``.
            exclude_visibility: Exclude thoughts with this visibility,
                forwarded verbatim. An unknown value raises ``ValueError``.
            include_expired: If True, include expired thoughts.
            filters: Optional metadata filter, the same one ``list_thoughts``
                takes, forwarded verbatim.
            valid_time: Optional valid-time predicate, the same one
                ``list_thoughts`` takes, forwarded verbatim.

        Returns:
            Number of thoughts matching the filters.

        """
        store = cast("_StoreReadsBeyondTheProtocol", self._inner)
        async with self._reading():
            return await store.count_thoughts(
                lifecycle_status=lifecycle_status,
                thought_type=thought_type,
                priority=priority,
                visibility=visibility,
                exclude_visibility=exclude_visibility,
                include_expired=include_expired,
                filters=filters,
                valid_time=valid_time,
            )

    async def search_similar(
        self,
        query_vector: list[float],
        top_k: int = 10,
        threshold: float = 0.0,
        *,
        include_archived: bool = False,
        filters: MetadataFilter | None = None,
    ) -> list[tuple[str, float]]:
        """Search for thoughts similar to the query vector.

        Args:
            query_vector: Query embedding vector.
            top_k: Maximum number of results.
                An ``int`` from ``0`` to ``9223372036854775807`` (not a ``bool``); a negative
                or larger value raises ``ValueError``, and a ``bool`` or non-``int``
                raises ``TypeError``.
            threshold: Exclusive lower bound on the cosine similarity: a
                candidate is kept only when its similarity is strictly greater
                than ``threshold``.
            include_archived: When ``False`` (default) archived thoughts are
                excluded; when ``True`` they are re-admitted for this call.
                Forwarded verbatim to the wrapped store.
            filters: Optional metadata filter over the thought's own
                ``metadata``, applied before ``top_k``. Forwarded verbatim to
                the wrapped store.

        Returns:
            List of (thought_id, similarity_score) tuples, sorted descending.

        """
        async with self._reading():
            return await self._inner.search_similar(
                query_vector,
                top_k=top_k,
                threshold=threshold,
                include_archived=include_archived,
                filters=filters,
            )

    async def search_fts(
        self,
        query: str,
        top_k: int = 10,
        *,
        include_archived: bool = False,
    ) -> list[tuple[str, float]]:
        """Full-text search using SQLite FTS5 with BM25 ranking.

        Args:
            query: Search query string (FTS5 syntax supported).
            top_k: Maximum number of results.
                An ``int`` from ``0`` to ``9223372036854775807`` (not a ``bool``); a negative
                or larger value raises ``ValueError``, and a ``bool`` or non-``int``
                raises ``TypeError``.
            include_archived: When ``True``, re-admit archived thoughts.

        Returns:
            List of ``(thought_id, score)`` tuples sorted by relevance;
            empty when the FTS5 index is unavailable. A bare query's
            hyphenated or underscored word also matches its parts, and a
            thought found only through them follows the exact matches, its
            score scaled down when needed, as in ``SqliteEngravaCore.search_fts``.

        """
        async with self._reading():
            return await self._inner.search_fts(
                query,
                top_k,
                include_archived=include_archived,
            )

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
        """Hybrid search combining FTS5 keyword + vector cosine similarity.

        Args:
            query_text: Text query for FTS5 keyword search.
            query_vector: Optional embedding vector for similarity search.
            top_k: Maximum number of final merged results.
                An ``int`` from ``0`` to ``9223372036854775807`` (not a ``bool``); a negative
                or larger value raises ``ValueError``, and a ``bool`` or non-``int``
                raises ``TypeError``.
            fts_weight: Optional FTS5 fusion-weight override.
            vector_weight: Optional vector fusion-weight override.
            recency_weight: Optional recency fusion-weight override.
            recency_half_life: Optional cognitive-cycle recency half-life.
            current_cycle: Optional cognitive-cycle recency reference.
            recency_now: Optional transaction-time recency instant (ISO-8601); the call's
                expiry filters judge ``expires_at`` at this instant too.
            recency_now_half_life: Optional transaction-time half-life override.
            fts_top_k: Minimum candidate pool from FTS5 before fusion; raised
                to ``top_k`` when smaller, before any collapse-pool widening.
                Same range and errors as ``top_k``.
            vector_top_k: Minimum candidate pool from vector search before
                fusion; raised to ``top_k`` when smaller, before any
                collapse-pool widening. Same range and errors as ``top_k``.
            priority_weight: Optional priority fusion-weight override.
            graph_weight: Optional graph signal fusion-weight override.
            graph_edge_decay: Optional graph edge decay override.
            include_reflections: When ``False``, REFLECTION thoughts are
                excluded from results.
            reflection_boost: Multiplier applied to REFLECTION thought scores.
                ``None`` uses the store's configured value.
            thought_type: Optional exact-equality filter, forwarded verbatim.
            lifecycle_status: Optional exact-equality filter, forwarded
                verbatim.
            priority: Optional exact-equality filter, forwarded verbatim.
            filters: Optional metadata filter forwarded verbatim.
            visibility: Optional bounded visibility query filter.
            valid_time: Optional valid-time predicate, forwarded verbatim.
            thought_visibility: Optional filter on the ``visibility`` column,
                forwarded verbatim.
            exclude_thought_visibility: Optional exclusion on the ``visibility``
                column, forwarded verbatim.
            collapse_key: Optional de-fragmentation unit key.
            collapse_max_per_unit: Optional intra-unit retention depth.
            include_archived: When ``True``, re-admit archived thoughts.

        Returns:
            A ``HybridSearchResult`` with ranked results and contributing
            backends.

        """
        store = cast("_StoreReadsBeyondTheProtocol", self._inner)
        async with self._reading():
            return await store.search_hybrid(
                query_text,
                query_vector,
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
        """Return only REFLECTION thoughts ranked by cosine similarity (delegated read).

        Args:
            query_text: Text used for auto-embedding when no ``query_vector`` is
                supplied and the wrapped store has an embedding provider.
            query_vector: Embedding vector for cosine similarity ranking.
            top_k: Maximum number of results to return.
            current_cycle: Current cycle for optional recency blending.

        Returns:
            A ``HybridSearchResult`` containing only REFLECTION thoughts.

        """
        store = cast("_StoreReadsBeyondTheProtocol", self._inner)
        async with self._reading():
            return await store.search_reflections_only(
                query_text,
                query_vector,
                top_k=top_k,
                current_cycle=current_cycle,
            )

    async def metrics(self) -> EngravaMetrics:
        """Return a point-in-time metrics snapshot from the wrapped store."""
        async with self._reading():
            return await self._inner.metrics()

    @property
    def fts_match_failure_count(self) -> int:
        """Return how many primary FTS5 ``MATCH`` executions have failed.

        The wrapped store's in-memory health counter, read as it stands; it is
        not a database read, so it needs no access-tracking suppression.

        Returns:
            The cumulative primary-``MATCH`` failure count of the wrapped store.

        """
        return cast("_StoreReadsBeyondTheProtocol", self._inner).fts_match_failure_count

    @property
    def vector_arm_degradation_count(self) -> int:
        """Return how many vector-arm searches degraded to an empty result.

        The wrapped store's in-memory health counter, read as it stands; it is
        not a database read, so it needs no access-tracking suppression.

        Returns:
            The cumulative degenerate-query-vector count of the wrapped store.

        """
        return cast("_StoreReadsBeyondTheProtocol", self._inner).vector_arm_degradation_count

    async def max_cycle(self) -> int:
        """Return the wrapped store's cognitive-cycle high-water mark.

        A read-only recovery accessor — ``MAX(thought.updated_cycle)`` unioned
        with ``MAX(edge.created_cycle)``, or ``0`` on an empty store — delegated
        verbatim to the wrapped store.

        Returns:
            The maximum cognitive cycle stored, or ``0`` when the store holds no
            cycle-bearing records.

        """
        async with self._reading():
            return await self._inner.max_cycle()

    async def get_edge_versioned(self, edge_id: str) -> Versioned[EdgeRecord] | None:
        """Retrieve an edge together with a token for the version read.

        Delegated like :meth:`get_edges`, inside the wrapped store's
        ``suppress_access_tracking`` block. The token is for the caller to hold;
        the view rejects every write that could use it.

        Args:
            edge_id: UUID of the edge to retrieve.

        Returns:
            The record and its token, or None if not found.

        """
        async with self._reading():
            return await self._inner.get_edge_versioned(edge_id)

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
            limit: If given, bound the result to this many edges, keeping the
                highest-``weight`` ones first. ``None`` returns every matching
                edge. Forwarded verbatim.

        Returns:
            List of matching edge records.

        """
        store = cast("_StoreReadsBeyondTheProtocol", self._inner)
        async with self._reading():
            return await store.get_edges(thought_id, direction=direction, limit=limit)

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

        Args:
            edge_type: If given, restrict to this edge type.
            source: If given, restrict to this knowledge source.
            filters: Optional typed ``AND`` filter over the edge
                ``metadata_json`` column, forwarded verbatim.
            endpoint_filters: Optional typed ``AND`` filter over both
                endpoints' own ``metadata_json``, forwarded verbatim.
            limit: Maximum number of edges to return.
                An ``int`` from ``0`` to ``9223372036854775807`` (not a ``bool``); a negative
                or larger value raises ``ValueError``, and a ``bool`` or non-``int``
                raises ``TypeError``.
            offset: Number of edges to skip, forwarded verbatim. Same range and errors as ``limit``.

        Returns:
            List of matching edge records, ordered by ``created_cycle`` DESC,
            then ``edge_id`` DESC.

        """
        async with self._reading():
            return await self._inner.list_edges(
                edge_type=edge_type,
                source=source,
                filters=filters,
                endpoint_filters=endpoint_filters,
                limit=limit,
                offset=offset,
            )

    async def get_embedding(self, thought_id: str) -> EmbeddingRecord | None:
        """Retrieve the embedding for a thought.

        Args:
            thought_id: UUID of the thought.

        Returns:
            The EmbeddingRecord, or None if not found.

        """
        async with self._reading():
            return await self._inner.get_embedding(thought_id)

    async def get_action_versioned(self, action_id: str) -> Versioned[ActionRecord] | None:
        """Retrieve an action together with a token for the version read.

        Delegated like :meth:`get_actions`, inside the wrapped store's
        ``suppress_access_tracking`` block. The token is for the caller to hold;
        the view rejects every write that could use it.

        Args:
            action_id: UUID of the action to retrieve.

        Returns:
            The record and its token, or None if not found.

        """
        async with self._reading():
            return await self._inner.get_action_versioned(action_id)

    async def get_actions(self, thought_id: str) -> list[ActionRecord]:
        """Retrieve actions linked to a thought.

        Args:
            thought_id: UUID of the thought.

        Returns:
            List of action records.

        """
        async with self._reading():
            return await self._inner.get_actions(thought_id)

    async def consolidated_member_ids(self, reflection_id: str) -> list[str]:
        """Return the source-thought ids a REFLECTION was consolidated from (delegated read).

        Args:
            reflection_id: UUID of the REFLECTION.

        Returns:
            The source thought ids; empty when the REFLECTION has none.

        """
        store = cast("_StoreReadsBeyondTheProtocol", self._inner)
        async with self._reading():
            return await store.consolidated_member_ids(reflection_id)

    async def consolidated_source_statuses(self, reflection_id: str) -> list[str]:
        """Return the lifecycle statuses of a REFLECTION's source thoughts (delegated read).

        Args:
            reflection_id: UUID of the REFLECTION.

        Returns:
            The ``lifecycle_status`` of each source thought.

        """
        store = cast("_StoreReadsBeyondTheProtocol", self._inner)
        async with self._reading():
            return await store.consolidated_source_statuses(reflection_id)

    async def reflections_consolidated_from(self, source_id: str) -> list[str]:
        """Return REFLECTION ids that were consolidated from a source thought (delegated read).

        Args:
            source_id: UUID of the source thought.

        Returns:
            The ids of the REFLECTIONs that name *source_id* as a source.

        """
        store = cast("_StoreReadsBeyondTheProtocol", self._inner)
        async with self._reading():
            return await store.reflections_consolidated_from(source_id)

    async def thought_exists_by_source(
        self,
        *,
        source: str,
        thought_type_value: str,
        filters: MetadataFilter | None = None,
    ) -> bool:
        """Check whether any thought with an exact source and thought_type exists (delegated read).

        Args:
            source: Exact ``source`` field value to match.
            thought_type_value: ``thought_type`` enum string (e.g. ``"REFLECTION"``).
            filters: Optional metadata filter over the thought's own ``metadata``;
                only a thought that passes it counts. Forwarded verbatim.

        Returns:
            ``True`` if at least one matching thought exists.

        """
        store = cast("_StoreReadsBeyondTheProtocol", self._inner)
        async with self._reading():
            return await store.thought_exists_by_source(
                source=source, thought_type_value=thought_type_value, filters=filters
            )

    async def scope_partitions(self, *, lifecycle_status: str = "ACTIVE") -> list[ScopeKey]:
        """Return the distinct scope partition keys of a lifecycle status (delegated read).

        Args:
            lifecycle_status: The lifecycle status whose thoughts are grouped.

        Returns:
            The distinct partition keys, in the wrapped store's order.

        """
        store = cast("_StoreReadsBeyondTheProtocol", self._inner)
        async with self._reading():
            return await store.scope_partitions(lifecycle_status=lifecycle_status)

    async def execute_mindql(
        self,
        query: MindQLQuery,
        *,
        extensions: dict[str, MindQLExtension] | None = None,
    ) -> MindQLResult:
        """Execute an already-parsed MindQL query (guarded read).

        A mutation (``CREATE``, ``UPDATE``, ``DELETE`` or ``INVALIDATE``) is
        refused first, before the plan or the extension map is looked at, and
        nothing is forwarded.  A plain MindQL query is a read, so without
        extension commands it is
        forwarded to the wrapped store inside its ``suppress_access_tracking``
        block, with ``query`` and ``extensions`` passed through as given.  An
        omitted, ``None`` or empty ``extensions`` map carries no extension
        command and is forwarded.  A non-empty map is refused before anything
        runs: its handlers are arbitrary caller code, and the view cannot vouch
        that they never write.

        The wrapped store only has to meet the constructor's requirement, which
        does not include this method.  If it lacks ``execute_mindql``, an
        extension-free read raises the ``AttributeError`` that calling it on
        the store directly raises; a mutation is refused first.

        Args:
            query: A parsed MindQL query.
            extensions: Must be omitted, ``None`` or empty.

        Returns:
            The wrapped store's ``MindQLResult``.

        Raises:
            ReadOnlyViolationError: If ``query`` is a mutation command, or
                ``extensions`` is non-empty.  A mutation is refused whatever
                else the call holds, even a malformed plan.

        """
        if query.command in MUTATION_COMMANDS:
            raise _mutation_commands_refused(query.command)
        if extensions:
            raise _extension_commands_refused()
        store = cast("_MindQLStore", self._inner)
        async with self._reading():
            return await store.execute_mindql(query, extensions=extensions)

    # ── Write operations (blocked) ───────────────────────────────────
    #
    # Each blocker keeps the wrapped store's real parameter names (not
    # underscore-renamed) so both positional and keyword calls bind and then
    # raise ``ReadOnlyViolationError`` — a keyword call like ``remember(text=...)``
    # must not fail at argument binding with ``TypeError`` before reaching the
    # body.  The intentionally-unused arguments are silenced per-parameter with an
    # ARG002 lint suppression.

    async def create_thought(
        self,
        thought: ThoughtRecord,  # noqa: ARG002
        *,
        expires_after_seconds: int | None = None,  # noqa: ARG002
        deduplicate: bool = False,  # noqa: ARG002
    ) -> NoReturn:
        """Blocked: read-only contexts do not allow writes.

        Accepts every keyword the live ``SqliteEngravaCore.create_thought``
        accepts (currently ``expires_after_seconds`` and ``deduplicate``) so
        callers passing them through a read-only view — positionally or by
        keyword — still get a coherent ``ReadOnlyViolationError`` instead of an
        opaque ``TypeError`` from a signature mismatch.

        Raises:
            ReadOnlyViolationError: Always.

        """
        msg = "create_thought"
        raise ReadOnlyViolationError(msg)

    async def get_or_create(
        self,
        thought: ThoughtRecord,  # noqa: ARG002
        *,
        expires_after_seconds: int | None = None,  # noqa: ARG002
    ) -> NoReturn:
        """Blocked: read-only contexts do not allow writes.

        Raises:
            ReadOnlyViolationError: Always.

        """
        msg = "get_or_create"
        raise ReadOnlyViolationError(msg)

    async def upsert_by_hash(
        self,
        thought: ThoughtRecord,  # noqa: ARG002
        *,
        expires_after_seconds: int | None = None,  # noqa: ARG002
        expected_revision: RevisionToken | None = None,  # noqa: ARG002
    ) -> NoReturn:
        """Blocked: read-only contexts do not allow writes.

        Raises:
            ReadOnlyViolationError: Always.

        """
        msg = "upsert_by_hash"
        raise ReadOnlyViolationError(msg)

    async def bulk_store(
        self,
        thoughts: list[ThoughtRecord],  # noqa: ARG002
        *,
        deduplicate: bool = False,  # noqa: ARG002
    ) -> NoReturn:
        """Blocked: read-only contexts do not allow writes.

        Raises:
            ReadOnlyViolationError: Always.

        """
        msg = "bulk_store"
        raise ReadOnlyViolationError(msg)

    async def remember(
        self,
        text: str,  # noqa: ARG002
        *,
        thought_type: ThoughtType = ThoughtType.OBSERVATION,  # noqa: ARG002
        priority: Priority = Priority.P2,  # noqa: ARG002
        lifecycle_status: LifecycleStatus = LifecycleStatus.ACTIVE,  # noqa: ARG002
        source: str = "agent",  # noqa: ARG002
        metadata: dict[str, MetadataValue] | None = None,  # noqa: ARG002
        deduplicate: bool = False,  # noqa: ARG002
    ) -> NoReturn:
        """Blocked: read-only contexts do not allow writes.

        ``remember`` writes a new thought, so it is rejected; the wrapped store's
        keywords are accepted so a positional or keyword pass-through raises a
        coherent ``ReadOnlyViolationError`` rather than an opaque ``TypeError``.

        Raises:
            ReadOnlyViolationError: Always.

        """
        msg = "remember"
        raise ReadOnlyViolationError(msg)

    async def update_thought(
        self,
        thought_id: str,  # noqa: ARG002
        *,
        expected_revision: RevisionToken | None = None,  # noqa: ARG002
        **changes: object,  # noqa: ARG002
    ) -> NoReturn:
        """Blocked: read-only contexts do not allow writes.

        Raises:
            ReadOnlyViolationError: Always.

        """
        msg = "update_thought"
        raise ReadOnlyViolationError(msg)

    async def restore_thought(
        self,
        thought_id: str,  # noqa: ARG002
        *,
        current_cycle: int | None = None,  # noqa: ARG002
        expected_revision: RevisionToken | None = None,  # noqa: ARG002
    ) -> NoReturn:
        """Blocked: read-only contexts do not allow writes.

        Restoring an archived thought is a lifecycle mutation; the wrapped
        store's keywords are accepted so a pass-through call raises a coherent
        ``ReadOnlyViolationError`` rather than an opaque ``TypeError``.

        Raises:
            ReadOnlyViolationError: Always.

        """
        msg = "restore_thought"
        raise ReadOnlyViolationError(msg)

    async def supersede_thought(
        self,
        predecessor_id: str,  # noqa: ARG002
        successor: ThoughtRecord,  # noqa: ARG002
        *,
        at: str | None = None,  # noqa: ARG002
        expected_revision: RevisionToken | None = None,  # noqa: ARG002
    ) -> NoReturn:
        """Blocked: read-only contexts do not allow writes.

        Replacing a thought closes its valid time, inserts a thought and an edge;
        the wrapped store's keywords are accepted so a pass-through call raises
        a coherent ``ReadOnlyViolationError`` rather than an opaque ``TypeError``.

        Raises:
            ReadOnlyViolationError: Always.

        """
        msg = "supersede_thought"
        raise ReadOnlyViolationError(msg)

    async def cleanup_expired(
        self,
        now: str | None = None,  # noqa: ARG002
        *,
        exclude_id: str | None = None,  # noqa: ARG002
    ) -> NoReturn:
        """Blocked: read-only contexts do not allow writes.

        Raises:
            ReadOnlyViolationError: Always.

        """
        msg = "cleanup_expired"
        raise ReadOnlyViolationError(msg)

    async def delete_thought(
        self,
        thought_id: str,  # noqa: ARG002
        *,
        expected_revision: RevisionToken | None = None,  # noqa: ARG002
    ) -> NoReturn:
        """Blocked: read-only contexts do not allow writes.

        The wrapped store's keyword is accepted so a pass-through call raises a
        coherent ``ReadOnlyViolationError`` rather than an opaque ``TypeError``.

        Raises:
            ReadOnlyViolationError: Always.

        """
        msg = "delete_thought"
        raise ReadOnlyViolationError(msg)

    async def record_access(self, thought_id: str) -> NoReturn:  # noqa: ARG002
        """Blocked: read-only contexts do not allow writes.

        Recording an access mutates ``access_count`` / ``last_accessed_at``, so
        it is a write even though it targets telemetry rather than content.
        Delegated reads suppress the wrapped store's *implicit* access tracking;
        this *explicit* entry point is likewise blocked.

        Raises:
            ReadOnlyViolationError: Always.

        """
        msg = "record_access"
        raise ReadOnlyViolationError(msg)

    async def confirm_thought(self, thought_id: str) -> NoReturn:  # noqa: ARG002
        """Blocked: read-only contexts do not allow writes.

        Recording a confirmation mutates ``confirmation_count``, so it is a
        write even though it targets telemetry rather than content.

        Raises:
            ReadOnlyViolationError: Always.

        """
        msg = "confirm_thought"
        raise ReadOnlyViolationError(msg)

    async def create_edge(self, edge: EdgeRecord) -> NoReturn:  # noqa: ARG002
        """Blocked: read-only contexts do not allow writes.

        Raises:
            ReadOnlyViolationError: Always.

        """
        msg = "create_edge"
        raise ReadOnlyViolationError(msg)

    async def update_edge(
        self,
        edge_id: str,  # noqa: ARG002
        *,
        expected_revision: RevisionToken | None = None,  # noqa: ARG002
        **changes: object,  # noqa: ARG002
    ) -> NoReturn:
        """Blocked: read-only contexts do not allow writes.

        Raises:
            ReadOnlyViolationError: Always.

        """
        msg = "update_edge"
        raise ReadOnlyViolationError(msg)

    async def delete_edge(
        self,
        edge_id: str,  # noqa: ARG002
        *,
        expected_revision: RevisionToken | None = None,  # noqa: ARG002
    ) -> NoReturn:
        """Blocked: read-only contexts do not allow writes.

        The wrapped store's keyword is accepted so a pass-through call raises a
        coherent ``ReadOnlyViolationError`` rather than an opaque ``TypeError``.

        Raises:
            ReadOnlyViolationError: Always.

        """
        msg = "delete_edge"
        raise ReadOnlyViolationError(msg)

    async def store_embedding(
        self,
        thought_id: str,  # noqa: ARG002
        vector: list[float],  # noqa: ARG002
        *,
        model_name: str = "all-MiniLM-L12-v2",  # noqa: ARG002
        embedding_id: str | None = None,  # noqa: ARG002
    ) -> NoReturn:
        """Blocked: read-only contexts do not allow writes.

        Raises:
            ReadOnlyViolationError: Always.

        """
        msg = "store_embedding"
        raise ReadOnlyViolationError(msg)

    async def create_action(self, action: ActionRecord) -> NoReturn:  # noqa: ARG002
        """Blocked: read-only contexts do not allow writes.

        Raises:
            ReadOnlyViolationError: Always.

        """
        msg = "create_action"
        raise ReadOnlyViolationError(msg)

    async def update_action(
        self,
        action_id: str,  # noqa: ARG002
        *,
        status: ActionStatus | None = None,  # noqa: ARG002
        verification_status: VerificationStatus | None = None,  # noqa: ARG002
        expected_revision: RevisionToken | None = None,  # noqa: ARG002
    ) -> NoReturn:
        """Blocked: read-only contexts do not allow writes.

        Raises:
            ReadOnlyViolationError: Always.

        """
        msg = "update_action"
        raise ReadOnlyViolationError(msg)

    async def derive_existing(self, thought_id: str) -> NoReturn:  # noqa: ARG002
        """Blocked: read-only contexts do not allow writes.

        ``derive_existing`` is a write entry point (it persists derived child
        records), so it is blocked even though it reads a source thought first.

        Raises:
            ReadOnlyViolationError: Always.

        """
        msg = "derive_existing"
        raise ReadOnlyViolationError(msg)

    async def invalidate_thought(
        self,
        thought_id: str,  # noqa: ARG002
        valid_until: str,  # noqa: ARG002
        *,
        expected_revision: RevisionToken | None = None,  # noqa: ARG002
    ) -> NoReturn:
        """Blocked: read-only contexts do not allow writes.

        Closing a thought's valid-time interval rewrites the stored thought, so
        it is a write even though the row is kept.

        Raises:
            ReadOnlyViolationError: Always.

        """
        msg = "invalidate_thought"
        raise ReadOnlyViolationError(msg)

    async def invalidate_edge(
        self,
        edge_id: str,  # noqa: ARG002
        valid_until: str,  # noqa: ARG002
        *,
        expected_revision: RevisionToken | None = None,  # noqa: ARG002
    ) -> NoReturn:
        """Blocked: read-only contexts do not allow writes.

        Raises:
            ReadOnlyViolationError: Always.

        """
        msg = "invalidate_edge"
        raise ReadOnlyViolationError(msg)

    async def run_hygiene(
        self,
        *,
        current_cycle: int | None = None,  # noqa: ARG002
        now: datetime.datetime | None = None,  # noqa: ARG002
    ) -> NoReturn:
        """Blocked: read-only contexts do not allow writes.

        A hygiene pass archives thoughts, collects garbage and sweeps orphaned
        reflections, so it is a write.

        Raises:
            ReadOnlyViolationError: Always.

        """
        msg = "run_hygiene"
        raise ReadOnlyViolationError(msg)

    async def backfill_embeddings(
        self,
        *,
        batch_size: int = 64,  # noqa: ARG002
        limit: int | None = None,  # noqa: ARG002
    ) -> NoReturn:
        """Blocked: read-only contexts do not allow writes.

        A backfill stores vectors for eligible thoughts that have none, so it
        is a write. The coverage figures it works from are readable through
        :meth:`metrics`.

        Raises:
            ReadOnlyViolationError: Always.

        """
        msg = "backfill_embeddings"
        raise ReadOnlyViolationError(msg)

    async def consolidate(
        self,
        *,
        current_cycle: int | None = None,  # noqa: ARG002
    ) -> NoReturn:
        """Blocked: read-only contexts do not allow writes.

        A consolidation cycle flushes pending access telemetry, may run a
        hygiene pass and runs the dreaming extension, so it is a write.

        Raises:
            ReadOnlyViolationError: Always.

        """
        msg = "consolidate"
        raise ReadOnlyViolationError(msg)

    async def retire_orphan_reflections(self) -> NoReturn:
        """Blocked: read-only contexts do not allow writes.

        Retiring a reflection changes its lifecycle status.

        Raises:
            ReadOnlyViolationError: Always.

        """
        msg = "retire_orphan_reflections"
        raise ReadOnlyViolationError(msg)

    async def flush_access_buffer(self) -> NoReturn:
        """Blocked: read-only contexts do not allow writes.

        Flushing applies buffered access events to ``access_count`` and
        ``last_accessed_at``, so it is a write even though it targets telemetry
        rather than content.

        Raises:
            ReadOnlyViolationError: Always.

        """
        msg = "flush_access_buffer"
        raise ReadOnlyViolationError(msg)
