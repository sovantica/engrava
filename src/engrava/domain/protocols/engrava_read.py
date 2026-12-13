"""EngravaReadProtocol — the read-only capability of the core store.

Isolates the **non-mutating** half of :class:`EngravaCoreProtocol`: thought and
edge retrieval, embedding lookup, similarity / full-text / hybrid search, and
health metrics.  Splitting the read surface into its own runtime-checkable
protocol lets a read-only view (``ReadOnlyEngrava``) declare — and be mechanically
verified against — exactly the capabilities it forwards, so the view can never
silently drift out of parity with the store it wraps.

Membership rule:
    A method belongs here only if it is free of persistent mutation *as a
    contract*.  Retrieval methods that a concrete backend couples to an
    access-frequency signal (a deferred, best-effort telemetry write) still
    qualify — that side effect is optional store instrumentation, not part of the
    read contract — but a read-only view is responsible for suppressing it (see
    ``ReadOnlyEngrava``).  Any method that mutates the thought graph as its
    purpose belongs to the writable :class:`EngravaCoreProtocol` instead.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Sequence

    from engrava.domain.enums import EdgeType, KnowledgeSource, ThoughtVisibility
    from engrava.domain.models.action import ActionRecord
    from engrava.domain.models.edge import EdgeRecord
    from engrava.domain.models.embedding import EmbeddingRecord
    from engrava.domain.models.filters import MetadataFilter, ValidTime, VisibilityQueryFilter
    from engrava.domain.models.metrics import EngravaMetrics
    from engrava.domain.models.search import HybridSearchResult
    from engrava.domain.models.thought import ThoughtRecord
    from engrava.domain.models.versioned import Versioned


@runtime_checkable
class EngravaReadProtocol(Protocol):
    """Read-only persistence interface for core thought-graph data.

    The non-mutating half of :class:`EngravaCoreProtocol`.  Implementations
    provide async retrieval for thoughts, edges, embeddings, and the
    similarity / full-text / hybrid search paths, plus a metrics snapshot and
    the cognitive-cycle high-water mark.  A store that satisfies the full
    :class:`EngravaCoreProtocol` satisfies this protocol by construction.  A
    write-blocking view (``ReadOnlyEngrava``) implements this protocol for its
    reads and typed-rejects every write at call time; because those rejecting
    write methods are still real members, such a view *structurally* presents the
    writable names too, so its read-only nature is behavioural (writes raise), not
    the absence of the write methods.
    """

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
        retrieval case: implementations delegate to ``search_hybrid`` with
        the query text and the given ``top_k`` and recency reference.

        Args:
            query: Natural-language text to search for.
            top_k: Maximum number of results to return.
                An ``int`` from ``0`` to ``9223372036854775807`` (not a ``bool``); a negative
                or larger value raises ``ValueError``, and a ``bool`` or non-``int``
                raises ``TypeError``.
            current_cycle: Current cognitive cycle (cognitive-cycle recency).
                When provided, the recency signal is blended into ranking; when
                ``None``, cycle recency is skipped. Mutually exclusive with
                ``recency_now``: both **explicit** ⇒ ``RecencyModeConflictError``.
            recency_now: Optional caller-supplied "now" instant (ISO-8601)
                selecting transaction-time recency (age by ``updated_at`` /
                ``created_at`` in wall-clock seconds); takes precedence over a
                passive ``cycle_provider``. The core reads no host clock to
                rank by recency -- omitting it leaves the axis off. The call's
                expiry filters judge ``expires_at`` at this instant too (a thought
                is expired when its ``expires_at`` is at or before it); without it
                they compare with one host-clock instant read when the call begins.
            recency_now_half_life: Optional transaction-time half-life override,
                in seconds; consulted only with ``recency_now`` (validated
                ``> 0`` then, ignored without it).
            thought_type: Optional exact-equality filter on ``thought_type``;
                delegated to ``search_hybrid``. ``None`` leaves the candidate
                set unchanged.
            lifecycle_status: Optional exact-equality filter on
                ``lifecycle_status``; delegated to ``search_hybrid``.
                ``"ARCHIVED"`` requires ``include_archived=True``.
            priority: Optional exact-equality filter on ``priority``;
                delegated to ``search_hybrid``.
            filters: Optional metadata filter (an ``AND`` of typed field
                predicates over ``metadata``); delegated to
                ``search_hybrid``. ``None`` leaves the candidate set
                unchanged.
            visibility: Optional bounded visibility query filter; delegated
                to ``search_hybrid``. A query refinement, not access
                control — it enforces nothing and is bypassable.
            valid_time: Optional ``ValidTime`` predicate over the thought's own
                ``valid_from`` / ``valid_until`` columns; delegated to
                ``search_hybrid``. ``None`` leaves the candidate set unchanged.
            thought_visibility: Optional filter on the thought's own
                ``visibility`` column (a ``ThoughtVisibility`` or its string
                value); delegated to ``search_hybrid``. Not the metadata
                ``visibility`` filter above.
            exclude_thought_visibility: Optional exclusion on the
                ``visibility`` column; delegated to ``search_hybrid``.
            collapse_key: Optional de-fragmentation unit key (a single
                metadata path or an ordered sequence forming a composite key);
                delegated to ``search_hybrid``. Keeps one best-ranked row per
                caller-defined unit and backfills deeper distinct units. A
                presentation / de-dup convenience, not a filter and not
                isolation. The collapse step mutates no score, but *setting*
                ``collapse_key`` widens the internal candidate pool, which can
                rescale normalized fusion scores and shift order among units;
                only ``collapse_key=None`` leaves the result path unchanged.
            collapse_max_per_unit: Optional intra-unit retention depth for
                ``collapse_key``; delegated to ``search_hybrid``. ``None``
                (default) keeps one best row per unit; an integer ``>= 1`` keeps
                up to that many highest-ranked members of a unit and backfills
                the freed slots with deeper distinct units. Only effective with
                ``collapse_key``; rejected when ``< 1``.
            include_archived: When ``False`` (default) archived thoughts are
                excluded from every retrieval path; delegated to
                ``search_hybrid``. When ``True`` archived rows are re-admitted for
                this call without restoring them.

        Returns:
            A ``HybridSearchResult`` with the ranked matches and the set of
            backends that contributed.

        """
        ...

    async def get_thought(self, thought_id: str) -> ThoughtRecord | None:
        """Retrieve a thought by its ID.

        Args:
            thought_id: UUID of the thought to retrieve.

        Returns:
            The thought record, or None if not found.

        """
        ...

    async def get_thoughts(self, thought_ids: Sequence[str]) -> list[ThoughtRecord | None]:
        """Retrieve many thoughts by their IDs in one call.

        One entry per input id, in input order: the record :meth:`get_thought`
        returns for that id, or None where the thought is not found (retrieval
        hooks, access buffering and the absence of any filter included). Every
        row is read before any hook runs, so a failure while reading stages no
        access, and a hook's writes are not seen by later positions.

        Args:
            thought_ids: The ids to retrieve. A single ``str`` is refused.

        Returns:
            The records, aligned with ``thought_ids``.

        """
        ...

    async def get_thought_versioned(self, thought_id: str) -> Versioned[ThoughtRecord] | None:
        """Retrieve a thought together with a token for the version read.

        The record is what :meth:`get_thought` returns (retrieval hooks and
        access buffering included). The token names the stored row and the
        database's restore epoch; pass it, unchanged, as ``expected_revision``
        to a later write on this thought to have the write refused if the
        thought's ``revision`` moved in between (a confirmation or a recorded
        access does not move it).

        Args:
            thought_id: UUID of the thought to retrieve.

        Returns:
            The record and its token, or None if not found.

        """
        ...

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
            visibility: Include only thoughts with this visibility. A value that
                is not a ``ThoughtVisibility`` or one of its string values raises
                ``ValueError``.
            exclude_visibility: Exclude thoughts with this visibility. Same
                values and error as ``visibility``.
            include_expired: If True, include expired thoughts.
            provenance_filter: Optional typed ``AND`` filter over the
                ``provenance`` JSON column (read-only; reuses the metadata
                filter machinery). ``None`` leaves the result unchanged.
                Provenance is an untrusted hint, not a security boundary.
            filters: Optional typed ``AND`` filter over the thought's own
                ``metadata`` column (the same machinery ``search_hybrid``'s
                ``filters`` uses). ``None`` (or an empty filter) leaves the
                result unchanged. Applied before ``ORDER BY``/``LIMIT``/
                ``OFFSET``. A row whose ``metadata_json`` is malformed JSON
                never matches a non-empty filter.
            valid_time: Optional ``ValidTime`` predicate over the thought's own
                ``valid_from`` / ``valid_until`` columns (``ValidTime.at``,
                ``ValidTime.within`` or ``ValidTime.between``, with the MindQL
                meaning of that name). ``None`` leaves the result unchanged.
                Applied before ``ORDER BY``/``LIMIT``/``OFFSET``.
            order_by: What the listing is ordered by, newest first:
                ``"updated_cycle"`` (the default), ``"updated_at"`` or
                ``"created_at"``. Every order ends with ``thought_id``
                descending, so, given non-``NULL`` ids, tied rows come back in
                a fixed order and ``limit``/``offset`` pages partition the
                selected rows while those rows and their order do not change
                between calls (unless
                ``include_expired``, a row that expires in between leaves the
                set). An unknown value raises ``ValueError``.
            limit: Maximum number of results to return.
                An ``int`` from ``0`` to ``9223372036854775807`` (not a ``bool``); a negative
                or larger value raises ``ValueError``, and a ``bool`` or non-``int``
                raises ``TypeError``.
            offset: Number of results to skip. Same range and errors as ``limit``.

        Returns:
            List of matching thought records, in the order ``order_by`` names.

        """
        ...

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
            include_archived: When ``False`` (default) archived thoughts
                (``lifecycle_status = 'ARCHIVED'``) are excluded; when ``True``
                they are re-admitted for this call without restoring them.
            filters: Optional typed ``AND`` filter over the thought's own
                ``metadata`` column (the one ``search_hybrid``'s ``filters``
                takes). Applied before cosine and ``top_k``, so a thought it
                excludes is never returned and never takes a slot. ``None`` (or
                an empty filter) leaves the search unchanged.

        Returns:
            List of (thought_id, similarity_score) tuples, sorted descending.

        """
        ...

    async def search_fts(
        self,
        query: str,
        top_k: int = 10,
        *,
        include_archived: bool = False,
    ) -> list[tuple[str, float]]:
        """Full-text search using SQLite FTS5 with BM25 ranking.

        Searches ``essence`` and ``content`` fields for keyword matches.
        Best for proper names, identifiers, and codes where embedding
        similarity is weak (e.g. ``"Kowalski"``, ``"REQ-FUNC*"``).

        Args:
            query: Search query string.  FTS5 syntax is supported
                (e.g. ``"projekt AND Alpha"``, ``"REQ-FUNC*"``).
            top_k: Maximum number of results.
                An ``int`` from ``0`` to ``9223372036854775807`` (not a ``bool``); a negative
                or larger value raises ``ValueError``, and a ``bool`` or non-``int``
                raises ``TypeError``.
            include_archived: When ``False`` (default) archived thoughts
                (``lifecycle_status = 'ARCHIVED'``) are excluded from matches;
                when ``True`` they are re-admitted for this call without
                restoring them.

        Returns:
            List of ``(thought_id, score)`` tuples sorted by relevance
            (higher score = more relevant).  The score is BM25, except when
            the bare normalization adds parts, on the first attempt or the
            retry: a thought the query's own words match scores its BM25 over
            those words plus half its BM25 over the added parts, and a thought
            found only through the added parts comes after every such thought;
            when both kinds are returned its score is at most half of theirs
            (scaled down when needed), so a score may not be a raw BM25
            value.  Returns an empty
            list when the FTS5 index is not available (a database that has
            not been migrated has none).

        """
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

        Calls ``search_fts()`` and ``search_similar()`` independently,
        normalizes scores to ``[0, 1]``, applies weighted fusion,
        deduplicates by ``thought_id``, and returns merged results.

        Score normalization:
            - Keyword (FTS5): the arm's scores, min-max normalized within the
              result set.  The arm's order and scores are those of
              ``search_fts``; the final order also weighs the other signals.
            - Cosine (vector): already in ``[0, 1]``, used as-is.
            - Recency: exponential decay from ``updated_cycle``.

        Graceful degradation:
            - If FTS5 is unavailable, ``query_text`` is empty, or
              ``fts_weight`` is ``0.0``, FTS is skipped.
            - If no embeddings exist, the vector arm finds nothing.
            - If ``query_vector`` is ``None`` and no embedding provider is
              configured, or ``vector_weight`` is ``0.0``, vector search is
              skipped. A zero weight skips more than the score: the query is
              not embedded, an explicit ``query_vector`` is neither read nor
              checked, and no provider call happens.
            - If neither recency reference (``current_cycle`` or
              ``recency_now``) is present, recency is skipped.
            - Disabled component weights are redistributed
              proportionally to active components.
            - If neither the FTS nor the vector arm is left active (both
              weights ``0.0``, or one ``0.0`` and the other arm unavailable
              too), the call falls back to a query-less window that does not
              match the query text; when recency is active there, its decay
              is weighted by the same redistributed recency weight the
              active-arm path applies to its own recency signal.

        Recency has two separately-typed axes; a query selects **exactly one**
        reference — the cognitive ``current_cycle`` or the transaction-time
        ``recency_now``. An explicit ``recency_now`` takes precedence over a
        passive ``cycle_provider``; supplying both **explicit** references raises
        ``RecencyModeConflictError``. The recency score reads no host clock: a
        missing ``recency_now`` simply leaves the transaction axis off. Expiry
        uses ``recency_now`` when it is given; edge validity (``valid_until``
        only) uses the host clock.

        Args:
            query_text: Text query for FTS5 keyword search.
            query_vector: Embedding vector for similarity search. When
                ``None`` and an embedding provider is configured, non-blank
                query text is auto-embedded — but only with a positive
                ``vector_weight``; at ``0.0`` neither an explicit vector nor
                the provider is consulted.
            top_k: Maximum number of final merged results.
                An ``int`` from ``0`` to ``9223372036854775807`` (not a ``bool``); a negative
                or larger value raises ``ValueError``, and a ``bool`` or non-``int``
                raises ``TypeError``.
            fts_weight: Optional FTS5 fusion-weight override. ``0.0`` skips
                the FTS arm entirely.
            vector_weight: Optional vector fusion-weight override. ``0.0``
                skips the vector arm entirely.
            recency_weight: Optional recency fusion-weight override.
            recency_half_life: Optional cognitive-cycle recency half-life
                override (in cycles).
            current_cycle: Current cycle number for cognitive-cycle recency.
                Mutually exclusive with ``recency_now``.
            recency_now: Optional caller-supplied "now" instant (ISO-8601)
                selecting transaction-time recency (age by ``updated_at`` /
                ``created_at`` in wall-clock seconds); takes precedence over a
                passive ``cycle_provider``. Parsed / UTC-normalised via the
                shared temporal helper (naive as UTC; host tz never consulted);
                malformed ⇒ ``InvalidRecencyArgumentError``.
                The call's expiry filters judge ``expires_at`` at this instant
                too (a thought is expired when its ``expires_at`` is at or
                before it); without it they compare with one host-clock instant
                read when the call begins.
            recency_now_half_life: Optional transaction-time half-life override,
                in seconds (default 604800 = 7 days); consulted only with
                ``recency_now`` (validated ``> 0`` then, ignored without it).
            fts_top_k: Minimum candidate pool from FTS5 before fusion; raised
                to ``top_k`` when smaller, before any collapse-pool widening.
                Same range and errors as ``top_k``.
            vector_top_k: Minimum candidate pool from vector search before
                fusion; raised to ``top_k`` when smaller, before any
                collapse-pool widening. Same range and errors as ``top_k``.
            thought_type: Optional exact-equality filter on the thought's own
                ``thought_type`` column, the same semantics
                ``list_thoughts(thought_type=...)`` has. ``None`` leaves the
                candidate set unchanged. Applied pre-ranking at every site
                ``filters`` reaches, combined with the metadata predicate but
                outside its ``json_valid`` guard.
            lifecycle_status: Optional exact-equality filter on
                ``lifecycle_status``, with the same pre-ranking semantics as
                ``thought_type``. ``"ARCHIVED"`` without
                ``include_archived=True`` raises ``ValueError``.
            priority: Optional exact-equality filter on ``priority``, with the
                same pre-ranking semantics as ``thought_type``.
            filters: Optional metadata filter (an ``AND`` of typed field
                predicates over ``metadata``), applied in-arm before each
                arm's limit so it never starves ``top_k``. ``None`` (or an
                empty filter) leaves the candidate set unchanged.
            visibility: Optional bounded visibility query filter for the
                "public-or-mine" pattern. A query refinement, **not** access
                control — it performs no authentication, authorization, or
                ownership enforcement; the caller can forge ``owner``; it is
                bypassable; it must not be used to protect tenant data.
            valid_time: Optional ``ValidTime`` predicate (``ValidTime.at``,
                ``.within`` or ``.between``) over the thought's own
                ``valid_from`` / ``valid_until`` columns, with the meaning of
                the MindQL predicate of that name. Applied pre-ranking at every
                site ``filters`` reaches, so the top-k is filled from the
                thoughts that pass. ``None`` leaves the candidate set unchanged.
            thought_visibility: Optional filter on the thought's own
                ``visibility`` **column** (a ``ThoughtVisibility`` or its string
                value), with the semantics of ``list_thoughts(visibility=...)``.
                Not the metadata-based ``visibility`` filter above. Applied
                pre-ranking like ``valid_time``. ``None`` leaves the candidate
                set unchanged.
            exclude_thought_visibility: Optional exclusion on the ``visibility``
                column, with the semantics of
                ``list_thoughts(exclude_visibility=...)`` and the same
                pre-ranking.
            collapse_key: Optional de-fragmentation unit key — a single
                metadata path or an ordered sequence of paths forming a
                composite key. When set, among the already-ranked candidates
                only the single best-ranked row per caller-defined unit reaches
                the result and the freed slots are backfilled by deeper
                distinct units. A **presentation / de-dup convenience, not a
                filter and not isolation**: it does not change which rows are
                *eligible*, and the collapse step itself mutates no score (it
                only drops lower-ranked same-unit members). *Setting*
                ``collapse_key`` does, however, widen the internal candidate
                pool for deeper backfill, which — because the keyword arm is
                min-max normalized over the candidate set — can rescale
                normalized fusion scores and shift order among units; only
                ``collapse_key=None`` leaves the candidate, score, and order
                path byte-identical to the unfiltered query. It is only as
                meaningful as the unit metadata the application writes (a
                missing or malformed key ⇒ the row is its own unit, never
                collapsed).
            collapse_max_per_unit: Optional intra-unit retention depth for
                ``collapse_key`` — how many rows of one unit may reach the
                result. ``None`` (default) keeps one best row per unit; an
                integer ``>= 1`` keeps up to that many highest-ranked members of
                a unit and lets the freed slots backfill deeper distinct units.
                Only takes effect together with ``collapse_key``, only relaxes
                the intra-unit count (never adds a non-candidate row, mutates a
                score, or drops a distinct unit as a side effect), and is
                rejected when ``< 1``.
            include_archived: When ``False`` (default) archived thoughts
                (``lifecycle_status = 'ARCHIVED'``) are excluded from every
                candidate path — the FTS and vector arms, the query-less
                fallback, and the ``CONSOLIDATED_FROM`` graph expansion. When
                ``True`` archived rows are re-admitted across all of those paths
                for this call without restoring them. The independent
                retired-REFLECTION freshness floor is unaffected either way.

        Returns:
            ``HybridSearchResult`` with ranked results and the set of
            backends that contributed (e.g. ``{"fts5", "vector"}``).

        """
        ...

    async def metrics(self) -> EngravaMetrics:
        """Return a point-in-time snapshot of store health and workload metrics."""
        ...

    async def max_cycle(self) -> int:
        """Return the store's cognitive-cycle high-water mark.

        The maximum cognitive cycle across **every** cycle-bearing record —
        ``MAX(thought.updated_cycle)`` unioned with ``MAX(edge.created_cycle)``
        — i.e. the true store high-water mark, not merely the thought maximum
        (an edge created at a higher cycle than any thought still counts).

        This is a read-only recovery accessor: a consumer that advances its own
        cognitive cycle can resume its counter from this value across process
        restarts. On an empty store — or one where every record is stamped
        cycle ``0`` — it returns ``0``.

        Returns:
            The maximum cognitive cycle stored, or ``0`` when the store holds no
            cycle-bearing records.

        """
        ...

    async def get_edge_versioned(self, edge_id: str) -> Versioned[EdgeRecord] | None:
        """Retrieve an edge by its ID, together with a token for the version read.

        The single-id read for an edge. The record is the one ``get_edges``
        returns for it (no retrieval hook runs and no access is buffered). The
        token names the stored row and the database's restore epoch; pass it,
        unchanged, as ``expected_revision`` to a later ``update_edge`` or
        ``invalidate_edge`` on this edge to have the write refused if the
        edge's ``revision`` moved in between.

        Args:
            edge_id: UUID of the edge to retrieve.

        Returns:
            The record and its token, or None if not found.

        """
        ...

    async def get_edges(
        self,
        thought_id: str,
        *,
        direction: str = "BOTH",
    ) -> list[EdgeRecord]:
        """Retrieve edges connected to a thought.

        Args:
            thought_id: UUID of the thought.
            direction: 'IN', 'OUT', or 'BOTH'.

        Returns:
            List of matching edge records.

        """
        ...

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
                ``metadata_json`` column (reuses the metadata-filter machinery,
                EQ / IN + ``$``/``$.key``/``$[0]`` JSONPath only). ``None`` leaves
                the result unchanged. Edges with malformed ``metadata_json`` never
                match a non-empty filter. A query refinement, not a security
                boundary.
            endpoint_filters: Optional typed ``AND`` filter over **both**
                endpoints' own ``metadata_json``. An edge is kept only when
                both the source and target thought exist and each one's
                metadata matches. ``None`` (or an empty filter) leaves the
                result unchanged. An endpoint with malformed ``metadata_json``
                never matches a non-empty filter.
            limit: Maximum number of edges to return.
                An ``int`` from ``0`` to ``9223372036854775807`` (not a ``bool``); a negative
                or larger value raises ``ValueError``, and a ``bool`` or non-``int``
                raises ``TypeError``.
            offset: Number of edges to skip, applied with ``limit`` after
                every filter. Same range and errors as ``limit``.

        Returns:
            List of matching edge records, ordered by ``created_cycle`` DESC,
            then ``edge_id`` DESC.

        Raises:
            ValueError: If ``offset`` is negative.

        """
        ...

    async def get_embedding(self, thought_id: str) -> EmbeddingRecord | None:
        """Retrieve the embedding for a thought.

        Args:
            thought_id: UUID of the thought.

        Returns:
            The EmbeddingRecord, or None if not found.

        """
        ...

    async def get_action_versioned(self, action_id: str) -> Versioned[ActionRecord] | None:
        """Retrieve an action by its ID, together with a token for the version read.

        The single-id read for an action. The record is the one ``get_actions``
        returns for it (no retrieval hook runs and no access is buffered). The
        token names the stored row and the database's restore epoch; pass it,
        unchanged, as ``expected_revision`` to a later ``update_action`` on this
        action to have the write refused if the action's ``revision`` moved in
        between.

        Args:
            action_id: UUID of the action to retrieve.

        Returns:
            The record and its token, or None if not found.

        """
        ...

    async def get_actions(self, thought_id: str) -> list[ActionRecord]:
        """Retrieve actions linked to a thought.

        Args:
            thought_id: UUID of the thought.

        Returns:
            List of action records.

        """
        ...
