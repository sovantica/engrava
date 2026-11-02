"""EngravaCoreProtocol — core persistence interface.

Defines the abstract interface for thought-graph CRUD, edge management,
embedding storage, and similarity search.  This is the **core** protocol
— no cognitive-layer-specific methods belong here (free-tier boundary).

The read (non-mutating) half lives in
:class:`~engrava.domain.protocols.engrava_read.EngravaReadProtocol`, which this
protocol extends; the methods declared *here* are the writable capabilities
(persist, update, delete, and the derived-records write entry point).  A full
store satisfies both by construction.  A read-only view
(:class:`~engrava.infrastructure.read_only_store.ReadOnlyEngrava`) delegates the
``EngravaReadProtocol`` reads and typed-rejects every write; because it must
still expose the write method *names* in order to reject them, it also
structurally satisfies ``EngravaCoreProtocol`` — so its read-only guarantee is
**behavioural** (a write call raises ``ReadOnlyViolationError``), not a
structural exclusion.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from engrava.domain.enums import LifecycleStatus, Priority, ThoughtType
from engrava.domain.protocols.engrava_read import EngravaReadProtocol

if TYPE_CHECKING:
    from engrava.domain.enums import (
        ActionStatus,
        VerificationStatus,
    )
    from engrava.domain.models.action import ActionRecord
    from engrava.domain.models.edge import EdgeRecord
    from engrava.domain.models.embedding import EmbeddingRecord
    from engrava.domain.models.supersession import SupersessionResult
    from engrava.domain.models.thought import MetadataValue, ThoughtRecord
    from engrava.domain.models.ttl import CleanupResult
    from engrava.domain.models.versioned import RevisionToken
    from engrava.domain.protocols.derived_records import DeriveResult


@runtime_checkable
class EngravaCoreProtocol(EngravaReadProtocol, Protocol):
    """Abstract persistence interface for core thought-graph data.

    Implementations must provide async CRUD for thoughts, edges,
    and embedding-based search.  Extends
    :class:`~engrava.domain.protocols.engrava_read.EngravaReadProtocol` with the
    writable capabilities; the read surface is inherited unchanged.
    """

    async def create_thought(
        self,
        thought: ThoughtRecord,
        *,
        expires_after_seconds: int | None = None,
        deduplicate: bool = False,
    ) -> ThoughtRecord:
        """Persist a new thought record.

        Args:
            thought: The thought record to create.
            expires_after_seconds: Optional TTL in seconds, a positive ``int``
                (not a ``bool``) whose expiry fits a ``datetime``.  When
                provided, ``expires_at`` is computed as *now + seconds*.  Takes
                precedence over the store's ``default_ttl_seconds``.  It
                applies only to a row this call inserts: a deduplication hit
                returns the existing row with its own ``expires_at`` unchanged.
                The value is checked on the hit path too.
            deduplicate: When ``True`` and an existing thought of the same
                scope (``metadata["scope"]``) with the
                same SHA-256 ``content_hash`` already exists,
                implementations should increment its
                ``confirmation_count`` and return the existing record
                rather than inserting a duplicate.  Default ``False``
                preserves create-on-every-call semantics so existing
                callers are unaffected.  Implementations that cannot
                support deduplication MUST raise on ``deduplicate=True``
                rather than silently ignoring it.

        Returns:
            The persisted thought record (or the existing record with a
            bumped ``confirmation_count`` when deduplication hits).

        Raises:
            ValueError: If a thought with the same ID already exists, or if
                ``expires_after_seconds`` is not a positive ``int`` whose
                expiry fits a ``datetime``.

        """
        ...

    async def get_or_create(
        self,
        thought: ThoughtRecord,
        *,
        expires_after_seconds: int | None = None,
    ) -> tuple[ThoughtRecord, bool]:
        """Fetch an existing thought by content hash, or create it.

        A convenience over content-hash deduplication that returns whether it
        created, eliminating the caller's check-then-create round trip. On a
        hash hit the existing record is returned with ``created=False`` (its
        ``confirmation_count`` bumped, identical to
        ``create_thought(deduplicate=True)``); on a miss a new row is inserted
        and returned with ``created=True``. The matched row's mutable fields are
        not altered from ``thought`` — use :meth:`upsert_by_hash` for that.

        Args:
            thought: The candidate thought (its ``content`` supplies the hash).
            expires_after_seconds: Optional relative TTL, a positive ``int``
                (not a ``bool``) whose expiry fits a ``datetime``, applied only
                on create. A hit returns the existing row with its own
                ``expires_at`` unchanged. The value is checked on the hit path
                too.

        Returns:
            A ``(record, created)`` tuple; ``created`` is ``True`` on insert.

        Raises:
            ValueError: If ``expires_after_seconds`` is not a positive ``int``
                whose expiry fits a ``datetime``.

        """
        ...

    async def upsert_by_hash(
        self,
        thought: ThoughtRecord,
        *,
        expires_after_seconds: int | None = None,
        expected_revision: RevisionToken | None = None,
    ) -> ThoughtRecord:
        """Insert a thought, or update the matching row's mutable fields in place.

        Update-on-match content-hash upsert, distinct from
        ``create_thought(deduplicate=True)``: on a hash hit the stored row's
        mutable fields (``essence``, ``priority``, ``metadata``, ``visibility``,
        ``lifecycle_status``, ``source``, ``confidence``, ``source_type``,
        ``thought_type``) are overwritten from ``thought`` and the updated
        record returned — ``confirmation_count`` is *not* bumped. ``content`` is
        never rewritten (it is the hash key). A miss delegates to
        :meth:`create_thought`.

        With ``expected_revision`` the caller asserts that a row holding this
        content exists and has not changed since the token was read: the call
        then never inserts, and raises
        :class:`~engrava.domain.exceptions.StaleDataError` when no row has this
        content or the matched row has changed (a no-op included), and
        :class:`~engrava.domain.exceptions.InvalidRevisionTokenError` when the
        token names another row.

        Args:
            thought: The desired thought state (its ``content`` supplies the
                hash; its mutable fields are copied onto a matched row).
            expires_after_seconds: Optional relative TTL, a positive ``int``
                (not a ``bool``) whose expiry fits a ``datetime``, applied only
                on insert. A hit leaves the existing row's ``expires_at``
                unchanged. The value is checked on the hit path too.
            expected_revision: Keyword-only. A token from a versioned read of
                the row this content is expected to match. ``None`` (the
                default) leaves the call exactly as it was.

        Returns:
            The freshly inserted row on a miss, or the updated existing row on a
            hit.

        Raises:
            ValueError: If ``expires_after_seconds`` is not a positive ``int``
                whose expiry fits a ``datetime``.

        """
        ...

    async def bulk_store(
        self,
        thoughts: list[ThoughtRecord],
        *,
        deduplicate: bool = False,
    ) -> list[ThoughtRecord]:
        """Persist many thoughts in one transaction, all-or-nothing when this call owns it.

        Batch analogue of :meth:`create_thought`: the whole loop commits once
        (not per row) and is transactional — if any row raises, the entire batch
        is rolled back and nothing is persisted, provided this call's own
        transaction is the outermost one. Nested inside a caller's own
        ``suspend_auto_commit()`` window, a caught failure can still commit the
        batch's already-inserted rows along with the caller's own work — see
        the concrete store's ``bulk_store`` docstring for the full mechanics.
        The returned list is in input order. When auto-embed is active, all
        inserted thoughts are embedded in a single batch provider call,
        producing vectors byte-identical to per-thought embedding.

        Args:
            thoughts: The thoughts to persist, in order (empty list ⇒ ``[]``).
            deduplicate: Applied per row like ``create_thought(deduplicate=True)``.

        Returns:
            The persisted records in input order.

        """
        ...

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

        Ergonomic shorthand over :meth:`create_thought` for the common
        case of persisting a bare string: implementations build a
        :class:`ThoughtRecord` (deriving ``essence`` from the opening of
        ``text``) and delegate to ``create_thought``.  Unless told
        otherwise the thought is an ``ACTIVE`` ``OBSERVATION`` at priority
        ``P2`` with source ``"agent"``.

        The thought is created at the store's default cognitive cycle
        (cycle ``0``); callers that track cycles should build a
        :class:`ThoughtRecord` explicitly and use ``create_thought``.

        Args:
            text: The content to remember.  Becomes the thought's
                ``content``; the opening is also used as its ``essence``.
            thought_type: The thought's type.  Default ``OBSERVATION``.
            priority: The thought's priority.  Default ``P2``.
            lifecycle_status: The thought's lifecycle status.  Default
                ``ACTIVE``.
            source: Free-text label for where the thought came from.
                Default ``"agent"``.
            metadata: Optional structured attributes (e.g. ``speaker``,
                ``lang``, ``session_id``).  Defaults to an empty mapping.
            deduplicate: When ``True`` and a thought with byte-identical
                ``content`` already exists, its ``confirmation_count`` is
                incremented and the existing record is returned instead of
                inserting a duplicate (delegated to
                ``create_thought(deduplicate=True)``).  The stored row is
                not changed otherwise: the other arguments of the second
                call are ignored.

        Returns:
            The persisted thought record (or the existing record with a
            bumped ``confirmation_count`` when deduplication hits).

        """
        ...

    async def update_thought(
        self,
        thought_id: str,
        *,
        expected_revision: RevisionToken | None = None,
        **changes: object,
    ) -> ThoughtRecord:
        """Update a thought's fields in place.

        Only the fields named in ``changes`` are written, so a column another
        writer changed earlier is preserved. The write carries a ``revision``
        guard (``thought_id = ? AND revision = ?``) and the engine bumps
        ``revision`` on every guarded write to the row, so another guarded write
        that lands on this row between this call's own read and its write makes
        the guard match no row and rejects this update in full, shared column or
        not. That guard covers this one call's read-to-write window only. A
        read-modify-write that spans two calls is not atomic: two writers naming
        the *same* field one after the other leave the later value, and nothing
        reports it, unless the later writer passes ``expected_revision``
        (below).

        ``confirmation_count``, ``access_count``, ``last_accessed_at`` and
        ``action_outcome_score`` are engine-owned and are refused, whatever the
        value; record a confirmation with :meth:`confirm_thought` instead.

        A name in ``changes`` that is not a field of the stored record is
        refused with :class:`ValueError`, and nothing is written. The accepted
        names are the fields of the record's own type, so a store whose
        records carry extra fields accepts them.

        With ``expected_revision`` (a token from a versioned read of this
        thought) the update is also refused if the thought changed since that
        read. That check follows the argument checks (the engine-owned fields
        and the token's own validity) and comes before every validation that
        depends on the stored row.

        Args:
            thought_id: UUID of the thought to update.
            expected_revision: Keyword-only. A token from a versioned read of
                this thought. ``None`` (the default) leaves the call exactly as
                it was.
            **changes: Fields to update.

        Returns:
            The updated thought record.

        Raises:
            EngineOwnedFieldError: If ``changes`` names an engine-owned field.
                Raised before anything is read or written.
            InvalidRevisionTokenError: If ``expected_revision`` cannot belong to
                this call (malformed, unknown version, another entity type or
                another id). Raised before anything is read.
            ThoughtNotFoundError: If the thought does not exist when the call
                starts.
            ValueError: If ``changes`` names a field the stored record does
                not have. Nothing is written or journaled.
            StaleDataError: If the guarded write matches no row: another
                guarded write bumped the row's ``revision`` between this call's
                read and its write, or deleted the row. With
                ``expected_revision`` it is also raised, before any write is
                attempted, when the token's revision or restore epoch is not
                the current one. Nothing of this update is written when it is
                raised.

        """
        ...

    async def restore_thought(
        self,
        thought_id: str,
        *,
        current_cycle: int | None = None,
        expected_revision: RevisionToken | None = None,
    ) -> ThoughtRecord:
        """Restore an archived thought to ``ACTIVE``, clearing its archive stamp.

        Args:
            thought_id: UUID of the archived thought to restore.
            current_cycle: Optional cycle to stamp as the new ``updated_cycle``.
            expected_revision: Keyword-only. A token from a versioned read of
                this thought. The restore is refused if the thought changed
                since that read; the check comes before the ``ARCHIVED`` check.
                ``None`` (the default) leaves the call exactly as it was.

        Returns:
            The restored thought record (``lifecycle_status`` is ``ACTIVE``).

        Raises:
            InvalidRevisionTokenError: If ``expected_revision`` cannot belong to
                this call. Raised before anything is read.
            ThoughtNotFoundError: If the thought does not exist.
            InvalidTransitionError: If the thought is not currently ``ARCHIVED``.
            StaleDataError: If the guarded write matches no row (another
                guarded write bumped the row's ``revision``, or deleted it; see
                :meth:`update_thought`), or, with ``expected_revision``, the
                token's revision or restore epoch is not the current one.

        """
        ...

    async def supersede_thought(
        self,
        predecessor_id: str,
        successor: ThoughtRecord,
        *,
        at: str | None = None,
        expected_revision: RevisionToken | None = None,
    ) -> SupersessionResult:
        """Replace a thought with its successor at one instant, in one transaction.

        Closes the predecessor's valid time at ``at``, stores ``successor`` with
        its ``valid_from`` set to ``at``, and links the two with a ``SUPERSEDES``
        edge from the successor to the predecessor. The three writes, with
        their journal entries, succeed or fail together; the fact is never
        neither valid nor superseded between them.

        Args:
            predecessor_id: UUID of the thought to replace.
            successor: The new thought. It is always inserted as a new row;
                its ``valid_from`` must be unset or equal to ``at``.
            at: ISO-8601 instant of the replacement, read like every valid-time
                value (a value without an offset is UTC). ``None`` (the
                default) means now.
            expected_revision: Keyword-only. A token from a versioned read of
                the predecessor. The call is refused if it changed since that
                read. ``None`` (the default) leaves the call exactly as it was.

        Returns:
            The stored predecessor, the stored successor and the lineage edge.

        Raises:
            InvalidRevisionTokenError: If ``expected_revision`` cannot belong to
                this call. Raised before anything is read.
            ValueError: If ``at`` is not a valid ISO-8601 instant.
            ThoughtNotFoundError: If the predecessor does not exist.
            StaleDataError: If ``expected_revision`` is stale.
            SupersessionError: If the replacement is refused; see its reasons.
                Nothing is written when it is raised.

        """
        ...

    async def cleanup_expired(
        self,
        now: str | None = None,
        *,
        exclude_id: str | None = None,
    ) -> CleanupResult:
        """Remove or archive thoughts whose ``expires_at`` is in the past.

        Args:
            now: Optional ISO-8601 timestamp for deterministic testing.
            exclude_id: Optional thought ID to skip during cleanup.

        Returns:
            A ``CleanupResult`` with count and strategy applied.

        """
        ...

    async def delete_thought(
        self, thought_id: str, *, expected_revision: RevisionToken | None = None
    ) -> bool:
        """Delete a thought by its ID.

        Args:
            thought_id: UUID of the thought to delete.
            expected_revision: Keyword-only. A token from a versioned read of
                this thought. The delete is refused if the thought changed, or
                is gone, since that read. ``None`` (the default) leaves the
                call exactly as it was.

        Returns:
            True if the thought was deleted. False if it was not found (without
            ``expected_revision`` only), or if a trigger vetoed the delete
            (with ``expected_revision``, only while the thought is still at
            the token's revision and the restore epoch is unchanged).

        Raises:
            InvalidRevisionTokenError: If ``expected_revision`` cannot belong to
                this call. Raised before anything is read.
            StaleDataError: With ``expected_revision``, if the thought is absent
                or its revision or restore epoch is not the token's. Nothing is
                deleted when it is raised.

        """
        ...

    async def record_access(self, thought_id: str) -> None:
        """Record an explicit access to a thought.

        Increments ``access_count`` by 1 and sets ``last_accessed_at``
        to the current UTC time.  This is an **explicit** operation —
        ``get_thought()`` and ``list_thoughts()`` do NOT auto-increment.
        The consumer decides when an access is semantically meaningful.

        Args:
            thought_id: UUID of the thought to mark as accessed.

        Raises:
            ThoughtNotFoundError: If the thought does not exist.

        """
        ...

    async def confirm_thought(self, thought_id: str) -> ThoughtRecord:
        """Record one confirmation of a thought.

        Increments ``confirmation_count`` by 1, exactly what a deduplication
        hit records, and returns the stored record. It does not bump
        ``revision`` and does not write ``updated_at``. One call records one
        confirmation.

        Args:
            thought_id: UUID of the thought to confirm.

        Returns:
            The stored thought record, with the incremented
            ``confirmation_count``.

        Raises:
            ThoughtNotFoundError: If the thought does not exist.

        """
        ...

    async def create_edge(self, edge: EdgeRecord) -> EdgeRecord:
        """Persist a new edge record.

        Args:
            edge: The edge record to create.

        Returns:
            The persisted edge record.

        Raises:
            ValueError: If ``from_thought_id`` and ``to_thought_id`` are the same
                thought. A self-edge is refused before anything is written.

        """
        ...

    async def update_edge(
        self,
        edge_id: str,
        *,
        expected_revision: RevisionToken | None = None,
        **changes: object,
    ) -> EdgeRecord:
        """Update an edge by its ID.

        ``confirmation_count``, ``access_count``, ``last_accessed_at`` and
        ``action_outcome_score`` are engine-owned and are refused, whatever the
        value.

        A name in ``changes`` that is not a field of the stored edge is refused
        with :class:`ValueError`, and nothing is written.

        With ``expected_revision`` (a token from a versioned read of this edge)
        the update is also refused if the edge changed since that read, an
        update that changes nothing included. That check follows the argument
        checks (the engine-owned fields and the token's own validity) and comes
        before every validation that depends on the stored row.

        Args:
            edge_id: UUID of the edge to update.
            expected_revision: Keyword-only. A token from a versioned read of
                this edge. ``None`` (the default) leaves the call exactly as it
                was.
            **changes: Fields to update.

        Returns:
            The updated edge record.

        Raises:
            EngineOwnedFieldError: If ``changes`` names an engine-owned field.
                Raised before anything is read or written.
            InvalidRevisionTokenError: If ``expected_revision`` cannot belong to
                this call (malformed, unknown version, another entity type or
                another id). Raised before anything is read.
            EdgeNotFoundError: If the edge does not exist (also a
                ``ValueError``).
            ValueError: If ``changes`` names a field the stored edge does not
                have, or if a change of ``from_thought_id`` or ``to_thought_id``
                would leave both endpoints on the same thought.
            StaleDataError: With ``expected_revision``, if the token's revision
                or restore epoch is not the current one, or the guarded write
                matches no row. Nothing of this update is written when it is
                raised.

        """
        ...

    async def delete_edge(
        self, edge_id: str, *, expected_revision: RevisionToken | None = None
    ) -> bool:
        """Delete an edge by its ID.

        Args:
            edge_id: UUID of the edge to delete.
            expected_revision: Keyword-only. A token from a versioned read of
                this edge. The delete is refused if the edge changed, or is
                gone, since that read. ``None`` (the default) leaves the call
                exactly as it was.

        Returns:
            True if the edge was deleted. False if it was not found (without
            ``expected_revision`` only), or if a trigger vetoed the delete
            (with ``expected_revision``, only while the edge is still at the
            token's revision and the restore epoch is unchanged).

        Raises:
            InvalidRevisionTokenError: If ``expected_revision`` cannot belong to
                this call. Raised before anything is read.
            StaleDataError: With ``expected_revision``, if the edge is absent
                or its revision or restore epoch is not the token's. Nothing is
                deleted when it is raised.

        """
        ...

    async def store_embedding(
        self,
        thought_id: str,
        vector: list[float],
        *,
        model_name: str = "all-MiniLM-L12-v2",
        embedding_id: str | None = None,
    ) -> EmbeddingRecord:
        """Store an embedding vector for a thought.

        Args:
            thought_id: UUID of the thought that owns this embedding.
            vector: The embedding vector.
            model_name: Name of the embedding model.
            embedding_id: Optional explicit ID; generated if omitted.

        Returns:
            The persisted EmbeddingRecord.

        """
        ...

    async def create_action(self, action: ActionRecord) -> ActionRecord:
        """Persist a new action record.

        Args:
            action: The action record to create.

        Returns:
            The persisted action record.

        """
        ...

    async def update_action(
        self,
        action_id: str,
        *,
        status: ActionStatus | None = None,
        verification_status: VerificationStatus | None = None,
        expected_revision: RevisionToken | None = None,
    ) -> ActionRecord:
        """Advance a stored action's status and/or verification status.

        With ``expected_revision`` (a token from a versioned read of this
        action) the update is also refused if the action changed since that
        read. That check comes before the no-op short-circuit, so a stale token
        is refused even for an update that changes nothing.

        Args:
            action_id: UUID of the action to update.
            status: New status, or ``None`` to leave the status unchanged.
            verification_status: New verification status, or ``None`` to
                leave it unchanged.
            expected_revision: Keyword-only. A token from a versioned read of
                this action. ``None`` (the default) leaves the call exactly as
                it was.

        Returns:
            The updated (or, for a no-op, the unchanged) action record.

        Raises:
            InvalidRevisionTokenError: If ``expected_revision`` cannot belong to
                this call. Raised before anything is read.
            ActionNotFoundError: If the action does not exist.
            InvalidTransitionError: If a real ``status`` change is illegal.
            StaleDataError: With ``expected_revision``, if the token's revision
                or restore epoch is not the current one, or the guarded write
                matches no row. Nothing of this update is written when it is
                raised.

        """
        ...

    async def derive_existing(self, thought_id: str) -> DeriveResult:
        """Run the registered derived-records producer over a stored thought.

        The explicit backfill counterpart of the automatic on-store derived-
        records trigger: for an already-stored source thought, invoke the
        configured producer capability and persist every returned child through
        the **same** core-owned per-child lifecycle the on-store path uses
        (content-addressed identity, per-child commit, auto-embed, conflict-as-
        reuse, and the single ``DERIVED_FROM`` provenance edge). It exists so a
        base built *before* a producer was installed can be enriched
        retroactively, and because backfilled children share the on-store path's
        exact identity they **converge** with it (deduped, idempotent).

        Gating: this runs whenever a producer capability is present, honouring
        ``DeriveGates.on_error`` and ``max_derived_per_source``, but
        **independently of** ``DeriveGates.enabled`` (the master switch that
        governs only the automatic on-store trigger) — so an existing base can
        be backfilled without committing to automatic derivation on every future
        write. When no producer capability is registered it is a clean no-op.

        Idempotent by construction: because derived-child identity is content-
        addressed and insertion is conflict-as-reuse, re-running it converges
        (already-present children are reused, missing ones filled). A source that
        is itself a derived record is never re-derived (a clean, empty result).

        Stability: additive public method under the ``X.Y.x`` guarantee — it is a
        write entry point, so it belongs to the writable core, never a read-only
        view.

        Args:
            thought_id: The already-stored source thought to derive from.

        Returns:
            A :class:`~engrava.domain.protocols.derived_records.DeriveResult`
            tallying children created / reused / skipped for this run.

        Raises:
            SourceThoughtNotFoundError: If ``thought_id`` does not exist.
            DerivedRecordError: If the producer's return violates the seam's
                deterministic contract (over cap, or an identity collision) and
                ``DeriveGates.on_error="raise"``.

        """
        ...
