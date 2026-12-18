"""Core domain exceptions for engrava.

Typed exception hierarchy for thought-graph operations. Every exception
carries structured context for logging and debugging.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable

#: Why ``supersede_thought`` refused a call; see :class:`SupersessionError`.
SupersessionReason = Literal[
    "predecessor_superseded",
    "predecessor_closed",
    "instant_before_start",
    "successor_valid_from_mismatch",
    "successor_interval_inverted",
    "successor_exists",
    "self_supersession",
]

_ErrorT = TypeVar("_ErrorT", bound="EngravaError")


def _restore(cls: type[_ErrorT], args: tuple[object, ...]) -> _ErrorT:
    """Rebuild an engrava error for pickle and copy without running its constructor.

    The constructors take structured arguments and format the message from
    them, so calling one with the formatted ``args`` would fail or format the
    message twice. This allocates the instance, gives it ``args`` and leaves
    the attributes to the state that pickle or copy applies afterwards.

    Args:
        cls: The exact class of the error being rebuilt.
        args: The ``args`` of the error being rebuilt.

    Returns:
        An instance of ``cls`` with ``args`` set and no other state yet.

    """
    instance = cls.__new__(cls)
    BaseException.__init__(instance, *args)
    return instance


class EngravaError(Exception):
    """Base exception for all engrava domain errors.

    Every subclass survives ``pickle``, ``copy.copy`` and ``copy.deepcopy``
    with the same type, ``args`` and attributes, so an error raised in a
    worker process reaches its parent unchanged. The cause, the context and
    the traceback do not cross, as for any Python exception.

    Args:
        message: Human-readable error description.

    """

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)

    def __reduce__(
        self,
    ) -> tuple[
        Callable[[type[EngravaError], tuple[object, ...]], EngravaError],
        tuple[type[EngravaError], tuple[object, ...]],
        dict[str, Any],
    ]:
        """Rebuild any subclass from its class, ``args`` and attributes.

        The restore never calls the subclass constructor, so a subclass needs
        no reduction of its own while its state lives in ``__dict__`` and its
        instances are allocated by ``cls.__new__(cls)``. A subclass with
        ``__slots__``, a ``__new__`` that requires arguments, or an
        ``ExceptionGroup`` base needs its own reduction.

        Returns:
            The restore function, its arguments, and the attribute dictionary
            that pickle and copy apply to the restored instance.

        """
        return (_restore, (type(self), self.args), self.__dict__)


class InvalidTransitionError(EngravaError):
    """Raised when an invalid state transition is attempted.

    Args:
        entity_type: Name of the entity type (e.g., 'LifecycleStatus').
        current_state: The current state value.
        target_state: The attempted target state value.

    """

    def __init__(self, entity_type: str, current_state: str, target_state: str) -> None:
        self.entity_type = entity_type
        self.current_state = current_state
        self.target_state = target_state
        super().__init__(f"Invalid {entity_type} transition: {current_state} -> {target_state}")


class ThoughtNotFoundError(EngravaError):
    """Raised when a thought record is not found.

    Args:
        thought_id: The ID that was not found.

    """

    def __init__(self, thought_id: str) -> None:
        self.thought_id = thought_id
        super().__init__(f"Thought not found: {thought_id}")


class ActionNotFoundError(EngravaError):
    """Raised when an action record is not found.

    Args:
        action_id: The ID that was not found.

    """

    def __init__(self, action_id: str) -> None:
        self.action_id = action_id
        super().__init__(f"Action not found: {action_id}")


class EdgeNotFoundError(EngravaError, ValueError):
    """Raised when an edge record is not found.

    ``update_edge`` and ``invalidate_edge`` raise it for an id that names no
    edge. It is also a :class:`ValueError`, so a handler for the bare
    ``ValueError("Edge not found: ...")`` keeps catching it. ``delete_edge`` does
    not raise it: a delete of an absent id returns ``False``, or raises
    :class:`StaleDataError` when it holds a token.

    Args:
        edge_id: The ID that was not found.

    """

    def __init__(self, edge_id: str) -> None:
        self.edge_id = edge_id
        super().__init__(f"Edge not found: {edge_id}")


class StaleDataError(EngravaError):
    """Raised when a guarded write matches no row, or a held token is stale.

    Without a caller token, two situations produce a guarded write that
    matches no row, and this error does not tell them apart: another guarded
    write landed on this row (bumping its ``revision``) between this
    operation's read and its write, or the row was deleted in that window.
    Either way nothing of the operation was applied.

    The engine bumps ``revision`` by one on *every* guarded write to a row,
    automatically, while it stays within the signed 64-bit range. So, for a call without a
    token, this error means
    what its name says: the row really did move since this call read it (or it
    is gone). It is still broader than "the row changed" in one direction: a
    delete raises it too, since there is no longer a row to distinguish
    "moved" from "gone" against. Recover by re-reading the record (which may
    now be gone) and recomputing the change.

    A write given an ``expected_revision`` token has a second, earlier cause.
    Right after reading the row, before any write is attempted, the engine
    compares the token with the row: if the token's ``revision`` is not the
    row's, or the token's restore epoch is not the database's (``engrava
    restore`` completed since the token was issued), the write is refused with this
    error even though the row may be unchanged, as when only the epoch moved.
    That check follows the argument checks (an engine-owned field, a token
    that cannot belong to the call) and comes before every validation that
    depends on the stored row, so a stale token is reported even for a write
    the stored row would have refused. A token that is malformed, or belongs
    to another entity, raises :class:`InvalidRevisionTokenError` instead.

    A conditional delete (``delete_thought`` or ``delete_edge`` given an
    ``expected_revision``) raises it when the row is gone, its ``revision``
    moved, or the restore epoch moved since the token was issued: with a token
    an absent row is stale, not ``False``. Nothing is deleted when it is raised.
    A trigger that vetoes such a delete is not stale only while the row is still
    at the token's revision and the restore epoch is unchanged: then nothing
    moved and the delete returns ``False`` as an unconditional one does. A veto
    after which either has changed is stale.

    Args:
        entity_type: Type of entity (e.g., 'ThoughtRecord').
        entity_id: Identifier of the entity.
        expected_version: The ``revision`` the caller's guarded write expected;
            with a token, the revision the token names.

    """

    def __init__(self, entity_type: str, entity_id: str, expected_version: int) -> None:
        self.entity_type = entity_type
        self.entity_id = entity_id
        self.expected_version = expected_version
        super().__init__(
            f"Stale data: {entity_type} {entity_id} was modified since version {expected_version}"
        )


class InvalidRevisionTokenError(EngravaError):
    """Raised when an ``expected_revision`` token cannot belong to the call.

    The token a write is given must be one the engine issued, for the entity
    the write targets. This error means it is not: the string is malformed or
    carries a version prefix this engine does not know, or it was issued for a
    different entity type or a different id than the call's target. In
    ``upsert_by_hash`` the id is compared with the row the content hash
    matched, so it can only be checked once the probe has found that row.

    It is a mistake in the call's arguments, not a sign that the data moved:
    a token that is well formed but out of date raises
    :class:`StaleDataError` instead. Recover by passing a token read from the
    same entity, unchanged.

    Args:
        reason: Why the token cannot be used. Never contains the token itself.

    """

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"Invalid revision token: {reason}")


class EngineOwnedFieldError(EngravaError):
    """Raised when an update names a field the engine owns.

    ``update_thought`` and ``update_edge`` refuse ``confirmation_count``,
    ``access_count``, ``last_accessed_at`` and ``action_outcome_score``. The
    engine maintains those columns itself: confirmations are recorded by
    ``confirm_thought`` (or by a deduplication hit), accesses by
    ``record_access`` and retrieval, and ``action_outcome_score`` is derived
    from the thought's actions. The refusal is about the call's arguments, so
    it is raised before anything is read or written, whatever the value
    (even one equal to the stored value), and nothing of the call is applied.

    Recover by dropping the named fields from the call. To record a
    confirmation, call ``confirm_thought`` instead of passing
    ``confirmation_count``.

    Args:
        entity_type: Type of entity the update targeted (``'ThoughtRecord'``
            or ``'EdgeRecord'``).
        fields: The engine-owned field names the call passed. Stored as a
            sorted tuple.

    """

    def __init__(self, entity_type: str, fields: tuple[str, ...]) -> None:
        self.entity_type = entity_type
        self.fields = tuple(sorted(fields))
        message = f"{entity_type} fields owned by the engine cannot be updated: " + ", ".join(
            self.fields
        )
        if entity_type == "ThoughtRecord" and "confirmation_count" in self.fields:
            message += "; use confirm_thought() to record a confirmation"
        super().__init__(message)


class SupersessionError(EngravaError, ValueError):
    """Raised when ``supersede_thought`` refuses a call before it writes anything.

    The call replaces a predecessor thought with a successor at one instant.
    It is refused, with nothing written, in one of seven cases, told apart by
    ``reason``:

    * ``"self_supersession"``: the successor has the predecessor's id.
    * ``"predecessor_superseded"``: a ``SUPERSEDES`` edge already points at the
      predecessor, whatever its instant. A thought has at most one successor
      through this verb, so a chain cannot branch.
    * ``"predecessor_closed"``: the predecessor's ``valid_until`` is set and is
      at or before the instant. A ``valid_until`` after the instant (a planned
      end, or one set by ``invalidate_thought``) is not a refusal: the
      supersession moves it back to the instant.
    * ``"instant_before_start"``: the instant is before the predecessor's
      ``valid_from``.
    * ``"successor_valid_from_mismatch"``: the successor carries a
      ``valid_from`` that is not the instant.
    * ``"successor_interval_inverted"``: the successor's ``valid_until`` is
      before the instant.
    * ``"successor_exists"``: a thought with the successor's id already exists.
      A supersession always inserts a new row and never deduplicates.

    The successor checks are made on the record as the store's pre-insert seam
    returned it. A missing predecessor raises :class:`ThoughtNotFoundError` and
    a stale token raises :class:`StaleDataError`, as for ``invalidate_thought``.
    It is also a :class:`ValueError`, like the other refusals of an argument
    the caller can correct.

    Args:
        reason: Which refusal this is.
        predecessor_id: The id of the thought to supersede.
        successor_id: The id of the successor record, as the call checked it.
        message: Human-readable description.

    """

    def __init__(
        self,
        reason: SupersessionReason,
        predecessor_id: str,
        successor_id: str,
        message: str,
    ) -> None:
        self.reason: SupersessionReason = reason
        self.predecessor_id = predecessor_id
        self.successor_id = successor_id
        super().__init__(message)


class ReadOnlyViolationError(EngravaError):
    """Raised when a write operation is attempted on a read-only store.

    Used by ``ReadOnlyEngrava`` to enforce read-only access in
    read-only contexts that must not mutate the thought graph.

    Args:
        operation: Name of the blocked write operation.

    """

    def __init__(self, operation: str) -> None:
        self.operation = operation
        super().__init__(f"Write operation blocked on read-only store: {operation}")


class ReadOnlyOpenError(EngravaError):
    """Raised when a database cannot be opened read-only.

    Raised by :func:`engrava.open_read_only` for the two cases a read-only open
    refuses on purpose instead of working around:

    * the database file does not exist (a read-only open never creates one);
    * the database is in WAL mode, its directory is not writable by this
      process, and no other connection holds it open, so SQLite cannot create
      the shared-memory file (``-shm``) a WAL reader needs. The open never
      falls back to ``immutable=1``, which takes no locks and would read
      inconsistently once a writer appears.

    The message names the cause and, for the second case, the ways out. The
    original ``sqlite3`` error is chained as ``__cause__``.

    Args:
        message: Human-readable description of the cause.

    """


class EmbeddingProviderContractError(EngravaError):
    """Raised when a configured embedding provider breaks the provider protocol.

    Two breaches share this type: a provider that omits a required protocol
    member (described first), and a provider whose batch call returns a number
    of vectors different from the number of texts it was given (described
    last).

    :class:`~engrava.domain.protocols.embedding_provider.EmbeddingProviderProtocol`
    has required ``dimension`` and ``model_name`` as public members since the
    first public release, but
    the protocol is structural: a provider that keeps the value privately (say
    ``self._dimension``) and exposes no public property is accepted at
    construction and only fails when the core reads it. Without this error that
    failure surfaces as a bare :class:`AttributeError` raised from library
    internals mid-search. Python's own message does name the class and the
    attribute, but it is not a type a caller can catch by meaning, it carries no
    structured fields, and it says nothing about the attribute being a required
    protocol member or about what to do next. This error supplies all three.

    This means the member is **absent**. A provider that declares ``dimension``
    and whose own property raises is not this error: that exception propagates
    unchanged, because it is a failure inside the provider rather than a protocol
    violation, and it may not be permanent. This one is: repeating the call
    cannot repair it. Add the public property.

    The originating ``AttributeError`` is chained as ``__cause__`` so the
    traceback still shows where the read happened.

    A batch call (``embed_batch``, or ``embed_document_batch`` for a
    role-aware provider) must return exactly one vector per input text, in
    order. When ``bulk_store`` gets a different count, it raises this error
    with *expected_count* and *returned_count* set, before any vector is paired
    with a row. Like an absent member, it is a fault in the provider, not a
    transient failure. ``bulk_store`` routes it like any other provider
    failure: it propagates as is, or arrives wrapped in
    :class:`EmbeddingGenerationError` under ``require_embedding=True``.

    Args:
        provider_class: Name of the offending provider's class.
        member: The protocol member involved: the one the provider does not
            expose, or the batch method that returned the wrong count.
        expected_count: The number of texts the batch call was given, or
            ``None`` for an absent member.
        returned_count: The number of vectors the batch call returned, or
            ``None`` for an absent member.

    Examples:
        >>> raise EmbeddingProviderContractError(
        ...     provider_class="MyProvider", member="dimension"
        ... )
        Traceback (most recent call last):
            ...
        engrava.domain.exceptions.EmbeddingProviderContractError: \
embedding provider 'MyProvider' does not expose the required \
EmbeddingProviderProtocol member 'dimension'. Add a public 'dimension' property \
to 'MyProvider' — a private attribute such as '_dimension' does not satisfy the \
protocol.

    """

    def __init__(
        self,
        *,
        provider_class: str,
        member: str,
        expected_count: int | None = None,
        returned_count: int | None = None,
    ) -> None:
        self.provider_class = provider_class
        self.member = member
        self.expected_count = expected_count
        self.returned_count = returned_count
        if expected_count is not None and returned_count is not None:
            super().__init__(
                f"embedding provider {provider_class!r} returned {returned_count} vectors "
                f"from {member!r} for {expected_count} texts. A batch call must return "
                "exactly one vector per input text, in order."
            )
            return
        super().__init__(
            f"embedding provider {provider_class!r} does not expose the required "
            f"EmbeddingProviderProtocol member {member!r}. Add a public {member!r} "
            f"property to {provider_class!r} — a private attribute such as "
            f"'_{member}' does not satisfy the protocol."
        )


class EmbeddingDimensionUnknownError(EngravaError, RuntimeError):
    """Raised by a provider's ``dimension`` while it does not know its dimension yet.

    The built-in Ollama, OpenAI-compatible and Hugging Face providers learn their
    dimension from the first embedding they produce when they are built without a
    ``dimension`` argument, which is always the case for a provider created from
    a configuration file. Until then reading ``dimension`` raises this error. It
    is a signal, not a fault: the provider declares nothing yet, so the store has
    no dimension to compare a configured sqlite-vec dimension or a vector with.
    Opening a store and writing a vector both treat it as "no dimension declared"
    and move on; a vector search still raises it, because a query vector cannot
    be checked without one.

    A custom provider whose ``dimension`` is not known before its first embedding
    should raise this error from the property while that is so. Any other
    exception raised by ``dimension`` is a failure of the provider and propagates.

    It derives from :class:`RuntimeError` as well, so a handler for a bare
    ``RuntimeError`` catches it.

    Args:
        message: Human-readable description of the cause.

    Examples:
        >>> raise EmbeddingDimensionUnknownError(
        ...     "Dimension not yet known. Either set dimension in the constructor "
        ...     "or call embed() first."
        ... )
        Traceback (most recent call last):
            ...
        engrava.domain.exceptions.EmbeddingDimensionUnknownError: \
Dimension not yet known. Either set dimension in the constructor or call embed() first.

    """


class EmbeddingModelMismatchError(EngravaError):
    """Raised when the configured embedding model differs from the stored one.

    Once a database has embeddings for a specific model, opening it with
    a different model would produce incompatible vectors. This error
    enforces model immutability at the database level. There is no in-place
    migration: use the matching provider, or move the data by taking a
    snapshot and restoring it with ``engrava restore --clear --re-embed``
    into a database configured with the new provider.

    Args:
        stored_model: Model name recorded in ``_metadata``.
        configured_model: Model name from the current provider.
        stored_dimension: Dimension recorded in ``_metadata``.
        configured_dimension: Dimension from the current provider, or ``None``
            when the provider does not know it yet (a check that runs before
            the provider's first embedding cannot ask it).

    """

    def __init__(
        self,
        stored_model: str,
        configured_model: str,
        stored_dimension: int,
        configured_dimension: int | None,
    ) -> None:
        self.stored_model = stored_model
        self.configured_model = configured_model
        self.stored_dimension = stored_dimension
        self.configured_dimension = configured_dimension
        provider_dimension = (
            "" if configured_dimension is None else f" (dim={configured_dimension})"
        )
        super().__init__(
            f"Embedding model mismatch: database has '{stored_model}' "
            f"(dim={stored_dimension}), but provider offers '{configured_model}'"
            f"{provider_dimension}. Use the matching provider, or move the data: "
            "snapshot it, then restore with --clear --re-embed into a database "
            "configured with the new provider."
        )


class VectorDimensionMismatchError(EngravaError):
    """Raised when a vector's length differs from the store's dimension.

    :meth:`SqliteEngravaCore.search_similar` computes cosine similarity between
    the query vector and every stored embedding, an operation that is only
    defined when the two share a dimension. A query vector of the wrong length
    is a structural caller-contract violation — not a benign query that happens
    to match nothing — so it is rejected loudly with this typed error instead of
    silently returning an empty result (which would hide the mistake and let a
    caller believe the corpus simply had no neighbours). The check is dimension
    only: it fires regardless of the vector's magnitude, so a wrong-length
    all-zero vector is still a dimension error rather than a degenerate-vector
    degradation.

    :meth:`SqliteEngravaCore.store_embedding` raises the same error, with
    *thought_id* set, for a vector it is asked to store whose length differs
    from the dimension the store declares; nothing is written in that case.

    Args:
        expected: The embedding dimension the store expects (from its configured
            vector backend, embedding provider, or stored embeddings).
        actual: The length of the offending vector.
        thought_id: The thought a refused vector was to be stored for, or
            ``None`` for a query vector.

    Examples:
        >>> raise VectorDimensionMismatchError(expected=384, actual=383)
        Traceback (most recent call last):
            ...
        engrava.domain.exceptions.VectorDimensionMismatchError: \
query vector dimension mismatch: store expects 384, got 383
        >>> raise VectorDimensionMismatchError(expected=384, actual=383, thought_id="t-1")
        Traceback (most recent call last):
            ...
        engrava.domain.exceptions.VectorDimensionMismatchError: \
vector dimension mismatch for thought 't-1': store expects 384, got 383

    """

    def __init__(self, *, expected: int, actual: int, thought_id: str | None = None) -> None:
        self.expected = expected
        self.actual = actual
        self.thought_id = thought_id
        if thought_id is None:
            message = f"query vector dimension mismatch: store expects {expected}, got {actual}"
        else:
            message = (
                f"vector dimension mismatch for thought {thought_id!r}: "
                f"store expects {expected}, got {actual}"
            )
        super().__init__(message)


class EmbeddingQueryPrefixMismatchError(EngravaError):
    """Raised when the active query prefix diverges from the corpus pairing.

    For an asymmetric embedding model, a query is encoded with a
    ``query_prefix`` (e.g. ``"query: "``) that must pair with the
    ``document_prefix`` (e.g. ``"passage: "``) the stored corpus was
    embedded with. Changing only the query prefix does not alter any stored
    vector, so it does not require re-embedding — but querying with a prefix
    that no longer matches the corpus silently degrades ranking. This error
    surfaces that divergence loudly at search time. The fix is to restore the
    query prefix the corpus was built to pair with, or to deliberately
    re-embed the corpus with a new document prefix.

    Args:
        stored_query_prefix: Query prefix the corpus was built to pair with.
        configured_query_prefix: Query prefix the current provider offers.

    """

    def __init__(
        self,
        stored_query_prefix: str,
        configured_query_prefix: str,
    ) -> None:
        self.stored_query_prefix = stored_query_prefix
        self.configured_query_prefix = configured_query_prefix
        super().__init__(
            f"Embedding query prefix mismatch: corpus was built to pair with "
            f"query prefix {stored_query_prefix!r}, but the provider offers "
            f"{configured_query_prefix!r}. Restore the matching query prefix, "
            f"or deliberately re-embed the corpus with a new document prefix."
        )


class EmbeddingGenerationError(EngravaError):
    """Raised when auto-embedding a thought fails under strict mode.

    What is certain regardless of call path: the embedding was not
    produced, for the reason carried in the message. What happens to the
    *thought row* itself is two independent questions.

    **Is the row durable yet?** If this call does not own the outermost
    transaction — nested inside the caller's own
    ``suspend_auto_commit()`` window — nothing is durable yet, on any
    path: the outermost window's exit decides — caught and that window
    exits cleanly, the rows commit; uncaught, they roll back. This holds
    for every path, single-item and batch alike.

    If this call does own the outermost transaction, the path decides:

    * ``create_thought`` and ``update_thought`` have already committed by
      the time this can be raised, so the failure cannot undo them.
    * A **standalone** ``bulk_store`` has not: its inserts and the single
      trailing embed call share one transaction, so this failure rolls
      the whole batch back regardless — every row in it, not just this
      one — and none of them persist.

    **What is left behind?** Determined by the path, and only meaningful
    for whatever actually committed: ``create_thought`` leaves no
    embedding row at all. ``update_thought`` (only reached here when
    ``essence``/``content`` changed) leaves any embedding the row already
    had in place — if the update committed, that embedding is now stale
    against the new content, and the row is still findable by vector
    search against that outdated vector; if the row had no embedding
    before, it still has none, and remains unfindable by vector search.
    If the update instead rolled back — only possible when this call is
    nested inside a caller's own window and the caller lets the failure
    escape it — the durable state reverts to whatever existed when that
    *outermost* window opened, not merely to what this call itself started
    from: an earlier write to the same thought inside the same window is
    undone right along with it. If the thought was created inside that
    same window, it no longer exists at all afterward — there is nothing
    to be "left behind". If it already existed before the window opened,
    it reverts to that pre-window state, and the retained embedding
    matches it only if it already did: an earlier update on the same
    thought, before this window ever opened, whose own re-embed failed can
    already have left that pre-window state stale, and this rollback
    neither detects nor repairs that. A standalone ``bulk_store``'s
    rollback leaves nothing behind at all.

    See ``docs/api-reference.md``'s ``bulk_store`` and
    ``EmbeddingGenerationError`` entries for the fuller treatment. By
    default the store logs a ``WARNING`` naming the thought and re-raises
    the provider's own exception. When the operator opts in via
    ``embeddings.require_embedding = true`` (or ``require_embedding=True``
    on the store), that failure is instead normalised into this typed
    error — an explicit fail-fast signal whose durability outcome depends
    on transaction ownership and, when owned, on call path, per above.

    Args:
        thought_id: UUID of the thought whose embedding failed.
        message: Human-readable description of the underlying failure,
            typically derived from the provider's own exception.

    """

    def __init__(self, thought_id: str, message: str) -> None:
        self.thought_id = thought_id
        super().__init__(
            f"Failed to auto-embed thought {thought_id}: {message}. The "
            f"embedding was not produced. Whether the thought row itself "
            f"survives depends on the call that raised this and its "
            f"surrounding transaction — see this exception's docstring for "
            f"the specific outcomes."
        )


class ReferentialIntegrityError(EngravaError):
    """Raised when a write would create or leave an orphan reference.

    The store enforces ON DELETE CASCADE between thought and its child
    tables (edge, embedding, action) at the SQLite level (core-12+).
    Inserts that name a non-existent parent thought are surfaced as
    this domain exception so callers do not have to interpret the
    raw ``sqlite3.IntegrityError`` text.

    Args:
        entity_type: Child entity that violated the FK (e.g., ``"edge"``).
        column: Column carrying the dangling reference (e.g.,
            ``"from_thought_id"``).
        referenced_id: Identifier value that was supposed to resolve
            to a parent thought but did not.

    Examples:
        >>> raise ReferentialIntegrityError("edge", "from_thought_id", "ghost")
        Traceback (most recent call last):
            ...
        engrava.domain.exceptions.ReferentialIntegrityError: \
referential integrity violation: edge.from_thought_id='ghost' \
does not reference an existing thought

    """

    def __init__(self, entity_type: str, column: str, referenced_id: str) -> None:
        self.entity_type = entity_type
        self.column = column
        self.referenced_id = referenced_id
        super().__init__(
            f"referential integrity violation: {entity_type}.{column}="
            f"{referenced_id!r} does not reference an existing thought",
        )


class DuplicateEdgeError(EngravaError):
    """Raised when a directed, typed edge relationship already exists.

    Edge identity is constrained by ``(from_thought_id, to_thought_id,
    edge_type)`` independently of the caller-supplied ``edge_id``. This typed
    boundary lets callers handle idempotent graph writes without depending on
    SQLite error text.

    Args:
        from_thought_id: Source endpoint of the duplicate relationship.
        to_thought_id: Target endpoint of the duplicate relationship.
        edge_type: Edge type value participating in the uniqueness key.

    """

    def __init__(self, from_thought_id: str, to_thought_id: str, edge_type: str) -> None:
        self.from_thought_id = from_thought_id
        self.to_thought_id = to_thought_id
        self.edge_type = edge_type
        super().__init__(
            "edge relationship already exists: "
            f"{from_thought_id!r} -[{edge_type}]-> {to_thought_id!r}",
        )


class InvalidFilterError(EngravaError):
    """Raised when a metadata/visibility filter, or a search's filter argument, is invalid.

    Covers value-domain violations (a non-finite float, an out-of-range
    integer, a scalar of an unsupported type), an empty
    :class:`~engrava.domain.models.filters.VisibilityQueryFilter`, an
    unsupported operator, and a predicate count beyond the documented
    maximum. Those are raised when the filter is built. ``search_hybrid`` also
    raises it at call time, before any query runs, for a ``collapse_max_per_unit``
    below ``1``.

    Args:
        message: Human-readable description of why the filter is invalid.

    """


class InvalidFilterPathError(EngravaError):
    r"""Raised when a filter path does not match the allowed grammar.

    A predicate path must be a JSONPath of the restricted shape
    ``$``, ``$.key`` or ``$[0]`` (dot-identifiers and bracketed array
    indices only), validated against
    ``^\$(\.[A-Za-z0-9_]+|\[[0-9]+\])*$``. Anything else (a bare key
    with no ``$`` root, a wildcard, a quoted segment, an injection
    attempt) is rejected at filter construction.

    Args:
        path: The offending path string.

    """

    def __init__(self, path: str) -> None:
        self.path = path
        super().__init__(
            f"invalid filter path {path!r}: paths must match "
            r"^\$(\.[A-Za-z0-9_]+|\[[0-9]+\])*$ "
            "(e.g. '$', '$.session_id', '$.tags[0]')",
        )


class JournalIntegrityError(EngravaError):
    """Raised when an on-open journal integrity check finds a broken chain.

    Surfaced only when ``journal.verify_on_open`` is enabled: opening a
    store via :meth:`SqliteEngravaCore.from_config` re-walks the persisted
    hash chain after the schema is ensured, and raises this error instead
    of returning a store when the chain does not verify. Carries the same
    diagnostics as :class:`~engrava.domain.models.journal.JournalIntegrityResult`
    so callers can report exactly where the chain first broke.

    Args:
        first_invalid_sequence: Sequence number of the first broken entry,
            or ``None`` when the break is not attributable to a single row.
        error_message: Human-readable description of the first inconsistency.

    Examples:
        >>> raise JournalIntegrityError(3, "Hash mismatch at sequence 3")
        Traceback (most recent call last):
            ...
        engrava.domain.exceptions.JournalIntegrityError: \
journal integrity check failed at sequence 3: Hash mismatch at sequence 3

    """

    def __init__(
        self,
        first_invalid_sequence: int | None,
        error_message: str | None,
    ) -> None:
        self.first_invalid_sequence = first_invalid_sequence
        self.error_message = error_message
        location = (
            f"at sequence {first_invalid_sequence}"
            if first_invalid_sequence is not None
            else "(sequence unknown)"
        )
        detail = error_message or "chain verification failed"
        super().__init__(f"journal integrity check failed {location}: {detail}")


class ExtensionMigrationError(EngravaError):
    """Raised when an extension schema migration fails.

    Covers SQL execution failures, extension downgrade detection, and
    path-resolution errors.

    Args:
        extension_name: Name of the extension (from ``ExtensionManifest.name``).
        message: Human-readable description of the failure.
        migration_file: Basename of the migration file that triggered the error,
            or ``None`` when the error is not file-specific.

    Examples:
        >>> raise ExtensionMigrationError("my-plugin", "table already exists")
        Traceback (most recent call last):
            ...
        engrava.domain.exceptions.ExtensionMigrationError: \
[extension='my-plugin'] table already exists

    """

    def __init__(
        self,
        extension_name: str,
        message: str,
        migration_file: str | None = None,
    ) -> None:
        self.extension_name = extension_name
        self.migration_file = migration_file
        prefix = f"[extension={extension_name!r}"
        if migration_file:
            prefix += f", file={migration_file!r}"
        prefix += "]"
        super().__init__(f"{prefix} {message}")


class CoreMigrationError(EngravaError):
    """Raised when a core schema migration step fails its postcondition.

    A migration step that returns without leaving its target schema structure
    (a column, table, index, or foreign key) in place would otherwise let the
    upgrade loop stamp a higher ``user_version`` over a schema that does not
    actually carry the migrated structure — a permanently "false-current"
    database that skips the migration on every future open. Raising here leaves
    the version at the last fully-applied step, so the next open retries the
    remaining steps.

    Args:
        target_version: The core schema version the failed step targets.
        message: Human-readable description of the unmet postcondition.

    Examples:
        >>> raise CoreMigrationError(8, "idx_edge_type_from missing after create")
        Traceback (most recent call last):
            ...
        engrava.domain.exceptions.CoreMigrationError: \
[core schema v8] idx_edge_type_from missing after create

    """

    def __init__(self, target_version: int, message: str) -> None:
        self.target_version = target_version
        super().__init__(f"[core schema v{target_version}] {message}")


class SchemaVersionError(EngravaError):
    """Raised when ``ensure_schema`` or a read-only open refuses a database as-is.

    Four distinct refusals share this type, all because the engine has been
    handed a database it cannot safely bring to a known state on its own, or,
    for the last, one it will not bring to a known state because the open is
    read-only:

    * ``"populated_sub_floor"`` — the stamped ``user_version`` is below the
      version the bootstrap script assumes (empty), but the file already
      carries a core table with at least one row. Stamping it current with a
      script of ``CREATE ... IF NOT EXISTS`` statements would leave whatever
      the file actually contains silently mislabelled as a fresh,
      fully-migrated schema.
    * ``"stale_shape_sub_floor"`` — the stamped ``user_version`` is below the
      bootstrap floor and the file's core tables held zero rows (so
      ``"populated_sub_floor"`` did not fire), but they already existed
      under an older shape the bootstrap script's
      ``CREATE ... IF NOT EXISTS`` statements left untouched. Left alone,
      the database would end up stamped current without the columns that
      older shape is missing.
    * ``"newer_than_head"`` — the stamped ``user_version`` is higher than
      this build's head version. The migration registry has no step to run
      and nothing tells the caller that the file was written by a newer
      engrava.
    * ``"behind_head_read_only"``: raised by :func:`engrava.open_read_only`
      only: the stamped ``user_version`` is lower than this build's head
      version. A read-only open never migrates, and the library's reads assume
      the head schema, so it refuses instead of reading a schema it does not
      understand. Open the database once read-write (or run
      ``engrava migrate``) first.

    Constructed via :meth:`populated_sub_floor`, :meth:`stale_shape_sub_floor`,
    :meth:`newer_than_head` or :meth:`behind_head_read_only` rather than
    directly, so the message is always built from the same version numbers the
    caller already has.

    Args:
        current_version: The database's stamped ``user_version``.
        reason: Which refusal this is — ``"populated_sub_floor"``,
            ``"stale_shape_sub_floor"``, ``"newer_than_head"`` or
            ``"behind_head_read_only"``.
        message: Human-readable description, built by the named constructor.

    """

    def __init__(self, current_version: int, reason: str, message: str) -> None:
        self.current_version = current_version
        self.reason = reason
        super().__init__(message)

    @classmethod
    def populated_sub_floor(cls, current_version: int, floor_version: int) -> SchemaVersionError:
        """Build the refusal for a populated database below the bootstrap floor.

        Args:
            current_version: The database's stamped ``user_version``.
            floor_version: The lowest version the bootstrap script may assume
                is an empty file.

        Returns:
            A :class:`SchemaVersionError` describing the refusal.

        """
        message = (
            f"Database is stamped user_version={current_version}, below the "
            f"bootstrap floor (v{floor_version}), but already carries a core "
            "table. Refusing to treat it as an empty database — this build "
            "does not know how to bring a database this old to a known "
            "schema state."
        )
        return cls(current_version, "populated_sub_floor", message)

    @classmethod
    def stale_shape_sub_floor(cls, current_version: int, floor_version: int) -> SchemaVersionError:
        """Build the refusal for a sub-floor database bootstrapped over an older shape.

        The message states only what the branch that raises this actually
        established: :meth:`CoreSchemaMigrator._has_any_core_table` already
        found zero rows in every core table. It does not follow that the
        file is otherwise empty or safe to discard — a sub-floor database
        can still carry data in a non-core (e.g. extension) table that this
        check never inspects — so the message says that too, and does not
        suggest removing the file.

        Args:
            current_version: The database's stamped ``user_version``. Never
                touched by this refusal: it fires before the bootstrap
                script — and its trailing stamp — ever runs, so there is
                nothing here to undo.
            floor_version: The lowest version the bootstrap script may assume
                is an empty file.

        Returns:
            A :class:`SchemaVersionError` describing the refusal.

        """
        message = (
            f"Database is stamped user_version={current_version}, below the "
            f"bootstrap floor (v{floor_version}); its core tables already "
            "exist under an older shape that the bootstrap script's "
            "`CREATE ... IF NOT EXISTS` statements would leave untouched. "
            "Refusing to stamp it current — this build cannot tell which "
            "older version produced these tables and will not guess. No "
            "core table holds a row, but the file may still carry data "
            "this check does not examine (e.g. in a non-core or extension "
            "table)."
        )
        return cls(current_version, "stale_shape_sub_floor", message)

    @classmethod
    def newer_than_head(cls, current_version: int, head_version: int) -> SchemaVersionError:
        """Build the refusal for a database newer than this build's head.

        Args:
            current_version: The database's stamped ``user_version``.
            head_version: This build's head core schema version.

        Returns:
            A :class:`SchemaVersionError` describing the refusal.

        """
        message = (
            f"Database is stamped user_version={current_version}, newer than "
            f"this engrava build's head version (v{head_version}). Refusing "
            "to open it — upgrade engrava before opening this database."
        )
        return cls(current_version, "newer_than_head", message)

    @classmethod
    def behind_head_read_only(cls, current_version: int, head_version: int) -> SchemaVersionError:
        """Build the refusal for a read-only open of a database behind this build's head.

        Args:
            current_version: The database's stamped ``user_version``.
            head_version: This build's head core schema version.

        Returns:
            A :class:`SchemaVersionError` describing the refusal.

        """
        message = (
            f"Database is stamped user_version={current_version}, behind this "
            f"engrava build's head version (v{head_version}). A read-only open "
            "never migrates and this build's reads assume the head schema. "
            "Open the database once read-write (engrava.open_store) or run "
            "'engrava migrate' first, then open it read-only."
        )
        return cls(current_version, "behind_head_read_only", message)


class DerivedRecordError(EngravaError):
    """Raised when the derived-records extension seam rejects a producer result.

    Covers the deterministic, content-independent failure modes of the seam:
    a returned sequence that exceeds ``DeriveGates.max_derived_per_source``,
    or a derived record whose core-assigned identity would collide with its
    own source thought (a self-referential ``DERIVED_FROM`` edge). It also
    covers the scope rules: a derived child takes its source's scope, so a
    record that sets another ``metadata.scope``, a source holding a scope outside
    the scope grammar, and a reused row of another scope are all rejected. It is
    **not** used for producer-internal exceptions (those propagate or are
    logged verbatim per ``DeriveGates.on_error``).

    Args:
        source_thought_id: Identity of the source thought whose derivation
            was rejected.
        message: Human-readable description of the rejection.

    Examples:
        >>> raise DerivedRecordError("t-1", "over cap")
        Traceback (most recent call last):
            ...
        engrava.domain.exceptions.DerivedRecordError: [source='t-1'] over cap

    """

    def __init__(self, source_thought_id: str, message: str) -> None:
        self.source_thought_id = source_thought_id
        super().__init__(f"[source={source_thought_id!r}] {message}")


class SourceThoughtNotFoundError(EngravaError):
    """Raised when an explicit backfill targets a source thought that is absent.

    Surfaced by the derived-records backfill entry point when the requested
    source ``thought_id`` does not exist in the store, so there is nothing to
    derive from. It is a precondition/contract failure distinct from the clean,
    empty result the backfill returns for an *ineligible* (already-derived)
    source — a missing id is an error, an ineligible source is a no-op.

    Args:
        thought_id: The source ID that was not found.

    Examples:
        >>> raise SourceThoughtNotFoundError("t-404")
        Traceback (most recent call last):
            ...
        engrava.domain.exceptions.SourceThoughtNotFoundError: \
source thought not found: 't-404'

    """

    def __init__(self, thought_id: str) -> None:
        self.thought_id = thought_id
        super().__init__(f"source thought not found: {thought_id!r}")


class CycleProviderError(EngravaError):
    """Raised when a configured cycle provider returns an invalid value or raises.

    A ``runtime_checkable``
    :class:`~engrava.domain.protocols.cycle_provider.CycleProvider` protocol
    verifies only that an object *has* a ``current_cycle()`` method — never that
    the value it returns is a usable cognitive cycle. The store therefore
    validates the pulled value at the resolution boundary: it must be a real
    ``int`` (a ``bool`` is rejected even though it subclasses ``int``) and it
    must be non-negative (matching the ``created_cycle`` / ``updated_cycle``
    ``ge=0`` invariant). A value failing either check is a provider-contract
    violation surfaced as this typed error, rather than a bare ``TypeError`` /
    ``ValueError`` leaking out of downstream recency arithmetic.

    A provider whose ``current_cycle()`` *raises* is surfaced the same way: the
    store raises this error from the original exception, which stays reachable
    as ``__cause__``. The message names the provider's type and leaves out the
    original's text. A ``BaseException`` that is not an ``Exception`` (a
    cancellation, ``KeyboardInterrupt``, ``SystemExit``) propagates unchanged,
    and so do a ``CycleProviderError`` or a ``CorruptRecordError`` the provider
    raises itself (a provider may read the store).

    Engrava can only enforce value *validity* here — a provider's *purity*
    (that its value is not wall-clock-derived and does not conflate the
    operation-count / cognitive-cycle / wall-time axes) is the configuring
    consumer's contract, not something the core can check.

    Args:
        reason: Human-readable description of why the pulled value is invalid, or
            of the provider call that raised.

    Examples:
        >>> str(CycleProviderError("expected int, got str"))
        'invalid cycle provider value: expected int, got str'

    """

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"invalid cycle provider value: {reason}")


class RecencyModeConflictError(EngravaError):
    """Raised when a query explicitly supplies both recency reference axes.

    Engrava ranks recency along two separately-typed axes, and a single query
    selects **exactly one** reference:

    * **cognitive-cycle recency** — chosen by an explicit ``current_cycle``, or
      (when neither reference is passed) pulled from a configured cycle provider;
    * **transaction-time recency** — chosen by a caller-supplied ``recency_now``
      instant, which **takes precedence over a passive cycle provider**.

    The two axes measure age against incomparable clocks (a cognitive tick count
    versus wall-clock time) and are **never silently combined**. The conflict
    fires only when the caller **explicitly** supplies **both** ``current_cycle``
    and ``recency_now``; a configured cycle provider is passive and yields to an
    explicit ``recency_now`` (it is not consulted), so a provider-configured
    store *can* still use transaction-time recency. To do so, pass ``recency_now``
    and omit an explicit ``current_cycle`` — the provider is then not consulted.

    Args:
        reason: Human-readable description of the conflicting request.

    Examples:
        >>> str(RecencyModeConflictError("current_cycle and recency_now both set"))
        'conflicting recency references: current_cycle and recency_now both set'

    """

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"conflicting recency references: {reason}")


class InvalidRecencyArgumentError(EngravaError):
    """Raised when a transaction-time recency argument is malformed.

    Covers a ``recency_now`` that is not a valid ISO-8601 timestamp or has no
    UTC form within the supported ``datetime`` range, and a non-positive
    ``recency_now_half_life`` given with ``recency_now`` (without it the
    half-life is ignored). It is raised at the ``search_hybrid``
    / ``recall`` call boundary (never mid-ranking), a typed sibling of
    :class:`RecencyModeConflictError` so callers can catch a specific engrava
    error rather than a bare ``ValueError``. For a malformed timestamp the
    underlying parser error is chained as the ``__cause__``.

    Args:
        message: Human-readable description of the invalid argument.

    Examples:
        >>> raise InvalidRecencyArgumentError("recency_now must be ISO-8601")
        Traceback (most recent call last):
            ...
        engrava.domain.exceptions.InvalidRecencyArgumentError: \
recency_now must be ISO-8601

    """

    def __init__(self, message: str) -> None:
        super().__init__(message)


class ConnectionQuarantinedError(EngravaError):
    """Raised when the store's connection has been quarantined and is unusable.

    A long-lived SQLite connection is quarantined when a guarded write's own
    savepoint could not be unwound after it failed — most critically when a
    cancellation interrupted the unwind (``ROLLBACK TO`` + ``RELEASE``) of an
    insert/update/delete unit, including a derived child's row or edge insert
    in the derived-records seam, and the unwind ultimately failed, so the
    connection may still hold an open transaction. Continuing to use such a
    connection could flush an orphaned partial write or run later operations on
    an indeterminate transaction, so every public operation that reaches the
    database fails fast with this error instead (``close()`` catches it from its
    access-buffer flush). The condition is terminal for the store
    instance: a new store over a fresh connection must be constructed to
    recover.

    Scope: quarantine revokes *admission* — every NEW operation on the store or
    its journal that reaches the database fails fast with this error (an
    enclosing operation may handle it: ``close()`` does for its flush), so no
    write/commit can flush an orphaned transaction. It does not retract an
    operation already admitted before revocation: a reader admitted just before
    revocation may complete its in-flight read on the pre-revocation connection
    (a possibly-stale read, never a commit).

    Args:
        reason: Human-readable description of why the connection was quarantined.

    Examples:
        >>> str(ConnectionQuarantinedError("open transaction"))
        'connection quarantined: open transaction'

    """

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"connection quarantined: {reason}")


class WriteContentionError(EngravaError):
    """Raised when a guarded write cannot get past lock contention.

    Three distinct mechanisms raise this, all converting a raw
    :class:`sqlite3.OperationalError` (``database is locked``) into a typed,
    catchable failure:

    * The dedup probe-and-insert window. ``create_thought(deduplicate=True)``,
      ``get_or_create`` and ``upsert_by_hash`` open their "check existing,
      then insert or bump" window with ``BEGIN IMMEDIATE`` so a second
      connection — a second process, or a second store on the same database
      file — reaching the same window is turned away at transaction *start*
      rather than mid-transaction, which is the classic embedded-SQLite
      deadlock shape a deferred ``BEGIN`` invites. SQLite's own busy handler
      (``PRAGMA busy_timeout``) already waits for the lock before giving up,
      and the store retries the whole ``BEGIN IMMEDIATE`` a bounded number of
      times with backoff on top of that; this error is raised only once both
      are exhausted (``attempts`` reflects that count).
    * The ``revision``-guarded update paths. ``update_thought``,
      ``restore_thought``, ``update_edge`` and ``update_action``: if the
      guarded ``UPDATE`` keeps reporting lock contention for the connection's
      whole ``PRAGMA busy_timeout``, it is converted here too, rather than
      left to leak as a raw driver error. The store runs the same statement
      again, with the same revision guard, while less than the timeout has
      elapsed since the first attempt, so a loser whose winner has committed
      meanwhile gets :class:`StaleDataError` instead, and ``attempts`` counts
      the attempts made. Inside a transaction the caller opened, or a
      ``suspend_auto_commit()`` window, there is one attempt (``attempts`` is
      ``1``) and the caller owns the retry.
    * A schema or extension migration at open. ``ensure_schema()``, the
      factory's connection setup and ``engrava migrate`` wait for a peer's
      write lock under one budget per open (60 seconds). Once it is spent the
      open rolls back what it holds and raises this, with ``operation``
      naming the step (``"connection setup"``, ``"schema setup"``,
      ``"core schema bootstrap"``, ``"core migration to schema version 13"``,
      an extension migration, ``"sqlite-vec index setup"`` or
      ``"sqlite-vec index rebuild"``) and
      ``attempts`` counting the tries of the last wait. A later open carries on
      from the last step that committed.

    Retrying the call outright is safe in all three cases: whichever
    transaction would have done the work never started (the dedup case),
    made no change (a contended ``UPDATE`` affects zero rows when it fails
    to execute at all) or was rolled back before this error was raised (a
    migration step), so nothing was read or written under it that survives
    -- there is no partial state to reconcile, only contention to wait out.

    Args:
        operation: Name of the guarded method that could not get the lock
            (e.g. ``"create_thought"``, ``"update_thought"``) or, for a
            migrating open, the step that could not (e.g.
            ``"core migration to schema version 13"``).
        attempts: Number of attempts made before giving up — the number of
            ``BEGIN IMMEDIATE`` attempts for the dedup window, the attempts at
            the guarded ``UPDATE`` for a guarded update (``1`` inside a
            caller's transaction or window), and the tries of the last
            waited-on operation for a migrating open.

    Examples:
        >>> raise WriteContentionError(operation="create_thought", attempts=3)
        Traceback (most recent call last):
            ...
        engrava.domain.exceptions.WriteContentionError: \
could not acquire the write lock for 'create_thought' after 3 attempt(s) \
(the database is busy) — retry the call

    """

    def __init__(self, *, operation: str, attempts: int) -> None:
        self.operation = operation
        self.attempts = attempts
        super().__init__(
            f"could not acquire the write lock for {operation!r} after "
            f"{attempts} attempt(s) (the database is busy) — retry the call"
        )


class WriteLockTimeoutError(EngravaError):
    """Raised when a task cannot get the in-process write lock within the bound.

    The store's guarded write paths share one task-reentrant lock per
    instance: the task that opened it may re-enter freely, and any other task
    waits for it to be released. **This is not exclusively a contract-violation
    signal** — a guarded critical section is not always short and network-free:
    ``bulk_store``'s batch embedding call runs inside the same
    ``suspend_auto_commit`` window that holds this lock, and that call reaches
    a real embedding provider over the network, which can legitimately take
    minutes for a large batch. The bound is sized with margin over that
    provider's own worst-case retry-exhaustion time (see
    ``_WRITE_LOCK_ACQUIRE_TIMEOUT_SECONDS`` in ``engrava_core.py`` for the
    derivation), so ordinarily this fires only on the deadlock below — but a
    bound configured too small for your own provider or batch sizes, or a
    provider genuinely slower than the default covers, can trip this on
    entirely correct, documented usage too. If that is what happened, raise
    ``write_lock_acquire_timeout_seconds`` (a constructor / ``from_config``
    parameter) to match your provider's real worst case; this exception alone
    does not tell the two causes apart.

    The other cause — the one this bound exists to convert from a hang into an
    attributable error — is breaking the documented contract for the
    transaction-deferral window: opening it, then spawning and awaiting
    (directly, or transitively through ``gather``/``wait_for``/an ``on_store``
    hook/embedding provider callback) a *different* task that itself tries to
    write on this store before the window closes. That other task can never
    get the lock the window's own task is holding, and the window's task can
    never finish — and release it — while it is still awaiting that other
    task. Nothing about re-entrancy helps here: it is keyed on the task
    actually holding the lock, and the spawned task is a different one. This
    is a real, unrecoverable deadlock the store cannot resolve on its own —
    the alternative to raising this is hanging forever with nothing in any log
    to point at why. Raising it here also ends the deadlock itself: once this
    task's wait fails, whatever awaited it (directly or not) can observe the
    failure and unwind, which lets the window's own task resume and close its
    transaction. Fix that caller by driving every write on a given store
    instance that is inside an open transaction-deferral window from the one
    task that opened it (nested calls on that same task re-enter the lock) --
    never from a task spawned and joined inside the window. See the
    concurrency documentation.

    Args:
        timeout_seconds: The bound that was exceeded.

    Examples:
        >>> raise WriteLockTimeoutError(timeout_seconds=30.0)
        Traceback (most recent call last):
            ...
        engrava.domain.exceptions.WriteLockTimeoutError: \
a guarded write could not acquire this store's write lock within 30.0s — \
likely a task spawned and awaited from inside another task's open \
suspend_auto_commit() window; drive writes on one store instance from one \
task at a time

    """

    def __init__(self, *, timeout_seconds: float) -> None:
        self.timeout_seconds = timeout_seconds
        super().__init__(
            "a guarded write could not acquire this store's write lock within "
            f"{timeout_seconds}s — likely a task spawned and awaited from inside "
            "another task's open suspend_auto_commit() window; drive writes on "
            "one store instance from one task at a time"
        )


class DedupLockReentryError(EngravaError):
    """Raised when the current task tries to re-enter the store's dedup lock.

    The dedup probe-and-insert window (``create_thought(deduplicate=True)``,
    ``get_or_create``, ``upsert_by_hash``) is guarded by an in-process lock
    with no legitimate reentrant use — unlike the task-reentrant write lock
    (see ``WriteLockTimeoutError``), which exists precisely so a write nested
    inside the caller's own ``suspend_auto_commit()`` window can proceed, a
    *second* acquisition of the dedup lock by the same task is a bug.
    The concrete shape: ``upsert_by_hash``'s hit branch calls the separately
    overridable ``update_thought``, when a mutable field differs, while still
    holding this lock (see ``docs/extension-hooks.md``, "§1B.3 A pre-existing restriction:
    ``update_thought`` on ``upsert_by_hash``'s hit branch", for the full
    contract) — an ``update_thought`` override that calls back
    into ``create_thought(deduplicate=True)``, ``get_or_create``,
    ``upsert_by_hash``, or ``bulk_store(deduplicate=True)`` on that same
    task tries to acquire this lock a second time. A plain, non-reentrant
    lock would block that second acquisition on itself, forever, with
    nothing in any log to point at why — exactly the
    silent, unattributable hang ``docs/concurrency.md`` ("A deadlock this
    store cannot resolve raises, it does not hang") forbids. This is
    detected synchronously (whether the current task already owns the lock
    is known immediately, with no race to bound) and raised instead of
    blocked on, the same "raise, don't hang" policy already applied to a
    *different* task's wait on the write lock.

    Reachable on both of ``upsert_by_hash``'s hit routes — the exploratory
    probe's hit and the decisive probe's hit (including its own
    miss-turned-hit race, where a second writer wins between the two
    probes) -- whenever the hit calls ``update_thought``. ``get_or_create``'s
    hit branch calls the private
    ``_increment_confirmation`` instead of ``update_thought``. Both of
    ``upsert_by_hash``'s hit routes hold
    ``_write_lock`` and ``_dedup_lock`` while ``update_thought`` runs. This
    store does not track which of ``create_thought`` / ``get_or_create`` /
    ``upsert_by_hash`` opened the window still held on this task — only
    that one already has.

    """

    def __init__(self) -> None:
        super().__init__(
            "this task already holds this store's dedup lock -- acquiring it "
            "again would block on itself forever. This is almost always an "
            "update_thought() override (or something it calls) recursing back "
            "into create_thought(deduplicate=True) / get_or_create() / "
            "upsert_by_hash() / bulk_store(deduplicate=True) on the same task "
            "while a dedup hit's update is still under _write_lock and "
            "_dedup_lock; see docs/extension-hooks.md §1B.3."
        )


class CorruptRecordError(EngravaError):
    """Raised when a stored thought, edge or journal entry cannot be turned into its record.

    A stored ``metadata_json`` or ``provenance`` that SQLite accepts but engrava
    cannot decode (invalid UTF-8, JSON that is not an object, a nested array, an
    integer past Python's digit limit, nesting past the recursion limit, a
    provenance that is not a provenance object) can come, for example, from a
    hand-edited or damaged database file or a restored snapshot. Every read that
    hydrates such a row raises this error, naming the row, and so does
    every write that reads it to change it other than a repair
    (``update_thought`` or ``update_edge`` that replaces every damaged column,
    ``delete_thought``, ``delete_edge``). Some writes do not raise it, among
    them the access counters of ``record_access`` and ``flush_access_buffer``,
    which never read the payload, and the retirement of a REFLECTION when a
    delete removes a thought it summarises, which tolerates damaged payloads.
    The error-handling guide names others and says what a call writes before it
    refuses.

    A journal entry that cannot be read (a text column that is not valid text in
    the database encoding or holds a BLOB, a ``delta`` that is not JSON) is the
    same kind of damage: ``get_entries`` raises this error for it with
    ``record_kind="journal_entry"``, while ``verify_journal`` reports it as a failed
    verification instead of raising.

    **The message is safe by construction.** It is a fixed template of the fields
    below; the stored text, a driver label and the original exception never enter
    it, and the original exception is attached neither as ``__cause__`` nor as
    ``__context__``.

    Args:
        record_kind: ``"thought"``, ``"edge"`` or ``"journal_entry"``, or ``None``
            when a raw reader (MindQL) cannot tell which table the undecodable
            value came from.
        record_id: The id of the stored row, or ``None`` when it is not known (a
            journal entry whose ``entry_id`` is itself unreadable).
        columns: The damaged columns (``"metadata_json"``, ``"provenance"``; for a
            journal entry any of its columns, in table order), or an empty tuple
            when they are not known. For a row the store read,
            ``cause_types[i]`` is the failure of ``columns[i]``.
        cause_types: The type names of the decoding failures (for example
            ``"UnicodeDecodeError"`` or ``"ValidationError"``). Names only,
            never a message.
        repair_blocked: ``True`` only when the row's ``provenance`` is a value
            SQLite itself cannot parse, so the expression indexes over it make
            every ``UPDATE`` that sets it, ``DELETE`` and ``INSERT OR REPLACE`` of
            the row fail inside SQLite. The call that raised it wrote nothing; the
            recovery is in the error-handling guide.

    Examples:
        >>> raise CorruptRecordError("thought", "t-1", ("metadata_json",), ("ValidationError",))
        Traceback (most recent call last):
            ...
        engrava.domain.exceptions.CorruptRecordError: stored thought 't-1' cannot be read: \
column metadata_json holds a payload that cannot be decoded (ValidationError)

    """

    def __init__(
        self,
        record_kind: Literal["thought", "edge", "journal_entry"] | None,
        record_id: str | None,
        columns: tuple[str, ...] = (),
        cause_types: tuple[str, ...] = (),
        repair_blocked: bool = False,  # noqa: FBT001, FBT002 -- part of the published positional signature
    ) -> None:
        self.record_kind: Literal["thought", "edge", "journal_entry"] | None = record_kind
        self.record_id = record_id
        self.columns = tuple(columns)
        self.cause_types = tuple(cause_types)
        self.repair_blocked = repair_blocked
        subject = "a stored value" if record_kind is None else f"stored {record_kind}"
        if record_id is not None:
            subject = f"{subject} {record_id!r}"
        where = ""
        if self.columns:
            noun = "column" if len(self.columns) == 1 else "columns"
            verb = "holds" if len(self.columns) == 1 else "hold"
            where = f": {noun} {', '.join(self.columns)} {verb} a payload that cannot be decoded"
        causes = f" ({', '.join(self.cause_types)})" if self.cause_types else ""
        if repair_blocked:
            message = (
                f"{subject} cannot be updated, replaced or deleted: its provenance is a value "
                "the database itself cannot parse, so the write is refused before it starts"
            )
        elif where:
            message = f"{subject} cannot be read{where}{causes}"
        else:
            message = f"{subject} cannot be decoded{causes}"
        super().__init__(message)
