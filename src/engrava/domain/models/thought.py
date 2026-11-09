"""ThoughtRecord — core thought-graph node.

Core domain entity for persisted cognitive content.  Immutable (frozen)
— use ``evolve()`` to create modified copies.

This is the **core** ThoughtRecord with generic graph fields only.
Extension-specific fields can be added by subclassing.
"""

from __future__ import annotations

import datetime
from typing import Final, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)
from typing_extensions import TypeAliasType

from engrava.domain.enums import (
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    ThoughtType,
    ThoughtVisibility,
)
from engrava.domain.exceptions import InvalidTransitionError
from engrava.domain.models._temporal import (
    canonical_timestamp_or_none,
    validate_interval_ordering,
    validate_iso8601_nullable,
)
from engrava.domain.models.provenance import ProvenanceContext

#: The ``ThoughtRecord`` fields held in the canonical UTC timestamp form (see
#: :func:`~engrava.domain.models._temporal.validate_iso8601_nullable`). A path
#: that writes these columns without building a record — ``engrava restore``,
#: for one — reads this to put them into the same form.
THOUGHT_TIMESTAMP_FIELDS: Final = (
    "created_at",
    "updated_at",
    "last_accessed_at",
    "expires_at",
    "valid_from",
    "valid_until",
    "archived_at",
)


#: Validates a value the way the ``ThoughtRecord.lifecycle_status`` field does, so
#: ``evolve`` reads a status given by name as the member the record would store.
_LIFECYCLE_STATUS_ADAPTER: Final = TypeAdapter(LifecycleStatus)


def _as_lifecycle_status(value: object) -> LifecycleStatus | None:
    """Return the member ``value`` names, or ``None`` when the field rejects it.

    Accepts exactly what the ``lifecycle_status`` field accepts: a member, its
    name as ``str``, ``bytes`` or ``bytearray``, and any other value the field
    validator coerces to a member.

    Args:
        value: The target a caller passed for the lifecycle status.

    Returns:
        The member, or ``None`` when the field would reject ``value``. The
        caller then leaves ``value`` as given, so model validation raises the
        field's own ``ValidationError``.

    """
    try:
        return _LIFECYCLE_STATUS_ADAPTER.validate_python(value)
    except ValidationError:
        return None


def _restates_timestamp(candidate: object, stored: str) -> bool:
    """Return whether ``candidate`` names the instant ``stored`` already holds.

    ``stored`` is in the canonical UTC form the validator returns, so the
    candidate is put through the same validator before comparing: a caller
    passing back the naive or offset form it first used restates the value
    rather than changing it.

    Args:
        candidate: The value a caller passed for the field.
        stored: The field's current, canonical value.

    Returns:
        ``True`` when ``candidate`` is ``stored`` or another accepted spelling
        of the same instant; ``False`` for any other instant, and for a value
        that is not an ISO-8601 timestamp at all.

    """
    return candidate == stored or canonical_timestamp_or_none(candidate) == stored


#: Allowed value types for ``ThoughtRecord.metadata`` entries.
#:
#: Leaf values must be JSON-serialisable scalars (``str``, ``int``,
#: ``float``, ``bool``, ``None``) so the column stays queryable via
#: SQLite's JSON1 ``json_extract`` without secondary parsing.  Nested
#: ``dict[str, MetadataValue]`` values are also accepted (structured
#: namespaces), which lets callers express the ``ThoughtSource`` structure
#: (e.g. ``metadata["source"] = {"is_self": bool, ...}``).
#:
#: Lists, tuples, sets, and custom objects remain rejected at write time
#: by the persistence-layer validator (caller wanting a string array
#: should encode it as a stringified JSON value or use a nested dict
#: keyed by index).
#:
#: Defined via :class:`typing_extensions.TypeAliasType` so the recursive
#: self-reference resolves correctly under Pydantic v2's runtime type
#: introspection (a plain ``TypeAlias = ... | dict[str, "MetadataValue"]``
#: triggers infinite recursion in Pydantic's schema builder on 3.11+).
MetadataValue = TypeAliasType(
    "MetadataValue",
    "str | int | float | bool | dict[str, MetadataValue] | None",
)


class ThoughtRecord(BaseModel):
    """Core persisted unit for thought-graph content.

    All fields are validated on construction.  The model is frozen — use
    ``evolve()`` to create a new instance with modified fields.

    Args:
        thought_id: Stable UUID identity.
        thought_type: Classification of thought content.
        essence: Short summary or preview of the thought (1-200 chars), stored
            beside ``content``.
        content: Full stored content.
        priority: Urgency level (P1 highest).
        lifecycle_status: Current state in the lifecycle state machine.
        created_cycle: First cycle this thought appeared.
        updated_cycle: Last cycle this thought was mutated.
        source: Origin of the thought (e.g., 'human', 'internal').
        confidence: Optional reliability estimate (0.0-1.0).
        embedding_ref: Optional reference to an embedding row.
        source_type: Provenance (EXPERIENCE, SEEDED_LLM, DISTILLED_LLM).
        confirmation_count: Number of experience-based confirmations.
        consolidated_from: JSON list of source thought IDs if consolidated.
        visibility: Inner/outer speech visibility (private, selective, public).
        access_count: Number of times this thought has been explicitly accessed.
        action_outcome_score: Denormalised mean outcome value over this
            thought's terminal linked actions, in ``[0.0, 1.0]``.  ``None``
            when the thought has no terminal actions; recomputed whenever a
            linked action reaches (or is verified in) a terminal state.
        last_accessed_at: ISO-8601 datetime of last explicit access (nullable).
        created_at: ISO-8601 datetime when the thought was persisted (nullable
            for legacy rows).
            This is transaction time — when the fact was *recorded*.
        updated_at: ISO-8601 datetime of last mutation (nullable for legacy).
        valid_from: ISO-8601 datetime marking the start of the interval
            during which the fact is true in the world (valid time, the
            second time axis). ``None`` means an open lower bound — the
            fact is treated as valid from the beginning of time.
        valid_until: ISO-8601 datetime marking the end of the interval
            during which the fact is true in the world (valid time).
            ``None`` means an open upper bound — the fact has no known
            end and is treated as currently valid.
        metadata: Extensible structured attributes (e.g. ``role``, ``lang``,
            ``content_type``, ``session_id``, ``turn_index``, ``speaker``).
            Leaf values must be scalars (``str``, ``int``, ``float``,
            ``bool`` or ``None``); nested ``dict[str, MetadataValue]``
            values are accepted for structured namespaces (e.g.
            ``metadata["source"] = {"is_self": True, "confidence":
            "high", ...}``).  Lists and other rich containers are
            rejected at write time.  Defaults to an empty dict.
        provenance: Optional :class:`~engrava.domain.models.provenance.ProvenanceContext`
            capturing write-time provenance signals that are irrecoverable
            once the thought is stored (the retrieval query / instruction
            context that shaped a synthesis, the retrieved source-thought ids,
            and the session / actor the thought was produced under).  ``None``
            by default; when ``None`` the thought carries no provenance and its
            column is NULL.  **Provenance is an untrusted
            hint, never identity, authentication, or authorization** — the
            engine grants it zero authority and consults it for no access,
            ranking, or consolidation decision.
        pinned: Durable keep-intent marker.  When ``True`` the thought is
            **never** auto-archived or auto-garbage-collected by the Memory
            Hygiene forgetting loop, regardless of its keep-score.  Defaults to
            ``False`` so every existing construction site and stored row is
            unchanged.  ``pinned`` is the node-level never-forget flag;
            ``confidence`` is explicitly *not* protection (a model-confidence
            estimate is not a user keep-decision).
        archived_at_cycle: The cognitive cycle at which the Memory Hygiene loop
            archived this thought, or ``None`` when it was not archived by
            hygiene.  Only hygiene sets it; a restore (un-archive) clears it back
            to ``None``.  It backs the garbage-collection cycle restore window
            (``current_cycle - archived_at_cycle >= gc_min_archive_age_cycles``),
            so a thought archived by any other path (TTL / manual) keeps
            ``None`` and is never reaped by hygiene GC.  Defaults to ``None``.
        archived_at: The wall-clock instant (UTC-normalised ISO-8601) at which
            the Memory Hygiene loop archived this thought, or ``None`` when it was
            not archived by hygiene.  Only the hygiene archive path sets it,
            paired with ``archived_at_cycle``; a restore (un-archive) clears both
            back to ``None``.  It backs the garbage-collection **wall-clock**
            restore window (``archived_at <= now - gc_restore_window_seconds``),
            which the irreversible GC stage applies in addition to the cycle
            window while ``gc_restore_window_seconds`` is greater than zero.  A
            thought archived by any other path (TTL / manual) keeps ``None``.
            Defaults to ``None``.

    Examples:
        >>> thought = ThoughtRecord(
        ...     thought_id="550e8400-e29b-41d4-a716-446655440000",
        ...     thought_type=ThoughtType.TASK,
        ...     essence="Analyze remote work trade-offs",
        ...     content="Evaluate pros and cons of remote work...",
        ...     priority=Priority.P2,
        ...     lifecycle_status=LifecycleStatus.CREATED,
        ...     created_cycle=0,
        ...     updated_cycle=0,
        ...     source="human",
        ... )
        >>> thought.is_active()
        False

    """

    model_config = ConfigDict(frozen=True)

    thought_id: str
    thought_type: ThoughtType
    essence: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1)
    priority: Priority
    lifecycle_status: LifecycleStatus
    created_cycle: int = Field(default=0, ge=0)
    updated_cycle: int = Field(default=0, ge=0)
    source: str = Field(min_length=1)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    embedding_ref: str | None = None
    source_type: KnowledgeSource = KnowledgeSource.EXPERIENCE
    confirmation_count: int = Field(default=0, ge=0)
    consolidated_from: list[str] | None = None
    visibility: ThoughtVisibility = ThoughtVisibility.SELECTIVE
    access_count: int = Field(default=0, ge=0)
    action_outcome_score: float | None = Field(default=None, ge=0.0, le=1.0)
    last_accessed_at: str | None = None
    created_at: str | None = None
    updated_at: str | None = None
    expires_at: str | None = None
    valid_from: str | None = None
    valid_until: str | None = None
    metadata: dict[str, MetadataValue] = Field(default_factory=dict)
    provenance: ProvenanceContext | None = Field(default=None)
    pinned: bool = False
    archived_at_cycle: int | None = Field(default=None, ge=0)
    archived_at: str | None = None

    @model_validator(mode="after")
    def _validate_cycle_ordering(self) -> Self:
        """Ensure updated_cycle >= created_cycle."""
        if self.updated_cycle < self.created_cycle:
            msg = (
                f"updated_cycle ({self.updated_cycle}) must be >= "
                f"created_cycle ({self.created_cycle})"
            )
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _validate_valid_interval(self) -> Self:
        """Reject an inverted valid-time interval.

        When both ``valid_from`` and ``valid_until`` are set, the validity
        interval must not run backwards. The bounds are compared as
        UTC-normalised instants (not raw strings), so equal instants across
        differing offsets are accepted (a zero-length interval is a legitimate
        instantaneous fact) while a strictly inverted pair is rejected. A
        ``None`` on either bound is an open interval and is always accepted.

        Raises:
            ValueError: If ``valid_from`` is strictly after ``valid_until``.

        """
        validate_interval_ordering(self.valid_from, self.valid_until)
        return self

    @field_validator("thought_id")
    @classmethod
    def _validate_thought_id_not_empty(cls, v: str) -> str:
        """Validate that thought_id is not empty or whitespace."""
        if not v.strip():
            msg = "thought_id must not be empty or whitespace"
            raise ValueError(msg)
        return v

    @field_validator(*THOUGHT_TIMESTAMP_FIELDS)
    @classmethod
    def _validate_iso8601_nullable(cls, v: str | None) -> str | None:
        """Validate ISO-8601 format and store the canonical UTC form when not None.

        Every accepted value, naive or timezone-aware, is rewritten to one
        canonical UTC string (a naive value is read as UTC), so SQLite TEXT
        comparisons (lexicographic) order the column by instant whatever
        shape the caller passed.

        Args:
            v: Timestamp string or None.

        Returns:
            The canonical UTC string, or None.

        Raises:
            ValueError: If string is not valid ISO-8601.

        """
        return validate_iso8601_nullable(v)

    def is_active(self) -> bool:
        """Check if the thought is in ACTIVE lifecycle status.

        Returns:
            True if lifecycle_status is ACTIVE.

        """
        return self.lifecycle_status == LifecycleStatus.ACTIVE

    def is_archivable(self) -> bool:
        """Check if the thought can transition to ARCHIVED.

        Returns:
            True if current status allows transition to ARCHIVED.

        """
        return self.lifecycle_status.can_transition_to(LifecycleStatus.ARCHIVED)

    def can_transition_to(self, target: LifecycleStatus) -> bool:
        """Check if transition to target lifecycle status is allowed.

        Args:
            target: The desired target lifecycle status.

        Returns:
            True if the transition is valid per the state machine.

        """
        return self.lifecycle_status.can_transition_to(target)

    def evolve(self, **changes: object) -> Self:
        """Create a new ThoughtRecord with specified fields changed.

        Validates lifecycle transitions when lifecycle_status is changed.  A
        status given by name (``"DONE"``, ``b"DONE"``) is read as the member
        the field would store and checked like the member; restating the
        current status is not a transition and is refused too.  A value the
        field rejects raises the field's ``ValidationError`` unchanged.
        Automatically sets ``updated_at`` to the current UTC time unless
        the caller provides an explicit value.  ``created_at`` is
        immutable — attempting to change it raises ``ValueError``.  Passing
        the same instant again in any accepted form (for example the naive
        value first given, which is stored in canonical UTC form) is not a
        change.

        Args:
            **changes: Fields to override in the new instance.

        Returns:
            A new ThoughtRecord with the specified changes applied.

        Raises:
            InvalidTransitionError: If lifecycle_status change is invalid.
            ValueError: If caller attempts to change ``created_at``, or names
                a keyword that is not a field of the model (an input alias is
                not a field name); the message carries every such name, sorted.
            pydantic.ValidationError: If a changed field fails validation,
                including a ``lifecycle_status`` that is not a member or the
                name of one.

        Examples:
            >>> new_thought = thought.evolve(
            ...     lifecycle_status=LifecycleStatus.ACTIVE, updated_cycle=1
            ... )

        """
        return self._evolve(changes, check_transition=True)

    def _evolve_unchecked(self, **changes: object) -> Self:
        """Do what :meth:`evolve` does, without the lifecycle transition check.

        For the store's archival paths, which archive rows (for example
        ``CREATED``) that the transition table does not let move to
        ``ARCHIVED``, when they build the journal's ``after`` image of a write
        already made in SQL.  Everything else is :meth:`evolve`'s: the
        ``created_at`` guard, the ``updated_at`` stamp and model validation.

        Args:
            **changes: Fields to override in the new instance.

        Returns:
            A new ThoughtRecord with the specified changes applied.

        Raises:
            ValueError: If caller attempts to change ``created_at`` or names
                a keyword that is not a field of the model.
            pydantic.ValidationError: If a changed field fails validation.

        """
        return self._evolve(changes, check_transition=False)

    def _evolve(self, changes: dict[str, object], *, check_transition: bool) -> Self:
        """Apply ``changes``; the one body behind :meth:`evolve` and ``_evolve_unchecked``.

        Args:
            changes: Fields to override. Updated in place with the member for a
                ``lifecycle_status`` the field accepts and with the
                ``updated_at`` stamp.
            check_transition: Whether a lifecycle change must be an allowed
                transition from the current status.

        Returns:
            A new ThoughtRecord with the changes applied.

        Raises:
            InvalidTransitionError: If ``check_transition`` and the lifecycle
                change is not an allowed transition.
            ValueError: If caller attempts to change ``created_at`` or names
                a keyword that is not a field of the model.
            pydantic.ValidationError: If a changed field fails validation.

        """
        unknown = sorted(name for name in changes if name not in type(self).model_fields)
        if unknown:
            label = "field" if len(unknown) == 1 else "fields"
            names = ", ".join(repr(name) for name in unknown)
            msg = f"{type(self).__name__} has no {label} named {names}"
            raise ValueError(msg)
        if "created_at" in changes and self.created_at is not None:
            new_val = changes["created_at"]
            if not _restates_timestamp(new_val, self.created_at):
                msg = (
                    "created_at is immutable once set "
                    f"(current={self.created_at!r}, attempted={new_val!r})"
                )
                raise ValueError(msg)
        if "lifecycle_status" in changes:
            target = _as_lifecycle_status(changes["lifecycle_status"])
            if target is not None:
                if check_transition and not self.can_transition_to(target):
                    raise InvalidTransitionError(
                        entity_type="LifecycleStatus",
                        current_state=self.lifecycle_status.value,
                        target_state=target.value,
                    )
                changes["lifecycle_status"] = target
        if "updated_at" not in changes:
            changes["updated_at"] = datetime.datetime.now(datetime.UTC).isoformat()
        current_data = self.model_dump()
        current_data.update(changes)
        return type(self).model_validate(current_data)
