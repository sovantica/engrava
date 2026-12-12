"""Derived-records extension seam — public protocol and generic types.

An extension can produce **N derived records** from a single stored thought
through this seam: implement :class:`DerivedRecordProducerProtocol` on the
hooks object and Engrava handles the persistence of the returned
:class:`DerivedRecord` objects as ordinary thoughts through a core-owned,
guarded, per-child lifecycle. The source-store control flow is never altered
and no store handle is ever handed to the producer — the producer describes
*what* to derive; core owns *how* it is persisted (identity, timestamps,
cycle, lifecycle status, and the optional provenance edge).

Stability
---------
:class:`DerivedRecordProducerProtocol`, :class:`DerivedRecord`,
:class:`DeriveContext`, :class:`DeriveGates`, and :class:`DeriveResult` are
public API and follow the
same ``X.Y.x`` compatibility guarantee as the rest of ``engrava``: no breaking
change (removed field, renamed field, tightened type, or changed default) lands
within a patch series. Any breaking change ships in a minor release and is
preceded by at least one minor of deprecation warnings. Producers may rely on
the field set documented here staying additive within ``0.6.x``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Protocol, final, runtime_checkable

from engrava.config_validation import (
    ConfigError,
    forbid_subclassing,
    own_config_fields,
    require_bool,
    require_positive_int,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from engrava.domain.enums import Priority, ThoughtType
    from engrava.domain.models.thought import MetadataValue, ThoughtRecord


@dataclass(frozen=True)
class DerivedRecord:
    """A single record a producer derives from a stored source thought.

    A ``DerivedRecord`` carries **only producer-owned content fields**. The
    system-managed fields of the resulting thought — its content-hash identity
    (``thought_id``), timestamps, cognitive cycle, lifecycle status, and
    valid-time bounds — are **not part of this type**. They are structurally
    unrepresentable here, so there is nothing for a producer to set or forge:
    core assigns them at persist time (the identity is derived deterministically
    from ``content``, exactly like an ordinary thought's content hash), which is
    what makes re-running derivation idempotent.

    Attributes:
        content: Full derived content. Must be non-empty. Its deterministic
            content hash, together with the source's scope, becomes the persisted
            thought's identity, so two derived records with byte-identical
            content in one scope collapse to a single stored thought (the same
            content in two scopes is two thoughts). Core also derives the
            thought's compact ``essence`` from this content at persist time.
        thought_type: Classification of the derived thought.
        priority: Priority level assigned to the derived thought.
        metadata: Extensible structured attribute payload copied onto the
            persisted thought's ``metadata``. Same leaf-value rules as
            :class:`~engrava.domain.models.thought.ThoughtRecord.metadata`
            (scalars or nested string-keyed maps). Defaults to empty. The
            derived thought always takes its **source's** scope
            (``metadata["scope"]``): a record that sets a different ``scope``
            is rejected with
            :class:`~engrava.domain.exceptions.DerivedRecordError`, and one that
            sets none gets its source's.
        attach_provenance_edge: When ``True`` (default) core attaches the single
            ``DERIVED_FROM`` edge from the derived thought to its source,
            recording content-level provenance. Set ``False`` to persist the
            derived thought without a provenance edge.

    Examples:
        >>> from engrava.domain.enums import Priority, ThoughtType
        >>> record = DerivedRecord(
        ...     content="First paragraph.",
        ...     thought_type=ThoughtType.OBSERVATION,
        ...     priority=Priority.P3,
        ... )
        >>> record.attach_provenance_edge
        True

    """

    content: str
    thought_type: ThoughtType
    priority: Priority
    metadata: dict[str, MetadataValue] = field(default_factory=dict)
    attach_provenance_edge: bool = True

    def __post_init__(self) -> None:
        """Validate that ``content`` is non-empty.

        Core derives the persisted thought's ``essence`` from ``content``; an
        empty content would produce an invalid (empty) essence, so it is
        rejected at construction.

        Raises:
            ValueError: When ``content`` is empty.

        """
        if not self.content:
            msg = "DerivedRecord.content must be non-empty"
            raise ValueError(msg)


@dataclass(frozen=True)
class DeriveContext:
    """Stable, read-only context passed to :meth:`derive_records`.

    Exposes only immutable facts about the source record handed to the producer, plus a
    core-owned informational label. It deliberately carries **no store handle**:
    a producer cannot persist, query, or mutate anything through this context —
    persistence is entirely core-controlled.

    Attributes:
        source_thought_id: Identity of the source record handed to the producer.
        source_content_hash: SHA-256 hex digest of the source thought's content
            (the same hash Engrava uses for content deduplication).
        cycle_at_derivation: The cognitive cycle observed on the source thought
            when derivation runs. Informational; core assigns the derived
            thoughts' own cycle from it.
        origin: Core-owned, purely informational label naming the write
            operation that triggered derivation (e.g. ``"create_thought"`` or
            ``"bulk_store"``). It is **never** used for recursion control or
            authorization — the recursion guard is a separate core mechanism. It
            is **not part of the content-hash identity and must not influence a
            producer's output**: it already varies across the on-store write paths
            (``create_thought`` / ``bulk_store`` / ``get_or_create`` /
            ``upsert_by_hash``) and the explicit backfill, so a producer that keys
            its output off ``origin`` breaks cross-write-path convergence and dedup.

    Examples:
        >>> ctx = DeriveContext(
        ...     source_thought_id="t-1",
        ...     source_content_hash="ab12",
        ...     cycle_at_derivation=0,
        ...     origin="create_thought",
        ... )
        >>> ctx.origin
        'create_thought'

    """

    source_thought_id: str
    source_content_hash: str
    cycle_at_derivation: int
    origin: str


@final
@forbid_subclassing
@dataclass(frozen=True)
class DeriveGates:
    """Gates controlling the derived-records extension seam.

    The automatic trigger is inert unless ``enabled`` is ``True`` **and** the configured
    hooks object implements :class:`DerivedRecordProducerProtocol`. With
    ``enabled=False`` (the default) the source-store path produces byte-identical
    persisted results (DB + journal) to a store without the seam.

    Durability contract: derivation fires only on an auto-committing create: a
    single-record create (dispatched inline after its own write and ``on_store``)
    or a ``bulk_store`` call (dispatched once its batch window has exited). A create issued
    inside a caller-held ``suspend_auto_commit`` window does **not** auto-derive,
    because the caller owns that open transaction and the source is not yet
    durable; such a caller triggers derivation via an explicit re-run / backfill
    once its transaction has committed (recoverability, not automatic recovery). A
    hash hit of a single-record create does not derive.

    Attributes:
        enabled: Switch of the automatic on-store trigger. ``False`` (default)
            means no write derives. An explicit ``derive_existing()`` ignores
            this switch.
        on_error: Failure policy for producer / child-persistence errors.
            ``"log"`` (default) records the failure with ordinary application
            logging and continues (best-effort — a failed child is left for a
            later re-run to fill; a ``CorruptRecordError``, or a failure that
            quarantines the connection, still propagates); ``"raise"``
            re-raises, aborting the remaining children. This is ordinary logging
            only — never a telemetry, benchmark, or audit surface.
        max_derived_per_source: Upper bound on how many derived records core
            consumes from a single source's returned sequence. Core reads at
            most ``max_derived_per_source + 1`` items and rejects an over-cap
            return (per ``on_error``) *before* any child is written, so a lazy
            or unbounded sequence cannot flood the store. Must be ``>= 1``.

    Examples:
        >>> gates = DeriveGates(enabled=True, max_derived_per_source=8)
        >>> gates.on_error
        'log'
        >>> DeriveGates().enabled
        False

    """

    enabled: bool = False
    on_error: Literal["raise", "log"] = "log"
    max_derived_per_source: int = 32

    def __post_init__(self) -> None:
        """Validate field invariants on construction.

        Enforces the same contract the YAML loader
        (:func:`~engrava.config._parse_derive`) applies, through the shared strict
        decoders, so a direct ``DeriveGates(...)`` call and a malformed config file
        are rejected identically (same :class:`~engrava.config_validation.ConfigError`,
        a ``ValueError`` subclass). In particular ``enabled`` must be a strict
        ``bool`` and a ``bool`` cannot masquerade as an ``int`` cap (``bool`` is an
        ``int`` subclass).

        Raises:
            ConfigError: When ``enabled`` is not a ``bool``, ``on_error`` is not
                ``"raise"``/``"log"``, or ``max_derived_per_source`` is a ``bool``,
                not an ``int``, or ``< 1``.

        """
        # Own every field first, so that every check below inspects a value
        # this module controls and every field this object retains is the
        # value that was checked.
        own_config_fields(self)
        require_bool(self.enabled, "DeriveGates.enabled")
        if self.on_error not in ("raise", "log"):
            msg = "DeriveGates.on_error must be 'raise' or 'log'"
            raise ConfigError(msg)
        require_positive_int(self.max_derived_per_source, "DeriveGates.max_derived_per_source")


@dataclass(frozen=True)
class DeriveResult:
    """Outcome of one explicit derived-records backfill over a source thought.

    Returned by the explicit backfill entry point that runs the registered
    producer over an already-stored thought. It is a plain tally of what
    happened to the produced children, carrying no LLM or producer-specific
    concepts. Because derived-child identity is content-addressed and insertion
    is conflict-as-reuse, a backfill converges with the on-store path: re-running
    it over a fully-derived source yields ``created == 0`` (every child already
    present ⇒ ``reused``), which is what makes backfill idempotent.

    Attributes:
        thought_id: The source thought the backfill ran over.
        created: Number of derived children newly inserted by this run.
        reused: Number of derived children that already existed and were reused
            (content-addressed conflict-as-reuse), not re-inserted. A child whose
            insert a ``BEFORE INSERT`` trigger on ``thought`` vetoed is not counted
            here even when its identity already exists: the veto fires before the
            conflict, so nothing was reused.
        skipped: Number of derived children skipped because their persistence
            failed under ``DeriveGates.on_error="log"`` (left for a later
            re-run to fill). It is always ``0`` when the run completes without a per-child failure.
            A child a ``BEFORE INSERT`` trigger vetoed is in none of the three tallies.

    Examples:
        >>> result = DeriveResult(thought_id="t-1", created=3)
        >>> (result.created, result.reused, result.skipped)
        (3, 0, 0)
        >>> DeriveResult(thought_id="t-1").created
        0

    """

    thought_id: str
    created: int = 0
    reused: int = 0
    skipped: int = 0


@runtime_checkable
class DerivedRecordProducerProtocol(Protocol):
    """Optional capability: derive N records from one stored source thought.

    A hooks object opts into the seam simply by implementing this method;
    Engrava detects the capability with ``isinstance(hooks,
    DerivedRecordProducerProtocol)``. It is a **separate** capability protocol,
    independent of
    :class:`~engrava.domain.protocols.hooks.EngravaHooksProtocol`; a hooks
    implementation without this method derives no records.

    Stability: this protocol is public API under the ``X.Y.x`` guarantee (see
    the module docstring).
    """

    async def derive_records(
        self,
        thought: ThoughtRecord,
        ctx: DeriveContext,
    ) -> Sequence[DerivedRecord]:
        """Derive records from a stored source thought.

        Called by core **after** the source thought is stored. The producer
        must be pure with respect to the
        store — it may inspect ``thought`` and ``ctx`` and compute records, but
        it MUST NOT resolve or use any store handle (globals, service locator,
        or config), and MUST NOT spawn detached/background tasks. Persistence of
        the returned records is entirely core-controlled.

        For exact idempotency across re-runs the output should be a
        deterministic function of ``thought`` (a non-deterministic producer
        still converges but may add records over successive runs).

        Args:
            thought: The source record core hands to the producer.
            ctx: Stable derivation context. Exposes no store handle.

        Returns:
            The derived records, in producer order. An empty sequence means
            "nothing to derive". Core consumes at most
            ``max_derived_per_source + 1`` items.

        """
        ...
