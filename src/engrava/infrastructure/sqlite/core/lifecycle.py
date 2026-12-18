"""LifecycleService -- TTL expiry, archive and restore, invalidation and hygiene.

Holds the six entry points that end or reopen a record's life
(``cleanup_expired``, ``restore_thought``, ``invalidate_thought``,
``invalidate_edge``, ``run_hygiene`` and ``retire_orphan_reflections``) and the
private methods only they call. The facade keeps each entry point's signature
and docstring, with a one-line body that delegates here (see
``engrava_core.py``'s stubs); an ``SqliteEngravaCore`` subclass that overrides
one of the public methods this code reaches still has its override used.

These are write paths, but none of them begins, commits or rolls back a
transaction itself: each runs inside the facade's own write-unit helpers
(``_write_readback_savepoint`` and ``_commit_if_written``), reached through
``self._core``, so none is on the architecture test's allow-list.
"""

from __future__ import annotations

import datetime
import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

from engrava.domain.dreaming import DreamingContext
from engrava.domain.enums import KnowledgeSource, LifecycleStatus, ThoughtType
from engrava.domain.exceptions import InvalidTransitionError, StaleDataError
from engrava.domain.models._temporal import (
    canonical_timestamp,
    parse_iso8601_to_utc,
    validate_interval_ordering,
    validate_iso8601_nullable,
)
from engrava.domain.models.edge import EdgeRecord
from engrava.domain.models.thought import ThoughtRecord
from engrava.domain.models.ttl import CleanupResult, CleanupStrategy
from engrava.infrastructure.sqlite.core._task_flags import _SUPPRESS_NESTED_AUTO_COMMIT
from engrava.infrastructure.sqlite.core.update_sql import _build_update_sql
from engrava.infrastructure.sqlite.hygiene import (
    EvictionReason,
    HygieneResult,
    compute_active_hygiene_weights,
    compute_keep_score,
    has_active_usage_signal,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    import aiosqlite

    from engrava.config import HygienePolicyConfig
    from engrava.domain.models.versioned import RevisionToken
    from engrava.infrastructure.sqlite.engrava_core import SqliteEngravaCore


#: Page size for the full-table paginated scans that walk successive pages
#: rather than relying on a single capped page: the
#: orphan-REFLECTION sweep (:meth:`SqliteEngravaCore.retire_orphan_reflections`)
#: and the Memory Hygiene candidate scan
#: (:meth:`LifecycleService._hygiene_candidates`, which must score the whole
#: ACTIVE/CREATED pool so the coldest thoughts — not an arbitrary page — are the
#: ones selected under the per-run cap). Exposed as a module constant so tests
#: can shrink it to exercise the multi-page path on small synthetic inputs.
_ORPHAN_SWEEP_PAGE_SIZE = 500

#: Candidates one batch of :meth:`SqliteEngravaCore.cleanup_expired` acts on when the
#: call owns its transaction: each batch is its own failure-atomic unit under the
#: write lock, committed and released before the next. A module constant so tests
#: can shrink it to exercise several batches over a small store.
_CLEANUP_BATCH_SIZE = 500


class _CleanupBatchOutcome(NamedTuple):
    """What one batch of :meth:`LifecycleService.cleanup_expired` counted, and where to go on."""

    expired_count: int
    pinned_kept_count: int
    applied_count: int
    vetoed_count: int
    #: Whether the call owns its transaction and so reads and commits per batch.
    batched: bool
    #: The last ``thought_id`` the candidate read returned (the keyset cursor).
    last_thought_id: str | None
    #: Whether a further batch may hold candidates (the read filled its page).
    more: bool


@dataclass(frozen=True)
class _HygieneGcOutcome:
    """Outcome of :meth:`LifecycleService._hygiene_gc`, for ``run_hygiene``'s finalization.

    ``run_hygiene`` decides whether its archive+GC unit has a surviving write
    to commit from signals the stages report themselves — never from
    ``self._db.total_changes``, which is monotonic and still counts a write a
    savepoint later undid (see ``run_hygiene``'s own docstring). This carries
    the two signals :meth:`_hygiene_gc` alone can report, beyond the plain
    count already in :class:`~engrava.infrastructure.sqlite.hygiene.HygieneResult`.

    Attributes:
        gc_count: The number of thoughts physically deleted this stage —
            identical to the value ``run_hygiene`` puts on the public
            ``HygieneResult``.
        retired_count: How many orphan REFLECTIONs
            ``retire_orphan_reflections`` retired before any delete ran. A
            retirement is its own surviving write even when every GC
            candidate that follows it is vetoed or absent (``gc_count == 0``).
        wrote_anything: Whether any GC candidate's own
            :meth:`SqliteEngravaCore._delete_thought_atomic` call reported
            ``wrote_anything`` — its orphan-sweep case, which can be ``True``
            even for a candidate this stage does not count in ``gc_count``
            (``deleted`` is ``False``). Tracked the same way
            ``cleanup_expired`` already tracks it across its own delete loop.

    """

    gc_count: int
    retired_count: int
    wrote_anything: bool


def _split_expired_by_pinned(
    expired_rows: Iterable[aiosqlite.Row], *, exclude_id: str | None
) -> tuple[list[str], int]:
    """Split a TTL-expired row set into the ids to act on and a pinned-kept count.

    A pinned row is the durable never-forget marker: it is excluded from the
    batch entirely (neither archived nor deleted) and tallied separately so
    the caller can see it was kept, not silently dropped. The excluded id
    (just-written protection) is not counted either way.

    Args:
        expired_rows: Rows with ``thought_id`` and ``pinned`` columns, as
            returned by :meth:`SqliteEngravaCore.cleanup_expired`'s own
            expired-row query.
        exclude_id: A thought id to skip entirely (neither acted on nor
            counted as pinned-kept).

    Returns:
        ``(expired_ids, pinned_kept_count)``: the ids to archive/delete, and
        how many excluded rows were pinned.

    """
    expired_ids: list[str] = []
    pinned_kept_count = 0
    for row in expired_rows:
        thought_id = row["thought_id"]
        if thought_id == exclude_id:
            continue
        if row["pinned"]:
            pinned_kept_count += 1
            continue
        expired_ids.append(thought_id)
    return expired_ids, pinned_kept_count


def _ttl_archived_variant(before: ThoughtRecord) -> ThoughtRecord:
    """Return the record as TTL cleanup's ARCHIVE strategy leaves it, for the journal ``after``.

    A row that was already ARCHIVED loses only its expiry and keeps its hygiene
    markers; any other row is archived with ``NULL`` markers.
    """
    if before.lifecycle_status is LifecycleStatus.ARCHIVED:
        return before._evolve_unchecked(expires_at=None)
    return before._evolve_unchecked(  # archival variant
        lifecycle_status=LifecycleStatus.ARCHIVED,
        expires_at=None,
        archived_at_cycle=None,
        archived_at=None,
    )


def _clamp_decay(raw: float) -> float:
    """Clamp a ``decay_function`` return into the ``[0.0, 1.0]`` range.

    A non-finite value (``NaN`` / ``±inf``) maps to ``1.0`` (no decay). A finite
    value is clamped into ``[0.0, 1.0]``.

    Args:
        raw: The raw ``decay_function`` hook result.

    Returns:
        A decay multiplier in ``[0.0, 1.0]``.

    """
    if not math.isfinite(raw):
        return 1.0
    return max(0.0, min(1.0, raw))


def _hygiene_protected(thought: ThoughtRecord, policy: HygienePolicyConfig) -> bool:
    """Report whether a thought is protected from hygiene archival / GC.

    A thought is protected when it is ``pinned`` (the durable never-forget
    marker) or its priority is listed in ``protected_priorities`` (default
    ``P1``). ``confidence`` is deliberately **not** consulted — a model-confidence
    estimate is not a user keep-decision.

    Args:
        thought: The thought to test.
        policy: The active hygiene policy (for ``protected_priorities``).

    Returns:
        ``True`` when the thought must never be auto-archived or auto-GC'd.

    """
    return thought.pinned or thought.priority.value in policy.protected_priorities


def _ensure_utc(moment: datetime.datetime) -> datetime.datetime:
    """Return ``moment`` as a timezone-aware UTC ``datetime``.

    A naive input is interpreted as UTC (the domain's naive-as-UTC convention,
    mirroring :func:`~engrava.domain.models._temporal.parse_iso8601_to_utc`); an
    aware input in any other offset is converted to UTC. Normalising to UTC keeps
    both aware ``datetime`` arithmetic and lexicographic comparison against the
    UTC-normalised ISO-8601 timestamp columns correct.

    Args:
        moment: The instant to normalise (naive or aware).

    Returns:
        The same instant as a timezone-aware UTC ``datetime``.

    """
    if moment.tzinfo is None:
        return moment.replace(tzinfo=datetime.UTC)
    return moment.astimezone(datetime.UTC)


def _hygiene_inactive_enough(
    thought: ThoughtRecord,
    policy: HygienePolicyConfig,
    now: datetime.datetime,
) -> bool:
    """Report whether a thought has been untouched long enough to be archivable.

    The minimum-inactivity-age gate: a thought is eligible for hygiene archival
    only once the wall-clock time since its last contact reaches
    ``policy.min_inactivity_age_seconds``. Last contact is the first present of
    ``last_accessed_at`` (last read), ``updated_at`` (last write), then
    ``created_at`` (creation) — the ``COALESCE`` ladder that realises the
    "time since last read *or* creation" baseline. Below the threshold the
    thought is protected, exactly like ``pinned`` / ``protected_priorities``;
    this only ever *adds* protection (it never causes an archival that the
    keep-score alone would not).

    Fails **closed**: when all three timestamps are ``None`` (a legacy row with
    no transaction times) the age is indeterminate and the thought is protected.
    A ``min_inactivity_age_seconds`` of ``0`` disables the gate — every thought
    passes.

    Args:
        thought: The candidate thought.
        policy: The active hygiene policy (for ``min_inactivity_age_seconds``).
        now: The run's wall-clock instant, injected once per run so the age
            boundary is deterministic. A timezone-aware ``datetime`` (UTC).

    Returns:
        ``True`` when the thought is inactive for at least
        ``min_inactivity_age_seconds`` (or the gate is disabled); ``False`` when
        it was contacted too recently or its last-contact time is indeterminate.

    """
    if policy.min_inactivity_age_seconds == 0:
        return True
    # COALESCE ladder: a valid timestamp is a non-empty ISO-8601 string (empty
    # strings are rejected by the model validator), so ``or`` selects the first
    # present bound exactly as SQL COALESCE would.
    last_contact = thought.last_accessed_at or thought.updated_at or thought.created_at
    if last_contact is None:
        return False
    age = now - parse_iso8601_to_utc(last_contact)
    return age.total_seconds() >= policy.min_inactivity_age_seconds


class LifecycleService:
    """TTL expiry, archive and restore, invalidation and hygiene for ``SqliteEngravaCore``.

    Holds only the facade reference (read live, never copied -- the
    facade's connection can be replaced at runtime, so a copied reference
    would keep reading a stale one). It declares no owned state of its own:
    the connection, the journal, the hooks, the hygiene policy and the TTL
    strategy all live on the facade and are read through ``self._core``.
    """

    def __init__(self, core: SqliteEngravaCore) -> None:
        self._core = core

    async def cleanup_expired(
        self,
        now: str | None = None,
        *,
        exclude_id: str | None = None,
    ) -> CleanupResult:
        """Body of :meth:`SqliteEngravaCore.cleanup_expired`; see its docstring."""
        # A caller's ``now`` is compared as TEXT against canonical stored
        # ``expires_at`` values, so it is put into the same canonical UTC form
        # first -- otherwise a space separator, basic format, a week date or an
        # offset would select rows by string order instead of by instant.
        # Fixed once for the whole call, so every batch judges the same instant.
        now = (
            datetime.datetime.now(datetime.UTC).isoformat()
            if now is None
            else canonical_timestamp(now)
        )

        strategy = CleanupStrategy(self._core._ttl_strategy)

        expired_count = 0
        pinned_kept_count = 0
        applied_count = 0
        vetoed_count = 0
        # ``None`` until the first batch has sampled, under the write lock,
        # whether this call owns its transaction (and so works in batches).
        batched: bool | None = None
        after_id: str | None = None
        while True:
            outcome = await self._cleanup_expired_batch(
                now=now,
                strategy=strategy,
                exclude_id=exclude_id,
                batched=batched,
                after_id=after_id,
            )
            batched = outcome.batched
            after_id = outcome.last_thought_id
            expired_count += outcome.expired_count
            pinned_kept_count += outcome.pinned_kept_count
            applied_count += outcome.applied_count
            vetoed_count += outcome.vetoed_count
            if not outcome.more:
                break

        return CleanupResult(
            expired_count=expired_count,
            strategy_applied=strategy.value,
            timestamp=now,
            pinned_kept_count=pinned_kept_count,
            applied_count=applied_count,
            vetoed_count=vetoed_count,
        )

    async def _read_cleanup_candidates(
        self, *, now: str, batched: bool, after_id: str | None
    ) -> list[aiosqlite.Row]:
        """Read the expired ``(thought_id, pinned)`` rows one cleanup batch acts on.

        Unbatched, every expired row. Batched, at most ``_CLEANUP_BATCH_SIZE`` rows
        in thought-id order past *after_id*. Call it under the write lock.
        """
        if not batched:
            cursor = await self._core._db.execute(
                "SELECT thought_id, pinned FROM thought "
                "WHERE expires_at IS NOT NULL AND expires_at <= ?",
                (now,),
            )
        elif after_id is None:
            cursor = await self._core._db.execute(
                "SELECT thought_id, pinned FROM thought "
                "WHERE expires_at IS NOT NULL AND expires_at <= ? "
                "ORDER BY thought_id LIMIT ?",
                (now, _CLEANUP_BATCH_SIZE),
            )
        else:
            cursor = await self._core._db.execute(
                "SELECT thought_id, pinned FROM thought "
                "WHERE expires_at IS NOT NULL AND expires_at <= ? AND thought_id > ? "
                "ORDER BY thought_id LIMIT ?",
                (now, after_id, _CLEANUP_BATCH_SIZE),
            )
        return list(await cursor.fetchall())

    async def _cleanup_expired_batch(
        self,
        *,
        now: str,
        strategy: CleanupStrategy,
        exclude_id: str | None,
        batched: bool | None,
        after_id: str | None,
    ) -> _CleanupBatchOutcome:
        """Read, act on and finalize one batch of :meth:`cleanup_expired`.

        When the call owns its transaction (none open on the connection, and no
        ``suspend_auto_commit`` window or enclosing write unit) it reads at most
        ``_CLEANUP_BATCH_SIZE`` candidates past *after_id* in thought-id order, and
        each batch is its own failure-atomic unit, committed and released from
        the write lock before the next. Inside a caller's transaction or window
        the one batch reads every candidate and the caller owns the commit.
        *batched* is ``None`` on the first batch, which decides it.
        """
        async with self._core._write_lock:
            # Sampled before anything below touches the connection, mirroring
            # delete_thought / _delete_thought_atomic: whether this batch is the
            # one that opened the transaction it may need to close below.
            opened_transaction = not self._core._db.in_transaction
            batched = (
                opened_transaction
                and not self._core._skip_auto_commit
                and not _SUPPRESS_NESTED_AUTO_COMMIT.get()
                if batched is None
                else batched
            )
            # Whether *anything* in this batch actually wrote — not merely
            # whether a candidate existed, and not just whether
            # ``_delete_thought_atomic`` reported ``deleted``: its "id never
            # existed" branch can still sweep real orphaned children (see
            # _DeleteAtomicResult), which is a write this batch must still
            # commit even though that one candidate reports ``deleted=False``.
            wrote_anything = False
            # Candidates this batch changed, and candidates that still exist
            # unchanged after their own archive or delete was attempted (see
            # ``CleanupResult``). A candidate gone by then is in neither.
            applied_count = 0
            vetoed_count = 0

            # The candidate read is inside the same critical section as the
            # writes below: a concurrent task extending a thought's
            # `expires_at`, or a suspended transaction exposing a value it then
            # rolls back, could otherwise land between this read and the write
            # that acts on it, and this call would archive or delete a row that
            # is no longer actually expired -- caller data loss, not merely a
            # stale read. Keyset paging (``thought_id > after_id``) means a vetoed,
            # pinned or excluded row of an earlier batch never comes back.
            expired_rows = await self._read_cleanup_candidates(
                now=now, batched=batched, after_id=after_id
            )
            expired_ids, pinned_kept_count = _split_expired_by_pinned(
                expired_rows, exclude_id=exclude_id
            )
            more = batched and len(expired_rows) >= _CLEANUP_BATCH_SIZE
            last_thought_id = str(expired_rows[-1]["thought_id"]) if expired_rows else after_id

            # The whole batch is one failure-atomic unit, via
            # _write_readback_savepoint (see update_thought for what that
            # protects against): a failed or cancelled journal append on any
            # one candidate unwinds every write this call has made so far in
            # the batch, not just that candidate's own -- a partial batch
            # commit on a later, unrelated write would otherwise publish some
            # candidates' mutations without the journal entries that document
            # them. This loop makes no nested public write of its own (each
            # candidate's own commit is deferred to the single
            # ``wrote_anything`` / ``opened_transaction`` finalization below,
            # unchanged), so nothing inside it can end the unit early.
            # ``_delete_thought_atomic`` nests inside this unit unchanged: this
            # block already opens the transaction (when one is not already
            # open) before the first candidate runs, so that call's own
            # `opened_transaction` sample sees one already open and never ends
            # it on the veto path itself.
            async with self._core._write_readback_savepoint("cleanup_expired", begin="IMMEDIATE"):
                # The unit refuses a damaged record before its first write: with
                # either strategy, and whether or not journaling hydrates it.
                await self._core._refuse_damaged_thoughts(expired_ids)
                for tid in expired_ids:
                    if strategy is CleanupStrategy.ARCHIVE:
                        before_row = (
                            await self._core._get_thought_row(tid)
                            if self._core._journal is not None
                            else None
                        )
                        changes_before = self._core._db.total_changes
                        # A row that is already ARCHIVED keeps its hygiene markers
                        # (``archived_at_cycle``, ``archived_at``): only its expiry is
                        # cleared. Hygiene garbage collection selects on those markers,
                        # so clearing them would make an expiry set to make a row go
                        # sooner make it stay. Any other row is archived with NULL
                        # markers, as the TTL contract says.
                        archive_cursor = await self._core._db.execute(
                            "UPDATE thought SET lifecycle_status = ?, expires_at = NULL, "
                            "archived_at_cycle = CASE WHEN lifecycle_status = ? "
                            "THEN archived_at_cycle ELSE NULL END, "
                            "archived_at = CASE WHEN lifecycle_status = ? "
                            "THEN archived_at ELSE NULL END, "
                            "revision = revision + 1 "
                            "WHERE thought_id = ?",
                            (
                                LifecycleStatus.ARCHIVED.value,
                                LifecycleStatus.ARCHIVED.value,
                                LifecycleStatus.ARCHIVED.value,
                                tid,
                            ),
                        )
                        # Only a row the UPDATE changed is journaled, as the hygiene
                        # archive stage does: a ``BEFORE UPDATE`` trigger that vetoes
                        # the archive with ``RAISE(IGNORE)`` leaves the row as it was
                        # and the row count at 0, and history must not record an
                        # archive that did not happen.
                        if archive_cursor.rowcount > 0:
                            applied_count += 1
                        elif await self._core._thought_exists(tid):
                            vetoed_count += 1
                        if (
                            archive_cursor.rowcount > 0
                            and self._core._journal is not None
                            and before_row is not None
                        ):
                            before = self._core._row_to_thought(before_row)
                            after = _ttl_archived_variant(before)
                            await self._core._journal.append(
                                mutation_type="UPDATE_THOUGHT",
                                target_id=tid,
                                delta={
                                    "before": before.model_dump(mode="json"),
                                    "after": after.model_dump(mode="json"),
                                },
                            )
                        # Sampled last, after the journal append -- not right
                        # after the UPDATE. Not unconditionally ``True`` either:
                        # a ``BEFORE UPDATE`` trigger can veto the archive with
                        # ``RAISE(IGNORE)``, which leaves the row untouched and
                        # makes any naive "the UPDATE ran" assumption wrong -- yet
                        # the changes the trigger made before it vetoed (an audit
                        # row, say) are not rolled back, are real writes of this
                        # iteration, and must be committed; and a comparison taken
                        # right after the UPDATE would miss the journal append that
                        # follows an archived row. Reading `total_changes` only
                        # now, after everything this iteration could have written,
                        # closes both gaps at once.
                        wrote_anything = (
                            self._core._db.total_changes > changes_before
                        ) or wrote_anything
                    else:
                        # DELETE strategy.
                        before_row = (
                            await self._core._get_thought_row(tid)
                            if self._core._journal is not None
                            else None
                        )
                        # Capture the embedding rowids before the delete drops the
                        # embedding rows; the vec0 vectors are not FK-reachable and
                        # would otherwise linger as ghosts.
                        vec_rowid = await self._core._embedding_rowid_for_thought(tid)
                        carrier_rowids = await self._core._embedding_carrier_rowids(tid)
                        # Parent delete and explicit child deletes under one
                        # savepoint — see _delete_thought_atomic for why. Its return
                        # value must be honoured, not ignored: a RAISE(IGNORE)
                        # trigger (or any future silent veto) reports False, and
                        # a purge or journal append for a parent that still
                        # exists would purge a live vector and record false
                        # history.
                        async with self._core._vector_mirror():
                            result = await self._core._delete_thought_atomic(tid)
                            if result.deleted:
                                await self._core._purge_orphan_vector(vec_rowid)
                                await self._core._purge_other_carrier_vectors(
                                    carrier_rowids, handled=vec_rowid
                                )
                        wrote_anything = result.wrote_anything or wrote_anything
                        if not result.deleted:
                            if await self._core._thought_exists(tid):
                                vetoed_count += 1
                            continue
                        applied_count += 1
                        if self._core._journal is not None and before_row is not None:
                            await self._core._journal.append(
                                mutation_type="DELETE_THOUGHT",
                                target_id=tid,
                                delta={
                                    "before": self._core._row_to_thought(before_row).model_dump(
                                        mode="json",
                                    ),
                                    "after": None,
                                },
                            )

            # `wrote_anything` stays False when every DELETE-strategy candidate
            # was vetoed (or there simply were none).
            await self._core._commit_if_written(
                wrote_anything=wrote_anything, opened_transaction=opened_transaction
            )

        return _CleanupBatchOutcome(
            expired_count=len(expired_ids),
            pinned_kept_count=pinned_kept_count,
            applied_count=applied_count,
            vetoed_count=vetoed_count,
            batched=batched,
            last_thought_id=last_thought_id,
            more=more,
        )

    async def restore_thought(
        self,
        thought_id: str,
        *,
        current_cycle: int | None = None,
        expected_revision: RevisionToken | None = None,
    ) -> ThoughtRecord:
        """Body of :meth:`SqliteEngravaCore.restore_thought`; see its docstring."""
        expectation = self._core._decode_thought_token(expected_revision, thought_id=thought_id)
        async with self._core._write_lock:
            current_row, epoch_fingerprint = await self._core._read_thought_row_for_write(
                thought_id, expectation
            )
            current = self._core._row_to_thought(current_row)

            if current.lifecycle_status is not LifecycleStatus.ARCHIVED:
                raise InvalidTransitionError(
                    entity_type="LifecycleStatus",
                    current_state=current.lifecycle_status.value,
                    target_state=LifecycleStatus.ACTIVE.value,
                )

            guarded_revision = int(current_row["revision"])
            # Pass the enum (not its value) so ``evolve`` runs the state-machine
            # transition check — the ARCHIVED -> ACTIVE edge is what makes the
            # archive reversible.
            changes: dict[str, object] = {
                "lifecycle_status": LifecycleStatus.ACTIVE,
                "archived_at_cycle": None,
                "archived_at": None,
            }
            if current_cycle is not None:
                changes["updated_cycle"] = current_cycle
            updated = current.evolve(**changes)

            columns = self._core._thought_update_columns(current, updated)
            guard, guard_params = self._core._thought_write_guard(
                thought_id, guarded_revision, epoch_fingerprint
            )
            async with self._core._write_readback_savepoint(
                "restore_thought_readback", begin="DEFERRED"
            ):
                cursor = await self._core._execute_revision_guarded_write(
                    _build_update_sql("thought", columns, guard, bump_column="revision"),
                    (*columns.values(), *guard_params),
                    operation="restore_thought",
                )
                if cursor.rowcount == 0:
                    raise StaleDataError(
                        entity_type="ThoughtRecord",
                        entity_id=thought_id,
                        expected_version=guarded_revision,
                    )

                persisted = await self._core._read_back_thought(thought_id)

                if self._core._journal is not None:
                    await self._core._journal.append(
                        mutation_type="UPDATE_THOUGHT",
                        target_id=thought_id,
                        delta={
                            "before": current.model_dump(mode="json"),
                            "after": persisted.model_dump(mode="json"),
                        },
                    )
            await self._core._maybe_commit()
        return persisted

    async def invalidate_thought(
        self,
        thought_id: str,
        valid_until: str,
        *,
        expected_revision: RevisionToken | None = None,
    ) -> ThoughtRecord:
        """Body of :meth:`SqliteEngravaCore.invalidate_thought`; see its docstring."""
        expectation = self._core._decode_thought_token(expected_revision, thought_id=thought_id)
        normalized = validate_iso8601_nullable(valid_until)
        existing_row, _ = await self._core._read_thought_row_for_write(thought_id, expectation)
        # Guard the mutation path explicitly: the invalidate write closes an
        # existing interval, so a caller cannot depend on the model validator
        # firing only at construction time. Reject a ``valid_until`` that would
        # invert the stored interval before the row is updated.
        validate_interval_ordering(existing_row["valid_from"], normalized)
        if expected_revision is None:
            return await self._core.update_thought(thought_id, valid_until=normalized)
        return await self._core.update_thought(
            thought_id, valid_until=normalized, expected_revision=expected_revision
        )

    async def invalidate_edge(
        self,
        edge_id: str,
        valid_until: str,
        *,
        expected_revision: RevisionToken | None = None,
    ) -> EdgeRecord:
        """Body of :meth:`SqliteEngravaCore.invalidate_edge`; see its docstring."""
        expectation = self._core._decode_entity_token(
            expected_revision, entity="edge", entity_id=edge_id
        )
        normalized = validate_iso8601_nullable(valid_until)
        existing_row, _ = await self._core._read_edge_row_for_write(edge_id, expectation)
        # Guard the mutation path explicitly: the invalidate write closes an
        # existing interval, so a caller cannot depend on the model validator
        # firing only at construction time. Reject a ``valid_until`` that would
        # invert the stored interval before the row is updated.
        validate_interval_ordering(existing_row["valid_from"], normalized)
        if expected_revision is None:
            return await self._core.update_edge(edge_id, valid_until=normalized)
        return await self._core.update_edge(
            edge_id, valid_until=normalized, expected_revision=expected_revision
        )

    async def run_hygiene(
        self,
        *,
        current_cycle: int | None = None,
        now: datetime.datetime | None = None,
    ) -> HygieneResult:
        """Body of :meth:`SqliteEngravaCore.run_hygiene`; see its docstring."""
        policy = self._core._hygiene_policy
        if policy is None:
            msg = (
                "run_hygiene() requires a hygiene policy: build the store via "
                "from_config with a hygiene_policy section (or pass hygiene_policy=...)."
            )
            raise RuntimeError(msg)

        if not policy.enabled:
            # ``enabled`` is a hard master switch: a disabled policy never forgets,
            # even on an explicit ``run_hygiene()`` call — the fail-safe direction
            # for a data-deleting loop. To preview or run, set ``enabled=True``
            # (and ``dry_run=True`` for a non-mutating preview).
            return HygieneResult()

        # A real pass is about to run, so a cycle is now required. Resolved after
        # the no-op guards above (a disabled/absent policy needs no cycle) and
        # never invented — ``0`` would make every record look equally fresh.
        current_cycle = self._core._require_current_cycle(current_cycle, operation="run_hygiene()")

        # The minimum-inactivity-age gate is measured against a single wall-clock
        # instant for the whole run (never ``datetime.now`` per thought) so the
        # archive set is internally consistent and, when ``now`` is injected,
        # deterministic. An injected ``now`` is normalised to UTC — a naive value
        # is treated as UTC (the domain's naive-as-UTC convention) and an aware
        # non-UTC value is converted — so both the Python age subtraction and the
        # write-time SQL cutoff (a lexicographic compare against UTC-normalised
        # timestamps) stay correct.
        now = datetime.datetime.now(datetime.UTC) if now is None else _ensure_utc(now)

        # Reads are counted in an in-process buffer and written in a batch, so a
        # thought read a moment ago can still look inactive in the stored rows. A
        # real pass writes the buffer out first, so the candidates below carry
        # every read made so far; a dry run writes nothing and drains nothing,
        # and lays the buffered reads over the stored rows instead (below), so
        # its preview is the decision a real run would take.
        if not policy.dry_run:
            await self._core.flush_access_buffer()

        candidates = await self._hygiene_candidates()
        if policy.dry_run:
            candidates = self._overlay_buffered_accesses(candidates)
        ctx = DreamingContext(current_cycle=current_cycle, total_thoughts=len(candidates))
        active_weights, flat_signals = compute_active_hygiene_weights(
            policy.signal_weights,
            candidates,
            current_cycle=current_cycle,
            access_tracking_enabled=self._core._access_tracking_enabled,
        )
        has_active_signal = any(weight > 0.0 for weight in active_weights.values())
        # Access-gate (cold-start guard): without any usage-history signal in the
        # pool, "cold" is indistinguishable from "ingested early", so recency of
        # cycle must not drive eviction alone: the score-based archive stage
        # selects nothing this run (the GC stage is not gated by this).
        has_usage_signal = has_active_usage_signal(
            candidates,
            current_cycle=current_cycle,
            access_tracking_enabled=self._core._access_tracking_enabled,
        )

        # All-flat fail-safe: an uninformative keep-score must never drive
        # eviction, so archive nothing (but a GC stage may still reap already
        # hygiene-archived thoughts whose restore window has elapsed).
        would_evict: list[EvictionReason] = []
        if has_active_signal and has_usage_signal:
            would_evict = self._select_archive_candidates(
                candidates,
                ctx=ctx,
                active_weights=active_weights,
                policy=policy,
                now=now,
                decay_multipliers=await self._hygiene_decay_multipliers(
                    candidates,
                    current_cycle=current_cycle,
                ),
            )

        if policy.dry_run:
            return HygieneResult(
                archived_count=0,
                gc_count=0,
                candidates_evaluated=len(candidates),
                dry_run=True,
                would_evict=would_evict,
                flat_signals=flat_signals,
            )

        # Archive + GC share one failure-atomic unit, not just one critical
        # section: both stages' guarded writes run under `_write_lock` (so a
        # different task's guarded write cannot land between the archive
        # stage's last write and the GC stage's first), and both run inside
        # one `_write_readback_savepoint` unit, so a failed or cancelled
        # journal append anywhere in either stage unwinds every write the
        # pass has made so far -- not just the write it failed on. A nested
        # public write inside that unit -- `retire_orphan_reflections` writes
        # through `update_thought`, whose own `_maybe_commit()` commits --
        # would otherwise release the unit's savepoint right along with it;
        # suppressing nested commits for the unit's duration (task-locally,
        # via `_SUPPRESS_NESTED_AUTO_COMMIT` -- see that ContextVar's
        # docstring for why not the instance-wide `_skip_auto_commit_depth`)
        # keeps the whole pass inside the one savepoint instead.
        async with self._core._write_lock:
            # Sampled before the unit below touches the connection, mirroring
            # delete_thought / cleanup_expired / delete_edge: whether this
            # call is the one that opened the transaction it may need to
            # close once the unit exits cleanly with nothing to commit.
            opened_transaction = not self._core._db.in_transaction

            gc_count = 0
            retired_count = 0
            gc_wrote_anything = False
            async with self._core._write_readback_savepoint("run_hygiene", begin="IMMEDIATE"):
                suppress_token = _SUPPRESS_NESTED_AUTO_COMMIT.set(True)
                try:
                    if policy.auto_gc_enabled:
                        # The GC stage hydrates its eligible set; reading it
                        # here, before the archive stage's first write, makes a
                        # damaged record refuse the whole unit. A row the archive
                        # stage archives is one it has just hydrated, so this
                        # read covers every record the GC stage can meet.
                        await self._hygiene_gc_eligible(
                            policy=policy, current_cycle=current_cycle, now=now
                        )
                    archived_count = await self._hygiene_archive(
                        would_evict, policy=policy, current_cycle=current_cycle, now=now
                    )

                    if policy.auto_gc_enabled:
                        gc_outcome = await self._hygiene_gc(
                            policy=policy, current_cycle=current_cycle, now=now
                        )
                        gc_count = gc_outcome.gc_count
                        retired_count = gc_outcome.retired_count
                        gc_wrote_anything = gc_outcome.wrote_anything
                finally:
                    # Reset before the exception (if any) leaves this block,
                    # so a nested write made by the *unwind* itself (there is
                    # none, but the invariant is the unit's, not this
                    # call's) never sees a stale suppression left behind.
                    _SUPPRESS_NESTED_AUTO_COMMIT.reset(suppress_token)

            # Finalization is decided by what survived, reported by the
            # stages themselves -- never by `self._db.total_changes`, which
            # is monotonic and still counts a write a savepoint later undid.
            # Concretely: a GC candidate silently vetoed by a `BEFORE DELETE`
            # trigger that writes an audit row and then `RAISE(IGNORE)`s
            # advances `total_changes` for that audit insert even though
            # `_delete_thought_atomic` rolls it back and reports
            # `wrote_anything=False` -- a `total_changes`-keyed finalization
            # would misread that as a surviving write and commit a caller's
            # unrelated pending work along with it.
            wrote_anything = (
                archived_count > 0 or gc_count > 0 or retired_count > 0 or gc_wrote_anything
            )
            await self._core._commit_if_written(
                wrote_anything=wrote_anything, opened_transaction=opened_transaction
            )

        return HygieneResult(
            archived_count=archived_count,
            gc_count=gc_count,
            candidates_evaluated=len(candidates),
            dry_run=False,
            would_evict=[],
            flat_signals=flat_signals,
        )

    async def _hygiene_candidates(self) -> list[ThoughtRecord]:
        """Collect the eviction candidate pool: the ACTIVE and CREATED thoughts a listing returns.

        Already-ARCHIVED and DONE thoughts are outside the candidate set (they
        are not re-processed). The per-run cap bounds the *archived* set, not
        the *considered* set, so that the coldest thoughts (not an arbitrary
        page) are the ones selected.
        Both eligible lifecycles are walked one page at a time (mirroring the
        orphan-reflection sweep), so the pool is not capped by store size. The
        frequency signal is not fed by these internal scans (access
        tracking is suppressed for hygiene's own reads by the caller when
        appropriate).

        A write between two pages can move a row onto a page already read, so
        the same thought can arrive twice; only its first occurrence is kept
        (as the orphan sweep's ``seen`` set does), so a thought is evaluated
        and counted once per pass.

        Returns:
            The candidate thoughts (ACTIVE then CREATED), each thought once.

        """
        candidates: list[ThoughtRecord] = []
        seen: set[str] = set()
        for lifecycle in (LifecycleStatus.ACTIVE, LifecycleStatus.CREATED):
            offset = 0
            while True:
                page = await self._core.list_thoughts(
                    lifecycle_status=lifecycle.value,
                    limit=_ORPHAN_SWEEP_PAGE_SIZE,
                    offset=offset,
                )
                for thought in page:
                    if thought.thought_id not in seen:
                        seen.add(thought.thought_id)
                        candidates.append(thought)
                if len(page) < _ORPHAN_SWEEP_PAGE_SIZE:
                    break
                offset += _ORPHAN_SWEEP_PAGE_SIZE
        return candidates

    def _overlay_buffered_accesses(self, candidates: list[ThoughtRecord]) -> list[ThoughtRecord]:
        """Lay the reads still waiting in the access buffer over the stored candidates.

        A flush would add each buffered ``count_delta`` to ``access_count`` and
        set ``last_accessed_at`` to the later of the stored value and the
        buffered ``last_seen``. This applies the same two changes to copies of
        the candidates, reading a snapshot of the buffer, so a dry run scores the
        thoughts as a real run would after its flush, without writing a row or
        draining a read. A store with access tracking off buffers nothing and
        gets its candidates back unchanged.

        Args:
            candidates: The candidates as stored.

        Returns:
            The candidates with the buffered reads applied; thoughts with no
            buffered read are returned as they are.

        """
        if not self._core._access_tracking_enabled:
            return candidates
        pending = self._core._access_buffer.snapshot()
        if not pending:
            return candidates
        overlaid: list[ThoughtRecord] = []
        for thought in candidates:
            entry = pending.get(thought.thought_id)
            if entry is None:
                overlaid.append(thought)
                continue
            count_delta, last_seen = entry
            stored_last = thought.last_accessed_at
            if stored_last is not None and stored_last > last_seen:
                # The same later-wins rule as the flush (canonical UTC text compares by instant).
                last_seen = stored_last
            overlaid.append(
                thought.model_copy(
                    update={
                        "access_count": thought.access_count + count_delta,
                        "last_accessed_at": last_seen,
                    }
                )
            )
        return overlaid

    async def _hygiene_decay_multipliers(
        self,
        candidates: list[ThoughtRecord],
        *,
        current_cycle: int,
    ) -> dict[str, float]:
        """Resolve the clamped decay multiplier for each candidate.

        The hygiene eviction score is ``decay_function``'s **only** call-site
        (it is never wired into search / ranking / promotion). Its return is
        clamped to ``[0.0, 1.0]`` and a non-finite value (``NaN`` / ``±inf``)
        is treated as ``1.0`` (no decay).

        Args:
            candidates: The candidate pool.
            current_cycle: The current cycle (elapsed cycles are measured from
                each thought's ``updated_cycle``).

        Returns:
            A mapping of ``thought_id`` to its clamped decay multiplier.

        """
        multipliers: dict[str, float] = {}
        for thought in candidates:
            elapsed = max(0, current_cycle - thought.updated_cycle)
            raw = await self._core._hooks.decay_function(thought, elapsed)
            multipliers[thought.thought_id] = _clamp_decay(raw)
        return multipliers

    def _select_archive_candidates(
        self,
        candidates: list[ThoughtRecord],
        *,
        ctx: DreamingContext,
        active_weights: dict[str, float],
        policy: HygienePolicyConfig,
        now: datetime.datetime,
        decay_multipliers: dict[str, float],
    ) -> list[EvictionReason]:
        """Score candidates and pick the deterministic, capped archive set.

        For each candidate not excluded below, computes ``keep_score`` (weighted
        sum over the active signals) and ``eviction_score = keep_score * decay``,
        and keeps those strictly below ``eviction_threshold``. The survivors are
        ordered ``eviction_score ASC, updated_cycle ASC, thought_id ASC``
        (lowest-value, oldest, id tiebreak) and truncated to
        ``max_evictions_per_run``.

        Protected thoughts (``pinned`` or a priority in ``protected_priorities``)
        and thoughts inside the minimum-inactivity-age window
        (:func:`_hygiene_inactive_enough`) are excluded up front and never scored
        into the archive set.

        Args:
            candidates: The candidate pool.
            ctx: The scoring context.
            active_weights: The redistributed per-signal weights for this run.
            policy: The active hygiene policy.
            now: The run's wall-clock instant for the minimum-inactivity-age gate.
            decay_multipliers: Per-thought clamped decay multipliers.

        Returns:
            The ordered, capped list of :class:`EvictionReason` for the thoughts
            to archive.

        """
        scored: list[tuple[float, int, str, EvictionReason]] = []
        for thought in candidates:
            if _hygiene_protected(thought, policy):
                continue
            if not _hygiene_inactive_enough(thought, policy, now):
                # Minimum-inactivity-age gate: a thought contacted within the last
                # ``min_inactivity_age_seconds`` (or with no known last-contact
                # time) is protected, exactly like a pinned / protected-priority row.
                continue
            keep_score, per_signal = compute_keep_score(thought, ctx, active_weights)
            decay = decay_multipliers[thought.thought_id]
            eviction_score = keep_score * decay
            if eviction_score >= policy.eviction_threshold:
                continue
            reason = EvictionReason(
                thought_id=thought.thought_id,
                keep_score=keep_score,
                eviction_score=eviction_score,
                decay_multiplier=decay,
                threshold=policy.eviction_threshold,
                signals=per_signal,
            )
            scored.append((eviction_score, thought.updated_cycle, thought.thought_id, reason))

        scored.sort(key=lambda item: (item[0], item[1], item[2]))
        return [reason for *_, reason in scored[: policy.max_evictions_per_run]]

    async def _hygiene_archive(
        self,
        to_archive: list[EvictionReason],
        *,
        policy: HygienePolicyConfig,
        current_cycle: int,
        now: datetime.datetime,
    ) -> int:
        """Archive the selected thoughts (Stage 1 — reversible, journaled).

        **Write-lock classification: under the lock via its caller.** Called
        only from ``run_hygiene``, which holds ``_write_lock`` around both
        this call and ``_hygiene_gc``'s.

        Flips each thought ``* -> ARCHIVED`` via the existing archive mechanism
        — a **direct lifecycle write**, exactly as TTL archival does in
        :meth:`cleanup_expired` (an ``UPDATE`` of ``lifecycle_status`` /
        ``expires_at``, not an ``evolve`` transition). Using the direct write is
        deliberate: it lets a ``CREATED`` thought be archived even though the
        lifecycle state machine only permits ``CREATED -> ACTIVE`` (hygiene's
        eligible candidate set is ACTIVE **and** CREATED), matching how TTL archival flips
        any expired row regardless of its current state. The write also stamps
        ``archived_at_cycle = current_cycle`` and the wall-clock
        ``archived_at = now`` (the two hygiene-archival markers, cleared together
        on restore) and clears ``expires_at`` so the thought is no longer subject
        to TTL. The hygiene loop is the only archival flow that *stamps*
        ``archived_at`` (and ``archived_at_cycle``): TTL archival
        (:meth:`cleanup_expired`) actively clears both back to ``NULL`` on a row it
        archives (a row that is already archived keeps both), and a
        never-hygiene-archived row keeps them ``NULL``, so ``archived_at_cycle IS
        NOT NULL`` marks exactly a row whose *current* archival was performed by
        hygiene. Like every model field, both markers are still writable through a
        raw :meth:`update_thought`; that low-level path does not manage them, so
        prefer :meth:`restore_thought` / the hygiene and TTL flows.

        **The write also bumps ``revision`` (while the result fits a signed
        64-bit integer), but does not enforce it.** Hygiene
        must not be defeated by a caller holding a stale read — it archives
        unconditionally (subject only to the predicate guard above, which is
        about *protection*, not staleness) — but a caller's own token for this
        row must not survive an archival it did not cause, since the row's
        lifecycle just changed underneath it. Bumping (without checking)
        ``revision`` achieves both at once.

        The mutation is recorded as an ordinary ``UPDATE_THOUGHT`` journal entry
        -- **not a mutation type of its own** -- with the forgetting rationale nested in the
        delta under ``eviction_reason`` so the decision is reconstructable and
        stays ``verify_journal``-covered. The journal ``after`` is reconstructed
        with :meth:`ThoughtRecord._evolve_unchecked` (as TTL archival does),
        which skips the state-machine check: the archival SQL has already
        written the row, and a ``CREATED`` thought is archivable here though the
        transition table does not let it move to ``ARCHIVED``.

        Args:
            to_archive: The eviction reasons chosen by
                :meth:`_select_archive_candidates`, already ordered and capped.
            policy: The active hygiene policy — used for the write-time protection
                and minimum-inactivity-age re-checks (a thought pinned /
                re-prioritised / read after selection).
            current_cycle: The cycle stamped into ``archived_at_cycle``.
            now: The run's wall-clock instant — used both for the
                minimum-inactivity-age re-check (the same instant selection used)
                and as the value stamped into ``archived_at`` (``now.isoformat()``,
                a UTC-normalised ISO-8601 string) so the GC stage can compare it
                lexicographically against its cutoff.

        Returns:
            The number of thoughts actually archived.

        """
        # Wall-clock cutoff for the atomic write-time inactivity guard: a row is
        # archivable only if its last contact (COALESCE ladder) is at or before
        # this instant. Computed once — ``now`` and the policy are fixed for the
        # run. ``None`` when the gate is disabled (``min_inactivity_age_seconds``
        # of ``0``), mirroring :func:`_hygiene_inactive_enough`.
        inactivity_cutoff_iso: str | None = None
        if policy.min_inactivity_age_seconds > 0:
            inactivity_cutoff_iso = (
                now - datetime.timedelta(seconds=policy.min_inactivity_age_seconds)
            ).isoformat()

        # The wall-clock archival stamp, written once for the whole run: a
        # UTC-normalised ISO-8601 string (``now`` is UTC-aware) so the GC stage
        # can compare ``archived_at`` lexicographically against its cutoff.
        archived_at_iso = now.isoformat()

        archived = 0
        for reason in to_archive:
            before_row = await self._core._get_thought_row(reason.thought_id)
            if before_row is None:
                continue
            before = self._core._row_to_thought(before_row)
            if (
                _hygiene_protected(before, policy)
                or not _hygiene_inactive_enough(before, policy, now)
                or before.lifecycle_status
                not in (
                    LifecycleStatus.ACTIVE,
                    LifecycleStatus.CREATED,
                )
            ):
                # Time-of-check re-check on the freshly re-fetched row: a thought
                # pinned, raised to a protected priority, *read* between selection
                # and here (its ``last_accessed_at`` bumped back inside the
                # inactivity window), or already transitioned is skipped. The
                # UPDATE below re-asserts the protection/lifecycle predicate
                # atomically; the inactivity guard is enforced here on the fresh row.
                continue
            # Predicate-guarded write: the WHERE re-checks candidate lifecycle +
            # unprotected + inactive-enough at write time, so even a pin /
            # re-prioritise / read (``last_accessed_at`` bump) landing between the
            # check above and this UPDATE cannot archive a now-protected thought
            # (closes the TOCTOU fully; ``rowcount == 0`` ⇒ raced, skip).
            update_params: list[object] = [
                LifecycleStatus.ARCHIVED.value,
                current_cycle,
                archived_at_iso,
                reason.thought_id,
                LifecycleStatus.ACTIVE.value,
                LifecycleStatus.CREATED.value,
            ]
            priority_guard = ""
            if policy.protected_priorities:
                # One bound value whatever the list's length: the whole list as a JSON array.
                priority_guard = " AND priority NOT IN (SELECT value FROM json_each(?))"
                update_params.append(json.dumps(list(policy.protected_priorities)))
            inactivity_guard = ""
            if inactivity_cutoff_iso is not None:
                # Same lexicographic ordering of UTC-normalised ISO-8601 the model
                # relies on for TEXT time comparisons. All-NULL COALESCE is NULL,
                # so ``NULL <= ?`` is untrue and the row is skipped — the fail-closed
                # branch, consistent with the Python re-check above.
                inactivity_guard = " AND COALESCE(last_accessed_at, updated_at, created_at) <= ?"
                update_params.append(inactivity_cutoff_iso)
            cursor = await self._core._db.execute(
                "UPDATE thought SET lifecycle_status = ?, "  # noqa: S608 - interpolation is only ``?`` placeholders
                "expires_at = NULL, archived_at_cycle = ?, archived_at = ?, "
                "revision = revision + 1 "
                "WHERE thought_id = ? AND lifecycle_status IN (?, ?) AND pinned = 0"
                + priority_guard
                + inactivity_guard,
                update_params,
            )
            if cursor.rowcount <= 0:
                continue
            archived += 1
            if self._core._journal is not None:
                after = before._evolve_unchecked(  # archival variant
                    lifecycle_status=LifecycleStatus.ARCHIVED,
                    expires_at=None,
                    archived_at_cycle=current_cycle,
                    archived_at=archived_at_iso,
                )
                await self._core._journal.append(
                    mutation_type="UPDATE_THOUGHT",
                    target_id=reason.thought_id,
                    delta={
                        "before": before.model_dump(mode="json"),
                        "after": after.model_dump(mode="json"),
                        "eviction_reason": reason.to_delta(),
                    },
                )
        return archived

    async def _hygiene_gc(
        self,
        *,
        policy: HygienePolicyConfig,
        current_cycle: int,
        now: datetime.datetime,
    ) -> _HygieneGcOutcome:
        """Physically delete hygiene-archived thoughts past both restore windows.

        **Write-lock classification: under the lock via its caller.** Called
        only from ``run_hygiene``, which holds ``_write_lock`` around both
        ``_hygiene_archive``'s call and this one. Its own call to
        ``retire_orphan_reflections`` (which writes via ``update_thought``)
        is reentrant-safe on the same task for the same reason.

        **Reports what it did, not just the delete count.** ``run_hygiene``
        decides whether its unit has anything to commit from what actually
        survived, not from a per-call count alone — a retirement can be the
        only surviving write in an otherwise-empty pass, and a vetoed
        delete's own trigger-driven write must not count even though
        ``self._db.total_changes`` would still show it. The returned
        :class:`_HygieneGcOutcome` carries the retirement count and the
        per-candidate ``wrote_anything`` signal alongside the delete count for
        exactly that decision; ``run_hygiene`` still reports only the delete
        count on the public :class:`~engrava.infrastructure.sqlite.hygiene.HygieneResult`.

        Stage 2 — runs only when ``auto_gc_enabled``. A thought is GC-eligible
        only when it was archived **by hygiene** (``archived_at_cycle IS NOT
        NULL``), **both** restore windows have elapsed — the cycle window
        (``current_cycle - archived_at_cycle >= gc_min_archive_age_cycles``)
        **and** the wall-clock window
        (``archived_at <= now - gc_restore_window_seconds``) — and it is not
        protected (``pinned`` or a protected priority). The eligible set is
        ordered ``archived_at_cycle ASC, thought_id ASC`` (oldest-archived first)
        and truncated to ``max_evictions_per_run``.

        The stage runs the **orphan-reflection sweep** once before any delete, then
        per thought the **cascade delete -> vec0 vector purge**: the sweep retires
        unprotected orphan REFLECTIONs (see ``retire_orphan_reflections``), the cascade drops
        FK-reachable edges / embeddings / actions, and the vec0 vector (outside the
        FK) is purged explicitly. The
        delete is recorded as an ordinary ``DELETE_THOUGHT`` journal entry with a
        full ``before`` snapshot — GC reclaims the live working set, it does not
        erase the content from the append-only journal.

        **Each delete also retires the REFLECTIONs the thought fed.** The
        ``ACTIVE`` REFLECTIONs consolidated from the deleted thought that are not
        pinned or protected are archived inside the delete's own unit (see
        :meth:`SqliteEngravaCore._delete_thought_atomic`), even while their other
        sources are live. A trigger that refuses such a retirement keeps the
        thought: the delete reports ``deleted=False`` and ``gc_count`` does not
        count it. The sweep above is separate: it runs before any delete, counts
        in ``retired_count``, and its retirements stay when every delete is
        vetoed.

        Args:
            policy: The active hygiene policy (windows, cap, protected priorities).
            current_cycle: The current cycle (drives the cycle-window check).
            now: The run's wall-clock instant (drives the wall-clock-window
                cutoff), injected once per run so the eligible set is
                deterministic.

        Returns:
            A :class:`_HygieneGcOutcome` with the number of thoughts
            physically deleted, the number of orphan REFLECTIONs retired, and
            whether any candidate's own delete wrote something even where it
            did not count toward the delete total.

        """
        eligible = await self._hygiene_gc_eligible(
            policy=policy, current_cycle=current_cycle, now=now
        )
        if not eligible:
            return _HygieneGcOutcome(gc_count=0, retired_count=0, wrote_anything=False)

        # Retire orphan REFLECTIONs *before* any delete so an unprotected synthesis
        # never outlives its whole source cluster with a dangling edge.
        retired_count = await self._core.retire_orphan_reflections()

        gc_count = 0
        wrote_anything = False
        for thought in eligible:
            before_row = await self._core._get_thought_row(thought.thought_id)
            if before_row is None:
                continue
            vec_rowid = await self._core._embedding_rowid_for_thought(thought.thought_id)
            carrier_rowids = await self._core._embedding_carrier_rowids(thought.thought_id)
            # Parent delete and explicit child deletes under one savepoint —
            # see _delete_thought_atomic for why. Its own ``wrote_anything``
            # is folded in unconditionally (mirroring cleanup_expired's
            # DELETE-strategy loop), not gated on ``deleted``: a candidate a
            # trigger silently vetoes reports ``wrote_anything=False`` here
            # (its own savepoint rolled the veto's own writes back too), but
            # a future orphan-sweep-only case reporting ``True`` here must
            # still count as a surviving write for run_hygiene's own
            # finalization, even though it does not advance ``gc_count``.
            async with self._core._vector_mirror():
                result = await self._core._delete_thought_atomic(thought.thought_id)
                if result.deleted:
                    await self._core._purge_orphan_vector(vec_rowid)
                    await self._core._purge_other_carrier_vectors(carrier_rowids, handled=vec_rowid)
            wrote_anything = result.wrote_anything or wrote_anything
            if not result.deleted:
                continue
            gc_count += 1
            if self._core._journal is not None:
                await self._core._journal.append(
                    mutation_type="DELETE_THOUGHT",
                    target_id=thought.thought_id,
                    delta={
                        "before": self._core._row_to_thought(before_row).model_dump(mode="json"),
                        "after": None,
                        "eviction_reason": {
                            "mechanism": "hygiene",
                            "stage": "gc",
                            "archived_at_cycle": thought.archived_at_cycle,
                            "gc_min_archive_age_cycles": policy.gc_min_archive_age_cycles,
                            "archived_at": thought.archived_at,
                            "gc_restore_window_seconds": policy.gc_restore_window_seconds,
                        },
                    },
                )
        return _HygieneGcOutcome(
            gc_count=gc_count, retired_count=retired_count, wrote_anything=wrote_anything
        )

    async def _hygiene_gc_eligible(
        self,
        *,
        policy: HygienePolicyConfig,
        current_cycle: int,
        now: datetime.datetime,
    ) -> list[ThoughtRecord]:
        """Resolve the deterministic, capped GC-eligible set.

        Selects ARCHIVED thoughts that hygiene archived (``archived_at_cycle IS
        NOT NULL``) for which **both** restore windows have elapsed, excluding
        protected thoughts, ordered ``archived_at_cycle ASC, thought_id ASC`` and
        capped at ``max_evictions_per_run``:

        * **Cycle window** — ``archived_at_cycle <= current_cycle -
          gc_min_archive_age_cycles`` (computed off the explicit
          ``archived_at_cycle`` column, so a thought archived by any other path,
          whose ``archived_at_cycle`` is ``NULL``, is structurally excluded).
        * **Wall-clock window** — when ``gc_restore_window_seconds > 0``, the row
          must additionally satisfy ``archived_at IS NOT NULL AND archived_at <=
          now - gc_restore_window_seconds`` (a lexicographic ISO-8601 compare,
          valid on the UTC-normalised timestamps this module writes). This
          predicate **fails closed** for a hygiene-archived row with
          ``archived_at IS NULL`` (archived before the column existed): its
          real-time age is unknowable, so the irreversible stage never reaps it.
          Setting ``gc_restore_window_seconds = 0`` omits this predicate entirely
          (cycle-only).

        Requiring the **additional** window can only ever *shrink* the eligible
        **candidate** pool (the monotone-safe property): before the cap, the set
        of rows passing both windows is a subset of the ``gc_restore_window_seconds
        = 0`` (cycle-only) candidate set. When ``max_evictions_per_run`` does not
        bind, the returned set is likewise a subset. Under a **binding** cap the
        deterministic ``ORDER BY … LIMIT`` top-N may instead reap a *different*
        genuinely-eligible row (one that a freed young/legacy slot lets surface) —
        a benign rate-limit reshuffle, never a row that fails either window. The
        per-candidate safety invariant (nothing is reaped that is not past each active
        window) holds; the whole-set subset relation holds when the cap is
        non-binding, exactly mirroring the archive-stage minimum-inactivity gate.

        Args:
            policy: The active hygiene policy.
            current_cycle: The current cycle (drives the cycle window).
            now: The run's wall-clock instant (drives the wall-clock window
                cutoff). A timezone-aware UTC ``datetime``.

        Returns:
            The GC-eligible thoughts in delete order.

        """
        max_archived_cycle = current_cycle - policy.gc_min_archive_age_cycles
        # Exclude protected rows in SQL so the LIMIT is spent on genuinely
        # reap-eligible thoughts — a protected hygiene-archived row (archived,
        # then later pinned / raised to a protected priority) must not consume a
        # cap slot and starve younger eligible rows. The Python re-check below
        # stays as defence-in-depth.
        params: list[object] = [LifecycleStatus.ARCHIVED.value, max_archived_cycle]
        # Cycle-axis restore window. ``archived_at_cycle`` is set by the hygiene
        # archive stage only, so ``archived_at_cycle IS NOT NULL`` is redundant
        # against ordinary data — the comparison beside it already rejects a
        # NULL row. It stays explicit because it is what keeps a TTL- or
        # manually-archived row (``archived_at_cycle IS NULL``) excluded if the
        # comparison is ever rewritten into a NULL-tolerant form (e.g.
        # ``COALESCE(archived_at_cycle, 0) <= ?``), which the method's contract
        # forbids reaping.
        # Wall-clock restore window (in addition to the cycle window). When
        # disabled (``gc_restore_window_seconds == 0``) the predicate is omitted,
        # so a hygiene-archived row with ``archived_at IS NULL`` stays cycle-only
        # eligible (the operator opted back into the cycle-only rule);
        # when active, ``archived_at IS NOT NULL`` makes a NULL-stamped legacy row
        # fail closed.
        wall_clock_clause = ""
        if policy.gc_restore_window_seconds > 0:
            max_archived_at_iso = (
                now - datetime.timedelta(seconds=policy.gc_restore_window_seconds)
            ).isoformat()
            wall_clock_clause = "  AND archived_at IS NOT NULL AND archived_at <= ? "
            params.append(max_archived_at_iso)
        priority_clause = ""
        if policy.protected_priorities:
            # One bound value whatever the list's length: the whole list as a JSON array.
            priority_clause = "  AND priority NOT IN (SELECT value FROM json_each(?)) "
            params.append(json.dumps(list(policy.protected_priorities)))
        params.append(policy.max_evictions_per_run)
        columns = await self._core._candidate_select_list()
        cursor = await self._core._db.execute(
            f"SELECT {columns} FROM thought "  # noqa: S608 - columns come from the schema; the rest is ``?`` placeholders
            "WHERE lifecycle_status = ? "
            "  AND archived_at_cycle IS NOT NULL "
            "  AND archived_at_cycle <= ? "
            "  AND pinned = 0 "
            f"{wall_clock_clause}"
            f"{priority_clause}"
            "ORDER BY archived_at_cycle ASC, thought_id ASC "
            "LIMIT ?",
            params,
        )
        rows = await cursor.fetchall()
        eligible: list[ThoughtRecord] = []
        for row in rows:
            thought = self._core._row_to_thought(row)
            if _hygiene_protected(thought, policy):
                continue
            eligible.append(thought)
        return eligible

    async def retire_orphan_reflections(self) -> int:
        """Body of :meth:`SqliteEngravaCore.retire_orphan_reflections`; see its docstring."""
        policy = self._core._hygiene_policy
        if policy is None:
            # Deferred import: the config module imports this one, so a
            # module-scope import would be circular (mirrors the same pattern
            # in __init__ for the same reason).
            from engrava.config import (  # noqa: PLC0415
                HygienePolicyConfig as _HygienePolicyConfig,
            )

            policy = _HygienePolicyConfig()

        # Phase 1 — collect the id of each record ``list_thoughts`` returns for the
        # unexpired ACTIVE REFLECTIONs, page by page. Collected before any retirement
        # so the sweep's own writes do not shift later pages (see the
        # collect-then-retire note above).
        candidate_ids: list[str] = []
        seen: set[str] = set()
        offset = 0
        while True:
            page = await self._core.list_thoughts(
                thought_type=ThoughtType.REFLECTION.value,
                lifecycle_status=LifecycleStatus.ACTIVE.value,
                limit=_ORPHAN_SWEEP_PAGE_SIZE,
                offset=offset,
            )
            for reflection in page:
                if reflection.thought_id not in seen:
                    seen.add(reflection.thought_id)
                    candidate_ids.append(reflection.thought_id)
            if len(page) < _ORPHAN_SWEEP_PAGE_SIZE:
                # Stop at the first short page.
                break
            offset += _ORPHAN_SWEEP_PAGE_SIZE

        # Phase 1b: read what Phase 2 will read, before its first write. Phase 1
        # hydrated every candidate REFLECTION (a damaged one raised there); this reads
        # each one's scope and the scope of every source it was consolidated from, which
        # Phase 2 decodes again, so a damaged source refuses the sweep before it has
        # archived anything. Phase 2 reads them again because an earlier archive in the
        # same sweep can change a later REFLECTION's sources (a REFLECTION may
        # summarise another), so its decision must see the current state.
        await self._core._refuse_damaged_scope_documents(candidate_ids)

        # Phase 2 — retire orphans. Safe to mutate now that the full candidate
        # set is materialised.
        retired = 0
        for reflection_id in candidate_ids:
            if await self._is_retirable_orphan(reflection_id, policy):
                await self._core.update_thought(
                    reflection_id,
                    lifecycle_status=LifecycleStatus.ARCHIVED,
                )
                retired += 1

        return retired

    async def _is_retirable_orphan(self, reflection_id: str, policy: HygienePolicyConfig) -> bool:
        """Decide whether one candidate REFLECTION should be retired right now.

        Called by :meth:`retire_orphan_reflections`, which stays within the
        linter's complexity budget this way; it carries every check that
        method documents: the 100%-no-live-source rule, the
        dreaming-sourced deleted-edges rule, and the protection check -- see
        that method's docstring for the full rationale of each.

        Args:
            reflection_id: The candidate REFLECTION id.
            policy: The active hygiene policy (for the protection check).

        Returns:
            ``True`` if this candidate should be retired now. ``False`` for a
            REFLECTION that is no longer ``ACTIVE`` when it is re-read (another
            writer archived it, or moved it to ``CREATED`` or ``DONE``, after
            Phase 1 collected it): there is nothing left to retire.

        """
        sources = await self._core._consolidated_member_scope_states(reflection_id)

        if sources:
            # Require 100% of the resolvable sources to be dead. A source is live
            # only while it is ACTIVE *and* in the REFLECTION's own scope: one that
            # moved to another scope no longer sits in the synthesis it feeds. The
            # common case (a live source) exits here on one read of the sources
            # and one of the REFLECTION's scope, with no extra row fetch.
            reflection_scope = await self._core._scope_key_of_thought_id(reflection_id)
            if reflection_scope is None:
                # Deleted by a concurrent task since Phase 1.
                return False
            if any(
                status == LifecycleStatus.ACTIVE.value and scope == reflection_scope
                for _member_id, status, scope in sources
            ):
                return False
            row = await self._core._get_thought_row(reflection_id)
            if row is None:
                # Retired or deleted by a concurrent task since Phase 1.
                return False
            thought = self._core._row_to_thought(row)
        else:
            # No resolvable CONSOLIDATED_FROM edge. The row is fetched here
            # (rather than deferred) because ``source_type`` itself decides
            # orphaned-ness in this branch -- see the deleted-sources guard
            # in the caller's docstring.
            row = await self._core._get_thought_row(reflection_id)
            if row is None:
                return False
            thought = self._core._row_to_thought(row)
            if thought.source_type != KnowledgeSource.DREAMING:
                # Not dreaming-sourced -- left alone, as a zero-edge
                # all-non-ACTIVE rule would otherwise wrongly retire a
                # caller-created REFLECTION too.
                return False

        # Re-fetched row (not the Phase 1 listing) so a change that landed after
        # Phase 1 is still honoured at the moment this candidate is actually
        # acted on -- the same re-check discipline the hygiene archive/GC stages
        # apply at their own write time. A REFLECTION another writer archived or
        # moved off ACTIVE is skipped (retiring it would be an invalid
        # transition and would abort the sweep), and so is a pin or priority
        # raise.
        return thought.lifecycle_status is LifecycleStatus.ACTIVE and not _hygiene_protected(
            thought, policy
        )
