"""SqliteVecSearchBackend — KNN vector search via sqlite-vec.

Drop-in replacement for the brute-force numpy cosine similarity search
in ``SqliteEngravaCore``.  When ``sqlite-vec`` is installed and its
extension is loaded, ``search_similar()`` delegates to the ``vec0``
virtual table for k-nearest-neighbour queries.  In the pinned
``sqlite-vec`` 0.1.x line ``vec0`` performs an exhaustive scan over a
compact, chunked columnar store of the vectors — faster and more
memory-efficient than the Python brute-force path, but **not** an
approximate / sub-linear index (no ANN guarantee at this version).

If sqlite-vec is unavailable at runtime the store falls back to the
existing numpy implementation — no crash, just a warning log.
"""

from __future__ import annotations

import contextlib
import logging
import sqlite3
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Final

from engrava.config_validation import require_positive_int
from engrava.domain.exceptions import CorruptRecordError, WriteContentionError
from engrava.infrastructure.exception_text import _describe_for_log, _frame_only_stack
from engrava.infrastructure.sqlite.contention import (
    VECTOR_INDEX_REBUILD_STEP,
    VECTOR_INDEX_SETUP_STEP,
    ContentionBudget,
    is_busy_error,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterable, Sequence

    import aiosqlite

logger = logging.getLogger(__name__)

#: ``_metadata`` key of the counter the triggers on ``embedding`` keep: one per
#: insert, update or delete of an ``embedding`` row, whoever makes it.
_EMBEDDING_GENERATION_KEY: Final = "embedding_generation"

#: ``_metadata`` key of the counter this backend keeps: one per change it
#: mirrored into the ``embedding_vec`` table. The index is current exactly when
#: the table exists and this value equals the one above.
_VECTOR_INDEX_GENERATION_KEY: Final = "vector_index_generation"

#: The value of ``vector_index_generation`` for an index that is not filled. A count
#: can never be negative, so it never equals ``embedding_generation``.
_INDEX_NOT_CURRENT: Final = -1

#: Rows read, and written with one ``executemany``, per batch while the index is
#: filled.
_SYNC_BATCH_SIZE: Final = 1000

#: Settles the mirrored-change count at the end of a mirror window, in one statement, from the
#: change count itself. It acts only when the mirrored count still equals the change count the
#: window began with (the index was current). Then, when the change count rose by exactly the
#: number of changes the window mirrored, the mirrored count is set to the change count; when
#: it rose by less, the index changed more than the table did and the mirrored count is set to
#: -1, so that nothing reads it as current; when it rose by more, something else also changed
#: the table, and the mirrored count is left behind. The value written is never above the change
#: count. Parameters, by name: the two keys, the change count at the window's start and the
#: change count it should have reached.
_SETTLE_WINDOW_SQL: Final = (
    "UPDATE _metadata SET value = CASE "
    "WHEN CAST((SELECT value FROM _metadata WHERE key = :changes_key) AS INTEGER) = :target "
    "THEN (SELECT value FROM _metadata WHERE key = :changes_key) "
    "WHEN CAST((SELECT value FROM _metadata WHERE key = :changes_key) AS INTEGER) < :target "
    "THEN :not_current "
    "ELSE value END "
    "WHERE key = :mirrored_key AND CAST(value AS INTEGER) = :before"
)

#: The search of a tracked backend: the two counts, the nearest rowids with their
#: distances and the live thought that owns each rowid, in one statement. ``g`` always
#: has one row, so the counts come back even when the index finds nothing. Parameters,
#: in order: the two counter keys, the query vector and ``k``.
_SEARCH_SQL: Final = (
    "WITH g AS ("
    "  SELECT (SELECT value FROM _metadata WHERE key = ?) AS e,"
    "         (SELECT value FROM _metadata WHERE key = ?) AS v"
    "), knn AS ("
    "  SELECT rowid, distance FROM embedding_vec WHERE embedding MATCH ? AND k = ?"
    ") "
    "SELECT g.e, g.v, t.thought_id, knn.distance "
    "FROM g LEFT JOIN knn ON 1 "
    "LEFT JOIN embedding em ON em.rowid = knn.rowid AND em.owner_type = 'THOUGHT' "
    "LEFT JOIN thought t ON t.thought_id = em.owner_id "
    "ORDER BY knn.distance"
)

#: The search of an untracked backend: the nearest rowids with their distances and the
#: live thought that owns each rowid, in one statement that reads nothing else. It names
#: no ``_metadata`` table, which a schema older than core-5 does not have. Parameters, in
#: order: the query vector and ``k``.
_UNTRACKED_SEARCH_SQL: Final = (
    "WITH knn AS ("
    "  SELECT rowid, distance FROM embedding_vec WHERE embedding MATCH ? AND k = ?"
    ") "
    "SELECT t.thought_id, knn.distance "
    "FROM knn "
    "LEFT JOIN embedding em ON em.rowid = knn.rowid AND em.owner_type = 'THOUGHT' "
    "LEFT JOIN thought t ON t.thought_id = em.owner_id "
    "ORDER BY knn.distance"
)


@dataclass(slots=True)
class _MirrorWindow:
    """The changes a tracked backend mirrored since a write unit began.

    Attributes:
        changes_before: The change count of ``embedding`` when the window opened, or ``None``
            when the database carries no such count.
        mirrored: How many changes to ``embedding`` the backend has mirrored since.

    """

    changes_before: int | None
    mirrored: int = 0


class RankedWindow(list[tuple[str, float]]):
    """The ranked hits of one sqlite-vec statement and whether its window was exhausted.

    A list in every respect: it holds the ``(thought_id, similarity)`` pairs of
    :meth:`SqliteVecSearchBackend.search`, best first, and equals the plain list of the same
    pairs. What it adds is a fact the pairs cannot show, because ranking has already dropped
    the hits that have no live owner and those the threshold rejects.

    Attributes:
        exhausted: ``True`` when no nearest neighbour outside the statement's window can pass
            the threshold: the statement returned fewer rows than it was asked for, so the
            index holds nothing more, or the threshold rejected the window's farthest row, so
            it rejects every row beyond it. ``False`` when the window was full, and a row
            beyond it may still have been a hit.

    """

    __slots__ = ("exhausted",)

    exhausted: bool

    def __init__(self, hits: Iterable[tuple[str, float]], *, exhausted: bool) -> None:
        super().__init__(hits)
        self.exhausted = exhausted


class SqliteVecSearchBackend:
    """KNN vector search backend backed by a ``vec0`` virtual table.

    Lifecycle:
        1. ``ensure_index(db, dimension)`` — creates the virtual table.
        2. ``sync_embeddings(db)`` — backfills existing rows.
        3. ``search(db, query_vector, ...)`` — runs k-nearest-neighbour queries.

    Its durable state is kept in SQLite. In memory it holds the ``dimension``,
    the ``tracked`` flag and, in tracked mode, the mirror window of the write
    unit in progress (see :meth:`mirror_window`), so one instance serves one
    store and its connection: do not share it between stores or connections.

    **Tracked mode.** The ``embedding`` table carries a counter of every change
    made to it (``embedding_generation``, kept by triggers). A tracked backend
    keeps a second one, ``vector_index_generation``. The index is current exactly
    when the two are equal; a change made without this backend (a write on the
    NumPy backend, SQL from outside) leaves the second behind. The second count is
    never set by adding to it. A write unit that mirrors changes brackets them in
    :meth:`mirror_window`, which reads the first count when the unit begins and, when
    it ends, sets the second to the first only if the index was current when the unit
    began and the first rose by exactly the number of changes the unit mirrored. If
    the first rose by more (a trigger of the caller's changed the table too), the
    second is left behind; if by less (a mirrored change the table never took), the
    second is set to -1. The second is never written above the first. A backend that
    is not tracked, which is what a direct construction gives, counts nothing and
    writes no counter. The store class that keeps every one of its write
    paths mirrored turns tracking on; nothing else should.

    Args:
        dimension: Embedding vector length (e.g. 384 for MiniLM). Must be a
            positive integer.
        tracked: Whether this backend counts the changes it mirrors.

    Raises:
        ConfigError: If *dimension* is not a positive integer.

    """

    def __init__(self, dimension: int, *, tracked: bool = False) -> None:
        # The dimension is interpolated into the ``vec0`` table declaration.
        # DDL cannot be parameterised, ``int`` is subclassable, and
        # ``__format__`` is overridable — so a caller's object reaching the
        # f-string writes its own text into the schema. Decode it here into an
        # exact ``int`` this object owns: the class is a public export and is
        # constructed directly as well as from a config, so it validates at its
        # own boundary instead of assuming an earlier one did.
        self._dimension = require_positive_int(dimension, "SqliteVecSearchBackend.dimension")
        self._tracked = tracked
        self._window: _MirrorWindow | None = None

    @property
    def dimension(self) -> int:
        """Return the configured embedding dimension.

        Returns:
            The vector dimension as an integer.

        """
        return self._dimension

    @property
    def tracked(self) -> bool:
        """Return whether this backend counts the changes it mirrors.

        Returns:
            ``True`` for a tracked backend.

        """
        return self._tracked

    async def ensure_index(self, db: aiosqlite.Connection) -> None:
        """Create the ``embedding_vec`` virtual table if it does not exist.

        Uses cosine distance metric so that results are consistent with
        the numpy cosine-similarity backend.

        A tracked backend never lets the new table read as current before it is
        filled: the same transaction that creates it sets the mirrored-change
        count to -1, which no count equals. That transaction is the caller's when
        one is open, and the call commits nothing then; otherwise the call opens
        one and commits it itself, with both statements inside. A table that
        already exists is left as it is. An untracked backend creates the table
        and commits.

        Args:
            db: Active database connection with sqlite-vec loaded.

        """
        if not self._tracked:
            await db.execute(self._create_table_sql())
            await db.commit()
            return
        if await _vec_table_exists(db):
            return
        opened_transaction = not db.in_transaction
        if opened_transaction:
            await db.execute("BEGIN IMMEDIATE")
        try:
            await db.execute(self._create_table_sql())
            await db.execute(
                "UPDATE _metadata SET value = ? WHERE key = ?",
                (str(_INDEX_NOT_CURRENT), _VECTOR_INDEX_GENERATION_KEY),
            )
            if opened_transaction:
                await db.commit()
        except BaseException:
            if opened_transaction:
                await _roll_back_quietly(db)
            raise

    def _create_table_sql(self) -> str:
        """Return the statement that creates the index table at this backend's dimension."""
        return (
            f"CREATE VIRTUAL TABLE IF NOT EXISTS embedding_vec "
            f"USING vec0(embedding float[{self._dimension}] distance_metric=cosine)"
        )

    async def prepare_index(
        self, db: aiosqlite.Connection, budget: ContentionBudget | None = None
    ) -> None:
        """Create the index if it is missing and bring it up to date.

        An untracked backend creates the table and adds the rows it lacks, as
        :meth:`ensure_index` and :meth:`sync_embeddings` do in turn. A tracked
        backend does everything in one write transaction, taken before anything is
        read: it creates the table if it is missing, asks whether the index is
        current (the table exists and the mirrored-change count equals the change
        count of ``embedding``) and, now that nobody else can write, either adds the
        rows a current index lacks and drops its orphans, or rebuilds any other index
        by emptying it, filling it from the live ``embedding`` rows in batches and
        setting the mirrored-change count to the change count. A concurrent reader
        finds either the old counts, which differ, or the full index, and a failure
        part-way rolls everything back and leaves the next open to try again.

        **Waiting for a peer.** Several workers that start together after an upgrade
        all find the index behind, and the first one to take the write lock rebuilds
        it. The others wait for that lock under *budget*, the open's
        :class:`~engrava.infrastructure.sqlite.contention.ContentionBudget`, which
        issues the ``BEGIN IMMEDIATE`` and the ``COMMIT`` again while a peer holds the
        lock past the connection's own busy timeout, so a peer's rebuild is waited out
        while the budget lasts. When the index is found current under the lock nothing
        is rebuilt. Nothing is read before the lock is taken, so there is no read that
        could meet a busy database outside the budget; the one transaction a caller
        left open is committed first, under the budget too. When the budget is spent
        the write unit is rolled back, nothing is left open and
        :class:`~engrava.domain.exceptions.WriteContentionError` names the step
        (:data:`~engrava.infrastructure.sqlite.contention.VECTOR_INDEX_REBUILD_STEP`,
        or :data:`~engrava.infrastructure.sqlite.contention.VECTOR_INDEX_SETUP_STEP`
        for the commit of a transaction the caller left open). A busy error raised
        inside the unit, which a transaction too large for the page cache can meet
        when it needs the file exclusively, rolls the unit back and is raised the same
        way. An untracked backend takes no write lock here beyond what its two steps
        take.

        Args:
            db: Active database connection with sqlite-vec loaded.
            budget: The contention budget to wait under; a tracked backend given
                none uses a budget of its own for this call.

        Raises:
            WriteContentionError: When a peer holds the write lock until the budget
                is spent, or the unit meets a busy database it cannot wait out.

        """
        if not self._tracked:
            await self.ensure_index(db)
            await self.sync_embeddings(db)
            return
        waiting = budget if budget is not None else ContentionBudget()
        try:
            if db.in_transaction:
                await waiting.commit_or_roll_back(db, VECTOR_INDEX_SETUP_STEP)
            try:
                await waiting.write_unit(db, VECTOR_INDEX_REBUILD_STEP, partial(self._settle, db))
            except sqlite3.OperationalError as exc:
                # The unit rolled itself back. Busy here is contention, so say so in the
                # type a caller catches, as the budget does for the waits it manages.
                if is_busy_error(exc):
                    raise WriteContentionError(
                        operation=VECTOR_INDEX_REBUILD_STEP, attempts=1
                    ) from exc
                raise
        finally:
            if budget is None:
                await waiting.restore()

    async def settle_in_transaction(self, db: aiosqlite.Connection) -> None:
        """Create the index if it is missing and make it current, inside the caller's transaction.

        Unlike :meth:`prepare_index`, this commits nothing, and does not commit a
        transaction the caller has open first: the caller holds the write lock
        already and the index follows its fate, so a failure here lets the caller
        roll its whole unit back. Used by ``engrava restore`` to build the index
        from the replacement corpus before the restore commits.

        Args:
            db: Active connection with sqlite-vec loaded, inside the caller's write
                transaction.

        """
        if self._tracked:
            await self._settle(db)
            return
        await db.execute(self._create_table_sql())
        await self._add_missing_rows_and_prune(db)

    async def _settle(self, db: aiosqlite.Connection) -> None:
        """Create the index if it is missing and make it current, in the caller's write unit.

        Runs with the write lock held and commits nothing. Whether the index is current is
        decided here and nowhere before, now that nobody else can write: a connection that
        brought the index up to date while this one waited for the lock is found out, and
        the index is not rebuilt again.

        Args:
            db: Active database connection with sqlite-vec loaded.

        """
        await self.ensure_index(db)
        if _is_current(await _read_generations(db)):
            await self._add_missing_rows(db)
        else:
            await self._rebuild(db)

    async def _rebuild(self, db: aiosqlite.Connection) -> None:
        """Empty the index, fill it from the live ``embedding`` rows and mark it current.

        Runs in the caller's write transaction and commits nothing. The rows are
        read a batch at a time and written with ``executemany`` as the float32
        blobs the ``embedding`` table already holds, which the ``vec0`` table
        accepts as they are.

        Args:
            db: Active database connection with sqlite-vec loaded.

        """
        await db.execute("DELETE FROM embedding_vec")
        cursor = await db.execute(
            "SELECT e.rowid, e.vector_blob FROM embedding e "
            "JOIN thought t ON t.thought_id = e.owner_id "
            "WHERE e.owner_type = 'THOUGHT' ORDER BY e.rowid"
        )
        await self._insert_batches(
            db, cursor, "INSERT INTO embedding_vec(rowid, embedding) VALUES (?, ?)"
        )
        await db.execute(
            "UPDATE _metadata SET value = "
            "(SELECT value FROM _metadata WHERE key = ?) WHERE key = ?",
            (_EMBEDDING_GENERATION_KEY, _VECTOR_INDEX_GENERATION_KEY),
        )

    @staticmethod
    async def _insert_batches(
        db: aiosqlite.Connection, cursor: aiosqlite.Cursor, insert_sql: str
    ) -> int:
        """Write the ``(rowid, vector_blob)`` rows of *cursor* into the index in batches.

        Args:
            db: Active database connection with sqlite-vec loaded.
            cursor: A cursor over rows whose first two columns are the rowid and the
                float32 blob of a vector.
            insert_sql: The two-parameter ``INSERT`` into ``embedding_vec``.

        Returns:
            The number of rows written.

        """
        count = 0
        while batch := list(await cursor.fetchmany(_SYNC_BATCH_SIZE)):
            await db.executemany(insert_sql, [(row[0], row[1]) for row in batch])
            count += len(batch)
        return count

    async def sync_embeddings(self, db: aiosqlite.Connection) -> int:
        """Backfill existing embeddings into the ``vec0`` index.

        Copies rows from the ``embedding`` table that are not yet
        present in ``embedding_vec``, a batch at a time.  Uses
        ``INSERT OR IGNORE`` to be idempotent.

        Only backfills a row whose owning ``thought`` still exists. An
        ``embedding`` row is a carrier, not an owner: on a schema predating
        the core-12 ``ON DELETE CASCADE``, a thought delete can leave its
        ``embedding`` row behind, and without this join this method would
        read that dangling row as proof the thought was still live and put
        its vector straight back into the index on every open.

        This compares row identities only: a row present in both tables is never
        compared, so it cannot tell a vector that was replaced under a reused
        rowid. That is what the change counts of a tracked backend are for (see
        :meth:`prepare_index`).

        Args:
            db: Active database connection with sqlite-vec loaded.

        Returns:
            Number of embeddings synced.

        """
        count, pruned = await self._add_missing_rows_and_prune(db)
        if count or pruned:
            await db.commit()
        return count

    async def _add_missing_rows(self, db: aiosqlite.Connection) -> None:
        """Add the live rows the index lacks and drop its orphans, in the caller's transaction."""
        await self._add_missing_rows_and_prune(db)

    async def _add_missing_rows_and_prune(self, db: aiosqlite.Connection) -> tuple[int, int]:
        """Add the live ``embedding`` rows missing from the index and remove its orphans.

        Args:
            db: Active database connection with sqlite-vec loaded.

        Returns:
            The number of rows added and the number of orphan vectors removed.

        """
        cursor = await db.execute(
            "SELECT e.rowid, e.vector_blob "
            "FROM embedding e "
            "JOIN thought t ON t.thought_id = e.owner_id "
            "WHERE e.owner_type = 'THOUGHT' "
            "  AND e.rowid NOT IN (SELECT rowid FROM embedding_vec)"
        )
        count = await self._insert_batches(
            db, cursor, "INSERT OR IGNORE INTO embedding_vec(rowid, embedding) VALUES (?, ?)"
        )
        pruned = await purge_orphan_vectors(db)
        return count, pruned

    async def search(
        self,
        db: aiosqlite.Connection,
        query_vector: list[float],
        top_k: int = 10,
        threshold: float = 0.0,
    ) -> RankedWindow | None:
        """k-nearest-neighbour search via the sqlite-vec ``vec0`` virtual table.

        The ``vec0`` table uses cosine distance (``1 - cosine_similarity``).
        Results are converted to cosine similarity via ``1 - distance``
        so higher is better, consistent with the numpy backend.

        **One statement.** The two change counts (for a tracked backend), the nearest
        rowids with their distances and the owners of those rowids come from a single ``SELECT``,
        executed and fetched in one operation of the connection's worker thread
        (``execute_fetchall``). That is one read snapshot, so a distance is never
        paired with the owner a later write gave its rowid, and no task sharing the
        connection can run a write between the statement's steps. A separate
        currency read before it, or a ``fetchall`` after an ``execute``, would
        reopen both gaps.

        **Currency.** A tracked backend serves the rows only when the table exists
        and the mirrored-change count equals the change count of ``embedding``
        (see :class:`SqliteVecSearchBackend`). Otherwise it discards them and
        returns ``None``, and the caller answers with the NumPy search, which reads
        the ``embedding`` table itself and is right whatever the index holds. A
        table that does not exist counts as not current. An untracked backend does
        not look at the counts and returns a list; its statement
        reads no ``_metadata`` table, so it also runs on a schema that has none.

        The rowid-to-owner resolution **requires** the owning
        ``thought`` row to exist: a vec0 hit is only resolved through an
        ``embedding`` row whose ``owner_id`` still
        joins to a live thought, so a dangling ``embedding`` row left behind
        by a pre-core-12 delete (no cascade to remove it) cannot be
        resolved to an id this method returns. This is defense in depth
        alongside the reconciliation join in :meth:`sync_embeddings` and the
        post-filter in ``RetrievalEngine._filter_expired_results`` — any
        one of the three, on its own, still lets a stale vector already in
        the index be returned.

        **The window.** The statement asks the index for the ``top_k`` nearest rows, its
        *window*. Ranking drops the hits that have no live owner and those the threshold
        rejects, so the length of the ranked list does not say whether the window was full.
        The returned :class:`RankedWindow` says it, from the statement's own rows before
        ranking (see its ``exhausted`` attribute).

        Args:
            db: Active database connection with sqlite-vec loaded.
            query_vector: Query embedding vector.
            top_k: The size of the window: how many nearest rows the statement asks for.
            threshold: Exclusive lower bound on the similarity (after
                conversion): a candidate is kept only when its similarity is
                strictly greater than ``threshold``.

        Returns:
            The ``(thought_id, similarity_score)`` pairs sorted descending, with the
            window's ``exhausted`` flag, or ``None`` when a tracked backend finds the index
            not current.

        Raises:
            sqlite3.OperationalError: When the statement fails for any reason but
                a missing index table on a tracked backend, a query vector of the
                wrong width included. A ``top_k`` above the ``k`` sqlite-vec accepts
                is such a failure.

        """
        if top_k <= 0:
            return RankedWindow([], exhausted=True)
        vec_json = "[" + ",".join(str(f) for f in query_vector) + "]"
        if not self._tracked:
            # No currency check and no counters: the statement reads the index and the
            # tables that own its rowids, and nothing else.
            rows = await db.execute_fetchall(_UNTRACKED_SEARCH_SQL, (vec_json, top_k))
            return self._ranked_window([(row[0], row[1]) for row in rows], top_k, threshold)
        try:
            rows = await db.execute_fetchall(
                _SEARCH_SQL,
                (_EMBEDDING_GENERATION_KEY, _VECTOR_INDEX_GENERATION_KEY, vec_json, top_k),
            )
        except sqlite3.OperationalError as exc:
            if "no such table: embedding_vec" in str(exc):
                return None
            raise
        # The statement returns at least one row: the counters' own, whether or not
        # the index found anything.
        first = next(iter(rows), None)
        if first is None or not _is_current(
            (_decimal_or_none(first[0]), _decimal_or_none(first[1]))
        ):
            return None
        return self._ranked_window([(row[2], row[3]) for row in rows], top_k, threshold)

    @classmethod
    def _ranked_window(
        cls, hits: list[tuple[str | None, float | None]], asked: int, threshold: float
    ) -> RankedWindow:
        """Rank the rows of one statement and say whether its window was exhausted.

        The window is exhausted when the statement returned fewer rows than *asked*, or when
        *threshold* rejects the farthest row (the last one: the statement orders by distance,
        nulls first). Both are read from the rows as the statement returned them, before
        ranking drops any. A statement that finds no neighbour of a tracked backend still
        returns one row, the counters', so with ``asked == 1`` an empty window reads as full:
        the caller then asks the exact search, which gives the same answer.

        Args:
            hits: ``(thought_id, distance)`` of every row the statement returned, in its order.
            asked: The ``k`` the statement was given.
            threshold: Exclusive lower bound on the similarity.

        Returns:
            The ranked pairs and whether the window was exhausted.

        """
        farthest = hits[-1][1] if hits else None
        exhausted = len(hits) < asked or (
            farthest is not None and not (1.0 - float(farthest) > threshold)
        )
        return RankedWindow(cls._rank(hits, threshold), exhausted=exhausted)

    @staticmethod
    def _rank(
        hits: Iterable[tuple[str | None, float | None]], threshold: float
    ) -> list[tuple[str, float]]:
        """Keep the hits that resolve to a live thought and clear *threshold*, best first.

        Args:
            hits: ``(thought_id, distance)`` pairs; an id of ``None`` is a hit with no live
                owner and a distance of ``None`` is the row a search with no neighbour returns.
            threshold: Exclusive lower bound on the similarity.

        Returns:
            ``(thought_id, similarity)`` pairs sorted descending.

        """
        results: list[tuple[str, float]] = []
        for owner_id, distance in hits:
            if owner_id is None or distance is None:
                continue
            similarity = 1.0 - float(distance)
            if similarity > threshold:
                results.append((owner_id, similarity))
        results.sort(key=lambda x: x[1], reverse=True)
        return results

    async def upsert_embedding(
        self,
        db: aiosqlite.Connection,
        *,
        rowid: int,
        vector: list[float],
    ) -> None:
        """Insert or replace a single embedding in the ``vec0`` index.

        Used by ``store_embedding()`` to keep the ``vec0`` vector table in
        sync after each write to the ``embedding`` table.

        Args:
            db: Active database connection with sqlite-vec loaded.
            rowid: The rowid from the ``embedding`` table.
            vector: Embedding vector as a list of floats.

        """
        vec_json = "[" + ",".join(str(f) for f in vector) + "]"
        # DELETE + INSERT instead of INSERT OR REPLACE because vec0
        # virtual tables may not support ON CONFLICT semantics.
        await db.execute(
            "DELETE FROM embedding_vec WHERE rowid = ?",
            (rowid,),
        )
        await db.execute(
            "INSERT INTO embedding_vec(rowid, embedding) VALUES (?, ?)",
            (rowid, vec_json),
        )
        # One change to the ``embedding`` row, one change mirrored, whether the
        # row was inserted or updated.
        self._note_mirrored(1)

    async def delete_embedding(
        self,
        db: aiosqlite.Connection,
        *,
        rowid: int,
    ) -> None:
        """Delete a single vector from the ``vec0`` index by rowid.

        The ``embedding_vec`` virtual table is not reachable by the
        ``embedding`` table's ``ON DELETE CASCADE`` foreign key, so deleting
        a thought does not remove the corresponding vector. Callers on a
        thought-delete path must
        invoke this explicitly to avoid leaving a ghost vector that would
        otherwise keep occupying a KNN result slot forever.

        Args:
            db: Active database connection with sqlite-vec loaded.
            rowid: The rowid (shared with the ``embedding`` table) to remove.

        """
        await self.delete_embeddings(db, rowids=(rowid,))

    async def delete_embeddings(
        self,
        db: aiosqlite.Connection,
        *,
        rowids: Sequence[int],
    ) -> None:
        """Delete the vectors of several ``embedding`` rows from the ``vec0`` index.

        A thought can own several ``embedding`` rows (one per ``embedding_id``
        it was stored under), and deleting it removes all of them, so the
        caller of a thought delete passes every rowid it owned. A tracked
        backend records one mirrored change per rowid in the open
        :meth:`mirror_window`, the same number of changes the delete made to
        ``embedding``.

        Args:
            db: Active database connection with sqlite-vec loaded.
            rowids: The rowids (shared with the ``embedding`` table) to remove.

        """
        if not rowids:
            return
        await db.executemany(
            "DELETE FROM embedding_vec WHERE rowid = ?",
            [(rowid,) for rowid in rowids],
        )
        self._note_mirrored(len(rowids))

    def _note_mirrored(self, changes: int) -> None:
        """Record *changes* mirrored changes in the open mirror window, if there is one.

        Outside a window nothing is recorded, so a tracked backend used without one never
        brings its count up to date and the index reads as not current.

        Args:
            changes: How many changes to the ``embedding`` table were mirrored.

        """
        if self._window is not None:
            self._window.mirrored += changes

    @contextlib.asynccontextmanager
    async def mirror_window(self, db: aiosqlite.Connection) -> AsyncIterator[None]:
        """Bracket the changes a write unit makes to ``embedding`` and mirrors into the index.

        Open it inside the write unit's transaction, before the unit's first statement on
        ``embedding``, and leave it after the last vector it mirrors. The change count is read
        on entry, and on a clean exit one statement settles the mirrored count from the change
        count (see the class docstring and :data:`_SETTLE_WINDOW_SQL`). A raised exception ends
        the window without touching either count: the unit is being undone. Does nothing for a
        backend that is not tracked, outside a transaction, or in a database without the counts.

        Args:
            db: Active database connection, in the write unit's transaction.

        Yields:
            Nothing; the window records what ``upsert_embedding`` and ``delete_embeddings``
            mirror while it is open.

        """
        if not self._tracked or not db.in_transaction:
            yield
            return
        cursor = await db.execute(
            "SELECT value FROM _metadata WHERE key = ?", (_EMBEDDING_GENERATION_KEY,)
        )
        row = await cursor.fetchone()
        window = _MirrorWindow(changes_before=_decimal_or_none(row[0]) if row else None)
        outer, self._window = self._window, window
        try:
            yield
            if window.changes_before is not None and window.mirrored > 0:
                await db.execute(
                    _SETTLE_WINDOW_SQL,
                    {
                        "changes_key": _EMBEDDING_GENERATION_KEY,
                        "mirrored_key": _VECTOR_INDEX_GENERATION_KEY,
                        "before": window.changes_before,
                        "target": window.changes_before + window.mirrored,
                        "not_current": str(_INDEX_NOT_CURRENT),
                    },
                )
        finally:
            self._window = outer


async def _vec_table_exists(db: aiosqlite.Connection) -> bool:
    """Return whether ``embedding_vec`` is declared, without touching the table itself.

    Asked of ``sqlite_master``, which is an ordinary table: a statement naming
    ``embedding_vec`` fails with ``no such module: vec0`` until sqlite-vec is loaded.

    Args:
        db: Active database connection.

    Returns:
        ``True`` when an ``embedding_vec`` table exists.

    """
    cursor = await db.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'embedding_vec'"
    )
    return await cursor.fetchone() is not None


async def _read_generations(db: aiosqlite.Connection) -> tuple[int | None, int | None]:
    """Read the change count and the mirrored-change count in one statement.

    Args:
        db: Active database connection.

    Returns:
        ``(embedding_generation, vector_index_generation)``, with ``None`` for a key
        that is absent or whose value is not a decimal integer.

    """
    cursor = await db.execute(
        "SELECT (SELECT value FROM _metadata WHERE key = ?), "
        "(SELECT value FROM _metadata WHERE key = ?)",
        (_EMBEDDING_GENERATION_KEY, _VECTOR_INDEX_GENERATION_KEY),
    )
    row = await cursor.fetchone()
    if row is None:
        return None, None
    return _decimal_or_none(row[0]), _decimal_or_none(row[1])


def _decimal_or_none(value: object) -> int | None:
    """Return *value* as an ``int`` when it is decimal text, else ``None``."""
    if not isinstance(value, str):
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _is_current(generations: tuple[int | None, int | None]) -> bool:
    """Return whether the two counts are present and equal."""
    changes, mirrored = generations
    return changes is not None and changes == mirrored


async def _roll_back_quietly(db: aiosqlite.Connection) -> None:
    """Roll back the connection's transaction, logging a failure instead of raising it.

    Used while another exception is propagating, which a failed rollback must not
    replace. A :class:`~engrava.domain.exceptions.CorruptRecordError` is never swallowed.

    Args:
        db: Active database connection.

    Raises:
        CorruptRecordError: Passed through if the rollback raises one.

    """
    try:
        await db.rollback()
    except CorruptRecordError:
        raise
    except Exception as rollback_exc:  # noqa: BLE001
        logger.warning(
            "Rolling back the sqlite-vec index update failed: %s; stack (file:line in "
            "function, not a full exception-chain rendering):\n%s",
            _describe_for_log(rollback_exc),
            _frame_only_stack(rollback_exc),
        )


async def purge_orphan_vectors(db: aiosqlite.Connection) -> int:
    """Delete ``embedding_vec`` rows whose owning thought no longer exists.

    The ``embedding_vec`` virtual table is not reachable by the ``embedding``
    table's ``ON DELETE CASCADE`` foreign key, so a thought delete (or any
    direct ``DELETE FROM embedding``) can leave a vector behind as a ghost.
    Two callers reconcile the index by this predicate: the backend's own
    :meth:`SqliteVecSearchBackend.sync_embeddings`, which makes it self-healing
    on every sqlite-vec-enabled open, and the ``gc`` command, which cleans up
    after a collection over a connection that owns no backend instance. It
    lives here, as one statement, so the two cannot come to disagree about what
    an orphan is.

    Idempotent and additive — a clean store deletes nothing — and it can never
    remove the vector of an embedding whose thought is still live, whatever
    the caller believes it deleted.

    **Ownership here is the thought, not the ``embedding`` row.** A row is
    kept only when its ``embedding`` row exists *and* joins to a ``thought``
    row that still exists; either one missing makes the vector an orphan.
    A thought delete can leave the ``embedding`` row behind, and
    without the join to ``thought`` this function would leave that vector in
    place — the same dangling row :meth:`SqliteVecSearchBackend.sync_embeddings`
    would then read as proof the thought was still live and use to put the
    vector straight back in on the next open.

    Args:
        db: Active database connection with sqlite-vec loaded.

    Returns:
        Number of orphan vector rows deleted.

    """
    cursor = await db.execute(
        "DELETE FROM embedding_vec WHERE rowid NOT IN ("
        "  SELECT e.rowid FROM embedding e "
        "  JOIN thought t ON t.thought_id = e.owner_id "
        "  WHERE e.owner_type = 'THOUGHT'"
        ")"
    )
    return cursor.rowcount if cursor.rowcount is not None and cursor.rowcount > 0 else 0


def _load_sqlite_vec_sync(raw_conn: sqlite3.Connection) -> None:
    """Load the sqlite-vec extension into a raw sqlite3 connection.

    This runs the ``enable_load_extension`` / ``sqlite_vec.load`` /
    ``enable_load_extension(False)`` sequence synchronously.  It **must**
    execute on the thread that owns ``raw_conn`` (sqlite3 enforces a
    same-thread guard); callers route it onto aiosqlite's worker thread
    via :func:`load_sqlite_vec`.

    Extension loading is re-disabled in a ``finally`` block: once
    ``enable_load_extension(True)`` has succeeded, the connection must not
    be left with extension loading enabled even if ``sqlite_vec.load``
    raises — leaving it on would be an unintended, elevated-capability
    state on a connection that the caller will keep using.

    Args:
        raw_conn: The underlying ``sqlite3.Connection`` to load into.

    """
    import sqlite_vec  # noqa: PLC0415

    raw_conn.enable_load_extension(True)  # noqa: FBT003
    try:
        sqlite_vec.load(raw_conn)
    finally:
        raw_conn.enable_load_extension(False)  # noqa: FBT003


async def load_sqlite_vec(db: aiosqlite.Connection) -> bool:
    """Attempt to load the sqlite-vec extension on the connection's worker thread.

    aiosqlite creates its underlying ``sqlite3.Connection`` on a dedicated
    worker thread and marshals every query to it.  The extension load must
    run on that same thread, otherwise sqlite3's same-thread guard rejects
    it with :class:`sqlite3.ProgrammingError`.  This coroutine routes the
    synchronous load through aiosqlite's worker-thread execution primitive
    (``Connection._execute``), so the load shares the thread that later
    serves all index and search queries.

    Any failure to load degrades gracefully, and ``False`` is returned so the
    caller can fall back to the numpy brute-force backend. A missing
    ``sqlite_vec`` package logs one warning saying it is not installed. A
    failure of the load itself (unsupported build, threading or OS error) logs a
    warning naming the exception's type; its text, which can name the extension
    file's place in the installation, goes to a DEBUG record.

    Args:
        db: The aiosqlite ``Connection`` that owns the target database.

    Returns:
        ``True`` if sqlite-vec was loaded successfully, ``False`` otherwise.

    """
    try:
        import sqlite_vec  # noqa: F401, PLC0415
    except ImportError:
        logger.warning("sqlite-vec not installed — falling back to numpy brute-force search")
        return False

    # Run the load on aiosqlite's worker thread (the thread that owns the
    # raw connection), not the calling coroutine's thread.  ``_execute``
    # queues ``fn(*args)`` onto that worker thread and awaits the result.
    # aiosqlite ships ``py.typed`` but leaves ``_execute`` unannotated, so
    # --strict flags the call as untyped; the loader itself is fully typed.
    try:
        # aiosqlite's private _execute is untyped; the loader passed to it is not.
        await db._execute(_load_sqlite_vec_sync, db._conn)  # type: ignore[no-untyped-call]  # noqa: SLF001
    except (AttributeError, OSError, sqlite3.Error) as exc:
        # The exception's text names the extension file's place in the installation, so
        # the warning carries the type only; the text is there for diagnosis, at DEBUG.
        logger.warning(
            "Cannot load sqlite-vec extension (%s); falling back to numpy", type(exc).__name__
        )
        logger.debug("The sqlite-vec extension failed to load: %s", exc)
        return False
    else:
        return True
