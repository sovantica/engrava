"""JournalWriter — append-only hash-linked mutation log.

Provides SHA-256 hash-chained recording of thought-graph mutations
with delta capture.  Designed for tamper-evident audit trails.

The writer operates on a single ``aiosqlite.Connection`` and expects
the ``journal_entry`` table to already exist (created by schema
migration core-6).
"""

from __future__ import annotations

import asyncio
import datetime
import hashlib
import json
import uuid as _uuid
from dataclasses import dataclass
from sqlite3 import IntegrityError
from typing import TYPE_CHECKING, ClassVar, Final
from weakref import WeakKeyDictionary

from engrava.domain._page_bounds import require_non_negative_bound
from engrava.domain.exceptions import CorruptRecordError
from engrava.domain.models._temporal import canonical_timestamp
from engrava.domain.models.journal import JournalEntry, JournalIntegrityResult

if TYPE_CHECKING:
    import aiosqlite

    from engrava.infrastructure.sqlite.connection_revocation import ConnectionRevocationToken

#: Journal entries :meth:`JournalWriter.verify_integrity` reads per page. A module
#: constant so a test can shrink it to walk several pages over a small journal.
_VERIFY_PAGE_SIZE = 1000

#: ``record_kind`` of the error ``get_entries`` raises for a row it cannot read.
_JOURNAL_ENTRY_KIND: Final = "journal_entry"

#: The tag and the version that open the second hash format's preimage.
_FORMAT_TAG = "engrava-journal"
_FORMAT_VERSION = 2

#: The columns of ``journal_entry`` in table order. The order is the one an unreadable
#: row reports its columns in.
_TABLE_COLUMNS = (
    "entry_id",
    "sequence_number",
    "mutation_type",
    "target_id",
    "delta",
    "parent_hash",
    "entry_hash",
    "created_at",
)

#: The text columns that may be NULL; every other text column must hold text.
_NULLABLE_COLUMNS = frozenset({"target_id", "parent_hash"})


def _safe_select_list() -> str:
    """Build the select list that reads a row without letting SQLite decode its text.

    Each text column is selected as its storage class (``typeof``) and as
    ``CAST(... AS BLOB)``, so the bytes of a text that is not valid UTF-8 never reach
    the driver (it fails the whole fetch, with an error that quotes them) and the
    code decodes them itself. ``sequence_number`` is selected as its storage class
    and, only when that is an integer, its value. The aliases differ from the
    column names so that ``WHERE`` and ``ORDER BY`` keep reading the columns.

    Returns:
        A comma-separated select list.

    """
    parts: list[str] = []
    for column in _TABLE_COLUMNS:
        if column == "sequence_number":
            parts.append(
                "CASE WHEN typeof(sequence_number) = 'integer' "
                "THEN sequence_number END AS sequence_value"
            )
            parts.append("typeof(sequence_number) AS sequence_number_type")
        else:
            parts.append(f"typeof({column}) AS {column}_type")
            parts.append(f"CAST({column} AS BLOB) AS {column}_raw")
    return ", ".join(parts)


_SAFE_SELECT = _safe_select_list()


@dataclass(frozen=True)
class _StoredRow:
    """A journal row whose every column was read and decoded."""

    entry_id: str
    sequence_number: int
    mutation_type: str
    target_id: str | None
    delta_text: str
    delta: dict[str, object]
    parent_hash: str | None
    entry_hash: str
    created_at: str


@dataclass(frozen=True)
class _UnreadableRow:
    """A journal row with at least one column that cannot be read.

    ``columns`` and ``cause_types`` are parallel and in table order. ``entry_id`` and
    ``sequence_number`` are ``None`` when that column is itself the unreadable one.
    No stored value is kept: only the type names of the failures.
    """

    entry_id: str | None
    sequence_number: int | None
    columns: tuple[str, ...]
    cause_types: tuple[str, ...]


@dataclass
class _Walk:
    """What :meth:`JournalWriter.verify_integrity` carries from one entry to the next."""

    prev_hash: str | None = None
    checked: int = 0
    legacy: int = 0
    seen_current_format: bool = False

    def failed(self, sequence: int | None, message: str) -> JournalIntegrityResult:
        """Return the failed result at ``sequence`` with the counts so far."""
        return JournalIntegrityResult(
            valid=False,
            entries_checked=self.checked,
            first_invalid_sequence=sequence,
            error_message=message,
            legacy_entries=self.legacy,
        )

    def unreadable(self, entry: _UnreadableRow) -> JournalIntegrityResult:
        """Return the failed result for a row that cannot be read.

        The message names the row's sequence (when it is readable) and its first
        unreadable column, never a stored value.
        """
        where = "" if entry.sequence_number is None else f" at sequence {entry.sequence_number}"
        column = entry.columns[0]
        return self.failed(
            entry.sequence_number,
            f"Unreadable journal entry{where}: column {column} cannot be read",
        )


def _decode_column(row: aiosqlite.Row, column: str, codec: str) -> tuple[str | None, str | None]:
    """Decode one text column of a row read with :data:`_SAFE_SELECT`.

    Args:
        row: The fetched row.
        column: A text column of ``journal_entry``.
        codec: The Python codec of the database's text encoding.

    Returns:
        ``(text, None)`` for a readable value (``text`` is ``None`` for a NULL in a
        nullable column), or ``(None, cause_type)`` for an unreadable one:
        ``"TypeError"`` for a value of the wrong storage class and
        ``"UnicodeDecodeError"`` for bytes the codec rejects.

    """
    storage = row[f"{column}_type"]
    if storage == "null" and column in _NULLABLE_COLUMNS:
        return None, None
    if storage != "text":
        return None, "TypeError"
    try:
        return bytes(row[f"{column}_raw"]).decode(codec), None
    except UnicodeDecodeError:
        return None, "UnicodeDecodeError"


def _read_row(row: aiosqlite.Row, codec: str) -> _StoredRow | _UnreadableRow:
    """Read and decode a row selected with :data:`_SAFE_SELECT`; nothing raises for its content.

    A text column is unreadable when it is not text (a BLOB, or NULL outside
    ``target_id`` and ``parent_hash``), when its bytes do not decode in ``codec``, or
    (``delta``) when the text is not JSON that Python can parse: ``json.loads`` raises
    ``JSONDecodeError``, ``ValueError`` (an integer past the digit limit) or
    ``RecursionError`` (nesting past the recursion limit). ``sequence_number`` is
    unreadable when it is not an integer.

    Args:
        row: The fetched row.
        codec: The Python codec of the database's text encoding.

    Returns:
        The decoded row, or the columns that cannot be read and the type name of each failure.

    """
    columns: list[str] = []
    causes: list[str] = []

    def text(column: str) -> str:
        value, cause = _decode_column(row, column, codec)
        if cause is not None:
            columns.append(column)
            causes.append(cause)
        return value if value is not None else ""

    def nullable_text(column: str) -> str | None:
        value, cause = _decode_column(row, column, codec)
        if cause is not None:
            columns.append(column)
            causes.append(cause)
        return value

    entry_id = text("entry_id")
    sequence_number = 0
    if row["sequence_number_type"] == "integer":
        sequence_number = int(row["sequence_value"])
    else:
        columns.append("sequence_number")
        causes.append("TypeError")
    mutation_type = text("mutation_type")
    target_id = nullable_text("target_id")
    delta_text = text("delta")
    delta: dict[str, object] = {}
    if "delta" not in columns:
        try:
            delta = json.loads(delta_text)
        except (ValueError, RecursionError) as exc:
            columns.append("delta")
            causes.append(type(exc).__name__)
    parent_hash = nullable_text("parent_hash")
    entry_hash = text("entry_hash")
    created_at = text("created_at")

    if columns:
        return _UnreadableRow(
            None if "entry_id" in columns else entry_id,
            None if "sequence_number" in columns else sequence_number,
            tuple(columns),
            tuple(causes),
        )
    return _StoredRow(
        entry_id,
        sequence_number,
        mutation_type,
        target_id,
        delta_text,
        delta,
        parent_hash,
        entry_hash,
        created_at,
    )


class JournalWriter:
    """Append-only writer for hash-linked journal entries.

    Each call to :meth:`append` inserts a new row into the
    ``journal_entry`` table, computing the SHA-256 hash from the
    canonical representation and linking it to the previous entry's
    hash.  The sequence number is monotonically increasing and gapless.

    Args:
        db: An open aiosqlite connection with the ``journal_entry``
            table already created.
        revocation: Optional shared revocation token. When the owning store
            quarantines the connection it revokes this token, and
            :meth:`append`, :meth:`verify_integrity` and :meth:`get_entries`
            then raise
            :class:`~engrava.domain.exceptions.ConnectionQuarantinedError`.
            ``None`` (standalone use) disables the check.

    Examples:
        >>> writer = JournalWriter(db)  # doctest: +SKIP
        >>> entry = await writer.append(
        ...     mutation_type="INSERT_THOUGHT",
        ...     target_id="thought-001",
        ...     delta={"before": None, "after": {"essence": "hello"}},
        ... )

    """

    # Process-global registry that serialises appends across every writer
    # sharing one connection (aiosqlite exposes no row-level locking, so two
    # writers on the same connection must contend on the same lock or they race
    # the gapless-sequence read/insert). Keyed **by the connection object** via a
    # weak-key map so each entry is reclaimed automatically when its connection is
    # garbage-collected: the registry cannot grow without bound as long-lived
    # processes open and drop transient connections, and — because keys are object
    # identity, not ``id(connection)`` — a fresh connection can never inherit a
    # dead connection's stale lock through address reuse.
    _connection_locks: ClassVar[WeakKeyDictionary[aiosqlite.Connection, asyncio.Lock]] = (
        WeakKeyDictionary()
    )

    def __init__(
        self,
        db: aiosqlite.Connection,
        *,
        revocation: ConnectionRevocationToken | None = None,
    ) -> None:
        self._db = db
        self._revocation = revocation
        self._lock = self._connection_locks.setdefault(db, asyncio.Lock())
        # A database's text encoding is fixed once it holds a table, so one read serves
        # every later append, walk and query on this connection.
        self._codec: str | None = None

    def _check_revoked(self) -> None:
        """Fail hard if the shared connection has been revoked (quarantined).

        Raises:
            ConnectionQuarantinedError: When the revocation token is revoked.

        """
        if self._revocation is not None:
            self._revocation.check()

    async def _get_latest_entry_state(self) -> tuple[int, str | None]:
        """Read the current chain tail from the database.

        The tail is read the way :meth:`verify_integrity` reads rows (storage class and
        bytes, decoded here), so a tail whose ``sequence_number`` or ``entry_hash``
        cannot be read refuses the append by name instead of failing inside the driver
        with an error that quotes the stored bytes. A new entry cannot be linked to it.

        Returns:
            Tuple of ``(last_sequence_number, last_entry_hash)``.

        Raises:
            CorruptRecordError: When the tail's ``sequence_number`` is not an integer or
                its ``entry_hash`` is not text that decodes (``record_kind="journal_entry"``,
                ``record_id`` the tail's id when that is readable).

        """
        cursor = await self._db.execute(
            "SELECT CASE WHEN typeof(sequence_number) = 'integer' "
            "THEN sequence_number END AS sequence_value, "
            "typeof(sequence_number) AS sequence_number_type, "
            "typeof(entry_id) AS entry_id_type, CAST(entry_id AS BLOB) AS entry_id_raw, "
            "typeof(entry_hash) AS entry_hash_type, CAST(entry_hash AS BLOB) AS entry_hash_raw "
            "FROM journal_entry ORDER BY sequence_number DESC LIMIT 1"
        )
        row = await cursor.fetchone()
        if row is None:
            return 0, None
        codec = await self._text_codec()
        entry_id, id_cause = _decode_column(row, "entry_id", codec)
        entry_hash, hash_cause = _decode_column(row, "entry_hash", codec)
        columns: list[str] = []
        causes: list[str] = []
        if row["sequence_number_type"] != "integer":
            columns.append("sequence_number")
            causes.append("TypeError")
        if hash_cause is not None:
            columns.append("entry_hash")
            causes.append(hash_cause)
        if columns:
            raise CorruptRecordError(
                _JOURNAL_ENTRY_KIND,
                entry_id if id_cause is None else None,
                tuple(columns),
                tuple(causes),
            )
        return int(row["sequence_value"]), entry_hash

    @staticmethod
    def compute_hash(
        sequence_number: int,
        mutation_type: str,
        target_id: str | None,
        delta: dict[str, object],
        parent_hash: str | None,
    ) -> str:
        """Compute the first-format (format 1) SHA-256 hash for a journal entry.

        Entries written before 0.8.0 carry this hash, and verification still accepts
        it for them (see :meth:`verify_integrity`); entries written since carry
        :meth:`compute_entry_hash`. The canonical representation is::

            "{sequence_number}|{mutation_type}|{target_id or ''}|
             {json.dumps(delta, sort_keys=True)}|{parent_hash or ''}"

        The preimage binds an entry's **ordering** (``sequence_number``,
        ``parent_hash``) and its **content** (``mutation_type``, ``target_id``,
        ``delta``), with these limits:

        - It does **not** include ``created_at`` or ``entry_id``: a format-1 entry
          whose timestamp or id has been rewritten still verifies.
        - The five fields are joined with an unescaped ``|``, so a file edit that
          moves text across a field boundary (``("INSERT_THOUGHT", "t1|part")``
          to ``("INSERT_THOUGHT|t1", "part")``) keeps the hash; ``None`` and ``""``
          for ``target_id`` and ``parent_hash`` share a preimage.
        - It binds the value of ``delta``, not the text stored for it: the same
          value written with other whitespace, key order or escapes verifies.

        Args:
            sequence_number: Monotonic sequence number of this entry.
            mutation_type: The mutation classification string.
            target_id: Target entity ID, or ``None``.
            delta: The before/after diff dictionary.
            parent_hash: Hash of the previous entry, or ``None``.

        Returns:
            Lowercase hex SHA-256 digest.

        Examples:
            >>> JournalWriter.compute_hash(
            ...     1, "INSERT_THOUGHT", "t-001",
            ...     {"before": None, "after": {}}, None,
            ... )[:8]
            '...'

        """
        canonical = (
            f"{sequence_number}|{mutation_type}|{target_id or ''}|"
            f"{json.dumps(delta, sort_keys=True)}|{parent_hash or ''}"
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def compute_entry_hash(
        *,
        sequence_number: int,
        entry_id: str,
        mutation_type: str,
        target_id: str | None,
        delta_text: str,
        parent_hash: str | None,
        created_at: str,
    ) -> str:
        """Compute the second-format (format 2) SHA-256 hash of a stored journal row.

        Every entry :meth:`append` writes carries this hash. Its preimage is the
        compact JSON array of the format tag, the format version and every column
        but the hash itself, in this order::

            json.dumps(
                ["engrava-journal", 2, sequence_number, entry_id, mutation_type,
                 target_id, delta_text, parent_hash, created_at],
                ensure_ascii=True, separators=(",", ":"), allow_nan=False,
            )

        The digest is the lowercase hex SHA-256 of that text encoded as UTF-8. Every
        element is a JSON string, an integer or ``null``, so different values of the
        hashed columns never share a preimage (``None`` and ``""`` differ, and text
        cannot move across a field boundary), and the preimage is ASCII whatever the
        database's text encoding is. ``delta_text`` is the text stored in the ``delta``
        column, not the decoded value: rewriting it to an equal JSON value changes the
        hash.

        Args:
            sequence_number: The entry's sequence number.
            entry_id: The entry's identity.
            mutation_type: The mutation classification string.
            target_id: Target entity ID, or ``None``.
            delta_text: The text stored in the ``delta`` column.
            parent_hash: Hash of the previous entry, or ``None``.
            created_at: The stored creation timestamp.

        Returns:
            Lowercase hex SHA-256 digest.

        Examples:
            >>> JournalWriter.compute_entry_hash(
            ...     sequence_number=1,
            ...     entry_id="e-1",
            ...     mutation_type="INSERT_THOUGHT",
            ...     target_id=None,
            ...     delta_text="{}",
            ...     parent_hash=None,
            ...     created_at="2026-01-01T00:00:00+00:00",
            ... )[:8]
            '...'

        """
        preimage = json.dumps(
            [
                _FORMAT_TAG,
                _FORMAT_VERSION,
                sequence_number,
                entry_id,
                mutation_type,
                target_id,
                delta_text,
                parent_hash,
                created_at,
            ],
            ensure_ascii=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        return hashlib.sha256(preimage.encode("utf-8")).hexdigest()

    async def append(
        self,
        mutation_type: str,
        target_id: str | None,
        delta: dict[str, object],
    ) -> JournalEntry:
        """Record a mutation as a new hash-linked journal entry.

        Computes the SHA-256 hash (:meth:`compute_entry_hash`, which binds every
        column of the row but the hash itself), links to the previous entry, and
        inserts atomically.  The caller is responsible for committing
        the transaction (or relying on the store's ``_maybe_commit``).

        Args:
            mutation_type: One of INSERT_THOUGHT, UPDATE_THOUGHT,
                DELETE_THOUGHT, INSERT_EDGE, UPDATE_EDGE, DELETE_EDGE, or
                UPDATE_ACTION (an action ``status``/``verification_status``
                state-transition). Action *creation* is not journaled.
            target_id: The ``thought_id``, ``edge_id``, or ``action_id``
                affected.
            delta: JSON-serializable diff
                ``{"before": {...}, "after": {...}}``.

        Returns:
            The persisted ``JournalEntry`` with computed hash.

        Raises:
            ConnectionQuarantinedError: When the shared connection has been
                revoked (the owning store quarantined it).

        """
        self._check_revoked()
        for _attempt in range(5):
            async with self._lock:
                last_sequence, parent_hash = await self._get_latest_entry_state()
                sequence_number = last_sequence + 1
                entry_id = str(_uuid.uuid4())
                now = datetime.datetime.now(datetime.UTC).isoformat()
                delta_text = json.dumps(delta, sort_keys=True)
                entry_hash = self.compute_entry_hash(
                    sequence_number=sequence_number,
                    entry_id=entry_id,
                    mutation_type=mutation_type,
                    target_id=target_id,
                    delta_text=delta_text,
                    parent_hash=parent_hash,
                    created_at=now,
                )

                try:
                    cursor = await self._db.execute(
                        "INSERT INTO journal_entry "
                        "(entry_id, sequence_number, mutation_type, target_id, "
                        " delta, parent_hash, entry_hash, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            entry_id,
                            sequence_number,
                            mutation_type,
                            target_id,
                            delta_text,
                            parent_hash,
                            entry_hash,
                            now,
                        ),
                    )
                    # Drained: a connection with ``PRAGMA count_changes=ON`` hands the
                    # changed-row count back as a result row, and a statement still in
                    # progress refuses the ``RELEASE`` of the savepoint this append runs in.
                    await cursor.fetchall()
                except IntegrityError as exc:
                    if "journal_entry.sequence_number" not in str(exc):
                        raise
                    continue

                return JournalEntry(
                    entry_id=entry_id,
                    sequence_number=sequence_number,
                    mutation_type=mutation_type,
                    target_id=target_id,
                    delta=delta,
                    parent_hash=parent_hash,
                    entry_hash=entry_hash,
                    created_at=now,
                )

        msg = "Failed to append journal entry after 5 attempts due to sequence contention"
        raise RuntimeError(msg)

    async def _text_codec(self) -> str:
        """Return the Python codec of the database's text encoding.

        Read through the store's own reader of it, so the journal decodes bytes the way
        the payload columns do. The import is deferred because the store module imports
        this one.

        Returns:
            ``utf-8``, ``utf-16-le`` or ``utf-16-be``.

        """
        if self._codec is None:
            from engrava.infrastructure.sqlite.engrava_core import (  # noqa: PLC0415
                _read_payload_codec,
            )

            self._codec = await _read_payload_codec(self._db)
        return self._codec

    async def verify_integrity(self) -> JournalIntegrityResult:
        """Verify the hash chain of the journal, reading it in pages.

        Iterates the entries in sequence order, recomputes each hash, and
        validates parent-hash linkage. The walk first checks that every
        ``sequence_number`` is an integer, then reads the highest sequence number
        present, then reads pages of at most ``_VERIFY_PAGE_SIZE`` entries up to
        that bound, carrying the previous entry's hash across pages, so memory does
        not grow with the journal. It verifies the chain up to the highest sequence
        present when it started: an entry appended during the walk is past the bound
        and is not checked. A journal replaced from another connection during the walk
        (a CLI ``restore`` on a live store) can report a mismatch; run the
        verification again.

        **Two hash formats.** An entry is in the second format when its stored hash
        equals :meth:`compute_entry_hash` over its stored row: that hash binds every
        column but the hash itself, encodes the field boundaries and binds the stored
        ``delta`` text, so a file edit of any column of such an entry fails
        verification. An entry written before 0.8.0 is accepted in the first format when
        its hash equals :meth:`compute_hash` and no second-format entry came before it;
        it carries that format's limits (see :meth:`compute_hash`) and is counted in
        ``legacy_entries`` of the result. A first-format entry after a second-format
        one is reported as such. The parent link is checked across the change of
        format.

        **An unreadable row fails the walk; nothing in it raises for row content.**
        Text columns are read as their storage class and as bytes and decoded here, in
        the database's text encoding, so a value that is not text (a BLOB, or NULL
        outside ``target_id`` and ``parent_hash``), bytes that do not decode, or a
        ``delta`` that is not JSON (or holds an integer past Python's digit limit or
        nesting past the recursion limit) gives ``valid=False`` at that row's
        sequence, with a message that names the column and never a stored value. A
        ``sequence_number`` that is not an integer gives ``valid=False`` with
        ``entries_checked=0`` and no ``first_invalid_sequence`` before any row is
        read; that is not an empty journal.

        The walk proves the **ordering and content** of the rows it read. For
        entries in the second format that includes ``entry_id`` and ``created_at``;
        for first-format entries it proves nothing about them. It does not prove
        the chain's length (a removed tail leaves a verifying prefix), and it cannot
        tell a journal whose every hash was recomputed from the original: an
        unkeyed chain needs an externally kept head for that.

        Returns:
            A ``JournalIntegrityResult`` describing chain validity.

        Raises:
            ConnectionQuarantinedError: When the shared connection has been
                revoked (the owning store quarantined it).

        """
        self._check_revoked()
        cursor = await self._db.execute(
            "SELECT 1 FROM journal_entry WHERE typeof(sequence_number) <> 'integer' LIMIT 1"
        )
        if await cursor.fetchone() is not None:
            return JournalIntegrityResult(
                valid=False,
                entries_checked=0,
                error_message=(
                    "Unreadable journal: column sequence_number holds a value "
                    "that is not an integer"
                ),
            )
        cursor = await self._db.execute("SELECT MAX(sequence_number) FROM journal_entry")
        bound_row = await cursor.fetchone()
        highest = None if bound_row is None else bound_row[0]
        if highest is None:
            return JournalIntegrityResult(valid=True, entries_checked=0)
        upper_bound = int(highest)
        codec = await self._text_codec()

        walk = _Walk()
        last_sequence: int | None = None

        while True:
            # The first page has no lower predicate: the schema allows zero and
            # negative sequence numbers, and they are read like any other.
            if last_sequence is None:
                cursor = await self._db.execute(
                    f"SELECT {_SAFE_SELECT} "  # noqa: S608 -- the select list is a module constant
                    "FROM journal_entry WHERE sequence_number <= ? "
                    "ORDER BY sequence_number ASC LIMIT ?",
                    (upper_bound, _VERIFY_PAGE_SIZE),
                )
            else:
                cursor = await self._db.execute(
                    f"SELECT {_SAFE_SELECT} "  # noqa: S608 -- the select list is a module constant
                    "FROM journal_entry WHERE sequence_number <= ? AND sequence_number > ? "
                    "ORDER BY sequence_number ASC LIMIT ?",
                    (upper_bound, last_sequence, _VERIFY_PAGE_SIZE),
                )
            rows = list(await cursor.fetchall())

            for row in rows:
                walk.checked += 1
                entry = _read_row(row, codec)
                if isinstance(entry, _UnreadableRow):
                    return walk.unreadable(entry)
                failure = self._judge(entry, walk)
                if failure is not None:
                    return failure
                walk.prev_hash = entry.entry_hash
                last_sequence = entry.sequence_number

            if len(rows) < _VERIFY_PAGE_SIZE:
                return JournalIntegrityResult(
                    valid=True, entries_checked=walk.checked, legacy_entries=walk.legacy
                )

    def _judge(self, entry: _StoredRow, walk: _Walk) -> JournalIntegrityResult | None:
        """Check one readable entry against the chain so far and update the walk.

        The parent link is checked first. The entry hash is then recomputed in the
        current format and, when that does not match and no entry in the current
        format has been seen, in the first format (the entry is then counted as
        ``legacy``).

        Args:
            entry: The decoded row.
            walk: The state carried from the previous entry; updated when the entry passes.

        Returns:
            The failed result when the entry breaks the chain, otherwise ``None``.

        """
        seq = entry.sequence_number
        if entry.parent_hash != walk.prev_hash:
            return walk.failed(
                seq,
                f"Parent hash mismatch at sequence {seq}: "
                f"expected {walk.prev_hash!r}, got {entry.parent_hash!r}",
            )

        current_hash = self.compute_entry_hash(
            sequence_number=seq,
            entry_id=entry.entry_id,
            mutation_type=entry.mutation_type,
            target_id=entry.target_id,
            delta_text=entry.delta_text,
            parent_hash=entry.parent_hash,
            created_at=entry.created_at,
        )
        if entry.entry_hash == current_hash:
            walk.seen_current_format = True
            return None

        try:
            legacy_hash = self.compute_hash(
                seq, entry.mutation_type, entry.target_id, entry.delta, entry.parent_hash
            )
        except (ValueError, RecursionError) as exc:
            return walk.unreadable(
                _UnreadableRow(entry.entry_id, seq, ("delta",), (type(exc).__name__,))
            )
        if entry.entry_hash != legacy_hash:
            # After a legacy prefix the entry was most likely meant to be in the first
            # format; anywhere else the current format is the one it failed.
            computed = current_hash if walk.seen_current_format or not walk.legacy else legacy_hash
            return walk.failed(
                seq,
                f"Hash mismatch at sequence {seq}: stored {entry.entry_hash!r}, "
                f"computed {computed!r}",
            )
        if walk.seen_current_format:
            return walk.failed(
                seq,
                f"Hash format error at sequence {seq}: an entry in the earlier hash "
                "format (1) follows an entry in the current format (2)",
            )
        walk.legacy += 1
        return None

    async def get_entries(
        self,
        target_id: str | None = None,
        mutation_type: str | None = None,
        since: str | None = None,
        limit: int = 100,
    ) -> list[JournalEntry]:
        """Query journal entries with optional filters.

        ``since`` is a convenience filter, **not** an audit boundary: it compares
        ``created_at >= since`` on the stored timestamps and checks no hash. Rewriting
        an entry's ``created_at`` across ``since`` drops it out of the window or adds
        it in. A full :meth:`verify_integrity` detects that edit on an entry in the
        second hash format (its hash binds ``created_at``), and does not on an entry
        written before 0.8.0 (see :meth:`compute_hash`): an empty result does not
        prove that nothing happened in that period, and a returned entry does not
        prove that it happened within it.

        The rows are read as :meth:`verify_integrity` reads them: a row that cannot be
        read is an error, not a repaired value.

        Args:
            target_id: Filter by target entity ID.
            mutation_type: Filter by mutation type string.
            since: ISO-8601 timestamp lower bound (inclusive) on the stored
                ``created_at`` column, compared by instant; a value without an
                offset is read as UTC.
            limit: Maximum number of entries to return. An ``int`` that is
                ``>= 0`` (not a ``bool``); ``0`` returns an empty list.

        Returns:
            List of matching ``JournalEntry`` objects ordered by
            ``sequence_number`` ascending.

        Raises:
            ConnectionQuarantinedError: When the shared connection has been
                revoked (the owning store quarantined it).
            CorruptRecordError: When a returned row cannot be read: a text column
                that is not text or does not decode, a ``delta`` that is not JSON
                (or holds an integer past the digit limit or nesting past the
                recursion limit), or a ``sequence_number`` that is not an integer.
                ``record_kind`` is ``"journal_entry"``, ``record_id`` the entry's
                id (``None`` when the id is itself unreadable), and ``columns``
                and ``cause_types`` name the unreadable columns and the failures.
            TypeError: If ``limit`` is a ``bool`` or not an ``int``.
            ValueError: If ``limit`` is negative or above 9223372036854775807
                (SQLite's largest integer), ``since`` is not a valid ISO-8601
                timestamp, or ``since`` has no UTC form within the supported
                ``datetime`` range.

        """
        self._check_revoked()
        require_non_negative_bound("limit", limit)
        clauses: list[str] = []
        params: list[object] = []

        if target_id is not None:
            clauses.append("target_id = ?")
            params.append(target_id)
        if mutation_type is not None:
            clauses.append("mutation_type = ?")
            params.append(mutation_type)
        if since is not None:
            # Compared as TEXT against engrava's own canonical ``created_at``
            # stamps, so the caller's value is put into the same form first.
            clauses.append("created_at >= ?")
            params.append(canonical_timestamp(since))

        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        sql = (
            f"SELECT {_SAFE_SELECT} "  # noqa: S608 -- the select list is a module constant
            f"FROM journal_entry{where} "
            "ORDER BY sequence_number ASC LIMIT ?"
        )
        params.append(limit)

        cursor = await self._db.execute(sql, params)
        rows = await cursor.fetchall()
        codec = await self._text_codec()

        entries: list[JournalEntry] = []
        for row in rows:
            stored = _read_row(row, codec)
            if isinstance(stored, _UnreadableRow):
                raise CorruptRecordError(
                    _JOURNAL_ENTRY_KIND, stored.entry_id, stored.columns, stored.cause_types
                )
            entries.append(
                JournalEntry(
                    entry_id=stored.entry_id,
                    sequence_number=stored.sequence_number,
                    mutation_type=stored.mutation_type,
                    target_id=stored.target_id,
                    delta=stored.delta,
                    parent_hash=stored.parent_hash,
                    entry_hash=stored.entry_hash,
                    created_at=stored.created_at,
                )
            )
        return entries
