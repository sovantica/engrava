"""The restore epoch: a persisted counter that only ``engrava restore`` advances.

A restore replaces rows wholesale, so a caller holding something read before
the restore cannot tell, from the rows alone, that the database moved under it
-- a deleted row leaves no history to compare against. The epoch is the
database-wide answer: one non-negative integer in ``_metadata`` that every
restore raises above both its own value and the value recorded in the snapshot
it restores, so it never moves backwards.

This module is the one place that knows the key and how to read it, so the CLI
(which writes it) and the store (which will read it) cannot disagree. An absent
key reads as ``0``: no schema version change is needed, because the key is
written only by a restore.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    import aiosqlite

#: The ``_metadata`` key the restore epoch is stored under, as decimal text.
RESTORE_EPOCH_METADATA_KEY: Final = "restore_epoch"


class MalformedRestoreEpochError(ValueError):
    """Raised when the stored restore epoch is not a non-negative integer.

    The message names the key and the stored value. The CLI reports it as a
    clean command error.
    """


async def read_restore_epoch(conn: aiosqlite.Connection) -> int:
    """Read the restore epoch from ``_metadata``.

    Args:
        conn: An open connection to a database with a ``_metadata`` table.

    Returns:
        The stored epoch, or ``0`` when the key is absent.

    Raises:
        MalformedRestoreEpochError: If the stored value is not a string of
            ASCII digits.

    """
    cursor = await conn.execute(
        "SELECT value FROM _metadata WHERE key = ?", (RESTORE_EPOCH_METADATA_KEY,)
    )
    row = await cursor.fetchone()
    if row is None:
        return 0
    raw = row[0]
    # Only ASCII digits: ``int()`` alone would also accept a sign, surrounding
    # blanks, digit-group underscores and non-ASCII digits.
    if isinstance(raw, str) and raw.isascii() and raw.isdigit():
        # A string beyond the interpreter's integer-string digit limit raises.
        with contextlib.suppress(ValueError):
            return int(raw)
    msg = (
        f"The stored {RESTORE_EPOCH_METADATA_KEY!r} value ({raw!r}) is not a "
        "non-negative integer; the database's _metadata is corrupt. Correct "
        f"that row to the highest {RESTORE_EPOCH_METADATA_KEY} the database has "
        "reached, then try again."
    )
    raise MalformedRestoreEpochError(msg)
