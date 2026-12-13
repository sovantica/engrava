"""The restore epoch: a persisted counter that only ``engrava restore`` advances.

A restore replaces rows wholesale, so a caller holding something read before
the restore cannot tell, from the rows alone, that the database moved under it
-- a deleted row leaves no history to compare against. The epoch is the
database-wide answer: one non-negative integer in ``_metadata`` that every
restore that commits raises above both its own value and the value recorded in
the snapshot it restores, so it never moves backwards.

This module is the one place that knows the key and how to read it, so the CLI
(which writes it) and the store (which reads it) cannot disagree. An absent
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

#: SQL that fingerprints the stored epoch value in a single expression, for a
#: caller that must prove the value did not change between an earlier read and
#: a later write. It binds the key once (``RESTORE_EPOCH_METADATA_KEY``) and
#: yields ``'absent'`` for a missing key, otherwise ``'<type>:<hex of the bytes>'``
#: (``'null:'`` for a stored ``NULL``). Unlike ``quote()``, which stops at an
#: embedded NUL, the hex of the value's bytes tells ``'5'`` from ``'5\0bad'``,
#: and unlike ``COALESCE(value, '0')`` it tells an absent key from a stored
#: ``NULL``. It distinguishes every state :func:`interpret_restore_epoch` admits
#: (an absent key, or text of ASCII digits) from any other stored value.
RESTORE_EPOCH_FINGERPRINT_SQL: Final = (
    "COALESCE((SELECT typeof(value) || ':' || hex(CAST(value AS BLOB)) "
    "FROM _metadata WHERE key = ?), 'absent')"
)


class MalformedRestoreEpochError(ValueError):
    """Raised when the stored restore epoch is not a non-negative integer.

    The message names the key and the stored value. The CLI reports it as a
    clean command error.
    """


def interpret_restore_epoch(*, present: bool, raw: object) -> int:
    """Turn the stored epoch, as read from ``_metadata``, into an integer.

    The one rule every reader applies, so the CLI and the store cannot read the
    same row differently. It takes the two facts a single ``SELECT`` can fetch
    side by side: whether the key exists, and its raw value. Both are needed
    because a stored ``NULL`` and an absent key look alike in the value alone,
    and they mean different things: an absent key is ``0``, a stored ``NULL`` is
    corrupt.

    Args:
        present: Whether the ``restore_epoch`` key exists in ``_metadata``.
        raw: The stored value as the driver returned it. Ignored when
            ``present`` is false.

    Returns:
        ``0`` when the key is absent, otherwise the stored epoch.

    Raises:
        MalformedRestoreEpochError: If the key is present and its value is not
            a string of ASCII digits (a stored ``NULL`` included).

    """
    if not present:
        return 0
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
        return interpret_restore_epoch(present=False, raw=None)
    return interpret_restore_epoch(present=True, raw=row[0])
