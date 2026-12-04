"""The revision token a caller holds across calls, and the envelope that carries it.

A read made with ``get_thought_versioned``, ``get_edge_versioned`` or
``get_action_versioned`` returns the record together with a
:data:`RevisionToken`. The caller keeps the token, and a later write passes it
back as ``expected_revision``: the engine then refuses the write with
:class:`~engrava.domain.exceptions.StaleDataError` if the row's ``revision``
moved in between. The token is not a field of any domain model, so a record's
``model_dump()``, equality, hooks and serialization are the same with or
without one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, NewType, TypeVar

#: An opaque string that names one version of one stored row.
#:
#: Obtain one from a ``get_*_versioned`` read and pass it, unchanged, as
#: ``expected_revision``. Its encoding belongs to the engine and may change in a
#: later release: do not parse it, compare it or build one.
RevisionToken = NewType("RevisionToken", str)

RecordT = TypeVar("RecordT")


@dataclass(frozen=True, slots=True)
class Versioned(Generic[RecordT]):
    """A record read together with the token that names the version it was read at.

    The envelope keeps the token out of the record: a ``ThoughtRecord`` is
    unchanged by being read this way.

    Attributes:
        record: The record, exactly as the plain read of the same entity
            returns it (retrieval hooks included).
        token: The token for the stored row the record was read from. It
            describes the row, not whatever a retrieval hook returned.

    """

    record: RecordT
    token: RevisionToken
