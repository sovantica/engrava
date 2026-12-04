"""The value returned by ``supersede_thought``.

One frozen record of what a supersession wrote: the closed predecessor, the
stored successor and the lineage edge between them.
"""

from __future__ import annotations

from dataclasses import dataclass

from engrava.domain.models.edge import EdgeRecord
from engrava.domain.models.thought import ThoughtRecord


@dataclass(frozen=True)
class SupersessionResult:
    """What one ``supersede_thought`` call wrote.

    Attributes:
        predecessor: The replaced thought as stored after the call: its
            ``valid_until`` is the supersession instant.
        successor: The new thought, with its ``valid_from`` set to the
            supersession instant. It is the record ``create_thought`` would
            return for the same insert.
        lineage: The ``SUPERSEDES`` edge from the successor to the predecessor,
            with ``valid_from`` set to the supersession instant.

    Examples:
        >>> from engrava import EdgeType
        >>> edge = EdgeRecord(
        ...     edge_id="e-1",
        ...     from_thought_id="new",
        ...     to_thought_id="old",
        ...     edge_type=EdgeType.SUPERSEDES,
        ...     weight=1.0,
        ...     created_cycle=0,
        ... )
        >>> edge.edge_type.value
        'SUPERSEDES'

    """

    predecessor: ThoughtRecord
    successor: ThoughtRecord
    lineage: EdgeRecord
