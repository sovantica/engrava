"""Task-local switch that keeps internal searches out of the search-latency metric.

It lives in the domain layer because both ends of it must reach it: the SQLite
store's latency recorder reads it, and the dreaming extension, which may not
import the SQLite layer, sets it for the length of a consolidation run.
"""

from __future__ import annotations

import contextvars

#: Set for the duration of work whose searches must not count toward the
#: caller-facing search-latency histogram: a hybrid search delegating to its own
#: FTS and vector arms, and a dreaming consolidation run. A context variable, so
#: a task created independently of the work keeps sampling and a task spawned
#: inside it inherits the suppression.
SUPPRESS_SEARCH_METRICS: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "engrava_suppress_search_metrics",
    default=False,
)
