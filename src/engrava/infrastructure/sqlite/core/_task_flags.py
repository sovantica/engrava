"""Task-local flags shared by the facade and its collaborators.

A plain module-level flag, not a collaborator's own state: it is set by one
collaborator and read by another (or by the facade), and no single class
owns both ends, so neither side's constructor is the right place for it. A
collaborator may import this module like any other helper (see
``core/__init__.py``); it imports nothing of theirs back.
"""

from __future__ import annotations

import contextvars

#: Task-local suppression for the public-search latency recorder, set for the
#: duration of an internal hybrid-search call that must not count toward the
#: caller-facing latency histogram (``search_hybrid`` delegating to its own
#: FTS/vector arms is the one user at present).
_SUPPRESS_SEARCH_METRICS: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "engrava_suppress_search_metrics",
    default=False,
)

#: Task-local suppression for a nested write's own auto-commit, read only by
#: :meth:`SqliteEngravaCore._maybe_commit`. ``run_hygiene`` sets this for the
#: duration of its archive+GC unit so a nested public write it makes itself
#: (``retire_orphan_reflections`` -> ``update_thought``) does not end that
#: unit early with its own commit. Deliberately **not** the instance-wide
#: ``_skip_auto_commit_depth``: that counter is shared by every task on the
#: store, so raising it for the length of a hygiene pass would make an
#: unrelated task's guarded write see a foreign window as its own.
_SUPPRESS_NESTED_AUTO_COMMIT: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "engrava_suppress_nested_auto_commit",
    default=False,
)
