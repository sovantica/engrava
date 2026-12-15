"""The two notices a vector-less search gives, and how each one is delivered.

A hybrid search that ran without its vector arm, or whose vector arm had
nothing to compare against, used to look exactly like a search that found no
match. Two notices say which of the two happened:

* **provider missing** -- a text query asked for vector similarity (a positive
  vector weight, no caller vector) but the store has no embedding provider, so
  the vector arm could not run;
* **no embeddings** -- the vector arm ran with a usable vector, returned
  nothing, and the store holds no ``embedding`` row at all.

Delivery depends on who is searching.

* **Library path.** One :class:`UserWarning` per process per notice. The two
  once-flags record the process id that claimed them, so a forked worker
  delivers its own notices; they are claimed under a lock that
  :func:`os.register_at_fork` replaces in a fork child, so a fork taken while
  another thread held it cannot deadlock the child. The warning points at the
  first caller frame outside the ``engrava`` package.
* **CLI path.** The command binds a :class:`NoticeCollector` to its own task
  (:func:`collecting_notices`). The outermost search running in that task takes
  it and records notice ids on it instead of warning; any other search (a child
  task, or a search a provider awaits inside the outer one) takes the library
  path. The command prints the recorded ids once the whole command succeeded.

Nothing here touches ranking, results or what is stored.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import enum
import os
import sys
import threading
import warnings
from typing import TYPE_CHECKING

from engrava.domain.exceptions import CorruptRecordError
from engrava.infrastructure.sqlite.core.embedding_coverage import holds_embedding_rows

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import FrameType

    import aiosqlite

_PACKAGE = "engrava"

#: The library warning for a search that wanted vector similarity but has no provider.
PROVIDER_MISSING_TEXT = (
    "Vector search was skipped because no embedding provider is configured, so this "
    "search did not use vector similarity. To search by meaning, configure an embedding "
    "provider: https://docs.engrava.ai/guides/embeddings/ . To silence this warning, set "
    "search.default_vector_weight to 0 (calls that pass no vector_weight), or pass "
    "vector_weight=0 to search_hybrid()."
)

#: The library warning for a vector arm that returned nothing on a store with no vectors.
NO_EMBEDDINGS_TEXT = (
    "Vector search returned no matches, and the store currently has no embedding rows. "
    "Embeddings are stored automatically when a provider is configured with "
    "embeddings.auto_embed true, later by backfill_embeddings() with a provider, or by "
    "store_embedding() with vectors you supply: https://docs.engrava.ai/guides/embeddings/"
)


class NoticeId(enum.Enum):
    """Which notice a search recorded."""

    PROVIDER_MISSING = "provider_missing"
    NO_EMBEDDINGS = "no_embeddings"


# ---------------------------------------------------------------------------
# Library path: once per process, per notice
# ---------------------------------------------------------------------------

#: Guards the once-flags' test-and-set. Replaced in a fork child (see below).
_FLAG_LOCK = threading.Lock()


def _replace_lock_in_fork_child() -> None:
    """Give a fork child a fresh lock, whatever state the parent's was in."""
    global _FLAG_LOCK  # noqa: PLW0603 -- the lock is deliberately rebound in the child
    _FLAG_LOCK = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_replace_lock_in_fork_child)


class _OncePerProcess:
    """A flag that is claimed once by each process, and is unclaimed in any other."""

    __slots__ = ("_pid",)

    def __init__(self) -> None:
        self._pid: int | None = None

    def claim(self) -> bool:
        """Claim the flag for this process.

        Returns:
            ``True`` for the one caller that claimed it, ``False`` when this
            process already had.

        """
        with _FLAG_LOCK:
            pid = os.getpid()
            if self._pid == pid:
                return False
            self._pid = pid
            return True

    def is_claimed(self) -> bool:
        """Return whether this process has claimed the flag."""
        with _FLAG_LOCK:
            return self._pid == os.getpid()

    def reset(self) -> None:
        """Release the flag (test support)."""
        with _FLAG_LOCK:
            self._pid = None


_PROVIDER_MISSING = _OncePerProcess()
_NO_EMBEDDINGS = _OncePerProcess()


def _stacklevel_outside_package() -> int:
    """Return the ``warnings.warn`` stacklevel of the first frame outside ``engrava``.

    Called from the function that calls ``warnings.warn``, which is level 1.
    Python 3.11 has no ``skip_file_prefixes``, so the frames are walked. A stack
    that never leaves the package (a coroutine started on its own task) is
    pointed at its outermost frame.
    """
    frame: FrameType | None = sys._getframe(2)  # the caller of the caller of this helper
    level = 2
    last = level
    while frame is not None:
        module = frame.f_globals.get("__name__", "")
        if module != _PACKAGE and not module.startswith(f"{_PACKAGE}."):
            return level
        last = level
        frame = frame.f_back
        level += 1
    return last


def _warn(text: str) -> None:
    """Emit ``text`` as a ``UserWarning`` at the first caller outside the package."""
    warnings.warn(text, UserWarning, stacklevel=_stacklevel_outside_package())


# ---------------------------------------------------------------------------
# CLI path: a collector bound to its owning task
# ---------------------------------------------------------------------------


class NoticeCollector:
    """Collects the notices of the outermost search of the task that created it."""

    def __init__(self) -> None:
        self._owner = asyncio.current_task()
        self._ids: list[NoticeId] = []

    @property
    def owner(self) -> asyncio.Task[object] | None:
        """The task this collector is bound to."""
        return self._owner

    def add(self, notice: NoticeId) -> None:
        """Record a notice."""
        self._ids.append(notice)

    @property
    def notices(self) -> list[NoticeId]:
        """The recorded notices, each once, in the order first recorded."""
        return list(dict.fromkeys(self._ids))


#: The collector a command has activated and no search has taken yet.
_COLLECTOR: contextvars.ContextVar[NoticeCollector | None] = contextvars.ContextVar(
    "engrava_search_notice_collector", default=None
)


@contextlib.contextmanager
def collecting_notices() -> Iterator[NoticeCollector]:
    """Bind a new collector to the running task for the duration of the block.

    Must be entered inside the coroutine whose task owns the search.

    Yields:
        The collector; read its ``notices`` after the search.

    """
    collector = NoticeCollector()
    token = _COLLECTOR.set(collector)
    try:
        yield collector
    finally:
        _COLLECTOR.reset(token)


@contextlib.contextmanager
def taking_collector() -> Iterator[NoticeCollector | None]:
    """Let the search running here take the active collector, if it owns it.

    The collector is taken only by a search running in its owning task. While
    the block runs it is hidden from everything nested inside, so a nested
    search, or a child task started inside it, takes the library path. The
    activation is restored when the block ends.

    Yields:
        The collector the search took, or ``None`` for the library path.

    """
    collector = _COLLECTOR.get()
    taken = (
        collector if collector is not None and collector.owner is asyncio.current_task() else None
    )
    token = _COLLECTOR.set(None) if taken is not None else None
    try:
        yield taken
    finally:
        if token is not None:
            _COLLECTOR.reset(token)


# ---------------------------------------------------------------------------
# The notices
# ---------------------------------------------------------------------------


def announce_provider_missing(sink: NoticeCollector | None) -> None:
    """Report that a search asked for vector similarity and had no provider.

    Args:
        sink: The collector the search took, or ``None`` for the library path.

    """
    if sink is not None:
        sink.add(NoticeId.PROVIDER_MISSING)
    elif _PROVIDER_MISSING.claim():
        _warn(PROVIDER_MISSING_TEXT)


async def announce_no_embeddings(db: aiosqlite.Connection, sink: NoticeCollector | None) -> None:
    """Report an empty vector result if the store holds no embedding row at all.

    The delivery path is chosen before the store is read: a collector probes
    on every eligible miss, the library path not at all once it has delivered.
    A failed read skips the notice; cancellation and a damaged stored record
    (``CorruptRecordError``, which a caller-supplied connection can make the
    read raise) propagate.

    Args:
        db: The store's connection.
        sink: The collector the search took, or ``None`` for the library path.

    Raises:
        CorruptRecordError: When the inventory read meets a damaged stored record.

    """
    if sink is None and _NO_EMBEDDINGS.is_claimed():
        return
    try:
        populated = await holds_embedding_rows(db)
    except CorruptRecordError:
        raise
    except Exception:  # noqa: BLE001 -- a notice never fails the search it describes
        return
    if populated:
        return
    if sink is not None:
        sink.add(NoticeId.NO_EMBEDDINGS)
    elif _NO_EMBEDDINGS.claim():
        _warn(NO_EMBEDDINGS_TEXT)
