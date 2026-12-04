"""Driver that runs one documentation block inside its own subprocess.

``tests/docs/_promoted_blocks.py`` builds a runner script out of this file's text
followed by one call to :func:`main` that carries a row's three source texts as string
literals: the row's prelude, the documentation block itself and the row's checks. The
parent test never imports this module to run it, it only reads it, so the generated
script has to stand alone: it uses the standard library and ``aiosqlite`` and nothing
from ``tests`` or ``engrava``.

What the driver guarantees, and why each guarantee exists:

* **Top-level ``await`` is allowed** in all three texts, because most documentation
  blocks are written as the body of an async function and say ``async with ...`` at
  module level. One event loop runs them in order in one shared namespace, so the
  checks see the names the block bound. A block that drives its own ``asyncio.run``
  cannot run inside a loop; such a row asks for script mode (see :func:`main`).
* **Every ``aiosqlite`` connection the block opens is closed afterwards, in ``finally``**,
  whether the block succeeded, raised, or timed out its own awaits. An open
  ``aiosqlite`` connection keeps a non-daemon worker thread alive, and the interpreter
  then never exits; the epilogue is what makes a block that leaves a connection open
  (and a block that raises with one open) finish instead of hanging.
* **No network.** Any non-local connection attempt raises, so a block that builds a
  provider with a dummy key proves only that the documented arguments exist.
* **A completion marker.** The last line the script prints is :data:`COMPLETED`, so an
  exit status of 0 reached through ``sys.exit(0)`` or ``os._exit(0)`` inside a block does
  not count as the run having finished.
* **A readiness signal.** Once the interpreter has started and the driver has done its
  own setup, and before any of the three texts runs, the driver creates the file named
  by the ``ready`` argument. The parent bounds interpreter startup by a separate
  allowance and starts the execution deadline only when the file appears, so a slow
  start can never be mistaken for a block that overran its deadline.
"""

from __future__ import annotations

import ast
import asyncio
import inspect
import linecache
import socket
import sys
from pathlib import Path

#: The last line a finished run prints. The parent requires it.
COMPLETED = "doc-block-run-completed"

#: How long closing one connection may take before the driver moves on.
_CLOSE_TIMEOUT_S = 10.0


def _refuse_network() -> None:
    """Make every connection attempt that is not to a local (Unix) socket raise."""
    real_connect = socket.socket.connect

    def connect(self: socket.socket, address: object) -> None:
        if self.family != socket.AF_UNIX:
            msg = f"network access is refused while a documentation block runs: {address!r}"
            raise OSError(msg)
        real_connect(self, address)

    def getaddrinfo(*args: object, **kwargs: object) -> list[object]:
        msg = f"name resolution is refused while a documentation block runs: {args[:2]!r}"
        raise OSError(msg)

    socket.socket.connect = connect
    socket.getaddrinfo = getaddrinfo


def _track_connections() -> list[object]:
    """Record every ``aiosqlite.Connection`` created from now on, in creation order."""
    import aiosqlite

    opened: list[object] = []
    original_init = aiosqlite.Connection.__init__

    def init(self: object, *args: object, **kwargs: object) -> None:
        original_init(self, *args, **kwargs)
        opened.append(self)

    aiosqlite.Connection.__init__ = init
    return opened


async def _close_all(opened: list[object]) -> None:
    """Close every recorded connection; a close that fails is reported, never raised.

    ``close`` on a closed connection returns at once, so a block that closed its own
    connection is unaffected. A failure here is reported on stderr and must not replace
    the exception the block itself raised, which is why it is not re-raised.
    """
    for connection in opened:
        try:
            await asyncio.wait_for(connection.close(), _CLOSE_TIMEOUT_S)
        except Exception as exc:  # noqa: BLE001 - never replace the block's own error
            print(f"warning: closing a connection failed: {exc!r}", file=sys.stderr)  # noqa: T201


def _compile(source: str, name: str, *, allow_await: bool) -> object:
    """Compile one of the three texts so a traceback shows its lines."""
    filename = f"<doc-{name}>"
    linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
    flags = ast.PyCF_ALLOW_TOP_LEVEL_AWAIT if allow_await else 0
    return compile(source, filename, "exec", flags=flags)


async def _run_in_loop(texts: list[tuple[str, str]], namespace: dict[str, object]) -> None:
    """Run each text with top-level ``await`` allowed, in order, in one namespace."""
    for name, source in texts:
        if not source.strip():
            continue
        result = eval(_compile(source, name, allow_await=True), namespace)  # noqa: S307
        if inspect.iscoroutine(result):
            await result


def main(prelude: str, block: str, checks: str, *, script: bool, ready: str = "") -> None:
    """Run ``prelude``, ``block`` and ``checks`` in one namespace, then close connections.

    Args:
        prelude: Code that binds the names the block assumes.
        block: The documentation block's text, unchanged.
        checks: The row's invocations and assertions, run after the block.
        script: ``False`` runs all three inside one running event loop. ``True`` runs the
            prelude and the block as a plain script with no loop running, for a block that
            calls ``asyncio.run`` itself, and then runs the checks in a fresh loop.
        ready: A path to create once the driver is set up and nothing of the row has run
            yet. Empty means no signal.
    """
    _refuse_network()
    opened = _track_connections()
    if ready:
        Path(ready).write_text("ready", encoding="utf-8")
    namespace: dict[str, object] = {"__name__": "__main__", "__file__": __file__}
    texts = [("prelude", prelude), ("block", block), ("checks", checks)]

    async def in_loop() -> None:
        try:
            await _run_in_loop(texts, namespace)
        finally:
            await _close_all(opened)

    if script:
        try:
            exec(_compile(prelude, "prelude", allow_await=False), namespace)  # noqa: S102
            exec(_compile(block, "block", allow_await=False), namespace)  # noqa: S102
            if checks.strip():
                asyncio.run(_run_in_loop([("checks", checks)], namespace))
        finally:
            asyncio.run(_close_all(opened))
    else:
        asyncio.run(in_loop())
    print(COMPLETED, flush=True)  # noqa: T201 - the parent reads this marker
