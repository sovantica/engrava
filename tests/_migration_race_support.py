"""Support for the tests that open one database from two processes at once.

Every child is a ``spawn`` process that installs its own patches, so nothing is
shared with the test process but the files and the events handed over. The
rules the tests built on this module keep:

* **Every wait is bounded.** A rendezvous is a ``multiprocessing`` event waited
  on with a timeout, results come back through a file read with a size cap, and
  every ``join`` has a limit.
* **No child waits for its peer while it holds the write lock.** The one place a
  child blocks is its *hold*, which sits just before it would take the lock, at
  the point where an implementation that decides before locking has already
  taken its stale decision. The peer is free to take the lock meanwhile.
* **A ``finally`` reaps every child.** A child still alive is terminated, then
  killed if it ignores that, and joined, so a stuck child cannot outlive the
  test or leave a lock behind.

The hold is installed on aiosqlite's single statement funnel
(``Connection._execute``), so it can name a statement by its leading text, and
on any ``CoreSchemaMigrator`` method by name. A hold that names something the
code under test does not have simply never fires; the first one that does fire
holds the child, and later ones pass.
"""

from __future__ import annotations

import asyncio
import json
import multiprocessing
import signal
import sqlite3
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from multiprocessing.process import BaseProcess
    from multiprocessing.synchronize import Event

#: How long the test waits for a held child to say it has reached its hold, and
#: how long a held child waits to be released. Spawn plus import is well under
#: this on a loaded host.
RENDEZVOUS_SECONDS = 40.0

#: Bound on one child's whole run after it has been released.
JOIN_SECONDS = 60.0

#: Grace given after ``terminate()`` and again after ``kill()``.
GRACE_SECONDS = 5.0

#: Cap on how much of a result file is read back.
MAX_RESULT_BYTES = 1_000_000


#: The scenarios that open their own connection, so the busy wait applies to it.
_OWN_CONNECTION = frozenset({"factory", "cli", "manager"})


@dataclass(frozen=True)
class ChildSpec:
    """What one child process does, as plain data so it survives ``spawn``.

    Attributes:
        scenario: ``"core"`` opens ``SqliteEngravaCore(conn).ensure_schema()``
            on ``db_path``; ``"extension"`` does the same with a manifest that
            carries ``extension_files``; ``"factory"`` opens the store through
            ``SqliteEngravaCore.from_config`` on ``config_path``; ``"cli"`` runs
            ``engrava --db <db_path> migrate``; ``"manager"`` opens the file
            as a service of an ``EngravaManager`` (the path without a
            configuration); ``"stuck"`` ignores ``SIGTERM`` and never
            finishes, to prove the cleanup.
        db_path: The database file.
        busy_seconds: The connection's own busy wait (``timeout=``). For the
            ``"factory"``, ``"cli"`` and ``"manager"`` scenarios it also replaces the factory's
            fixed five-second ``PRAGMA busy_timeout`` and the connect-time wait,
            so a test can hold a lock "beyond one busy interval" in well under
            a second.
        budget_seconds: Overrides the contention budget, when not ``None``.
        hold_statements: Statement prefixes. The child is held just before it
            executes the first statement that starts with one of them.
        hold_methods: ``CoreSchemaMigrator`` method names. The child is held
            just before the first call of one of them.
        hold_every: Hold at every match instead of the first only; the test
            releases each hold in turn (``held`` is cleared by the test, ``go``
            by the child).
        config_path: The YAML configuration for the ``"factory"`` scenario.
        count_steps: Count the call of every core step body.
        trace: Record every statement the child executes, in order.
        after_open_sql: Statements run and committed after ``ensure_schema``
            returns, for a peer that writes rows once it has migrated.
        extension_name: The manifest name for the ``"extension"`` scenario.
        extension_files: Absolute migration paths for the ``"extension"`` scenario.

    """

    scenario: str
    db_path: str
    busy_seconds: float = 5.0
    budget_seconds: float | None = None
    hold_statements: tuple[str, ...] = ()
    hold_methods: tuple[str, ...] = ()
    hold_every: bool = False
    config_path: str = ""
    count_steps: bool = True
    trace: bool = False
    after_open_sql: tuple[str, ...] = ()
    extension_name: str = "race-ext"
    extension_files: tuple[str, ...] = ()


class _Gate:
    """Holds the child at the first matching point until the test releases it."""

    def __init__(self, held: Event, go: Event, *, every: bool = False) -> None:
        self._held = held
        self._go = go
        self._every = every
        self.fired_at: str | None = None
        self.fired_count = 0
        self.waited_seconds = 0.0

    async def reached(self, label: str) -> None:
        if self.fired_at is not None and not self._every:
            return
        self.fired_at = self.fired_at or label
        self.fired_count += 1
        self._held.set()
        waiting_since = time.monotonic()
        released = await asyncio.get_running_loop().run_in_executor(
            None, self._go.wait, RENDEZVOUS_SECONDS
        )
        self.waited_seconds += time.monotonic() - waiting_since
        if not released:
            msg = f"the hold at {label!r} was never released"
            raise TimeoutError(msg)
        if self._every:
            self._go.clear()


def _install_step_counter(counters: dict[str, int]) -> None:
    """Count the calls of every core step body, keyed by the version the step reaches."""
    from engrava.infrastructure.sqlite.core.migrator import CoreSchemaMigrator

    original_steps = CoreSchemaMigrator._core_migration_steps

    def _count(target: int, body: Any) -> Any:  # noqa: ANN401
        async def _run() -> None:
            counters[str(target)] = counters.get(str(target), 0) + 1
            await body()

        return _run

    def _counted_steps(self: Any) -> Any:  # noqa: ANN401
        return tuple((target, _count(target, body)) for target, body in original_steps(self))

    CoreSchemaMigrator._core_migration_steps = _counted_steps  # type: ignore[method-assign]


def _install_method_holds(names: tuple[str, ...], gate: _Gate) -> None:
    """Hold the child just before the first call of any named ``CoreSchemaMigrator`` method."""
    from engrava.infrastructure.sqlite.core.migrator import CoreSchemaMigrator

    def _holding(name: str, original: Any) -> Any:  # noqa: ANN401
        async def _method(self: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            await gate.reached(f"call {name}")
            return await original(self, *args, **kwargs)

        return _method

    for name in names:
        original = getattr(CoreSchemaMigrator, name, None)
        if original is not None:
            setattr(CoreSchemaMigrator, name, _holding(name, original))


def _install_statement_funnel(spec: ChildSpec, gate: _Gate, trace: list[str]) -> None:
    """Trace statements and hold the child just before the first one a hold names."""
    import aiosqlite

    original_execute = aiosqlite.Connection._execute
    busy_ms = int(spec.busy_seconds * 1000)
    previous: list[str] = [""]

    async def _execute(self: Any, fn: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        statement = args[0] if args and isinstance(args[0], str) else None
        label = statement.strip() if statement is not None else getattr(fn, "__name__", "")
        if spec.trace:
            trace.append(label)
        # A statement that follows itself directly is a retry of one that was busy,
        # which a hold in "every" mode must not hold a second time.
        # The budget's own cuts of the busy timeout sit between the attempts and
        # are not part of what is being retried.
        is_timeout_cut = label.startswith("PRAGMA busy_timeout")
        retry = previous[0] == label
        if not is_timeout_cut:
            previous[0] = label
        if (
            statement is not None
            and statement.strip().startswith(spec.hold_statements)
            and not retry
        ):
            await gate.reached(f"statement {label[:60]}")
        if spec.scenario in _OWN_CONNECTION and label == "PRAGMA busy_timeout=5000":
            args = (f"PRAGMA busy_timeout={busy_ms}", *args[1:])
        return await original_execute(self, fn, *args, **kwargs)

    aiosqlite.Connection._execute = _execute  # type: ignore[method-assign]


def _install_connect_timeout(busy_seconds: float) -> None:
    """Give the connections the factory and the CLI open a short connect-time busy wait."""
    from engrava.infrastructure import service_manager
    from engrava.infrastructure.sqlite import aiosqlite_connect, engrava_core

    original = aiosqlite_connect.connect

    async def _connect(database: str, **kwargs: Any) -> Any:  # noqa: ANN401
        kwargs.setdefault("timeout", busy_seconds)
        return await original(database, **kwargs)

    aiosqlite_connect.connect = _connect  # type: ignore[assignment]
    engrava_core.connect = _connect  # type: ignore[assignment]
    service_manager.connect = _connect  # type: ignore[assignment]


def _install(spec: ChildSpec, gate: _Gate, trace: list[str], counters: dict[str, int]) -> None:
    """Install this child's patches. The child is a fresh process, so none is undone."""
    if spec.budget_seconds is not None:
        from engrava.infrastructure.sqlite import contention

        contention.MIGRATION_CONTENTION_BUDGET_SECONDS = spec.budget_seconds
    if spec.count_steps:
        _install_step_counter(counters)
    _install_method_holds(spec.hold_methods, gate)
    _install_statement_funnel(spec, gate, trace)
    if spec.scenario in _OWN_CONNECTION:
        _install_connect_timeout(spec.busy_seconds)


def _stay_stuck(started: Event) -> None:
    """Ignore ``SIGTERM`` and never return, so only a kill can end this process."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    started.set()
    while True:
        time.sleep(1.0)


async def _open_core(spec: ChildSpec, result: dict[str, Any], gate: _Gate) -> None:
    import aiosqlite

    from engrava import SqliteEngravaCore
    from engrava.domain.manifest import ExtensionManifest
    from engrava.domain.protocols.hooks import DefaultEngravaHooks

    if spec.scenario == "factory":
        store = await SqliteEngravaCore.from_config(spec.config_path)
        await store.close()
        return
    if spec.scenario == "manager":
        from engrava.infrastructure.service_manager import EngravaManager

        path = Path(spec.db_path)
        async with EngravaManager(data_dir=path.parent) as manager:
            await manager.get_store(path.stem)
        return
    manifests = []
    if spec.scenario == "extension":
        manifests.append(
            ExtensionManifest(
                name=spec.extension_name,
                version="1.0.0",
                hooks_class=DefaultEngravaHooks,
                schema_migrations=[Path(p) for p in spec.extension_files],
            )
        )
    conn = await aiosqlite.connect(spec.db_path, timeout=spec.busy_seconds)
    conn.row_factory = aiosqlite.Row
    try:
        store = SqliteEngravaCore(conn, manifests=manifests)
        began = time.monotonic()
        try:
            await store.ensure_schema()
        finally:
            # The call itself, less the time the test held it (the gate's total).
            result["ensure_schema_seconds"] = time.monotonic() - began - gate.waited_seconds
        for statement in spec.after_open_sql:
            await conn.execute(statement)
        await conn.commit()
    finally:
        result["in_transaction_after"] = conn.in_transaction
        await conn.close()


async def _child(
    spec: ChildSpec, held: Event, go: Event, result: dict[str, Any], gate: _Gate
) -> None:
    try:
        await _open_core(spec, result, gate)
    except BaseException as exc:  # noqa: BLE001 - the parent reads the outcome from the file
        result["error"] = {"type": type(exc).__name__, "message": str(exc)}
    result["held_at"] = gate.fired_at


def _run_cli(spec: ChildSpec, result: dict[str, Any]) -> None:
    """Run ``engrava --db <db_path> migrate`` in this process and record its outcome."""
    from click.testing import CliRunner

    from engrava.cli.main import cli

    outcome = CliRunner().invoke(cli, ["--db", spec.db_path, "migrate"])
    result["exit_code"] = outcome.exit_code
    result["output"] = outcome.output
    if outcome.exit_code != 0:
        result["error"] = {"type": "CliExit", "message": outcome.output}


def run_child(spec: ChildSpec, held: Event, go: Event, result_path: str) -> None:
    """Entry point of one child process. Writes its outcome to ``result_path``."""
    trace: list[str] = []
    counters: dict[str, int] = {}
    gate = _Gate(held, go, every=spec.hold_every)
    result: dict[str, Any] = {
        "error": None,
        "spec": asdict(spec),
        "trace": trace,
        "counters": counters,
        "held_at": None,
    }
    try:
        if spec.scenario == "stuck":
            _stay_stuck(held)
        _install(spec, gate, trace, counters)
        if spec.scenario == "cli":
            _run_cli(spec, result)
        else:
            asyncio.run(_child(spec, held, go, result, gate))
    except BaseException as exc:  # noqa: BLE001 - recorded, not raised, so the file exists
        result["error"] = {"type": type(exc).__name__, "message": str(exc)}
    result["held_at"] = gate.fired_at
    result["held_count"] = gate.fired_count
    target = Path(result_path)
    target.with_suffix(".tmp").write_text(json.dumps(result), encoding="utf-8")
    target.with_suffix(".tmp").replace(target)


def read_result(path: Path) -> dict[str, Any]:
    """Read a child's result file, at most ``MAX_RESULT_BYTES`` of it."""
    with path.open("rb") as handle:
        raw = handle.read(MAX_RESULT_BYTES)
    parsed: dict[str, Any] = json.loads(raw)
    return parsed


def reap(process: BaseProcess) -> None:
    """Join ``process``; terminate it if it is still alive, kill it if that is ignored."""
    process.join(0)
    if not process.is_alive():
        return
    process.terminate()
    process.join(GRACE_SECONDS)
    if process.is_alive():
        process.kill()
        process.join(GRACE_SECONDS)


@dataclass
class Child:
    """A started child and the files and events that belong to it."""

    process: BaseProcess
    held: Event
    go: Event
    result_path: Path

    def result(self) -> dict[str, Any]:
        assert self.process.exitcode == 0, f"child exited with {self.process.exitcode}"
        return read_result(self.result_path)


def start_child(spec: ChildSpec, results_dir: Path, name: str, spawned: list[BaseProcess]) -> Child:
    """Start one child. It is added to ``spawned`` before it starts, for the cleanup."""
    ctx = multiprocessing.get_context("spawn")
    held, go = ctx.Event(), ctx.Event()
    result_path = results_dir / f"{name}.json"
    process = ctx.Process(target=run_child, args=(spec, held, go, str(result_path)), name=name)
    spawned.append(process)
    process.start()
    return Child(process, held, go, result_path)


def wait_for(child: Child, event: Event, what: str, seconds: float = RENDEZVOUS_SECONDS) -> None:
    """Wait for ``event``, failing early if the child dies without setting it."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if event.wait(0.1):
            return
        if not child.process.is_alive():
            break
    msg = f"{child.process.name} never reached {what} (exit code {child.process.exitcode})"
    raise AssertionError(msg)


def finish(child: Child, seconds: float = JOIN_SECONDS) -> None:
    """Join a child within ``seconds`` or fail; the caller's ``finally`` reaps it."""
    child.process.join(seconds)
    assert not child.process.is_alive(), f"{child.process.name} did not finish within {seconds}s"


def run_held_then_peer(
    held_spec: ChildSpec,
    peer_spec: ChildSpec,
    results_dir: Path,
    spawned: list[BaseProcess] | None = None,
    join_seconds: float = JOIN_SECONDS,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Hold child B before its lock, let child A finish, then release B.

    B starts first and is held at its hold point. A then runs to completion
    with no hold. Only after A has exited is B released, so B resumes against
    a database A has already migrated. The processes are appended to
    ``spawned`` (a new list when ``None``) and reaped in the ``finally``.

    Args:
        held_spec: What B does; it must name a hold.
        peer_spec: What A does; it must not hold.
        results_dir: Where the result files go.
        spawned: Receives every started process, for tests that inspect them.
        join_seconds: Bound on how long either child may run after it is released.

    Returns:
        ``(B's result, A's result)``.

    """
    processes: list[BaseProcess] = [] if spawned is None else spawned
    try:
        held = start_child(held_spec, results_dir, "held", processes)
        wait_for(held, held.held, "its hold point")
        peer = start_child(peer_spec, results_dir, "peer", processes)
        finish(peer, join_seconds)
        held.go.set()
        finish(held, join_seconds)
        return held.result(), peer.result()
    finally:
        for process in processes:
            reap(process)


def record_statements(monkeypatch: Any) -> list[str]:  # noqa: ANN401 - a pytest MonkeyPatch
    """Record, in order, every statement aiosqlite executes in this process.

    Returns the list the statements are appended to. A statement is recorded as
    its stripped text; a commit or rollback as its method name. The patch is
    undone by ``monkeypatch`` at the end of the test.
    """
    import aiosqlite

    statements: list[str] = []
    original = aiosqlite.Connection._execute

    async def _recording(self: Any, fn: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        statement = args[0] if args and isinstance(args[0], str) else None
        if statement is not None:
            statements.append(statement.strip())
        elif fn.__name__ in {"commit", "rollback"}:
            statements.append(fn.__name__)
        return await original(self, fn, *args, **kwargs)

    monkeypatch.setattr(aiosqlite.Connection, "_execute", _recording)
    return statements


def _wait_for_hold_or_exit(child: Child, seconds: float = RENDEZVOUS_SECONDS) -> bool:
    """Wait until the child is held (``True``) or has exited (``False``)."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if child.held.wait(0.1):
            return True
        if not child.process.is_alive():
            return False
    msg = f"{child.process.name} neither reached a hold nor exited within {seconds}s"
    raise AssertionError(msg)


def run_against_peer_lock(
    spec: ChildSpec,
    db_path: Path,
    results_dir: Path,
    *,
    peer_statements: tuple[str, ...],
    hold_seconds: float,
    max_holds: int = 1,
    spawned: list[BaseProcess] | None = None,
) -> dict[str, Any]:
    """Run one child that is held before its lock, against a peer that takes the lock itself.

    The child starts and is held at its hold point (holding nothing). The test
    process, as the peer, then runs ``peer_statements`` on its own connection to
    take the lock or snapshot it wants to hold, releases the child, keeps what it
    took for ``hold_seconds`` and ends it with ``ROLLBACK``. The peer never waits
    for the child while it holds anything; it only sleeps for a fixed, bounded
    time. With ``max_holds`` above one the child (``hold_every``) is held again
    at its next match and the peer repeats.

    Args:
        spec: The child. It must name a hold.
        db_path: The database file the peer connects to.
        results_dir: Where the result file goes.
        peer_statements: Run in order on the peer connection after the child is
            held; the lock they take lasts until the ``ROLLBACK`` that follows.
        hold_seconds: How long the peer keeps the lock or snapshot, per hold.
        max_holds: How many times the peer repeats, when the child is held again.
        spawned: Receives the started process, for tests that inspect it.

    Returns:
        The child's result.

    """
    processes: list[BaseProcess] = [] if spawned is None else spawned
    peer: sqlite3.Connection | None = None
    try:
        child = start_child(spec, results_dir, "opener", processes)
        holds = 0
        reached = _wait_for_hold_or_exit(child)
        while reached and holds < max_holds:
            child.held.clear()
            peer = sqlite3.connect(db_path, timeout=0, isolation_level=None)
            for statement in peer_statements:
                peer.execute(statement).fetchall()
            child.go.set()
            time.sleep(hold_seconds)
            peer.execute("ROLLBACK")
            peer.close()
            peer = None
            holds += 1
            reached = holds < max_holds and _wait_for_hold_or_exit(child)
        finish(child)
        return child.result()
    finally:
        if peer is not None:
            peer.close()
        for process in processes:
            reap(process)
