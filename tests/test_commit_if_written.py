"""One helper commits what a write call wrote, or closes what it opened.

``SqliteEngravaCore._commit_if_written`` is the single finalization shared by
every guarded write that can turn out to have written nothing:
``_insert_derived_row``, ``_insert_derived_edge``, ``cleanup_expired``,
``delete_thought``, ``update_edge``, ``delete_edge``, ``flush_access_buffer``
and ``run_hygiene``. (The bodies of ``cleanup_expired`` and ``run_hygiene`` live
in ``LifecycleService``, which reaches the helper as
``self._core._commit_if_written``.) It commits through ``_maybe_commit`` when
the call wrote something, and otherwise rolls back only a transaction the call
itself opened and that is still open.

Three things are pinned here:

* the helper's contract, on real SQLite connections: what it commits, what it
  rolls back, what it leaves alone, which connection it reads, and that every
  failure and cancellation reaches the caller as the same exception object;
* the shape of the eight call sites, with an ``ast`` check over
  ``engrava_core.py`` (six sites) and ``core/lifecycle.py`` (the two in
  ``LifecycleService``) that rejects a site that finalizes inline or only on some paths, and a set
  of synthetic sources that shows the checker accepts a reformatting and
  rejects each of those;
* two behaviours of SQLite itself that the "did this call write anything"
  decisions rely on, so that a SQLite release that changes either fails here
  instead of leaving the store tests that cover them passing for the wrong
  reason.
"""

from __future__ import annotations

import ast
import asyncio
import sqlite3
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING

import aiosqlite
import pytest

from engrava import SqliteEngravaCore
from engrava.infrastructure.sqlite import engrava_core as core_module
from engrava.infrastructure.sqlite.core import lifecycle as lifecycle_module
from tests._cancel_unit_support import waited

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

# ---------------------------------------------------------------------------
# Real-connection fixtures and helpers
# ---------------------------------------------------------------------------


@pytest.fixture
async def db_path(tmp_path: Path) -> str:
    """A file-backed WAL database with the schema and an empty ``sentinel`` table.

    ``sentinel`` stands in for "a pending write": a row inserted inside an open
    transaction is visible to the writing connection at once and to an
    independent connection only after a commit.
    """
    path = str(tmp_path / "commit-if-written.db")
    conn = await aiosqlite.connect(path)
    try:
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA journal_mode=WAL")
        await SqliteEngravaCore(conn).ensure_schema()
        await conn.execute("CREATE TABLE sentinel (marker TEXT PRIMARY KEY)")
        await conn.commit()
    finally:
        await conn.close()
    return path


@pytest.fixture
async def store(db_path: str) -> AsyncIterator[SqliteEngravaCore]:
    """A store over its own connection to *db_path*, closed on teardown."""
    conn = await aiosqlite.connect(db_path)
    try:
        conn.row_factory = aiosqlite.Row
        yield SqliteEngravaCore(conn)
    finally:
        await conn.close()


async def _begin_pending_write(conn: aiosqlite.Connection, marker: str) -> None:
    """Open a write transaction on *conn* and insert one uncommitted ``sentinel`` row."""
    await conn.execute("BEGIN IMMEDIATE")
    await conn.execute("INSERT INTO sentinel (marker) VALUES (?)", (marker,))
    assert conn.in_transaction is True


async def _markers_seen_by(conn: aiosqlite.Connection) -> list[str]:
    """The ``sentinel`` rows visible to *conn* (its own pending rows included)."""
    cursor = await conn.execute("SELECT marker FROM sentinel ORDER BY marker")
    return [row[0] for row in await cursor.fetchall()]


async def _markers_seen_by_a_reader(db_path: str) -> list[str]:
    """The ``sentinel`` rows an independent connection sees, i.e. only committed ones."""
    reader = await aiosqlite.connect(db_path)
    try:
        return await _markers_seen_by(reader)
    finally:
        await reader.close()


class _CallRecorder:
    """Counts awaited calls and delegates to the original coroutine function."""

    def __init__(self, original: Callable[[], Awaitable[None]]) -> None:
        self._original = original
        self.calls = 0

    async def __call__(self) -> None:
        self.calls += 1
        await self._original()


# ---------------------------------------------------------------------------
# 1. The helper's contract
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestCommitIfWritten:
    """What ``_commit_if_written`` commits, rolls back and leaves alone."""

    @pytest.mark.parametrize("opened_transaction", [True, False])
    async def test_a_call_that_wrote_commits_through_maybe_commit(
        self,
        store: SqliteEngravaCore,
        db_path: str,
        monkeypatch: pytest.MonkeyPatch,
        opened_transaction: bool,
    ) -> None:
        spy = _CallRecorder(store._maybe_commit)
        monkeypatch.setattr(store, "_maybe_commit", spy)
        await _begin_pending_write(store._db, "written")
        assert await _markers_seen_by_a_reader(db_path) == []

        await store._commit_if_written(wrote_anything=True, opened_transaction=opened_transaction)

        assert spy.calls == 1
        assert await _markers_seen_by_a_reader(db_path) == ["written"]
        assert store._db.in_transaction is False

    async def test_nothing_written_rolls_back_a_transaction_the_call_opened(
        self, store: SqliteEngravaCore, db_path: str
    ) -> None:
        await _begin_pending_write(store._db, "sentinel-row")

        await store._commit_if_written(wrote_anything=False, opened_transaction=True)

        assert await _markers_seen_by_a_reader(db_path) == []
        assert await _markers_seen_by(store._db) == []
        assert store._db.in_transaction is False

    async def test_nothing_written_leaves_a_caller_transaction_open(
        self, store: SqliteEngravaCore, db_path: str
    ) -> None:
        await _begin_pending_write(store._db, "caller-pending")

        await store._commit_if_written(wrote_anything=False, opened_transaction=False)

        assert store._db.in_transaction is True
        assert await _markers_seen_by(store._db) == ["caller-pending"]
        assert await _markers_seen_by_a_reader(db_path) == []

        # The caller's own commit still publishes what it had pending.
        await store._db.commit()
        assert await _markers_seen_by_a_reader(db_path) == ["caller-pending"]

    async def test_nothing_written_without_an_open_transaction_issues_no_commit_or_rollback(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rollbacks = _CallRecorder(store._db.rollback)
        commits = _CallRecorder(store._db.commit)
        monkeypatch.setattr(store._db, "rollback", rollbacks)
        monkeypatch.setattr(store._db, "commit", commits)
        assert store._db.in_transaction is False

        await store._commit_if_written(wrote_anything=False, opened_transaction=True)

        assert rollbacks.calls == 0
        assert commits.calls == 0
        assert store._db.in_transaction is False

    async def test_inside_a_suspend_window_a_write_is_not_committed_until_the_window_exits(
        self, store: SqliteEngravaCore, db_path: str
    ) -> None:
        async with store.suspend_auto_commit():
            await _begin_pending_write(store._db, "windowed")

            await store._commit_if_written(wrote_anything=True, opened_transaction=False)

            assert store._db.in_transaction is True
            assert await _markers_seen_by_a_reader(db_path) == []

        assert store._db.in_transaction is False
        assert await _markers_seen_by_a_reader(db_path) == ["windowed"]

    async def test_inside_a_suspend_window_nothing_written_leaves_the_window_transaction(
        self, store: SqliteEngravaCore, db_path: str
    ) -> None:
        async with store.suspend_auto_commit():
            await _begin_pending_write(store._db, "windowed")

            await store._commit_if_written(wrote_anything=False, opened_transaction=False)

            assert store._db.in_transaction is True
            assert await _markers_seen_by(store._db) == ["windowed"]

        assert await _markers_seen_by_a_reader(db_path) == ["windowed"]


@pytest.mark.integration
class TestTheConnectionIsReadLive:
    """``_db`` is replaced on quarantine, so the helper reads it on every call."""

    async def test_a_second_call_acts_on_the_replacement_not_the_original(
        self, store: SqliteEngravaCore
    ) -> None:
        original = store._db
        replacement = await aiosqlite.connect(":memory:")
        try:
            await replacement.execute("CREATE TABLE sentinel (marker TEXT PRIMARY KEY)")
            await replacement.commit()

            await _begin_pending_write(original, "original-first")
            await store._commit_if_written(wrote_anything=False, opened_transaction=True)
            assert original.in_transaction is False

            store._db = replacement
            await _begin_pending_write(replacement, "replacement")
            await _begin_pending_write(original, "original-second")

            await store._commit_if_written(wrote_anything=False, opened_transaction=True)

            assert replacement.in_transaction is False
            assert await _markers_seen_by(replacement) == []
            assert original.in_transaction is True
            assert await _markers_seen_by(original) == ["original-second"]
        finally:
            await replacement.close()
            await original.rollback()

    async def test_a_commit_after_the_swap_lands_on_the_replacement(
        self, store: SqliteEngravaCore
    ) -> None:
        original = store._db
        replacement = await aiosqlite.connect(":memory:")
        try:
            await replacement.execute("CREATE TABLE sentinel (marker TEXT PRIMARY KEY)")
            await replacement.commit()
            store._db = replacement
            await _begin_pending_write(replacement, "replacement")
            await _begin_pending_write(original, "original")

            await store._commit_if_written(wrote_anything=True, opened_transaction=True)

            assert replacement.in_transaction is False
            assert await _markers_seen_by(replacement) == ["replacement"]
            assert original.in_transaction is True
        finally:
            await replacement.close()
            await original.rollback()


# ---------------------------------------------------------------------------
# 2. Failures and cancellations reach the caller unchanged
# ---------------------------------------------------------------------------


class _ParkedCall:
    """A stand-in coroutine function that blocks until cancelled and records the cancellation."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.cancellations: list[BaseException] = []

    async def __call__(self) -> None:
        self.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError as exc:
            self.cancellations.append(exc)
            raise


async def _cancel_while_parked(
    helper_call: Awaitable[None], parked: _ParkedCall
) -> BaseException | None:
    """Run *helper_call* until it parks in *parked*, cancel it, return what reached its caller.

    Returns ``None`` when the cancellation was swallowed. If the helper call
    fails before it parks, that failure is raised here instead of waiting
    for a park that never comes.
    """

    async def run() -> BaseException | None:
        try:
            await helper_call
        except asyncio.CancelledError as exc:
            return exc
        return None

    task = asyncio.create_task(run())
    started = asyncio.ensure_future(parked.started.wait())
    try:
        await asyncio.wait({task, started}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        started.cancel()
    if not parked.started.is_set():
        pytest.fail(f"the helper call ended without reaching the parked call: {task.result()!r}")
    task.cancel()
    return await task


@pytest.mark.integration
class TestFailuresPropagateUnchanged:
    """The helper adds no error handling: it never swallows or replaces anything."""

    async def test_a_failing_commit_reaches_the_caller_as_the_same_exception(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        failure = sqlite3.OperationalError("injected commit failure")

        async def failing_maybe_commit() -> None:
            raise failure

        monkeypatch.setattr(store, "_maybe_commit", failing_maybe_commit)

        with pytest.raises(sqlite3.OperationalError) as caught:
            await store._commit_if_written(wrote_anything=True, opened_transaction=True)

        assert caught.value is failure

    async def test_a_failing_rollback_reaches_the_caller_as_the_same_exception(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        failure = sqlite3.OperationalError("injected rollback failure")

        async def failing_rollback() -> None:
            raise failure

        await _begin_pending_write(store._db, "pending")
        monkeypatch.setattr(store._db, "rollback", failing_rollback)

        with pytest.raises(sqlite3.OperationalError) as caught:
            await store._commit_if_written(wrote_anything=False, opened_transaction=True)

        assert caught.value is failure

    async def test_a_cancellation_during_the_commit_reaches_the_caller_unchanged(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        parked = _ParkedCall()
        monkeypatch.setattr(store, "_maybe_commit", parked)

        reached_the_caller = await _cancel_while_parked(
            store._commit_if_written(wrote_anything=True, opened_transaction=True), parked
        )

        assert len(parked.cancellations) == 1
        assert reached_the_caller is parked.cancellations[0]

    async def test_a_cancellation_during_the_rollback_waits_for_it_and_then_reaches_the_caller(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The rollback is settled: it runs to the end, then the cancellation propagates."""
        started = asyncio.Event()
        release = asyncio.Event()
        original = store._db.rollback
        rolled_back: list[bool] = []

        async def gated_rollback() -> None:
            started.set()
            await waited(release)
            await original()
            rolled_back.append(True)

        await _begin_pending_write(store._db, "pending")
        monkeypatch.setattr(store._db, "rollback", gated_rollback)

        task = asyncio.create_task(
            store._commit_if_written(wrote_anything=False, opened_transaction=True)
        )
        async with asyncio.timeout(5):
            await started.wait()
            task.cancel("cancelled during the rollback")
            await asyncio.sleep(0)
            still_waiting = not task.done()
            release.set()
            with pytest.raises(asyncio.CancelledError) as caught:
                await task

        # State first: the rollback ran to the end, and it was not the rollback that was cancelled.
        assert rolled_back == [True]
        assert store._db.in_transaction is False
        assert still_waiting
        assert caught.value.args == ("cancelled during the rollback",)


# ---------------------------------------------------------------------------
# 3. The shape of the eight call sites (static check over engrava_core.py and lifecycle.py)
# ---------------------------------------------------------------------------

_HELPER = "_commit_if_written"
_CLASS = "SqliteEngravaCore"
_SERVICE_CLASS = "LifecycleService"

#: The eight finalization sites, each with the expression it passes as
#: ``wrote_anything``. The expression is the site's own computation of whether
#: the call wrote, so the check pins each site's own computation.
_SITES: dict[str, str] = {
    "_insert_derived_row": "inserted",
    "_insert_derived_edge": "inserted",
    "cleanup_expired": "wrote_anything",
    "delete_thought": "result.wrote_anything",
    "update_edge": "wrote_anything",
    "delete_edge": "deleted",
    "flush_access_buffer": "cursor.rowcount > 0",
    "run_hygiene": "wrote_anything",
}

#: The two sites whose body lives in ``LifecycleService``. The facade keeps a
#: delegating stub for each, so the helper call is read from the service, where
#: the receiver is ``self._core``.
_MOVED_SITES = frozenset({"cleanup_expired", "run_hygiene"})

#: The service method that holds each moved site's helper call. ``cleanup_expired``
#: works in batches: its entry point loops over batches and holds no finalization,
#: and the one helper call sits in the batch method, once per batch, after that
#: batch's candidate loop and outside it.
_SERVICE_METHOD_OF_MOVED_SITE: dict[str, str] = {
    "cleanup_expired": "_cleanup_expired_batch",
    "run_hygiene": "run_hygiene",
}

#: Attribute names a finalization site must not use directly.
_FORBIDDEN_AT_A_SITE = frozenset({"_maybe_commit", "rollback", "commit"})

_FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


def _parents(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    """Map every node to its parent."""
    return {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}


def _is_call_of(node: ast.AST, attribute: str) -> bool:
    """Whether *node* is ``<anything>.<attribute>(...)``."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == attribute
    )


def _is_helper_call(node: ast.AST, *, through_core: bool = False) -> bool:
    """Whether *node* is ``self._commit_if_written(...)``.

    With *through_core* it is ``self._core._commit_if_written(...)`` instead,
    the receiver a collaborator reaches the facade's helper through.
    """
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == _HELPER
    ):
        return False
    receiver = node.func.value
    if through_core:
        return (
            isinstance(receiver, ast.Attribute)
            and receiver.attr == "_core"
            and isinstance(receiver.value, ast.Name)
            and receiver.value.id == "self"
        )
    return isinstance(receiver, ast.Name) and receiver.id == "self"


def _expression_dump(source: str) -> str:
    """The canonical AST dump of one expression, immune to layout and parentheses."""
    return ast.dump(ast.parse(source, mode="eval").body)


def _methods_of_the_class(tree: ast.Module, class_name: str) -> dict[str, _FunctionNode]:
    """The methods defined directly in the body of class *class_name*, by name."""
    cls = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    return {node.name: node for node in cls.body if isinstance(node, _FunctionNode)}


def _site_violations(
    source: str,
    sites: dict[str, str],
    *,
    class_name: str = _CLASS,
    through_core: bool = False,
) -> list[str]:
    """Every way a finalization site in *source* is not one awaited helper call.

    A site is correct when its method holds exactly one ``await
    self._commit_if_written(...)`` statement that is reached without passing
    through a branch, loop or ``try``; the call passes two keyword arguments,
    ``wrote_anything`` (the site's own expression) and ``opened_transaction``
    (the site's own local of that name); and the method names neither
    ``_maybe_commit``, ``commit`` nor ``rollback`` anywhere else. The methods
    are looked up in class *class_name*; with *through_core* the helper is
    called on ``self._core`` (a collaborator's receiver) instead of ``self``.
    """
    tree = ast.parse(source)
    parents = _parents(tree)
    methods = _methods_of_the_class(tree, class_name)
    violations: list[str] = []
    for name, expected_wrote in sites.items():
        method = methods.get(name)
        if method is None:
            violations.append(f"{name}: method not found")
            continue
        violations.extend(
            f"{name}: line {node.lineno} uses .{node.attr}"
            for node in ast.walk(method)
            if isinstance(node, ast.Attribute) and node.attr in _FORBIDDEN_AT_A_SITE
        )
        calls = [
            node for node in ast.walk(method) if _is_helper_call(node, through_core=through_core)
        ]
        if len(calls) != 1:
            violations.append(f"{name}: {len(calls)} helper calls, expected exactly 1")
            continue
        call = calls[0]
        assert isinstance(call, ast.Call)
        violations.extend(_call_shape_violations(name, call, expected_wrote))
        violations.extend(_placement_violations(name, method, call, parents))
    return violations


def _placement_violations(
    name: str, method: _FunctionNode, call: ast.Call, parents: dict[ast.AST, ast.AST]
) -> list[str]:
    """Violations in where the helper call sits within its method.

    The call must be an awaited expression statement, and any enclosing node
    between it and the method must be a ``with`` block (the write lock): a
    helper reached only through a branch, a loop or a ``try`` is a partial
    finalization.
    """
    ancestors: list[ast.AST] = []
    node: ast.AST = call
    while parents[node] is not method:
        node = parents[node]
        ancestors.append(node)
    if not (
        len(ancestors) >= 2
        and isinstance(ancestors[0], ast.Await)
        and isinstance(ancestors[1], ast.Expr)
    ):
        return [f"{name}: helper call is not an awaited expression statement"]
    return [
        f"{name}: helper call sits under a {type(ancestor).__name__}, not straight in the method"
        for ancestor in ancestors[2:]
        if not isinstance(ancestor, ast.With | ast.AsyncWith)
    ]


def _call_shape_violations(name: str, call: ast.Call, expected_wrote: str) -> list[str]:
    """Violations in the argument list of one helper call."""
    violations: list[str] = []
    if call.args:
        violations.append(f"{name}: helper call passes positional arguments")
    keywords = {keyword.arg: keyword.value for keyword in call.keywords}
    if len(call.keywords) != 2 or set(keywords) != {"wrote_anything", "opened_transaction"}:
        violations.append(
            f"{name}: helper call must pass exactly wrote_anything= and opened_transaction="
        )
        return violations
    if ast.dump(keywords["wrote_anything"]) != _expression_dump(expected_wrote):
        violations.append(f"{name}: wrote_anything is not `{expected_wrote}`")
    if ast.dump(keywords["opened_transaction"]) != _expression_dump("opened_transaction"):
        violations.append(f"{name}: opened_transaction is not the method's own local")
    return violations


def _has_an_if_ancestor(
    node: ast.AST, function: _FunctionNode, parents: dict[ast.AST, ast.AST]
) -> bool:
    """Whether an ``if`` sits between *node* and *function*."""
    while parents[node] is not function:
        node = parents[node]
        if isinstance(node, ast.If):
            return True
    return False


def _is_reference_to(node: ast.AST, attribute: str) -> bool:
    """Whether *node* is ``<anything>.<attribute>`` handed on, such as ``self._db.rollback``."""
    return isinstance(node, ast.Attribute) and node.attr == attribute


def _functions_pairing_a_commit_with_a_conditional_rollback(source: str) -> set[str]:
    """Names of functions whose body calls ``_maybe_commit`` and rolls back under an ``if``.

    A rollback is a call of ``rollback``, or ``rollback`` handed to the settle helper, which
    runs it (``self._db.rollback`` passed on, not called).
    """
    tree = ast.parse(source)
    parents = _parents(tree)
    found: set[str] = set()
    for function in ast.walk(tree):
        if not isinstance(function, _FunctionNode):
            continue
        commits = [node for node in ast.walk(function) if _is_call_of(node, "_maybe_commit")]
        rollbacks = [
            node
            for node in ast.walk(function)
            if _is_call_of(node, "rollback") or _is_reference_to(node, "rollback")
        ]
        if commits and any(_has_an_if_ancestor(r, function, parents) for r in rollbacks):
            found.add(function.name)
    return found


def _core_source() -> str:
    """The text of ``engrava_core.py`` as imported."""
    return Path(core_module.__file__).read_text(encoding="utf-8")


def _lifecycle_source() -> str:
    """The text of ``core/lifecycle.py`` as imported."""
    return Path(lifecycle_module.__file__).read_text(encoding="utf-8")


class TestEverySiteCallsTheHelper:
    """The real ``engrava_core.py`` and ``core/lifecycle.py``: eight sites, one helper."""

    def test_each_of_the_eight_sites_is_one_awaited_helper_call(self) -> None:
        facade_sites = {name: expr for name, expr in _SITES.items() if name not in _MOVED_SITES}
        moved_sites = {name: expr for name, expr in _SITES.items() if name in _MOVED_SITES}
        assert len(facade_sites) == 6
        assert len(moved_sites) == 2

        assert _site_violations(_core_source(), facade_sites) == []
        service_sites = {
            _SERVICE_METHOD_OF_MOVED_SITE[name]: expr for name, expr in moved_sites.items()
        }
        assert (
            _site_violations(
                _lifecycle_source(), service_sites, class_name=_SERVICE_CLASS, through_core=True
            )
            == []
        )

    def test_the_cleanup_entry_point_loops_over_batches_and_finalizes_nothing_itself(self) -> None:
        """Only the batch method commits: the entry point's loop must not finalize a second time."""
        violations = _site_violations(
            _lifecycle_source(),
            {"cleanup_expired": _SITES["cleanup_expired"]},
            class_name=_SERVICE_CLASS,
            through_core=True,
        )
        assert violations == ["cleanup_expired: 0 helper calls, expected exactly 1"], violations

    def test_the_facade_stubs_of_the_lifecycle_sites_hold_no_finalization_of_their_own(
        self,
    ) -> None:
        """A stub that kept an inline commit or its own helper call would finalize twice."""
        for name in sorted(_MOVED_SITES):
            violations = _site_violations(_core_source(), {name: _SITES[name]})
            assert violations == [f"{name}: 0 helper calls, expected exactly 1"], violations

    def test_the_helper_is_the_only_function_pairing_a_commit_with_a_conditional_rollback(
        self,
    ) -> None:
        assert _functions_pairing_a_commit_with_a_conditional_rollback(_core_source()) == {_HELPER}
        assert _functions_pairing_a_commit_with_a_conditional_rollback(_lifecycle_source()) == set()


# ---------------------------------------------------------------------------
# 4. The checker itself: what it accepts and what it rejects
# ---------------------------------------------------------------------------

_SYNTHETIC_SITES = {"write_it": "rows > 0"}


def _core_with_a_method_body(body: str, class_name: str = _CLASS) -> str:
    """A minimal class (the core, by default) whose ``write_it`` method has *body*."""
    method = textwrap.indent(textwrap.dedent(body).strip("\n"), " " * 8)
    return (
        f"class {class_name}:\n"
        "    async def write_it(self):\n"
        "        opened_transaction = not self._db.in_transaction\n"
        "        rows = 1\n"
        f"{method}\n"
        "        return rows\n"
    )


_ACCEPTED_BODIES = {
    "one line": """
    await self._commit_if_written(wrote_anything=rows > 0, opened_transaction=opened_transaction)
    """,
    "multiline with a trailing comma": """
        await self._commit_if_written(
            wrote_anything=rows > 0,
            opened_transaction=opened_transaction,
        )
    """,
    "redundant parentheses": """
        await self._commit_if_written(
            wrote_anything=((rows > 0)), opened_transaction=(opened_transaction)
        )
    """,
    "reordered keywords": """
        await self._commit_if_written(
            opened_transaction=opened_transaction, wrote_anything=rows > 0
        )
    """,
    "inside the write lock": """
        async with self._write_lock:
            await self._commit_if_written(
                wrote_anything=rows > 0, opened_transaction=opened_transaction
            )
    """,
}

_REJECTED_BODIES = {
    "helper only in the if branch, elif rollback kept": """
        if rows > 0:
            await self._commit_if_written(
                wrote_anything=rows > 0, opened_transaction=opened_transaction
            )
        elif opened_transaction and self._db.in_transaction:
            await self._db.rollback()
    """,
    "helper only in the if branch, rollback reordered": """
        if not rows > 0 and opened_transaction and self._db.in_transaction:
            await self._db.rollback()
        elif rows > 0:
            await self._commit_if_written(
                wrote_anything=rows > 0, opened_transaction=opened_transaction
            )
    """,
    "helper only in the if branch, elif dropped": """
        if rows > 0:
            await self._commit_if_written(
                wrote_anything=rows > 0, opened_transaction=opened_transaction
            )
    """,
    "inline copy restored": """
        if rows > 0:
            await self._maybe_commit()
        elif opened_transaction and self._db.in_transaction:
            await self._db.rollback()
    """,
    "inline copy restored next to the helper": """
        await self._commit_if_written(
            wrote_anything=rows > 0, opened_transaction=opened_transaction
        )
        if rows > 0:
            await self._maybe_commit()
    """,
    "direct commit on the connection": """
        await self._commit_if_written(
            wrote_anything=rows > 0, opened_transaction=opened_transaction
        )
        await self._db.commit()
    """,
    "helper called twice": """
        await self._commit_if_written(
            wrote_anything=rows > 0, opened_transaction=opened_transaction
        )
        await self._commit_if_written(
            wrote_anything=rows > 0, opened_transaction=opened_transaction
        )
    """,
    "no finalization at all": """
        pass
    """,
    "another wrote_anything expression": """
        await self._commit_if_written(
            wrote_anything=rows >= 0, opened_transaction=opened_transaction
        )
    """,
    "another opened_transaction argument": """
        await self._commit_if_written(wrote_anything=rows > 0, opened_transaction=True)
    """,
    "positional arguments": """
        await self._commit_if_written(rows > 0, opened_transaction)
    """,
    "a third argument": """
        await self._commit_if_written(
            wrote_anything=rows > 0, opened_transaction=opened_transaction, extra=1
        )
    """,
    "helper not awaited": """
        self._commit_if_written(
            wrote_anything=rows > 0, opened_transaction=opened_transaction
        )
    """,
    "helper under a condition": """
        if opened_transaction:
            await self._commit_if_written(
                wrote_anything=rows > 0, opened_transaction=opened_transaction
            )
    """,
    "helper under a try": """
        try:
            await self._commit_if_written(
                wrote_anything=rows > 0, opened_transaction=opened_transaction
            )
        except ValueError:
            pass
    """,
}


#: The violation each rejected body must be reported for, so a body is not
#: rejected for an incidental reason.
_REJECTED_FOR = {
    "helper only in the if branch, elif rollback kept": "uses .rollback",
    "helper only in the if branch, rollback reordered": "uses .rollback",
    "helper only in the if branch, elif dropped": "sits under a If",
    "inline copy restored": "uses ._maybe_commit",
    "inline copy restored next to the helper": "uses ._maybe_commit",
    "direct commit on the connection": "uses .commit",
    "helper called twice": "2 helper calls",
    "no finalization at all": "0 helper calls",
    "another wrote_anything expression": "wrote_anything is not",
    "another opened_transaction argument": "opened_transaction is not",
    "positional arguments": "positional arguments",
    "a third argument": "must pass exactly",
    "helper not awaited": "not an awaited expression statement",
    "helper under a condition": "sits under a If",
    "helper under a try": "sits under a Try",
}


class TestTheSiteCheckerDiscriminates:
    """The static check accepts a reformatting and rejects each way to bypass the helper."""

    @pytest.mark.parametrize("body", _ACCEPTED_BODIES.values(), ids=_ACCEPTED_BODIES.keys())
    def test_accepts_a_reformatting(self, body: str) -> None:
        source = _core_with_a_method_body(body)
        assert _site_violations(source, _SYNTHETIC_SITES) == []

    @pytest.mark.parametrize("case", _REJECTED_BODIES)
    def test_rejects_a_site_that_is_not_one_awaited_helper_call(self, case: str) -> None:
        source = _core_with_a_method_body(_REJECTED_BODIES[case])
        violations = _site_violations(source, _SYNTHETIC_SITES)
        assert any(_REJECTED_FOR[case] in violation for violation in violations), violations

    def test_every_rejected_body_names_the_violation_it_is_rejected_for(self) -> None:
        assert _REJECTED_FOR.keys() == _REJECTED_BODIES.keys()

    def test_rejects_a_site_whose_method_is_missing(self) -> None:
        source = _core_with_a_method_body("await self._commit_if_written()")
        assert _site_violations(source, {"another_method": "rows"}) == [
            "another_method: method not found"
        ]


class TestTheSiteCheckerReadsTheCollaboratorReceiver:
    """A collaborator reaches the helper as ``self._core._commit_if_written``."""

    @pytest.mark.parametrize("body", _ACCEPTED_BODIES.values(), ids=_ACCEPTED_BODIES.keys())
    def test_accepts_the_same_reformattings_through_the_core(self, body: str) -> None:
        source = _core_with_a_method_body(
            body.replace("self._commit_if_written", "self._core._commit_if_written"),
            _SERVICE_CLASS,
        )
        assert (
            _site_violations(source, _SYNTHETIC_SITES, class_name=_SERVICE_CLASS, through_core=True)
            == []
        )

    def test_rejects_the_facade_receiver_in_a_collaborator(self) -> None:
        source = _core_with_a_method_body(_ACCEPTED_BODIES["one line"], _SERVICE_CLASS)
        violations = _site_violations(
            source, _SYNTHETIC_SITES, class_name=_SERVICE_CLASS, through_core=True
        )
        assert violations == ["write_it: 0 helper calls, expected exactly 1"]

    def test_rejects_an_inline_copy_reached_through_the_core(self) -> None:
        source = _core_with_a_method_body(
            """
            await self._core._commit_if_written(
                wrote_anything=rows > 0, opened_transaction=opened_transaction
            )
            await self._core._maybe_commit()
            """,
            _SERVICE_CLASS,
        )
        violations = _site_violations(
            source, _SYNTHETIC_SITES, class_name=_SERVICE_CLASS, through_core=True
        )
        assert any("uses ._maybe_commit" in violation for violation in violations), violations

    def test_rejects_another_wrote_anything_expression_through_the_core(self) -> None:
        source = _core_with_a_method_body(
            """
            await self._core._commit_if_written(
                wrote_anything=rows >= 0, opened_transaction=opened_transaction
            )
            """,
            _SERVICE_CLASS,
        )
        violations = _site_violations(
            source, _SYNTHETIC_SITES, class_name=_SERVICE_CLASS, through_core=True
        )
        assert any("wrote_anything is not" in violation for violation in violations), violations


_HELPER_ONLY = """
class SqliteEngravaCore:
    async def _commit_if_written(self, *, wrote_anything, opened_transaction):
        if wrote_anything:
            await self._maybe_commit()
        elif opened_transaction and self._db.in_transaction:
            await self._db.rollback()

    async def other(self):
        await self._maybe_commit()

    async def unwind(self):
        if self._db.in_transaction:
            await self._db.rollback()
"""


class TestThePairingCheckerDiscriminates:
    """Only the helper may pair ``_maybe_commit`` with a conditional ``rollback``."""

    def test_finds_the_helper_and_nothing_else_in_a_clean_module(self) -> None:
        assert _functions_pairing_a_commit_with_a_conditional_rollback(_HELPER_ONLY) == {_HELPER}

    def test_finds_a_second_function_that_restores_the_pair(self) -> None:
        source = _HELPER_ONLY + (
            "\n"
            "    async def delete_it(self):\n"
            "        if self.deleted:\n"
            "            await self._maybe_commit()\n"
            "        elif self.opened and self._db.in_transaction:\n"
            "            await self._db.rollback()\n"
        )
        assert _functions_pairing_a_commit_with_a_conditional_rollback(source) == {
            _HELPER,
            "delete_it",
        }

    def test_finds_nothing_when_the_helper_is_gone(self) -> None:
        source = _HELPER_ONLY.replace(
            "elif opened_transaction and self._db.in_transaction:\n"
            "            await self._db.rollback()",
            "pass",
        )
        assert _functions_pairing_a_commit_with_a_conditional_rollback(source) == set()


# ---------------------------------------------------------------------------
# 5. The SQLite behaviour the "did this call write anything" decisions rely on
# ---------------------------------------------------------------------------


def test_rollback_to_does_not_decrement_total_changes() -> None:
    """``ROLLBACK TO`` leaves ``total_changes`` raised by the rolled-back write.

    The delete path that rolls back to its own savepoint when a trigger vetoes
    the delete reports "wrote nothing" by setting a flag by hand, because the
    connection's change counter still shows the rolled-back write. If SQLite
    started to decrement the counter on ``ROLLBACK TO``, that flag would be
    redundant and these tests would stop proving it is needed:
    ``test_a_veto_with_a_fresh_token_returns_false_and_undoes_the_triggers_write`` and
    ``test_an_unconditional_veto_inside_a_raw_caller_transaction_undoes_the_triggers_write``
    in ``tests/test_conditional_delete_atomicity.py``, and
    ``test_caller_transaction_and_audit_row_both_survive_untouched`` in
    ``tests/test_hygiene_journal_append_atomicity.py``.
    """
    conn = sqlite3.connect(":memory:", isolation_level=None)
    try:
        conn.execute("CREATE TABLE t (x)")
        before = conn.total_changes
        conn.execute("BEGIN")
        conn.execute("SAVEPOINT s")
        conn.execute("INSERT INTO t VALUES (1)")
        conn.execute("ROLLBACK TO s")
        assert conn.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 0
        assert conn.total_changes - before == 1, (
            "total_changes no longer stays raised after ROLLBACK TO: the veto branch's "
            "explicit 'wrote nothing' flag is no longer needed, and the tests named in "
            "this docstring no longer prove it"
        )
        conn.execute("RELEASE s")
        conn.execute("ROLLBACK")
    finally:
        conn.close()


async def test_a_pending_full_text_write_is_counted_at_the_next_savepoint() -> None:
    """A pending write to an indexed ``thought`` column is counted when the next savepoint opens.

    The full-text index settles its share of ``total_changes`` for a pending
    write only at the next ``SAVEPOINT``. ``update_edge`` therefore takes its
    sample just inside its own savepoint, after the caller's pending write has
    been counted. If SQLite counted that write at once, sampling before the
    savepoint would be just as correct, and these tests would stop proving the
    placement matters:
    ``test_no_op_update_does_not_commit_the_callers_pending_edit`` and
    ``test_a_journal_veto_that_writes_nothing_commits_nothing`` in
    ``tests/test_partial_field_updates.py``.
    """
    conn = await aiosqlite.connect(":memory:")
    try:
        await SqliteEngravaCore(conn).ensure_schema()
        before = conn.total_changes
        await conn.execute("BEGIN")
        await conn.execute(
            "INSERT INTO thought (thought_id, thought_type, essence, content, priority) "
            "VALUES ('t1', 'OBSERVATION', 'e', 'c', 'P2')"
        )
        after_write = conn.total_changes - before
        await conn.execute("SAVEPOINT probe")
        after_savepoint = conn.total_changes - before
        assert after_savepoint > after_write, (
            "a pending full-text write is no longer counted only at the next SAVEPOINT: "
            "update_edge's in-savepoint sampling point is no longer exercised by the tests "
            "named in this docstring"
        )
        await conn.execute("ROLLBACK")
    finally:
        await conn.close()
