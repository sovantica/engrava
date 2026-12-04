"""No broad exception handler in ``engrava`` can swallow or convert a ``CorruptRecordError``.

A damaged stored record is a store-integrity error: it propagates to the caller, named, from
every path that can meet one. A handler that catches ``Exception`` around a callback (a
provider, a hook, a seam, a producer, an extension entry point, a ``close`` or ``flush`` that a
subclass overrides) would turn it into a failure of that callback, log it away or count it.
Such a handler is easy to add anywhere, so this test walks the syntax tree of every
module under ``src/engrava`` and checks all of them at once.

**The class rule.** A broad handler may stand without a ``CorruptRecordError`` re-raise only if
nothing in its ``try`` body calls code engrava does not own. That covers:

* an overridable method on ``self`` (``flush_access_buffer``, ``close`` and the like);
* a provider, hook, seam, factory, producer or judge;
* a method or dunder of a caller-supplied object, such as ``str()`` or ``repr()`` of a
  caller's exception, or a method of a caller's value;
* an import of extension code.

Every ``ALLOWED`` reason says why the body calls none of these.

**What is broad.** A handler is broad when it can catch a ``CorruptRecordError`` without
naming it: a bare ``except``, or a type that resolves to a class ``CorruptRecordError``
derives from (``Exception``, ``BaseException``, ``EngravaError``), alone or in a tuple;
``contextlib.suppress`` with such a type is the same handler. Types are resolved, not read:
the name is looked up in the module's real namespace (and in the imports and assignments of
the enclosing function), so ``from builtins import Exception as Failure``, ``Failure =
Exception``, ``builtins.Exception`` and ``from contextlib import suppress as ignore`` are
found. A type the check cannot resolve to an exception class fails the test: resolve the
name, or list the handler.

**What passes.** A broad handler passes when

* an earlier handler of the same ``try`` catches ``CorruptRecordError`` and its body is exactly
  one bare ``raise`` (comments aside); or
* an earlier ``except CorruptRecordError as error`` handler does nothing but store the error
  (``pending = error``), and the function later has ``raise pending`` (a deferred re-raise
  that lets required cleanup finish first); or
* it re-raises unconditionally: its body has no ``return``, ``break`` or ``continue``, its
  last top-level statement is a bare ``raise`` or ``raise name`` (optionally ``from``) where
  ``name`` is the handler's own ``as`` name or that of a handler it is nested in, and no other
  ``raise`` in it raises anything else; or
* it is on ``ALLOWED`` below, keyed by module and enclosing function.

An ``ALLOWED`` entry marked ``typed`` stands because an earlier handler of its ``try`` reports
``CorruptRecordError`` itself (the CLI boundary, a close that must let the body's exception
win); the check requires that handler to exist. When unsure, add the re-raise.
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import functools
import importlib
from dataclasses import dataclass
from pathlib import Path

import pytest

import engrava
from engrava.domain.exceptions import CorruptRecordError

_SRC = Path(engrava.__file__).resolve().parent


@dataclass(frozen=True)
class Allowed:
    """Why a handler stands without a re-raise."""

    reason: str
    typed: bool = False


_BOUNDARY = "the CLI boundary: an earlier handler reports it under its own kind and exit code"

#: (module relative to ``src``, enclosing function qualname) -> why the body calls no code
#: engrava does not own, or which earlier handler deals with the corrupt record.
ALLOWED: dict[tuple[str, str], Allowed] = {
    ("engrava/cli/main.py", "_run_command"): Allowed(_BOUNDARY, typed=True),
    ("engrava/cli/main.py", "cli"): Allowed(_BOUNDARY, typed=True),
    ("engrava/cli/memory_commands.py", "_error_boundary"): Allowed(_BOUNDARY, typed=True),
    ("engrava/infrastructure/sqlite/engrava_core.py", "SqliteEngravaCore.__aexit__"): Allowed(
        "the body's exception wins; an earlier handler logs the close's corrupt record by its "
        "fixed text",
        typed=True,
    ),
    ("engrava/cli/memory_commands.py", "_opened_full_store"): Allowed(
        "closes the store the CLI built itself (no overrides) while the real error propagates"
    ),
    ("engrava/infrastructure/service_manager.py", "EngravaManager.delete_service"): Allowed(
        "awaits a creation future and runs no callback itself; an earlier handler logs a failed "
        "creation's corrupt record (the creator has it) by its fixed text",
        typed=True,
    ),
    ("engrava/infrastructure/service_manager.py", "EngravaManager.close_all"): Allowed(
        "closes stores the manager built itself (no overrides)"
    ),
    (
        "engrava/infrastructure/service_manager.py",
        "EngravaManager._finished_creation_store",
    ): Allowed(
        "reads a finished creation future and runs no callback; an earlier handler logs a "
        "failed creation's corrupt record (the creator has it) by its fixed text",
        typed=True,
    ),
    ("engrava/infrastructure/service_manager.py", "EngravaManager._wait_out_creation"): Allowed(
        "awaits a creation future and runs no callback; an earlier handler leaves a failed "
        "creation's corrupt record to the caller that reads the future and logs it",
        typed=True,
    ),
    (
        "engrava/infrastructure/service_manager.py",
        "EngravaManager._close_unpublished_store",
    ): Allowed("closes a store the manager built itself and never published"),
    ("engrava/infrastructure/sqlite/core/_cleanup.py", "_run_to_outcome"): Allowed(
        "runs one statement coroutine that engrava itself passes in and returns whatever it "
        "raised to the unit that ran it, which raises it"
    ),
    (
        "engrava/infrastructure/sqlite/contention.py",
        "ContentionBudget.commit_or_roll_back",
    ): Allowed(
        "commits engrava's own connection under the budget and rolls the transaction back; "
        "re-raises its error, which only a cancellation delivered to the rollback outranks "
        "(chained from it)"
    ),
    (
        "engrava/infrastructure/sqlite/contention.py",
        "ContentionBudget.write_unit",
    ): Allowed(
        "runs the body it is given under engrava's own migration transaction and rolls it "
        "back; re-raises its error, which only a cancellation delivered to the rollback "
        "outranks (chained from it)"
    ),
    (
        "engrava/infrastructure/sqlite/core/migrator.py",
        "CoreSchemaMigrator._restore_after_successful_recreate",
    ): Allowed("rolls back and restores a pragma on engrava's own connection"),
    (
        "engrava/infrastructure/sqlite/core/migrator.py",
        "CoreSchemaMigrator._run_foreign_key_step",
    ): Allowed(
        "runs engrava's own recreate step; re-raises its error, which only a cancellation "
        "delivered to the cleanup outranks (chained from it)"
    ),
    ("engrava/infrastructure/sqlite/core/_cleanup.py", "_close_quietly"): Allowed(
        "closes the caller's own aiosqlite connection (the store's, the service manager's or the "
        "CLI's)"
    ),
    ("engrava/infrastructure/sqlite/engrava_core.py", "SqliteEngravaCore._drain_shielded"): Allowed(
        "reads the result of a finished asyncio waiter task"
    ),
    (
        "engrava/infrastructure/sqlite/engrava_core.py",
        "SqliteEngravaCore._log_close_failure_over_pending_cancellation",
    ): Allowed("reads the result of the finished close task"),
    (
        "engrava/infrastructure/sqlite/engrava_core.py",
        "SqliteEngravaCore._run_background_access_flush",
    ): Allowed(
        "the background flush has no caller to raise into: it logs the failure once by its "
        "type, ends, and the next explicit flush or close runs the overridable flush again "
        "and raises a damaged record itself; a cancellation is re-raised"
    ),
    (
        "engrava/infrastructure/sqlite/extension_migrations.py",
        "ExtensionMigrationRunner._apply_step",
    ): Allowed("executes migration SQL text on the connection and unwinds its savepoint"),
    (
        "engrava/infrastructure/sqlite/extension_migrations.py",
        "ExtensionMigrationRunner._unwind_savepoint",
    ): Allowed("rolls a savepoint back and releases it"),
    (
        "engrava/infrastructure/sqlite/extension_migrations.py",
        "ExtensionMigrationRunner._adopt_legacy_history",
    ): Allowed("executes history SQL on the connection and unwinds its savepoint"),
}


@dataclass(frozen=True)
class Finding:
    """One handler (or ``suppress``) the check examined."""

    module: str
    qualname: str
    line: int
    caught: str
    passes: bool
    typed_handler: bool = False
    unresolved: str | None = None

    def where(self) -> str:
        return f"{self.module}:{self.line} in {self.qualname}"


class _Unresolved(Exception):  # noqa: N818 - an internal control-flow signal
    """A name or expression the check cannot evaluate."""


class _Namespace:
    """Evaluates the expressions that name exception classes, as the module sees them."""

    def __init__(self, module_namespace: dict[str, object], package: str) -> None:
        self.module = module_namespace
        self.package = package
        self.local: list[dict[str, object]] = []

    def lookup(self, name: str) -> object:
        for scope in reversed(self.local):
            if name in scope:
                return scope[name]
        if name in self.module:
            return self.module[name]
        if hasattr(builtins, name):
            return getattr(builtins, name)
        raise _Unresolved(name)

    def evaluate(self, node: ast.expr) -> object:
        if isinstance(node, ast.Name):
            return self.lookup(node.id)
        if isinstance(node, ast.Attribute):
            base = self.evaluate(node.value)
            try:
                return getattr(base, node.attr)
            except AttributeError:
                raise _Unresolved(ast.unparse(node)) from None
        if isinstance(node, ast.Tuple):
            return tuple(self.evaluate(element) for element in node.elts)
        raise _Unresolved(ast.unparse(node))

    def _import(self, name: str, level: int = 0) -> object:
        return importlib.import_module("." * level + name, self.package if level else None)

    def local_scope(self, function: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, object]:
        """The imports and simple assignments inside ``function``, evaluated in source order."""
        scope: dict[str, object] = {}
        self.local.append(scope)
        statements = sorted(
            (
                node
                for node in ast.walk(function)
                if isinstance(node, ast.Import | ast.ImportFrom | ast.Assign)
            ),
            key=lambda node: (node.lineno, node.col_offset),
        )
        for node in statements:
            try:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        scope[alias.asname or top] = self._import(
                            alias.name if alias.asname else top
                        )
                elif isinstance(node, ast.ImportFrom):
                    source = self._import(node.module or "", node.level)
                    for alias in node.names:
                        try:
                            value = getattr(source, alias.name)
                        except AttributeError:
                            value = self._import(f"{node.module}.{alias.name}", node.level)
                        scope[alias.asname or alias.name] = value
                elif len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    scope[node.targets[0].id] = self.evaluate(node.value)
            except (_Unresolved, ImportError):
                continue
        self.local.pop()
        return scope


def _exception_classes(value: object) -> list[type[BaseException]]:
    if isinstance(value, tuple):
        classes: list[type[BaseException]] = []
        for element in value:
            classes.extend(_exception_classes(element))
        return classes
    if isinstance(value, type) and issubclass(value, BaseException):
        return [value]
    msg = f"{value!r} is not an exception class"
    raise _Unresolved(msg)


@dataclass(frozen=True)
class _HandlerType:
    text: str
    catches: bool
    names: bool
    unresolved: str | None = None


def _handler_type(namespace: _Namespace, node: ast.expr | None) -> _HandlerType:
    """Whether a handler type can catch ``CorruptRecordError``, and whether it names it."""
    if node is None:
        return _HandlerType("<bare except>", catches=True, names=False)
    text = ast.unparse(node)
    try:
        classes = _exception_classes(namespace.evaluate(node))
    except _Unresolved as error:
        return _HandlerType(text, catches=False, names=False, unresolved=str(error))
    return _HandlerType(
        text,
        catches=any(issubclass(CorruptRecordError, c) for c in classes),
        names=CorruptRecordError in classes,
    )


def _is_bare_raise(statement: ast.stmt) -> bool:
    return isinstance(statement, ast.Raise) and statement.exc is None and statement.cause is None


def _passes_through(handler: ast.ExceptHandler, kind: _HandlerType) -> bool:
    """A handler that catches ``CorruptRecordError`` and does nothing but ``raise``."""
    return kind.catches and len(handler.body) == 1 and _is_bare_raise(handler.body[0])


def _skip_functions(nodes: list[ast.stmt]) -> list[ast.AST]:
    """Every node under ``nodes`` except those inside a nested function or class body."""
    found: list[ast.AST] = []
    pending: list[ast.AST] = list(nodes)
    while pending:
        node = pending.pop()
        found.append(node)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda):
            continue
        pending.extend(ast.iter_child_nodes(node))
    return found


def _reraises_unconditionally(handler: ast.ExceptHandler, active: set[str]) -> bool:
    """Whether every path of ``handler`` ends by raising the exception it is handling."""
    if not handler.body:
        return False
    nodes = _skip_functions(handler.body)
    if any(isinstance(node, ast.Return | ast.Break | ast.Continue) for node in nodes):
        return False
    for node in nodes:
        if (
            isinstance(node, ast.Raise)
            and node.exc is not None
            and not (isinstance(node.exc, ast.Name) and node.exc.id in active)
        ):
            return False
    last = handler.body[-1]
    if not isinstance(last, ast.Raise):
        return False
    return last.exc is None or (isinstance(last.exc, ast.Name) and last.exc.id in active)


def _defers(handler: ast.ExceptHandler, kind: _HandlerType, function: ast.AST | None) -> bool:
    """``except CorruptRecordError as e: pending = e``, with ``raise pending`` later on."""
    if not (kind.names and handler.name and len(handler.body) == 1 and function is not None):
        return False
    statement = handler.body[0]
    if not (
        isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and isinstance(statement.targets[0], ast.Name)
        and isinstance(statement.value, ast.Name)
        and statement.value.id == handler.name
    ):
        return False
    deferred = statement.targets[0].id
    return any(
        isinstance(node, ast.Raise) and isinstance(node.exc, ast.Name) and node.exc.id == deferred
        for node in ast.walk(function)
    )


class _Walker(ast.NodeVisitor):
    def __init__(self, module: str, namespace: _Namespace) -> None:
        self.module = module
        self.namespace = namespace
        self.scopes: list[str] = []
        self.functions: list[ast.AST] = []
        self.handlers: list[set[str]] = []
        self.found: list[Finding] = []

    def _qualname(self) -> str:
        return ".".join(self.scopes) or "<module>"

    def _scope(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None:
        is_function = not isinstance(node, ast.ClassDef)
        if is_function:
            self.namespace.local.append(self.namespace.local_scope(node))
            self.functions.append(node)
        self.scopes.append(node.name)
        self.generic_visit(node)
        self.scopes.pop()
        if is_function:
            self.functions.pop()
            self.namespace.local.pop()

    visit_FunctionDef = _scope  # noqa: N815
    visit_AsyncFunctionDef = _scope  # noqa: N815
    visit_ClassDef = _scope  # noqa: N815

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        self.handlers.append({node.name} if node.name else set())
        self.generic_visit(node)
        self.handlers.pop()

    def visit_Try(self, node: ast.Try) -> None:
        kinds = [_handler_type(self.namespace, handler.type) for handler in node.handlers]
        function = self.functions[-1] if self.functions else None
        for index, handler in enumerate(node.handlers):
            kind = kinds[index]
            if kind.unresolved is not None:
                self._add(handler.lineno, kind, passes=False, unresolved=kind.unresolved)
                continue
            if not kind.catches or kind.names:
                continue  # it cannot catch a corrupt record, or it names it on purpose
            active = set().union(*self.handlers) | ({handler.name} if handler.name else set())
            earlier = list(zip(node.handlers[:index], kinds[:index], strict=True))
            passes = any(_passes_through(h, k) or _defers(h, k, function) for h, k in earlier)
            passes = passes or _reraises_unconditionally(handler, active)
            self._add(
                handler.lineno,
                kind,
                passes=passes,
                typed_handler=any(k.names for _, k in earlier),
            )
        self.generic_visit(node)

    visit_TryStar = visit_Try  # noqa: N815

    def _add(
        self,
        line: int,
        kind: _HandlerType,
        *,
        passes: bool,
        typed_handler: bool = False,
        unresolved: str | None = None,
    ) -> None:
        self.found.append(
            Finding(
                self.module,
                self._qualname(),
                line,
                kind.text,
                passes,
                typed_handler=typed_handler,
                unresolved=unresolved,
            )
        )

    def visit_With(self, node: ast.With | ast.AsyncWith) -> None:
        for item in node.items:
            call = item.context_expr
            if not isinstance(call, ast.Call):
                continue
            try:
                is_suppress = self.namespace.evaluate(call.func) is contextlib.suppress
            except _Unresolved:
                continue  # not a name this check can follow: some other context manager
            if not is_suppress:
                continue
            for argument in call.args:
                kind = _handler_type(self.namespace, argument)
                if kind.unresolved is not None:
                    self._add(node.lineno, kind, passes=False, unresolved=kind.unresolved)
                elif kind.catches and not kind.names:
                    self._add(node.lineno, kind, passes=False)
        self.generic_visit(node)

    visit_AsyncWith = visit_With  # noqa: N815


def _scan(source: str, module: str, namespace: dict[str, object], package: str) -> list[Finding]:
    walker = _Walker(module, _Namespace(namespace, package))
    walker.visit(ast.parse(source))
    return walker.found


@functools.cache
def _scan_package() -> tuple[Finding, ...]:
    found: list[Finding] = []
    for path in sorted(_SRC.rglob("*.py")):
        relative = path.relative_to(_SRC.parent)
        dotted = ".".join(relative.with_suffix("").parts).removesuffix(".__init__")
        imported = importlib.import_module(dotted)
        package = dotted if path.name == "__init__.py" else dotted.rpartition(".")[0]
        found.extend(
            _scan(path.read_text(encoding="utf-8"), relative.as_posix(), vars(imported), package)
        )
    return tuple(found)


def _problems() -> list[Finding]:
    return [f for f in _scan_package() if not f.passes]


class TestThePackage:
    def test_the_walk_found_the_handlers(self) -> None:
        """A guard that scans nothing passes everything."""
        assert len(_scan_package()) > 60
        assert any(f.passes for f in _scan_package())

    def test_every_broad_handler_passes_a_corrupt_record_error_through(self) -> None:
        offenders = [
            f for f in _problems() if f.unresolved is None and (f.module, f.qualname) not in ALLOWED
        ]

        assert not offenders, (
            "a handler that can catch a CorruptRecordError without naming it must let it "
            "through. Add `except CorruptRecordError: raise` before it (or a deferred "
            "re-raise), or, only when nothing in its `try` body calls code engrava does not "
            "own, list it in ALLOWED with the reason:\n"
            + "\n".join(f"  {f.where()} catches {f.caught}" for f in offenders)
        )

    def test_every_handler_type_resolves_to_an_exception_class(self) -> None:
        unresolved = [
            f
            for f in _problems()
            if f.unresolved is not None and (f.module, f.qualname) not in ALLOWED
        ]

        assert not unresolved, (
            "the check cannot tell what these handlers catch. Make the type a name it can "
            "resolve (an import or an assignment at module level), or list the handler in "
            "ALLOWED with the reason:\n"
            + "\n".join(f"  {f.where()}: `{f.caught}` ({f.unresolved})" for f in unresolved)
        )

    def test_the_allow_list_has_no_stale_entry(self) -> None:
        needed = {(f.module, f.qualname) for f in _problems()}

        stale = sorted(key for key in ALLOWED if key not in needed)

        assert not stale, f"ALLOWED lists a handler that is guarded or gone: {stale}"

    def test_a_typed_entry_has_the_earlier_handler_it_relies_on(self) -> None:
        typed = {key for key, entry in ALLOWED.items() if entry.typed}
        lacking = [
            f.where()
            for f in _problems()
            if (f.module, f.qualname) in typed and not f.typed_handler
        ]

        assert not lacking, f"no earlier `except CorruptRecordError` in the same try: {lacking}"

    def test_every_allow_list_entry_gives_its_reason(self) -> None:
        assert all(entry.reason.strip() for entry in ALLOWED.values())
        assert all((_SRC.parent / module).is_file() for module, _ in ALLOWED)


_HEADER = (
    "import asyncio\n"
    "import builtins\n"
    "import contextlib\n"
    "from engrava.domain.exceptions import CorruptRecordError, EngravaError\n"
)
_HEADER_LINES = _HEADER.count("\n")


def _one(source: str) -> list[Finding]:
    """Scan ``source`` as a module, after a fixed header of imports."""
    text = _HEADER + source
    namespace: dict[str, object] = {}
    exec(compile(text, "<example>", "exec"), namespace)  # noqa: S102 - imports and definitions only
    return _scan(text, "engrava/example.py", namespace, "engrava")


def _only(source: str) -> Finding:
    [finding] = _one(source)
    return finding


class TestTheCheck:
    """The check itself, on small sources."""

    def test_an_unguarded_exception_handler_is_found_with_its_function_and_line(self) -> None:
        finding = _only(
            "class K:\n"
            "    async def run(self):\n"
            "        try:\n"
            "            await callback()\n"
            "        except Exception as exc:\n"
            "            raise Wrapped() from exc\n"
        )

        assert not finding.passes
        assert finding.where() == f"engrava/example.py:{_HEADER_LINES + 5} in K.run"

    @pytest.mark.parametrize(
        "caught", ["Exception", "BaseException", "EngravaError", "(ValueError, Exception)", ""]
    )
    def test_every_broad_form_is_found(self, caught: str) -> None:
        source = f"def f():\n    try:\n        g()\n    except {caught}:\n        pass\n"

        assert not _only(source).passes

    def test_a_narrow_handler_is_ignored(self) -> None:
        source = (
            "def f():\n    try:\n        g()\n    except (ValueError, OSError):\n        pass\n"
        )

        assert _one(source) == []

    def test_a_handler_that_names_the_corrupt_record_on_purpose_is_not_broad(self) -> None:
        source = "def f():\n    try:\n        g()\n    except CorruptRecordError:\n        pass\n"

        assert _one(source) == []

    @pytest.mark.parametrize(
        "guard",
        [
            "CorruptRecordError",
            "(asyncio.CancelledError, CorruptRecordError)",
            "(OSError, CorruptRecordError)",
        ],
    )
    def test_an_earlier_handler_that_only_reraises_guards_the_next(self, guard: str) -> None:
        finding = _only(
            f"def f():\n    try:\n        g()\n    except {guard}:\n        raise\n"
            "    except Exception:\n        log()\n"
        )

        assert finding.passes

    def test_an_earlier_handler_that_does_anything_else_guards_nothing(self) -> None:
        finding = _only(
            "def f():\n    try:\n        g()\n    except CorruptRecordError:\n        log()\n"
            "    except Exception:\n        log()\n"
        )

        assert not finding.passes
        assert finding.typed_handler

    def test_a_typed_guard_with_a_return_before_its_raise_guards_nothing(self) -> None:
        finding = _only(
            "def f():\n    try:\n        g()\n    except CorruptRecordError:\n"
            "        if True:\n            return default()\n        raise\n"
            "    except Exception:\n        log()\n"
        )

        assert not finding.passes

    def test_a_guard_after_the_broad_handler_guards_nothing(self) -> None:
        finding = _only(
            "def f():\n    try:\n        g()\n    except Exception:\n        log()\n"
            "    except CorruptRecordError:\n        raise\n"
        )

        assert not finding.passes

    def test_a_deferred_reraise_guards_the_next_handler(self) -> None:
        finding = _only(
            "def f():\n    pending = None\n    try:\n        g()\n"
            "    except CorruptRecordError as error:\n        pending = error\n"
            "    except Exception:\n        log()\n    cleanup()\n"
            "    if pending is not None:\n        raise pending\n"
        )

        assert finding.passes

    def test_a_deferral_without_the_later_raise_guards_nothing(self) -> None:
        finding = _only(
            "def f():\n    pending = None\n    try:\n        g()\n"
            "    except CorruptRecordError as error:\n        pending = error\n"
            "    except Exception:\n        log()\n"
        )

        assert not finding.passes

    def test_a_handler_that_ends_in_a_bare_raise_passes(self) -> None:
        finding = _only(
            "def f():\n    try:\n        g()\n    except BaseException:\n"
            "        undo()\n        raise\n"
        )

        assert finding.passes

    def test_a_handler_that_raises_its_own_exception_passes(self) -> None:
        finding = _only(
            "def f():\n    try:\n        g()\n    except BaseException as exc:\n"
            "        undo()\n        raise exc\n"
        )

        assert finding.passes

    def test_an_unwind_that_raises_the_enclosing_handlers_exception_passes(self) -> None:
        findings = _one(
            "def f():\n    try:\n        g()\n    except BaseException as exc:\n"
            "        try:\n            undo()\n        except BaseException as unwind:\n"
            "            raise exc from unwind\n        raise\n"
        )

        assert findings
        assert all(f.passes for f in findings)

    @pytest.mark.parametrize(
        "body",
        [
            "        if True:\n            return default()\n        raise\n",
            "        if quiet:\n            return\n        raise\n",
            "        for _ in ():\n            break\n        raise\n",
            "        raise Wrapped() from exc\n        raise\n",
            "        raise replacement\n",
            "        if quiet:\n            raise\n",
            "        log()\n",
        ],
        ids=[
            "return-in-if",
            "bare-return",
            "break",
            "conversion-before-an-unreachable-raise",
            "raises-a-parameter",
            "raises-only-sometimes",
            "no-raise",
        ],
    )
    def test_a_handler_that_may_swallow_or_replace_the_error_does_not_pass(self, body: str) -> None:
        finding = _only(
            "def f(replacement, quiet):\n    try:\n        g()\n"
            "    except Exception as exc:\n" + body
        )

        assert not finding.passes

    def test_suppress_of_a_broad_type_is_a_broad_handler(self) -> None:
        finding = _only("def f():\n    with contextlib.suppress(Exception):\n        g()\n")

        assert not finding.passes

    def test_suppress_of_a_narrow_type_is_not(self) -> None:
        assert _one("def f():\n    with contextlib.suppress(ValueError):\n        g()\n") == []

    @pytest.mark.parametrize(
        "alias",
        [
            "from builtins import Exception as Failure\n",
            "from engrava.domain.exceptions import EngravaError as Failure\n",
            "from builtins import BaseException as Failure\n",
            "import builtins as b\nFailure = b.Exception\n",
            "Failure = Exception\n",
            "Failure = builtins.Exception\n",
            "Failure = (ValueError, Exception)\n",
        ],
        ids=[
            "from-builtins-import-as",
            "engrava-error-as",
            "base-exception-as",
            "module-alias-attribute",
            "assignment",
            "builtins-attribute",
            "tuple-assignment",
        ],
    )
    def test_an_aliased_broad_type_is_found(self, alias: str) -> None:
        finding = _only(
            alias + "def f():\n    try:\n        g()\n    except Failure:\n        pass\n"
        )

        assert not finding.passes

    def test_a_builtins_attribute_is_found_at_the_handler(self) -> None:
        source = "def f():\n    try:\n        g()\n    except builtins.Exception:\n        pass\n"

        assert not _only(source).passes

    def test_a_function_local_alias_is_found(self) -> None:
        finding = _only(
            "def f():\n    from builtins import Exception as Failure\n"
            "    try:\n        g()\n    except Failure:\n        pass\n"
        )

        assert not finding.passes

    @pytest.mark.parametrize(
        "header",
        [
            "from contextlib import suppress as ignore\n",
            "import contextlib as c\nignore = c.suppress\n",
            "ignore = contextlib.suppress\n",
        ],
        ids=["from-import-as", "module-alias", "assignment"],
    )
    def test_an_aliased_suppress_is_found(self, header: str) -> None:
        finding = _only(header + "def f():\n    with ignore(Exception):\n        g()\n")

        assert not finding.passes

    def test_an_aliased_module_attribute_suppress_is_found(self) -> None:
        finding = _only(
            "import contextlib as c\ndef f():\n    with c.suppress(Exception):\n        g()\n"
        )

        assert not finding.passes

    def test_a_narrow_local_exception_class_is_not_broad(self) -> None:
        findings = _one(
            "class LocalError(Exception):\n    pass\n"
            "def f():\n    try:\n        g()\n    except LocalError:\n        pass\n"
        )

        assert findings == []

    def test_an_aliased_narrow_type_is_not_broad(self) -> None:
        findings = _one(
            "from builtins import OSError as Failure\n"
            "def f():\n    try:\n        g()\n    except Failure:\n        pass\n"
        )

        assert findings == []

    def test_a_type_it_cannot_resolve_fails_with_a_message_to_resolve_or_list_it(self) -> None:
        finding = _only("def f(types):\n    try:\n        g()\n    except types:\n        pass\n")

        assert not finding.passes
        assert finding.unresolved is not None
        assert finding.caught == "types"

    def test_a_suppress_argument_it_cannot_resolve_fails_too(self) -> None:
        finding = _only("def f(kinds):\n    with contextlib.suppress(kinds):\n        g()\n")

        assert not finding.passes
        assert finding.unresolved is not None
