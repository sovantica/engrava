"""Architecture contracts for the ``core/`` collaborator package.

A **static source-dependency contract**, in the same spirit as
``tests/test_extension_infrastructure_boundary.py``: it parses each
collaborator module with ``ast`` and never imports or runs it, so a
deliberately broken module (one that would raise on import) still gets
checked. "Collaborator module" means every ``*.py`` file directly under
``engrava/infrastructure/sqlite/core/`` except ``__init__.py`` and the shared
helpers -- ``_logging.py``, ``_clock.py``, ``_cleanup.py``,
``schema_constants.py``, ``fts_query.py``, ``scoring.py``, ``collapse.py``,
``embedding_roles.py``, ``embedding_coverage.py``, ``_task_flags.py``,
``_search_notices.py`` and ``update_sql.py`` -- which every collaborator may import.

Eight rules are enforced:

1. No transaction-control SQL literal (``BEGIN``/``COMMIT``/``ROLLBACK``/
   ``SAVEPOINT``/``RELEASE``, whole word, case-insensitive) outside a
   docstring.
2. No reference to an attribute named ``commit``, ``rollback`` or
   ``executescript`` (a call or a bare reference).
3. Rules 1 and 2 are both exempted by a qualified-name allow-list: seven
   ``CoreSchemaMigrator`` methods (the foreign-key recreate step and its two
   helpers, the FTS index rebuild, the embedding-counter addition, the
   revision-floor addition, and the bootstrap-shape check), each with its own
   reason.
4. A collaborator class's ``__init__`` assigns only the facade reference
   (``self._core``) and its own declared owned-state attributes --
   checked in **every method** of the class, not only ``__init__``, by one
   universal rule: any ``self.<attr>`` used as a ``Store`` or ``Del`` target,
   or named in a ``setattr(self, "<literal>", ...)`` /
   ``object.__setattr__(self, "<literal>", ...)`` call, is a write. Python's
   own parser already marks every assignment-like site this way, so the one
   check covers plain assignment, tuple/list/starred unpacking, augmented
   and annotated assignment, a ``for``/``async for`` target, a
   ``with ... as`` binding, a comprehension target and ``del`` -- state
   smuggled in outside the constructor is exactly as undeclared as state
   smuggled in through any other target shape. ``self._core``
   itself is only ever allowed in ``__init__``; reassigning it from any
   other method is undeclared state too. The walk is scoped by binding, not
   by node type: it skips the **body** of a nested ``FunctionDef``,
   ``AsyncFunctionDef`` or ``Lambda`` whose own parameters bind the name
   ``self`` (positional, keyword-only, ``*args`` or ``**kwargs``), since
   that body runs with a different, unrelated ``self`` -- but still walks
   that function's decorators, defaults and annotations, which are
   evaluated in the *enclosing* scope. Everything else is walked, including
   a nested ``ClassDef``'s body: a class body does not bind its own
   ``self`` at all, so ``self._cache = 1`` written directly inside a nested
   class (not inside one of its methods), or a ``setattr(self, "_cache",
   ...)`` there, still writes through the enclosing method's own ``self``,
   and so does a base-class expression or a default value that reads
   ``self``. A nested function or lambda that does not itself take
   ``self`` is walked in full, since it closes over the enclosing method's
   ``self``.
5. A collaborator module never imports another collaborator module (the
   ``_logging``/``_clock``/``_cleanup``/``schema_constants``/``fts_query``/
   ``scoring``/``collapse`` helpers are allowed).
6. A collaborator module never imports ``engrava_core`` outside an
   ``if TYPE_CHECKING:`` block.
7. A collaborator never calls a public ``SqliteEngravaCore`` method, or one
   of the four overridable private seams (``_probe_fts``, ``_row_to_thought``,
   ``prepare_thought_for_insert``, ``_configure_vector_backend``), as
   ``self.<name>(`` -- it must be ``self._core.<name>(`` (a subclass's
   override of a seam must stay reachable through the facade reference).
8. A collaborator never creates a logger under any name but
   ``CORE_LOGGER_NAME``.

A ninth, separate check runs over the *helper* modules instead (every
``_HELPER_STEMS`` stem): a helper may
import another helper, but never ``engrava_core``, the ``SqliteEngravaCore``
class or a collaborator module -- unlike rule 6, with no ``TYPE_CHECKING``
exception, since a pure-function helper never holds a facade reference to
type. Without this, a helper could become a back-door collaborator invisible
to the eight rules above, which never look at a helper module at all.
"""

from __future__ import annotations

import ast
import re
import textwrap
from pathlib import Path
from typing import NamedTuple

import pytest

import engrava.infrastructure.sqlite.core as _core_package
from engrava.infrastructure.sqlite.engrava_core import SqliteEngravaCore
from tests.core_split.test_public_surface_snapshot import _PRIVATE_SEAMS as _OVERRIDABLE_SEAMS

_CORE_PACKAGE_DIR = Path(_core_package.__file__).parent
_ENGRAVA_CORE_MODULE = "engrava.infrastructure.sqlite.engrava_core"
_CORE_PACKAGE_PREFIX = "engrava.infrastructure.sqlite.core"

#: Shared helpers every collaborator may import without tripping the
#: sibling-import rule.
_HELPER_STEMS = frozenset(
    {
        "_logging",
        "_clock",
        "_cleanup",
        "schema_constants",
        "fts_query",
        "scoring",
        "collapse",
        "embedding_roles",
        "embedding_coverage",
        "_task_flags",
        "_search_notices",
        "update_sql",
    }
)

#: The one attribute every collaborator's ``__init__`` may always assign:
#: the facade reference itself.
_FACADE_REFERENCE_ATTR = "_core"

#: Per-class owned-state attributes a collaborator may assign beyond the
#: facade reference -- state a collaborator owns outright, that nothing else
#: reads or writes. Empty for any class not listed here.
_OWNED_STATE: dict[str, frozenset[str]] = {
    "MetricsCollector": frozenset({"_latency_buffer"}),
    # What the last ``ensure_core`` call ran and committed, for ``engrava migrate`` to report.
    "CoreSchemaMigrator": frozenset({"_committed_steps", "_step_found_version"}),
}

#: Qualified names (``<module stem>.<Class>.<method>`` or
#: ``<module stem>.<function>``) exempted from the transaction-literal and
#: commit/rollback/executescript rules. The schema migrator keeps its own DDL
#: transactions, unlike every other collaborator, which goes through the
#: facade's write-lock machinery instead: these seven hold every
#: transaction-control site, each with its own reason.
_TRANSACTION_ALLOWLIST: frozenset[str] = frozenset(
    {
        # Commits anything a caller left open and rolls back around the FK
        # recreate step, the one step that must switch ``PRAGMA foreign_keys``
        # off outside any transaction before its write transaction begins.
        "migrator.CoreSchemaMigrator._run_foreign_key_step",
        # Runs ``executescript`` against a disposable, in-memory reference
        # connection to compare column shapes -- never the live connection.
        "migrator.CoreSchemaMigrator._existing_core_tables_match_bootstrap_shape",
        # Creates the FTS5 sync triggers, whose own trigger bodies contain
        # literal ``BEGIN ... END`` DDL.
        "migrator.CoreSchemaMigrator._rebuild_fts_index",
        # Creates the triggers that count changes to ``embedding``, whose own
        # trigger bodies contain literal ``BEGIN ... END`` DDL.
        "migrator.CoreSchemaMigrator._add_embedding_generation_counters",
        # Creates the triggers that keep a re-created row above the revision floor,
        # whose own trigger bodies contain literal ``BEGIN ... END`` DDL.
        "migrator.CoreSchemaMigrator._add_revision_floor",
        # Owns the FK-recreate step's ``SAVEPOINT``/``ROLLBACK TO``/``RELEASE``,
        # nested in the write transaction ``_run_foreign_key_step`` opened.
        "migrator.CoreSchemaMigrator._recreate_child_tables_with_fk_atomically",
        # Passes ``self._core._db.rollback`` as the cleanup callable after a
        # successful FK recreate.
        "migrator.CoreSchemaMigrator._restore_after_successful_recreate",
    }
)

_TRANSACTION_TOKEN_RE = re.compile(
    r"\b(?:BEGIN|COMMIT|ROLLBACK|SAVEPOINT|RELEASE)\b", re.IGNORECASE
)
_FORBIDDEN_ATTRS = frozenset({"commit", "rollback", "executescript"})

#: Every public (non-underscore) member ``SqliteEngravaCore`` declares, plus
#: the four overridable private seams (private, but still facade-owned). A
#: collaborator calling ``self.<name>(`` where ``name`` is one of these is
#: reaching for the facade through the wrong reference (rule 7).
_FACADE_PUBLIC_NAMES = (
    frozenset(name for name in vars(SqliteEngravaCore) if not name.startswith("_"))
    | _OVERRIDABLE_SEAMS
)


def _collaborator_modules() -> list[Path]:
    """Return every collaborator module path under the core package.

    Excludes ``__init__.py`` and the shared helpers -- those are the two
    modules every collaborator is allowed to import, not collaborators
    themselves.
    """
    return sorted(
        path
        for path in _CORE_PACKAGE_DIR.glob("*.py")
        if path.stem != "__init__" and path.stem not in _HELPER_STEMS
    )


def _docstring_node_ids(tree: ast.Module) -> frozenset[int]:
    """Return the ``id()`` of every module/class/function docstring literal.

    A docstring is the first statement of a module, class or function body
    when that statement is a bare string-literal expression -- the same
    shape :func:`ast.get_docstring` recognises, computed here per-node so the
    literal-scanning rule can skip exactly these nodes and nothing else.
    """
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                ids.add(id(body[0].value))
    return frozenset(ids)


class Violation(NamedTuple):
    """One architecture-rule breach found in a collaborator module."""

    rule: str
    qualname: str
    lineno: int
    detail: str

    def __str__(self) -> str:
        return f"{self.rule} at {self.qualname}:{self.lineno} -- {self.detail}"


def _is_type_checking_test(test: ast.expr) -> bool:
    """Return whether an ``if`` test is (or ends in) ``TYPE_CHECKING``."""
    if isinstance(test, ast.Name):
        return test.id == "TYPE_CHECKING"
    return isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"


def _collect_get_logger_aliases(tree: ast.Module) -> frozenset[str]:
    """Return every bare name bound to ``logging.getLogger`` in this module.

    Covers ``from logging import getLogger`` (binds ``getLogger``) and
    ``from logging import getLogger as <alias>`` (binds ``<alias>``) --
    whatever name the function is imported under must be recognised as a
    logger constructor exactly like the literal ``getLogger`` attribute
    access the call-site check already catches (``logging.getLogger``,
    or ``lg.getLogger`` after ``import logging as lg``).
    """
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "logging":
            names.update(
                alias.asname or alias.name for alias in node.names if alias.name == "getLogger"
            )
    return frozenset(names)


class _LiteralAndCallAuditor(ast.NodeVisitor):
    """Walks one collaborator module for rules 1, 2, 6, 7 and 8.

    Tracks two pieces of context no single-node check can see on its own:
    the qualified name of the enclosing function (for the transaction
    allow-list) and whether the current statement is nested inside an
    ``if TYPE_CHECKING:`` block (for the runtime-import rule).
    """

    def __init__(self, module_stem: str) -> None:
        self.module_stem = module_stem
        self.violations: list[Violation] = []
        self._docstring_ids: frozenset[int] = frozenset()
        self._qualname_stack: list[str] = []
        self._type_checking_depth = 0
        self._get_logger_names: frozenset[str] = frozenset()

    def audit(self, tree: ast.Module) -> list[Violation]:
        self._docstring_ids = _docstring_node_ids(tree)
        self._get_logger_names = _collect_get_logger_aliases(tree)
        self.visit(tree)
        return self.violations

    def _qualname(self) -> str:
        return ".".join([self.module_stem, *self._qualname_stack])

    # -- scope tracking --------------------------------------------------

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._qualname_stack.append(node.name)
        self.generic_visit(node)
        self._qualname_stack.pop()

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._qualname_stack.append(node.name)
        self.generic_visit(node)
        self._qualname_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        is_type_checking = _is_type_checking_test(node.test)
        if is_type_checking:
            self._type_checking_depth += 1
        for stmt in node.body:
            self.visit(stmt)
        if is_type_checking:
            self._type_checking_depth -= 1
        for stmt in node.orelse:
            self.visit(stmt)

    # -- rule 1: transaction-control string literal -----------------------

    def visit_Constant(self, node: ast.Constant) -> None:
        if (
            isinstance(node.value, str)
            and id(node) not in self._docstring_ids
            and self._qualname() not in _TRANSACTION_ALLOWLIST
            and _TRANSACTION_TOKEN_RE.search(node.value)
        ):
            self.violations.append(
                Violation("transaction-literal", self._qualname(), node.lineno, node.value)
            )
        self.generic_visit(node)

    # -- rule 2: commit/rollback/executescript reference -------------------

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in _FORBIDDEN_ATTRS and self._qualname() not in _TRANSACTION_ALLOWLIST:
            self.violations.append(
                Violation(
                    "forbidden-transaction-attribute", self._qualname(), node.lineno, node.attr
                )
            )
        self.generic_visit(node)

    # -- rules 7 (facade call) and 8 (logger name) -------------------------

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id == "self"
            and func.attr in _FACADE_PUBLIC_NAMES
        ):
            self.violations.append(
                Violation("facade-call-on-self", self._qualname(), node.lineno, func.attr)
            )

        is_get_logger = (isinstance(func, ast.Attribute) and func.attr == "getLogger") or (
            isinstance(func, ast.Name) and func.id in self._get_logger_names
        )
        if is_get_logger:
            arg = node.args[0] if node.args else None
            if not (isinstance(arg, ast.Name) and arg.id == "CORE_LOGGER_NAME"):
                detail = ast.dump(arg) if arg is not None else "<no argument>"
                self.violations.append(
                    Violation("logger-name", self._qualname(), node.lineno, detail)
                )
        self.generic_visit(node)

    # -- rule 6: runtime import of engrava_core ----------------------------

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name == _ENGRAVA_CORE_MODULE and self._type_checking_depth == 0:
                self.violations.append(
                    Violation("runtime-core-import", self._qualname(), node.lineno, alias.name)
                )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        targets = _import_from_targets(self.module_stem, node)
        if _ENGRAVA_CORE_MODULE in targets and self._type_checking_depth == 0:
            self.violations.append(
                Violation(
                    "runtime-core-import", self._qualname(), node.lineno, _ENGRAVA_CORE_MODULE
                )
            )
        self.generic_visit(node)


def _import_from_targets(module_stem: str, node: ast.ImportFrom) -> set[str]:
    """Return every fully-qualified name a ``from ... import ...`` could bind.

    Mirrors ``test_extension_infrastructure_boundary.py``'s resolution: a
    relative import is rebased onto the core package; both the bare module
    target and ``<target>.<imported name>`` are returned, since
    ``from engrava.infrastructure.sqlite import engrava_core`` names the
    module as an imported attribute rather than as ``node.module`` itself.
    """
    target: str | None
    if node.level:
        base = _CORE_PACKAGE_PREFIX
        target: str | None = f"{base}.{node.module}" if node.module else base
    else:
        target = node.module
    if target is None:
        return set()
    return {target, *(f"{target}.{alias.name}" for alias in node.names)}


def _is_allowed_core_target(target: str, allowed: set[str]) -> bool:
    """Return whether ``target`` names an allowed module or something inside one.

    ``_import_from_targets`` returns both the module path a ``from ... import
    ...`` reaches (``<package>.<stem>``) and that path with the imported
    name appended (``<package>.<stem>.<name>``), the latter needed so the
    ``engrava_core`` runtime-import check also catches ``from <package>
    import engrava_core``. For the sibling-import rule that appended form is
    not itself a sibling module when its prefix is an allowed one -- it is a
    plain symbol pulled out of an allowed module, like ``_clock.utc_now``
    from ``from ._clock import utc_now`` (relative) or
    ``from engrava...core._clock import utc_now`` (absolute). Both forms
    resolve to the same target strings, so one check covers them.
    """
    return target in allowed or any(target.startswith(f"{prefix}.") for prefix in allowed)


def _sibling_import_violations(module_stem: str, tree: ast.Module) -> list[Violation]:
    """Rule 5: a collaborator module must never import another collaborator."""
    violations: list[Violation] = []
    own_target = f"{_CORE_PACKAGE_PREFIX}.{module_stem}"
    allowed = {f"{_CORE_PACKAGE_PREFIX}.{stem}" for stem in _HELPER_STEMS} | {own_target}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            violations.extend(
                Violation("sibling-import", module_stem, node.lineno, alias.name)
                for alias in node.names
                if alias.name.startswith(f"{_CORE_PACKAGE_PREFIX}.")
                and not _is_allowed_core_target(alias.name, allowed)
            )
        elif isinstance(node, ast.ImportFrom):
            violations.extend(
                Violation("sibling-import", module_stem, node.lineno, target)
                for target in _import_from_targets(module_stem, node)
                if target.startswith(f"{_CORE_PACKAGE_PREFIX}.")
                and target != _CORE_PACKAGE_PREFIX
                and not _is_allowed_core_target(target, allowed)
            )
    return violations


def _binds_own_self(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda) -> bool:
    """Return whether *node*'s own parameters bind the name ``self``.

    Checks every way a parameter list can bind a name: positional-only and
    positional-or-keyword (``posonlyargs``, ``args``), keyword-only
    (``kwonlyargs``), ``*args`` (``vararg``) and ``**kwargs`` (``kwarg``). A
    function or lambda that binds its own ``self`` this way introduces a
    different, unrelated ``self`` -- writes inside its body are not the
    enclosing method's.
    """
    args = node.args
    names = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    if args.vararg is not None:
        names.add(args.vararg.arg)
    if args.kwarg is not None:
        names.add(args.kwarg.arg)
    return "self" in names


def _child_nodes_excluding_body(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda,
) -> list[ast.AST]:
    """Return *node*'s children other than its own ``body``.

    The body runs with *node*'s own ``self`` binding, a different scope.
    Everything else -- decorators, the return annotation, and the parameter
    list carrying every default value and annotation -- is evaluated
    eagerly in the *enclosing* scope when the ``def``/``lambda`` expression
    itself runs, so it still sees the enclosing method's ``self`` and must
    still be walked.
    """
    children: list[ast.AST] = []
    for field_name, value in ast.iter_fields(node):
        if field_name == "body":
            continue
        if isinstance(value, ast.AST):
            children.append(value)
        elif isinstance(value, list):
            children.extend(item for item in value if isinstance(item, ast.AST))
    return children


def _walk_method_excluding_nested_self_scopes(node: ast.AST) -> list[ast.AST]:
    """Return every descendant of *node*, except the body of a nested scope with its own ``self``.

    Scoped by binding, not by node type. A nested ``FunctionDef``,
    ``AsyncFunctionDef`` or ``Lambda`` whose own parameters bind the name
    ``self`` has a different, unrelated ``self``; its body is excluded, but
    its decorators, defaults and annotations are still walked (see
    :func:`_child_nodes_excluding_body`). *node* itself -- the method under
    audit -- is never excluded this way even though it binds ``self`` too:
    its own body is exactly what this walk must cover.

    Everything else is walked in full, including a nested ``ClassDef``'s
    body: a class body does not bind its own ``self`` at all, so a direct
    write there -- or in a base-class expression, keyword argument or
    default value -- still reaches through the enclosing method's own
    ``self``. A nested function or lambda that does not itself take
    ``self`` is walked in full too, since it closes over the enclosing
    method's ``self``.
    """
    found: list[ast.AST] = []
    stack: list[ast.AST] = [node]
    while stack:
        current = stack.pop()
        found.append(current)
        if (
            current is not node
            and isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
            and _binds_own_self(current)
        ):
            stack.extend(_child_nodes_excluding_body(current))
        else:
            stack.extend(ast.iter_child_nodes(current))
    return found


def _setattr_literal_target(call: ast.Call) -> str | None:
    """Return the literal attribute a ``setattr``/``object.__setattr__`` call writes to self.

    Matches ``setattr(self, "<literal>", ...)`` and
    ``object.__setattr__(self, "<literal>", ...)`` -- the two ways to write a
    ``self.<attr>`` without ever spelling out an ``Attribute`` node, which a
    pure ctx-based walk cannot see on its own. Returns ``None`` for anything
    else, including a non-literal second argument (invisible to a static
    check by construction, same as the rest of this file).
    """
    func = call.func
    is_setattr = isinstance(func, ast.Name) and func.id == "setattr"
    is_object_setattr = (
        isinstance(func, ast.Attribute)
        and func.attr == "__setattr__"
        and isinstance(func.value, ast.Name)
        and func.value.id == "object"
    )
    if not (is_setattr or is_object_setattr) or len(call.args) < 2:
        return None
    target, literal = call.args[0], call.args[1]
    if not (isinstance(target, ast.Name) and target.id == "self"):
        return None
    if isinstance(literal, ast.Constant) and isinstance(literal.value, str):
        return literal.value
    return None


def _self_attribute_writes(
    method_node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> dict[str, int]:
    """Return ``{attr: first-seen lineno}`` for every ``self.<attr>`` write in a method.

    One universal check, not a scan of node types: a
    write is any ``ast.Attribute`` on ``self`` used as a ``Store`` or ``Del``
    target. Python's own parser already marks every assignment-like site
    this way -- plain assignment, tuple/list/starred unpacking, augmented
    and annotated assignment, a ``for``/``async for`` target, a
    ``with ... as`` binding, a comprehension target and ``del`` -- so no
    node-type enumeration is needed to catch them. A
    ``setattr``/``object.__setattr__`` call naming a literal attribute is a
    write too, even though it never produces an ``Attribute`` node at all.
    """
    writes: dict[str, int] = {}
    for node in _walk_method_excluding_nested_self_scopes(method_node):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "self"
            and isinstance(node.ctx, (ast.Store, ast.Del))
        ):
            writes.setdefault(node.attr, node.lineno)
        elif isinstance(node, ast.Call):
            attr = _setattr_literal_target(node)
            if attr is not None:
                writes.setdefault(attr, node.lineno)
    return writes


def _owned_state_violations(module_stem: str, tree: ast.Module) -> list[Violation]:
    """Rule 4: every method of a collaborator class assigns only declared state.

    Scoped to classes that actually hold the facade reference (assign
    ``self._core`` in ``__init__``) -- the rule governs collaborators
    constructed as ``X(core)``, not every helper class a collaborator module
    happens to define. ``_LatencyRingBuffer`` is one such plain helper: it
    takes no facade reference at all, so it is not a collaborator this rule
    applies to.

    Checked across every method, not only ``__init__``: a cached reference
    assigned the first time some other method runs is exactly as undeclared
    as one assigned in the constructor, and only scanning ``__init__`` would
    miss it entirely. The facade reference itself, ``self._core``, is only
    ever allowed in ``__init__`` -- a collaborator that rebinds it later
    could end up writing through a stale facade, exactly the hazard the
    "read live, never copied" contract exists to rule out, so reassigning it
    anywhere else is undeclared state too, not a renewal of an already
    declared one.
    """
    violations: list[Violation] = []
    for class_node in ast.walk(tree):
        if not isinstance(class_node, ast.ClassDef):
            continue
        methods = {
            item.name: item
            for item in class_node.body
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        init_node = methods.get("__init__")
        if init_node is None or _FACADE_REFERENCE_ATTR not in _self_attribute_writes(init_node):
            continue
        owned_state = _OWNED_STATE.get(class_node.name, frozenset())
        for method_name, method_node in methods.items():
            allowed = (
                owned_state | {_FACADE_REFERENCE_ATTR} if method_name == "__init__" else owned_state
            )
            violations.extend(
                Violation(
                    "undeclared-owned-state",
                    f"{module_stem}.{class_node.name}.{method_name}",
                    lineno,
                    attr,
                )
                for attr, lineno in _self_attribute_writes(method_node).items()
                if attr not in allowed
            )
    return violations


def _audit_module(path: Path) -> list[Violation]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    violations = _LiteralAndCallAuditor(path.stem).audit(tree)
    violations += _sibling_import_violations(path.stem, tree)
    violations += _owned_state_violations(path.stem, tree)
    return violations


def test_every_collaborator_module_is_clean() -> None:
    """No collaborator module under ``core/`` breaches any of the eight rules."""
    violations = [v for path in _collaborator_modules() for v in _audit_module(path)]
    assert not violations, "architecture violations found:\n" + "\n".join(
        str(v) for v in violations
    )


#: The allow-listed methods that only hold trigger DDL, each with the number of ``execute`` calls
#: whose statement names a transaction: the embedding counters create three triggers through one
#: call that formats the event in, and the revision floor creates a delete and an insert trigger
#: for each table through two.
_TRIGGER_CREATORS = (
    ("_add_embedding_generation_counters", 1),
    ("_add_revision_floor", 2),
)

#: ``_TRANSACTION_TOKEN_RE`` for a statement's ``ast.unparse`` source, which spells a newline as the
#: two characters ``\n``: a keyword at the start of a line follows the ``n`` and still counts.
_UNPARSED_TRANSACTION_TOKEN_RE = re.compile(
    r"(?:\b|(?<=\\n))(?:BEGIN|COMMIT|ROLLBACK|SAVEPOINT|RELEASE)\b", re.IGNORECASE
)


@pytest.mark.parametrize(("method_name", "trigger_statements"), _TRIGGER_CREATORS)
def test_the_allow_listed_trigger_creator_controls_no_transaction(
    method_name: str, trigger_statements: int
) -> None:
    """An allow-listed method that only holds trigger DDL has no transaction control.

    ``_add_embedding_generation_counters`` and ``_add_revision_floor`` are on the allow-list because
    the trigger bodies they create contain the literal ``BEGIN ... END``. Being listed exempts the
    whole method from the transaction rules, so this pins what the exemption is for: the step each
    belongs to runs inside the write transaction that ``_apply_core_step`` opened, and the method
    must neither commit, roll back nor run a script, and may name a transaction keyword only inside
    a ``CREATE TRIGGER`` statement.
    """
    tree = ast.parse((_CORE_PACKAGE_DIR / "migrator.py").read_text(encoding="utf-8"))
    method = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.AsyncFunctionDef) and node.name == method_name
    )
    forbidden = [
        node.attr
        for node in ast.walk(method)
        if isinstance(node, ast.Attribute) and node.attr in _FORBIDDEN_ATTRS
    ]
    assert forbidden == []
    statements = [
        ast.unparse(node.args[0])
        for node in ast.walk(method)
        if isinstance(node, ast.Call) and node.args and isinstance(node.func, ast.Attribute)
        if node.func.attr == "execute"
    ]
    naming_a_transaction = [
        text for text in statements if _UNPARSED_TRANSACTION_TOKEN_RE.search(text)
    ]
    assert len(naming_a_transaction) == trigger_statements
    assert all("CREATE TRIGGER" in text for text in naming_a_transaction)


def test_collaborator_modules_are_discovered() -> None:
    """Sanity check: the walk actually finds the collaborator modules.

    Guards against a path-resolution mistake that would make
    ``test_every_collaborator_module_is_clean`` pass vacuously because it
    audited zero files.
    """
    stems = {path.stem for path in _collaborator_modules()}
    assert "metrics" in stems
    assert "migrator" in stems
    assert "retrieval" in stems
    assert "lifecycle" in stems
    assert "_cleanup" not in stems
    assert "schema_constants" not in stems
    # The pure retrieval helpers are helper modules, not collaborators: they
    # hold no facade reference and are excluded from the eight-rule audit
    # above, like the other helper modules.
    assert "fts_query" not in stems
    assert "scoring" not in stems
    assert "collapse" not in stems
    assert "embedding_roles" not in stems
    assert "embedding_coverage" not in stems
    assert "_task_flags" not in stems
    assert "_search_notices" not in stems
    # The guarded-UPDATE builder is read by the facade and by the lifecycle
    # collaborator, so it is a helper, not a collaborator.
    assert "update_sql" not in stems


def _helper_modules() -> list[Path]:
    """Return every helper module path under the core package."""
    return sorted(path for path in _CORE_PACKAGE_DIR.glob("*.py") if path.stem in _HELPER_STEMS)


def _helper_purity_violations(module_stem: str, tree: ast.Module) -> list[Violation]:
    """A helper module never imports ``engrava_core`` or a collaborator module.

    Helper modules (``_HELPER_STEMS``) sit outside the eight-rule collaborator
    audit above (``_collaborator_modules()`` excludes them on purpose), which
    means nothing else in this file ever looks at their imports. Without this
    check, a helper that reached back up to ``engrava_core`` or sideways into
    a collaborator module would quietly become a second collaborator wearing
    a helper's exemption -- invisible to every rule above. A helper may still
    import another helper (``_cleanup`` imports ``_logging``).

    The ``engrava_core`` rule also fires on the module's *re-exported* class,
    not only its own module path: ``SqliteEngravaCore`` is re-exported from
    ``engrava.infrastructure.sqlite`` and from top-level ``engrava``, so
    checking only for ``_ENGRAVA_CORE_MODULE`` in the import's target set
    would miss ``from engrava import SqliteEngravaCore`` and
    ``from engrava.infrastructure.sqlite import SqliteEngravaCore`` -- a
    helper reaching the facade class through either re-export is exactly as
    much a back-door collaborator as one importing ``engrava_core`` directly.
    """
    violations: list[Violation] = []
    allowed = {f"{_CORE_PACKAGE_PREFIX}.{stem}" for stem in _HELPER_STEMS}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == _ENGRAVA_CORE_MODULE:
                    violations.append(
                        Violation("helper-imports-core", module_stem, node.lineno, alias.name)
                    )
                elif alias.name.startswith(
                    f"{_CORE_PACKAGE_PREFIX}."
                ) and not _is_allowed_core_target(alias.name, allowed):
                    violations.append(
                        Violation(
                            "helper-imports-collaborator", module_stem, node.lineno, alias.name
                        )
                    )
        elif isinstance(node, ast.ImportFrom):
            targets = _import_from_targets(module_stem, node)
            if _ENGRAVA_CORE_MODULE in targets:
                violations.append(
                    Violation("helper-imports-core", module_stem, node.lineno, _ENGRAVA_CORE_MODULE)
                )
            violations.extend(
                Violation(
                    "helper-imports-core-class",
                    module_stem,
                    node.lineno,
                    f"{node.module}.{alias.name}",
                )
                for alias in node.names
                if alias.name == "SqliteEngravaCore"
            )
            violations.extend(
                Violation("helper-imports-collaborator", module_stem, node.lineno, target)
                for target in targets
                if target.startswith(f"{_CORE_PACKAGE_PREFIX}.")
                and target != _CORE_PACKAGE_PREFIX
                and not _is_allowed_core_target(target, allowed)
            )
    return violations


def test_no_helper_module_imports_engrava_core_or_a_collaborator() -> None:
    """A helper module never reaches up to the facade or sideways into a collaborator.

    Three planted mutations this test must catch, each turning a helper
    into a back-door collaborator invisible to the eight collaborator
    rules above (helper modules are excluded from ``_collaborator_modules()``
    on purpose, so this is the one check that still looks at them): adding
    ``from engrava.infrastructure.sqlite import engrava_core`` to
    ``core/fts_query.py``; adding ``from engrava.infrastructure.sqlite
    import SqliteEngravaCore`` to it; and adding ``from engrava import
    SqliteEngravaCore`` to it -- the module path and both of the class's
    re-exports.
    """
    violations = [
        v
        for path in _helper_modules()
        for v in _helper_purity_violations(path.stem, ast.parse(path.read_text(encoding="utf-8")))
    ]
    assert not violations, "helper purity violations found:\n" + "\n".join(
        str(v) for v in violations
    )


# -- unit tests of the owned-state rule itself, on synthetic source ---------


def _owned_state_violations_in(source: str) -> list[Violation]:
    """Run the owned-state rule against synthetic, self-contained source.

    Calls the exact production entry point, ``_owned_state_violations``, so
    a regression in the rule itself -- not a reimplementation of it -- is
    what these cases would catch.
    """
    tree = ast.parse(textwrap.dedent(source))
    return _owned_state_violations("synthetic", tree)


@pytest.mark.parametrize(
    ("source", "expected_attr"),
    [
        pytest.param(
            """
            class Collaborator:
                def __init__(self, core):
                    self._core = core

                def method(self, items):
                    for self._x in items:
                        pass
            """,
            "_x",
            id="for-loop target",
        ),
        pytest.param(
            """
            class Collaborator:
                def __init__(self, core):
                    self._core = core

                def method(self, path):
                    with open(path) as self._x:
                        pass
            """,
            "_x",
            id="with-as target",
        ),
        pytest.param(
            """
            class Collaborator:
                def __init__(self, core):
                    self._core = core

                def method(self):
                    del self._x
            """,
            "_x",
            id="del target",
        ),
        pytest.param(
            """
            class Collaborator:
                def __init__(self, core):
                    self._core = core

                def method(self, items):
                    return [0 for self._x in items]
            """,
            "_x",
            id="comprehension target",
        ),
        pytest.param(
            """
            class Collaborator:
                def __init__(self, core):
                    self._core = core

                def method(self):
                    setattr(self, "_x", 1)
            """,
            "_x",
            id="setattr call",
        ),
        pytest.param(
            """
            class Collaborator:
                def __init__(self, core):
                    self._core = core

                def method(self):
                    self._x, self._y = 1, 2
            """,
            "_x",
            id="tuple target",
        ),
    ],
)
def test_owned_state_rule_flags_every_write_shape(source: str, expected_attr: str) -> None:
    """Every write shape the rule's own docstring claims to cover is caught.

    Each case assigns ``self._core`` in ``__init__`` only, so the single
    declared violation the rule must report is the method body's own write,
    not the constructor's facade assignment.
    """
    violations = _owned_state_violations_in(source)
    attrs = {v.detail for v in violations}
    assert expected_attr in attrs, f"expected {expected_attr!r} in {attrs}"


def test_owned_state_rule_allows_a_plain_read() -> None:
    """A read through the facade, with no write anywhere, produces no violation."""
    source = """
        class Collaborator:
            def __init__(self, core):
                self._core = core

            def method(self):
                return self._core._db
    """
    assert _owned_state_violations_in(source) == []


def test_owned_state_rule_ignores_a_nested_classs_own_self() -> None:
    """A nested class's own method body has its own ``self``, not the enclosing one's.

    ``Inner.__init__`` binds its own ``self`` parameter, so the walk skips
    its body; if that skip were ever lost, ``self._y = y`` would be flagged
    as undeclared state on ``Collaborator`` instead -- it belongs to
    ``Inner``, a distinct ``self``. The rule skips the body of a nested
    function or lambda that binds its own ``self``: this case resolves that
    way, since the write sits inside a method that binds its own ``self``,
    not directly in ``Inner``'s class body.
    """
    source = """
        class Collaborator:
            def __init__(self, core):
                self._core = core

            def method(self):
                class Inner:
                    def __init__(self, y):
                        self._y = y
                return Inner
    """
    assert _owned_state_violations_in(source) == []


def test_owned_state_rule_walks_a_closure_over_self() -> None:
    """A nested function writing to the enclosing method's ``self`` is still caught."""
    source = """
        class Collaborator:
            def __init__(self, core):
                self._core = core

            def method(self):
                def helper():
                    self._cache = {}
                helper()
    """
    violations = _owned_state_violations_in(source)
    assert {v.detail for v in violations} == {"_cache"}


def test_owned_state_rule_flags_a_write_directly_in_a_nested_class_body() -> None:
    """A statement directly in a nested class's body still reads the method's own ``self``.

    Class bodies do not bind their own ``self``; ``self._cache = 123`` sits
    directly in ``Inner``'s body, not inside one of ``Inner``'s methods, so
    the name ``self`` it reads resolves to ``method``'s own parameter.
    """
    source = """
        class Collaborator:
            def __init__(self, core):
                self._core = core

            def method(self):
                class Inner:
                    self._cache = 123
                return Inner
    """
    violations = _owned_state_violations_in(source)
    assert {v.detail for v in violations} == {"_cache"}


def test_owned_state_rule_flags_a_setattr_in_a_nested_class_body() -> None:
    """A literal ``setattr(self, ...)`` directly in a nested class's body is caught too.

    Same scope as a direct assignment in the class body -- no method, no
    own ``self`` parameter -- so ``self`` still names the enclosing
    method's.
    """
    source = """
        class Collaborator:
            def __init__(self, core):
                self._core = core

            def method(self):
                class Inner:
                    setattr(self, "_cache", 123)
                return Inner
    """
    violations = _owned_state_violations_in(source)
    assert {v.detail for v in violations} == {"_cache"}


def test_owned_state_rule_ignores_a_nested_classs_own_method() -> None:
    """A plain (non-``__init__``) method of a nested class has its own ``self`` too.

    ``Inner.m`` binds its own ``self`` parameter, so the walk skips its
    body; ``self._x = 1`` belongs to ``Inner``, not ``Collaborator``.
    """
    source = """
        class Collaborator:
            def __init__(self, core):
                self._core = core

            def method(self):
                class Inner:
                    def m(self):
                        self._x = 1
                return Inner
    """
    assert _owned_state_violations_in(source) == []


def test_owned_state_rule_ignores_a_nested_function_with_its_own_self() -> None:
    """A nested function that takes its own ``self`` parameter has an unrelated ``self``.

    Unlike the closure in ``test_owned_state_rule_walks_a_closure_over_self``,
    ``f`` declares its own ``self`` -- the write inside it is not the
    enclosing ``method``'s.
    """
    source = """
        class Collaborator:
            def __init__(self, core):
                self._core = core

            def method(self):
                def f(self):
                    self._x = 1
                return f
    """
    assert _owned_state_violations_in(source) == []
