"""No test may monkeypatch a name through ``engrava_core`` once it has moved.

A collaborator extraction removes a private name from
``engrava_core.py``'s own namespace and (where a test needs it) re-exports it
instead -- a plain ``from <collaborator module> import <name>`` with no
``__init__``-style shim. ``monkeypatch.setattr`` and ``mock.patch`` write
through whatever object they are given, so a stale test that still targets
``engrava.infrastructure.sqlite.engrava_core.<name>`` would silently patch
the *re-exported binding* in the facade module's namespace, not the
collaborator's own module-level object the moved code actually reads --
the patch would appear to succeed and then do nothing live code observes.

``MOVED_NAMES`` grows by one extraction's worth of names each time a step
moves something tests patch directly; it holds ``_LatencyRingBuffer`` and
``_SUPPRESS_SEARCH_METRICS`` after this change. An imported binding the core
still reads through its own module globals -- for example
``EdgeRecord`` (``test_edge_metadata.py``) -- is not a moved name and stays
patchable through ``engrava_core``.

This is a **static, exact-literal-only** check: it parses every test module
with ``ast`` and flags a ``monkeypatch.setattr`` / ``patch`` / ``patch.object``
call only when its target is spelled out literally, either as a single
dotted string (``"engrava.infrastructure.sqlite.engrava_core.<name>"``) or as
a module reference this same file imports under some local name (an aliased
``from engrava.infrastructure.sqlite import engrava_core as ...``) plus a
literal string attribute name. Either argument form is recognised whether
passed positionally or by keyword (``patch(target="...")``,
``patch.object(target=..., attribute="...")``,
``monkeypatch.setattr(target=..., name="...")``) -- a literal target does
not stop being literal for having a keyword in front of it. A target
assembled at runtime (an f-string, a variable holding the name,
``getattr``-based patching) is invisible to this check by construction, the
same limitation ``test_extension_infrastructure_boundary.py``'s import walk
documents for itself.
"""

from __future__ import annotations

import ast
from pathlib import Path

#: Names a collaborator extraction has moved out of ``engrava_core.py``'s own
#: namespace. Grows by one extraction's worth each time a later step moves
#: something tests patch directly.
MOVED_NAMES = frozenset(
    {
        "_LatencyRingBuffer",
        "_SUPPRESS_SEARCH_METRICS",
        "_run_cleanup_step_quietly",
        "CORE_SCHEMA_HEAD_VERSION",
        "_CORE_SCHEMA_BOOTSTRAP_FLOOR",
        "_FK_RECREATE_TARGET_VERSION",
        "_CORE_TABLE_NAMES",
        "_CANONICAL_TIMESTAMP_COLUMNS",
        "_CANONICAL_WHOLE_SECOND_GLOB",
        "_CANONICAL_FRACTION_GLOB",
        "_ZERO_FRACTION_GLOB",
        "_TIMESTAMP_NORMALISATION_BATCH_SIZE",
    }
)

_ENGRAVA_CORE_MODULE = "engrava.infrastructure.sqlite.engrava_core"
_TESTS_ROOT = Path(__file__).parent.parent
_PATCH_METHOD_NAMES = frozenset({"setattr", "object", "patch"})

#: The keyword each patch method's second positional parameter is spelled
#: as, for the module-reference-plus-literal-name call shape --
#: ``MonkeyPatch.setattr(target, name, ...)`` and
#: ``unittest.mock.patch.object(target, attribute, ...)``. ``patch`` itself
#: has no such parameter (its second positional is ``new``, not a name), so
#: it is absent here and never matches that shape.
_SECOND_ARG_KEYWORD = {"setattr": "name", "object": "attribute"}


def _call_attr_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return None


def _engrava_core_local_aliases(tree: ast.Module) -> frozenset[str]:
    """Return every local name this module binds to the ``engrava_core`` module itself.

    Covers ``from engrava.infrastructure.sqlite import engrava_core`` (and its
    aliased form) and ``import engrava.infrastructure.sqlite.engrava_core as
    X`` -- the two forms this test suite actually uses to get a bare module
    reference onto which ``monkeypatch.setattr``/``patch.object`` can target an
    attribute by name.
    """
    aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "engrava.infrastructure.sqlite":
            aliases.update(
                alias.asname or alias.name for alias in node.names if alias.name == "engrava_core"
            )
        elif isinstance(node, ast.Import):
            aliases.update(
                alias.asname
                for alias in node.names
                if alias.name == _ENGRAVA_CORE_MODULE and alias.asname
            )
    return frozenset(aliases)


def _resolve_arg(node: ast.Call, position: int, keyword: str) -> ast.expr | None:
    """Return the argument the call passes at *position*, positional or by *keyword*.

    ``patch(target="...", new=None)`` passes the same first parameter
    ``setattr("engrava_core._LatencyRingBuffer", value)`` does, only by
    keyword instead of position -- a literal target spelled out as
    ``target=...`` is exactly as patchable as one spelled out positionally,
    so both must resolve to the same argument node here.
    """
    if position < len(node.args):
        return node.args[position]
    for kw in node.keywords:
        if kw.arg == keyword:
            return kw.value
    return None


def _moved_name_violations(path: Path) -> list[tuple[int, str]]:
    """Return every ``(lineno, target)`` patch of a moved name found in *path*."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    aliases = _engrava_core_local_aliases(tree)
    violations: list[tuple[int, str]] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        attr = _call_attr_name(node.func)
        if attr not in _PATCH_METHOD_NAMES:
            continue

        target_arg = _resolve_arg(node, 0, "target")

        # Single dotted-string target: setattr("mod.path.Name", ...) / patch("mod.path.Name")
        # / patch(target="mod.path.Name", new=...).
        if isinstance(target_arg, ast.Constant) and isinstance(target_arg.value, str):
            prefix, _, name = target_arg.value.rpartition(".")
            if prefix == _ENGRAVA_CORE_MODULE and name in MOVED_NAMES:
                violations.append((node.lineno, target_arg.value))
                continue

        # Module-reference + literal-name target: setattr(engrava_core, "Name", ...)
        # / patch.object(engrava_core, "Name") / patch.object(target=engrava_core,
        # attribute="Name") / monkeypatch.setattr(target=engrava_core, name="Name").
        second_keyword = _SECOND_ARG_KEYWORD.get(attr)
        name_arg = _resolve_arg(node, 1, second_keyword) if second_keyword else None
        if (
            isinstance(target_arg, ast.Name)
            and target_arg.id in aliases
            and isinstance(name_arg, ast.Constant)
            and isinstance(name_arg.value, str)
            and name_arg.value in MOVED_NAMES
        ):
            violations.append((node.lineno, f"{target_arg.id}.{name_arg.value}"))

    return violations


def test_no_test_patches_a_moved_name_through_engrava_core() -> None:
    """No test file monkeypatches a moved name's old location in ``engrava_core``.

    A planted mutation this test must catch: a test patches
    ``engrava_core._LatencyRingBuffer`` -- that call's target is exactly a
    moved name, literally spelled out, and this assertion goes red.
    """
    offenders = [
        f"{path.relative_to(_TESTS_ROOT.parent)}:{lineno}: {target}"
        for path in sorted(_TESTS_ROOT.rglob("*.py"))
        for lineno, target in _moved_name_violations(path)
    ]
    assert not offenders, "patches a moved name through engrava_core:\n" + "\n".join(offenders)
