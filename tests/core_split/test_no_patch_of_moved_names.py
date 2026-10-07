"""No test may monkeypatch a name through the wrong module once it has moved.

A collaborator extraction removes a private name from
``engrava_core.py``'s own namespace and (where a test needs it) re-exports it
instead -- a plain ``from <collaborator module> import <name>`` with no
``__init__``-style shim. ``monkeypatch.setattr`` and ``mock.patch`` write
through whatever object they are given, so a stale test that still targets
the wrong module would silently patch a *re-exported binding*, not the
object the moved code actually reads -- the patch would appear to succeed
and then do nothing live code observes. Two distinct ways to get this wrong
exist, and this file catches both:

* ``MOVED_NAMES`` -- a name moved out of ``engrava_core.py`` that nothing in
  the facade reads anymore (only the collaborator's own module globals do).
  Patching it through ``engrava_core`` misses; the patch must target the
  helper module. Grows by one extraction's worth of names each time a step
  moves something tests patch directly; it holds ``_LatencyRingBuffer`` and
  ``_SUPPRESS_SEARCH_METRICS`` after the first collaborator extraction. An
  imported binding the core still reads through its own module globals --
  for example ``EdgeRecord`` (``test_edge_metadata.py``) -- is not a moved
  name and stays patchable through ``engrava_core``.
* ``FACADE_READ_NAMES`` -- the inverse: a name a facade method still looks up
  through ``engrava_core``'s own module globals (the re-exported binding),
  even though its code now lives in a helper module under
  ``engrava.infrastructure.sqlite.core``. Patching it through the helper
  module misses the facade; the patch must stay on ``engrava_core``.

This is a **static, exact-literal-only** check: it parses every test module
with ``ast`` and flags a ``monkeypatch.setattr`` / ``patch`` / ``patch.object``
call only when its target is spelled out literally, either as a single
dotted string (``"engrava.infrastructure.sqlite.engrava_core.<name>"``, or
the equivalent dotted path under ``engrava.infrastructure.sqlite.core``) or
as a module reference this same file imports under some local name (an
aliased ``from engrava.infrastructure.sqlite import engrava_core as ...`` or
``from engrava.infrastructure.sqlite.core import fts_query as ...``) plus a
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
#: namespace, with no facade read left behind. Grows by one extraction's
#: worth each time a later step moves something tests patch directly.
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
        # core/fts_query.py -- eight module-internal FTS helpers, read only by
        # other code inside fts_query.py itself.
        "_query_is_expert_syntax",
        "_has_balanced_quoted_phrase",
        "_strip_fts_boundary_punctuation",
        "_collapse_fts_wildcards",
        "_sanitize_fts_bare_token",
        "_normalize_fts_token",
        "_fragment_exposes_fts_operator",
        "_format_fts_bare_fragment",
        # core/fts_query.py -- the three constants, read only inside that module.
        "_FTS_FIELD_FILTER_RE",
        "_FTS_UNSAFE_CHAR_RE",
        "_FTS_BOOLEAN_OPERATORS",
        # core/collapse.py -- has no caller in src/, only tests.
        "_collapse_ranked_by_unit",
    }
)

#: Names a collaborator extraction moved out of ``engrava_core.py`` that a
#: facade method still reads through the facade module's own globals (the
#: re-exported binding). Patching one of these through the helper module it
#: now lives in would miss the facade read.
FACADE_READ_NAMES = frozenset(
    {
        # core/fts_query.py -- search_fts's two entry points.
        "_normalize_fts_query",
        "_normalize_fts_query_bare",
        # core/scoring.py -- read by the hybrid/vector/reflections-only arms.
        "_sort_scored_descending",
        "_normalize_min_max",
        "_parse_recency_now",
        "_parse_row_timestamp",
        # core/collapse.py -- read by search_hybrid's collapse step.
        "_normalize_collapse_key",
        "_retain_ranked_by_unit",
    }
)

_ENGRAVA_CORE_MODULE = "engrava.infrastructure.sqlite.engrava_core"
#: The helper modules a moved name's code can live in. A patch that targets
#: one of these with a name from ``FACADE_READ_NAMES`` misses the facade
#: read, exactly as a patch of a ``MOVED_NAMES`` name through
#: ``engrava_core`` misses the collaborator's own read.
_HELPER_MODULES = frozenset(
    {
        "engrava.infrastructure.sqlite.core.fts_query",
        "engrava.infrastructure.sqlite.core.scoring",
        "engrava.infrastructure.sqlite.core.collapse",
    }
)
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


def _module_local_aliases(tree: ast.Module, module_dotted: str) -> frozenset[str]:
    """Return every local name this module binds to *module_dotted* itself.

    Covers ``from <package> import <stem>`` (and its aliased form) and
    ``import <package>.<stem> as X`` -- the two forms this test suite
    actually uses to get a bare module reference onto which
    ``monkeypatch.setattr``/``patch.object`` can target an attribute by name.
    Works for ``engrava_core`` and for each of the three helper modules
    alike: *module_dotted* carries its own package/stem split.
    """
    package, _, stem = module_dotted.rpartition(".")
    aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == package:
            aliases.update(alias.asname or alias.name for alias in node.names if alias.name == stem)
        elif isinstance(node, ast.Import):
            aliases.update(
                alias.asname for alias in node.names if alias.name == module_dotted and alias.asname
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


def _module_role(module_dotted: str) -> frozenset[str]:
    """Classify a dotted module path as ``{"engrava_core"}``, ``{"helper"}`` or empty."""
    if module_dotted == _ENGRAVA_CORE_MODULE:
        return frozenset({"engrava_core"})
    if module_dotted in _HELPER_MODULES:
        return frozenset({"helper"})
    return frozenset()


def _name_violates(roles: frozenset[str], name: str) -> bool:
    """Return whether patching *name* through a module carrying any of *roles* misses its read.

    ``engrava_core`` misses a ``MOVED_NAMES`` name (the collaborator no
    longer reads it through the facade); ``helper`` misses a
    ``FACADE_READ_NAMES`` name (the facade still reads it through
    ``engrava_core``, not through the helper module the code now lives in).

    *roles* is a set rather than one role, because the alias-to-module map
    this file builds is file-wide, not per function: the same local alias
    name (``import ... as m``) can be bound to a different module in two
    unrelated functions of the same test file, and both bindings are real.
    Keeping every role a binding could carry -- rather than letting a later
    binding silently overwrite an earlier one for the same alias name --
    means neither function's patch goes unchecked.
    """
    return ("engrava_core" in roles and name in MOVED_NAMES) or (
        "helper" in roles and name in FACADE_READ_NAMES
    )


def _moved_name_violations(path: Path) -> list[tuple[int, str]]:
    """Return every ``(lineno, target)`` patch of a name through the wrong module in *path*.

    Two independent directions, both literal-target-only (see module
    docstring): a ``MOVED_NAMES`` name patched through ``engrava_core``
    (misses the collaborator), and a ``FACADE_READ_NAMES`` name patched
    through one of the three helper modules (misses the facade).
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    alias_role_sets: dict[str, set[str]] = {}
    for alias in _module_local_aliases(tree, _ENGRAVA_CORE_MODULE):
        alias_role_sets.setdefault(alias, set()).add("engrava_core")
    for helper_module in _HELPER_MODULES:
        for alias in _module_local_aliases(tree, helper_module):
            alias_role_sets.setdefault(alias, set()).add("helper")
    alias_roles: dict[str, frozenset[str]] = {
        alias: frozenset(roles) for alias, roles in alias_role_sets.items()
    }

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
            if _name_violates(_module_role(prefix), name):
                violations.append((node.lineno, target_arg.value))
            continue

        # Module-reference + literal-name target: setattr(engrava_core, "Name", ...)
        # / patch.object(engrava_core, "Name") / patch.object(target=engrava_core,
        # attribute="Name") / monkeypatch.setattr(target=engrava_core, name="Name") --
        # and the same four shapes against a helper-module reference.
        second_keyword = _SECOND_ARG_KEYWORD.get(attr)
        name_arg = _resolve_arg(node, 1, second_keyword) if second_keyword else None
        if (
            isinstance(target_arg, ast.Name)
            and isinstance(name_arg, ast.Constant)
            and isinstance(name_arg.value, str)
            and _name_violates(alias_roles.get(target_arg.id, frozenset()), name_arg.value)
        ):
            violations.append((node.lineno, f"{target_arg.id}.{name_arg.value}"))

    return violations


def test_no_test_patches_a_moved_name_through_the_wrong_module() -> None:
    """No test file patches a moved name's code through a module that cannot see it.

    Two planted mutations this test must catch: a test patches
    ``engrava_core._LatencyRingBuffer`` (a ``MOVED_NAMES`` name, literally
    spelled out, patched through its old facade location instead of
    ``core.metrics``); and a test patches
    ``engrava.infrastructure.sqlite.core.fts_query._normalize_fts_query`` (a
    ``FACADE_READ_NAMES`` name patched through the helper module instead of
    ``engrava_core``, where the facade still looks it up). Either shape goes
    red here.
    """
    offenders = [
        f"{path.relative_to(_TESTS_ROOT.parent)}:{lineno}: {target}"
        for path in sorted(_TESTS_ROOT.rglob("*.py"))
        for lineno, target in _moved_name_violations(path)
    ]
    assert not offenders, "patches a name through the wrong module:\n" + "\n".join(offenders)


def test_alias_role_is_not_lost_when_the_same_name_is_reused_for_another_module(
    tmp_path: Path,
) -> None:
    """A local alias bound to two different modules, in two functions, keeps both roles.

    Regression for a bug in generalising this scanner to both directions: the
    alias-to-module map used to be ``dict[str, str]``, built with one
    ``dict.fromkeys(...)`` per module and merged with ``dict.update`` --
    across the *whole file*, not per function. A local alias name is only
    ever resolved by its literal text (``_module_local_aliases`` walks every
    import in the file, regardless of which function holds it), so two
    unrelated functions that both import under the same local name ``m`` --
    one binding it to ``engrava_core``, the other to ``core.fts_query`` --
    collapsed to one role: the ``engrava_core`` aliases were collected
    first and the helper-module aliases merged over them, so the helper
    role always won, whatever the order of the two functions in the file.
    Here that cost a real violation: ``m``'s ``engrava_core`` role was
    overwritten by the helper role, so the ``setattr``
    patching ``_LatencyRingBuffer`` through ``m`` (a ``MOVED_NAMES`` name)
    went unflagged, exactly the shape rows 2-3 of this file exist to catch.
    """
    source = (
        "def test_one(monkeypatch):\n"
        "    import engrava.infrastructure.sqlite.engrava_core as m\n"
        '    monkeypatch.setattr(m, "_LatencyRingBuffer", None)\n'
        "\n"
        "\n"
        "def test_two():\n"
        "    import engrava.infrastructure.sqlite.core.fts_query as m\n"
    )
    synthetic = tmp_path / "test_synthetic_alias_reuse.py"
    synthetic.write_text(source, encoding="utf-8")

    violations = _moved_name_violations(synthetic)

    assert any(target.endswith("_LatencyRingBuffer") for _, target in violations), violations
