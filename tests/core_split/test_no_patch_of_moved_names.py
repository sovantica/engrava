"""No test may monkeypatch a name through the wrong module once it has moved.

A collaborator extraction removes a private name from
``engrava_core.py``'s own namespace and (where a test needs it) re-exports it
instead -- a plain ``from <collaborator module> import <name>`` with no
``__init__``-style shim. ``monkeypatch.setattr`` and ``mock.patch`` write
through whatever object they are given, so a stale test that still targets
the wrong module would silently patch a *re-exported binding*, not the
object the moved code actually reads -- the patch would appear to succeed
and then do nothing live code observes. Three distinct ways to get this wrong
exist, and this file catches all three:

* ``MOVED_NAMES`` -- a name moved out of ``engrava_core.py`` that nothing in
  the facade reads anymore (only the collaborator's own module globals do).
  Patching it through ``engrava_core`` misses; the patch must target the
  module the code now lives in. Grows by one extraction's worth of names each
  time a step moves something tests patch directly; it holds
  ``_LatencyRingBuffer`` after the first collaborator extraction. An imported
  binding the core still reads through its own module globals -- for example
  ``EdgeRecord`` (``test_edge_metadata.py``) -- is not a moved name and stays
  patchable through ``engrava_core``.
* ``COLLABORATOR_READ_NAMES`` -- the inverse, and not necessarily the facade
  any longer: a name defined in a helper module (``fts_query``, ``scoring``,
  ``collapse``, ``embedding_roles``, ``_task_flags``) that is actually read
  only inside one or more *collaborator* modules
  (``engrava.infrastructure.sqlite.core.*``, each through its own import),
  never through ``engrava_core`` and never through the helper module that
  merely defines it. Patching it through ``engrava_core`` or through any
  helper module misses every real reader; the patch must target a
  collaborator module. Most of these names have exactly one collaborator
  reader (``retrieval``); two are exceptions, each with its own reason where
  declared below: ``_SUPPRESS_SEARCH_METRICS`` is read by both ``metrics`` and
  ``retrieval``, and ``_retain_ranked_by_unit`` is also read by the
  ``collapse`` helper itself -- but only from test-only code no ``src`` path
  reaches, so a patch through ``core.collapse`` still misses the engine and
  stays rejected.
* ``FACADE_AND_COLLABORATOR_READ_NAMES`` -- a name defined in a helper module
  that both the facade and a collaborator read, each through its own import:
  ``_SUPPRESS_NESTED_AUTO_COMMIT`` (``core._task_flags``; read by the
  facade's ``_maybe_commit`` and by ``lifecycle``) and ``_build_update_sql``
  (``core.update_sql``; read by the facade's three update writers and by
  ``lifecycle``). A patch through ``engrava_core`` reaches the facade's
  readers and a patch through ``lifecycle`` reaches the collaborator's, which
  is what a test aimed at that module wants (a binding a module reads through
  its own globals stays patchable there), so neither is rejected. A patch
  through the defining helper module reaches no reader at all, so that one is.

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

import pytest

#: Names a collaborator extraction has moved out of ``engrava_core.py``'s own
#: namespace, with no facade read left behind. Grows by one extraction's
#: worth each time a later step moves something tests patch directly.
MOVED_NAMES = frozenset(
    {
        "_LatencyRingBuffer",
        "_run_cleanup_step_quietly",
        # CORE_SCHEMA_HEAD_VERSION is not listed: the facade's read-only schema
        # gate reads it through its own import, so it stays patchable here.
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
        # core/retrieval.py -- two module-internal functions and five constants,
        # read only by the engine's own methods in that same module (their only
        # caller, search_similar / search_hybrid's siblings, moved there too).
        "_query_vector_is_degenerate",
        "_archived_exclusion_sql",
        "_RECENCY_NUDGE_THRESHOLD",
        "_DEFAULT_RECENCY_NOW_HALF_LIFE_SECONDS",
        "_MIN_RECENCY_SCORE",
        "_VEC0_OVERFETCH_CAP",
        "_SQLITE_MAX_VARS",
        # core/lifecycle.py -- one dataclass, one constant and five functions,
        # read only by the service's own methods in that same module (the
        # facade's stubs delegate, so the facade reads none of them).
        "_HygieneGcOutcome",
        "_ORPHAN_SWEEP_PAGE_SIZE",
        "_split_expired_by_pinned",
        "_clamp_decay",
        "_hygiene_protected",
        "_ensure_utc",
        "_hygiene_inactive_enough",
    }
)

#: Names defined in a helper module but actually read only inside one or more
#: *collaborator* modules, each through its own import -- never through
#: ``engrava_core`` (no facade method reads any of these any longer) and
#: never through the helper module that merely defines them. Patching one of
#: these through ``engrava_core`` or through a helper module misses every
#: real reader; the patch must target a collaborator module.
COLLABORATOR_READ_NAMES = frozenset(
    {
        # core/fts_query.py -- search_fts's two entry points, read by retrieval.py.
        "_normalize_fts_query",
        "_normalize_fts_query_bare",
        # core/scoring.py -- read by retrieval.py's hybrid/vector/reflections-only arms.
        "_sort_scored_descending",
        "_normalize_min_max",
        "_parse_recency_now",
        "_parse_row_timestamp",
        # core/collapse.py -- read by retrieval.py's search_hybrid collapse step.
        # _retain_ranked_by_unit is also read by collapse.py's own
        # _collapse_ranked_by_unit, but no src code calls that function (only
        # tests do), so a patch through core.collapse still misses the engine
        # and stays rejected, exactly as it was already rejected before this move.
        "_normalize_collapse_key",
        "_retain_ranked_by_unit",
        # core/embedding_roles.py -- read by retrieval.py's vector/hybrid arms.
        "_embed_query",
        # core/_task_flags.py -- read by both metrics.py (the latency recorder)
        # and retrieval.py (search_hybrid's suppression block); a patch through
        # either collaborator reaches that module's own read.
        "_SUPPRESS_SEARCH_METRICS",
    }
)

#: Names defined in a helper module that both the facade and a collaborator
#: read, each through its own import. A patch through ``engrava_core`` reaches
#: the facade's readers and a patch through ``core.lifecycle`` reaches the
#: collaborator's, so neither is rejected (a binding a module reads through
#: its own globals stays patchable there). A patch through the defining helper
#: module reaches no reader at all, and is rejected.
FACADE_AND_COLLABORATOR_READ_NAMES = frozenset(
    {
        # core/_task_flags.py -- run_hygiene (lifecycle.py) sets it; the
        # facade's _maybe_commit reads it.
        "_SUPPRESS_NESTED_AUTO_COMMIT",
        # core/update_sql.py -- read by the facade's update_thought,
        # update_edge and update_action, and by lifecycle.py's restore_thought.
        "_build_update_sql",
    }
)

_ENGRAVA_CORE_MODULE = "engrava.infrastructure.sqlite.engrava_core"
#: The helper modules a ``COLLABORATOR_READ_NAMES`` or
#: ``FACADE_AND_COLLABORATOR_READ_NAMES`` name's code can live in. A patch that
#: targets one of these misses every real (collaborator) reader, exactly as a
#: patch of a ``MOVED_NAMES`` name through ``engrava_core`` misses the
#: collaborator's own read.
_HELPER_MODULES = frozenset(
    {
        "engrava.infrastructure.sqlite.core.fts_query",
        "engrava.infrastructure.sqlite.core.scoring",
        "engrava.infrastructure.sqlite.core.collapse",
        "engrava.infrastructure.sqlite.core.embedding_roles",
        "engrava.infrastructure.sqlite.core._task_flags",
        "engrava.infrastructure.sqlite.core.update_sql",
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

    One rule per name set. A ``MOVED_NAMES`` name: ``engrava_core`` misses it
    (the collaborator no longer reads it through the facade). A
    ``COLLABORATOR_READ_NAMES`` name: ``engrava_core`` misses it (no facade
    method has read one of these since the method that did moved away too --
    only a collaborator module reads it now, through its own import), and so
    does ``helper`` (the helper module merely defines it; the collaborator
    that imports it is the one real reader). A
    ``FACADE_AND_COLLABORATOR_READ_NAMES`` name: ``helper`` misses it (the
    helper merely defines it; the facade and the collaborator each read their
    own import), but ``engrava_core`` and ``core.lifecycle`` do not, since
    each reaches that module's own readers.

    A ``MOVED_NAMES`` name patched through the module that defines it is not
    checked. Such a patch reaches the defining module's own reads, but not a
    module that imported the name. Nine of these names are also read by
    another ``src`` module through its own import: the eight from
    ``schema_constants`` and ``_run_cleanup_step_quietly`` from ``_cleanup``,
    all by ``migrator``, one of them by the CLI too. No test patches one of
    those through its defining module, and this file does not check that case.

    *roles* is a set rather than one role, because the alias-to-module map
    this file builds is file-wide, not per function: the same local alias
    name (``import ... as m``) can be bound to a different module in two
    unrelated functions of the same test file, and both bindings are real.
    Keeping every role a binding could carry -- rather than letting a later
    binding silently overwrite an earlier one for the same alias name --
    means neither function's patch goes unchecked.
    """
    if "engrava_core" in roles and (name in MOVED_NAMES or name in COLLABORATOR_READ_NAMES):
        return True
    return "helper" in roles and (
        name in COLLABORATOR_READ_NAMES or name in FACADE_AND_COLLABORATOR_READ_NAMES
    )


def _moved_name_violations(path: Path) -> list[tuple[int, str]]:
    """Return every ``(lineno, target)`` patch of a name through the wrong module in *path*.

    Four wrong-target checks over three name sets, all literal-target-only
    (see module docstring): a ``MOVED_NAMES`` name patched through
    ``engrava_core`` (misses the collaborator); a ``COLLABORATOR_READ_NAMES``
    name patched through ``engrava_core`` (no facade method reads one of
    these either, now that the method that did moved away); a
    ``COLLABORATOR_READ_NAMES`` name patched through one of the helper
    modules (misses every collaborator reader); and a
    ``FACADE_AND_COLLABORATOR_READ_NAMES`` name patched through one of the
    helper modules (misses the facade's reader and the collaborator's alike).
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
    ``COLLABORATOR_READ_NAMES`` name patched through the helper module that
    merely defines it, instead of ``core.retrieval``, the collaborator that
    actually reads it). Either shape goes red here.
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


def test_collaborator_read_name_patched_through_engrava_core_is_rejected(tmp_path: Path) -> None:
    """A ``COLLABORATOR_READ_NAMES`` name patched through ``engrava_core`` is rejected too.

    Regression for the gap where ``_name_violates`` checked only the
    ``helper`` direction for this set, missing ``engrava_core`` entirely --
    no facade method reads one of these names any longer either, now that
    the method that did moved away with it. Three literal call shapes, over
    two of this set's names: a single dotted string (the most common shape
    elsewhere in this suite); ``patch.object`` on an aliased module
    reference; and ``monkeypatch.setattr`` on an aliased module reference.
    ``_normalize_fts_query`` has one collaborator reader, ``retrieval``;
    ``_SUPPRESS_SEARCH_METRICS`` is one of the two declared exceptions, with
    two readers, and the sharper case, since it sat in ``MOVED_NAMES`` --
    where ``engrava_core`` was already checked -- before this collaborator's
    own extraction moved it into this set.
    """
    source = (
        "from unittest import mock\n"
        "\n"
        "\n"
        "def test_string_target(monkeypatch):\n"
        "    monkeypatch.setattr(\n"
        '        "engrava.infrastructure.sqlite.engrava_core._normalize_fts_query", None\n'
        "    )\n"
        "\n"
        "\n"
        "def test_patch_object_via_alias():\n"
        "    import engrava.infrastructure.sqlite.engrava_core as core_mod\n"
        '    mock.patch.object(core_mod, "_SUPPRESS_SEARCH_METRICS", None)\n'
        "\n"
        "\n"
        "def test_setattr_via_alias(monkeypatch):\n"
        "    import engrava.infrastructure.sqlite.engrava_core as core_mod\n"
        '    monkeypatch.setattr(core_mod, "_normalize_fts_query", None)\n'
    )
    synthetic = tmp_path / "test_synthetic_collaborator_read_through_facade.py"
    synthetic.write_text(source, encoding="utf-8")

    violations = _moved_name_violations(synthetic)

    assert len(violations) == 3, violations
    targets = {target for _, target in violations}
    assert "engrava.infrastructure.sqlite.engrava_core._normalize_fts_query" in targets
    assert any(t.endswith("_SUPPRESS_SEARCH_METRICS") for t in targets)
    assert any(t.endswith("core_mod._normalize_fts_query") for t in targets)


#: The seven names ``core/lifecycle.py`` defines, as ``MOVED_NAMES`` lists them.
_LIFECYCLE_MOVED_NAMES = (
    "_HygieneGcOutcome",
    "_ORPHAN_SWEEP_PAGE_SIZE",
    "_split_expired_by_pinned",
    "_clamp_decay",
    "_hygiene_protected",
    "_ensure_utc",
    "_hygiene_inactive_enough",
)

#: Each ``FACADE_AND_COLLABORATOR_READ_NAMES`` name, with the helper module that defines it.
_SHARED_HELPER_NAMES = (
    ("_SUPPRESS_NESTED_AUTO_COMMIT", "_task_flags"),
    ("_build_update_sql", "update_sql"),
)

_CORE_PREFIX = "engrava.infrastructure.sqlite"


def _planted_violations(tmp_path: Path, source: str) -> list[tuple[int, str]]:
    """Write *source* as a synthetic test module and return what the scanner flags in it."""
    synthetic = tmp_path / "test_synthetic_planted_patch.py"
    synthetic.write_text(source, encoding="utf-8")
    return _moved_name_violations(synthetic)


def test_the_moved_names_list_holds_every_lifecycle_name() -> None:
    """The seven names ``core/lifecycle.py`` defines are in ``MOVED_NAMES``."""
    assert set(_LIFECYCLE_MOVED_NAMES) <= MOVED_NAMES
    assert {name for name, _ in _SHARED_HELPER_NAMES} == FACADE_AND_COLLABORATOR_READ_NAMES


@pytest.mark.parametrize("name", _LIFECYCLE_MOVED_NAMES)
def test_a_lifecycle_name_patched_through_engrava_core_is_rejected(
    tmp_path: Path, name: str
) -> None:
    """A moved lifecycle name patched through ``engrava_core`` misses ``LifecycleService``.

    Two literal shapes per name, as the scanner reads them: a dotted string
    target, and an aliased module reference plus a literal attribute name.
    """
    source = (
        "def test_string_target(monkeypatch):\n"
        f'    monkeypatch.setattr("{_CORE_PREFIX}.engrava_core.{name}", None)\n'
        "\n"
        "\n"
        "def test_alias_target(monkeypatch):\n"
        f"    import {_CORE_PREFIX}.engrava_core as core_mod\n"
        f'    monkeypatch.setattr(core_mod, "{name}", None)\n'
    )

    violations = _planted_violations(tmp_path, source)

    assert [target for _, target in violations] == [
        f"{_CORE_PREFIX}.engrava_core.{name}",
        f"core_mod.{name}",
    ]


@pytest.mark.parametrize("name", _LIFECYCLE_MOVED_NAMES)
def test_a_lifecycle_name_patched_through_lifecycle_is_accepted(tmp_path: Path, name: str) -> None:
    """The patch the moved tests need, through ``core.lifecycle``, is not rejected."""
    source = (
        "def test_string_target(monkeypatch):\n"
        f'    monkeypatch.setattr("{_CORE_PREFIX}.core.lifecycle.{name}", None)\n'
        "\n"
        "\n"
        "def test_alias_target(monkeypatch):\n"
        f"    import {_CORE_PREFIX}.core.lifecycle as lifecycle_mod\n"
        f'    monkeypatch.setattr(lifecycle_mod, "{name}", None)\n'
    )

    assert _planted_violations(tmp_path, source) == []


@pytest.mark.parametrize(("name", "helper"), _SHARED_HELPER_NAMES)
def test_a_shared_helper_name_patched_through_its_helper_is_rejected(
    tmp_path: Path, name: str, helper: str
) -> None:
    """A name the facade and ``LifecycleService`` both read, patched where neither looks.

    The defining helper module is read by neither, so a patch through it
    does nothing either reader sees. Two literal shapes per name: a dotted
    string target, and an aliased module reference plus a literal attribute.
    """
    source = (
        "def test_string_target(monkeypatch):\n"
        f'    monkeypatch.setattr("{_CORE_PREFIX}.core.{helper}.{name}", None)\n'
        "\n"
        "\n"
        "def test_alias_target(monkeypatch):\n"
        f"    import {_CORE_PREFIX}.core.{helper} as helper_mod\n"
        f'    monkeypatch.setattr(helper_mod, "{name}", None)\n'
    )

    violations = _planted_violations(tmp_path, source)

    assert [target for _, target in violations] == [
        f"{_CORE_PREFIX}.core.{helper}.{name}",
        f"helper_mod.{name}",
    ]


@pytest.mark.parametrize(("name", "helper"), _SHARED_HELPER_NAMES)
def test_a_shared_helper_name_patched_through_a_reader_is_accepted(
    tmp_path: Path, name: str, helper: str
) -> None:
    """A patch through ``engrava_core`` or ``core.lifecycle`` reaches that module's own readers."""
    del helper
    source = (
        "def test_facade_string_target(monkeypatch):\n"
        f'    monkeypatch.setattr("{_CORE_PREFIX}.engrava_core.{name}", None)\n'
        "\n"
        "\n"
        "def test_facade_alias_target(monkeypatch):\n"
        f"    import {_CORE_PREFIX}.engrava_core as core_mod\n"
        f'    monkeypatch.setattr(core_mod, "{name}", None)\n'
        "\n"
        "\n"
        "def test_collaborator_string_target(monkeypatch):\n"
        f'    monkeypatch.setattr("{_CORE_PREFIX}.core.lifecycle.{name}", None)\n'
        "\n"
        "\n"
        "def test_collaborator_alias_target(monkeypatch):\n"
        f"    import {_CORE_PREFIX}.core.lifecycle as lifecycle_mod\n"
        f'    monkeypatch.setattr(lifecycle_mod, "{name}", None)\n'
    )

    assert _planted_violations(tmp_path, source) == []
