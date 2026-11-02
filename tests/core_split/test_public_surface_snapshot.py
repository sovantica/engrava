"""Public-surface snapshot gate for ``SqliteEngravaCore``.

The checked-in data file (``data/public_surface_snapshot.json``) was
generated at the base commit, *before* any collaborator extraction moved a
line of code. It records, for every public member of ``SqliteEngravaCore``
(including ``__init__``) plus the private seams other code reaches
(``_probe_fts``, ``_row_to_thought``, ``prepare_thought_for_insert``,
``_configure_vector_backend``): its kind and its ``inspect.signature``. It
also records the sorted module-level names ``engrava_core`` binds itself --
not the module's full ``dir()``, which would also pin every plain import and
force one to be kept at runtime purely to stay in the list after its last
real call site moves out of the file.

This test recomputes the same two structures from the *live* class and module
and compares them to the checked-in file byte-for-byte (after JSON
normalisation). A collaborator extraction that changes a signature, drops a
member, or lets a moved module-level name fall out of the module without a
declared re-export shows up here as a diff -- the file does not regenerate
itself on mismatch, so an intended change is a reviewed, explicit update to
the data file, not a silently passing test.
"""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path

from engrava.infrastructure.sqlite.engrava_core import SqliteEngravaCore

_DATA_PATH = Path(__file__).parent / "data" / "public_surface_snapshot.json"

#: Module-level names a collaborator extraction moved out of ``engrava_core``
#: but which it still re-exports, so an existing import keeps working
#: (``tests/test_metrics.py`` imports ``_LatencyRingBuffer``). ``ast``-reading
#: the live module only sees names it binds itself -- an import is excluded
#: by design (see ``_module_bound_names`` below) -- so a moved name needs an
#: explicit entry here to stay in the snapshot. Each later extraction adds the
#: module-level names it moves.
RE_EXPORTS = frozenset(
    {
        "_LatencyRingBuffer",
        "_SUPPRESS_SEARCH_METRICS",
        "_run_cleanup_step_quietly",
        "_close_quietly",
        "CORE_SCHEMA_HEAD_VERSION",
        "_CORE_SCHEMA_BOOTSTRAP_FLOOR",
        "_FK_RECREATE_TARGET_VERSION",
        "_CORE_TABLE_NAMES",
        "_CANONICAL_TIMESTAMP_COLUMNS",
        "_CANONICAL_WHOLE_SECOND_GLOB",
        "_CANONICAL_FRACTION_GLOB",
        "_ZERO_FRACTION_GLOB",
        "_TIMESTAMP_NORMALISATION_BATCH_SIZE",
        # core/fts_query.py
        "_query_is_expert_syntax",
        "_has_balanced_quoted_phrase",
        "_normalize_fts_query",
        "_normalize_fts_query_bare",
        "_strip_fts_boundary_punctuation",
        "_collapse_fts_wildcards",
        "_sanitize_fts_bare_token",
        "_normalize_fts_token",
        "_fragment_exposes_fts_operator",
        "_format_fts_bare_fragment",
        "_FTS_FIELD_FILTER_RE",
        "_FTS_UNSAFE_CHAR_RE",
        "_FTS_BOOLEAN_OPERATORS",
        # core/scoring.py
        "_sort_scored_descending",
        "_normalize_min_max",
        "_parse_recency_now",
        "_parse_row_timestamp",
        # core/collapse.py
        "_normalize_collapse_key",
        "_retain_ranked_by_unit",
        "_collapse_ranked_by_unit",
        # core/embedding_roles.py
        "_embed_query",
        # core/retrieval.py
        "_query_vector_is_degenerate",
        "_archived_exclusion_sql",
        "_RECENCY_NUDGE_THRESHOLD",
        "_DEFAULT_RECENCY_NOW_HALF_LIFE_SECONDS",
        "_MIN_RECENCY_SCORE",
        "_VEC0_OVERFETCH_CAP",
        "_SQLITE_MAX_VARS",
        # core/lifecycle.py
        "_HygieneGcOutcome",
        "_ORPHAN_SWEEP_PAGE_SIZE",
        "_split_expired_by_pinned",
        "_clamp_decay",
        "_hygiene_protected",
        "_ensure_utc",
        "_hygiene_inactive_enough",
        # core/_task_flags.py
        "_SUPPRESS_NESTED_AUTO_COMMIT",
        # core/update_sql.py
        "_build_update_sql",
    }
)

#: Private seams other code reaches directly, even though they are not part
#: of the public (non-underscore) surface: a downstream package calls ``_probe_fts``;
#: ``_row_to_thought`` and ``prepare_thought_for_insert`` are documented
#: subclass seams; another downstream package calls ``_configure_vector_backend``. A moved
#: private method gets no shim (no facade delegate at all), so these four are
#: pinned here precisely because nothing else would catch their removal.
_PRIVATE_SEAMS = frozenset(
    {
        "_probe_fts",
        "_row_to_thought",
        "prepare_thought_for_insert",
        "_configure_vector_backend",
    }
)


def _member_kind(cls: type, name: str) -> str:
    """Classify how ``cls.name`` is invoked, independent of its signature.

    Distinguishes the handful of shapes the facade actually uses: a plain
    method, an ``async def`` coroutine function, a ``@property``, a
    ``@classmethod``, a ``@staticmethod``, and the one shape none of those
    names describes on its own -- a method decorated
    ``@contextlib.asynccontextmanager``, detected through the wrapped async
    generator function ``functools.wraps`` leaves on ``__wrapped__``.
    """
    raw = inspect.getattr_static(cls, name)
    wrapped = getattr(raw, "__wrapped__", None)
    if isinstance(raw, property):
        kind = "property"
    elif isinstance(raw, staticmethod):
        kind = "staticmethod"
    elif isinstance(raw, classmethod):
        kind = "classmethod"
    elif wrapped is not None and inspect.isasyncgenfunction(wrapped):
        kind = "async context manager"
    elif inspect.iscoroutinefunction(raw):
        kind = "coroutine function"
    elif inspect.isasyncgenfunction(raw):
        kind = "async generator function"
    else:
        kind = "function"
    return kind


def _member_signature(cls: type, name: str) -> str:
    """Return ``str(inspect.signature(...))`` for ``cls.name``, unwrapping descriptors.

    ``inspect.signature`` on a live ``property`` object inspects the property
    itself, not its getter, so the getter is extracted explicitly; a
    ``staticmethod`` needs the same unwrap on Python versions where the
    descriptor itself is not directly callable.
    """
    raw = inspect.getattr_static(cls, name)
    if isinstance(raw, property):
        assert raw.fget is not None
        return str(inspect.signature(raw.fget))
    if isinstance(raw, staticmethod):
        return str(inspect.signature(raw.__func__))
    return str(inspect.signature(getattr(cls, name)))


def _is_type_checking_test(test: ast.expr) -> bool:
    """Return whether an ``if`` test is (or ends in) ``TYPE_CHECKING``."""
    if isinstance(test, ast.Name):
        return test.id == "TYPE_CHECKING"
    return isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"


def _assign_target_names(target: ast.expr) -> set[str]:
    """Return every plain name one assignment target binds.

    Handles tuple/list unpacking (``a, b = ...``) recursively; a starred
    target (``*rest = ...``) still binds a name through its own wrapped
    ``Name`` node.
    """
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, ast.Starred):
        return _assign_target_names(target.value)
    if isinstance(target, (ast.Tuple, ast.List)):
        names: set[str] = set()
        for elt in target.elts:
            names |= _assign_target_names(elt)
        return names
    return set()


def _bound_names_in_body(body: list[ast.stmt]) -> set[str]:
    """Return every name a top-level statement list binds at module scope.

    Descends into ``if``/``try`` blocks -- the two compound statements a
    module uses to guard a definition conditionally -- so a name defined only
    inside one is still counted, except inside an ``if TYPE_CHECKING:`` block,
    which binds nothing at runtime.
    """
    names: set[str] = set()
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                names |= _assign_target_names(target)
        elif isinstance(node, ast.AnnAssign):
            names |= _assign_target_names(node.target)
        elif isinstance(node, ast.If):
            if not _is_type_checking_test(node.test):
                names |= _bound_names_in_body(node.body)
                names |= _bound_names_in_body(node.orelse)
        elif isinstance(node, ast.Try):
            names |= _bound_names_in_body(node.body)
            for handler in node.handlers:
                names |= _bound_names_in_body(handler.body)
            names |= _bound_names_in_body(node.orelse)
            names |= _bound_names_in_body(node.finalbody)
    return names


def _module_bound_names(module_path: Path) -> set[str]:
    """Return every top-level name ``module_path`` binds itself.

    A plain import binds a *local* name too, but it is excluded on purpose:
    the consumers this snapshot protects (sibling repos, this package's own
    tests) only ever import names ``engrava_core`` defines or explicitly
    re-exports, never a name it merely imports from elsewhere for its own use.
    """
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    return _bound_names_in_body(tree.body)


def _render_live_snapshot() -> dict[str, object]:
    """Recompute the snapshot structure from the live class and module.

    Asserts every declared ``RE_EXPORTS`` name is still importable from the
    live module as it builds the module-name set -- a moved name with no
    facade re-export fails here, inside the one test that reads this
    function, rather than silently dropping out of the snapshot.
    """
    names = sorted(
        {name for name in vars(SqliteEngravaCore) if not name.startswith("_")}
        | {"__init__"}
        | _PRIVATE_SEAMS
    )
    members = {
        name: {
            "kind": _member_kind(SqliteEngravaCore, name),
            "signature": _member_signature(SqliteEngravaCore, name),
        }
        for name in names
    }

    import engrava.infrastructure.sqlite.engrava_core as core_module

    source_path = inspect.getsourcefile(core_module)
    assert source_path is not None, "engrava_core has no resolvable source file"
    missing_re_exports = [name for name in RE_EXPORTS if not hasattr(core_module, name)]
    assert not missing_re_exports, (
        f"declared re-export(s) not importable from engrava_core: {missing_re_exports}"
    )
    module_names = sorted(_module_bound_names(Path(source_path)) | RE_EXPORTS)
    return {"members": members, "module_names": module_names}


def test_public_surface_matches_the_base_snapshot() -> None:
    """The live surface is byte-identical to the snapshot taken at the base.

    A mutation that adds a defaulted keyword argument to a public method (for
    example ``recall``) changes that member's recorded signature string,
    which fails this exact comparison.
    """
    checked_in = json.loads(_DATA_PATH.read_text(encoding="utf-8"))
    live = _render_live_snapshot()
    assert live == checked_in, (
        "the public surface of SqliteEngravaCore (or the set of names importable "
        "from engrava_core) changed; if this is intentional, review the diff and "
        "regenerate tests/core_split/data/public_surface_snapshot.json"
    )
