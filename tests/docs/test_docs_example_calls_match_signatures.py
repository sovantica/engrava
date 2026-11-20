"""The calls in the behaviour and compile-only Python blocks bind to the shipped signatures.

The 83 behaviour-asserted and compile-only blocks of ``tests/docs/test_docs_examples_coverage.py``
are never run as written. This module checks the calls they make, by rule and without a
per-block judgement:

* calls on the receiver name ``store`` are checked against ``SqliteEngravaCore``;
* calls on a name the block binds as ``<name> = ReadOnlyEngrava(...)`` are checked against
  ``ReadOnlyEngrava``;
* calls on a name imported from ``engrava``, or on an attribute chain rooted in one
  (``engrava.config.load_config`` after ``import engrava.config``), are checked against the
  imported object.

Every other call with an attribute receiver (``executor.execute``,
``dreaming.run_consolidation``, ``store.journal.get_entries``) is not checked; the report lists
them, block by block.

Each selected call is bound with ``inspect.Signature.bind``, with a placeholder per argument. A
leading placeholder for ``self`` is added only when the receiver is a mapped instance and the
attribute, read with ``inspect.getattr_static``, is a plain function; a call through a class
name is bound exactly as written. A missing required argument, an unknown keyword, too many
positionals, a method that does not exist, and a signature that cannot be inspected (unless the
target is listed with a reason) each fail. A call with a starred or ``**`` argument is counted
as skipped.

A registry pins, per block, the sorted labels of the calls the rule selects, and its total, so a
change in what is selected fails.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import types
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest

from engrava import ReadOnlyEngrava, SqliteEngravaCore
from tests.docs._docs_pages import REPO_ROOT, copy_pages, edit_page, fenced_blocks
from tests.docs._docs_sandbox import docs_test_environment
from tests.docs._docs_synthetic import (
    assert_autouse_guard_is_active,
    assert_guard_refuses_all_three_calls,
)
from tests.docs.test_docs_examples_coverage import BEHAVIOUR_BLOCKS, COMPILE_ONLY

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

    from tests.docs._md_blocks import CodeBlock
    from tests.docs._network_guard import RecordingTransport

_PLACEHOLDER = object()

#: Calls whose target has no inspectable signature, with the reason. None at the tip.
NOT_INSPECTABLE: dict[str, str] = {}

EXPECTED_BLOCKS = 83


@dataclass(frozen=True)
class SelectedCall:
    """One call the rule selects.

    Attributes:
        label: The receiver name and attribute as written, e.g. ``store.get_thought``.
        receiver: The name the call is made on.
        attribute: The attribute called, or ``None`` for a call of the imported name itself.
        kind: ``store``, ``read-only`` or ``import``.
        node: The call.

    """

    label: str
    receiver: str
    attribute: str | None
    kind: str
    node: ast.Call

    @property
    def skipped(self) -> bool:
        """Whether the call has a starred or ``**`` argument, which cannot be bound."""
        return any(isinstance(arg, ast.Starred) for arg in self.node.args) or any(
            keyword.arg is None for keyword in self.node.keywords
        )


@dataclass(frozen=True)
class Selection:
    """What the rule makes of one block."""

    selected: tuple[SelectedCall, ...]
    unselected: tuple[str, ...]
    imported: dict[str, object]


def parse_block(body: str, where: str) -> ast.Module:
    """Parse a block, top-level ``await`` allowed.

    Raises:
        AssertionError: Naming the block, when it does not parse.

    """
    try:
        tree = compile(
            body, where, "exec", flags=ast.PyCF_ONLY_AST | ast.PyCF_ALLOW_TOP_LEVEL_AWAIT
        )
    except SyntaxError as exc:
        message = f"{where}: the block does not parse: {exc}"
        raise AssertionError(message) from None
    assert isinstance(tree, ast.Module)
    return tree


def _imports(tree: ast.Module, where: str) -> dict[str, object]:
    """Resolve every name the block imports from ``engrava``."""
    found: dict[str, object] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.ImportFrom)
            and node.module
            and node.module.split(".")[0] == "engrava"
        ):
            module = importlib.import_module(node.module)
            for alias in node.names:
                assert hasattr(module, alias.name), f"{where}: {node.module} has no {alias.name}"
                found[alias.asname or alias.name] = getattr(module, alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "engrava":
                    module = importlib.import_module(alias.name)
                    found[alias.asname or alias.name.split(".")[0]] = (
                        module if alias.asname else importlib.import_module("engrava")
                    )
    return found


def _read_only_names(tree: ast.Module) -> set[str]:
    """Names the block binds as ``<name> = ReadOnlyEngrava(...)``."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "ReadOnlyEngrava"
        ):
            names.add(node.targets[0].id)
    return names


def _chain(node: ast.Attribute) -> list[str] | None:
    """Return ``['a', 'b', 'c']`` for ``a.b.c`` when the chain is rooted in a plain name."""
    names = [node.attr]
    value: ast.expr = node.value
    while isinstance(value, ast.Attribute):
        names.append(value.attr)
        value = value.value
    if not isinstance(value, ast.Name):
        return None
    return [value.id, *reversed(names)]


def select_calls(body: str, where: str) -> Selection:
    """Apply the rule to one block."""
    tree = parse_block(body, where)
    imported = _imports(tree, where)
    read_only = _read_only_names(tree)
    selected: list[SelectedCall] = []
    unselected: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            receiver, attribute = func.value.id, func.attr
            if receiver == "store":
                kind = "store"
            elif receiver in read_only:
                kind = "read-only"
            elif receiver in imported:
                kind = "import"
            else:
                unselected.append(ast.unparse(func))
                continue
            selected.append(
                SelectedCall(f"{receiver}.{attribute}", receiver, attribute, kind, node)
            )
        elif isinstance(func, ast.Attribute):
            chain = _chain(func)
            if chain is not None and chain[0] in imported:
                label = ".".join(chain)
                selected.append(SelectedCall(label, chain[0], ".".join(chain[1:]), "import", node))
            else:
                unselected.append(ast.unparse(func))
        elif isinstance(func, ast.Name) and func.id in imported:
            selected.append(SelectedCall(func.id, func.id, None, "import", node))
    return Selection(tuple(selected), tuple(sorted(unselected)), imported)


_INSTANCE_CLASSES = {"store": SqliteEngravaCore, "read-only": ReadOnlyEngrava}


def _target(call: SelectedCall, imported: dict[str, object]) -> tuple[object, bool]:
    """Return the object a call reaches, and whether ``self`` is passed implicitly.

    Raises:
        AssertionError: When the method or attribute does not exist, or is not callable.

    """
    if call.kind in _INSTANCE_CLASSES:
        cls = _INSTANCE_CLASSES[call.kind]
        assert call.attribute is not None
        static = inspect.getattr_static(cls, call.attribute, _PLACEHOLDER)
        assert static is not _PLACEHOLDER, f"{call.label}: {cls.__name__} has no {call.attribute}"
        if isinstance(static, types.FunctionType):
            return static, True
        assert callable(static) or isinstance(static, (classmethod, staticmethod)), (
            f"{call.label}: {cls.__name__}.{call.attribute} is not callable"
        )
        return getattr(cls, call.attribute), False
    base = imported[call.receiver]
    if call.attribute is None:
        return base, False
    target: object = base
    walked = call.receiver
    for part in call.attribute.split("."):
        assert hasattr(target, part), f"{call.label}: {walked} has no {part}"
        target = getattr(target, part)
        walked = f"{walked}.{part}"
    return target, False


def bind_call(call: SelectedCall, imported: dict[str, object], where: str) -> None:
    """Bind the call to the target's signature.

    Raises:
        AssertionError: Naming the block, the line and the call.

    """
    if call.skipped:
        return
    try:
        target, with_self = _target(call, imported)
    except AssertionError as exc:
        message = f"{where}:{call.node.lineno}: {exc}"
        raise AssertionError(message) from None
    try:
        signature = inspect.signature(target)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        assert call.label in NOT_INSPECTABLE, (
            f"{where}:{call.node.lineno}: the signature of {call.label} cannot be inspected"
        )
        return
    positional = [_PLACEHOLDER] * len(call.node.args)
    keywords = {keyword.arg: _PLACEHOLDER for keyword in call.node.keywords if keyword.arg}
    if with_self:
        positional.insert(0, _PLACEHOLDER)
    try:
        signature.bind(*positional, **keywords)
    except TypeError as exc:
        message = f"{where}:{call.node.lineno}: {call.label}(...) does not match {signature}: {exc}"
        raise AssertionError(message) from None


# ---------------------------------------------------------------------------
# The registry: the sorted labels the rule selects in each block
# ---------------------------------------------------------------------------

#: Page, anchor (a substring of exactly one block of that page) and the sorted labels of the
#: calls the rule selects in it. The rows are the rows of ``BEHAVIOUR_BLOCKS`` and
#: ``COMPILE_ONLY``.
SELECTION: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "docs/api-reference.md",
        "Short summary (1-200 chars)",
        (
            "ThoughtRecord",
            "store.create_thought",
        ),
    ),  # docs/api-reference.md:206
    (
        "docs/api-reference.md",
        "a lossless round-trip",
        (
            "store.restore_thought",
            "store.update_thought",
        ),
    ),  # docs/api-reference.md:224
    (
        "docs/api-reference.md",
        'retrieval_query="remote work trade-offs"',
        (
            "ProvenanceContext",
            "store.create_thought",
        ),
    ),  # docs/api-reference.md:341
    (
        "docs/api-reference.md",
        "provenance_filter=MetadataFilter",
        (
            "FieldPredicate",
            "MetadataFilter",
            "store.list_thoughts",
        ),
    ),  # docs/api-reference.md:370
    (
        "docs/api-reference.md",
        "keep up to 2 rows per turn instead of 1",
        (
            "FieldPredicate",
            "MetadataFilter",
            "VisibilityQueryFilter",
            "store.recall",
        ),
    ),  # docs/api-reference.md:617
    (
        "docs/api-reference.md",
        "advance the STORED action through its lifecycle",
        (
            "ActionRecord",
            "store.create_action",
            "store.get_actions",
            "store.update_action",
            "store.update_action",
            "store.update_action",
        ),
    ),  # docs/api-reference.md:1022
    (
        "docs/api-reference.md",
        'search_hybrid("query text"',
        (
            "store.get_thoughts",
            "store.search_hybrid",
        ),
    ),  # docs/api-reference.md:1100
    (
        "docs/api-reference.md",
        'metadata = percept(source_id="user-1"',
        ("percept",),
    ),  # docs/api-reference.md:1143
    (
        "docs/api-reference.md",
        "store.execute_mindql",
        (
            "parse",
            "store.execute_mindql",
        ),
    ),  # docs/api-reference.md:1327
    (
        "docs/api-reference.md",
        "an aiosqlite.Connection, not a store",
        (
            "MindQLExecutor",
            "parse",
        ),
    ),  # docs/api-reference.md:1390
    (
        "docs/api-reference.md",
        "query.command)     # MindQLCommand.FIND",
        ("parse",),
    ),  # docs/api-reference.md:1414
    (
        "docs/api-reference.md",
        "class EmbeddingProviderProtocol(Protocol)",
        (),
    ),  # docs/api-reference.md:1298
    (
        "docs/api-reference.md",
        "class DerivedRecordProducerProtocol(Protocol)",
        (),
    ),  # docs/api-reference.md:1277
    ("docs/api-reference.md", "async def search_hybrid(", ()),  # docs/api-reference.md:540
    (
        "docs/audit-trail.md",
        "Tampering or corruption detected at sequence",
        ("store.verify_journal",),
    ),  # docs/audit-trail.md:292
    (
        "docs/audit-trail.md",
        "assert [e.mutation_type for e in entries]",
        (
            "EngravaConfig",
            "JournalConfig",
            "ThoughtRecord",
            "open_store",
            "store.create_thought",
            "store.update_thought",
        ),
    ),  # docs/audit-trail.md:395
    (
        "docs/data-lifecycle.md",
        "excludes expired",
        (
            "store.count_thoughts",
            "store.count_thoughts",
        ),
    ),  # docs/data-lifecycle.md:115
    (
        "docs/data-lifecycle.md",
        "result.strategy_applied",
        ("store.cleanup_expired",),
    ),  # docs/data-lifecycle.md:160
    (
        "docs/dreaming.md",
        "promote_threshold=0.55",
        (
            "DreamingConfig",
            "DreamingExtension",
            "DreamingGates",
        ),
    ),  # docs/dreaming.md:166
    (
        "docs/dreaming.md",
        "store.consolidate(current_cycle=1)",
        (
            "SqliteEngravaCore.from_config",
            "store.consolidate",
        ),
    ),  # docs/dreaming.md:215
    (
        "docs/dreaming.md",
        "store.attach_dreaming_extension(ext)",
        (
            "store.attach_dreaming_extension",
            "store.consolidate",
        ),
    ),  # docs/dreaming.md:192
    (
        "docs/extension-hooks.md",
        "class RecencyBoostHooks",
        (
            "SqliteEngravaCore",
            "store.ensure_schema",
        ),
    ),  # docs/extension-hooks.md:418
    ("docs/extensions.md", "def mindql_extension_registry", ()),  # docs/extensions.md:13
    (
        "docs/extensions.md",
        "STATS_COMMAND = MindQLExtension",
        ("MindQLExtension",),
    ),  # docs/extensions.md:107
    (
        "docs/extensions.md",
        "candidates_limit=100",
        (
            "DreamingConfig",
            "DreamingExtension",
            "DreamingGates",
        ),
    ),  # docs/extensions.md:143
    (
        "docs/extensions.md",
        "class ImportanceSignal:",
        (
            "DreamingConfig",
            "DreamingExtension",
        ),
    ),  # docs/extensions.md:177
    ("docs/guides/embeddings.md", "query_prefix=", ()),  # docs/guides/embeddings.md:497
    (
        "docs/guides/migrating-from-other-memory.md",
        "async def bulk_import_and_derive",
        (
            "store.count_thoughts",
            "store.create_thought",
            "store.derive_existing",
            "store.suspend_auto_commit",
        ),
    ),  # docs/guides/migrating-from-other-memory.md:189
    (
        "docs/memory-hygiene.md",
        "never auto-archived or auto-GC'd",
        ("ThoughtRecord",),
    ),  # docs/memory-hygiene.md:142
    (
        "docs/memory-hygiene.md",
        "preview.would_evict",
        (
            "store.run_hygiene",
            "store.run_hygiene",
        ),
    ),  # docs/memory-hygiene.md:305
    (
        "docs/mindql.md",
        'select_params=("P1",)',
        (
            "MindQLExecutor",
            "MindQLQuery",
        ),
    ),  # docs/mindql.md:223
    ("docs/mindql.md", "EXPLAIN FIND thoughts", ()),  # docs/mindql.md:267
    ("docs/mindql.md", "MindQLParseError as exc", ("parse",)),  # docs/mindql.md:461
    (
        "docs/observability.md",
        "print(metrics.thoughts.total)",
        (
            "open_store",
            "store.metrics",
        ),
    ),  # docs/observability.md:26
    (
        "docs/quickstart.md",
        'percept(source_id="user-42"',
        (
            "percept",
            "utterance",
        ),
    ),  # docs/quickstart.md:97
    ("docs/search.md", "priority_weight=0.05", ("store.search_hybrid",)),  # docs/search.md:452
    (
        "docs/search.md",
        "deployment runbook",
        (
            "FieldPredicate",
            "FieldPredicate",
            "MetadataFilter",
            "VisibilityQueryFilter",
            "store.recall",
            "store.search_hybrid",
        ),
    ),  # docs/search.md:475
    (
        "docs/search.md",
        "Composite unit key",
        (
            "store.recall",
            "store.search_hybrid",
        ),
    ),  # docs/search.md:689
    (
        "docs/search.md",
        "Keep up to 2 rows of each unit",
        ("store.search_hybrid",),
    ),  # docs/search.md:743
    (
        "docs/troubleshooting.md",
        'ThoughtType("BELIEF")',
        ("ThoughtType",),
    ),  # docs/troubleshooting.md:52
    (
        "docs/troubleshooting.md",
        "one endpoint is missing",
        ("store.create_edge",),
    ),  # docs/troubleshooting.md:318
    (
        "docs/api-reference.md",
        "from_thought_id=src_id",
        (
            "EdgeRecord",
            "store.create_edge",
        ),
    ),  # docs/api-reference.md:423
    (
        "docs/api-reference.md",
        "consolidated_member_ids(reflection_id)",
        (
            "store.consolidated_member_ids",
            "store.consolidated_source_statuses",
            "store.get_thought",
            "store.reflections_consolidated_from",
            "store.thought_exists_by_source",
        ),
    ),  # docs/api-reference.md:451
    (
        "docs/api-reference.md",
        "for record in many_records",
        (
            "store.create_thought",
            "store.suspend_auto_commit",
        ),
    ),  # docs/api-reference.md:656
    (
        "docs/api-reference.md",
        "Raises ReadOnlyViolationError",
        (
            "ReadOnlyEngrava",
            "ro.create_thought",
            "ro.get_thought",
        ),
    ),  # docs/api-reference.md:712
    (
        "docs/api-reference.md",
        '"turn_index": 5',
        ("store.create_thought",),
    ),  # docs/api-reference.md:831
    ("docs/upgrade.md", "def dimension(self) -> int:", ()),  # docs/upgrade.md:3498
    (
        "docs/error-handling.md",
        "async def create_with_partial_state",
        (
            "store.create_thought",
            "store.get_thought",
        ),
    ),  # docs/error-handling.md:445
    (
        "docs/error-handling.md",
        "async def repair_embedding",
        (
            "ThoughtNotFoundError",
            "store.get_thought",
            "store.store_embedding",
        ),
    ),  # docs/error-handling.md:465
    (
        "docs/error-handling.md",
        "async def store_atomically",
        (
            "store.create_edge",
            "store.create_thought",
            "store.create_thought",
            "store.suspend_auto_commit",
        ),
    ),  # docs/error-handling.md:600
    (
        "docs/extension-hooks.md",
        "-> Sequence[DerivedRecord]: ...",
        (),
    ),  # docs/extension-hooks.md:62
    (
        "docs/extension-hooks.md",
        "store.derive_existing(thought_id)",
        ("store.derive_existing",),
    ),  # docs/extension-hooks.md:251
    ("docs/audit-trail.md", 'target_id="thought-001"', ()),  # docs/audit-trail.md:235
    (
        "docs/concurrency.md",
        "async with edit_lock:",
        (
            "store.get_thought",
            "store.update_thought",
        ),
    ),  # docs/concurrency.md:420
    (
        "docs/concurrency.md",
        "write_lock_acquire_timeout_seconds=900",
        (),
    ),  # docs/concurrency.md:394
    (
        "docs/extension-hooks.md",
        "RECENT_COMMAND = MindQLExtension",
        ("MindQLExtension",),
    ),  # docs/extension-hooks.md:469
    (
        "docs/extension-hooks.md",
        'extensions={"RECENT": RECENT_COMMAND}',
        (
            "MindQLExecutor",
            "parse",
        ),
    ),  # docs/extension-hooks.md:501
    (
        "docs/extension-hooks.md",
        "def test_my_hooks_satisfy_protocol",
        (),
    ),  # docs/extension-hooks.md:519
    (
        "docs/extensions.md",
        'executor = MindQLExecutor(conn, extensions={"STATS": STATS_COMMAND})',
        (
            "MindQLExecutor",
            "parse",
        ),
    ),  # docs/extensions.md:132
    (
        "docs/extensions.md",
        "are now applied",
        (
            "SqliteEngravaCore",
            "store.close",
            "store.ensure_schema",
        ),
    ),  # docs/extensions.md:285
    (
        "docs/guides/agent-memory.md",
        "async def retrieve_context",
        (
            "store.get_thought",
            "store.search_hybrid",
        ),
    ),  # docs/guides/agent-memory.md:111
    (
        "docs/guides/agent-memory.md",
        "reply = await my_llm(prompt)",
        (),
    ),  # docs/guides/agent-memory.md:138
    (
        "docs/guides/agent-memory.md",
        'intent="answered user"',
        (
            "ActionRecord",
            "store.create_action",
        ),
    ),  # docs/guides/agent-memory.md:178
    (
        "docs/guides/agent-memory.md",
        "async def store_utterance",
        (
            "store.create_thought",
            "utterance",
        ),
    ),  # docs/guides/agent-memory.md:149
    ("docs/guides/agent-memory.md", "cycle += 1", ()),  # docs/guides/agent-memory.md:202
    (
        "docs/guides/agent-memory.md",
        "inside the loop, after advancing the cycle:",
        (
            "DreamingConfig",
            "DreamingExtension",
        ),
    ),  # docs/guides/agent-memory.md:220
    (
        "docs/guides/embeddings.md",
        "result = await store.backfill_embeddings(",
        ("store.backfill_embeddings",),
    ),  # docs/guides/embeddings.md:175
    (
        "docs/guides/embeddings.md",
        "the query text is embedded for you",
        (
            "store.search_hybrid",
            "store.search_hybrid",
        ),
    ),  # docs/guides/embeddings.md:455
    (
        "docs/guides/embeddings.md",
        "required - no auto-embed here",
        ("store.search_similar",),
    ),  # docs/guides/embeddings.md:477
    (
        "docs/known-limitations.md",
        "result.backends_used  # preferred",
        (),
    ),  # docs/known-limitations.md:474
    ("docs/observability.md", "engrava_search_p99_ms", ()),  # docs/observability.md:150
    (
        "docs/performance.md",
        "async def bulk_load",
        (
            "store.count_thoughts",
            "store.create_thought",
            "store.suspend_auto_commit",
        ),
    ),  # docs/performance.md:339
    (
        "docs/quickstart.md",
        "WAL mode enables concurrent reads",
        (
            "EdgeRecord",
            "store.create_edge",
            "store.create_thought",
        ),
    ),  # docs/quickstart.md:228
    (
        "docs/quickstart.md",
        "Store an embedding for an existing thought",
        (
            "SentenceTransformerProvider",
            "store.get_thought",
            "store.search_similar",
            "store.store_embedding",
        ),
    ),  # docs/quickstart.md:275
    (
        "docs/recipes/index.md",
        "expire this thought one hour from now",
        (
            "store.cleanup_expired",
            "store.create_thought",
        ),
    ),  # docs/recipes/index.md:97
    (
        "docs/recipes/index.md",
        "confirmation_count incremented, no new row",
        (
            "store.create_thought",
            "store.create_thought",
        ),
    ),  # docs/recipes/index.md:117
    (
        "docs/recipes/index.md",
        "consolidation: promoted {result.promoted_count}",
        (
            "DreamingConfig",
            "DreamingExtension",
        ),
    ),  # docs/recipes/index.md:131
    ("docs/recipes/index.md", "target_id=some_thought_id", ()),  # docs/recipes/index.md:150
    (
        "docs/recipes/index.md",
        "source_thought_id=prompting_thought_id",
        (
            "ActionRecord",
            "store.create_action",
            "store.get_actions",
            "store.update_action",
            "store.update_action",
        ),
    ),  # docs/recipes/index.md:162
    ("docs/search.md", "include_reflections=False", ("store.search_hybrid",)),  # docs/search.md:852
    (
        "docs/search.md",
        "reflections rank near the top for broad queries",
        (
            "store.search_hybrid",
            "store.search_hybrid",
        ),
    ),  # docs/search.md:867
    ("docs/search.md", "reflections_evicted", ("store.search_hybrid",)),  # docs/search.md:908
    (
        "docs/search.md",
        "search_reflections_only",
        (
            "store.get_thought",
            "store.search_reflections_only",
        ),
    ),  # docs/search.md:925
)

#: Bindable calls over the 83 blocks at the tip.
EXPECTED_CALLS = 150


def python_block(root: Path, rel: str, anchor: str) -> CodeBlock:
    """Return the one ``python`` block of ``rel`` under ``root`` whose text holds ``anchor``."""
    matches = [b for b in fenced_blocks(root, "python") if b.rel == rel and anchor in b.body]
    assert len(matches) == 1, f"anchor {anchor!r} matched {len(matches)} python blocks in {rel}"
    return matches[0]


def labels_of(block: CodeBlock) -> tuple[str, ...]:
    """The sorted labels of the calls the rule selects in a block."""
    return tuple(sorted(call.label for call in select_calls(block.body, block.location).selected))


def check_block(block: CodeBlock, expected: Sequence[str]) -> int:
    """Check one block against its pinned labels, then bind every selected call.

    Returns:
        How many calls were bound.

    Raises:
        AssertionError: Naming the block (and the line, for a call).

    """
    selection = select_calls(block.body, block.location)
    found = sorted(call.label for call in selection.selected)
    assert found == sorted(expected), (
        f"{block.location}: the rule selects {found}, the registry pins {sorted(expected)}"
    )
    bound = 0
    for call in selection.selected:
        bind_call(call, selection.imported, block.location)
        bound += not call.skipped
    return bound


@pytest.fixture(autouse=True)
def hermetic(tmp_path: Path) -> Iterator[RecordingTransport]:
    """Run every test of this module under the network guard, with a clean environment."""
    with docs_test_environment(tmp_path) as transport:
        yield transport


def test_the_in_process_guard_refuses_all_three_socket_calls(
    hermetic: RecordingTransport,
) -> None:
    """Control: under this module's autouse guard, no socket entry point reaches an address."""
    assert_guard_refuses_all_three_calls(hermetic)


def test_the_autouse_fixture_alone_guards_the_process() -> None:
    """Control: no fixture is requested here, so the guard comes from ``autouse`` alone."""
    assert_autouse_guard_is_active()


def test_the_registry_is_the_83_behaviour_and_compile_only_blocks() -> None:
    """Every row of the two existing registries is pinned here, and no other block."""
    existing = {(row[0], row[1]) for row in (*BEHAVIOUR_BLOCKS, *COMPILE_ONLY)}
    pinned = {(rel, anchor) for rel, anchor, _labels in SELECTION}
    assert len(SELECTION) == EXPECTED_BLOCKS == len(existing)
    assert pinned == existing


def test_the_selection_recomputed_from_the_rule_equals_the_registry() -> None:
    """Every block parses, selects the pinned labels, and every selected call binds."""
    bound = 0
    for rel, anchor, labels in SELECTION:
        bound += check_block(python_block(REPO_ROOT, rel, anchor), labels)
    assert bound == EXPECTED_CALLS, f"{bound} calls were bound, the registry pins {EXPECTED_CALLS}"
    assert sum(len(labels) for _rel, _anchor, labels in SELECTION) == EXPECTED_CALLS


# ---------------------------------------------------------------------------
# Controls
# ---------------------------------------------------------------------------


def _synthetic(body: str) -> tuple[Selection, str]:
    return select_calls(body, "synthetic.md:1"), "synthetic.md:1"


@pytest.mark.parametrize(
    ("body", "fragment"),
    [
        pytest.param('await store.get_thougt("id")\n', "has no get_thougt", id="misspelled-method"),
        pytest.param(
            "from engrava import EdgeRecord\nEdgeRecord(edge_id='e')\n",
            "does not match",
            id="missing-required-argument",
        ),
        pytest.param(
            "from engrava import SqliteEngravaCore\nSqliteEngravaCore.get_thought('id')\n",
            "does not match",
            id="through-the-class-name",
        ),
        pytest.param('await store.get_thought("id", extra=True)\n', "does not match", id="keyword"),
        pytest.param('await store.get_thought("id", "extra")\n', "does not match", id="positional"),
    ],
)
def test_a_wrong_call_is_caught(body: str, fragment: str) -> None:
    """Control: each of the five wrong calls fails, naming the block and the line."""
    selection, where = _synthetic(body)
    [call] = selection.selected
    with pytest.raises(AssertionError, match=fragment) as caught:
        bind_call(call, selection.imported, where)
    assert str(caught.value).startswith(f"{where}:")


def test_the_right_calls_bind() -> None:
    """Control: the same calls, written correctly, bind (the controls are not failing on shape)."""
    body = (
        "from engrava import SqliteEngravaCore\n"
        'await store.get_thought("id")\n'
        'await SqliteEngravaCore.from_config("engrava.yaml")\n'
    )
    selection, where = _synthetic(body)
    for call in selection.selected:
        bind_call(call, selection.imported, where)
    assert [call.label for call in selection.selected] == [
        "store.get_thought",
        "SqliteEngravaCore.from_config",
    ]


def test_an_unpackable_call_is_skipped_not_checked() -> None:
    """A call with a starred or ``**`` argument is counted as skipped."""
    selection, where = _synthetic("await store.get_thought(*args, **kwargs)\n")
    [call] = selection.selected
    assert call.skipped
    bind_call(call, selection.imported, where)


def test_the_read_only_view_is_a_receiver_of_its_own_class(tmp_path: Path) -> None:
    """Control: ``ro.get_thought("abc")`` losing its argument fails at the binding assertion.

    The label stays, so the pinned labels still match.
    """
    rel = "docs/api-reference.md"
    anchor = "Raises ReadOnlyViolationError"
    root = copy_pages(tmp_path / "pages", (rel,))
    edit_page(root, rel, 'await ro.get_thought("abc")', "await ro.get_thought()")
    block = python_block(root, rel, anchor)
    labels = next(labels for r, a, labels in SELECTION if (r, a) == (rel, anchor))
    assert labels_of(block) == labels
    with pytest.raises(AssertionError, match=r"ro\.get_thought\(\.\.\.\) does not match"):
        check_block(block, labels)


def test_a_block_with_one_selected_call_removed_fails_the_pinned_labels(tmp_path: Path) -> None:
    """Control: a copy of a block without one selected call selects fewer labels than pinned."""
    rel = "docs/api-reference.md"
    anchor = "Raises ReadOnlyViolationError"
    root = copy_pages(tmp_path / "pages", (rel,))
    edit_page(
        root, rel, "await ro.create_thought(...)           # Raises ReadOnlyViolationError\n", ""
    )
    block = python_block(root, rel, "ro = ReadOnlyEngrava(store)")
    labels = next(labels for r, a, labels in SELECTION if (r, a) == (rel, anchor))
    with pytest.raises(AssertionError, match="the registry pins"):
        check_block(block, labels)


def test_a_qualified_call_rooted_in_an_imported_module_is_selected_and_bound() -> None:
    """Control: ``import engrava.config`` then ``engrava.config.load_config(...)`` is checked.

    The selector follows the whole attribute chain from the imported root. A missing required
    argument fails the binding, a correct call binds, a misspelled member is named, and a chain
    rooted in a name that is not imported stays unselected.
    """
    good = "import engrava.config\nengrava.config.load_config('engrava.yaml')\n"
    selection, where = _synthetic(good)
    assert [c.label for c in selection.selected] == ["engrava.config.load_config"], (
        "the qualified call was not selected"
    )
    [call] = selection.selected
    bind_call(call, selection.imported, where)

    selection, where = _synthetic("import engrava.config\nengrava.config.load_config()\n")
    [call] = selection.selected
    with pytest.raises(AssertionError, match=r"load_config\(\.\.\.\) does not match"):
        bind_call(call, selection.imported, where)

    selection, where = _synthetic("import engrava.config\nengrava.config.load_confg('x')\n")
    [call] = selection.selected
    with pytest.raises(AssertionError, match=r"engrava\.config has no load_confg"):
        bind_call(call, selection.imported, where)

    selection, where = _synthetic("import engrava.config as cfg\ncfg.load_config('x')\n")
    [call] = selection.selected
    assert call.label == "cfg.load_config"
    bind_call(call, selection.imported, where)

    selection, _ = _synthetic("other.config.load_config('x')\n")
    assert selection.selected == ()
    assert selection.unselected == ("other.config.load_config",)
