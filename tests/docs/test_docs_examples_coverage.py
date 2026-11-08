"""Layer 5 of the documentation-example tests — the no-silent-gap census.

The compile layer (Layer 2) proves every fenced ``python`` block is valid
Python and names no phantom API, but compilation is a *floor*, not proof that
an example works. This module raises that floor to a hard guarantee: **every**
documentation block must be accounted for as exactly one of

* **(E) executed**: a self-contained script, a composable page-run or a fragment
  that assumes a plain store, run against the installed package by
  ``test_docs_examples_execute.py`` (its allowlists ``EXECUTABLE_BLOCKS`` /
  ``SYNC_EXECUTABLE_BLOCKS`` / ``CONCATENATED_PAGES`` / ``FIXTURE_EXECUTED_BLOCKS``
  are the source of truth here), or a block promoted to its own row in
  ``_promoted_rows.py`` and run in a subprocess by
  ``test_docs_examples_promoted.py``: that row binds the block by content digest,
  invokes what the block defines and asserts what its text claims (or is labelled
  construction-only);
* **(B) behaviour-asserted** — a fragment (it assumes an existing
  ``store``/``conn``) whose behavioural claim is MIRRORED and asserted by a
  Layer-3 test in ``test_docs_examples_behavior.py``, or a block that states an
  interface, which ``test_docs_examples_conformance.py`` compares with the shipped
  one by member name, kind and signature; it is listed in ``BEHAVIOUR_BLOCKS``
  below; or
* **(C) compile-only** — a block that is not executed or behaviour-asserted, for
  reasons that differ in kind. Some genuinely cannot run standalone (a partial
  ``...`` snippet missing imports a sibling block on the same page supplies, a
  fragment needing a live external provider / network / on-disk artifact, an
  intentionally-invalid anti-pattern, or a duplicate whose behaviour is
  asserted elsewhere). Others could run cleanly on their own — a self-contained
  class or ``Protocol`` definition compiles and executes without error, it
  simply is never invoked within its own block — but running a definition
  nobody calls would assert nothing beyond compile, so it stays compile-only by
  choice, not by necessity. Not every ``CompileOnlyReason`` member even makes
  the "genuinely cannot run" claim: see its docstring in ``_md_blocks.py`` for
  the ones that do not. Each such block is registered in ``COMPILE_ONLY``
  **with an explicit reason**, so the compile-only status is a deliberate,
  auditable decision — never a silent gap.

The exhaustiveness test then asserts that the three registries partition the
discovered blocks: every block is classified, and no block is classified twice.
A future example that is added to the docs but is neither executed,
behaviour-asserted, nor registered as compile-only fails this suite — which is
the whole point: **no example may be silently un-covered beyond compile.**

Each registry entry binds a block by ``(markdown_path, anchor_substring)`` — the
same robust, line-number-independent anchoring the execute layer uses. An anchor
must appear in exactly one block *within its file*; the tests below enforce that,
so a moved/edited block surfaces as a loud failure (and a reminder to re-verify
the example) rather than drifting out of coverage.

The anchor binds a location, not content, so ``BEHAVIOUR_BLOCKS`` and ``COMPILE_ONLY``
rows also carry the digest of the block's text (``block_digest``): a block rewritten in
place, anchor kept, fails ``test_behaviour_registry_digests_match`` or
``test_compile_only_registry_digests_match`` until its row is re-reviewed and the digest
re-registered.
"""

from __future__ import annotations

import dataclasses
import re
from collections import defaultdict
from typing import TYPE_CHECKING

import pytest

from tests.docs import _md_blocks
from tests.docs._md_blocks import (
    REPO_ROOT,
    CodeBlock,
    CompileOnlyReason,
    all_python_blocks,
    block_digest,
    exemption_digest_problems,
    extract_python_blocks,
)
from tests.docs._promoted_rows import PROMOTED_BLOCKS
from tests.docs.test_docs_examples_execute import (
    CONCATENATED_PAGES,
    EXECUTABLE_BLOCKS,
    FIXTURE_EXECUTED_BLOCKS,
    SYNC_EXECUTABLE_BLOCKS,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

# (E) is derived from the execute layer's allowlists — see EXECUTABLE_BLOCKS,
# SYNC_EXECUTABLE_BLOCKS, CONCATENATED_PAGES, and FIXTURE_EXECUTED_BLOCKS in
# test_docs_examples_execute.py -- and from PROMOTED_BLOCKS in _promoted_rows.py.
# Do not duplicate them.

# (B) Fragments whose behavioural claim is mirrored + asserted in
# test_docs_examples_behavior.py, and the interface blocks compared with the shipped
# interface in test_docs_examples_conformance.py. Each pins a specific 0.5.0-era (or
# core) API claim: return shape, count, or value against the shipped code.
#
# Each entry is ``(markdown_path, anchor_substring, digest)``. The anchor finds the
# block; the digest (``block_digest`` of the block's text) binds the row to the text it
# was reviewed against, so a block edited in place fails
# ``test_behaviour_registry_digests_match`` until its row is re-reviewed.
BEHAVIOUR_BLOCKS: tuple[tuple[str, str, str], ...] = (
    # api-reference.md
    (
        "docs/api-reference.md",
        "Short summary (1-200 chars)",
        "19231062848328ba",
    ),  # create_thought -> record
    ("docs/api-reference.md", "a lossless round-trip", "ee575e2c45b1630c"),  # restore_thought
    (
        "docs/api-reference.md",
        'retrieval_query="remote work trade-offs"',
        "0080a959f82675cf",
    ),  # ProvenanceContext
    (
        "docs/api-reference.md",
        "provenance_filter=MetadataFilter",
        "63fa800d17981774",
    ),  # provenance filter
    (
        "docs/api-reference.md",
        "keep up to 2 rows per turn instead of 1",
        "1bdd1d8051cd4437",
    ),  # scoped + collapse recall
    (
        "docs/api-reference.md",
        "advance the STORED action through its lifecycle",
        "d79e28d59dbe85b0",
    ),  # action lifecycle
    (
        "docs/api-reference.md",
        'search_hybrid("query text"',
        "4fbff06a267518c4",
    ),  # hybrid result shape
    (
        "docs/api-reference.md",
        'metadata = percept(source_id="user-1"',
        "4138e68b2beca9ce",
    ),  # percept() dict
    ("docs/api-reference.md", "store.execute_mindql", "9383595d55b7bd60"),  # execute_mindql
    (
        "docs/api-reference.md",
        "an aiosqlite.Connection, not a store",
        "f021d698dab6be04",
    ),  # MindQLExecutor find/count
    (
        "docs/api-reference.md",
        "query.command)     # MindQLCommand.FIND",
        "19c5cda4c4cb8ee6",
    ),  # parse() fields
    # The three interface blocks below are compared with the shipped interface by member
    # name, kind and signature in test_docs_examples_conformance.py.
    (
        "docs/api-reference.md",
        "class EmbeddingProviderProtocol(Protocol)",
        "681bca6f0386d296",
    ),  # embedding provider
    (
        "docs/api-reference.md",
        "class DerivedRecordProducerProtocol(Protocol)",
        "8373db39f327b61c",
    ),  # derive_records
    (
        "docs/api-reference.md",
        "async def search_hybrid(",
        "aff9116fbb9407f3",
    ),  # search_hybrid signature
    # audit-trail.md
    (
        "docs/audit-trail.md",
        "Tampering or corruption detected at sequence",
        "bfae9406e887c5ae",
    ),  # verify_journal
    (
        "docs/audit-trail.md",
        "assert [e.mutation_type for e in entries]",
        "68315876dbdb53b2",
    ),  # entries + verify
    # data-lifecycle.md
    (
        "docs/data-lifecycle.md",
        "excludes expired",
        "1626e8da13f4890e",
    ),  # count_thoughts(include_expired)
    (
        "docs/data-lifecycle.md",
        "result.strategy_applied",
        "121d516f938b0103",
    ),  # cleanup_expired result
    # dreaming.md
    ("docs/dreaming.md", "promote_threshold=0.55", "0fcb4c3ebf3a4e6b"),  # run_consolidation
    ("docs/dreaming.md", "store.consolidate(current_cycle=1)", "67d7f5fb82a7e38f"),  # consolidate()
    (
        "docs/dreaming.md",
        "store.attach_dreaming_extension(ext)",
        "4f86a6a07ea6ed86",
    ),  # attach_dreaming_extension()
    # extension-hooks.md
    (
        "docs/extension-hooks.md",
        "class RecencyBoostHooks",
        "3a9996fe826ca088",
    ),  # hooks protocol + score
    # extensions.md
    ("docs/extensions.md", "def mindql_extension_registry", "5a2511106c6129ed"),  # MyHooks protocol
    (
        "docs/extensions.md",
        "STATS_COMMAND = MindQLExtension",
        "e2ba19f33cd7a60c",
    ),  # custom command end-to-end
    ("docs/extensions.md", "candidates_limit=100", "f2ffe4266a4de9ee"),  # DreamingExtension run
    ("docs/extensions.md", "class ImportanceSignal:", "942228b6b7344d83"),  # custom signal
    # guides/embeddings.md
    ("docs/guides/embeddings.md", "query_prefix=", "8e4b3e157044efb2"),  # asymmetric role prefixes
    # guides/migrating-from-other-memory.md
    (
        "docs/guides/migrating-from-other-memory.md",
        "async def bulk_import_and_derive",
        "2820ce4c5cbac08a",
    ),  # bulk import derives nothing; derive_existing backfills it
    # memory-hygiene.md
    ("docs/memory-hygiene.md", "never auto-archived or auto-GC'd", "3c261e10e0668bae"),  # pinned
    ("docs/memory-hygiene.md", "preview.would_evict", "4310dd2f3fd6c59f"),  # run_hygiene
    # mindql.md
    ("docs/mindql.md", 'select_params=("P1",)', "72442e97e3434e21"),  # raw SELECT
    ("docs/mindql.md", "EXPLAIN FIND thoughts", "3876e9a4b1d31351"),  # EXPLAIN
    ("docs/mindql.md", "MindQLParseError as exc", "2700549221540e7f"),  # parse fields + error
    # observability.md
    (
        "docs/observability.md",
        "print(metrics.thoughts.total)",
        "bfdb82769965cba6",
    ),  # metrics snapshot
    # quickstart.md
    (
        "docs/quickstart.md",
        'percept(source_id="user-42"',
        "093b8bde7781cb21",
    ),  # percept/utterance/thought
    # search.md
    ("docs/search.md", "priority_weight=0.05", "e6d8ea902b4206ea"),  # all weight params
    ("docs/search.md", "deployment runbook", "756b3418f67a4c9f"),  # filters + visibility
    ("docs/search.md", "Composite unit key", "86a74c0a6506a8c5"),  # composite collapse
    (
        "docs/search.md",
        "Keep up to 2 rows of each unit",
        "4da1ffd6bd90707a",
    ),  # collapse_max_per_unit
    # troubleshooting.md
    ("docs/troubleshooting.md", 'ThoughtType("BELIEF")', "400e38fab91741ba"),  # enum member access
    (
        "docs/troubleshooting.md",
        "one endpoint is missing",
        "91acb62c1db3c084",
    ),  # ReferentialIntegrityError
)

# (C) Blocks that are not executed or behaviour-asserted, each paired with a closed-
# vocabulary reason and an explicit free-text note. Each entry is ``(markdown_path,
# anchor_substring, reason, note, digest)``, where ``reason`` is a ``CompileOnlyReason`` member
# (the count that matters -- see the tally asserted by
# ``test_compile_only_reasons_are_tallied`` below) and ``note`` is a required, non-
# empty free-text string saying what the member cannot: which exact API, which
# specific test mirrors the same claim on a runnable fixture. This is the auditable
# ledger of every deliberate compile-only decision: a block here is covered by the
# compile + phantom-API guards (Layer 2), and where a note cites a behaviour test,
# that test asserts the same API on a runnable mirror. ``digest`` is ``block_digest`` of
# the block's text: a block edited in place fails ``test_compile_only_registry_digests_match``
# until its row is re-reviewed.
COMPILE_ONLY: tuple[tuple[str, str, CompileOnlyReason, str, str], ...] = (
    (
        "docs/api-reference.md",
        "from_thought_id=src_id",
        CompileOnlyReason.UNDEFINED_DOMAIN_VALUE,
        "undefined src_id/dst_id; edge creation asserted in the CRUD behaviour test",
        "d9561c12a265e3cb",
    ),
    (
        "docs/api-reference.md",
        "consolidated_member_ids(reflection_id)",
        CompileOnlyReason.UNDEFINED_DOMAIN_VALUE,
        "undefined reflection_id; illustrative reflection-graph traversal",
        "b91acc832aa414ed",
    ),
    (
        "docs/api-reference.md",
        "for record in many_records",
        CompileOnlyReason.UNDEFINED_DOMAIN_VALUE,
        "undefined many_records; suspend_auto_commit runs in the migrating example",
        "1b5ab8274a6fda1d",
    ),
    (
        "docs/api-reference.md",
        "Raises ReadOnlyViolationError",
        CompileOnlyReason.REQUIRES_SPECIALLY_CONFIGURED_STORE,
        (
            "wraps the store in ReadOnlyEngrava, the wrapper whose refusal is the point; its "
            "last line raises ReadOnlyViolationError by design, so a run that must exit "
            "cleanly cannot hold it"
        ),
        "eb223abc917ca719",
    ),
    (
        "docs/api-reference.md",
        '"turn_index": 5',
        CompileOnlyReason.UNDEFINED_DOMAIN_VALUE,
        "ThoughtRecord/ThoughtType/Priority/LifecycleStatus unimported in this block",
        "2f99f4826ee9df48",
    ),
    (
        "docs/upgrade.md",
        "def dimension(self) -> int:",
        CompileOnlyReason.DEFINITION_ONLY,
        (
            "method fragment; a conformant provider's search path is asserted in "
            "test_embedding_providers.TestProviderMissingRequiredMember"
        ),
        "f1e8c7b7429a3486",
    ),
    (
        "docs/error-handling.md",
        "async def create_with_partial_state",
        CompileOnlyReason.UNDEFINED_DOMAIN_VALUE,
        "helper-function def taking a thought record; partial-persistence recovery illustrative",
        "8edac9342f3c2902",
    ),
    (
        "docs/error-handling.md",
        "async def repair_embedding",
        CompileOnlyReason.UNDEFINED_DOMAIN_VALUE,
        "helper-function def assuming a store + provider; embedding repair illustrative",
        "826f20f8b5e7d9a6",
    ),
    (
        "docs/error-handling.md",
        "async def store_atomically",
        CompileOnlyReason.UNDEFINED_DOMAIN_VALUE,
        "helper-function def taking two thought records and an edge; illustrative batching",
        "62e681d8b636d9c1",
    ),
    (
        "docs/extension-hooks.md",
        "-> Sequence[DerivedRecord]: ...",
        CompileOnlyReason.DEFINITION_ONLY,
        "bare derive_records signature fragment; conformance asserted in the seam tests",
        "74527857c8b4a7b1",
    ),
    (
        "docs/extension-hooks.md",
        "store.derive_existing(thought_id)",
        CompileOnlyReason.UNDEFINED_DOMAIN_VALUE,
        "fragment assuming a store; derive_existing asserted in the derived-records backfill tests",
        "df6cc4e042668d55",
    ),
    (
        "docs/audit-trail.md",
        'target_id="thought-001"',
        CompileOnlyReason.REQUIRES_SPECIALLY_CONFIGURED_STORE,
        "needs a journal_enabled=True store; get_entries asserted in the journal test",
        "bc37ceb9874dd152",
    ),
    (
        "docs/concurrency.md",
        "async with edit_lock:",
        CompileOnlyReason.UNDEFINED_DOMAIN_VALUE,
        (
            "fragment assuming a store and a caller-owned lock; the read-modify-write "
            "window it closes is asserted in the concurrency-contract tests"
        ),
        "f8e75e2ee5e91988",
    ),
    (
        "docs/concurrency.md",
        "write_lock_acquire_timeout_seconds=900",
        CompileOnlyReason.UNDEFINED_DOMAIN_VALUE,
        (
            "fragment assuming a store, connection, and a caller-defined slow "
            "embedding provider; illustrative constructor tuning, not runnable as-is"
        ),
        "08043d121b828329",
    ),
    (
        "docs/extension-hooks.md",
        "RECENT_COMMAND = MindQLExtension",
        CompileOnlyReason.DEFINITION_ONLY,
        "handler + command definition only; execution asserted via the STATS test",
        "c62f19a95ca3992c",
    ),
    (
        "docs/extension-hooks.md",
        'extensions={"RECENT": RECENT_COMMAND}',
        CompileOnlyReason.UNDEFINED_DOMAIN_VALUE,
        "RECENT_COMMAND defined in a sibling block; execution asserted via the STATS test",
        "f69be3f56d54062a",
    ),
    (
        "docs/extension-hooks.md",
        "def test_my_hooks_satisfy_protocol",
        CompileOnlyReason.DEFINITION_ONLY,
        "illustrative unit-test snippet; conformance asserted in the hooks test",
        "fe72df77a40f7468",
    ),
    (
        "docs/extensions.md",
        'executor = MindQLExecutor(conn, extensions={"STATS": STATS_COMMAND})',
        CompileOnlyReason.UNDEFINED_DOMAIN_VALUE,
        (
            "STATS_COMMAND defined in a sibling block; execution asserted end-to-end "
            "in the behaviour test"
        ),
        "cd1922c686420005",
    ),
    (
        "docs/extensions.md",
        "are now applied",
        CompileOnlyReason.REQUIRES_ON_DISK_ARTIFACT,
        (
            "migration files named by a package-relative path, which resolve only against an "
            "importable package that contains hooks_class; a class defined in a script has none"
        ),
        "c7956421d181e291",
    ),
    (
        "docs/guides/agent-memory.md",
        "async def retrieve_context",
        CompileOnlyReason.UNDEFINED_DOMAIN_VALUE,
        "helper-function def with undefined my_embed_fn; search_hybrid asserted elsewhere",
        "3e2516dfcd6965b9",
    ),
    (
        "docs/guides/agent-memory.md",
        "reply = await my_llm(prompt)",
        CompileOnlyReason.UNDEFINED_DOMAIN_VALUE,
        "references an undefined my_llm; illustrative prompt assembly",
        "6382172cdcc54666",
    ),
    (
        "docs/guides/agent-memory.md",
        'intent="answered user"',
        CompileOnlyReason.UNDEFINED_DOMAIN_VALUE,
        "undefined percept_thought; action creation asserted in the action test",
        "c00361f07ae1d536",
    ),
    (
        "docs/guides/agent-memory.md",
        "async def store_utterance",
        CompileOnlyReason.UNDEFINED_DOMAIN_VALUE,
        "helper-function def assuming a store; utterance metadata asserted in the metadata test",
        "beb0c7d7b69a4303",
    ),
    (
        "docs/guides/agent-memory.md",
        "cycle += 1",
        CompileOnlyReason.UNDEFINED_DOMAIN_VALUE,
        "illustrative loop skeleton (undefined running)",
        "0400d3028a19661e",
    ),
    (
        "docs/guides/agent-memory.md",
        "inside the loop, after advancing the cycle:",
        CompileOnlyReason.ASSUMES_STORE_OR_CONNECTION,
        (
            "a plain store and a cycle number are all it assumes; run_consolidation is "
            "asserted in the dreaming tests"
        ),
        "88f0389dffad47b7",
    ),
    (
        "docs/guides/embeddings.md",
        "result = await store.backfill_embeddings(",
        CompileOnlyReason.REQUIRES_SPECIALLY_CONFIGURED_STORE,
        "needs a store built with an embedding provider; asserted in test_embedding_backfill",
        "20e4396ad66d7999",
    ),
    (
        "docs/guides/embeddings.md",
        "the query text is embedded for you",
        CompileOnlyReason.UNDEFINED_DOMAIN_VALUE,
        "assumes a configured provider + store; hybrid search asserted in behaviour tests",
        "6ffe03435aa74b41",
    ),
    (
        "docs/guides/embeddings.md",
        "required — no auto-embed here",
        CompileOnlyReason.UNDEFINED_DOMAIN_VALUE,
        "assumes a real provider + store; search_similar asserted in the quickstart test",
        "be0e2ec214812858",
    ),
    (
        "docs/known-limitations.md",
        "result.backends_used  # preferred",
        CompileOnlyReason.UNDEFINED_DOMAIN_VALUE,
        "single-line assertion fragment; backends_used asserted in the hybrid tests",
        "9e0f9a87d2b4b8f6",
    ),
    (
        "docs/observability.md",
        "engrava_search_p99_ms",
        CompileOnlyReason.REQUIRES_OPTIONAL_DEPENDENCY,
        (
            "imports prometheus_client, an optional extra that is not in the test "
            "environment; a run against a stand-in for the package checks the calls the "
            "collector makes to the store, not the library's contract, so it is not "
            "counted as execution"
        ),
        "bd7bd1166527d13a",
    ),
    (
        "docs/performance.md",
        "async def bulk_load",
        CompileOnlyReason.UNDEFINED_DOMAIN_VALUE,
        (
            "helper-function def taking a collection of items; suspend_auto_commit "
            "runs in the migrating example"
        ),
        "453bb863f56dafc8",
    ),
    (
        "docs/quickstart.md",
        "WAL mode enables concurrent reads",
        CompileOnlyReason.UNDEFINED_DOMAIN_VALUE,
        "fragment assuming a store; create_edge asserted in the CRUD behaviour test",
        "e2e8f9ecefb75181",
    ),
    (
        "docs/quickstart.md",
        "Store an embedding for an existing thought",
        CompileOnlyReason.REQUIRES_LIVE_EXTERNAL_SERVICE,
        "loads a real ST model (offline in CI); asserted in the quickstart search test",
        "ef3ef9bbe1ed4fe4",
    ),
    (
        "docs/recipes/index.md",
        "expire this thought one hour from now",
        CompileOnlyReason.UNDEFINED_DOMAIN_VALUE,
        "undefined transient_thought; cleanup_expired asserted in the data-lifecycle test",
        "609ac2aa5a90e323",
    ),
    (
        "docs/recipes/index.md",
        "confirmation_count incremented, no new row",
        CompileOnlyReason.UNDEFINED_DOMAIN_VALUE,
        "undefined fact/same_fact; illustrative dedup",
        "aad28f9a7875990a",
    ),
    (
        "docs/recipes/index.md",
        "consolidation: promoted {result.promoted_count}",
        CompileOnlyReason.ASSUMES_STORE_OR_CONNECTION,
        (
            "a plain store and a cycle number are all it assumes; run_consolidation is "
            "asserted in the dreaming tests"
        ),
        "3defd9263f7da44f",
    ),
    (
        "docs/recipes/index.md",
        "target_id=some_thought_id",
        CompileOnlyReason.UNDEFINED_DOMAIN_VALUE,
        "fragment assuming a store; journal entries asserted in the journal test",
        "c6321a4591c2d744",
    ),
    (
        "docs/recipes/index.md",
        "source_thought_id=prompting_thought_id",
        CompileOnlyReason.UNDEFINED_DOMAIN_VALUE,
        "undefined prompting_thought_id; action lifecycle asserted in the action test",
        "2b021f0260122a34",
    ),
    (
        "docs/search.md",
        "include_reflections=False",
        CompileOnlyReason.UNDEFINED_DOMAIN_VALUE,
        "assumes a store + embedding; reflection filtering illustrative",
        "6888c994e5b2d36c",
    ),
    (
        "docs/search.md",
        "reflections rank near the top for broad queries",
        CompileOnlyReason.UNDEFINED_DOMAIN_VALUE,
        "assumes a store + embedding; reflection_boost default in config-defaults test",
        "dfecf26870da8de0",
    ),
    (
        "docs/search.md",
        "reflections_evicted",
        CompileOnlyReason.UNDEFINED_DOMAIN_VALUE,
        "assumes a store + embedding; illustrative reflection cap",
        "1e4f692e5627c2c2",
    ),
    (
        "docs/search.md",
        "search_reflections_only",
        CompileOnlyReason.UNDEFINED_DOMAIN_VALUE,
        "assumes a store + embedding with reflections present; illustrative",
        "e52e3e1006d71bb3",
    ),
)


def _blocks_by_file() -> dict[str, list[CodeBlock]]:
    grouped: dict[str, list[CodeBlock]] = defaultdict(list)
    for block in all_python_blocks():
        grouped[block.rel].append(block)
    return grouped


def _unique_block(rel: str, anchor: str) -> CodeBlock:
    """Return the single block in ``rel`` whose body contains ``anchor``.

    Fails loudly when the anchor matches zero or more than one block — the
    signal that a registry entry has drifted from the docs and must be updated
    (and the example re-verified).
    """
    path = REPO_ROOT / rel
    matches = [b for b in extract_python_blocks(path) if anchor in b.body]
    if len(matches) != 1:
        pytest.fail(
            f"anchor {anchor!r} matched {len(matches)} blocks in {rel} (want exactly 1); "
            f"update the registry in {__file__} and re-verify the example.",
        )
    return matches[0]


def _executable_locations_list() -> list[str]:
    """Every location the execute layer runs, in registry order, WITHOUT deduplication.

    A list, not a set: two ``EXECUTABLE_BLOCKS``/``SYNC_EXECUTABLE_BLOCKS``/
    ``CONCATENATED_PAGES``/``FIXTURE_EXECUTED_BLOCKS`` rows (or two overlapping
    ranges) that resolve to the same block must appear twice here, so a
    within-registry duplicate is visible to
    ``test_executable_registry_has_no_duplicate_locations`` instead of quietly
    collapsing the way ``_executable_locations()``'s ``set`` return would hide
    it.
    """
    locations: list[str] = []
    for rel, anchor in EXECUTABLE_BLOCKS:
        locations.append(_unique_block(rel, anchor).location)
    for rel, anchor in SYNC_EXECUTABLE_BLOCKS:
        locations.append(_unique_block(rel, anchor).location)
    for rel, first_anchor, last_anchor in CONCATENATED_PAGES:
        path = REPO_ROOT / rel
        blocks = extract_python_blocks(path)
        start = next(i for i, b in enumerate(blocks) if first_anchor in b.body)
        end = next(i for i, b in enumerate(blocks) if last_anchor in b.body)
        locations.extend(block.location for block in blocks[start : end + 1])
    for rel, anchor, _invoke in FIXTURE_EXECUTED_BLOCKS:
        locations.append(_unique_block(rel, anchor).location)
    locations.extend(_unique_block(row.path, row.anchor).location for row in PROMOTED_BLOCKS)
    return locations


def _executable_locations() -> set[str]:
    """Locations (``file:line``) of every block the execute layer runs."""
    return set(_executable_locations_list())


def _behaviour_locations_list() -> list[str]:
    """Every ``BEHAVIOUR_BLOCKS`` location, in registry order, WITHOUT deduplication."""
    return [_unique_block(rel, anchor).location for rel, anchor, _digest in BEHAVIOUR_BLOCKS]


def _behaviour_locations() -> set[str]:
    return set(_behaviour_locations_list())


def _compile_only_locations_list() -> list[str]:
    """Every ``COMPILE_ONLY`` location, in registry order, WITHOUT deduplication."""
    return [
        _unique_block(rel, anchor).location for rel, anchor, _reason, _note, _digest in COMPILE_ONLY
    ]


def _compile_only_locations() -> set[str]:
    return set(_compile_only_locations_list())


def _duplicate_locations(locations: list[str]) -> list[str]:
    """Return every location appearing more than once in ``locations``, sorted.

    ``len(locations) != len(set(locations))`` tells you *that* a registry has a
    duplicate; this names *which* location it is, for a readable failure.
    """
    seen: set[str] = set()
    duplicates: set[str] = set()
    for location in locations:
        if location in seen:
            duplicates.add(location)
        seen.add(location)
    return sorted(duplicates)


# The exact per-reason tally over COMPILE_ONLY. Every CompileOnlyReason member appears,
# including those at 0, so this is a complete accounting over the closed vocabulary
# rather than a sparse snapshot of the reasons in use. Update this constant deliberately
# whenever an entry is added, removed, or recategorised: a category quietly growing (or
# shrinking, or newly used) must fail the test below, not merely change a number in a
# captured ``-s`` report nobody reads.
_EXPECTED_COMPILE_ONLY_REASON_TALLY: dict[str, int] = {
    CompileOnlyReason.ASSUMES_STORE_OR_CONNECTION.value: 2,
    CompileOnlyReason.DEFINITION_ONLY.value: 4,
    CompileOnlyReason.HARNESS_SHAPE_MISMATCH.value: 0,
    CompileOnlyReason.NO_ASSERTABLE_CLAIM.value: 0,
    CompileOnlyReason.REQUIRES_LIVE_EXTERNAL_SERVICE.value: 1,
    CompileOnlyReason.REQUIRES_ON_DISK_ARTIFACT.value: 1,
    CompileOnlyReason.REQUIRES_OPTIONAL_DEPENDENCY.value: 1,
    CompileOnlyReason.REQUIRES_SPECIALLY_CONFIGURED_STORE.value: 3,
    CompileOnlyReason.UNDEFINED_DOMAIN_VALUE.value: 30,
}


def _compile_only_reason_tally() -> dict[str, int]:
    """Per-``CompileOnlyReason`` counts across every ``COMPILE_ONLY`` entry.

    Exhaustive over the whole closed vocabulary: every ``CompileOnlyReason`` member is
    a key, starting at 0, so a member with no current entry is visibly absent (a 0 in
    the tally) rather than missing from the dict entirely.

    Also the runtime half of the closed-vocabulary guarantee, in two layers: this
    function itself raises ``AttributeError`` if an entry's ``reason`` is not a real
    ``CompileOnlyReason`` member (a plain string or ``None`` has no ``.value``
    attribute to key the tally by). The caller's own ``isinstance`` check in
    ``test_compile_only_reasons_are_tallied`` catches the same case first, failing
    with a readable ``AssertionError`` instead of ever reaching this function.
    """
    tally: dict[str, int] = dict.fromkeys((member.value for member in CompileOnlyReason), 0)
    for _rel, _anchor, reason, _note, _digest in COMPILE_ONLY:
        tally[reason.value] += 1
    return tally


def test_behaviour_registry_anchors_are_unique() -> None:
    """Every (E)/(B)/(C) anchor binds exactly one block (no drift, no ambiguity)."""
    # _unique_block fails on 0 or >1 matches; resolving all three registries here
    # turns any drift into one clear failure.
    _executable_locations()
    _behaviour_locations()
    _compile_only_locations()


def test_behaviour_registry_digests_match() -> None:
    """Every behaviour-asserted block still has the text its row was reviewed against.

    The text is compared with its line endings normalised. An edited block is
    named here with the digest to register if the edit was deliberate.
    """
    problems = exemption_digest_problems(
        "BEHAVIOUR_BLOCKS",
        [(_unique_block(rel, anchor), digest) for rel, anchor, digest in BEHAVIOUR_BLOCKS],
    )
    assert not problems, "behaviour-asserted blocks were edited:\n" + "\n".join(problems)


def test_compile_only_registry_digests_match() -> None:
    """Every compile-only block still has the text its row was reviewed against.

    The text is compared with its line endings normalised. An edited block is
    named here with the digest to register if the edit was deliberate.
    """
    problems = exemption_digest_problems(
        "COMPILE_ONLY",
        [
            (_unique_block(rel, anchor), digest)
            for rel, anchor, _reason, _note, digest in COMPILE_ONLY
        ],
    )
    assert not problems, "compile-only blocks were edited:\n" + "\n".join(problems)


def _append_a_line(_anchor: str, body: str) -> str:
    return body + "\nan_extra_line = 1\n"


def _replace_keeping_the_anchor_in_a_comment(anchor: str, _body: str) -> str:
    return f"# {anchor}\nawait store.delete_everything()\n"


@pytest.mark.parametrize(
    "edit",
    [_append_a_line, _replace_keeping_the_anchor_in_a_comment],
)
@pytest.mark.parametrize(
    ("registry_name", "first_row", "digest_test"),
    [
        (
            "BEHAVIOUR_BLOCKS",
            BEHAVIOUR_BLOCKS[0][:2],
            test_behaviour_registry_digests_match,
        ),
        (
            "COMPILE_ONLY",
            COMPILE_ONLY[0][:2],
            test_compile_only_registry_digests_match,
        ),
    ],
)
def test_an_edited_registered_block_fails_the_digest_check(
    monkeypatch: pytest.MonkeyPatch,
    registry_name: str,
    first_row: tuple[str, str],
    digest_test: Callable[[], None],
    edit: Callable[[str, str], str],
) -> None:
    """A block edited in place, anchor kept, is reported with the digest to register."""
    rel, anchor = first_row
    original = _unique_block(rel, anchor)
    edited = dataclasses.replace(original, body=edit(anchor, original.body))
    real_extract = extract_python_blocks

    def _extract_with_the_edit(path: Path) -> list[CodeBlock]:
        return [
            edited if block.location == original.location else block for block in real_extract(path)
        ]

    monkeypatch.setitem(globals(), "extract_python_blocks", _extract_with_the_edit)

    with pytest.raises(AssertionError, match=re.escape(original.location)) as caught:
        digest_test()
    message = str(caught.value)
    assert block_digest(edited.body) in message
    assert registry_name in message


_PAGE_WITH_TWO_BLOCKS = (
    "```python\nvalue = 1  # shared words and first only\n```\n\n"
    "```python\nvalue = 2  # shared words and second only\n```\n"
)


@pytest.mark.parametrize(
    ("anchor", "matches"),
    [
        ("words nobody wrote", 0),
        ("shared words", 2),
    ],
)
def test_unique_block_fails_for_zero_or_several_matches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    anchor: str,
    matches: int,
) -> None:
    """An anchor that matches no block, or more than one, fails loudly."""
    monkeypatch.setattr(_md_blocks, "REPO_ROOT", tmp_path)
    monkeypatch.setitem(globals(), "REPO_ROOT", tmp_path)
    (tmp_path / "page.md").write_text(_PAGE_WITH_TWO_BLOCKS, encoding="utf-8")

    with pytest.raises(pytest.fail.Exception, match=rf"matched {matches} blocks in page.md"):
        _unique_block("page.md", anchor)


def test_unique_block_returns_the_single_match(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Control: an anchor that matches exactly one block returns it."""
    monkeypatch.setattr(_md_blocks, "REPO_ROOT", tmp_path)
    monkeypatch.setitem(globals(), "REPO_ROOT", tmp_path)
    (tmp_path / "page.md").write_text(_PAGE_WITH_TWO_BLOCKS, encoding="utf-8")

    assert _unique_block("page.md", "second only").body == (
        "value = 2  # shared words and second only"
    )


def test_no_location_is_classified_twice() -> None:
    """A block is executed OR behaviour-asserted OR compile-only — never two."""
    executed = _executable_locations()
    behaviour = _behaviour_locations()
    compile_only = _compile_only_locations()

    overlaps = (executed & behaviour) | (executed & compile_only) | (behaviour & compile_only)
    assert not overlaps, (
        "these documentation blocks are classified in more than one coverage "
        f"registry (E/B/C must be disjoint): {sorted(overlaps)}"
    )


def test_executable_registry_has_no_duplicate_locations() -> None:
    """A block registered twice in EXECUTABLE_BLOCKS/CONCATENATED_PAGES must fail.

    ``_executable_locations()`` returns a ``set``, so two rows -- or two
    overlapping ranges -- resolving to the same fence collapse into one
    element, and the duplicate is invisible to
    ``test_no_location_is_classified_twice``, which only compares *across*
    registries, never within one. This compares the row-derived list against
    its own deduplication directly.
    """
    duplicates = _duplicate_locations(_executable_locations_list())
    assert not duplicates, (
        "the executed registry (EXECUTABLE_BLOCKS / CONCATENATED_PAGES) reaches "
        f"these blocks more than once: {duplicates}"
    )


def test_behaviour_registry_has_no_duplicate_locations() -> None:
    """A block registered twice in BEHAVIOUR_BLOCKS must fail, not collapse into a set."""
    duplicates = _duplicate_locations(_behaviour_locations_list())
    assert not duplicates, f"BEHAVIOUR_BLOCKS registers these blocks more than once: {duplicates}"


def test_compile_only_registry_has_no_duplicate_locations() -> None:
    """A block registered twice in COMPILE_ONLY must fail, not collapse into a set.

    ``_compile_only_locations()`` returns a ``set``, so two identical rows collapse
    into one location. This test checks the un-deduplicated list instead, so a
    duplicated row fails and is named.
    """
    duplicates = _duplicate_locations(_compile_only_locations_list())
    assert not duplicates, f"COMPILE_ONLY registers these blocks more than once: {duplicates}"


def test_every_documentation_block_is_covered() -> None:
    """The no-silent-gap guarantee: every block is E, B, or C — exactly one.

    A newly added example that is neither executed, behaviour-asserted, nor
    registered as compile-only will appear in ``uncovered`` and fail here, so
    coverage can never silently regress below the compile floor.
    """
    executed = _executable_locations()
    behaviour = _behaviour_locations()
    compile_only = _compile_only_locations()
    covered = executed | behaviour | compile_only

    all_blocks = all_python_blocks()
    all_locations = {b.location for b in all_blocks}

    uncovered = sorted(all_locations - covered)
    assert not uncovered, (
        "these documentation code blocks are covered by nothing beyond compile — "
        "execute them (test_docs_examples_execute), behaviour-assert them "
        "(test_docs_examples_behavior), or register them in COMPILE_ONLY with a "
        f"reason: {uncovered}"
    )

    # Report the census (total blocks, #E, #B, #C) so the counts are visible in -s.
    print(  # noqa: T201 — intentional census summary for the -s report
        f"\nDoc-example census: total={len(all_locations)} "
        f"E(executed)={len(executed)} B(behaviour)={len(behaviour)} "
        f"C(compile-only)={len(compile_only)}"
    )

    # Belt-and-braces: with disjoint registries, the parts must sum to the whole.
    assert len(executed) + len(behaviour) + len(compile_only) == len(all_locations)


def test_compile_only_reasons_are_tallied() -> None:
    """Every ``COMPILE_ONLY`` entry cites one closed-vocabulary reason and one real note.

    Asserts that each entry's third element is a ``CompileOnlyReason`` member (not a
    stray string or ``None``), that its fourth element is a non-blank free-text note
    (not ``""`` or ``None``), and that the per-cause tally exactly matches
    ``_EXPECTED_COMPILE_ONLY_REASON_TALLY``. The tally is compared against a value
    pinned independently of the row count: ``sum(tally.values()) == len(COMPILE_ONLY)``
    would hold by construction (one bucket is incremented per row), so it could not
    fail. The printed tally in a ``-s`` report does not fail either; the assertion is
    what makes a changed count fail.
    """
    for rel, anchor, reason, note, _digest in COMPILE_ONLY:
        assert isinstance(reason, CompileOnlyReason), (
            f"{rel}:{anchor!r} does not cite a CompileOnlyReason member (got "
            f"{reason!r}); every COMPILE_ONLY entry must name exactly one closed-"
            f"vocabulary reason, in addition to its free-text note {note!r}."
        )
        assert isinstance(note, str), (
            f"{rel}:{anchor!r} has a non-string note (got {note!r}); every COMPILE_ONLY "
            f"entry's fourth element must be an explicit free-text string."
        )
        assert note.strip(), (
            f"{rel}:{anchor!r} has no explicit free-text note (got {note!r}); every "
            f"COMPILE_ONLY entry must say what its reason member cannot -- which "
            f"exact API, which specific test mirrors the same claim on a runnable "
            f"fixture."
        )

    tally = _compile_only_reason_tally()
    assert tally == _EXPECTED_COMPILE_ONLY_REASON_TALLY, (
        "the compile-only reason tally changed -- a cause grew, shrank, or a new one "
        f"appeared. Expected {_EXPECTED_COMPILE_ONLY_REASON_TALLY}, got {tally}. If "
        f"this is a deliberate addition/removal, update "
        f"_EXPECTED_COMPILE_ONLY_REASON_TALLY in {__file__} to match."
    )

    print(f"\nCompile-only reason tally (n={len(COMPILE_ONLY)}):")  # noqa: T201
    for reason_value, count in sorted(tally.items()):
        print(f"  compile-only reason[{reason_value}] = {count}")  # noqa: T201
