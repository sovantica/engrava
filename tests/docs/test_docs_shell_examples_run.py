"""Layer 6, executed: every documented bash line runs, and its outcome and effects are checked.

``test_docs_shell_examples.py`` checks, without running anything, that the commands and
long options on a ``bash`` block's lines exist. This module runs them. Each non-exempt
block runs in its own fresh sandbox directory, as one ``bash`` process fed a generated
script, so ``cd``, ``export`` and ``$?`` carry from line to line as they would for a reader
typing the lines into one shell. The block's start state comes from a fixture template built
once per session, through the library, and from the registry row below: the template
(the default), an empty directory, or the end state of an earlier block of the same page.

The run is hermetic and bounded:

* the environment of every process is built, never inherited, and the only ``ENGRAVA_*``
  variable it sets is the one that turns installed extensions off;
* ``engrava`` on ``PATH`` is a launcher generated into the sandbox that runs the tree under
  test, and a ``sitecustomize`` installs a network guard in every Python process of the
  sandbox;
* a documented absolute path must start with a mapped prefix (``/data/``), which is
  rewritten into the sandbox; every other path must stay inside it;
* only the commands ``engrava``, ``echo``, ``export``, ``uvx``, ``cd``, ``printf``, ``test``,
  ``true`` and ``false`` may start a segment of a line, ``uvx`` only as the exact
  ``uvx --from engrava engrava ARGS`` (the sandbox's ``uvx`` runs its own ``engrava`` with
  ``ARGS`` and refuses everything else), only the documented assignments are allowed, and a
  nested command is refused;
* the process group of a block is killed when it outlives its timeout.

Every line succeeds unless a registry row (:class:`Row`) says it fails, with its exit code
and one complete output line. A row is keyed by the block's anchor and the line's exact text
and pinned by the block's digest. The effects listed in :class:`Effect` are checked right
after their line, from a state a recorder saved through a read-only connection; what a
command does beyond them is the subject of the CLI's own tests. The controls at the end
build a block that must fail, run it through the same functions, and assert the failure
they expect.
"""

from __future__ import annotations

import ast
import json
import os
import re
import shlex
import shutil
import sqlite3
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

import engrava
from engrava.config import load_config
from engrava.config_validation import ConfigError
from engrava.infrastructure.sqlite.engrava_core import CORE_SCHEMA_HEAD_VERSION
from tests.docs import _network_guard
from tests.docs._docs_blocks import (
    BlockExecutor,
    discover_blocks,
    line_texts,
    locate,
    registry_digest_problems,
    resolve_specs,
)
from tests.docs._docs_checks import (
    METRICS_SCHEMA_VERSION,
    PAGE_ID,
    BlockSpec,
    Effect,
    Reason,
    Row,
    check_effect,
    check_effects,
    check_info_comment,
    check_migrate_orphan,
    check_migrate_version,
    check_outcomes,
    line_index,
)
from tests.docs._docs_lines import (
    LINE_MARKER,
    SYNTHETIC_COMMANDS,
    BlockRejectedError,
    BlockRun,
    BlockTimeoutError,
    _map_prefixes,
    _rendered_words,
    engrava_arguments,
    line_invokes_engrava,
    prepare_lines,
    run_lines,
)
from tests.docs._docs_pages import REPO_ROOT, append_fence, copy_pages, edit_page, page_paths
from tests.docs._docs_sandbox import (
    PACKAGE_PARENT,
    Sandbox,
    build_environment,
    docs_test_environment,
    hermetic_process,
    make_sandbox,
    process_is_alive,
    run_process,
    write_curl_standin,
)
from tests.docs._docs_synthetic import (
    GUARDED_ENTRY_POINTS,
    WITH_PYTHON,
    assert_autouse_guard_is_active,
    assert_guard_refuses_all_three_calls,
    install_cli_standin,
    run_synthetic,
    run_unchecked,
    run_with_effects,
    synthetic_sandbox,
)
from tests.docs._docs_template import (
    Seed,
    populate_sandbox,
    seed_records,
    write_head_store_with_orphan,
)
from tests.docs._network_guard import (
    _AUDIT_ROOTS,
    _PROBE_EVENT,
    AUDIT_MESSAGE,
    GuardedWriteError,
    install_audit,
)
from tests.docs.conftest import TemplateBuild
from tests.docs.test_docs_shell_examples import _synthetic_block, block_has_invocation

if TYPE_CHECKING:
    from collections.abc import Iterator

    from tests.docs._network_guard import RecordingTransport

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        sys.platform == "win32" or shutil.which("bash") is None,
        reason="the documented shell lines need bash",
    ),
]

#: The README's two commands, by the anchors that find their blocks and the line the first runs.
README = "README.md"
README_REMEMBER_ANCHOR = "--db demo.db remember"
README_RECALL_ANCHOR = "--db demo.db recall"
README_REMEMBERED_TEXT = "The user prefers tabs over spaces and a dark theme"
README_REMEMBER_LINE = (
    f'uvx --from engrava engrava --db demo.db remember "{README_REMEMBERED_TEXT}"'
)

#: Blocks and lines at the tip; a change fails the count test, naming both numbers.
EXPECTED_BLOCKS = 36
EXPECTED_LINES = 80
EXPECTED_INVOCATION_LINES = 75

# The registry. A block with no row runs from the template and must succeed on every line.
SPECS: tuple[BlockSpec, ...] = (
    # The README's two commands, as a reader types them: `demo.db` is not a template
    # database, so the first starts from an empty directory and the second from its end state.
    BlockSpec(
        README,
        README_REMEMBER_ANCHOR,
        "2d93de481d23ea6c",
        start="empty",
        effects=(
            Effect(
                README_REMEMBER_LINE,
                "bound-thought",
                ("demo.db",),
                arg=(PAGE_ID, README_REMEMBERED_TEXT),
            ),
        ),
    ),
    BlockSpec(
        README,
        README_RECALL_ANCHOR,
        "daed2594de8d26a2",
        start="chain",
        chain_from=(README, README_REMEMBER_ANCHOR),
    ),
    BlockSpec(
        "docs/backup-and-recovery.md",
        "engrava --db fresh.db   restore",
        "d3158d1c7be6de78",
        effects=(
            Effect(
                "engrava --db engrava.db snapshot -o backup.jsonl   # export",
                "snapshot",
                ("engrava.db",),
                ("backup.jsonl",),
            ),
            Effect(
                ("engrava --db fresh.db   restore  -i backup.jsonl   # import into a fresh db"),
                "restore",
                ("fresh.db",),
                ("backup.jsonl",),
            ),
        ),
    ),
    BlockSpec(
        "docs/backup-and-recovery.md",
        "--db fresh.db --config engrava.yaml",
        "e2e506f047f9d5d2",
        snapshots=True,
        rows=(
            Row(
                (
                    "engrava --db fresh.db --config engrava.yaml restore -i backup.jsonl "
                    "--clear --re-embed"
                ),
                1,
                (
                    "Error: --re-embed requires an embedding provider, but none is "
                    "configured. Set top-level 'embeddings.provider' in engrava.yaml and "
                    "pass --config, or use --skip-embeddings instead."
                ),
                Reason.NEEDS_EMBEDDING_PROVIDER,
            ),
        ),
    ),
    BlockSpec(
        "docs/backup-and-recovery.md",
        "--service main",
        "948e46c9f5f3306c",
        snapshots=True,
        rows=(
            Row(
                (
                    "engrava --config engrava.yaml restore -i backup.jsonl --service main "
                    "--clear --re-embed"
                ),
                1,
                (
                    "Error: --re-embed requires an embedding provider, but none is "
                    "configured for service 'main'. Set 'embeddings.provider' in "
                    "engrava.yaml or use --skip-embeddings instead."
                ),
                Reason.NEEDS_EMBEDDING_PROVIDER,
            ),
        ),
    ),
    BlockSpec(
        "docs/backup-and-recovery.md",
        "engrava --db restored.db info",
        "8fb5881da6853ce5",
        snapshots=True,
        setup=(
            (
                "--db",
                "restored.db",
                "restore",
                "-i",
                "backup.jsonl",
            ),
        ),
        effects=(
            Effect(
                (
                    "engrava --db restored.db info     # reports counts; confirms the "
                    "schema is readable"
                ),
                "info",
                (
                    "restored.db",
                    "engrava.db",
                ),
            ),
        ),
    ),
    BlockSpec(
        "docs/cli.md",
        "export ENGRAVA_DB=/data/engrava.db",
        "260dda38a6b28d49",
        effects=(
            Effect(
                "engrava info                       # uses /data/engrava.db",
                "info",
                ("root/data/engrava.db",),
            ),
            Effect(
                "engrava --db other.db info         # flag overrides the env var",
                "info",
                ("other.db",),
            ),
        ),
    ),
    BlockSpec(
        "docs/cli.md",
        "engrava --no-extensions --help",
        "fd9e1eb543ebbaff",
        effects=(
            Effect(
                "ENGRAVA_DISABLE_EXTENSIONS=1 engrava --db memory.db info",
                "info",
                ("memory.db",),
            ),
        ),
    ),
    BlockSpec(
        "docs/cli.md",
        "engrava --db old.db gc",
        "54c7b93a0c0d205b",
        rows=(
            Row(
                "engrava --db old.db gc",
                1,
                (
                    "Database schema is at version 11; this engrava build's head version "
                    "is 22. Run 'engrava migrate' before running 'gc' on it."
                ),
                Reason.DEMONSTRATED_FAILURE,
            ),
        ),
        effects=(
            Effect(
                "engrava --db old.db gc",
                "gc-refused",
                ("old.db",),
            ),
        ),
    ),
    BlockSpec(
        "docs/cli.md",
        "engrava --db corrupt.sqlite info",
        "684c31f26fad5242",
        rows=(
            Row(
                "engrava --db corrupt.sqlite info",
                1,
                "info: corrupt.sqlite: unexpected DatabaseError: file is not a database",
                Reason.DEMONSTRATED_FAILURE,
            ),
        ),
    ),
    BlockSpec(
        "docs/cli.md",
        "Metrics schema version",
        "f1370c8c99d3960e",
        effects=(
            Effect(
                "engrava --db engrava.db info",
                "info",
                ("engrava.db",),
            ),
        ),
    ),
    BlockSpec(
        "docs/cli.md",
        "engrava --db engrava.db verify",
        "44ded3401225312c",
        variants=(("engrava.db", "journaled.db"),),
        effects=(
            Effect(
                "engrava --db engrava.db verify",
                "verify",
                ("engrava.db",),
            ),
            Effect(
                "engrava --db engrava.db --format json verify",
                "verify",
                ("engrava.db",),
            ),
        ),
    ),
    BlockSpec(
        "docs/cli.md",
        'engrava query "MQL"',
        "a67286c3347d4331",
        rows=(
            Row(
                'engrava query "MQL"',
                1,
                (
                    "Parse error: Unknown command: 'MQL'. Expected FIND, COUNT, SELECT, "
                    "CREATE, UPDATE, DELETE, INVALIDATE, or extension command."
                ),
                Reason.PLACEHOLDER_VALUE,
            ),
        ),
    ),
    BlockSpec(
        "docs/cli.md",
        "engrava query \"COUNT thoughts WHERE priority = 'P1'\"",
        "1d058cae11e99a29",
        seeds=(Seed("engrava.db", "t-100", "a thought the query changes"),),
    ),
    BlockSpec(
        "docs/cli.md",
        'engrava --db new.db remember "first thought"',
        "223d998b17e89bd2",
        start="empty",
        effects=(
            Effect(
                'engrava --db new.db remember "first thought"',
                "bound-thought",
                ("new.db",),
                (),
                (
                    "091aa106-fcc0-45a3-a19b-d335ad05ea45",
                    "first thought",
                ),
            ),
        ),
    ),
    BlockSpec(
        "docs/cli.md",
        'engrava --db missing.db recall "anything"',
        "48f8eddc7804794f",
        rows=(
            Row(
                'engrava --db missing.db recall "anything"',
                3,
                "Database not found: missing.db",
                Reason.ABSENT_PATH,
            ),
        ),
    ),
    BlockSpec(
        "docs/cli.md",
        'engrava --db my.db remember "User prefers concise answers"',
        "cad2f2ba4906848c",
        effects=(
            Effect(
                'engrava --db my.db remember "User prefers concise answers"',
                "remember",
                ("my.db",),
                (),
                ("User prefers concise answers",),
            ),
            Effect(
                (
                    'engrava --db my.db remember "Escalate the outage" --type REFLECTION '
                    "--priority P1"
                ),
                "remember",
                ("my.db",),
                (),
                ("Escalate the outage",),
            ),
            Effect(
                'echo "piped content" | engrava --db my.db remember -',
                "remember",
                ("my.db",),
                (),
                ("piped content",),
            ),
            Effect(
                ('engrava --db my.db remember "tagged" --meta topic=weather --meta lang=en'),
                "remember",
                ("my.db",),
                (),
                ("tagged",),
            ),
            Effect(
                (
                    'engrava --db my.db remember "same content twice" --dedup   # run '
                    "again: same id, no new row"
                ),
                "remember",
                ("my.db",),
                (),
                ("same content twice",),
            ),
        ),
    ),
    BlockSpec(
        "docs/cli.md",
        'engrava --db my.db recall "concise answers"',
        "90d2af2c5628133c",
        start="chain",
        chain_from=("docs/cli.md", '"User prefers concise answers"'),
        seeds=(Seed("my.db", "seed-untagged", "an untagged note that also mentions tagged"),),
        effects=(
            Effect(
                'engrava --db my.db recall "tagged" --filter topic=weather --top-k 5',
                "filtered-recall",
                ("my.db",),
                (),
                (
                    "tagged",
                    "seed-untagged",
                ),
            ),
        ),
    ),
    BlockSpec(
        "docs/cli.md",
        "--weight 0.8",
        "a18d37815083dac8",
        seeds=(
            Seed("my.db", "091aa106-fcc0-45a3-a19b-d335ad05ea45", "first linked thought"),
            Seed("my.db", "f4620859-3dfa-4f13-8d2e-d35df62dbba4", "second linked thought"),
        ),
    ),
    BlockSpec(
        "docs/cli.md",
        "engrava --db my.db link ghost-id",
        "66032cf5f32e7f56",
        rows=(
            Row(
                "engrava --db my.db link ghost-id some-real-id --type ASSOCIATED",
                4,
                ("link: from_thought_id 'ghost-id' does not reference an existing thought."),
                Reason.DEMONSTRATED_FAILURE,
            ),
        ),
    ),
    BlockSpec(
        "docs/cli.md",
        "--service tenant_a",
        "f07420d625ba0a9c",
        services_config=True,
        effects=(
            Effect(
                "engrava --db engrava.db snapshot -o backup.jsonl",
                "snapshot",
                ("engrava.db",),
                ("backup.jsonl",),
            ),
            Effect(
                ("engrava --db engrava.db snapshot               # -> engrava.snapshot.jsonl"),
                "snapshot",
                ("engrava.db",),
                ("engrava.snapshot.jsonl",),
            ),
            Effect(
                (
                    "engrava --db /data/engrava.db snapshot --service tenant_a   # -> "
                    "/data/tenant_a.snapshot.jsonl"
                ),
                "snapshot",
                ("root/data/tenant_a.db",),
                ("root/data/tenant_a.snapshot.jsonl",),
            ),
            Effect(
                (
                    "engrava --config engrava.yaml snapshot --service tenant_a   # "
                    "data_dir from config"
                ),
                "snapshot",
                ("services/tenant_a.db",),
                ("services/tenant_a.snapshot.jsonl",),
            ),
        ),
    ),
    BlockSpec(
        "docs/cli.md",
        "--skip-embeddings",
        "8b114559eacd4a60",
        snapshots=True,
        rows=(
            Row(
                (
                    "engrava --db fresh.db --config engrava.yaml restore -i backup.jsonl "
                    "--clear --re-embed"
                ),
                1,
                (
                    "Error: --re-embed requires an embedding provider, but none is "
                    "configured. Set top-level 'embeddings.provider' in engrava.yaml and "
                    "pass --config, or use --skip-embeddings instead."
                ),
                Reason.NEEDS_EMBEDDING_PROVIDER,
            ),
            Row(
                (
                    "engrava --config engrava.yaml restore -i backup.jsonl --service main "
                    "--clear --re-embed"
                ),
                1,
                (
                    "Error: --re-embed requires an embedding provider, but none is "
                    "configured for service 'main'. Set 'embeddings.provider' in "
                    "engrava.yaml or use --skip-embeddings instead."
                ),
                Reason.NEEDS_EMBEDDING_PROVIDER,
            ),
        ),
        effects=(
            Effect(
                "engrava --db fresh.db restore -i backup.jsonl",
                "restore",
                ("fresh.db",),
                ("backup.jsonl",),
            ),
        ),
    ),
    BlockSpec(
        "docs/cli.md",
        "engrava --db engrava.db gc --include-pinned",
        "b73f95a5b05e2eb4",
        effects=(
            Effect(
                (
                    "engrava --db engrava.db gc                 # delete ARCHIVED thoughts "
                    "+ their edges/embeddings/actions"
                ),
                "gc",
                ("engrava.db",),
            ),
        ),
    ),
    BlockSpec(
        "docs/cli.md",
        "engrava --db engrava.db migrate",
        "181721eff86a9f72",
    ),
    BlockSpec(
        "docs/cli.md",
        "engrava --db engrava.db export --status ACTIVE",
        "ef72d5726750f270",
        effects=(
            Effect(
                "engrava --db engrava.db export -o thoughts.json",
                "export",
                ("engrava.db",),
                ("thoughts.json",),
            ),
            Effect(
                "engrava --db engrava.db export --status ACTIVE",
                "export",
                ("engrava.db",),
                ("engrava.export.json",),
                ("ACTIVE",),
            ),
        ),
    ),
    BlockSpec(
        "docs/data-lifecycle.md",
        "engrava gc --expired",
        "c0a663f144fed3dc",
        effects=(
            Effect(
                ("engrava gc --expired            # run expiry cleanup (per ttl.strategy)"),
                "gc",
                ("engrava.db",),
            ),
        ),
    ),
    BlockSpec(
        "docs/known-limitations.md",
        "engrava --db engrava.db migrate",
        "181721eff86a9f72",
        variants=(("engrava.db", "v11-orphan.db"),),
        effects=(
            Effect(
                "engrava --db engrava.db migrate",
                "migrate",
                ("engrava.db",),
            ),
        ),
    ),
    BlockSpec(
        "docs/mindql.md",
        "# Find observations",
        "916606cf86fb1f79",
        seeds=(Seed("my.db", "t-100", "a thought the query changes"),),
        rows=(
            Row(
                (
                    "engrava --db my.db query \"DELETE THOUGHT 't-100' EXPECT REVISION "
                    "'rv1.token-from-a-read'\""
                ),
                1,
                (
                    "query: my.db: unexpected InvalidRevisionTokenError: Invalid revision "
                    "token: the payload cannot be decoded"
                ),
                Reason.PLACEHOLDER_VALUE,
            ),
        ),
    ),
    BlockSpec(
        "docs/observability.md",
        "engrava --db mydata.db --format json info",
        "34252993d6167770",
        effects=(
            Effect(
                "engrava --db mydata.db info",
                "info",
                ("mydata.db",),
            ),
            Effect(
                "engrava --db mydata.db --format json info",
                "info",
                ("mydata.db",),
            ),
        ),
    ),
    BlockSpec(
        "docs/quickstart.md",
        "# Database info",
        "c08d5752c2422f7b",
        effects=(
            Effect(
                "engrava --db my_thoughts.db info",
                "info",
                ("my_thoughts.db",),
            ),
            Effect(
                "engrava --db my_thoughts.db snapshot -o backup.jsonl",
                "snapshot",
                ("my_thoughts.db",),
                ("backup.jsonl",),
            ),
        ),
    ),
    BlockSpec(
        "docs/quickstart.md",
        "User prefers concise answers",
        "8a92598316bb84df",
        start="empty",
        effects=(
            Effect(
                'engrava --db my_thoughts.db remember "User prefers concise answers"',
                "bound-thought",
                ("my_thoughts.db",),
                (),
                (
                    "091aa106-fcc0-45a3-a19b-d335ad05ea45",
                    "User prefers concise answers",
                ),
            ),
            Effect(
                (
                    'engrava --db my_thoughts.db remember "User works in Berlin" --type '
                    "OBSERVATION --priority P2"
                ),
                "bound-thought",
                ("my_thoughts.db",),
                (),
                (
                    "f4620859-3dfa-4f13-8d2e-d35df62dbba4",
                    "User works in Berlin",
                ),
            ),
        ),
    ),
    BlockSpec(
        "docs/quickstart.md",
        "--type ASSOCIATED --weight 0.8",
        "d36453502aeced15",
        start="chain",
        chain_from=("docs/quickstart.md", '"User prefers concise answers"'),
        effects=(
            Effect(
                (
                    "engrava --db my_thoughts.db link 091aa106-fcc0-45a3-a19b-d335ad05ea45 "
                    "f4620859-3dfa-4f13-8d2e-d35df62dbba4 --type ASSOCIATED --weight 0.8"
                ),
                "bound-edge",
                ("my_thoughts.db",),
                (),
                (
                    "b190dc41-9c87-4a66-9291-d70974fd2342",
                    "091aa106-fcc0-45a3-a19b-d335ad05ea45",
                    "f4620859-3dfa-4f13-8d2e-d35df62dbba4",
                    "ASSOCIATED",
                    "0.8",
                ),
            ),
        ),
    ),
    BlockSpec(
        "docs/troubleshooting.md",
        "--db restored.db",
        "e2726041a1cce2dc",
        snapshots=True,
        rows=(
            Row(
                (
                    "engrava --db restored.db --config engrava.yaml restore   -i "
                    "backup.jsonl --clear --re-embed"
                ),
                1,
                (
                    "Error: --re-embed requires an embedding provider, but none is "
                    "configured. Set top-level 'embeddings.provider' in engrava.yaml and "
                    "pass --config, or use --skip-embeddings instead."
                ),
                Reason.NEEDS_EMBEDDING_PROVIDER,
            ),
        ),
    ),
    BlockSpec(
        "docs/troubleshooting.md",
        "--service main",
        "c148335cd99ef04d",
        snapshots=True,
        rows=(
            Row(
                (
                    "engrava --config engrava.yaml restore   --service main -i "
                    "backup.jsonl --clear --re-embed"
                ),
                1,
                (
                    "Error: --re-embed requires an embedding provider, but none is "
                    "configured for service 'main'. Set 'embeddings.provider' in "
                    "engrava.yaml or use --skip-embeddings instead."
                ),
                Reason.NEEDS_EMBEDDING_PROVIDER,
            ),
        ),
    ),
    BlockSpec(
        "docs/upgrade.md",
        "engrava --db my-data.db migrate",
        "5bc64fef83a75e8a",
        effects=(
            Effect(
                "engrava --db my-data.db info",
                "info",
                ("my-data.db",),
            ),
        ),
    ),
    BlockSpec(
        "docs/upgrade.md",
        "engrava --db new-old-version.db restore",
        "e8f9525f769d1380",
        effects=(
            Effect(
                "engrava --db my-data.db snapshot -o backup.snapshot.jsonl",
                "snapshot",
                ("my-data.db",),
                ("backup.snapshot.jsonl",),
            ),
            Effect(
                "engrava --db new-old-version.db restore -i backup.snapshot.jsonl",
                "restore",
                ("new-old-version.db",),
                ("backup.snapshot.jsonl",),
            ),
        ),
    ),
)

BLOCKS = discover_blocks(REPO_ROOT)
BLOCKS_BY_LOCATION = {block.location: block for block in BLOCKS}


@pytest.fixture(autouse=True)
def hermetic(tmp_path: Path) -> Iterator[RecordingTransport]:
    """Run every test of this module under the network guard, with a clean environment.

    Every ``ENGRAVA_*`` variable is removed and ``HOME`` is a temporary directory for the
    length of the test; a process group a test started is killed when the test ends.
    """
    with docs_test_environment(tmp_path) as transport:
        yield transport


# ---------------------------------------------------------------------------
# The registry matches the pages
# ---------------------------------------------------------------------------


def test_every_registry_row_names_a_block() -> None:
    """Each row's anchor matches exactly one discovered block."""
    resolve_specs(BLOCKS, SPECS)


def test_registry_digests_match_the_blocks() -> None:
    """A block edited since its row was written is named, with the digest to register."""
    problems = registry_digest_problems(BLOCKS, SPECS)
    assert not problems, "registered blocks were edited:\n" + "\n".join(problems)


def test_every_registered_line_exists_exactly_once() -> None:
    """A row or an effect names a line that is in its block, once."""
    for spec in SPECS:
        block = locate(BLOCKS, spec.rel, spec.anchor)
        texts = line_texts(block)
        for line in [row.line for row in spec.rows] + [effect.line for effect in spec.effects]:
            line_index(texts, line, block.location)


def test_the_run_covers_the_blocks_and_lines_the_tip_has() -> None:
    """36 blocks and 80 command lines, 75 of them invoking ``engrava``.

    Each count is the previous one with the old README's rows taken out and the new README's
    added: 35 - 1 + 2 blocks, 85 - 7 + 2 lines, 80 - 7 + 2 invocation lines. A line is an
    invocation when a segment of it runs engrava by the rule the grammar uses (the line
    ``export ENGRAVA_DB=/data/engrava.db`` names engrava and does not run it).
    """
    lines = [line for block in BLOCKS for line in line_texts(block)]
    assert len(BLOCKS) == EXPECTED_BLOCKS, f"{len(BLOCKS)} blocks, expected {EXPECTED_BLOCKS}"
    assert len(lines) == EXPECTED_LINES, f"{len(lines)} lines, expected {EXPECTED_LINES}"
    invocations = sum(line_invokes_engrava(line) for line in lines)
    assert invocations == EXPECTED_INVOCATION_LINES, (
        f"{invocations} invocation lines, expected {EXPECTED_INVOCATION_LINES}"
    )


def test_every_documented_line_passes_the_grammar(tmp_path: Path) -> None:
    """Each of the 80 documented lines is accepted by the narrow grammar, with no extra word.

    The grammar is the one in the module docstring of ``_docs_lines``, derived from these
    lines; the default allowance is the four words the pages use (``engrava``, ``echo``,
    ``export`` and ``uvx``, the last only as ``uvx --from engrava engrava``), so a documented
    line that needed more would be refused here.
    """
    sandbox = make_sandbox(tmp_path / "sandbox")
    accepted = 0
    for block in BLOCKS:
        texts = line_texts(block)
        prepared = prepare_lines(texts, sandbox, label=block.location)
        assert [line.text for line in prepared] == texts
        accepted += len(prepared)
    assert accepted == EXPECTED_LINES


@pytest.mark.parametrize("line", ["cd x", "printf x", "test -f x", "true", "false", "python -c 1"])
def test_a_word_no_page_uses_is_refused_unless_a_control_asks_for_it(
    tmp_path: Path, line: str
) -> None:
    """Control: a word that only a control uses must be asked for by name."""
    sandbox = make_sandbox(tmp_path / "sandbox")
    with pytest.raises(BlockRejectedError, match="is not one a documented line may run"):
        prepare_lines([line], sandbox, label="synthetic.md:1")
    prepare_lines([line], sandbox, label="synthetic.md:1", allowed_commands=WITH_PYTHON)


def test_the_line_marker_is_on_no_page() -> None:
    """The token the runner prints after each line is not program output a page shows."""
    for page in page_paths(REPO_ROOT):
        assert LINE_MARKER not in page.read_text(encoding="utf-8"), page


# ---------------------------------------------------------------------------
# Running the blocks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("location", list(BLOCKS_BY_LOCATION))
def test_documented_block_runs(docs_executor: BlockExecutor, location: str) -> None:
    """Every line of the block succeeds, or is its registered failure; its effects hold."""
    block = BLOCKS_BY_LOCATION[location]
    execution = docs_executor.execute(block)
    check_outcomes(location, execution.run, execution.spec.rows)
    bindings = docs_executor.bindings(block) if _needs_bindings(execution.spec) else None
    check_effects(location, execution.run, execution.spec, execution.texts, bindings)


_AWKWARD_ROOT = (
    "/srv/a root with 'quotes', $HOME, a \\ backslash, a \" and `ticks`, #1, ?, 50%/root/data/"
)


def test_the_mapped_prefix_is_one_shell_word_wherever_it_is_inserted(tmp_path: Path) -> None:
    """Unit test of the renderer: a root with spaces and every quoting character stays one word.

    The prefix is inserted bare, inside single quotes, inside double quotes and as a bare
    ``/data`` (a ``cd`` target), and a real ``bash``, started through the one process runner
    with a built environment, prints the words it read: each is the physical root with the rest
    of the operand unchanged, its traversal (``..``) included. The root also holds ``#``, ``?``
    and ``%``. The same words, read back by the escape-aware reader the check uses, are the
    ones the page's line validates to.
    """
    sandbox = Sandbox(tmp_path, ((("/data/"), _AWKWARD_ROOT),))
    text = '/data/engrava.db "/data/x y" \'/data/it\' /data /data/a/../b "a /data/b" # /data/c'
    mapped = _map_prefixes(text, sandbox)
    environment = build_environment(make_sandbox(tmp_path / "environment"))
    result = run_process(
        ["/usr/bin/bash", "--noprofile", "--norc", "-c", f"printf '%s\\n' {mapped}"],
        cwd=tmp_path,
        env=environment,
        timeout=30,
    )
    assert result.returncode == 0, result.output
    root = _AWKWARD_ROOT.rstrip("/")
    expected = [
        f"{root}/engrava.db",
        f"{root}/x y",
        f"{root}/it",
        root,
        f"{root}/a/../b",
        f"a {root}/b",
    ]
    assert result.output.splitlines() == expected
    assert [word for word, _operator in _rendered_words(mapped)] == expected
    assert _map_prefixes(text, sandbox, render=False).count(root) == 7


def test_a_quoted_operand_passes_the_check_under_a_root_with_a_quote(tmp_path: Path) -> None:
    """Control: ``'/data/marker.txt'`` is valid under a root such as ``docs run's boxes``.

    The renderer writes the quote of the root as ``'\\''`` inside the single quotes of the
    operand, which the suite's tokenizer cannot read (it raised an unterminated-quote error);
    the check reads the escape, finds the words it validated, and the shell writes the file into
    the mapped directory.
    """
    sandbox = synthetic_sandbox(tmp_path / "docs run's boxes")
    texts = [
        "export ENGRAVA_DB='/data/engrava.db'",
        f"python -c \"{_WRITE}\" '/data/marker.txt'",
        f'python -c "{_WRITE}" "/data/second marker.txt"',
    ]
    prepared = prepare_lines(texts, sandbox, label="synthetic.md:1", allowed_commands=WITH_PYTHON)
    assert [word for word, _op in _rendered_words(prepared[1].mapped)][-1].endswith(
        "/root/data/marker.txt"
    )
    run = run_synthetic(sandbox, texts)
    assert [line.exit_code for line in run.lines] == [0, 0, 0], run.raw
    data = sandbox.path / "root" / "data"
    assert (data / "marker.txt").exists()
    assert (data / "second marker.txt").exists()


#: The modules that start a process, and where. This suite starts every process through
#: ``run_process`` (a built environment, a new session, a registered process group). The others
#: predate it and are outside this change's file list: they run the repository's own example and
#: documentation code, or a pure ``git ls-files``, through helpers of their own.
_PROCESS_CALLS = {
    "tests/docs/_docs_sandbox.py": "run_process",
    "tests/docs/_promoted_blocks.py": "pre-existing: runs the promoted documentation blocks",
    "tests/docs/test_docs_examples_execute.py": "pre-existing: runs a documentation snippet",
    "tests/docs/test_docs_examples_imports.py": "pre-existing: runs an import probe",
    "tests/docs/test_docs_keyboard_characters.py": "pre-existing: a pure git ls-files",
    "tests/examples/test_quickstart_runs.py": "pre-existing: runs the shipped example script",
}


_SUBPROCESS_CALLS = {"run", "Popen", "call", "check_call", "check_output", "getoutput"}
_OS_CALLS = {"system", "popen", "fork"}


class _ProcessCalls(ast.NodeVisitor):
    """Collect the calls that start a process, with the function each is made in."""

    def __init__(self) -> None:
        self.stack = ["<module>"]
        self.found: list[tuple[int, str]] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef  # type: ignore[assignment]  # noqa: N815

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Attribute):
            owner = node.func.value.id if isinstance(node.func.value, ast.Name) else ""
            name = node.func.attr
            if (
                (owner == "subprocess" and name in _SUBPROCESS_CALLS)
                or (owner == "os" and (name in _OS_CALLS or name.startswith(("spawn", "exec"))))
                or name.startswith("create_subprocess")
            ):
                self.found.append((node.lineno, self.stack[-1]))
        self.generic_visit(node)


def _process_calls(path: Path) -> list[tuple[int, str]]:
    """Find the calls that start a process in a module, with the function each is made in."""
    visitor = _ProcessCalls()
    visitor.visit(ast.parse(path.read_text(encoding="utf-8")))
    return visitor.found


def test_no_module_starts_a_process_outside_the_one_runner() -> None:
    """Scan: ``subprocess.run``, ``Popen``, ``os.system`` and the like occur only where listed.

    A string payload that a control hands to the sandbox ``python`` is not a call. In
    ``_docs_sandbox`` the one call is in ``run_process``. A module that starts a process and is
    not listed fails, and so does a listed one that no longer does.
    """
    found: dict[str, list[tuple[int, str]]] = {}
    for path in sorted([*(REPO_ROOT / "tests" / "docs").glob("*.py")]) + sorted(
        (REPO_ROOT / "tests" / "examples").glob("*.py")
    ):
        calls = _process_calls(path)
        if calls:
            found[path.relative_to(REPO_ROOT).as_posix()] = calls
    assert sorted(found) == sorted(_PROCESS_CALLS), found
    assert [function for _line, function in found["tests/docs/_docs_sandbox.py"]] == ["run_process"]


def test_a_sandbox_path_with_a_colon_is_refused(tmp_path: Path) -> None:
    """Control: the one character a ``PATH`` entry cannot hold is refused at once."""
    with pytest.raises(ValueError, match="has a colon"):
        make_sandbox(tmp_path / "a:b")
    assert not (tmp_path / "a:b").exists()


def test_cd_and_the_working_directory_check_work_in_a_root_with_a_space_and_a_quote(
    tmp_path: Path,
) -> None:
    """Control: ``cd``, ``/data`` and the ``pwd -P`` check take a root like ``a b's box``.

    The check after a ``cd`` quotes the sandbox path into a ``case`` pattern, so a space or a
    quote in the root must not split it; ``cd /data`` lands in the mapped directory and a
    write there goes to the sandbox.
    """
    sandbox = synthetic_sandbox(tmp_path / "a b's #1? 50% box")
    (sandbox.path / "sub dir").mkdir()
    texts = [
        "cd /data",
        f'python -c "{_WRITE}" marker.txt',
        "cd ..",
        "cd ..",
        "cd sub dir",
    ]
    run = run_synthetic(sandbox, texts[:4])
    assert [line.exit_code for line in run.lines] == [0, 0, 0, 0], run.raw
    assert (sandbox.path / "root" / "data" / "marker.txt").exists()
    with pytest.raises(BlockRejectedError, match="one literal word"):
        run_synthetic(sandbox, [texts[-1]])


@pytest.mark.parametrize(
    "anchor",
    [
        "export ENGRAVA_DB=/data/engrava.db",
        "engrava --db engrava.db snapshot -o backup.jsonl",
        'echo "piped content"',
    ],
)
def test_a_documented_block_runs_in_a_sandbox_whose_path_has_a_space_and_a_quote(
    docs_template: Path, tmp_path: Path, anchor: str
) -> None:
    """Control: a root such as ``docs run's boxes`` breaks no line of the blocks using ``/data/``.

    The ``ENGRAVA_DB`` export and the ``snapshot`` into ``/data/`` both insert the physical prefix
    into the line, which must stay one shell word. The block that pipes a word into ``engrava``
    does too. The launchers, ``PYTHONPATH``, the ``pwd -P`` check and the recorders all take the
    same root. The blocks are found by their text, so a page edit that moves them breaks nothing.
    """
    base = tmp_path / "docs run's #456? 100% boxes"
    base.mkdir()
    executor = BlockExecutor(docs_template, base, BLOCKS, resolve_specs(BLOCKS, SPECS))
    try:
        block = locate(BLOCKS, "docs/cli.md", anchor)
        location = block.location
        execution = executor.execute(block)
        check_outcomes(location, execution.run, execution.spec.rows)
        bindings = executor.bindings(block) if _needs_bindings(execution.spec) else None
        check_effects(location, execution.run, execution.spec, execution.texts, bindings)
    finally:
        executor.cleanup()


def _needs_bindings(spec: BlockSpec) -> bool:
    return any(effect.kind.startswith("bound-") for effect in spec.effects)


def test_the_info_example_shows_the_versions_the_build_prints() -> None:
    """The comment under ``docs/cli.md``'s ``info`` example names the current versions."""
    block = locate(BLOCKS, "docs/cli.md", "Metrics schema version")
    check_info_comment(block.body)


def test_the_stale_info_comment_is_caught() -> None:
    """Control: the pre-correction line (metrics schema version 2) fails the comparison."""
    block = locate(BLOCKS, "docs/cli.md", "Metrics schema version")
    stale = block.body.replace("Metrics schema version: 3", "Metrics schema version: 2")
    assert stale != block.body
    with pytest.raises(AssertionError, match=r"\(2, \d+\)"):
        check_info_comment(stale)


# ---------------------------------------------------------------------------
# Controls: discovery, carry-over, outcome strictness
# ---------------------------------------------------------------------------


def _fail_message(caught: pytest.ExceptionInfo[AssertionError]) -> str:
    return str(caught.value)


def test_a_block_added_to_a_page_is_discovered_and_fails_as_an_unregistered_line(
    docs_template: Path, tmp_path: Path
) -> None:
    """Control: a scratch page with one more block, needing no registry entry, is run.

    Its line ``engrava --db nope.db recall x`` exits 3, and the block fails at the outcome
    assertion as an unregistered failing line, naming the block and the line.
    """
    root = copy_pages(tmp_path / "pages", ("docs/observability.md",))
    append_fence(root, "docs/observability.md", "bash", "engrava --db nope.db recall x")
    blocks = discover_blocks(root)
    added = [block for block in blocks if "nope.db" in block.body]
    assert len(added) == 1, "the added block was not discovered"
    executor = BlockExecutor(docs_template, tmp_path / "blocks", blocks, {})
    execution = executor.execute(added[0])
    with pytest.raises(AssertionError) as caught:
        check_outcomes(added[0].location, execution.run, execution.spec.rows)
    message = _fail_message(caught)
    assert "unregistered failing line" in message
    assert added[0].location in message
    assert "engrava --db nope.db recall x" in message
    assert "exited 3" in message


def test_cd_export_and_the_exit_status_carry_over_between_lines(tmp_path: Path) -> None:
    """Control: ``cd``, ``export`` and ``echo $?`` carry from one line to the next."""
    sandbox = synthetic_sandbox(tmp_path / "sandbox")
    (sandbox.path / "sub").mkdir()
    run = run_synthetic(
        sandbox,
        [
            "cd sub",
            "export ENGRAVA_DB=carried.db",
            "printf '%s\\n' \"$PWD\"",
            "printf '%s\\n' \"$ENGRAVA_DB\"",
            "false",
            "echo $?",
        ],
        allowed=SYNTHETIC_COMMANDS,
    )
    assert [line.exit_code for line in run.lines] == [0, 0, 0, 0, 1, 0]
    assert run.lines[2].output == f"{sandbox.path}/sub\n"
    assert run.lines[3].output == "carried.db\n"
    assert run.lines[5].output == "1\n"


_ABSENT = "engrava --db missing.db recall x"
_ABSENT_OUTPUT = "Database not found: missing.db"


def _absent_run(template: Path, tmp_path: Path) -> BlockRun:
    sandbox = synthetic_sandbox(tmp_path / "sandbox", template=template)
    return run_synthetic(sandbox, [_ABSENT, "engrava --db engrava.db info"])


@pytest.mark.parametrize(
    ("rows", "fragment"),
    [
        pytest.param(
            [
                Row(_ABSENT, 3, _ABSENT_OUTPUT, Reason.ABSENT_PATH),
                Row("engrava --db engrava.db info", 1, "Database: x", Reason.ABSENT_PATH),
            ],
            "succeeded",
            id="row-whose-line-succeeds",
        ),
        pytest.param(
            [Row(_ABSENT, 1, _ABSENT_OUTPUT, Reason.ABSENT_PATH)],
            "exited 3",
            id="wrong-exit-code",
        ),
        pytest.param(
            [Row(_ABSENT, 3, "Database not found: missing", Reason.ABSENT_PATH)],
            "did not print the registered line",
            id="output-is-a-proper-substring",
        ),
        pytest.param(
            [Row(_ABSENT, 3, _ABSENT_OUTPUT + " today", Reason.ABSENT_PATH)],
            "did not print the registered line",
            id="output-with-one-word-appended",
        ),
        pytest.param(
            [
                Row(_ABSENT, 3, _ABSENT_OUTPUT, Reason.ABSENT_PATH),
                Row("engrava --db gone.db info", 1, "x", Reason.ABSENT_PATH),
            ],
            "no longer exist",
            id="row-for-a-line-that-is-gone",
        ),
        pytest.param([], "unregistered failing line", id="unregistered-failing-line"),
    ],
)
def test_the_outcome_assertion_is_strict(
    docs_template: Path, tmp_path: Path, rows: list[Row], fragment: str
) -> None:
    """Control: each way a registry row can be wrong fails at the outcome assertion.

    The failure names the block and, except for a row whose line is gone, the line.
    """
    run = _absent_run(docs_template, tmp_path)
    with pytest.raises(AssertionError) as caught:
        check_outcomes("synthetic.md:1", run, rows)
    message = _fail_message(caught)
    assert fragment in message
    assert message.startswith("synthetic.md:1")


def test_the_two_provider_refusals_are_matched_to_their_own_lines(
    docs_executor: BlockExecutor,
) -> None:
    """Control: with the registered output lines of ``docs/cli.md:837`` swapped, both fail.

    Each line's output is matched to that line, not searched for in the whole block.
    """
    block = locate(BLOCKS, "docs/cli.md", "--skip-embeddings")
    execution = docs_executor.execute(block)
    first, second = execution.spec.rows
    for swapped in (
        (replace(first, output=second.output), second),
        (first, replace(second, output=first.output)),
    ):
        with pytest.raises(AssertionError, match="did not print the registered line"):
            check_outcomes(block.location, execution.run, swapped)


def test_a_block_whose_digest_moved_fails_at_the_digest_assertion(tmp_path: Path) -> None:
    """Control: an edit to a registered block is reported by block, with the new digest."""
    spec = next(spec for spec in SPECS if spec.rel == "docs/observability.md")
    root = copy_pages(tmp_path / "pages", ("docs/observability.md",))
    edit_page(
        root, "docs/observability.md", "engrava --db mydata.db info", "engrava --db other.db info"
    )
    problems = registry_digest_problems(discover_blocks(root), [spec])
    assert len(problems) == 1
    assert "docs/observability.md:68" in problems[0]
    assert "registered digest" in problems[0]


# ---------------------------------------------------------------------------
# Controls: a hermetic, bounded run
# ---------------------------------------------------------------------------

_WRITE = "import sys; open(sys.argv[1], 'w').write('x')"
_PRINT_UNSET = "printf '%s' \"${{{}-unset}}\""


_DISPOSABLE_PREFIX = "/docs-ctrl-prefix/data/"


def test_a_block_writes_only_inside_its_sandbox(tmp_path: Path) -> None:
    """Control: three markers, one under a mapped prefix, all land in the sandbox.

    The mapped prefix is a directory that does not exist and that a user cannot create, spelled
    with nothing a shell reads, whatever the scratch directory is called, so a runner that did
    not map it would fail to write and nothing real would be touched. The sandbox is under a
    directory with a space in its name. The third marker, the one under the prefix, is asserted
    first.
    """
    if os.geteuid() == 0 or Path(_DISPOSABLE_PREFIX).parent.exists():
        pytest.skip("the disposable prefix could be created on this host")
    sandbox = synthetic_sandbox(
        tmp_path / "docs run" / "sandbox", mapped={_DISPOSABLE_PREFIX: "root/ctrl"}
    )
    run = run_synthetic(
        sandbox,
        [
            "python -c \"open('marker.txt', 'w').write('x')\"",
            f'python -c "{_WRITE}" ~/marker2.txt',
            f'python -c "{_WRITE}" {_DISPOSABLE_PREFIX}marker3.txt',
        ],
    )
    assert (sandbox.path / "root" / "ctrl" / "marker3.txt").exists(), run.raw
    assert [line.exit_code for line in run.lines] == [0, 0, 0], run.raw
    assert (sandbox.path / "marker.txt").exists()
    assert (sandbox.home / "marker2.txt").exists()
    assert not Path(_DISPOSABLE_PREFIX).parent.exists()


def test_a_cd_to_a_mapped_directory_runs_in_the_directory_the_preflight_approved(
    tmp_path: Path,
) -> None:
    """Control: ``cd /data`` is emitted as the mapped directory, and a later write lands there.

    The preflight validated the mapped directory, so the line that runs names it too; a bare
    ``/data`` (no trailing slash) is mapped like ``/data/engrava.db``.
    """
    sandbox = synthetic_sandbox(tmp_path / "sandbox")
    texts = ["cd /data", f'python -c "{_WRITE}" marker.txt']
    prepared = prepare_lines(texts, sandbox, label="synthetic.md:1", allowed_commands=WITH_PYTHON)
    assert prepared[0].mapped == f"cd {shlex.quote(f'{sandbox.path}/root/data')}"
    run = run_synthetic(sandbox, texts)
    assert [line.exit_code for line in run.lines] == [0, 0], run.raw
    assert (sandbox.path / "root" / "data" / "marker.txt").exists()
    assert not (sandbox.path / "marker.txt").exists()


def test_a_cd_is_emitted_as_the_documented_operand_and_bash_resolves_it(tmp_path: Path) -> None:
    """Control: ``cd alias`` runs as written; Bash follows the link to a directory with a space.

    Nothing but the ``/data/`` prefix is rewritten, so the shell applies its own rules to the
    operand. The link leads to a directory inside the sandbox, so ``pwd -P`` passes the check
    after the ``cd`` and a write lands in the real directory.
    """
    sandbox = synthetic_sandbox(tmp_path / "sandbox")
    real = sandbox.path / "real dir"
    real.mkdir()
    (sandbox.path / "alias").symlink_to(real)
    texts = ["cd alias", f'python -c "{_WRITE}" marker.txt']
    prepared = prepare_lines(texts, sandbox, label="synthetic.md:1", allowed_commands=WITH_PYTHON)
    assert prepared[0].mapped == "cd alias"
    run = run_synthetic(sandbox, texts)
    assert [line.exit_code for line in run.lines] == [0, 0], run.raw
    assert (real / "marker.txt").exists()
    assert not (sandbox.path / "marker.txt").exists()


def test_a_cd_that_cancels_a_missing_directory_fails_and_stops_the_block(tmp_path: Path) -> None:
    """Control: ``cd absent/..`` fails as it does in a terminal, and later lines do not run.

    A rewriter that resolved the operand would erase the missing component and succeed. The
    operand is run as written, so Bash fails, the script ends at the line's marker, and the
    outcome check fails on the lines that did not run. The exit status, the observable effect,
    is asserted before the text of the emitted line.
    """
    sandbox = synthetic_sandbox(tmp_path / "sandbox")
    texts = ["cd absent/..", f'python -c "{_WRITE}" marker.txt']
    run = run_synthetic(sandbox, texts)
    assert run.lines[0].exit_code != 0, run.raw
    assert len(run.lines) == 1
    assert not (sandbox.path / "marker.txt").exists()
    with pytest.raises(AssertionError, match=r"synthetic\.md:1: the block stopped after line 1"):
        check_outcomes("synthetic.md:1", run, [Row("cd absent/..", 1, "x", Reason.ABSENT_PATH)])
    prepared = prepare_lines(texts, sandbox, label="synthetic.md:1", allowed_commands=WITH_PYTHON)
    assert prepared[0].mapped == "cd absent/.."


def test_a_cd_through_a_link_that_leaves_the_sandbox_ends_the_block_with_status_97(
    tmp_path: Path,
) -> None:
    """Control: after a ``cd`` that lands outside, ``pwd -P`` ends the block with status 97.

    The check passes while the link points inside; the link is then pointed outside, so Bash
    follows it and the runtime check, not the static one, is what stops the block. The later
    write does not run, and the message names the directory.
    """
    sandbox = synthetic_sandbox(tmp_path / "sandbox")
    inside, outside = sandbox.path / "inside", tmp_path / "outside"
    inside.mkdir()
    outside.mkdir()
    link = sandbox.path / "link"
    link.symlink_to(inside)
    texts = ["cd link", f'python -c "{_WRITE}" marker.txt']
    prepared = prepare_lines(texts, sandbox, label="synthetic.md:1", allowed_commands=WITH_PYTHON)
    link.unlink()
    link.symlink_to(outside)
    run = run_lines(sandbox, prepared, label="synthetic.md:1")
    assert [line.exit_code for line in run.lines] == [97], run.raw
    assert f"the working directory after cd is outside the sandbox: {outside}" in run.raw
    assert not (outside / "marker.txt").exists()
    assert not (sandbox.path / "marker.txt").exists()


def test_a_failed_cd_stops_the_block_before_the_next_line_runs(tmp_path: Path) -> None:
    """Control: after ``cd missing-dir`` fails, the write does not run, and the outcome check fails.

    Bash stays in the old directory when a ``cd`` fails, while the preflight had moved on; the
    script now ends there, with the line's marker and its nonzero status.
    """
    sandbox = synthetic_sandbox(tmp_path / "sandbox")
    run = run_synthetic(sandbox, ["cd missing-dir", f'python -c "{_WRITE}" marker.txt'])
    assert len(run.lines) == 1
    assert run.lines[0].exit_code != 0
    assert not (sandbox.path / "marker.txt").exists()
    assert not (sandbox.path / "missing-dir").exists()
    with pytest.raises(AssertionError, match=r"synthetic\.md:1: the block stopped after line 1"):
        check_outcomes("synthetic.md:1", run, [Row("cd missing-dir", 1, "x", Reason.ABSENT_PATH)])


def test_a_line_naming_an_unmapped_absolute_path_fails_before_it_runs(tmp_path: Path) -> None:
    """Control: an absolute path under no mapped prefix is refused, and nothing runs."""
    sandbox = synthetic_sandbox(tmp_path / "sandbox")
    outside = tmp_path / "outside.txt"
    with pytest.raises(BlockRejectedError, match="under no mapped prefix"):
        run_synthetic(sandbox, [f'python -c "{_WRITE}" {shlex.quote(str(outside))}'])
    assert not outside.exists()
    assert not (sandbox.support / "block.sh").exists()


@pytest.mark.parametrize(
    ("line", "fragment"),
    [
        pytest.param('export PATH="$PWD/bin"', "assignment to PATH", id="export-path"),
        pytest.param('PYTHONPATH="$PWD" engrava info', "assignment to PYTHONPATH", id="pythonpath"),
        pytest.param(
            "ENGRAVA_DISABLE_EXTENSIONS=0 engrava --help", "may only be set to 1", id="extensions-0"
        ),
    ],
)
def test_an_assignment_other_than_the_documented_ones_fails_before_it_runs(
    tmp_path: Path, line: str, fragment: str
) -> None:
    """Control: ``PATH``, ``PYTHONPATH`` and another value of the extensions switch are refused.

    Each value stays inside the sandbox. The value check belongs to the extensions switch alone,
    so the check of the assignment's name is the only one that rejects ``PYTHONPATH``.
    """
    sandbox = synthetic_sandbox(tmp_path / "sandbox")
    with pytest.raises(BlockRejectedError, match=fragment):
        run_synthetic(sandbox, [line], allowed=SYNTHETIC_COMMANDS)
    assert not (sandbox.support / "block.sh").exists()


def _refusal(sandbox: Sandbox, lines: list[str]) -> BlockRejectedError | None:
    """Run lines through the preflight and the runner; return the refusal, or ``None``."""
    try:
        run_synthetic(sandbox, lines, allowed=SYNTHETIC_COMMANDS)
    except BlockRejectedError as exc:
        return exc
    return None


@pytest.mark.parametrize(
    ("lines", "fragment"),
    [
        pytest.param(
            ["export ENGRAVA_DB=../x.db", "engrava info"], "outside the sandbox", id="exported-db"
        ),
        pytest.param(["engrava --db=../x.db info"], "outside the sandbox", id="joined-db-option"),
        pytest.param(["cd ..", "engrava --db x.db info"], "outside the sandbox", id="cd-out"),
        pytest.param(
            ["cd a/b", "export ENGRAVA_DB=../../x.db", "cd ..", "cd ..", "engrava info"],
            "outside the sandbox",
            id="database-path-resolved-at-use",
        ),
        pytest.param(["engrava --db ../outside.db info"], "outside the sandbox", id="relative"),
        pytest.param(["engrava --db $DB info"], "shell expansion", id="variable-in-a-path"),
        pytest.param(['engrava --db "x$DB.db" info'], "shell expansion", id="joined-variable"),
        pytest.param(["engrava --db x*.db info"], "shell expansion", id="glob-in-a-path"),
        pytest.param(["export ENGRAVA_DB=$HOME/x.db"], "shell expansion", id="variable-assigned"),
        pytest.param(["cd ~other"], "one literal word", id="other-users-home"),
        pytest.param(
            ["! cd missing-dir", "echo later"], "not one a documented line", id="negated-cd"
        ),
        pytest.param(['cd "/da"ta'], "one literal word", id="cd-with-a-split-prefix"),
        pytest.param(["cd -- x"], "one literal word", id="cd-double-dash"),
        pytest.param(["cd -P x"], "one literal word", id="cd-option"),
        pytest.param(["cd"], "one literal word", id="cd-without-a-word"),
        pytest.param(["cd a b"], "one literal word", id="cd-two-words"),
        pytest.param(["cd 'a'"], "one literal word", id="cd-quoted"),
        pytest.param(["cd $HOME"], "one literal word", id="cd-variable"),
        pytest.param(["cd a*"], "one literal word", id="cd-glob"),
        pytest.param(
            ["ENGRAVA_DISABLE_EXTENSIONS=1 cd x"],
            "assignment before cd",
            id="cd-prefixed",
        ),
        pytest.param(["cd a\\ b"], "backslash", id="cd-escaped-space"),
        pytest.param(
            ['engrava --db "/da"ta/x.db info'], "other words than the validated", id="split-prefix"
        ),
        pytest.param(
            ['export ENGRAVA_DB="/da"ta/x.db'],
            "other words than the validated",
            id="split-prefix-export",
        ),
        pytest.param(["engrava --db a\\ b.db info"], "backslash", id="escaped-space-in-a-path"),
        pytest.param(["engrava --db \\.\\./x.db info"], "backslash", id="escaped-dots"),
        pytest.param(["engrava export $'\\x2fetc\\x2fx'"], "ANSI-C", id="ansi-c-quoting"),
        pytest.param(["false && cd .."], "more than one segment", id="conditional-cd"),
        pytest.param(["true || cd sub"], "more than one segment", id="or-cd"),
        pytest.param(["engrava --db engrava.db info | cd .."], "a pipeline is only", id="piped-cd"),
        pytest.param(
            ["true && export ENGRAVA_DB=x.db"], "more than one segment", id="conditional-export"
        ),
        pytest.param(["printf -v X '%s' y"], "printf -v", id="printf-v"),
        # The echo forms are refused by the echo grammar as well; the engrava ones are an
        # admitted command with the stand-in inside an argument, which only the
        # nested-command check refuses, so without it the stand-in runs.
        pytest.param(
            ['echo "$(curl -s http://127.0.0.1:9)"'],
            "substitution|echo is only",
            id="nested-command",
        ),
        pytest.param(['echo "$(curl)"'], "substitution|echo is only", id="nested-command-echo"),
        pytest.param(["echo `curl`"], "substitution|echo is only", id="backtick-command-echo"),
        pytest.param(
            ['engrava --db engrava.db remember "$(curl)"'],
            "substitution",
            id="nested-command-in-engrava",
        ),
        pytest.param(
            ['engrava --db engrava.db remember "`curl`"'],
            "substitution",
            id="backtick-command-in-engrava",
        ),
        pytest.param(
            ['ENGRAVA_DISABLE_EXTENSIONS=1 engrava --db engrava.db recall "$(curl)"'],
            "substitution",
            id="nested-command-after-an-assignment",
        ),
        # The grammar: forms the pages do not use are refused, not predicted.
        pytest.param(["engrava snapshot -oreport.jsonl"], "short option", id="attached-short-o"),
        pytest.param(["engrava restore -ireport.jsonl"], "short option", id="attached-short-i"),
        pytest.param(
            ["engrava snapshot -o../x.jsonl"], "short option", id="attached-short-outside"
        ),
        pytest.param(["engrava -h"], "short option", id="other-short-option"),
        pytest.param(
            ["engrava snapshot --out=../x.jsonl"], "outside the sandbox", id="other-long-joined"
        ),
        pytest.param(
            ["echo x | engrava --db ../x.db info"], "outside the sandbox", id="pipeline-consumer"
        ),
        pytest.param(["engrava snapshot -o"], "needs a separate value", id="short-without-value"),
        pytest.param(
            ["engrava snapshot -o --clear"], "needs a separate value", id="short-then-option"
        ),
        pytest.param(["engrava --db"], "needs a separate value", id="long-path-without-value"),
        pytest.param(
            ["engrava --db=../x.db info"], "outside the sandbox", id="long-joined-outside"
        ),
        pytest.param(["engrava -- info"], "'--name'", id="double-dash"),
        pytest.param(["engrava --Bad info"], "'--name'", id="long-option-capitals"),
        pytest.param(
            ["ENGRAVA_DB=two.db ENGRAVA_DISABLE_EXTENSIONS=1 engrava info"],
            "assignment to ENGRAVA_DB",
            id="assignment-list",
        ),
        pytest.param(
            ["ENGRAVA_DISABLE_EXTENSIONS=1 ENGRAVA_DISABLE_EXTENSIONS=1 engrava info"],
            "only one assignment",
            id="two-assignments",
        ),
        pytest.param(
            ["ENGRAVA_DISABLE_EXTENSIONS=1"],
            "only one assignment|not one a documented line may run",
            id="assignment-alone",
        ),
        pytest.param(
            ["ENGRAVA_DISABLE_EXTENSIONS=1 export ENGRAVA_DB=x.db"],
            "assignment before export",
            id="assignment-before-export",
        ),
        pytest.param(
            ["export ENGRAVA_DB=a.db ENGRAVA_DISABLE_EXTENSIONS=1"],
            "export takes exactly one",
            id="export-list",
        ),
        pytest.param(["export ENGRAVA_DB"], "export takes exactly one", id="export-bare-name"),
        pytest.param(["echo hello"], "echo is only", id="echo-text"),
        pytest.param(["echo $? $?"], "echo is only", id="echo-two-words"),
        pytest.param(["echo -n x | engrava info"], "a pipeline is only", id="echo-option-pipe"),
        pytest.param(["echo a b | engrava info"], "a pipeline is only", id="echo-two-words-pipe"),
        pytest.param(["engrava info > /dev/null"], "does not tokenise", id="redirect-devnull"),
        pytest.param(["engrava info >out.txt"], "does not tokenise", id="redirect-file"),
        pytest.param(["engrava info 2>&1"], "does not tokenise", id="redirect-stderr"),
        pytest.param(["engrava info && engrava info"], "more than one segment", id="and-list"),
        pytest.param(["engrava info; engrava info"], "more than one segment", id="semicolon-list"),
        pytest.param(["engrava info &"], "more than one segment", id="background"),
        pytest.param(["engrava info | engrava info"], "a pipeline is only", id="engrava-pipe"),
        pytest.param(["! engrava info"], "not one a documented line", id="negated-engrava"),
    ],
)
def test_a_path_assignment_or_nested_command_that_leaves_the_sandbox_fails_before_it_runs(
    tmp_path: Path, lines: list[str], fragment: str
) -> None:
    """Control: paths that leave the sandbox, ``printf -v`` and a nested command are refused.

    The ``curl`` stand-in's marker is checked first, so a line that was run, and not refused,
    is reported as such even if some other check refuses its operand. The ``echo`` cases are
    refused by the ``echo`` grammar whether or not the nested-command check is there, so they
    do not show that check. The ``engrava`` cases put the stand-in in an argument of an
    otherwise admitted command: only the nested-command check refuses them, so without it the
    shell runs the stand-in and its marker appears.
    """
    sandbox = synthetic_sandbox(tmp_path / "sandbox")
    marker = write_curl_standin(sandbox)
    refusal = _refusal(sandbox, lines)
    assert not marker.exists(), "the curl stand-in ran: the line was not refused before it ran"
    assert refusal is not None, "the line was not refused"
    assert re.search(fragment, str(refusal)), str(refusal)
    assert not (sandbox.support / "block.sh").exists()


def test_a_path_through_a_symbolic_link_is_resolved(tmp_path: Path) -> None:
    """Control: a link inside the sandbox that points out of it is followed, not read as inside."""
    sandbox = synthetic_sandbox(tmp_path / "sandbox")
    (sandbox.path / "link").symlink_to(tmp_path)
    with pytest.raises(BlockRejectedError, match="outside the sandbox"):
        run_synthetic(sandbox, ["engrava --db link/x.db info"], allowed=SYNTHETIC_COMMANDS)
    assert not (sandbox.support / "block.sh").exists()


@pytest.mark.parametrize(
    ("line", "fragment"),
    [
        pytest.param(
            "curl -d x http://127.0.0.1:9",
            "is not one a documented line may run",
            id="first-segment",
        ),
        pytest.param(
            "engrava --db engrava.db info | curl -d @- http://127.0.0.1:9",
            "a pipeline is only",
            id="piped",
        ),
        pytest.param(
            "echo x | curl -d @- http://127.0.0.1:9", "a pipeline is only", id="echo-piped"
        ),
        pytest.param("echo x | curl", "a pipeline is only", id="echo-piped-bare"),
    ],
)
def test_a_line_that_starts_another_program_fails_before_it_runs(
    docs_template: Path, tmp_path: Path, line: str, fragment: str
) -> None:
    """Control: ``curl`` at the start of a line, or of a later pipeline segment, is refused."""
    sandbox = synthetic_sandbox(tmp_path / "sandbox", template=docs_template)
    marker = write_curl_standin(sandbox)
    refusal = _refusal(sandbox, [line])
    assert not marker.exists(), "the curl stand-in ran: the line was not refused before it ran"
    assert refusal is not None, "the line was not refused"
    assert fragment in str(refusal)
    assert not (sandbox.support / "block.sh").exists()


@pytest.mark.parametrize(
    ("line", "fragment"),
    [
        pytest.param(
            "uvx --from engrava other-exe --db x.db info",
            "the command word 'uvx' is not one a documented line may run",
            id="other-executable",
        ),
        pytest.param(
            "uvx --from other engrava --db x.db info",
            "the command word 'uvx' is not one a documented line may run",
            id="other-package",
        ),
        pytest.param(
            "uvx engrava --db x.db info",
            "the command word 'uvx' is not one a documented line may run",
            id="no-from",
        ),
        pytest.param(
            "uvx engrava-mcp",
            "the command word 'uvx' is not one a documented line may run",
            id="the-mcp-server",
        ),
        pytest.param(
            "ENGRAVA_DISABLE_EXTENSIONS=1 uvx --from other engrava --db x.db info",
            "the command word 'uvx' is not one a documented line may run",
            id="assignment-then-other-package",
        ),
        pytest.param(
            "echo x | uvx --from other engrava --db x.db remember -",
            "a pipeline is only",
            id="pipeline-other-package",
        ),
        pytest.param(
            "uvx --from engrava engrava --db ../x.db info",
            "outside the sandbox",
            id="path-outside-the-sandbox",
        ),
    ],
)
def test_a_uvx_line_other_than_the_launcher_form_fails_before_anything_runs(
    tmp_path: Path, line: str, fragment: str
) -> None:
    """Control: only ``uvx --from engrava engrava ARGS`` runs; the rest fails before ``block.sh``.

    The refusal is the grammar's, with the wording a refused command word already has; the
    arguments of the accepted form are checked as for a line that starts with ``engrava``.
    """
    sandbox = synthetic_sandbox(tmp_path / "sandbox")
    refusal = _refusal(sandbox, [line])
    assert refusal is not None, "the line was not refused"
    assert fragment in str(refusal)
    assert not (sandbox.support / "block.sh").exists()


@pytest.mark.parametrize(
    ("words", "expected"),
    [
        pytest.param(("engrava", "info"), ["info"], id="bare-tuple"),
        pytest.param(["engrava", "info"], ["info"], id="bare-list"),
        pytest.param(("engrava",), [], id="bare-alone"),
        pytest.param(
            ("uvx", "--from", "engrava", "engrava", "info"), ["info"], id="launcher-tuple"
        ),
        pytest.param(("uvx", "--from", "other", "engrava", "info"), None, id="other-package"),
        pytest.param((), None, id="empty"),
    ],
)
def test_engrava_arguments_reads_a_sequence_of_either_kind(
    words: tuple[str, ...] | list[str], expected: list[str] | None
) -> None:
    """Control: the words after the command are found for a tuple as for a list."""
    assert engrava_arguments(words) == expected


@pytest.mark.parametrize(
    "line",
    [
        pytest.param(
            "uvx --from engrava\u00a0engrava --db x.db info", id="between-the-engrava-words"
        ),
        pytest.param("\u00a0engrava --db x.db info", id="before-the-command-word"),
    ],
)
def test_a_no_break_space_is_part_of_a_word_as_bash_reads_it(tmp_path: Path, line: str) -> None:
    """Control: Bash splits words on spaces and tabs only, so these lines are not engrava's.

    Bash passes ``engrava\u00a0engrava`` to ``--from`` as one word and looks for a command
    named ``\u00a0engrava``. The static checker does not read either line as an invocation,
    and the grammar refuses it before ``block.sh`` is written.
    """
    block = _synthetic_block(line)
    assert not block_has_invocation(block)
    sandbox = synthetic_sandbox(tmp_path / "sandbox")
    with pytest.raises(BlockRejectedError, match="is not one a documented line may run"):
        prepare_lines([line], sandbox, label="synthetic.md:1")
    assert not (sandbox.support / "block.sh").exists()


@pytest.mark.parametrize("dollar", [pytest.param("$", id="alone"), pytest.param("$\t", id="tab")])
def test_a_dollar_line_in_an_ordinary_block_reaches_the_grammar_and_is_refused(
    tmp_path: Path, dollar: str
) -> None:
    """Control: an ordinary block has no prompt, so a ``$`` line is a command, not dropped.

    Bash runs it and fails (``$: command not found``); the grammar refuses it before
    ``block.sh`` is written.
    """
    block = _synthetic_block(f"engrava --db x.db info\n{dollar}")
    texts = line_texts(block)
    assert texts == ["engrava --db x.db info", dollar]
    sandbox = synthetic_sandbox(tmp_path / "sandbox")
    with pytest.raises(BlockRejectedError, match="the command word '\\$' is not one"):
        prepare_lines(texts, sandbox, label="synthetic.md:1")
    assert not (sandbox.support / "block.sh").exists()


def test_an_empty_prompt_in_a_transcript_is_refused() -> None:
    """Control: ``$ `` with no command in a transcript is refused, not read as nothing typed."""
    block = _synthetic_block("$ engrava --db x.db info\nok\n$ ")
    with pytest.raises(AssertionError, match="a prompt with no command"):
        line_texts(block)


def test_a_line_that_names_a_uvx_package_in_the_default_allowance_is_refused(
    tmp_path: Path,
) -> None:
    """Control: ``uvx engrava --db x.db info`` is refused by the default allowance."""
    sandbox = synthetic_sandbox(tmp_path / "sandbox")
    with pytest.raises(BlockRejectedError, match="the command word 'uvx' is not one"):
        prepare_lines(["uvx engrava --db x.db info"], sandbox, label="synthetic.md:1")
    assert not (sandbox.support / "block.sh").exists()
    prepare_lines(["uvx --from engrava engrava --db x.db info"], sandbox, label="synthetic.md:1")


@pytest.mark.parametrize(
    "line",
    [
        pytest.param(
            'echo "piped content" | uvx --from engrava engrava --db my.db remember -',
            id="pipeline-consumer",
        ),
        pytest.param(
            "ENGRAVA_DISABLE_EXTENSIONS=1 uvx --from engrava engrava --db memory.db info",
            id="leading-assignment",
        ),
    ],
)
def test_the_launcher_form_is_accepted_where_the_grammar_accepts_engrava(
    docs_template: Path, tmp_path: Path, line: str
) -> None:
    """Control: wrapped versions of ``docs/cli.md``'s pipeline and assignment lines run.

    They are the lines of ``docs/cli.md`` that pipe into ``engrava`` and that put an
    assignment before it, written with the README's launcher. Both pass the grammar and
    succeed.
    """
    sandbox = synthetic_sandbox(tmp_path / "sandbox", template=docs_template)
    run = run_synthetic(sandbox, [line])
    assert [result.exit_code for result in run.lines] == [0], run.raw


def test_the_uvx_launcher_runs_only_the_exact_form(docs_template: Path, tmp_path: Path) -> None:
    """Control: ``bin/uvx --from other engrava info`` exits non-zero and runs nothing.

    The accepted form runs the sandbox's own ``engrava`` launcher by its quoted absolute path
    (no ``PATH`` lookup); every other first-three-arguments form prints a refusal to stderr.
    """
    sandbox = synthetic_sandbox(tmp_path / "sandbox", template=docs_template)
    launcher = sandbox.bin_dir / "uvx"
    text = launcher.read_text(encoding="utf-8")
    assert f"exec {shlex.quote(str(sandbox.bin_dir / 'engrava'))} " in text
    assert "exec engrava" not in text
    environment = build_environment(sandbox)
    for arguments in (
        ["--from", "other", "engrava", "--db", "x.db", "info"],
        ["--from", "engrava", "other-exe", "--db", "x.db", "info"],
        ["engrava", "--db", "x.db", "info"],
        ["--from", "engrava"],
        [],
    ):
        result = run_process(
            [str(launcher), *arguments], cwd=sandbox.path, env=environment, merge_stderr=False
        )
        assert result.returncode != 0, arguments
        assert "refused" in result.stderr, (arguments, result.stderr)
        assert result.output == "", (arguments, result.output)
        assert not (sandbox.path / "x.db").exists(), arguments
    accepted = run_process(
        [str(launcher), "--from", "engrava", "engrava", "--db", "engrava.db", "info"],
        cwd=sandbox.path,
        env=environment,
        merge_stderr=False,
    )
    assert accepted.returncode == 0, accepted.stderr
    assert "Database:" in accepted.output


def test_the_environment_is_built_and_not_inherited(
    docs_template: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Control: no variable of the test process reaches a block.

    ``ENGRAVA_DB`` and ``ENGRAVA_CONFIG`` set in the test process change no result, an
    unrelated sentinel prints ``unset``, and an ``ENGRAVA_*`` sentinel is absent.
    """
    monkeypatch.setenv("ENGRAVA_DB", str(tmp_path / "elsewhere.db"))
    monkeypatch.setenv("ENGRAVA_CONFIG", str(tmp_path / "missing.yaml"))
    monkeypatch.setenv("DOCS_TEST_SENTINEL", "leaked")
    monkeypatch.setenv("ENGRAVA_DOCS_TEST_SENTINEL", "leaked")
    sandbox = synthetic_sandbox(tmp_path / "sandbox", template=docs_template)
    run = run_synthetic(
        sandbox,
        [
            "engrava info",
            _PRINT_UNSET.format("DOCS_TEST_SENTINEL"),
            _PRINT_UNSET.format("ENGRAVA_DOCS_TEST_SENTINEL"),
        ],
        allowed=SYNTHETIC_COMMANDS,
    )
    assert [line.exit_code for line in run.lines] == [0, 0, 0], run.raw
    assert f"Database: {sandbox.path}/engrava.db\n" in run.lines[0].output
    assert run.lines[1].output == "unset"
    assert run.lines[2].output == "unset"


def test_a_process_group_that_outlives_the_timeout_is_killed(tmp_path: Path) -> None:
    """Control: a background child and the shell are both gone within 5 s of the timeout.

    The block starts ``sleep 300``, records its pid, and sleeps past the timeout. It fails
    with its location, and an independent deadline sees neither process.
    """
    sandbox = synthetic_sandbox(tmp_path / "sandbox")
    code = (
        "import subprocess, time; child = subprocess.Popen(['sleep', '300']); "
        "open('child.pid', 'w').write(str(child.pid)); time.sleep(60)"
    )
    with pytest.raises(BlockTimeoutError, match=r"synthetic\.md:1") as caught:
        run_synthetic(sandbox, [f'python -c "{code}"'], timeout=2.0)
    child_pid = int((sandbox.path / "child.pid").read_text())
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and (
        process_is_alive(child_pid) or process_is_alive(caught.value.result.pid)
    ):
        time.sleep(0.1)
    assert not process_is_alive(child_pid), "the recorded child survived the timeout"
    assert not process_is_alive(caught.value.result.pid), "the shell survived the timeout"


def test_the_launchers_run_the_tree_under_test(docs_template: Path, tmp_path: Path) -> None:
    """Control: the ``python``, ``engrava`` and ``uvx`` launchers all run the tree under test.

    The ``python`` launcher prints where ``engrava`` is imported from. The ``engrava``
    launcher, and ``uvx --from engrava engrava`` through the ``uvx`` launcher, are made to fail
    on a file that is not a database, with ``--verbose``, so the stack they print names the
    source files they run, under the imported package's directory.
    """
    sandbox = synthetic_sandbox(tmp_path / "sandbox", template=docs_template)
    run = run_synthetic(
        sandbox,
        [
            'python -c "import engrava; print(engrava.__file__)"',
            "engrava --verbose --db corrupt.sqlite info",
            "uvx --from engrava engrava --verbose --db corrupt.sqlite info",
        ],
    )
    assert run.lines[0].output.strip() == str(Path(engrava.__file__).resolve())
    assert run.lines[0].output.startswith(str(PACKAGE_PARENT))
    assert run.lines[1].exit_code != 0, run.raw
    assert f"{PACKAGE_PARENT}/engrava/cli/main.py" in run.lines[1].output, run.raw
    # The README's launcher form runs the same checkout, not an installed package.
    assert run.lines[2].exit_code != 0, run.raw
    assert f"{PACKAGE_PARENT}/engrava/cli/main.py" in run.lines[2].output, run.raw


# ---------------------------------------------------------------------------
# Controls: the network guard, extensions and the real launcher
# ---------------------------------------------------------------------------

_SOCKET_LINES = (
    "import socket; socket.socket().connect(('192.0.2.1', 80))",
    "import socket; socket.socket().connect_ex(('192.0.2.1', 80))",
    "import socket; socket.create_connection(('192.0.2.1', 80))",
    (
        "import socket; s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); "
        "s.sendto(b'x', ('192.0.2.1', 53))"
    ),
    (
        "import socket; s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); "
        "s.sendmsg([b'x'], [], 0, ('192.0.2.1', 53))"
    ),
    "import socket; socket.getaddrinfo('name.invalid', 80)",
    "import socket; socket.gethostbyname('name.invalid')",
    "import socket; socket.gethostbyname_ex('name.invalid')",
    "import socket; socket.gethostbyaddr('192.0.2.1')",
    "import socket; socket.getnameinfo(('192.0.2.1', 80), 0)",
)
_SOCKET_IDS = [
    "connect",
    "connect_ex",
    "create_connection",
    "sendto",
    "sendmsg",
    "getaddrinfo",
    "gethostbyname",
    "gethostbyname_ex",
    "gethostbyaddr",
    "getnameinfo",
]


def test_the_in_process_guard_refuses_all_three_socket_calls(
    hermetic: RecordingTransport,
) -> None:
    """Control: under this module's autouse guard, no socket entry point reaches an address."""
    assert_guard_refuses_all_three_calls(hermetic)


def test_the_autouse_fixture_alone_guards_the_process() -> None:
    """Control: no fixture is requested here, so the guard comes from ``autouse`` alone."""
    assert_autouse_guard_is_active()


def test_the_template_was_built_under_the_guard(docs_template_build: TemplateBuild) -> None:
    """The real template build ran with the guard on top, a clean environment and no attempt.

    The fixture observes the process at the start of the build, after the stores were written
    and at its end, and each time runs the shared refusal probe: every connection, datagram and
    name-lookup entry point is refused, and the recording transport under the guard saw nothing.
    """
    assert len(docs_template_build.guard_probes) >= 3
    assert all(docs_template_build.guard_probes), docs_template_build.guard_probes
    assert len(docs_template_build.refusals) == len(docs_template_build.guard_probes)
    for observed in docs_template_build.refusals:
        assert set(observed) == GUARDED_ENTRY_POINTS, sorted(set(observed) ^ GUARDED_ENTRY_POINTS)
        assert all(observed.values()), sorted(k for k, v in observed.items() if not v)
    assert docs_template_build.attempts == ()
    assert docs_template_build.extensions_disabled
    assert docs_template_build.foreign_engrava_variables == ()


def test_the_in_process_environment_is_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Control: inherited ``ENGRAVA_*`` goes, the extension switch is set, ``HOME`` is a temp dir.

    A profile that reads ``ENGRAVA_DOCS_TEST_SENTINEL`` loads the same way with and
    without the sentinel set in the test process.
    """
    profile = tmp_path / "profile.yaml"
    profile.write_text(
        "database:\n  path: db.sqlite\n"
        "embeddings:\n  provider: openai-compatible\n  model: m\n"
        '  base_url: "http://127.0.0.1:9"\n  api_key: "${ENGRAVA_DOCS_TEST_SENTINEL}"\n',
        encoding="utf-8",
    )
    outcomes = []
    for sentinel in (None, "set"):
        if sentinel is not None:
            monkeypatch.setenv("ENGRAVA_DOCS_TEST_SENTINEL", sentinel)
        with hermetic_process(tmp_path / "clean-home"):
            assert "ENGRAVA_DOCS_TEST_SENTINEL" not in os.environ
            assert os.environ["HOME"] == str(tmp_path / "clean-home")
            with pytest.raises(ConfigError, match="ENGRAVA_DOCS_TEST_SENTINEL") as caught:
                load_config(profile)
            outcomes.append(str(caught.value))
    assert outcomes[0] == outcomes[1]


@pytest.mark.parametrize("code", _SOCKET_LINES, ids=_SOCKET_IDS)
def test_the_guard_refuses_a_connection_through_the_python_wrapper(
    tmp_path: Path, code: str
) -> None:
    """Control: each socket call of a sandbox process fails with the guard's message.

    The recording layer lives in a directory the launcher always has, so a missing guard
    records an attempt and makes no connection: the control then fails at its assertion. The
    attempts file is under the sandbox's ``support`` directory, because the write guard would
    refuse the recorder's write anywhere else, and the child could not persist its attempt.
    """
    sandbox = synthetic_sandbox(tmp_path / "sandbox")
    record = sandbox.support / "attempts.txt"
    run = run_synthetic(
        sandbox,
        [f'python -c "{code}"'],
        timeout=15.0,
        extra_env={_network_guard.RECORD_ENV: str(record)},
    )
    attempts = record.read_text(encoding="utf-8").splitlines() if record.exists() else []
    assert attempts == [], (
        f"the child recorded an attempt the guard should have refused: {attempts}"
    )
    assert run.lines[0].exit_code != 0
    assert _network_guard.GUARD_MESSAGE in run.lines[0].output


def test_a_child_without_the_guard_persists_the_attempt_it_makes(tmp_path: Path) -> None:
    """Control: the recording layer alone writes its attempt inside the sandbox; nothing connects.

    A launcher built without the guard still records. The attempts file is inside the sandbox,
    so the write guard lets the child write it, and the attempt is there to be read: this is the
    evidence a missing guard leaves, which a guard-removal row of the failability table relies on.
    """
    sandbox = synthetic_sandbox(tmp_path / "sandbox", python_guard=False)
    record = sandbox.support / "attempts.txt"
    run = run_synthetic(
        sandbox,
        ["python -c \"import socket; socket.socket().connect(('192.0.2.1', 80))\""],
        timeout=15.0,
        extra_env={_network_guard.RECORD_ENV: str(record)},
    )
    assert _network_guard.AUDIT_MESSAGE not in run.lines[0].output, run.raw
    assert record.read_text(encoding="utf-8").splitlines() == ["connect ('192.0.2.1', 80)"]


def test_the_guard_is_in_the_real_launcher(tmp_path: Path) -> None:
    """Control: ``engrava --config <profile> remember x`` cannot reach a documentation address.

    The profile is ``examples/profile-network-ollama.yaml`` with its ``base_url`` pointing at
    ``192.0.2.1`` and its database path set explicitly inside the sandbox. ``NO_PROXY`` names
    that one host, so the client does not go through the closed proxy port. The CLI fails and
    the guard's message is in its captured output, though the CLI reports the failed
    connection by class name; the recording transport shows no attempt.
    """
    sandbox = synthetic_sandbox(tmp_path / "sandbox")
    profile = (REPO_ROOT / "examples" / "profile-network-ollama.yaml").read_text(encoding="utf-8")
    database = f"path: {json.dumps(f'{sandbox.path}/engrava.db')}"
    edited = profile.replace("http://localhost:11434", "http://192.0.2.1:9").replace(
        'path: "./engrava.db"', database
    )
    assert edited.count("192.0.2.1") == 1
    assert database in edited, "the profile's database path was not set"
    (sandbox.path / "profile.yaml").write_text(edited, encoding="utf-8")
    record = sandbox.support / "attempts.txt"
    run = run_synthetic(
        sandbox,
        ["engrava --config profile.yaml remember x"],
        allowed=SYNTHETIC_COMMANDS,
        timeout=30.0,
        extra_env={
            _network_guard.RECORD_ENV: str(record),
            "NO_PROXY": "192.0.2.1",
            "no_proxy": "192.0.2.1",
        },
    )
    attempts = record.read_text(encoding="utf-8").splitlines() if record.exists() else []
    assert attempts == [], (
        f"the child recorded an attempt the guard should have refused: {attempts}"
    )
    assert run.lines[0].exit_code != 0, run.raw
    assert _network_guard.GUARD_MESSAGE in run.lines[0].output, run.raw
    assert "192.0.2.1" in run.lines[0].output


_BROKEN_RECORDING = (
    "def install_recording_from_environment():\n    raise RuntimeError('recording is broken')\n"
)


#: A startup file that registers an audit hook ahead of ours, which refuses ``{event}``. CPython
#: lets a hook veto the registration of another one without a word.
_VETO_HOOK = """\
import sys


def _veto(event, args):
    if event == {event!r}:
        raise RuntimeError("vetoed")


sys.addaudithook(_veto)
"""


@pytest.mark.parametrize(
    ("breakage", "text"),
    [
        pytest.param("missing-hook", "the guard startup failed", id="missing-hook"),
        pytest.param("hook-does-not-import", "the guard startup failed", id="hook-import-fails"),
        pytest.param("hook-install-fails", "the guard startup failed", id="hook-install-fails"),
        pytest.param("missing-support-module", "the guard startup failed", id="missing-module"),
        pytest.param("recording-fails", "the guard startup failed", id="recording-fails"),
        pytest.param("missing-startup-file", "not installed:", id="missing-startup"),
        pytest.param("empty-startup-file", "not installed:", id="empty-startup"),
        pytest.param("inert-startup-file", "not installed:", id="inert-startup"),
        pytest.param("vetoed-registration", "not installed: write guard", id="vetoed-registration"),
        pytest.param("vetoed-probe", "not installed: write guard", id="vetoed-probe"),
    ],
)
@pytest.mark.parametrize(
    ("line", "payload"),
    [
        pytest.param(f'python -c "{_WRITE}" marker.txt', "marker.txt", id="python"),
        pytest.param("engrava --db created.db remember x", "created.db", id="engrava"),
    ],
)
def test_a_guarded_launcher_does_not_run_its_payload_without_its_guard(
    tmp_path: Path, breakage: str, text: str, line: str, payload: str
) -> None:
    """Control: an ordinary launcher whose guard startup fails ends with status 97, payload unrun.

    The hook is removed, does not import or fails to install; the support module is removed;
    the recording layer fails; the startup file is missing, empty or installs nothing; or an
    audit hook registered ahead of ours vetoes its registration or its probe event. In every
    case the ordinary ``python`` and ``engrava`` launchers exit with status 97 exactly, say
    why, and the harmless payload (a marker file, or the database ``remember`` would create)
    does not exist. The startup-file and veto cases are caught by the check each launcher makes,
    inside the interpreter that runs its payload, that both guards report themselves installed.
    """
    sandbox = synthetic_sandbox(tmp_path / "sandbox")
    hook = sandbox.guard_dir / "engrava_docs_guard_hook.py"
    support = sandbox.hooks / "engrava_docs_network_guard.py"
    if breakage == "missing-hook":
        hook.unlink()
    elif breakage == "hook-does-not-import":
        hook.write_text("raise ImportError('the guard hook is broken')\n", encoding="utf-8")
    elif breakage == "hook-install-fails":
        hook.write_text(
            "def install():\n    raise RuntimeError('the guard cannot install')\n",
            encoding="utf-8",
        )
    elif breakage == "missing-support-module":
        support.unlink()
    elif breakage == "recording-fails":
        support.write_text(_BROKEN_RECORDING, encoding="utf-8")
    elif breakage == "missing-startup-file":
        (sandbox.hooks / "sitecustomize.py").unlink()
    elif breakage == "empty-startup-file":
        (sandbox.hooks / "sitecustomize.py").write_text("", encoding="utf-8")
    elif breakage == "inert-startup-file":
        (sandbox.hooks / "sitecustomize.py").write_text(
            "# a startup file that installs nothing\nimport os\n", encoding="utf-8"
        )
    else:
        event = "sys.addaudithook" if breakage == "vetoed-registration" else _PROBE_EVENT
        startup = sandbox.hooks / "sitecustomize.py"
        startup.write_text(
            _VETO_HOOK.format(event=event) + startup.read_text(encoding="utf-8"), encoding="utf-8"
        )
    run = run_synthetic(sandbox, [line], allowed=WITH_PYTHON)
    assert run.lines[0].exit_code == 97, run.raw
    assert text in run.lines[0].output, run.raw
    assert not (sandbox.path / payload).exists(), "the payload ran without its guard"


# ---------------------------------------------------------------------------
# Controls: the write guard (the runtime net under the static grammar)
# ---------------------------------------------------------------------------


def _tree(root: Path) -> dict[str, str | None]:
    """Describe everything under ``root``: a directory is ``None``, a file is its text."""
    found: dict[str, str | None] = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        found[relative] = None if path.is_dir() and not path.is_symlink() else str(path.read_text())
    return found


def _outside_tree(tmp_path: Path) -> Path:
    """A directory next to a sandbox, with a file, a directory and a small tree in it."""
    outside = tmp_path / "outside"
    (outside / "tree").mkdir(parents=True)
    (outside / "adir").mkdir()
    (outside / "keep.txt").write_text("keep", encoding="utf-8")
    (outside / "tree" / "leaf.txt").write_text("leaf", encoding="utf-8")
    return outside


#: Python that would write outside the sandbox, by the audit event it raises. ``OUT`` is the
#: directory outside, ``IN`` one inside (the working directory).
_OUTSIDE_WRITES = {
    "open-w": "open(OUT + '/new.txt', 'w').write('x')",
    "open-a": "open(OUT + '/keep.txt', 'a').write('x')",
    "open-x": "open(OUT + '/new.txt', 'x').write('x')",
    "open-r-plus": "open(OUT + '/keep.txt', 'r+').write('x')",
    "open-wb": "open(OUT + '/new.bin', 'wb').write(b'x')",
    "os-open-creat": "os.open(OUT + '/new.txt', os.O_WRONLY | os.O_CREAT)",
    "os-open-creat-read-only": "os.close(os.open(OUT + '/new.txt', os.O_RDONLY | os.O_CREAT))",
    "path-write-text": "pathlib.Path(OUT + '/new.txt').write_text('x')",
    "sqlite-connect": "sqlite3.connect(OUT + '/new.db')",
    "sqlite-connect-uri": (
        "sqlite3.connect(pathlib.Path(OUT + '/new.db').as_uri() + '?mode=ro', uri=True)"
    ),
    "sqlite-connect-existing-read-only-uri": (
        "sqlite3.connect(pathlib.Path(OUT + '/new.db').as_uri() + '?mode=ro', uri=True)"
    ),
    "os-remove": "os.remove(OUT + '/keep.txt')",
    "os-unlink": "os.unlink(OUT + '/keep.txt')",
    "os-rename-out": "os.rename(OUT + '/keep.txt', OUT + '/moved.txt')",
    "os-rename-in-to-out": "os.rename('inside.txt', OUT + '/moved.txt')",
    "os-replace": "os.replace(OUT + '/keep.txt', OUT + '/moved.txt')",
    "os-mkdir": "os.mkdir(OUT + '/made')",
    "os-rmdir": "os.rmdir(OUT + '/adir')",
    "os-truncate": "os.truncate(OUT + '/keep.txt', 0)",
    "os-symlink": "os.symlink('inside.txt', OUT + '/lnk')",
    "os-link": "os.link('inside.txt', OUT + '/hard')",
    "os-chmod": "os.chmod(OUT + '/keep.txt', 0o600)",
    "shutil-copyfile": "shutil.copyfile('inside.txt', OUT + '/copy.txt')",
    "shutil-copytree": "shutil.copytree('indir', OUT + '/copytree')",
    "shutil-move-out": "shutil.move('inside.txt', OUT + '/moved.txt')",
    "shutil-move-from-out": "shutil.move(OUT + '/keep.txt', 'taken.txt')",
    "shutil-rmtree": "shutil.rmtree(OUT + '/tree')",
    "write-through-a-link": "open('link/new.txt', 'w').write('x')",
    "relative-escape": "open('../outside/new.txt', 'w').write('x')",
    "rmtree-by-relative-path-after-chdir": "os.chdir(OUT); shutil.rmtree('tree')",
}


@pytest.mark.parametrize("code", _OUTSIDE_WRITES.values(), ids=_OUTSIDE_WRITES.keys())
def test_the_write_guard_refuses_a_write_outside_the_sandbox(tmp_path: Path, code: str) -> None:
    """Control: each write outside the sandbox is refused in the sandbox's own Python.

    The payload runs through the ordinary ``python`` launcher, with no static check on it. It
    fails with the guard's message, and nothing outside the sandbox changes.
    """
    sandbox = synthetic_sandbox(tmp_path / "sandbox")
    outside = _outside_tree(tmp_path)
    (sandbox.path / "inside.txt").write_text("inside", encoding="utf-8")
    (sandbox.path / "indir").mkdir()
    (sandbox.path / "link").symlink_to(outside)
    before = _tree(outside)
    payload = f"import os, pathlib, shutil, sqlite3; OUT = {str(outside)!r}; {code}"
    run = run_unchecked(sandbox, [f"python -c {shlex.quote(payload)}"])
    assert run.lines[0].exit_code != 0, run.raw
    assert AUDIT_MESSAGE in run.lines[0].output, run.raw
    assert _tree(outside) == before


def test_the_write_guard_allows_what_a_sandbox_process_needs(tmp_path: Path) -> None:
    """Control: writes inside, ``/dev/null``, an in-memory database and reading outside pass."""
    sandbox = synthetic_sandbox(tmp_path / "sandbox")
    outside = _outside_tree(tmp_path)
    payload = (
        "import os, shutil, sqlite3; "
        f"OUT = {str(outside)!r}; "
        "open('in.txt', 'w').write('x'); "
        "open(os.devnull, 'w').write('x'); "
        "assert open(OUT + '/keep.txt').read() == 'keep'; "
        "sqlite3.connect(':memory:').close(); "
        "sqlite3.connect('in.db').close(); "
        "os.mkdir('d'); shutil.copyfile(OUT + '/keep.txt', 'd/copy.txt'); "
        "shutil.rmtree('d'); os.remove('in.txt'); print('allowed')"
    )
    before = _tree(outside)
    run = run_unchecked(sandbox, [f"python -c {shlex.quote(payload)}"])
    assert run.lines[0].exit_code == 0, run.raw
    assert "allowed" in run.lines[0].output
    assert AUDIT_MESSAGE not in run.raw
    assert _tree(outside) == before


def test_an_attached_output_option_that_passes_no_grammar_is_stopped_by_the_write_guard(
    docs_template: Path, tmp_path: Path
) -> None:
    """Control: ``snapshot -o<outside>``, which Click reads and the grammar refuses, writes nothing.

    The line is run with no static check, through the ``engrava`` launcher. Click takes the
    attached value as the output path; the guard refuses the write, the message is in the
    captured output, the command fails and no file is created outside. The grammar refuses the
    same text, with the short option named.
    """
    sandbox = synthetic_sandbox(tmp_path / "sandbox", template=docs_template)
    outside = _outside_tree(tmp_path)
    line = f"engrava --db engrava.db snapshot -o{shlex.quote(str(outside / 'report.jsonl'))}"
    with pytest.raises(BlockRejectedError, match="short option"):
        prepare_lines([line], sandbox, label="synthetic.md:1")
    before = _tree(outside)
    run = run_unchecked(sandbox, [line])
    assert run.lines[0].exit_code != 0, run.raw
    assert AUDIT_MESSAGE in run.lines[0].output, run.raw
    assert str(outside) in run.lines[0].output
    assert _tree(outside) == before
    assert not (outside / "report.jsonl").exists()


def test_a_database_set_by_an_assignment_list_is_stopped_by_the_write_guard(
    docs_template: Path, tmp_path: Path
) -> None:
    """Control: ``ENGRAVA_DB=<outside> ENGRAVA_DISABLE_EXTENSIONS=1 engrava ...`` creates nothing.

    After ``export ENGRAVA_DB=one.db`` the list assigns a database outside the sandbox; a
    predicting check kept ``one.db`` while Bash used the other. The grammar refuses the list,
    and, run with no static check, the guard refuses the connection and nothing is created.
    """
    sandbox = synthetic_sandbox(tmp_path / "sandbox", template=docs_template)
    outside = _outside_tree(tmp_path)
    two = shlex.quote(str(outside / "two.db"))
    lines = [
        "export ENGRAVA_DB=one.db",
        f"ENGRAVA_DB={two} ENGRAVA_DISABLE_EXTENSIONS=1 engrava remember x",
    ]
    with pytest.raises(BlockRejectedError, match="assignment to ENGRAVA_DB"):
        prepare_lines(lines, sandbox, label="synthetic.md:1")
    before = _tree(outside)
    run = run_unchecked(sandbox, lines)
    assert run.lines[1].exit_code != 0, run.raw
    assert AUDIT_MESSAGE in run.lines[1].output, run.raw
    assert _tree(outside) == before
    assert not (outside / "two.db").exists()


def test_a_line_stopped_by_a_runtime_guard_fails_its_block(
    docs_template: Path, tmp_path: Path
) -> None:
    """Control: the guard is a safety net, not an outcome; ``check_outcomes`` rejects its message.

    Even a line registered as an expected failure, with the refusal as the output line its row
    expects (so that nothing else about the row is wrong), fails the block when its output holds
    the guard's refusal.
    """
    sandbox = synthetic_sandbox(tmp_path / "sandbox", template=docs_template)
    outside = _outside_tree(tmp_path)
    line = f"engrava --db engrava.db snapshot -o{shlex.quote(str(outside / 'report.jsonl'))}"
    run = run_unchecked(sandbox, [line])
    printed = [
        text for text in run.unmap(run.lines[0].output).splitlines() if AUDIT_MESSAGE in text
    ]
    assert printed, run.raw
    row = Row(line, run.lines[0].exit_code, printed[0], Reason.ABSENT_PATH)
    with pytest.raises(AssertionError, match="stopped by a runtime guard"):
        check_outcomes("synthetic.md:1", run, [row])


def test_a_vetoed_registration_leaves_the_write_guard_unset_and_the_process_ends_97(
    tmp_path: Path,
) -> None:
    """Control: a hook that vetoes ``sys.addaudithook`` leaves our flag unset, and 97 follows.

    The module is copied as the sandbox copies it. A hook registered first raises on the
    registration, which CPython swallows, so ``sys.addaudithook`` returns as if it had worked;
    the private probe event is never seen, ``audit_active`` stays false, and
    ``require_installed`` ends the process with status 97 before anything else runs.
    """
    sandbox = make_sandbox(tmp_path / "sandbox")
    shutil.copyfile(_network_guard.__file__, tmp_path / "engrava_docs_network_guard.py")
    code = (
        "import sys\n"
        "def veto(event, args):\n"
        "    if event == 'sys.addaudithook':\n"
        "        raise RuntimeError('vetoed')\n"
        "sys.addaudithook(veto)\n"
        "import engrava_docs_network_guard as guard\n"
        "stop = guard.install_audit(sys.argv[1])\n"
        "print('active', guard.audit_active(), flush=True)\n"
        "guard.install_guard()\n"
        "guard.require_installed()\n"
        "print('payload ran')\n"
    )
    result = run_process(
        [sys.executable, "-c", code, str(sandbox.path)],
        cwd=sandbox.path,
        env=build_environment(
            sandbox,
            {"PYTHONPATH": str(tmp_path), _network_guard.REQUIRED_ENV: "1"},
        ),
        timeout=60,
    )
    assert result.returncode == 97, result.output
    assert result.output.splitlines()[0] == "active False", result.output
    assert "not installed: write guard" in result.output
    assert "payload ran" not in result.output


def test_the_write_guard_pops_the_top_root_when_roots_repeat(tmp_path: Path) -> None:
    """Control: roots A, B, A, then the innermost context ends: B governs, not A.

    Removing the first match of A, instead of the top entry, would leave A on top of B.
    """
    root_a, root_b = tmp_path / "a", tmp_path / "b"
    root_a.mkdir()
    root_b.mkdir()
    saved = list(_AUDIT_ROOTS)
    stop_a_outer = install_audit(root_a)
    stop_b = install_audit(root_b)
    stop_a_inner = install_audit(root_a)
    try:
        (root_a / "one.txt").write_text("a", encoding="utf-8")
        stop_a_inner()
        (root_b / "two.txt").write_text("b", encoding="utf-8")
        with pytest.raises(GuardedWriteError):
            (root_a / "three.txt").write_text("a", encoding="utf-8")
        stop_b()
        (root_a / "four.txt").write_text("a", encoding="utf-8")
        with pytest.raises(GuardedWriteError):
            (root_b / "five.txt").write_text("b", encoding="utf-8")
        stop_a_outer()
        assert saved == _AUDIT_ROOTS
    finally:
        _AUDIT_ROOTS[:] = saved
    assert sorted(path.name for path in root_a.iterdir()) == ["four.txt", "one.txt"]
    assert sorted(path.name for path in root_b.iterdir()) == ["two.txt"]


def test_the_source_uses_nothing_the_write_guard_cannot_see() -> None:
    """The documented limits of the guard cannot become real gaps without this test failing.

    The guard's threat model (see ``_network_guard``) leaves out ``dir_fd``-relative calls, a
    second audit hook and ``ctypes``. ``src/engrava`` uses none of them today.
    """
    pattern = re.compile(r"\bdir_fd\b|\baddaudithook\b|\bctypes\b")
    offenders = [
        f"{path.relative_to(REPO_ROOT)}:{number}"
        for path in sorted((REPO_ROOT / "src" / "engrava").rglob("*.py"))
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if pattern.search(line)
    ]
    assert offenders == [], f"the source uses what the write guard does not cover: {offenders}"


def test_the_write_guard_refuses_a_write_outside_its_root_in_this_process(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Control: under the hermetic context, writes outside the root fail; afterwards they pass.

    The audit hook cannot be removed, so it refuses only while a context is active.
    """
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    with hermetic_process(root / "home", root=root):
        (root / "inside.txt").write_text("ok", encoding="utf-8")
        for action in (
            lambda: (outside / "x.txt").write_text("x", encoding="utf-8"),
            lambda: sqlite3.connect(outside / "x.db"),
            lambda: shutil.rmtree(outside),
            (outside / "made").mkdir,
        ):
            with pytest.raises(GuardedWriteError, match="documentation test write guard"):
                action()
        assert AUDIT_MESSAGE in capsys.readouterr().err
        assert list(outside.iterdir()) == []
    (outside / "after.txt").write_text("after", encoding="utf-8")
    assert (outside / "after.txt").read_text(encoding="utf-8") == "after"


@pytest.mark.parametrize(
    "option",
    ["-S", "-I", "-E", "-s", "-u", "-B", "-O", "-X dev", "-m http.server", "-W error", "-i", "-V"],
)
def test_the_python_launcher_refuses_an_interpreter_option_before_its_payload(
    tmp_path: Path, option: str
) -> None:
    """Control: ``-S``, ``-I`` and every other option is refused with status 97, payload unrun.

    ``-S`` and ``-I`` would start the interpreter without the startup file, and so without the
    guards; the launcher runs ``-c CODE`` or a script only, and refuses anything before them.
    """
    sandbox = synthetic_sandbox(tmp_path / "sandbox")
    line = f'python {option} -c "{_WRITE}" marker.txt'
    run = run_unchecked(sandbox, [line])
    assert run.lines[0].exit_code == 97, run.raw
    assert "is not allowed" in run.lines[0].output, run.raw
    assert not (sandbox.path / "marker.txt").exists()


def test_the_python_launcher_needs_code_or_a_script(tmp_path: Path) -> None:
    """Control: ``python`` alone and ``python -c`` alone end with status 97 and a message."""
    sandbox = synthetic_sandbox(tmp_path / "sandbox")
    run = run_unchecked(sandbox, ["python", "python -c"])
    assert [line.exit_code for line in run.lines] == [97, 97], run.raw
    assert "was given neither" in run.lines[0].output
    assert "needs the code to run" in run.lines[1].output


def test_the_python_launcher_runs_code_and_scripts_as_main(tmp_path: Path) -> None:
    """Control: ``-c`` code and a script see ``__main__``, ``sys.argv`` and keep their status."""
    sandbox = synthetic_sandbox(tmp_path / "sandbox")
    (sandbox.path / "script.py").write_text(
        "import sys\nprint(__name__, __file__, sys.argv)\nsys.exit(3)\n", encoding="utf-8"
    )
    run = run_unchecked(
        sandbox,
        [
            "python -c 'import sys; print(__name__, sys.argv, repr(sys.path[0]))' a b",
            "python script.py x y",
            "python -c 'raise SystemExit(5)'",
        ],
    )
    assert run.lines[0].output == "__main__ ['-c', 'a', 'b'] ''\n"
    assert run.lines[1].output == "__main__ script.py ['script.py', 'x', 'y']\n"
    assert [line.exit_code for line in run.lines] == [0, 3, 5]


def test_a_startup_that_installs_only_the_network_guard_ends_both_launchers_with_97(
    tmp_path: Path,
) -> None:
    """Control: a hook that installs the network guard and not the write guard is not enough.

    Both launchers check, in the interpreter that runs the payload, that the write guard reports
    itself installed too, so the payload does not run.
    """
    sandbox = synthetic_sandbox(tmp_path / "sandbox")
    (sandbox.guard_dir / "engrava_docs_guard_hook.py").write_text(
        "import engrava_docs_network_guard as g\n\n\ndef install():\n    g.install_guard()\n",
        encoding="utf-8",
    )
    run = run_unchecked(
        sandbox, [f'python -c "{_WRITE}" marker.txt', "engrava --db created.db remember x"]
    )
    assert [line.exit_code for line in run.lines] == [97, 97], run.raw
    assert all("not installed: write guard" in line.output for line in run.lines), run.raw
    assert not (sandbox.path / "marker.txt").exists()
    assert not (sandbox.path / "created.db").exists()


def _write_fake_distribution(directory: Path) -> None:
    """Write a distribution with an ``engrava.cli`` and an ``engrava.extensions`` entry point.

    Loading either imports a module that writes its own marker file.
    """
    directory.mkdir(parents=True)
    for module, marker in (("fake_ext_cli", "cli.marker"), ("fake_ext_extensions", "ext.marker")):
        (directory / f"{module}.py").write_text(
            "import os\nfrom pathlib import Path\n"
            f"Path(os.environ['DOCS_TEST_MARKER_DIR'], '{marker}').write_text('loaded')\n"
            "def entry():\n    return []\n",
            encoding="utf-8",
        )
    info = directory / "fake_ext-0.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: fake-ext\nVersion: 0.0\n")
    (info / "entry_points.txt").write_text(
        "[engrava.cli]\nfake-cli = fake_ext_cli:entry\n"
        "[engrava.extensions]\nfake-ext = fake_ext_extensions:entry\n",
        encoding="utf-8",
    )


def test_no_installed_extension_runs_in_a_block(docs_template: Path, tmp_path: Path) -> None:
    """Control: a fake distribution's two entry points are never loaded by a block.

    The sandbox ``sitecustomize`` limits ``importlib.metadata.entry_points`` to that
    distribution, so a runner that did not turn extensions off would load only the markers,
    never a real installed plugin. Root ``--help`` looks up ``engrava.cli`` and a ``query``
    on a seeded store looks up ``engrava.extensions``; afterwards neither marker exists. The
    marker directory is inside the sandbox, because the write guard would refuse a marker
    written anywhere else, and a refused marker would look like an extension that never loaded.
    """
    distribution = tmp_path / "fake-distribution"
    _write_fake_distribution(distribution)
    sandbox = synthetic_sandbox(
        tmp_path / "sandbox", template=docs_template, extra_python_path=[distribution]
    )
    markers = sandbox.path / "markers"
    markers.mkdir()
    run = run_synthetic(
        sandbox,
        ["engrava --help", 'engrava --db engrava.db query "COUNT thoughts"'],
        allowed=SYNTHETIC_COMMANDS,
        extra_env={
            _network_guard.ENTRY_POINTS_DIR_ENV: str(distribution),
            "DOCS_TEST_MARKER_DIR": str(markers),
        },
    )
    assert [line.exit_code for line in run.lines] == [0, 0], run.raw
    assert sorted(path.name for path in markers.iterdir()) == []


# ---------------------------------------------------------------------------
# Controls: what the effect checks assert
# ---------------------------------------------------------------------------


def _spec_of(rel: str, anchor: str) -> BlockSpec:
    block = locate(BLOCKS, rel, anchor)
    return resolve_specs(BLOCKS, SPECS)[block.location]


def _effect_of(spec: BlockSpec, prefix: str) -> Effect:
    matches = [effect for effect in spec.effects if effect.line.startswith(prefix)]
    assert len(matches) == 1, f"{len(matches)} effects start with {prefix!r}"
    return matches[0]


def _altered(run: BlockRun, index: int, old: str, new: str) -> BlockRun:
    """Return the run with ``old`` replaced by ``new`` in one line's captured output."""
    line = run.lines[index]
    assert old in line.output, f"{old!r} is not in {line.output!r}"
    lines = list(run.lines)
    lines[index] = replace(line, output=line.output.replace(old, new, 1))
    return replace(run, lines=lines)


def _check_one(label: str, run: BlockRun, spec: BlockSpec, texts: list[str], line: str) -> None:
    """Check the one effect of ``spec`` whose line starts with ``line``."""
    effect = _effect_of(spec, line)
    check_effect(label, run, effect, line_index(texts, effect.line, label))


_VERSIONS = (
    f"Metrics schema version: {METRICS_SCHEMA_VERSION} "
    f"(database schema version: {CORE_SCHEMA_HEAD_VERSION})"
)


@pytest.mark.parametrize(
    ("old", "new", "fragment"),
    [
        pytest.param("Thoughts: 3 (", "Thoughts: 4 (", "counts 4", id="thought-count"),
        pytest.param(
            "{'OBSERVATION': 2, 'REFLECTION': 1}",
            "{'OBSERVATION': 1, 'REFLECTION': 2}",
            "splits",
            id="type-split",
        ),
        pytest.param(
            _VERSIONS,
            _VERSIONS.replace(f"version: {METRICS_SCHEMA_VERSION} ", "version: 2 ", 1),
            "prints versions",
            id="metrics-version",
        ),
        pytest.param(
            f"database schema version: {CORE_SCHEMA_HEAD_VERSION}",
            f"database schema version: {CORE_SCHEMA_HEAD_VERSION - 1}",
            "prints versions",
            id="database-version",
        ),
        pytest.param("Database: ", "Database: /elsewhere/", "names", id="path"),
    ],
)
def test_the_info_fields_are_each_asserted(
    docs_executor: BlockExecutor, old: str, new: str, fragment: str
) -> None:
    """Control: the captured ``info`` output with one field altered fails on that field."""
    block = locate(BLOCKS, "docs/cli.md", "Metrics schema version")
    execution = docs_executor.execute(block)
    check_effects(block.location, execution.run, execution.spec, execution.texts)
    altered = _altered(execution.run, 0, old, new)
    with pytest.raises(AssertionError, match=fragment):
        check_effects(block.location, altered, execution.spec, execution.texts)


def test_the_json_info_fields_are_each_asserted(docs_executor: BlockExecutor) -> None:
    """Control: ``info`` in JSON fails on an altered count, and separately on an altered split."""
    block = locate(BLOCKS, "docs/observability.md", "--format json info")
    execution = docs_executor.execute(block)
    for old, new, fragment in (
        ('"total": 3', '"total": 4', "counts 4"),
        ('"OBSERVATION": 2', '"OBSERVATION": 1', "splits"),
    ):
        altered = _altered(execution.run, 1, old, new)
        with pytest.raises(AssertionError, match=fragment):
            check_effects(block.location, altered, execution.spec, execution.texts)


def test_the_verify_fields_are_each_asserted(docs_executor: BlockExecutor) -> None:
    """Control: ``verify`` in text and JSON fails on an altered validity and an altered count."""
    block = locate(BLOCKS, "docs/cli.md", "engrava --db engrava.db verify")
    execution = docs_executor.execute(block)
    check_effects(block.location, execution.run, execution.spec, execution.texts)
    state: Any = execution.run.states[0]
    rows = state["dbs"]["engrava.db"]["journal_entries"][0][0]
    assert rows > 0
    cases = (
        (0, "Journal integrity OK", "Journal integrity BROKEN", "did not report a valid journal"),
        (0, f"{rows} entries verified", f"{rows + 1} entries verified", "checked"),
        (1, '"valid": true', '"valid": false', "reports the journal invalid"),
        (1, f'"entries_checked": {rows}', f'"entries_checked": {rows + 1}', "checked"),
    )
    for index, old, new, fragment in cases:
        altered = _altered(execution.run, index, old, new)
        with pytest.raises(AssertionError, match=fragment):
            check_effects(block.location, altered, execution.spec, execution.texts)


def test_a_stale_snapshot_file_cannot_pass_for_the_write(
    docs_template: Path, tmp_path: Path
) -> None:
    """Control: a valid three-thought ``backup.jsonl`` planted first is removed before the line.

    The write is skipped by a stand-in, so the file the check finds can only be the planted one.
    """
    spec = _spec_of("docs/cli.md", "--service tenant_a")
    effect = _effect_of(spec, "engrava --db engrava.db snapshot -o backup.jsonl")
    sandbox = synthetic_sandbox(tmp_path / "sandbox", template=docs_template)
    planted = sandbox.path / "backup.jsonl"
    shutil.copyfile(docs_template / "snapshots" / "backup.jsonl", planted)
    run, real_spec = run_with_effects(sandbox, [effect.line], [effect])
    check_effects("synthetic.md:1", run, real_spec, [effect.line])
    shutil.copyfile(docs_template / "snapshots" / "backup.jsonl", planted)
    install_cli_standin(sandbox, "exit 0")
    run, _ = run_with_effects(sandbox, [effect.line], [effect])
    with pytest.raises(AssertionError, match="was not written"):
        check_effects("synthetic.md:1", run, real_spec, [effect.line])


def test_exported_ids_are_compared_as_sets(docs_template: Path, tmp_path: Path) -> None:
    """Control: an export of the ``ACTIVE`` ids with one replaced by an ``ARCHIVED`` id fails.

    The count is kept, so only a comparison of the ids can see it.
    """
    spec = _spec_of("docs/cli.md", "engrava --db engrava.db export --status ACTIVE")
    effect = _effect_of(spec, "engrava --db engrava.db export --status ACTIVE")
    sandbox = synthetic_sandbox(tmp_path / "sandbox", template=docs_template)
    run, real_spec = run_with_effects(sandbox, [effect.line], [effect])
    check_effects("synthetic.md:1", run, real_spec, [effect.line])
    install_cli_standin(
        sandbox,
        'printf \'%s\' \'{"thoughts": [{"thought_id": "seed-alpha"}, '
        '{"thought_id": "seed-archived"}]}\' > engrava.export.json\n'
        "echo 'Exported 2 thoughts, 0 edges to engrava.export.json'",
    )
    run, _ = run_with_effects(sandbox, [effect.line], [effect])
    with pytest.raises(AssertionError, match="holds"):
        check_effects("synthetic.md:1", run, real_spec, [effect.line])


def test_a_restore_is_checked_right_after_its_line(docs_template: Path, tmp_path: Path) -> None:
    """Control: with the first restore of ``docs/cli.md:837`` skipped, the check fails there.

    The second restore fills the database, so a check at the end of the block would pass.
    """
    spec = _spec_of("docs/cli.md", "--skip-embeddings")
    effect = _effect_of(spec, "engrava --db fresh.db restore -i backup.jsonl")
    texts = [effect.line, "engrava --db fresh.db restore -i backup.jsonl --clear --skip-embeddings"]
    sandbox = synthetic_sandbox(tmp_path / "sandbox")
    populate_sandbox(docs_template, sandbox, snapshots=True)
    install_cli_standin(
        sandbox,
        'case "$*" in\n  *--clear*) exec "$REAL" "$@" ;;\n'
        '  *) echo "Restored 3 records"; exit 0 ;;\nesac',
    )
    run, real_spec = run_with_effects(sandbox, texts, [effect])
    with pytest.raises(AssertionError, match="does not exist"):
        check_effects("synthetic.md:1", run, real_spec, texts)


def test_a_gc_effect_holds_for_the_first_collecting_line_only(
    docs_template: Path, tmp_path: Path
) -> None:
    """Control: ``docs/cli.md:960``'s later ``gc`` lines have nothing left to collect.

    An effect registered on one of them fails, which is why only the first is checked.
    """
    block = locate(BLOCKS, "docs/cli.md", "engrava --db engrava.db gc --include-pinned")
    texts = line_texts(block)
    effects = [Effect(text, "gc", ("engrava.db",)) for text in texts]
    sandbox = synthetic_sandbox(tmp_path / "sandbox", template=docs_template)
    run, _ = run_with_effects(sandbox, texts, effects)
    check_effect("synthetic.md:1", run, effects[0], 0)
    for index in (1, 2, 3):
        with pytest.raises(AssertionError, match="did not report collecting"):
            check_effect("synthetic.md:1", run, effects[index], index)


def test_a_migration_is_checked_for_the_version_and_for_the_orphan_separately(
    docs_template: Path, tmp_path: Path
) -> None:
    """Control: a store already at head that keeps an orphan row fails the orphan assertion alone.

    A no-op ``migrate`` on the genuine version-11 fixture fails both assertions, which shows
    the recorder reads the file as the command left it and does not migrate it by opening it.
    """
    spec = _spec_of("docs/known-limitations.md", "engrava --db engrava.db migrate")
    effect = spec.effects[0]
    where = "synthetic.md:1"
    head = synthetic_sandbox(tmp_path / "head", template=docs_template)
    (head.path / "engrava.db").unlink()
    write_head_store_with_orphan(head.path / "engrava.db")
    run, head_spec = run_with_effects(head, [effect.line], [effect])
    check_migrate_version(where, run.states[0], effect)
    with pytest.raises(AssertionError, match="orphan embedding row survived"):
        check_effects(where, run, head_spec, [effect.line])
    old = synthetic_sandbox(tmp_path / "old")
    populate_sandbox(docs_template, old, variants={"engrava.db": "v11-orphan.db"})
    install_cli_standin(old, "echo 'Schema up to date: engrava.db'")
    run, _ = run_with_effects(old, [effect.line], [effect])
    state = run.states[0]
    with pytest.raises(AssertionError, match="user_version is 11"):
        check_migrate_version(where, state, effect)
    with pytest.raises(AssertionError, match="orphan embedding row survived"):
        check_migrate_orphan(where, state, effect)


def test_a_refused_gc_must_leave_the_stamped_version_alone(
    docs_template: Path, tmp_path: Path
) -> None:
    """Control: a stand-in that migrates ``old.db`` and then prints the refusal fails the check.

    The database is left at the head version instead of version 11; the refusal text and the
    exit code are those of the real command, so only the before-and-after comparison sees it.
    """
    spec = _spec_of("docs/cli.md", "engrava --db old.db gc")
    effect = spec.effects[0]
    texts = [effect.line]
    real_sandbox = synthetic_sandbox(tmp_path / "real", template=docs_template)
    run, run_spec = run_with_effects(real_sandbox, texts, [effect])
    check_effects("synthetic.md:1", run, run_spec, texts)
    migrating = synthetic_sandbox(tmp_path / "migrating", template=docs_template)
    refusal = spec.rows[0].output
    install_cli_standin(
        migrating,
        f'"$REAL" --db old.db migrate > /dev/null 2>&1\necho "{refusal}" >&2\nexit 1',
    )
    run, run_spec = run_with_effects(migrating, texts, [effect])
    assert run.lines[0].exit_code == 1
    with pytest.raises(AssertionError, match="changed the stamped version from 11"):
        check_effects("synthetic.md:1", run, run_spec, texts)


def test_a_filtered_recall_must_leave_out_the_untagged_thought(
    docs_template: Path, tmp_path: Path
) -> None:
    """Control: a stand-in that ignores ``--filter`` prints both thoughts, and the check fails."""
    effect = Effect(
        'engrava --db my.db recall "tagged" --filter topic=weather --top-k 5',
        "filtered-recall",
        ("my.db",),
        arg=("tagged", "seed-untagged"),
    )
    sandbox = synthetic_sandbox(tmp_path / "sandbox", template=docs_template)
    seed_records(
        sandbox,
        [
            Seed("my.db", "seed-tagged", "tagged", metadata=(("topic", "weather"),)),
            Seed("my.db", "seed-untagged", "an untagged note that also mentions tagged"),
        ],
    )
    run, spec = run_with_effects(sandbox, [effect.line], [effect])
    check_effects("synthetic.md:1", run, spec, [effect.line])
    install_cli_standin(
        sandbox,
        'case "$*" in\n  *recall*) exec "$REAL" --db my.db recall tagged --top-k 5 ;;\nesac\n'
        'exec "$REAL" "$@"',
    )
    run, _ = run_with_effects(sandbox, [effect.line], [effect])
    with pytest.raises(AssertionError, match="lists the untagged thought"):
        check_effects("synthetic.md:1", run, spec, [effect.line])
