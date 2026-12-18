"""Layer 1b of the documentation-example tests: blocks run in their own subprocess.

``PROMOTED_BLOCKS`` (``_promoted_rows.py``) lists the documentation blocks that are
exercised, not merely compiled: each row runs its block in a fresh interpreter, in a
fresh working directory, with the row's own prelude, files and environment, then runs
the row's invocations and assertions. This module holds

* the per-row test, which resolves the block, requires its digest to match the row, runs
  it under the outer deadline and requires a complete run;
* probe tests for the runner itself: isolation of writes, the deadline for code that
  never yields as well as code that never finishes an await, the readiness handshake (a
  slow start does not consume the deadline, the deadline still applies after one, and a
  child that never becomes ready is reported as never started), connection cleanup after a
  block that raises as well as after one that succeeds, and the digest check, each on a
  synthetic page, so a fault in the runner cannot hide behind a real block that happens
  to pass;
* tests over the real rows: an edit inside any promoted block fails its row, a block that
  defines something has a row that uses it, a renamed method, attribute or keyword inside
  the part a row exercises fails the row at run time, wiring the page itself writes (a
  provider, a configuration, a store argument) that is lost from the block fails the row
  on the object the block opened, and a row's configuration file agrees with the YAML
  block the page shows.

A test that runs a block in a subprocess, over an on-disk database in its working
directory, carries the ``integration`` marker; a test that only reads pages and checks
digests does not. A row that needs an optional package (``requires``, for the sqlite-vec
row) is skipped, with its stated reason, where the package is absent; the dev install the
CI jobs use carries it, so they run it, and so does any environment installed that way.
"""

from __future__ import annotations

import ast
import textwrap
import uuid
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from tests.docs import _md_blocks, _promoted_blocks
from tests.docs._md_blocks import (
    REPO_ROOT,
    block_digest,
    extract_exact_fenced_blocks,
    extract_python_blocks,
)
from tests.docs._promoted_blocks import (
    PromotedBlock,
    Shape,
    definition_problems,
    digest_problem,
    matching_blocks,
    missing_requirement,
    outcome_problems,
    registry_problems,
    row_problems,
    run_isolated,
)
from tests.docs._promoted_rows import PROMOTED_BLOCKS

#: Execution deadline for a probe that is expected to be killed. The deadline starts at
#: the child's readiness signal, after interpreter startup, so what it bounds is the
#: probe's own few lines; the probes prove the block had started before the kill, so a
#: short deadline cannot make them pass vacuously.
_KILL_DEADLINE_S = 4.0

#: How long a probe's child is held back before it signals readiness, and the execution
#: deadline given to a probe held back that long. The deadline is shorter than the delay, so
#: a runner that counted the start against the deadline would kill the child before the
#: block began; it is still far longer than the few lines the probe's block runs.
_SLOW_START_S = 3.0
_SHORT_DEADLINE_S = 2.0

#: Deadline for a probe that must finish. A run that hangs only fails after this long.
_FINISH_DEADLINE_S = 20.0


def _skip_unless_installed(row: PromotedBlock) -> None:
    """Skip, saying why, a row whose optional package is not installed here."""
    missing = missing_requirement(row)
    if missing is not None:
        pytest.skip(missing)


@pytest.mark.integration
@pytest.mark.parametrize(
    "row",
    PROMOTED_BLOCKS,
    ids=[f"{row.path}#{i}" for i, row in enumerate(PROMOTED_BLOCKS)],
)
def test_promoted_doc_block_runs(row: PromotedBlock, tmp_path: Path) -> None:
    """A promoted block, run in its own subprocess, completes its row's checks."""
    _skip_unless_installed(row)
    assert row_problems(row, tmp_path / "run") == []


@pytest.mark.integration
def test_an_exit_that_leaves_the_connection_open_fails_the_owned_connection_row(
    tmp_path: Path,
) -> None:
    """The row's closure check is taken at the exit, so a later explicit close cannot mask it."""
    row = next(r for r in PROMOTED_BLOCKS if r.anchor == "connection closed here")
    no_op_exit = (
        "from engrava import SqliteEngravaCore\n\n\n"
        "async def _no_op_exit(self, *exc_info):\n"
        "    return None\n\n\n"
        "SqliteEngravaCore.__aexit__ = _no_op_exit\n"
    )
    assert row_problems(replace(row, prelude=no_op_exit + row.prelude), tmp_path / "run") != []


@pytest.mark.integration
def test_a_read_only_opener_swapped_for_open_store_fails_its_row(tmp_path: Path) -> None:
    """The refusal is checked on the block's own view: a writable store there fails the row."""
    row = next(r for r in PROMOTED_BLOCKS if r.anchor == 'open_read_only("memory.db")')
    # The block imports open_read_only from engrava, so the swap is made on the package.
    swapped = "import engrava\n\nengrava.open_read_only = engrava.open_store\n"
    assert row_problems(replace(row, prelude=row.prelude + swapped), tmp_path / "run") != []


@pytest.mark.integration
def test_an_exit_that_leaves_the_connection_open_fails_the_agent_memory_row(
    tmp_path: Path,
) -> None:
    """The agent-memory row checks that the store the block opened is closed when it ends."""
    row = next(r for r in PROMOTED_BLOCKS if r.anchor == 'open_store("agent-memory.db"')
    no_op_exit = (
        "from engrava import SqliteEngravaCore\n\n\n"
        "async def _no_op_exit(self, *exc_info):\n"
        "    return None\n\n\n"
        "SqliteEngravaCore.__aexit__ = _no_op_exit\n"
    )
    assert row_problems(replace(row, prelude=no_op_exit + row.prelude), tmp_path / "run") != []


def _row_anchored(anchor: str) -> PromotedBlock:
    return next(r for r in PROMOTED_BLOCKS if r.anchor == anchor)


#: ``bulk_store`` replaced by an implementation that embeds the whole list in one call, as the
#: block's comment promises, and then commits each thought and its embedding on its own: the
#: provider's call count, the row counts and the stored embeddings are all as for the real one.
_COMMITS_EACH_THOUGHT = """
from engrava import SqliteEngravaCore


async def _commit_each(self, thoughts, *, deduplicate=False):
    await self._embedding_provider.embed_batch([thought.content for thought in thoughts])
    return [await self.create_thought(thought) for thought in thoughts]


SqliteEngravaCore.bulk_store = _commit_each
"""


@pytest.mark.integration
def test_a_bulk_store_that_commits_each_thought_fails_the_batch_row(tmp_path: Path) -> None:
    """The row asserts one transaction and one commit, so separate commits fail it."""
    row = _row_anchored("async def batch_ingest")
    problems = row_problems(replace(row, prelude=row.prelude + _COMMITS_EACH_THOUGHT), tmp_path)
    assert len(problems) == 1
    assert "one transaction and one commit" in problems[0]


@pytest.mark.integration
def test_a_bulk_store_that_embeds_each_thought_separately_fails_the_batch_row(
    tmp_path: Path,
) -> None:
    """The provider is asked once for the whole list; embedding one by one fails the row."""
    row = _row_anchored("async def batch_ingest")
    one_by_one = (
        "from engrava import SqliteEngravaCore\n\n\n"
        "async def _one_by_one(self, thoughts, *, deduplicate=False):\n"
        "    async with self.suspend_auto_commit():\n"
        "        return [await self.create_thought(thought) for thought in thoughts]\n\n\n"
        "SqliteEngravaCore.bulk_store = _one_by_one\n"
    )
    problems = row_problems(replace(row, prelude=row.prelude + one_by_one), tmp_path)
    assert len(problems) == 1
    assert "batches" in problems[0]


@pytest.mark.integration
def test_an_open_that_creates_the_index_but_does_not_backfill_it_fails_the_performance_row(
    tmp_path: Path,
) -> None:
    """The index is inspected right after the open: an empty index there fails the row."""
    row = _row_anchored("the vector backend")
    _skip_unless_installed(row)
    create_only = (
        "from engrava.infrastructure.sqlite.vector_sqlite_vec import SqliteVecSearchBackend\n\n\n"
        "async def _create_only(self, db, budget=None):\n"
        "    await self.ensure_index(db)\n\n\n"
        "SqliteVecSearchBackend.prepare_index = _create_only\n"
    )
    problems = row_problems(replace(row, prelude=create_only + row.prelude), tmp_path)
    assert len(problems) == 1
    assert "did not back-fill" in problems[0]


@pytest.mark.integration
def test_a_row_that_requires_a_missing_module_is_skipped_with_its_reason() -> None:
    """A requirement the environment lacks yields a stated reason, not a failure."""
    row = replace(
        _row_anchored("the vector backend"),
        requires={"module_that_is_not_installed_anywhere": "an optional extra for the probe"},
    )
    reason = missing_requirement(row)
    assert reason is not None
    assert "module_that_is_not_installed_anywhere" in reason
    assert "an optional extra for the probe" in reason
    assert missing_requirement(replace(row, requires={})) is None
    assert missing_requirement(replace(row, requires={"sys": "always present"})) is None


@pytest.mark.integration
def test_an_exit_that_leaves_the_store_open_fails_the_open_store_row(tmp_path: Path) -> None:
    """The open_store row checks the block's writable store is closed when the block ends."""
    row = _row_anchored('open_read_only("memory.db")')
    no_op_exit = (
        "from engrava import SqliteEngravaCore\n\n\n"
        "async def _no_op_exit(self, *exc_info):\n"
        "    return None\n\n\n"
        "SqliteEngravaCore.__aexit__ = _no_op_exit\n"
    )
    assert row_problems(replace(row, prelude=no_op_exit + row.prelude), tmp_path / "run") != []


@pytest.mark.integration
def test_a_manager_that_gives_every_service_one_database_fails_the_tenant_search_row(
    tmp_path: Path,
) -> None:
    """The search must return only the user's own thought, so a shared database fails the row."""
    row = _row_anchored('get_store("u1")  # u1.db')
    shares = (
        "from engrava import EngravaManager\n\n"
        "_get_store = EngravaManager.get_store\n\n\n"
        "async def _always_u1(self, service_name, **kwargs):\n"
        '    return await _get_store(self, "u1", **kwargs)\n\n\n'
        "EngravaManager.get_store = _always_u1\n"
    )
    problems = row_problems(replace(row, prelude=shares + row.prelude), tmp_path / "run")
    assert len(problems) == 1
    assert "AssertionError" in problems[0]


@pytest.mark.integration
def test_a_disabled_hygiene_policy_fails_the_hygiene_row(tmp_path: Path) -> None:
    """A disabled policy returns an empty result without scoring, so the row sees no pass."""
    row = _row_anchored(
        'from_config("engrava.yaml") as store:\n        result = await store.run_hygiene'
    )
    disabled = {
        "engrava.yaml": row.files["engrava.yaml"].replace("enabled: true", "enabled: false")
    }
    assert disabled != row.files
    problems = row_problems(replace(row, files=disabled), tmp_path / "run")
    assert len(problems) == 1
    assert "did not score the seeded thoughts" in problems[0]


@pytest.mark.integration
def test_a_changed_default_fails_the_row_whose_comment_calls_it_the_default(
    tmp_path: Path,
) -> None:
    """The block passes the documented address itself; the row compares it with the default."""
    row = _row_anchored("default Ollama address")
    other_default = (
        "from engrava import OllamaProvider\n\n"
        "_init = OllamaProvider.__init__\n\n\n"
        "def _init_with_another_default(self, *args, **kwargs):\n"
        '    if not args and "base_url" not in kwargs:\n'
        '        kwargs["base_url"] = "http://localhost:11435"\n'
        "    _init(self, *args, **kwargs)\n\n\n"
        "OllamaProvider.__init__ = _init_with_another_default\n"
    )
    problems = row_problems(replace(row, prelude=other_default + row.prelude), tmp_path / "run")
    assert len(problems) == 1
    assert "AssertionError" in problems[0]


def test_promoted_registry_follows_its_rules() -> None:
    """Every row says what it covers, has checks when exercised, and keeps files local."""
    assert registry_problems(PROMOTED_BLOCKS) == []


# ---------------------------------------------------------------------------
# Probes of the runner, on a synthetic page.
# ---------------------------------------------------------------------------


def _write_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str) -> None:
    """Make ``docs/probe.md`` under ``tmp_path`` the repository's only page."""
    monkeypatch.setattr(_md_blocks, "REPO_ROOT", tmp_path)
    page = tmp_path / "docs" / "probe.md"
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(f"# Probe\n\n```python\n{body}\n```\n", encoding="utf-8")


def _probe_row(tmp_path: Path, anchor: str, **fields: object) -> PromotedBlock:
    """Return a row for the synthetic page's block, pinned to the text now on the page."""
    block = extract_python_blocks(tmp_path / "docs" / "probe.md")[0]
    row = PromotedBlock(
        path="docs/probe.md",
        anchor=anchor,
        digest=block_digest(block.body),
        shape=Shape.EXERCISED,
        covers="a probe",
        checks="pass",
    )
    return replace(row, **fields)


def _run_probe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    body: str,
    *,
    anchor: str,
    deadline_s: float,
    **fields: object,
) -> tuple[list[str], Path]:
    """Run ``body`` as a promoted block; return the row's problems and its working dir."""
    _write_page(tmp_path, monkeypatch, body)
    workdir = tmp_path / "run"
    row = _probe_row(tmp_path, anchor, **fields)
    return row_problems(row, workdir, deadline_s=deadline_s), workdir


@pytest.mark.integration
def test_a_block_writes_only_inside_its_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A block that writes a file leaves it in its own directory, not in the caller's."""
    name = f"doc-block-probe-{uuid.uuid4().hex}.txt"
    stray = Path.cwd() / name
    try:
        problems, workdir = _run_probe(
            tmp_path,
            monkeypatch,
            f'from pathlib import Path\nPath("{name}").write_text("written")',
            anchor="write_text",
            deadline_s=_FINISH_DEADLINE_S,
        )
        assert problems == []
        assert (workdir / name).read_text(encoding="utf-8") == "written"
        assert not stray.exists()
    finally:
        stray.unlink(missing_ok=True)


@pytest.mark.integration
def test_a_block_writes_no_bytecode_into_the_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The child runs with bytecode writing off, so importing engrava leaves no cache files."""
    problems, workdir = _run_probe(
        tmp_path,
        monkeypatch,
        "import sys\n"
        "from pathlib import Path\n"
        'Path("flag.txt").write_text(str(sys.dont_write_bytecode))',
        anchor="dont_write_bytecode",
        deadline_s=_FINISH_DEADLINE_S,
    )
    assert problems == []
    assert (workdir / "flag.txt").read_text(encoding="utf-8") == "True"


@pytest.mark.integration
def test_a_block_that_never_completes_an_await_is_killed_at_the_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Awaiting something that never happens fails the row at the outer deadline."""
    body = textwrap.dedent(
        """
        import asyncio
        from pathlib import Path

        Path("started").write_text("yes")
        await asyncio.Event().wait()
        """
    ).strip()
    problems, workdir = _run_probe(
        tmp_path, monkeypatch, body, anchor="Event().wait()", deadline_s=_KILL_DEADLINE_S
    )
    assert (workdir / "started").is_file(), "the block never began, so the kill proves nothing"
    assert len(problems) == 1
    assert "docs/probe.md" in problems[0]
    assert "deadline" in problems[0]
    assert "startup" not in problems[0]


@pytest.mark.integration
def test_a_block_that_loops_without_yielding_is_killed_at_the_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Code that never reaches an await cannot be cancelled in-process; the deadline kills it."""
    body = textwrap.dedent(
        """
        from pathlib import Path

        Path("started").write_text("yes")
        while True:
            pass
        """
    ).strip()
    problems, workdir = _run_probe(
        tmp_path, monkeypatch, body, anchor="while True", deadline_s=_KILL_DEADLINE_S
    )
    assert (workdir / "started").is_file(), "the block never began, so the kill proves nothing"
    assert len(problems) == 1
    assert "deadline" in problems[0]
    assert "startup" not in problems[0]


def _hold_back_readiness(monkeypatch: pytest.MonkeyPatch, seconds: float) -> None:
    """Make every child sleep ``seconds`` before the driver starts, so before it is ready."""
    real = _promoted_blocks.runner_source

    def slow(prelude: str, block: str, checks: str, **kwargs: object) -> str:
        source = real(prelude, block, checks, **kwargs)  # type: ignore[arg-type]
        head, call = source.rsplit("\n\nmain(", 1)
        return f"{head}\n\nimport time\ntime.sleep({seconds!r})\n\nmain({call}"

    monkeypatch.setattr(_promoted_blocks, "runner_source", slow)


@pytest.mark.integration
def test_a_slow_start_does_not_count_against_the_execution_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A child that takes longer to start than the deadline still completes its block."""
    _hold_back_readiness(monkeypatch, _SLOW_START_S)
    problems, workdir = _run_probe(
        tmp_path,
        monkeypatch,
        'from pathlib import Path\nPath("done").write_text("yes")',
        anchor="write_text",
        deadline_s=_SHORT_DEADLINE_S,
    )
    assert problems == []
    assert (workdir / "done").is_file()


@pytest.mark.integration
@pytest.mark.parametrize(
    ("body", "anchor"),
    [
        (
            textwrap.dedent(
                """
                import asyncio
                from pathlib import Path

                Path("started").write_text("yes")
                await asyncio.Event().wait()
                """
            ).strip(),
            "Event().wait()",
        ),
        (
            'from pathlib import Path\n\nPath("started").write_text("yes")\nwhile True:\n    pass',
            "while True",
        ),
    ],
    ids=["await-never-completes", "never-yields"],
)
def test_the_execution_deadline_still_applies_after_a_slow_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str, anchor: str
) -> None:
    """A slow start moves the deadline's starting point; it does not remove the deadline."""
    _hold_back_readiness(monkeypatch, _SLOW_START_S)
    problems, workdir = _run_probe(
        tmp_path, monkeypatch, body, anchor=anchor, deadline_s=_SHORT_DEADLINE_S
    )
    assert (workdir / "started").is_file(), "the block never began, so the kill proves nothing"
    assert len(problems) == 1
    assert "killed at the" in problems[0]
    assert "startup" not in problems[0]


@pytest.mark.integration
def test_a_child_that_never_becomes_ready_is_reported_as_never_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The startup allowance is bounded: a child that never signals is killed and said so."""
    _hold_back_readiness(monkeypatch, 600.0)
    _write_page(tmp_path, monkeypatch, 'from pathlib import Path\nPath("done").write_text("yes")')
    block = matching_blocks(_probe_row(tmp_path, "write_text"))[0]
    outcome = run_isolated(
        prelude="",
        block=block.body,
        checks="",
        workdir=tmp_path / "run",
        deadline_s=_FINISH_DEADLINE_S,
        startup_s=1.0,
    )
    assert outcome.not_ready
    assert not outcome.timed_out
    assert not outcome.completed
    assert not (tmp_path / "run" / "done").exists()
    problems = outcome_problems(block, outcome, _FINISH_DEADLINE_S)
    assert len(problems) == 1
    assert "never became ready" in problems[0]
    assert "deadline" not in problems[0]


#: A block that opens a file-backed store over its own connection and never closes it, the
#: shape of the documentation's manual-connection snippets. An open connection keeps
#: aiosqlite's non-daemon worker thread alive, so without the closing epilogue the
#: interpreter would never exit.
_LEAVES_A_CONNECTION_OPEN = textwrap.dedent(
    """
    import aiosqlite
    from engrava import SqliteEngravaCore

    conn = await aiosqlite.connect("probe.db")
    conn.row_factory = aiosqlite.Row
    store = SqliteEngravaCore(conn)
    await store.ensure_schema()
    """
).strip()


@pytest.mark.integration
def test_a_connection_left_open_by_a_block_that_succeeds_is_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run finishes even though the block never closed its connection."""
    problems, workdir = _run_probe(
        tmp_path,
        monkeypatch,
        _LEAVES_A_CONNECTION_OPEN,
        anchor="aiosqlite.connect",
        deadline_s=_FINISH_DEADLINE_S,
    )
    assert problems == []
    assert (workdir / "probe.db").is_file()


@pytest.mark.integration
def test_a_connection_left_open_by_a_block_that_raises_is_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run ends at the block's own error, not at the deadline, and reports that error."""
    body = f'{_LEAVES_A_CONNECTION_OPEN}\nraise RuntimeError("the probe block failed")'
    _write_page(tmp_path, monkeypatch, body)
    block = matching_blocks(_probe_row(tmp_path, "aiosqlite.connect"))[0]
    outcome = run_isolated(
        prelude="",
        block=block.body,
        checks="",
        workdir=tmp_path / "run",
        deadline_s=_FINISH_DEADLINE_S,
    )
    assert not outcome.timed_out, outcome.stderr
    assert outcome.returncode != 0
    assert "the probe block failed" in outcome.stderr
    problems = outcome_problems(block, outcome, _FINISH_DEADLINE_S)
    assert len(problems) == 1
    assert "the probe block failed" in problems[0]


@pytest.mark.integration
def test_exiting_zero_from_inside_a_block_is_not_a_completed_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A block that ends the interpreter with status 0 does not pass its row."""
    problems, _ = _run_probe(
        tmp_path,
        monkeypatch,
        "import sys\nsys.exit(0)",
        anchor="sys.exit",
        deadline_s=_FINISH_DEADLINE_S,
    )
    assert len(problems) == 1
    assert "without completing" in problems[0]


@pytest.mark.integration
def test_a_block_cannot_reach_the_network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A connection attempt to a non-local address raises instead of leaving the host."""
    body = textwrap.dedent(
        """
        import socket

        try:
            socket.create_connection(("192.0.2.1", 80), timeout=1)
        except OSError as exc:
            assert "refused" in str(exc), exc
        else:
            raise AssertionError("the connection attempt did not raise")
        """
    ).strip()
    problems, _ = _run_probe(
        tmp_path, monkeypatch, body, anchor="create_connection", deadline_s=_FINISH_DEADLINE_S
    )
    assert problems == []


@pytest.mark.integration
def test_a_row_supplies_its_files_environment_prelude_and_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The prelude, files and environment reach the block; the checks see its names."""
    body = textwrap.dedent(
        """
        import os
        from pathlib import Path

        seen = (Path("input/data.txt").read_text(encoding="utf-8"), os.environ["PROBE_VARIABLE"])
        """
    ).strip()
    _write_page(tmp_path, monkeypatch, body)
    row = _probe_row(
        tmp_path,
        "PROBE_VARIABLE",
        prelude="bound_by_the_prelude = 41",
        checks="assert seen == ('payload', 'on'), seen\nassert bound_by_the_prelude == 41\n"
        "from pathlib import Path\nassert Path.home().is_relative_to(Path.cwd())",
        files={"input/data.txt": "payload"},
        env={"PROBE_VARIABLE": "on"},
    )
    assert row_problems(row, tmp_path / "run", deadline_s=_FINISH_DEADLINE_S) == []


@pytest.mark.integration
def test_a_failing_check_fails_the_row(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An assertion in the row's checks is what fails the row, and the message names the block."""
    _write_page(tmp_path, monkeypatch, "value = 1")
    row = _probe_row(tmp_path, "value = 1", checks="assert value == 2, value")
    problems = row_problems(row, tmp_path / "run", deadline_s=_FINISH_DEADLINE_S)
    assert len(problems) == 1
    assert "docs/probe.md:" in problems[0]
    assert "AssertionError" in problems[0]


@pytest.mark.integration
def test_a_block_that_calls_asyncio_run_needs_script_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Script mode runs a block that drives its own loop; the default mode cannot."""
    body = "import asyncio\n\nasyncio.run(asyncio.sleep(0))\nfinished = True"
    _write_page(tmp_path, monkeypatch, body)
    in_a_loop = _probe_row(tmp_path, "asyncio.run", checks="assert finished")
    assert len(row_problems(in_a_loop, tmp_path / "loop", deadline_s=_FINISH_DEADLINE_S)) == 1
    as_script = _probe_row(tmp_path, "asyncio.run", checks="assert finished", script=True)
    assert row_problems(as_script, tmp_path / "script", deadline_s=_FINISH_DEADLINE_S) == []


# ---------------------------------------------------------------------------
# The digest.
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_an_edit_inside_a_block_fails_its_row_until_the_row_is_reviewed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A one-character, syntax-valid, anchor-preserving edit fails the row, unrun."""
    name = f"ran-{uuid.uuid4().hex}"
    body = f'from pathlib import Path\n\nPath("{name}").write_text("x")\nlimit = 10'
    _write_page(tmp_path, monkeypatch, body)
    row = _probe_row(tmp_path, "limit = 1")
    workdir = tmp_path / "run"
    assert row_problems(row, workdir, deadline_s=_FINISH_DEADLINE_S) == []
    (workdir / name).unlink()

    page = tmp_path / "docs" / "probe.md"
    original = page.read_text(encoding="utf-8")
    page.write_text(original.replace("limit = 10", "limit = 11"), encoding="utf-8")
    problems = row_problems(row, workdir, deadline_s=_FINISH_DEADLINE_S)
    assert len(problems) == 1
    assert problems[0].startswith("docs/probe.md:")
    assert "changed after its row was reviewed" in problems[0]
    assert not (workdir / name).exists(), "a stale row must not run the changed block"

    page.write_text(original, encoding="utf-8")
    assert row_problems(row, workdir, deadline_s=_FINISH_DEADLINE_S) == []


def test_an_anchor_that_matches_no_block_or_two_blocks_fails_the_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A row binds exactly one block."""
    _write_page(tmp_path, monkeypatch, "value = 1")
    page = tmp_path / "docs" / "probe.md"
    row = _probe_row(tmp_path, "value = 1")
    page.write_text(page.read_text(encoding="utf-8") * 2, encoding="utf-8")
    assert "found 2" in row_problems(row, tmp_path / "run")[0]
    page.write_text("# Probe\n", encoding="utf-8")
    assert "found 0" in row_problems(row, tmp_path / "run")[0]


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        pytest.param({"digest": "abc"}, "not 16 hex characters", id="short-digest"),
        pytest.param({"covers": " "}, "must say what it invokes", id="no-covers"),
        pytest.param({"checks": ""}, "needs checks", id="exercised-without-checks"),
        pytest.param({"files": {"/etc/x": ""}}, "must stay inside", id="absolute-file"),
        pytest.param({"files": {"../x": ""}}, "must stay inside", id="escaping-file"),
    ],
)
def test_registry_rules_reject_a_malformed_row(fields: dict[str, object], expected: str) -> None:
    """Each rule a row follows is enforced, and a well-formed row passes them all."""
    good = PromotedBlock(
        path="docs/x.md",
        anchor="a",
        digest="0123456789abcdef",
        shape=Shape.EXERCISED,
        covers="something",
        checks="pass",
    )
    assert registry_problems((good,)) == []
    bad = replace(good, **fields)
    problems = registry_problems((bad,))
    assert len(problems) == 1
    assert expected in problems[0]


# ---------------------------------------------------------------------------
# The real rows.
# ---------------------------------------------------------------------------


def _row_ids() -> list[str]:
    return [f"{row.path}#{i}" for i, row in enumerate(PROMOTED_BLOCKS)]


def test_the_rows_keep_the_shape_they_were_reviewed_with() -> None:
    """The count of exercised and of construction-only rows is pinned, so a relabel is seen."""
    shapes = Counter(row.shape for row in PROMOTED_BLOCKS)
    assert shapes == {Shape.EXERCISED: 31, Shape.CONSTRUCTION_ONLY: 7}


@pytest.mark.parametrize("row", PROMOTED_BLOCKS, ids=_row_ids())
def test_what_a_promoted_block_defines_is_used_by_its_row(row: PromotedBlock) -> None:
    """Every function and class an exercised block defines is called or named by the row."""
    (block,) = matching_blocks(row)
    assert definition_problems(row, block) == []


def test_a_definition_nothing_uses_is_reported() -> None:
    """The rule has teeth: an unused definition, and a definition in a construction-only row."""
    block = _md_blocks.CodeBlock(
        path=Path("docs/probe.md"),
        rel="docs/probe.md",
        start_line=3,
        body="class Hooks:\n    pass\n\n\ndef helper():\n    pass\n\n\nhelper()",
    )
    row = PromotedBlock(
        path="docs/probe.md",
        anchor="Hooks",
        digest="0123456789abcdef",
        shape=Shape.EXERCISED,
        covers="a probe",
        checks="pass",
    )
    problems = definition_problems(row, block)
    assert len(problems) == 1
    assert "'Hooks'" in problems[0]
    assert definition_problems(replace(row, checks="Hooks()"), block) == []
    construction = definition_problems(replace(row, shape=Shape.CONSTRUCTION_ONLY), block)
    assert len(construction) == 2


def _copy_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, row: PromotedBlock, lines: list[str]
) -> None:
    """Write the row's page, as ``lines``, under ``tmp_path`` and point the tests at it."""
    page = tmp_path / row.path
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text("\n".join(lines), encoding="utf-8")
    monkeypatch.setattr(_md_blocks, "REPO_ROOT", tmp_path)


@pytest.mark.parametrize("row", PROMOTED_BLOCKS, ids=_row_ids())
def test_a_one_character_edit_inside_a_promoted_block_fails_its_row(
    row: PromotedBlock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A syntax-valid edit that keeps the anchor fails the row, unrun, naming the block.

    The edit is one trailing space on one line of the block, in a test copy of the page.
    The unedited block, which is what restoring it gives, passes the digest check.
    """
    (original,) = matching_blocks(row)
    assert digest_problem(row, original) is None
    lines = (REPO_ROOT / row.path).read_text(encoding="utf-8").split("\n")
    first = original.start_line - 1
    for offset in range(len(original.body.split("\n"))):
        edited = list(lines)
        edited[first + offset] += " "
        _copy_page(tmp_path, monkeypatch, row, edited)
        candidates = matching_blocks(row)
        if len(candidates) != 1 or candidates[0].body == original.body:
            continue
        try:
            ast.parse(candidates[0].body)
        except SyntaxError:
            continue
        problems = row_problems(row, tmp_path / "run")
        assert len(problems) == 1
        assert problems[0].startswith(f"{original.location}: ")
        assert "changed after its row was reviewed" in problems[0]
        assert not (tmp_path / "run").exists(), "a stale row must not run its block"
        return
    pytest.fail(f"no one-character edit of {original.location} keeps it valid and anchored")


#: A row whose configuration file mirrors a documented YAML block: the row's file, the
#: anchor of the page's YAML block and the top-level section the two must agree on. The row
#: runs the Python block against its own file, so without this tie a change to the page's
#: YAML would never reach a run.
_YAML_TIES: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "docs/guides/embeddings.md",
        "provider wired from config, auto_embed honoured",
        "engrava.yaml",
        "provider: sentence-transformer\n  model: all-MiniLM-L6-v2",
        "embeddings",
    ),
    (
        "docs/performance.md",
        "the vector backend",
        "engrava.yaml",
        "backend: sqlite-vec",
        "extensions",
    ),
)


def _yaml_tie_problems(
    path: str, anchor: str, file: str, yaml_anchor: str, section: str
) -> list[str]:
    """Compare the row's file with the page's YAML block on one section."""
    row = _promoted(path, anchor)
    page = _md_blocks.REPO_ROOT / path
    blocks = [b for b in extract_exact_fenced_blocks(page, "yaml") if yaml_anchor in b.body]
    if len(blocks) != 1:
        return [f"{path}: expected one YAML block containing {yaml_anchor!r}, found {len(blocks)}"]
    documented = yaml.safe_load(blocks[0].body)[section]
    used = yaml.safe_load(row.files[file])[section]
    if documented == used:
        return []
    message = (
        f"{blocks[0].location}: the page documents {section}: {documented!r}, but the row's "
        f"{file} runs the block with {used!r}"
    )
    return [message]


@pytest.mark.parametrize(("path", "anchor", "file", "yaml_anchor", "section"), _YAML_TIES)
def test_a_row_runs_with_the_configuration_the_page_documents(
    path: str, anchor: str, file: str, yaml_anchor: str, section: str
) -> None:
    """The configuration section a row writes is the one the page's YAML block shows."""
    assert _yaml_tie_problems(path, anchor, file, yaml_anchor, section) == []


def test_a_changed_yaml_block_breaks_the_tie_with_its_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Switching auto-embed off in the page's YAML makes the tie report the difference."""
    path, anchor, file, yaml_anchor, section = _YAML_TIES[0]
    text = (REPO_ROOT / path).read_text(encoding="utf-8")
    old = "  model: all-MiniLM-L6-v2\n  auto_embed: true"
    assert text.count(old) == 1
    page = tmp_path / path
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(text.replace(old, "  model: all-MiniLM-L6-v2\n  auto_embed: false"), "utf-8")
    monkeypatch.setattr(_md_blocks, "REPO_ROOT", tmp_path)
    problems = _yaml_tie_problems(path, anchor, file, yaml_anchor, section)
    assert len(problems) == 1
    assert "auto_embed" in problems[0]


def _promoted(path: str, anchor: str) -> PromotedBlock:
    return next(row for row in PROMOTED_BLOCKS if row.path == path and row.anchor == anchor)


#: The two lines of the embeddings page that switch auto-embed on, with the setting open.
_AUTO_EMBED_LINES = (
    "# auto_embed lives in the configuration.\n"
    "config = EngravaConfig(embeddings=EmbeddingConfig(auto_embed={}))"
)

#: A rename, or wiring lost, inside the part of a block a row exercises, and what the
#: failure must say. Each edit is made in a test copy of the page, with the row's digest
#: re-pinned so that the digest check passes and only the run can fail: a row that merely
#: compiled the block, or that never reached the changed part, would stay green here.
_RENAMES: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "docs/error-handling.md",
        "async def replace_and_reconcile",
        "await store.derive_existing(source.thought_id)",
        "await store.derive_existin(source.thought_id)",
        "derive_existin",
    ),
    (
        "docs/extension-hooks.md",
        "class SentenceSplitter(DefaultEngravaHooks):",
        "thought.content.split",
        "thought.contents.split",
        "AssertionError",
    ),
    (
        "docs/extensions.md",
        "on_store / on_retrieve now run during CRUD",
        "SqliteEngravaCore(conn, hooks=hooks)",
        "SqliteEngravaCore(conn, hooks=None)",
        "AssertionError",
    ),
    (
        "docs/mindql.md",
        "json_extract(metadata_json",
        'select_params=("a",)',
        'select_param=("a",)',
        "select_param",
    ),
    (
        "docs/configuration.md",
        'get_thought("abc")',
        'store.get_thought("abc")',
        'store.get_thoughts("abc")',
        "thought_ids must be a sequence of str, not a single str",
    ),
    (
        "docs/memory-hygiene.md",
        'from_config("engrava.yaml") as store:\n        result = await store.run_hygiene',
        "current_cycle=1000,",
        "current_cycl=1000,",
        "current_cycl",
    ),
    (
        "docs/api-reference.md",
        "await mgr.list_services()",
        'await mgr.delete_service("my-service")',
        'await mgr.delete_servic("my-service")',
        "delete_servic",
    ),
    (
        "docs/concurrency.md",
        "PRAGMA busy_timeout",
        "await store.ensure_schema()",
        "await store.ensure_schem()",
        "ensure_schem",
    ),
    (
        "docs/extensions.md",
        "class ExtendedStore(SqliteEngravaCore)",
        "super()._row_to_thought(row)",
        "super()._row_to_thoughts(row)",
        "_row_to_thoughts",
    ),
    (
        "docs/guides/embeddings.md",
        "async def batch_ingest",
        "store.bulk_store(thoughts)",
        "store.bulk_stor(thoughts)",
        "bulk_stor",
    ),
    (
        "docs/guides/agent-memory.md",
        'open_store("agent-memory.db"',
        "callback=my_embed_fn,",
        "callbak=my_embed_fn,",
        "callbak",
    ),
    (
        "docs/guides/embeddings.md",
        "point at any compatible API",
        'base_url="https://api.openai.com/v1",  # default; point at any compatible API',
        'base_ur="https://api.openai.com/v1",  # default; point at any compatible API',
        "base_ur",
    ),
    (
        "docs/guides/embeddings.md",
        "base_retry_delay_s=0.5,",
        "max_attempts=5,",
        "max_attempt=5,",
        "max_attempt",
    ),
    # A changed value a comment or the prose states, not a renamed name.
    (
        "docs/guides/embeddings.md",
        "base_retry_delay_s=0.5,",
        "max_attempts=5,",
        "max_attempts=6,",
        "AssertionError",
    ),
    (
        "docs/guides/embeddings.md",
        "point at any compatible API",
        'model_name="text-embedding-3-small",   # this is the default',
        'model_name="text-embedding-3-large",   # this is the default',
        "AssertionError",
    ),
    (
        "docs/guides/embeddings.md",
        "default Ollama address",
        'base_url="http://localhost:11434",      # default Ollama address',
        'base_url="http://localhost:11435",      # default Ollama address',
        "AssertionError",
    ),
    # Wiring the documentation itself writes, lost from the block while the rest of the page
    # is unchanged: the row must notice on the object the block opened, not on a store it
    # builds again with the same arguments.
    (
        "docs/guides/agent-memory.md",
        'open_store("agent-memory.db"',
        "config=config, embedding_provider=provider)",
        "config=config, embedding_provider=None)",
        "callback was never asked",
    ),
    (
        "docs/guides/agent-memory.md",
        'open_store("agent-memory.db"',
        "EmbeddingConfig(auto_embed=True)",
        "EmbeddingConfig(auto_embed=False)",
        "callback was never asked",
    ),
    (
        "docs/guides/agent-memory.md",
        'open_store("agent-memory.db"',
        'open_store("agent-memory.db", config=config, embedding_provider=provider)',
        'open_store("agent-memory.db", embedding_provider=provider)',
        "callback was never asked",
    ),
    (
        "docs/guides/embeddings.md",
        'SentenceTransformerProvider(model_name="all-MiniLM-L6-v2")\n# auto_embed lives',
        'open_store("engrava.db", config=config, embedding_provider=provider)',
        'open_store("engrava.db", config=config, embedding_provider=None)',
        "provider was not the one asked",
    ),
    (
        "docs/guides/embeddings.md",
        'SentenceTransformerProvider(model_name="all-MiniLM-L6-v2")\n# auto_embed lives',
        _AUTO_EMBED_LINES.format("True"),
        _AUTO_EMBED_LINES.format("False"),
        "provider was not the one asked",
    ),
    (
        "docs/guides/embeddings.md",
        'SentenceTransformerProvider(model_name="all-MiniLM-L6-v2")\n# auto_embed lives',
        'open_store("engrava.db", config=config, embedding_provider=provider)',
        'open_store("engrava.db", embedding_provider=provider)',
        "provider was not the one asked",
    ),
    (
        "docs/guides/embeddings.md",
        "provider wired from config, auto_embed honoured",
        'from_config("engrava.yaml")',
        'from_config("elsewhere.yaml")',
        "Config file not found",
    ),
    (
        "docs/extension-hooks.md",
        'hooks_class="engrava.extensions.structural_split.StructuralSplitProducer",',
        'open_store("engrava.db", config=config)',
        'open_store("engrava.db")',
        "AssertionError",
    ),
    (
        "docs/extension-hooks.md",
        'hooks_class="engrava.extensions.structural_split.StructuralSplitProducer",',
        "derive=DeriveGates(enabled=True)",
        "derive=DeriveGates(enabled=False)",
        "AssertionError",
    ),
    (
        "docs/concurrency.md",
        'get_store("tenant_a")',
        'store_b = await mgr.get_store("tenant_b")',
        'store_b = await mgr.get_store("tenant_a")',
        "AssertionError",
    ),
    # A plain constructor in place of the documented from_config call, over a connection the
    # block closes itself: the search works and the connection is closed, as with the
    # real block, but the block no longer opens the store the migration page describes, so no
    # index is created or back-filled on open.
    (
        "docs/performance.md",
        "the vector backend",
        (
            'async with await SqliteEngravaCore.from_config("engrava.yaml") as store:\n'
            "    result = await store.search_similar(query_vector, top_k=5)"
        ),
        (
            "import aiosqlite\n\n"
            'conn = await aiosqlite.connect("engrava.db")\n'
            "conn.row_factory = aiosqlite.Row\n"
            "async with SqliteEngravaCore(conn) as store:\n"
            "    result = await store.search_similar(query_vector, top_k=5)\n"
            "await conn.close()"
        ),
        "has no sqlite-vec backend",
    ),
)


#: A rename that removes the row's own anchor from the test copy: the copy is found by this
#: anchor instead (a line the edit leaves alone), and the row is re-pinned to it.
_COPY_ANCHORS: dict[tuple[str, str], str] = {
    ("docs/configuration.md", 'get_thought("abc")'): (
        "from engrava import load_config, SqliteEngravaCore"
    ),
}


@pytest.mark.integration
@pytest.mark.parametrize(
    ("path", "anchor", "old", "new", "expected"),
    _RENAMES,
    ids=[f"{path}:{old[:24]}" for path, _, old, _, _ in _RENAMES],
)
def test_a_rename_inside_the_exercised_part_fails_the_row_at_run_time(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    path: str,
    anchor: str,
    old: str,
    new: str,
    expected: str,
) -> None:
    """A renamed method, attribute or keyword in a promoted block fails its row's run."""
    row = _promoted(path, anchor)
    _skip_unless_installed(row)
    text = (REPO_ROOT / path).read_text(encoding="utf-8")
    assert text.count(old) == 1, f"{old!r} must occur exactly once in {path}"
    _copy_page(tmp_path, monkeypatch, row, text.replace(old, new, 1).split("\n"))
    if (path, anchor) in _COPY_ANCHORS:
        row = replace(row, anchor=_COPY_ANCHORS[path, anchor])
    (block,) = matching_blocks(row)
    assert digest_problem(row, block) is not None
    row = replace(row, digest=block_digest(block.body))
    problems = row_problems(row, tmp_path / "run")
    assert len(problems) == 1, "the rename went unnoticed"
    assert expected in problems[0], problems[0]
