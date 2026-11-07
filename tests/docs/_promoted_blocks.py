"""Rows and runner for documentation blocks that are exercised in their own subprocess.

A block that stays "compile-only" is checked for syntax and for importable names, so a
renamed method inside it goes unnoticed. A block listed in ``PROMOTED_BLOCKS``
(``tests/docs/_promoted_rows.py``) is run, and the run is meant to exercise it, not
merely to exit 0:

* every function, method and class override the block defines is invoked by the row's
  ``checks`` (with fixtures where needed);
* every concrete claim the block's prose or comments make about a result is asserted by
  the row, or the row carries the ``CONSTRUCTION_ONLY`` label, which claims only that
  the documented names and arguments exist and is used only where the block itself does
  no more;
* the names the block assumes are bound by the row's own ``prelude``, and the files and
  environment it needs belong to the row too.

Each row runs in its own subprocess (``_block_driver.py`` is the script it executes),
in a fresh working directory holding the row's files, with the row's environment, under
an outer deadline that covers execution and cleanup. The deadline starts when the child
signals that it is ready, after interpreter startup; startup has its own bounded
allowance, so a slow start can neither fail a row nor hide a block that never began.
Where a block opens a store and then does nothing with it, the row runs its assertions on
the object the block opened (see ``_exercise_before_close`` in the rows module), so they
hold for the wiring the documentation wrote. Each row also carries the digest of
its block's text: a block edited under an unchanged anchor fails its row until the row is
reviewed, so a stale prelude can never keep running against a changed block.
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path, PurePosixPath

from tests.docs import _block_driver, _md_blocks
from tests.docs._md_blocks import CodeBlock, block_digest, extract_python_blocks
from tests.docs.test_docs_examples_execute import _isolated_child_env

#: Outer deadline for one block, in seconds. A block takes well under a second; the
#: margin absorbs a loaded CI host. It is applied by the parent, to the child process
#: from the moment the child signals that it is ready (see ``STARTUP_ALLOWANCE_S``), so
#: it bounds code that never yields to an event loop as well as code that never
#: completes an await.
DEADLINE_S = 60.0

#: How long the child may take to start, in seconds: interpreter startup and the
#: driver's own setup, up to the readiness signal. It is a separate allowance, so a
#: slow start does not consume the execution deadline. A child that does not signal in
#: this time is killed and reported as one that never started.
STARTUP_ALLOWANCE_S = 120.0

_STARTUP_POLL_S = 0.01

_RUNNER_NAME = "doc_block_runner.py"
_DIGEST_RE = re.compile(r"[0-9a-f]{16}")


class Shape(Enum):
    """What a promoted row proves about its block."""

    #: The row invokes what the block defines and asserts what its prose claims.
    EXERCISED = "exercised"
    #: The row claims only that the documented names and arguments exist: the block
    #: itself does no more than construct, so there is nothing further to assert.
    CONSTRUCTION_ONLY = "construction-only"


@dataclass(frozen=True)
class PromotedBlock:
    """One documentation block promoted out of the compile-only list.

    Attributes:
        path: Markdown path relative to the repository root.
        anchor: A substring unique to the block within its file.
        digest: ``block_digest`` of the block's text when the row was reviewed.
        shape: What the run proves; see :class:`Shape`.
        covers: One line naming the invocations and assertions of the row, or, for a
            construction-only row, the construction it checks.
        prelude: Code run before the block that binds the names the block assumes.
        checks: Code run after the block (top-level ``await`` allowed): the row's
            invocations and assertions.
        files: Files written into the working directory before the run, by relative path.
        env: Environment variables set for the run, over the isolated base environment.
        script: Run the prelude and the block as a plain script with no event loop
            running, for a block that calls ``asyncio.run`` itself.
        requires: Importable module names the run needs, each with the reason it may be
            missing. A row whose module is not installed is skipped, saying why, instead
            of failing; it is for an optional extra that the documentation's own feature
            needs and that the test environment normally installs.
    """

    path: str
    anchor: str
    digest: str
    shape: Shape
    covers: str
    prelude: str = ""
    checks: str = ""
    files: dict[str, str] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)
    script: bool = False
    requires: dict[str, str] = field(default_factory=dict)


def missing_requirement(row: PromotedBlock) -> str | None:
    """Return why a row cannot run here, or ``None`` when everything it requires is importable."""
    for module, reason in row.requires.items():
        if importlib.util.find_spec(module) is None:
            return f"{row.path}: the module {module!r} is not installed ({reason})"
    return None


@dataclass(frozen=True)
class RunOutcome:
    """What one isolated run did.

    Attributes:
        returncode: The child's exit status, or the negative signal number when the
            parent killed it.
        stdout: Everything the child wrote to standard output.
        stderr: Everything the child wrote to standard error.
        timed_out: The parent killed the child at the execution deadline.
        not_ready: The parent killed the child because it never signalled readiness
            within the startup allowance.
    """

    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    not_ready: bool = False

    @property
    def completed(self) -> bool:
        """Whether the run exited 0 and printed the driver's completion marker last."""
        lines = self.stdout.rstrip().splitlines()
        return (
            not self.timed_out
            and not self.not_ready
            and self.returncode == 0
            and bool(lines)
            and lines[-1] == _block_driver.COMPLETED
        )


def runner_source(prelude: str, block: str, checks: str, *, script: bool, ready: str = "") -> str:
    """Return the generated runner script for one run.

    The script is the driver's text followed by one call that carries the three source
    texts as string literals, so what runs is exactly the row's text and the block's.

    Args:
        prelude: Code that binds the names the block assumes.
        block: The documentation block's text.
        checks: The row's invocations and assertions.
        script: Whether the block drives its own ``asyncio.run`` (see the driver).
        ready: The path the driver creates once it is set up, or empty for none.

    Returns:
        The source of the script to run.
    """
    driver = Path(_block_driver.__file__).read_text(encoding="utf-8")
    call = f"main({prelude!r}, {block!r}, {checks!r}, script={script!r}, ready={ready!r})"
    return f"{driver}\n\n{call}\n"


def _child_env(workdir: Path, extra: dict[str, str]) -> dict[str, str]:
    """Return the isolated base environment with every cache directory inside ``workdir``.

    Nothing a block does can then reach the invoking user's home or caches, and the
    offline flags of the base environment keep a model library from trying to download.
    """
    env = _isolated_child_env()
    scratch = workdir / ".doc-block"
    for variable, name in (
        ("HOME", "home"),
        ("TMPDIR", "tmp"),
        ("HF_HOME", "hf"),
        ("XDG_CACHE_HOME", "cache"),
    ):
        directory = scratch / name
        directory.mkdir(parents=True, exist_ok=True)
        env[variable] = str(directory)
    env.update(extra)
    return env


def _kill(process: subprocess.Popen[str]) -> None:
    """Kill the child and everything it started (it leads its own process group)."""
    if hasattr(os, "killpg"):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
    else:  # pragma: no cover - the suite runs on POSIX hosts
        process.kill()


def run_isolated(
    *,
    prelude: str,
    block: str,
    checks: str,
    workdir: Path,
    files: dict[str, str] | None = None,
    env: dict[str, str] | None = None,
    script: bool = False,
    deadline_s: float = DEADLINE_S,
    startup_s: float = STARTUP_ALLOWANCE_S,
) -> RunOutcome:
    """Run one block in its own subprocess, in ``workdir``, under an outer deadline.

    The child signals readiness once the interpreter is up and the driver is set up.
    The parent waits for that signal for at most ``startup_s``, then gives the child
    ``deadline_s`` to finish, so the deadline measures the row and not the start.

    Args:
        prelude: Code that binds the names the block assumes.
        block: The documentation block's text.
        checks: The row's invocations and assertions.
        workdir: The child's working directory. Created if missing; the row's files are
            written into it and the generated runner script lives in it.
        files: Files to write into ``workdir`` first, by relative path.
        env: Environment variables for the child, over the isolated base environment.
        script: Whether the block drives its own ``asyncio.run``.
        deadline_s: Seconds, from the child's readiness signal, after which the child is
            killed. The deadline covers the prelude, the block, the checks and the
            connection-closing epilogue alike.
        startup_s: Seconds the child may take to signal readiness before it is killed.

    Returns:
        What the run did. A run killed at the deadline has ``timed_out`` set, and one
        killed before it signalled readiness has ``not_ready`` set.
    """
    workdir.mkdir(parents=True, exist_ok=True)
    for relative, text in (files or {}).items():
        target = workdir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    runner = workdir / _RUNNER_NAME
    env_vars = _child_env(workdir, env or {})
    ready = workdir / ".doc-block" / "ready"
    ready.unlink(missing_ok=True)
    runner.write_text(
        runner_source(prelude, block, checks, script=script, ready=str(ready)), encoding="utf-8"
    )
    # -P keeps the script's directory and the working directory off sys.path, so a file
    # a row writes next to the block can never shadow an importable module; -B keeps the
    # child from writing bytecode caches into the checkout it imports from.
    process = subprocess.Popen(  # noqa: S603 - trusted, repo-authored doc block
        [sys.executable, "-P", "-B", str(runner)],
        cwd=workdir,
        env=env_vars,
        # Closing stdin removes a stdin-inheritance wedge under pytest's capture.
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
    )
    startup_ends = time.monotonic() + startup_s
    while not ready.exists() and process.poll() is None:
        if time.monotonic() >= startup_ends:
            _kill(process)
            stdout, stderr = process.communicate()
            return RunOutcome(process.returncode, stdout, stderr, timed_out=False, not_ready=True)
        time.sleep(_STARTUP_POLL_S)
    timed_out = False
    try:
        stdout, stderr = process.communicate(timeout=deadline_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill(process)
        stdout, stderr = process.communicate()
    return RunOutcome(process.returncode, stdout, stderr, timed_out)


def matching_blocks(row: PromotedBlock) -> list[CodeBlock]:
    """Return every block of the row's page whose text contains the row's anchor."""
    path = _md_blocks.REPO_ROOT / row.path
    return [b for b in extract_python_blocks(path) if row.anchor in b.body]


def digest_problem(row: PromotedBlock, block: CodeBlock) -> str | None:
    """Describe the mismatch between a row's digest and its block's text, if any."""
    current = block_digest(block.body)
    if current == row.digest:
        return None
    return (
        f"{block.location}: the block anchored on {row.anchor!r} changed after its row was "
        f"reviewed (row digest {row.digest!r}, current {current!r}). The row no longer "
        f"applies. Review its prelude and checks against the new text, then set its digest "
        f"to {current!r}."
    )


def outcome_problems(block: CodeBlock, outcome: RunOutcome, deadline_s: float) -> list[str]:
    """Describe a run that did not complete, naming the block."""
    if outcome.completed:
        return []
    output = f"--- stdout ---\n{outcome.stdout}\n--- stderr ---\n{outcome.stderr}"
    if outcome.not_ready:
        message = (
            f"{block.location}: the run never became ready within the startup allowance, so "
            f"the block did not start.\n{output}"
        )
        return [message]
    if outcome.timed_out:
        return [f"{block.location}: killed at the {deadline_s:g}s deadline.\n{output}"]
    return [f"{block.location}: exited {outcome.returncode} without completing.\n{output}"]


def row_problems(
    row: PromotedBlock,
    workdir: Path,
    *,
    deadline_s: float = DEADLINE_S,
) -> list[str]:
    """Check one row against the current page and run it; return what is wrong.

    A row whose block text no longer matches its digest is reported without being run,
    so the failure names the edit rather than a downstream error.

    Args:
        row: The row to check.
        workdir: The working directory for the run.
        deadline_s: The outer deadline, in seconds.

    Returns:
        One message per problem, each naming the block; empty when the row passes.
    """
    blocks = matching_blocks(row)
    if len(blocks) != 1:
        message = (
            f"{row.path}: expected exactly one block containing the anchor {row.anchor!r}, "
            f"found {len(blocks)}. Update the row in tests/docs/_promoted_rows.py."
        )
        return [message]
    block = blocks[0]
    stale = digest_problem(row, block)
    if stale is not None:
        return [stale]
    outcome = run_isolated(
        prelude=row.prelude,
        block=block.body,
        checks=row.checks,
        workdir=workdir,
        files=row.files,
        env=row.env,
        script=row.script,
        deadline_s=deadline_s,
    )
    return outcome_problems(block, outcome, deadline_s)


def registry_problems(rows: tuple[PromotedBlock, ...]) -> list[str]:
    """Check the rules every row must follow, independent of any block's text.

    Args:
        rows: The registry.

    Returns:
        One message per violated rule; empty when every row follows them.
    """
    problems: list[str] = []
    for row in rows:
        name = f"{row.path}:{row.anchor!r}"
        if not _DIGEST_RE.fullmatch(row.digest):
            problems.append(f"{name}: the digest {row.digest!r} is not 16 hex characters")
        if not row.covers.strip():
            problems.append(f"{name}: the row must say what it invokes and asserts")
        if row.shape is Shape.EXERCISED and not row.checks.strip():
            problems.append(
                f"{name}: an exercised row needs checks (invocations and assertions); "
                f"a block that does no more than construct is CONSTRUCTION_ONLY"
            )
        for module, reason in row.requires.items():
            if not module.isidentifier() or not reason.strip():
                problems.append(
                    f"{name}: a requirement is a module name and the reason it may be absent"
                )
        for relative in row.files:
            pure = PurePosixPath(relative)
            if pure.is_absolute() or ".." in pure.parts:
                problems.append(f"{name}: the file {relative!r} must stay inside the working dir")
    return problems


def definition_problems(row: PromotedBlock, block: CodeBlock) -> list[str]:
    """Check a row against the rule for what a block defines.

    An exercised row must use every function and class its block defines at top level,
    by calling it in the block or by naming it in the row's checks: a definition nothing
    uses is dead code, and a clean exit would say nothing about it. A construction-only
    row is only for a block that defines nothing, because it claims no more than that
    the documented names and arguments exist.

    Args:
        row: The row.
        block: The block the row binds.

    Returns:
        One message per violation; empty when the row follows the rule.
    """
    tree = ast.parse(block.body)
    defined = [
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    if row.shape is Shape.CONSTRUCTION_ONLY:
        return [
            f"{block.location}: a construction-only row's block must define nothing, "
            f"but it defines {name!r}"
            for name in defined
        ]
    called = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    named_in_checks = {
        node.id for node in ast.walk(ast.parse(row.checks)) if isinstance(node, ast.Name)
    }
    return [
        f"{block.location}: the block defines {name!r} and neither the block nor the row's "
        f"checks use it"
        for name in defined
        if name not in called and name not in named_in_checks
    ]
