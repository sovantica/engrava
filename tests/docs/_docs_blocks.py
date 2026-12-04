"""Discover the documented bash blocks, give each its start state, and run them.

:func:`discover_blocks` takes its root as a parameter, so a control can run it on a scratch
copy of the pages. :class:`BlockExecutor` runs a block in a fresh sandbox built from the
template, applying the block's registry row: its variant files, extra seeds and setup
commands, or the end state of the earlier block it chains from (with that block's UUID
bindings). A run keeps its sandbox only when a later block starts from it.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from typing import TYPE_CHECKING

from tests.docs._docs_checks import BlockSpec, recorders_for
from tests.docs._docs_lines import BlockRun, prepare_lines, run_lines
from tests.docs._docs_pages import fenced_blocks
from tests.docs._docs_sandbox import (
    DEFAULT_TIMEOUT,
    Sandbox,
    build_environment,
    make_sandbox,
    run_process,
    write_launchers,
)
from tests.docs._docs_template import populate_sandbox, seed_records
from tests.docs._docs_transcripts import Bindings, compare_transcript
from tests.docs._md_blocks import CodeBlock, block_digest, exemption_digest_problems
from tests.docs.test_docs_shell_examples import (
    EXEMPT_BASH_BLOCKS,
    _anchor_matches,
    _command_line_candidates,
    _is_session_transcript,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from pathlib import Path

#: Top-level sandbox entries that belong to the sandbox, not to a block's data.
_SANDBOX_OWN = frozenset({"bin", "home", "tmp", "support", "hf"})


def discover_blocks(
    root: Path,
    exempt_rows: Iterable[tuple[str, str, object, str]] = EXEMPT_BASH_BLOCKS,
) -> list[CodeBlock]:
    """Return every non-exempt ``bash`` block under ``root``, in page order.

    A block is exempt while it still has the text its registry row was written for, as in
    the suite's own bash census.

    Args:
        root: A tree with ``README.md`` and ``docs/``.
        exempt_rows: ``(page, anchor, reason, digest)`` rows of the exemption registry.

    """
    every = fenced_blocks(root, "bash")
    exempt: set[str] = set()
    for rel, anchor, _reason, digest in exempt_rows:
        matches = [b for b in every if b.rel == rel and _anchor_matches(anchor, b.body)]
        if len(matches) == 1 and block_digest(matches[0].body) == digest:
            exempt.add(matches[0].location)
    return [block for block in every if block.location not in exempt]


def locate(blocks: Sequence[CodeBlock], rel: str, anchor: str) -> CodeBlock:
    """Return the one block of ``rel`` whose text holds ``anchor``.

    Raises:
        AssertionError: When the anchor matches no block, or several.

    """
    matches = [b for b in blocks if b.rel == rel and _anchor_matches(anchor, b.body)]
    assert len(matches) == 1, (
        f"anchor {anchor!r} matched {len(matches)} bash blocks in {rel} (want exactly 1)"
    )
    return matches[0]


def resolve_specs(blocks: Sequence[CodeBlock], specs: Sequence[BlockSpec]) -> dict[str, BlockSpec]:
    """Map block location to registry row; every row must name exactly one block.

    Raises:
        AssertionError: Naming every row whose block no longer exists, or is ambiguous.

    """
    resolved: dict[str, BlockSpec] = {}
    problems: list[str] = []
    for spec in specs:
        try:
            block = locate(blocks, spec.rel, spec.anchor)
        except AssertionError as exc:
            problems.append(str(exc))
            continue
        resolved[block.location] = spec
    assert not problems, "registry rows with no block: " + "; ".join(problems)
    return resolved


def registry_digest_problems(blocks: Sequence[CodeBlock], specs: Sequence[BlockSpec]) -> list[str]:
    """Describe every registry row whose block no longer has the text it was written for."""
    return exemption_digest_problems(
        "SPECS", [(locate(blocks, spec.rel, spec.anchor), spec.digest) for spec in specs]
    )


def line_texts(block: CodeBlock) -> list[str]:
    """Return the block's command lines, exactly as the page has them (joined continuations)."""
    texts: list[str] = []
    for candidate in _command_line_candidates(block.body):
        assert candidate.refusal is None, f"{block.location}: {candidate.refusal}"
        if candidate.text:
            texts.append(candidate.text)
    return texts


def is_transcript(block: CodeBlock) -> bool:
    """Whether the block is a session transcript."""
    return _is_session_transcript(block.body)


@dataclass
class Execution:
    """One executed block."""

    block: CodeBlock
    spec: BlockSpec
    texts: list[str]
    run: BlockRun
    chain_bindings: Bindings


def copy_end_state(source: Sandbox, destination: Sandbox) -> None:
    """Copy what a block left behind (its data, not the sandbox's own directories)."""
    for entry in source.path.iterdir():
        if entry.name in _SANDBOX_OWN:
            continue
        target = destination.path / entry.name
        if entry.is_dir():
            shutil.copytree(entry, target, dirs_exist_ok=True)
        else:
            shutil.copy2(entry, target)


class BlockExecutor:
    """Run blocks once each, in dependency order, and keep what a chain needs.

    Args:
        template: The built fixture template.
        base: A directory to create the sandboxes under.
        blocks: The discovered blocks.
        specs: The registry, resolved to the blocks.
        timeout: Seconds a block may run.

    """

    def __init__(
        self,
        template: Path,
        base: Path,
        blocks: Sequence[CodeBlock],
        specs: Mapping[str, BlockSpec],
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self._template = template
        self._base = base
        self._blocks = list(blocks)
        self._specs = dict(specs)
        self._timeout = timeout
        self._cache: dict[str, Execution] = {}
        self._counter = 0
        self._chain_sources = {
            locate(self._blocks, *spec.chain_from).location
            for spec in self._specs.values()
            if spec.chain_from is not None
        }

    def spec_of(self, block: CodeBlock) -> BlockSpec:
        """Return the block's registry row, or the default row of a block with none."""
        return self._specs.get(block.location, BlockSpec(block.rel, "", ""))

    def _new_sandbox(self) -> Sandbox:
        self._counter += 1
        sandbox = make_sandbox(self._base / f"sandbox-{self._counter}")
        write_launchers(sandbox)
        return sandbox

    def _start(self, spec: BlockSpec, sandbox: Sandbox) -> Bindings:
        """Build the block's start state; return the bindings it inherits."""
        if spec.start == "empty":
            return Bindings()
        if spec.start == "chain":
            assert spec.chain_from is not None
            source = self.execute(locate(self._blocks, *spec.chain_from))
            copy_end_state(source.run.sandbox, sandbox)
            return self.bindings(source.block)
        populate_sandbox(
            self._template,
            sandbox,
            snapshots=spec.snapshots,
            variants=dict(spec.variants),
            services_config=spec.services_config,
        )
        return Bindings()

    def bindings(self, block: CodeBlock) -> Bindings:
        """Return the UUID bindings a transcript block ends with, including its chain's."""
        execution = self.execute(block)
        bindings = Bindings(
            dict(execution.chain_bindings.forward), dict(execution.chain_bindings.backward)
        )
        if is_transcript(block):
            compare_transcript(block.location, block.body, execution.run, bindings)
        return bindings

    def fresh_start(self, block: CodeBlock) -> tuple[Sandbox, Bindings, BlockSpec]:
        """Build the block's start state in a new sandbox, as its registry row says.

        Returns:
            The sandbox, the UUID bindings the block inherits, and the block's row.

        """
        spec = self.spec_of(block)
        sandbox = self._new_sandbox()
        chain_bindings = self._start(spec, sandbox)
        seed_records(sandbox, spec.seeds)
        for arguments in spec.setup:
            result = run_process(
                [str(sandbox.bin_dir / "engrava"), *arguments],
                cwd=sandbox.path,
                env=build_environment(sandbox),
            )
            assert result.returncode == 0, (
                f"{block.location}: setup {arguments!r} failed: {result.output!r}"
            )
        return sandbox, chain_bindings, spec

    def execute(self, block: CodeBlock) -> Execution:
        """Run a block (once) in a fresh sandbox built from its registry row."""
        if block.location in self._cache:
            return self._cache[block.location]
        sandbox, chain_bindings, spec = self.fresh_start(block)
        texts = line_texts(block)
        prepared = prepare_lines(
            texts, sandbox, label=block.location, rewrite=chain_bindings.forward
        )
        run = run_lines(
            sandbox,
            prepared,
            label=block.location,
            recorders=recorders_for(spec, texts, block.location),
            timeout=self._timeout,
        )
        if block.location not in self._chain_sources:
            shutil.rmtree(sandbox.path, ignore_errors=True)
        execution = Execution(block, spec, texts, run, chain_bindings)
        self._cache[block.location] = execution
        return execution

    def cleanup(self) -> None:
        """Delete every sandbox this executor kept."""
        shutil.rmtree(self._base, ignore_errors=True)
