"""Session fixtures shared by the documentation-run tests.

The fixture template is built once per session, in process, through the library, under the
network guard and with a clean environment. What the process looked like while it was built is
kept (:class:`TemplateBuild`), so a test can show the guard was active there. The block
executor runs each documented bash block once, so the transcript, outcome and effect tests all
read the same run.

Nothing here is ``autouse``: the existing documentation tests are unaffected. Each
documentation-run module applies the guard to its own tests through its own ``autouse``
fixture.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest

from tests.docs import _network_guard
from tests.docs._docs_blocks import BlockExecutor, discover_blocks, resolve_specs
from tests.docs._docs_pages import REPO_ROOT
from tests.docs._docs_sandbox import hermetic_process, process_ledger
from tests.docs._docs_synthetic import probe_guard_refusals
from tests.docs._docs_template import build_template

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@dataclass(frozen=True)
class TemplateBuild:
    """The template, and what the test process looked like while it was built.

    Attributes:
        path: The built template.
        guard_probes: Whether the guard was the outermost socket layer at each observation
            the build made (its start, after the stores were written, its end).
        refusals: At each of those observations, which socket entry points the guard
            refused when the shared refusal probe tried them all.
        attempts: What the recording transport under the guard was asked to reach.
        extensions_disabled: Whether ``ENGRAVA_DISABLE_EXTENSIONS=1`` was set.
        foreign_engrava_variables: Any other ``ENGRAVA_*`` variable that was set.

    """

    path: Path
    guard_probes: tuple[bool, ...]
    refusals: tuple[dict[str, bool], ...]
    attempts: tuple[str, ...]
    extensions_disabled: bool
    foreign_engrava_variables: tuple[str, ...]


@pytest.fixture(scope="session")
def docs_template_build(tmp_path_factory: pytest.TempPathFactory) -> TemplateBuild:
    """Build the fixture template once, under the guard and with a clean environment."""
    base = tmp_path_factory.mktemp("docs-run-template")
    home = base / "home"
    home.mkdir()
    probes: list[bool] = []
    refusals: list[dict[str, bool]] = []

    def observe() -> None:
        probes.append(_network_guard.is_installed())
        refusals.append(probe_guard_refusals())

    with process_ledger(), hermetic_process(home) as transport:
        path = build_template(base / "template", observe=observe)
        return TemplateBuild(
            path,
            tuple(probes),
            tuple(refusals),
            tuple(transport.attempts),
            os.environ.get("ENGRAVA_DISABLE_EXTENSIONS") == "1",
            tuple(
                name
                for name in os.environ
                if name.startswith("ENGRAVA_") and name != "ENGRAVA_DISABLE_EXTENSIONS"
            ),
        )


@pytest.fixture(scope="session")
def docs_template(docs_template_build: TemplateBuild) -> Path:
    """The built fixture template."""
    return docs_template_build.path


@pytest.fixture(scope="session")
def docs_executor(
    docs_template: Path, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[BlockExecutor]:
    """Run each documented bash block at most once, with the registry of the run module."""
    from tests.docs import test_docs_shell_examples_run as run_layer

    blocks = discover_blocks(REPO_ROOT)
    executor = BlockExecutor(
        docs_template,
        tmp_path_factory.mktemp("docs-run-blocks"),
        blocks,
        resolve_specs(blocks, run_layer.SPECS),
    )
    yield executor
    executor.cleanup()
