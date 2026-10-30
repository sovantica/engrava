"""The benchmark runners open the database they are given as a file, never as a URI.

A SQLite built with URI handling on reads a name that starts with ``file:`` as a
URI even when the caller does not ask for one. Each runner hands its connection
an absolute name, so a relative ``file:`` name is a file name on every build.

The embedding provider is a scripted stand-in: these tests are about which file
is opened, not about what is embedded, and they run without the local-embeddings
extras.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import TYPE_CHECKING

from engrava.benchmarks.longmemeval import load_dataset
from engrava.benchmarks.longmemeval.runner import run_longmemeval
from engrava.benchmarks.synthetic.evaluate import evaluate_run, measure_synthesis_coverage
from engrava.benchmarks.synthetic.generate import generate_dataset
from tests._embedding_coverage_support import ScriptedProvider, hashed_vector

if TYPE_CHECKING:
    import pytest

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "longmemeval_tiny.json"


async def test_the_synthetic_evaluation_opens_a_file_prefixed_path_as_that_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    await evaluate_run(
        [],
        dreaming_enabled=False,
        embedding_provider=ScriptedProvider(vector=hashed_vector),
        db_path=Path("file:evaluate.db"),
    )

    assert (tmp_path / "file:evaluate.db").is_file()
    assert not (tmp_path / "evaluate.db").exists()


async def test_the_synthesis_coverage_opens_a_file_prefixed_path_as_that_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    coverage = await measure_synthesis_coverage(
        generate_dataset(
            seed=20260508,
            n_conversations=1,
            avg_turns_per_conversation=12,
            distraction_density=0.3,
        ),
        embedding_provider=ScriptedProvider(vector=hashed_vector),
        db_path=Path("file:coverage.db"),
    )

    assert 0.0 <= coverage <= 1.0
    assert (tmp_path / "file:coverage.db").is_file()
    assert not (tmp_path / "coverage.db").exists()


async def test_the_longmemeval_runner_opens_files_under_a_file_prefixed_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    shutil.copy(FIXTURE_PATH, cache / "longmemeval_oracle.json")
    questions = load_dataset(variant="oracle", cache_dir=cache)[:1]
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)

    await run_longmemeval(
        questions,
        dreaming_enabled=False,
        embedding_provider=ScriptedProvider(vector=hashed_vector),
        db_path=Path("file:lme"),
    )

    assert len(list((work / "file:lme").glob("lme-*.sqlite"))) == 1
    assert not (work / "lme").exists()
