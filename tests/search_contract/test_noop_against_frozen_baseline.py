"""Without the newer optional arguments, the read calls run the same SQL and return the same rows.

The valid-time and visibility-column filters thread new optional arguments through the
listing, the count, ``search_hybrid`` and ``recall``. Left out, they must change nothing: not
the ordered SQL statements a call runs, not the values bound to them, not the ids, order,
scores or counts it returns.

The baseline is a golden (``goldens/noop_sql_and_results.json``) recorded from the code as it
stood before those arguments existed, by ``noop_recorder.py``: a store built the same way every
time (fixed ids, fixed cycles), a frozen clock, and every statement and bound parameter noted as
the call runs. Search builds some bound parameters from sets, whose order follows string hashing,
so the recording and this check each run in a subprocess started with the same
``PYTHONHASHSEED``. The comparison is exact: statement text, parameter by parameter (with each
value's type), and each score to the last digit.

The calls cover ``list_thoughts``, ``count_thoughts``, and ``search_hybrid`` and ``recall`` on
the FTS-only, vector-only (NumPy and sqlite-vec), hybrid (NumPy and sqlite-vec) and query-less
paths, each plain and with one of the filters that already existed. ``REQUIRED_PATHS`` names
them, and the first test fails when the golden or the recording holds a call more or fewer, so
a path cannot drop out of the control unnoticed.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, NamedTuple

import pytest

import engrava

pytestmark = pytest.mark.integration

#: The seed the golden was recorded under; the check must use the same one.
HASH_SEED = "1337"
GOLDEN_PATH = Path(__file__).parent / "goldens" / "noop_sql_and_results.json"
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def _record() -> dict[str, Any]:
    """Record the current tree in a subprocess started with the golden's hash seed."""
    package_parent = Path(engrava.__file__).resolve().parents[1]
    environment = dict(os.environ)
    environment["PYTHONHASHSEED"] = HASH_SEED
    environment["PYTHONPATH"] = os.pathsep.join([str(package_parent), str(REPOSITORY_ROOT)])
    completed = subprocess.run(  # the interpreter running this test, with fixed arguments
        [sys.executable, "-m", "tests.search_contract.noop_recorder"],
        cwd=REPOSITORY_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stderr
    recorded: dict[str, Any] = json.loads(completed.stdout)
    return recorded


@pytest.fixture(scope="module")
def recorded() -> dict[str, Any]:
    """The current tree's recording, made once for the module."""
    return _record()


@pytest.fixture(scope="module")
def golden() -> dict[str, Any]:
    """The checked-in baseline."""
    loaded: dict[str, Any] = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    return loaded


def _statements(document: dict[str, Any], name: str) -> list[tuple[str, list[str]]]:
    """A call's statements as ``(sql text, bound parameters)``, resolved from the template table."""
    return [
        (document["templates"][index], bound)
        for index, bound in document["calls"][name]["statements"]
    ]


class _Path(NamedTuple):
    """One read path the control must hold, and the recorded call that exercises it."""

    entry: str
    arm: str
    backend: str
    variant: str
    call: str


#: Every call the recording must hold, by the path it exercises. ``backend`` is ``vec0`` for a
#: store on the sqlite-vec backend and ``numpy`` for one without it (the exhaustive scan); the
#: FTS-only and query-less arms never reach the vector backend, so they are listed under
#: ``numpy``. ``variant`` is ``plain`` (no filter), ``filtered`` (one filter that already
#: existed) or ``other`` (a recency, collapse or expansion variant).
REQUIRED_PATHS: tuple[_Path, ...] = (
    _Path("list_thoughts", "-", "-", "plain", "numpy.list_default"),
    _Path("list_thoughts", "-", "-", "filtered", "numpy.list_every_filter"),
    _Path("list_thoughts", "-", "-", "filtered", "numpy.list_exclude_visibility"),
    _Path("list_thoughts", "-", "-", "other", "numpy.list_created_at_expired"),
    _Path("list_thoughts", "-", "-", "other", "numpy.list_updated_at_page"),
    _Path("count_thoughts", "-", "-", "plain", "numpy.count_default"),
    _Path("count_thoughts", "-", "-", "filtered", "numpy.count_every_filter"),
    _Path("search_hybrid", "fts_only", "numpy", "plain", "numpy.fts_only"),
    _Path("search_hybrid", "fts_only", "numpy", "filtered", "numpy.fts_only_filtered"),
    _Path("search_hybrid", "fts_only", "numpy", "other", "numpy.fts_only_recency_now"),
    _Path("search_hybrid", "vector_only", "numpy", "plain", "numpy.vector_only"),
    _Path("search_hybrid", "vector_only", "numpy", "filtered", "numpy.vector_only_filtered"),
    _Path("search_hybrid", "vector_only", "numpy", "other", "provider.search_vector_only"),
    _Path("search_hybrid", "vector_only", "vec0", "plain", "vec0.vector_only"),
    _Path("search_hybrid", "vector_only", "vec0", "filtered", "vec0.vector_only_filtered"),
    _Path("search_hybrid", "hybrid", "numpy", "plain", "numpy.hybrid"),
    _Path("search_hybrid", "hybrid", "numpy", "filtered", "numpy.hybrid_filtered"),
    _Path("search_hybrid", "hybrid", "numpy", "other", "numpy.hybrid_collapse"),
    _Path("search_hybrid", "hybrid", "numpy", "other", "numpy.hybrid_expansion"),
    _Path("search_hybrid", "hybrid", "numpy", "other", "provider.search_hybrid"),
    _Path("search_hybrid", "hybrid", "vec0", "plain", "vec0.hybrid"),
    _Path("search_hybrid", "hybrid", "vec0", "filtered", "vec0.hybrid_filtered"),
    _Path("search_hybrid", "hybrid", "vec0", "other", "vec0.hybrid_collapse"),
    _Path("search_hybrid", "hybrid", "vec0", "other", "vec0.hybrid_expansion"),
    _Path("search_hybrid", "query_less", "numpy", "plain", "numpy.query_less"),
    _Path("search_hybrid", "query_less", "numpy", "filtered", "numpy.query_less_filtered"),
    _Path("search_hybrid", "query_less", "numpy", "other", "numpy.query_less_cycle"),
    _Path("search_hybrid", "query_less", "numpy", "other", "numpy.query_less_recency_now"),
    _Path("recall", "fts_only", "numpy", "plain", "numpy.recall_fts"),
    _Path("recall", "fts_only", "numpy", "filtered", "numpy.recall_fts_filtered"),
    _Path("recall", "vector_only", "numpy", "plain", "provider_vector.recall_vector_only"),
    _Path(
        "recall", "vector_only", "numpy", "filtered", "provider_vector.recall_vector_only_filtered"
    ),
    _Path("recall", "vector_only", "vec0", "plain", "vec0_provider_vector.recall_vector_only"),
    _Path(
        "recall",
        "vector_only",
        "vec0",
        "filtered",
        "vec0_provider_vector.recall_vector_only_filtered",
    ),
    _Path("recall", "hybrid", "numpy", "plain", "provider.recall_hybrid"),
    _Path("recall", "hybrid", "numpy", "filtered", "provider.recall_hybrid_filtered"),
    _Path("recall", "hybrid", "vec0", "plain", "vec0_provider.recall_hybrid"),
    _Path("recall", "hybrid", "vec0", "filtered", "vec0_provider.recall_hybrid_filtered"),
    _Path("recall", "query_less", "numpy", "plain", "numpy.recall_query_less"),
    _Path("recall", "query_less", "numpy", "filtered", "numpy.recall_query_less_filtered"),
)

#: The arms and backends ``search_hybrid`` and ``recall`` must each be held on, plain and filtered.
SEARCH_ARMS = (
    ("fts_only", "numpy"),
    ("vector_only", "numpy"),
    ("vector_only", "vec0"),
    ("hybrid", "numpy"),
    ("hybrid", "vec0"),
    ("query_less", "numpy"),
)


def test_the_required_paths_are_the_recorded_paths(
    recorded: dict[str, Any], golden: dict[str, Any]
) -> None:
    required = [path.call for path in REQUIRED_PATHS]
    assert len(set(required)) == len(required), "a call is listed twice"

    assert set(golden["calls"]) == set(required), "the golden does not hold the required paths"
    assert set(recorded["calls"]) == set(required), "the recording does not hold the required paths"


@pytest.mark.parametrize("entry", ["search_hybrid", "recall"])
@pytest.mark.parametrize(("arm", "backend"), SEARCH_ARMS)
def test_every_arm_and_backend_is_required_plain_and_filtered(
    entry: str, arm: str, backend: str
) -> None:
    variants = {
        path.variant
        for path in REQUIRED_PATHS
        if (path.entry, path.arm, path.backend) == (entry, arm, backend)
    }

    assert {"plain", "filtered"} <= variants


def test_listing_and_count_are_required_plain_and_filtered() -> None:
    for entry in ("list_thoughts", "count_thoughts"):
        variants = {path.variant for path in REQUIRED_PATHS if path.entry == entry}

        assert {"plain", "filtered"} <= variants, entry


def test_each_call_runs_the_same_ordered_sql_with_the_same_bound_parameters(
    recorded: dict[str, Any], golden: dict[str, Any]
) -> None:
    for name in golden["calls"]:
        assert _statements(recorded, name) == _statements(golden, name), name


def test_each_call_returns_the_same_ids_order_scores_and_counts(
    recorded: dict[str, Any], golden: dict[str, Any]
) -> None:
    for name, expected in golden["calls"].items():
        assert recorded["calls"][name]["result"] == expected["result"], name


def test_the_template_table_is_the_same(recorded: dict[str, Any], golden: dict[str, Any]) -> None:
    assert recorded["templates"] == golden["templates"]
