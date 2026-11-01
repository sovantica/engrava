"""The NumPy vector arm returns what it always returned, ties included.

The fixture holds thoughts whose stored vectors are small whole numbers, so every
cosine is computed from exact dot products and is the same float on every platform.
Several thoughts share a score, the cut at ``top_k`` falls inside a tie, and one
threshold equals a score that thoughts hold. The expected results below were
captured before the arm selected its top results in NumPy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import aiosqlite
import numpy as np
import pytest

from engrava import SqliteEngravaCore
from engrava.domain.enums import LifecycleStatus, Priority, ThoughtType
from engrava.domain.models.thought import ThoughtRecord

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

#: Stored vectors by thought id. Insertion order below is deliberately not id order.
_VECTORS: dict[str, list[float]] = {
    "c3": [1.0, 2.0, 0.0, 0.0],
    "a2": [1.0, 1.0, 0.0, 0.0],
    "d1": [0.0, 1.0, 0.0, 0.0],
    "c1": [1.0, 2.0, 0.0, 0.0],
    "b2": [1.0, 0.0, 0.0, 0.0],
    "a3": [1.0, 1.0, 0.0, 0.0],
    "e1": [0.0, 0.0, 1.0, 0.0],
    "c2": [1.0, 2.0, 0.0, 0.0],
    "a1": [1.0, 1.0, 0.0, 0.0],
    "b1": [1.0, 0.0, 0.0, 0.0],
    "f1": [-1.0, -1.0, 0.0, 0.0],
}

_QUERY = [1.0, 1.0, 0.0, 0.0]


def _thought(thought_id: str) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.OBSERVATION,
        essence=f"essence {thought_id}",
        content=f"content {thought_id}",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
    )


@pytest.fixture
async def store(tmp_path: Path) -> AsyncIterator[SqliteEngravaCore]:
    db = await aiosqlite.connect(str(tmp_path / "golden.db"))
    db.row_factory = aiosqlite.Row
    s = SqliteEngravaCore(db=db)
    await s.ensure_schema()
    for thought_id, vector in _VECTORS.items():
        await s.create_thought(_thought(thought_id))
        await s.store_embedding(thought_id, vector, model_name="test")
    yield s
    await db.close()


#: ``(top_k, threshold)`` cases: a cut inside a tie group, a cut on a tie boundary, a
#: threshold equal to a score thoughts hold (strict, so they leave), the default
#: threshold (a zero score leaves), no threshold to speak of, and the empty ends.
_CASES: dict[str, tuple[int, float]] = {
    "cut_inside_a_tie": (4, 0.0),
    "cut_on_a_tie_boundary": (3, 0.0),
    "threshold_equal_to_a_held_score": (20, 0.7071067811865475),
    "cut_inside_a_tie_above_a_held_score": (5, 0.7071067811865475),
    "everything": (20, -2.0),
    "two_of_everything": (2, -2.0),
    "default_threshold": (20, 0.0),
    "threshold_equal_to_the_top_score": (20, 0.9999999999999998),
    "threshold_equal_to_the_middle_score": (20, 0.9486832980505138),
    "one": (1, 0.0),
    "none": (0, 0.0),
}


_A = 0.9999999999999998  # a1, a2, a3
_C = 0.9486832980505138  # c1, c2, c3
_B = 0.7071067811865475  # b1, b2, d1

_GOLDEN: dict[str, list[tuple[str, float]]] = {
    "cut_inside_a_tie": [("a1", _A), ("a2", _A), ("a3", _A), ("c1", _C)],
    "cut_on_a_tie_boundary": [("a1", _A), ("a2", _A), ("a3", _A)],
    "threshold_equal_to_a_held_score": [
        ("a1", _A),
        ("a2", _A),
        ("a3", _A),
        ("c1", _C),
        ("c2", _C),
        ("c3", _C),
    ],
    "cut_inside_a_tie_above_a_held_score": [
        ("a1", _A),
        ("a2", _A),
        ("a3", _A),
        ("c1", _C),
        ("c2", _C),
    ],
    "everything": [
        ("a1", _A),
        ("a2", _A),
        ("a3", _A),
        ("c1", _C),
        ("c2", _C),
        ("c3", _C),
        ("b1", _B),
        ("b2", _B),
        ("d1", _B),
        ("e1", 0.0),
        ("f1", -_A),
    ],
    "two_of_everything": [("a1", _A), ("a2", _A)],
    "default_threshold": [
        ("a1", _A),
        ("a2", _A),
        ("a3", _A),
        ("c1", _C),
        ("c2", _C),
        ("c3", _C),
        ("b1", _B),
        ("b2", _B),
        ("d1", _B),
    ],
    "threshold_equal_to_the_top_score": [],
    "threshold_equal_to_the_middle_score": [("a1", _A), ("a2", _A), ("a3", _A)],
    "one": [("a1", _A)],
    "none": [],
}


@pytest.mark.parametrize("case", list(_CASES))
async def test_the_arm_returns_what_it_always_returned(store: SqliteEngravaCore, case: str) -> None:
    top_k, threshold = _CASES[case]

    got = await store.search_similar(_QUERY, top_k=top_k, threshold=threshold)

    assert got == _GOLDEN[case]


def test_every_case_has_a_golden() -> None:
    assert set(_CASES) == set(_GOLDEN)


async def test_a_numpy_scalar_threshold_is_judged_in_its_own_precision(tmp_path: Path) -> None:
    """A narrow NumPy threshold meets the score at its own width, as it always did.

    The cosine of ``[1, 0, 0, 0]`` with ``[1, 1, 0, 0]`` is 0.7071067811865475. Against a
    ``float32`` (or ``float16``) threshold that rounds to the same value, the comparison
    runs in the threshold's precision and finds no score above it; a Python ``float``
    threshold with the same digits is compared in float64 and finds one.
    """
    db = await aiosqlite.connect(str(tmp_path / "scalar.db"))
    db.row_factory = aiosqlite.Row
    try:
        s = SqliteEngravaCore(db=db)
        await s.ensure_schema()
        await s.create_thought(_thought("a"))
        await s.store_embedding("a", [1.0, 0.0, 0.0, 0.0], model_name="test")
        query = [1.0, 1.0, 0.0, 0.0]

        assert await s.search_similar(query, top_k=5, threshold=np.float32(0.70710677)) == []  # type: ignore[arg-type]
        assert await s.search_similar(query, top_k=5, threshold=np.float16(0.7071)) == []  # type: ignore[arg-type]
        assert await s.search_similar(query, top_k=5, threshold=0.70710677) == [
            ("a", 0.7071067811865475)
        ]
    finally:
        await db.close()
