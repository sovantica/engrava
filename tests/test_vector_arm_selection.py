"""The vector arm's selection equals thresholding, sorting every survivor and cutting.

``_reference`` is the plain computation of the selection: keep a pair when
``score > threshold`` (strict), sort all the survivors by score descending then
``thought_id`` ascending, cut to ``top_k``. The cases here compare the arm's NumPy
selection with it on ids, scores and order, over many exact ties,
every threshold position, every ``top_k`` boundary, an empty input, and ``NaN`` and
infinite scores.
"""

from __future__ import annotations

import itertools
import math
from decimal import Decimal, InvalidOperation
from fractions import Fraction

import numpy as np
import numpy.typing as npt
import pytest

from engrava.infrastructure.sqlite.core.scoring import (
    _select_top_scored,
    _sort_scored_descending,
)


def _reference(
    owner_ids: list[str],
    scores: npt.NDArray[np.float64],
    threshold: object,
    top_k: int,
) -> list[tuple[str, float]]:
    results = [
        (owner_ids[i], float(scores[i]))
        for i in range(len(owner_ids))
        if float(scores[i]) > threshold  # type: ignore[operator]
    ]
    return _sort_scored_descending(results)[:top_k]


def _same(
    got: list[tuple[str, float]],
    expected: list[tuple[str, float]],
) -> bool:
    """Equal ids and order, and equal scores (``NaN`` is never returned, so ``==``)."""
    return got == expected and all(type(score) is float and type(tid) is str for tid, score in got)


def _ids(count: int, rng: np.random.Generator) -> list[str]:
    """Unique ids in an order that is not their sort order."""
    order = rng.permutation(count)
    return [f"t{int(n):03d}" for n in order]


def _top_k_values(count: int) -> list[int]:
    values = {0, 1, count, count + 5}
    if count >= 1:
        values.add(count - 1)
    return sorted(values)


def _thresholds(scores: npt.NDArray[np.float64]) -> list[float]:
    """Below every score, equal to scores, between scores, and above every score."""
    finite = sorted({float(s) for s in scores if math.isfinite(float(s))})
    candidates = [-10.0, 10.0]
    candidates += finite
    candidates += [(lo + hi) / 2.0 for lo, hi in itertools.pairwise(finite)]
    if finite:
        candidates += [finite[0] - 0.125, finite[-1] + 0.125]
    return candidates


class TestAgainstTheReference:
    @pytest.mark.parametrize("seed", range(40))
    def test_random_scores_with_many_ties(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        count = int(rng.integers(1, 41))
        levels = int(rng.integers(1, 6))
        scores = rng.integers(0, levels, size=count).astype(np.float64) / 4.0
        owner_ids = _ids(count, rng)

        for threshold in _thresholds(scores):
            for top_k in _top_k_values(count):
                got = _select_top_scored(owner_ids, scores, threshold, top_k)
                expected = _reference(owner_ids, scores, threshold, top_k)
                assert _same(got, expected), (seed, threshold, top_k)

    @pytest.mark.parametrize("seed", range(10))
    def test_distinct_random_scores(self, seed: int) -> None:
        rng = np.random.default_rng(1000 + seed)
        count = int(rng.integers(1, 61))
        scores = rng.uniform(-1.0, 1.0, size=count)
        owner_ids = _ids(count, rng)

        for threshold in (-2.0, -0.5, 0.0, 0.25, 2.0):
            for top_k in _top_k_values(count):
                got = _select_top_scored(owner_ids, scores, threshold, top_k)
                expected = _reference(owner_ids, scores, threshold, top_k)
                assert _same(got, expected), (seed, threshold, top_k)

    def test_the_threshold_is_strict(self) -> None:
        scores = np.array([0.0, 1.0, 1.0, 2.0])
        owner_ids = ["a", "b", "c", "d"]

        got = _select_top_scored(owner_ids, scores, 1.0, 4)

        assert got == [("d", 2.0)]
        assert got == _reference(owner_ids, scores, 1.0, 4)

    def test_a_tie_at_the_cut_is_decided_by_the_id(self) -> None:
        scores = np.array([0.5, 0.5, 0.5, 0.5, 0.9])
        owner_ids = ["d", "c", "b", "a", "z"]

        got = _select_top_scored(owner_ids, scores, 0.0, 3)

        assert got == [("z", 0.9), ("a", 0.5), ("b", 0.5)]

    def test_an_empty_input(self) -> None:
        scores = np.array([], dtype=np.float64)

        for top_k in (0, 1, 5):
            assert _select_top_scored([], scores, 0.0, top_k) == []
            assert _reference([], scores, 0.0, top_k) == []

    def test_no_row_survives(self) -> None:
        scores = np.array([0.1, 0.2, 0.3])

        assert _select_top_scored(["a", "b", "c"], scores, 0.3, 5) == []

    def test_top_k_zero_returns_nothing(self) -> None:
        scores = np.array([0.1, 0.2, 0.3])

        assert _select_top_scored(["a", "b", "c"], scores, 0.0, 0) == []


_NAN = float("nan")
_INF = float("inf")


class TestNanAndInfinity:
    @pytest.mark.parametrize("seed", range(25))
    def test_random_scores_with_nan_and_infinite_values(self, seed: int) -> None:
        rng = np.random.default_rng(5000 + seed)
        count = int(rng.integers(1, 31))
        pool = np.array([_NAN, _INF, -_INF, 0.0, -0.0, 0.5, 0.5, 1.0, -1.0])
        scores = pool[rng.integers(0, len(pool), size=count)]
        owner_ids = _ids(count, rng)

        for threshold in (-_INF, -1.0, 0.0, 0.5, 1.0, _INF, _NAN):
            for top_k in _top_k_values(count):
                got = _select_top_scored(owner_ids, scores, threshold, top_k)
                expected = _reference(owner_ids, scores, threshold, top_k)
                assert _same(got, expected), (seed, threshold, top_k)

    def test_nan_never_survives(self) -> None:
        scores = np.array([_NAN, 0.2, _NAN])

        assert _select_top_scored(["a", "b", "c"], scores, -_INF, 5) == [("b", 0.2)]

    def test_positive_infinity_leads_and_negative_infinity_needs_a_lower_threshold(self) -> None:
        scores = np.array([-_INF, 0.2, _INF])
        owner_ids = ["a", "b", "c"]

        assert _select_top_scored(owner_ids, scores, 0.0, 5) == [("c", _INF), ("b", 0.2)]
        assert _select_top_scored(owner_ids, scores, -_INF, 5) == [("c", _INF), ("b", 0.2)]
        assert _select_top_scored(owner_ids, scores, _INF, 5) == []

    def test_a_nan_threshold_keeps_nothing(self) -> None:
        scores = np.array([0.1, 0.2])

        assert _select_top_scored(["a", "b"], scores, _NAN, 5) == []


#: The cosine of ``[1, 0, 0, 0]`` with ``[1, 1, 0, 0]``, as the arm computes it.
_REPRO_SCORE = 0.7071067811865475

#: Under NumPy's weak promotion (the default from NumPy 2) a Python ``float`` meets a ``float32``
#: or ``float16`` scalar in the scalar's own precision; under legacy promotion (the default in
#: NumPy 1.x) the scalar is promoted to float64. The per-score comparison gives either result, and
#: so does the arm, so the narrow-scalar cases pin the weak-promotion result only where this
#: NumPy applies it, which the comparison below shows.
_NUMPY_JUDGES_IN_THE_SCALARS_PRECISION = not float(_REPRO_SCORE) > np.float32(0.70710677)

_BASE_SCORES = [
    0.0,
    -0.0,
    1.0,
    0.5,
    -1.0,
    _REPRO_SCORE,
    float(np.float32(0.70710677)),
    float(np.float16(0.7071)),
    0.7071,
    2.0**53,
    2.0**53 + 2,
    2.0**53 + 4,
    1e308,
    _NAN,
    _INF,
    -_INF,
]

#: Thresholds of every kind. The array comparison reads only a Python ``float`` (and an
#: ``int`` a float64 holds exactly) the way the per-score comparison does; every other
#: kind must be judged by that per-score comparison, in its own precision and range.
_THRESHOLDS: dict[str, object] = {
    "np_float32": np.float32(0.70710677),
    "np_float16": np.float16(0.7071),
    "np_float64_equal_to_a_score": np.float64(_REPRO_SCORE),
    "np_float64_half": np.float64(0.5),
    "np_float64_nan": np.float64("nan"),
    "np_float64_inf": np.float64("inf"),
    "np_float32_nan": np.float32("nan"),
    "np_int64": np.int64(1),
    "int_0": 0,
    "int_1": 1,
    "int_2_53": 2**53,
    "int_2_53_plus_1": 2**53 + 1,
    "int_2_53_plus_3": 2**53 + 3,
    "int_minus_2_53": -(2**53),
    "int_minus_2_53_minus_3": -(2**53) - 3,
    "true": True,
    "false": False,
    "int_huge": 10**400,
    "int_minus_huge": -(10**400),
    "fraction": Fraction(7071067811865475, 10**16),
    "fraction_half": Fraction(1, 2),
    "decimal": Decimal("0.7071067811865475"),
    "decimal_half": Decimal("0.5"),
}


def _scores_around(threshold: object) -> npt.NDArray[np.float64]:
    """Scores that include the threshold's float value and both of its neighbours.

    A ``Decimal`` refuses an ordering comparison with ``NaN`` (it raises), so its
    scores hold none; that refusal has a test of its own.
    """
    values = [v for v in _BASE_SCORES if not (isinstance(threshold, Decimal) and math.isnan(v))]
    try:
        as_float = float(threshold)  # type: ignore[arg-type]
    except OverflowError:
        as_float = _NAN
    if math.isfinite(as_float):
        values += [as_float, math.nextafter(as_float, _INF), math.nextafter(as_float, -_INF)]
    values += values[:6]
    return np.array(values, dtype=np.float64)


class TestEveryKindOfThreshold:
    # Comparing a large score with a narrow NumPy threshold warns about the cast, as the
    # per-score comparison does; the warning is not what these cases are about.
    @pytest.mark.filterwarnings("ignore:overflow encountered in cast:RuntimeWarning")
    @pytest.mark.parametrize("name", list(_THRESHOLDS))
    def test_matches_the_per_score_comparison(self, name: str) -> None:
        threshold = _THRESHOLDS[name]
        scores = _scores_around(threshold)
        owner_ids = _ids(len(scores), np.random.default_rng(len(name)))

        for top_k in _top_k_values(len(scores)):
            got = _select_top_scored(owner_ids, scores, threshold, top_k)  # type: ignore[arg-type]
            expected = _reference(owner_ids, scores, threshold, top_k)
            assert _same(got, expected), (name, top_k)

    def test_a_decimal_threshold_refuses_a_nan_score(self) -> None:
        scores = np.array([0.5, _NAN])

        with pytest.raises(InvalidOperation):
            _reference(["a", "b"], scores, Decimal("0.25"), 5)
        with pytest.raises(InvalidOperation):
            _select_top_scored(["a", "b"], scores, Decimal("0.25"), 5)  # type: ignore[arg-type]

    def test_a_float32_threshold_is_judged_in_float32(self) -> None:
        """Judged as the per-score comparison judges it.

        That is float32 under weak promotion (the default from NumPy 2), and float64 under
        legacy promotion (the default in NumPy 1.x).
        """
        scores = np.array([_REPRO_SCORE])
        threshold = np.float32(0.70710677)

        got = _select_top_scored(["a"], scores, threshold, 5)  # type: ignore[arg-type]

        assert got == _reference(["a"], scores, threshold, 5)
        if _NUMPY_JUDGES_IN_THE_SCALARS_PRECISION:
            assert got == []
        assert _select_top_scored(["a"], scores, 0.70710677, 5) == [("a", _REPRO_SCORE)]

    def test_a_float16_threshold_is_judged_in_float16(self) -> None:
        """Judged as the per-score comparison judges it.

        That is float16 under weak promotion (the default from NumPy 2), and float64 under
        legacy promotion (the default in NumPy 1.x).
        """
        scores = np.array([0.7071])
        threshold = np.float16(0.7071)

        got = _select_top_scored(["a"], scores, threshold, 5)  # type: ignore[arg-type]

        assert got == _reference(["a"], scores, threshold, 5)
        if _NUMPY_JUDGES_IN_THE_SCALARS_PRECISION:
            assert got == []
        assert _select_top_scored(["a"], scores, 0.707, 5) == [("a", 0.7071)]

    def test_an_int_beyond_float64_range_is_compared_exactly(self) -> None:
        scores = np.array([1e308, _INF, -_INF, _NAN])
        owner_ids = ["a", "b", "c", "d"]

        assert _select_top_scored(owner_ids, scores, 10**400, 5) == [("b", _INF)]
        assert _select_top_scored(owner_ids, scores, -(10**400), 5) == [("b", _INF), ("a", 1e308)]

    def test_an_int_a_float64_cannot_hold_is_compared_exactly(self) -> None:
        scores = np.array([2.0**53 + 4])

        assert _select_top_scored(["a"], scores, 2**53 + 3, 5) == [("a", 2.0**53 + 4)]

    def test_a_threshold_nothing_can_be_compared_with_raises(self) -> None:
        scores = np.array([0.5])

        with pytest.raises(TypeError):
            _reference(["a"], scores, "0.5", 5)
        with pytest.raises(TypeError):
            _select_top_scored(["a"], scores, "0.5", 5)  # type: ignore[arg-type]
