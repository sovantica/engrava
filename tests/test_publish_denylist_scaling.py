"""The publish gate's search takes time in proportion to the text, for every shape of term.

Each case searches a text of 16,000 characters and one of 64,000. A linear search takes
about four times as long on the second; a quadratic one takes about sixteen times as
long (measured before the fix: 15 to 17 times). The limit is ten times: a linear search
under load stays well below it, a quadratic one never does. Each size is timed several
times and the best time counts, so that a busy machine cannot fail a linear search. A
floor under the first timing keeps a time too small to measure from failing the test.
Every term here is invented.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import pytest

from tests._publish_denylist_support import load_module

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

SMALL = 16_000
LARGE = 64_000
LIMIT = 10
FLOOR = 0.02
REPEATS = 5
SLOW = 1.0

MIXED = "\n \t_-\r"

CASES: dict[str, tuple[str, Callable[[int], str]]] = {
    "leading underscore, newlines": ("_zorblax", lambda n: "\n" * n),
    "leading hyphen, spaces": ("-zorblax", lambda n: " " * n),
    "leading tab, newlines": ("\tzorblax", lambda n: "\n" * n),
    "leading, underscores and newlines": ("_zorblax", lambda n: ("_\n" * n)[:n]),
    "trailing underscore, newlines": ("zorblax_", lambda n: "\n" * n),
    "trailing, a word and a long run": ("zorblax_", lambda n: "zorblax" + " " * n),
    "both ends, newlines": ("_zorblax_", lambda n: "\n" * n),
    "repeated separators, mixed": ("__zorblax__quuxnode__", lambda n: (MIXED * n)[:n]),
    "interior, one long run": ("zorblax quuxnode", lambda n: "zorblax" + " " * n),
    "interior, many starts": ("zorblax quuxnode", lambda n: ("zorblax " * n)[:n]),
    "interior, many starts with long runs": (
        "zorblax quuxnode",
        lambda n: ("zorblax" + " " * 500) * (n // 507),
    ),
    "interior, dense overlaps": ("a a", lambda n: ("a " * n)[:n]),
    "interior, dense overlaps across lines": ("a a", lambda n: ("a\n" * n)[:n]),
    "one letter repeated": ("zorblax", lambda n: "z" * n),
    "a word repeated": ("zorblax", lambda n: ("zorblax" * n)[:n]),
    "separator-led text, plain term": ("zorblax", lambda n: ("_\n" * n)[:n]),
}


@pytest.fixture(scope="module")
def gate() -> ModuleType:
    return load_module()


def _once(action: Callable[[], object]) -> float:
    started = time.perf_counter()
    action()
    return time.perf_counter() - started


def _best_times(
    sample_small: Callable[[], float], sample_large: Callable[[], float]
) -> tuple[float, float]:
    """Return the best time of each size over several rounds that alternate small and large.

    Each call of a sampler is one measurement in seconds. The rounds stop early only when
    both bests are over SLOW: a quadratic search is slow at the small size too, and a
    linear one never is, so one stalled sample cannot end the test before the fast ones.
    """
    best_small = best_large = float("inf")
    for _ in range(REPEATS):
        best_small = min(best_small, sample_small())
        best_large = min(best_large, sample_large())
        if best_small > SLOW and best_large > SLOW:
            break
    return best_small, best_large


def _grows_in_proportion(seconds_small: float, seconds_large: float) -> bool:
    return seconds_large <= LIMIT * max(seconds_small, FLOOR)


@pytest.mark.parametrize("name", list(CASES))
def test_the_search_time_grows_in_proportion_to_the_text(gate: ModuleType, name: str) -> None:
    term, make = CASES[name]
    matcher = gate.Matcher([term])
    small, large = make(SMALL), make(LARGE)
    seconds_small, seconds_large = _best_times(
        lambda: _once(lambda: matcher.spans(small)), lambda: _once(lambda: matcher.spans(large))
    )
    assert _grows_in_proportion(seconds_small, seconds_large), (
        f"{name}: {seconds_small:.4f} s for {SMALL} characters, {seconds_large:.4f} s for {LARGE}"
    )


def test_masking_a_large_text_is_in_proportion_too(gate: ModuleType) -> None:
    matcher = gate.Matcher(["_zorblax quuxnode_"])
    small = ("zorblax quuxnode\n" * SMALL)[:SMALL]
    large = ("zorblax quuxnode\n" * LARGE)[:LARGE]
    seconds_small, seconds_large = _best_times(
        lambda: _once(lambda: matcher.sanitize(small)),
        lambda: _once(lambda: matcher.sanitize(large)),
    )
    assert _grows_in_proportion(seconds_small, seconds_large), (
        f"masking: {seconds_small:.4f} s for {SMALL} characters, {seconds_large:.4f} s for {LARGE}"
    )


class TestTheTimingRule:
    """The rule is tested with injected samples, so no clock and no load is involved."""

    @staticmethod
    def _series(values: list[float]) -> tuple[Callable[[], float], list[int]]:
        calls = [0]
        feed = iter(values)

        def sample() -> float:
            calls[0] += 1
            return next(feed)

        return sample, calls

    def test_one_stalled_first_sample_does_not_end_the_rounds(self) -> None:
        small, small_calls = self._series([0.001, 0.0004, 0.0004, 0.0004, 0.0004])
        large, large_calls = self._series([1.1, 0.0016, 0.0014, 0.0015, 0.0013])
        best = _best_times(small, large)
        assert best == (0.0004, 0.0013)
        assert (small_calls[0], large_calls[0]) == (REPEATS, REPEATS)
        assert _grows_in_proportion(*best)

    def test_a_stall_on_the_small_size_does_not_end_the_rounds_either(self) -> None:
        small, _ = self._series([1.2, 0.0004, 0.0004, 0.0004, 0.0004])
        large, large_calls = self._series([0.0016, 0.0014, 0.0014, 0.0014, 0.0014])
        best = _best_times(small, large)
        assert best == (0.0004, 0.0014)
        assert large_calls[0] == REPEATS

    def test_a_search_that_is_slow_at_both_sizes_stops_after_one_round_and_fails(self) -> None:
        small, small_calls = self._series([1.8, 1.8, 1.8, 1.8, 1.8])
        large, large_calls = self._series([29.0, 29.0, 29.0, 29.0, 29.0])
        best = _best_times(small, large)
        assert best == (1.8, 29.0)
        assert (small_calls[0], large_calls[0]) == (1, 1)
        assert not _grows_in_proportion(*best)

    def test_a_linear_series_passes_and_a_quadratic_ratio_fails_whatever_the_floor(self) -> None:
        assert _grows_in_proportion(0.0004, 0.0016)
        assert _grows_in_proportion(0.0107, 0.0988)
        assert not _grows_in_proportion(0.05, 0.8)
        assert not _grows_in_proportion(1.8, 29.0)
