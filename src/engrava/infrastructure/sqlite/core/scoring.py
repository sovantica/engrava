"""Transaction-time recency parsing and ranked-result scoring helpers.

Pure functions the hybrid, vector and reflections-only search arms share for
deterministic tie-breaking and cross-arm score normalization.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from engrava.domain.exceptions import InvalidRecencyArgumentError
from engrava.domain.models._temporal import parse_iso8601_to_utc

if TYPE_CHECKING:
    import datetime
    from collections.abc import Sequence

    import numpy.typing as npt


def _parse_recency_now(value: str) -> datetime.datetime:
    """Parse the caller-supplied transaction-recency ``now`` instant.

    Normalises via the shared temporal helper: UTC-normalised, a naive value
    interpreted as UTC, and the **host timezone is never consulted**. A value
    that is not a valid ISO-8601 timestamp is a malformed API argument and
    raises :class:`InvalidRecencyArgumentError` at the call boundary — the
    transaction-time recency axis never falls back to a host clock.

    Args:
        value: The caller's ``recency_now`` argument (an ISO-8601 string).

    Returns:
        The parsed instant as a timezone-aware ``datetime`` in UTC.

    Raises:
        InvalidRecencyArgumentError: If ``value`` is not a valid ISO-8601
            timestamp, or is one whose instant has no UTC form within the
            supported ``datetime`` range (an aware value at the range limits,
            such as ``0001-01-01T00:00:00+01:00``). The underlying error is
            chained as ``__cause__``.

    """
    try:
        return parse_iso8601_to_utc(value)
    except (ValueError, TypeError) as exc:
        msg = f"recency_now must be an ISO-8601 timestamp, got {value!r}"
        raise InvalidRecencyArgumentError(msg) from exc
    except OverflowError as exc:
        msg = f"recency_now {value!r} has no UTC form within the supported datetime range"
        raise InvalidRecencyArgumentError(msg) from exc


def _parse_row_timestamp(value: object) -> datetime.datetime | None:
    """Parse a stored transaction-time row timestamp, tolerating bad data.

    Returns the UTC-normalised instant, or ``None`` when the stored value is
    missing (SQL ``NULL``), malformed (a legacy / imported row), or valid
    ISO-8601 with no UTC form within the supported ``datetime`` range — a value
    the core-21 upgrade leaves untouched because it cannot put it into the
    canonical UTC form. Callers map a ``None`` result to the deterministic
    minimum recency score — the row is treated as maximally old — so bad row
    data never crashes the ranking path and never triggers a host-clock read.

    Args:
        value: The raw ``updated_at`` / ``created_at`` column value.

    Returns:
        The parsed instant, or ``None`` when the value is missing, malformed or
        has no UTC form.

    """
    if not isinstance(value, str):
        return None
    try:
        return parse_iso8601_to_utc(value)
    except (ValueError, OverflowError):
        return None


def _sort_scored_descending(
    results: list[tuple[str, float]],
) -> list[tuple[str, float]]:
    """Sort ``(thought_id, score)`` pairs into a deterministic total order.

    Primary key is score descending; ties are broken by canonical
    ``thought_id`` ascending. This makes the order invariant to the
    physical scan order of the underlying query (the determinism guarantee
    for the ranked retrieval path).

    Args:
        results: ``(thought_id, score)`` pairs.

    Returns:
        A new list sorted by score descending, then ``thought_id`` ascending.

    """
    return sorted(results, key=lambda item: (-item[1], item[0]))


#: The largest integer a float64 holds exactly. A threshold up to it, as an ``int``,
#: compares with a float64 score exactly as Python compares the two.
_EXACT_INT_THRESHOLD = 2**53


def _scores_above(scores: npt.NDArray[np.float64], threshold: float) -> npt.NDArray[np.bool_]:
    """Mark the scores that are strictly greater than ``threshold``.

    The array comparison promotes the threshold to float64, which is the same
    comparison as ``float(score) > threshold`` only when the threshold is a Python
    ``float``, or an ``int`` a float64 holds exactly. Any other threshold (a NumPy
    scalar of any width, a ``bool``, a larger ``int``, a ``Decimal``, a
    ``Fraction``) is compared per score with that very expression, so the mask is
    what ``float(score) > threshold`` returns for each score. For a ``float32`` or
    ``float16`` threshold NumPy decides that comparison: under its weak promotion
    (the default from NumPy 2) it runs in the threshold's own precision, and under
    legacy promotion (the default in NumPy 1.x) the threshold is promoted to float64.
    """
    kind = type(threshold)
    if kind is float or (kind is int and abs(threshold) <= _EXACT_INT_THRESHOLD):
        return scores > threshold
    return np.fromiter(
        (float(score) > threshold for score in scores.tolist()),
        dtype=np.bool_,
        count=scores.size,
    )


def _select_top_scored(
    owner_ids: Sequence[str],
    scores: npt.NDArray[np.float64],
    threshold: float,
    top_k: int,
) -> list[tuple[str, float]]:
    """Pick the ``top_k`` best ``(thought_id, score)`` pairs above a threshold.

    The result is exactly what thresholding every pair, sorting all survivors
    with :func:`_sort_scored_descending` and cutting to ``top_k`` returns: same
    ids, same scores, same order. The threshold is strict (``score > threshold``),
    so a ``NaN`` score never survives and an infinite one is judged as the
    comparison judges it; :func:`_scores_above` says how the mask is built for each
    kind of threshold. When more than ``top_k``
    pairs survive, the ``top_k``-th largest score is found with a partial
    selection and only the pairs at or above it are sorted; every pair tied at
    that cut stays in, so ``thought_id`` still decides which tied pair makes it.

    Args:
        owner_ids: One thought id per score, in the same order.
        scores: One score per id.
        threshold: Exclusive lower bound on the score; any value that compares with a
            ``float``.
        top_k: Maximum number of pairs returned; the caller has already checked
            that it is not negative.

    Returns:
        Up to ``top_k`` pairs, score descending then ``thought_id`` ascending.

    """
    survivors = np.flatnonzero(_scores_above(scores, threshold))
    count = int(survivors.size)
    if top_k <= 0 or count == 0:
        return []
    if count > top_k:
        kept = scores[survivors]
        partition = np.argpartition(kept, count - top_k)
        cut = kept[partition[count - top_k]]
        survivors = survivors[kept >= cut]
    pairs = [
        (owner_ids[index], score)
        for index, score in zip(survivors.tolist(), scores[survivors].tolist(), strict=True)
    ]
    return _sort_scored_descending(pairs)[:top_k]


def _normalize_min_max(
    results: list[tuple[str, float]],
) -> list[tuple[str, float]]:
    """Normalize scores to ``[0, 1]`` via min-max scaling.

    Min-max encodes each score's *relative position* within this arm's score
    distribution. When all scores are identical (``hi == lo``) there is no
    distribution — and therefore no information about relative quality — so
    every score maps to the neutral midpoint ``0.5`` rather than being asserted
    at maximum confidence. A neutral midpoint (a) removes the unjustified
    top-of-arm boost a lone or all-tied match would otherwise receive in the
    fused blend, and (b) keeps a non-zero contribution, so a match found *only*
    by this arm is not demoted below the other arm's hits. ``0.5`` also avoids
    the division-by-zero the ``hi == lo`` branch guards against.

    Args:
        results: ``(thought_id, raw_score)`` pairs.

    Returns:
        ``(thought_id, normalized_score)`` pairs.

    """
    if not results:
        return []
    scores = [s for _, s in results]
    lo, hi = min(scores), max(scores)
    if hi == lo:
        return [(tid, 0.5) for tid, _ in results]
    return [(tid, (s - lo) / (hi - lo)) for tid, s in results]
