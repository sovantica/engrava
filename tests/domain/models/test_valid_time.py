"""Unit tests for the ``ValidTime`` valid-time predicate value object.

Covers construction (the three constructors, the timestamp policy the store's
other timestamps follow, the deliberate reversed-window restriction) and the
SQL it compiles to. The meaning of each kind against stored rows is pinned in
``tests/test_valid_time_oracle.py``, against MindQL.
"""

from __future__ import annotations

import dataclasses
import re
from typing import TYPE_CHECKING

import pytest

import engrava
from engrava.domain.models import ValidTime as ModelsValidTime
from engrava.domain.models.filters import ValidTime, ValidTimeKind

if TYPE_CHECKING:
    from collections.abc import Callable


class TestConstructors:
    """``at`` / ``within`` / ``between`` build the matching kind and bounds."""

    def test_at(self) -> None:
        predicate = ValidTime.at("2026-02-01T00:00:00+00:00")

        assert predicate.kind is ValidTimeKind.AT
        assert predicate.start == "2026-02-01T00:00:00+00:00"
        assert predicate.end is None

    def test_within(self) -> None:
        predicate = ValidTime.within("2026-02-01T00:00:00+00:00", "2026-03-01T00:00:00+00:00")

        assert predicate.kind is ValidTimeKind.WITHIN
        assert predicate.start == "2026-02-01T00:00:00+00:00"
        assert predicate.end == "2026-03-01T00:00:00+00:00"

    def test_between(self) -> None:
        predicate = ValidTime.between("2026-02-01T00:00:00+00:00", "2026-03-01T00:00:00+00:00")

        assert predicate.kind is ValidTimeKind.BETWEEN
        assert predicate.start == "2026-02-01T00:00:00+00:00"
        assert predicate.end == "2026-03-01T00:00:00+00:00"

    def test_the_same_class_is_exported_from_the_package_and_the_models(self) -> None:
        assert engrava.ValidTime is ValidTime
        assert ModelsValidTime is ValidTime
        assert "ValidTime" in engrava.__all__

    def test_value_equality_and_hash(self) -> None:
        first = ValidTime.within("2026-02-01", "2026-03-01")
        second = ValidTime.within("2026-02-01", "2026-03-01")

        assert first == second
        assert hash(first) == hash(second)
        assert first != ValidTime.between("2026-02-01", "2026-03-01")

    def test_is_frozen(self) -> None:
        predicate = ValidTime.at("2026-02-01")

        with pytest.raises(dataclasses.FrozenInstanceError):
            predicate.start = "2026-03-01"  # type: ignore[misc]  # frozen on purpose


class TestTimestampPolicy:
    """Timestamps follow the store's own policy: UTC, canonical, ``ValueError`` when bad."""

    def test_a_naive_timestamp_is_read_as_utc(self) -> None:
        assert ValidTime.at("2026-02-01T00:00:00") == ValidTime.at("2026-02-01T00:00:00+00:00")
        assert ValidTime.at("2026-02-01T00:00:00").start == "2026-02-01T00:00:00+00:00"

    def test_equal_instants_in_two_spellings_are_equal(self) -> None:
        assert ValidTime.at("2026-02-01T02:00:00+02:00") == ValidTime.at("2026-02-01T00:00:00Z")
        assert ValidTime.within("2026-02-01T02:00:00+02:00", "2026-03-01") == ValidTime.within(
            "2026-02-01 00:00:00", "2026-03-01T01:00:00+01:00"
        )

    def test_a_fraction_is_canonical(self) -> None:
        assert ValidTime.at("2026-02-01T00:00:00.5").start == "2026-02-01T00:00:00.500000+00:00"

    @pytest.mark.parametrize(
        "bad",
        ["not a date", "", "2026-13-01", "2026-02-30", "2026-02-01T25:00:00", "yesterday"],
    )
    def test_an_unparseable_timestamp_raises_value_error(self, bad: str) -> None:
        with pytest.raises(ValueError, match="ValidTime start"):
            ValidTime.at(bad)
        with pytest.raises(ValueError, match="ValidTime start"):
            ValidTime.within(bad, "2026-03-01")
        with pytest.raises(ValueError, match="ValidTime end"):
            ValidTime.between("2026-02-01", bad)

    def test_an_instant_with_no_utc_form_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="no UTC form"):
            ValidTime.at("0001-01-01T00:00:00+01:00")

    @pytest.mark.parametrize("bad", [20260201, 1.5, b"2026-02-01"])
    def test_a_non_string_raises_type_error(self, bad: object) -> None:
        with pytest.raises(TypeError, match="ISO-8601 string"):
            ValidTime.at(bad)  # type: ignore[arg-type]  # the wrong type is the case under test
        with pytest.raises(TypeError, match="ISO-8601 string"):
            ValidTime.within("2026-02-01", bad)  # type: ignore[arg-type]  # as above

    def test_none_is_not_an_instant(self) -> None:
        with pytest.raises(TypeError, match="ISO-8601 string"):
            ValidTime.at(None)  # type: ignore[arg-type]  # the wrong type is the case under test
        with pytest.raises(ValueError, match="needs both start and end"):
            ValidTime.within("2026-02-01", None)  # type: ignore[arg-type]  # as above

    def test_a_kind_that_is_not_a_valid_time_kind_raises_type_error(self) -> None:
        with pytest.raises(TypeError, match="ValidTimeKind"):
            ValidTime("AT", "2026-02-01")  # type: ignore[arg-type]  # the wrong type is the case under test


class TestWindowOrdering:
    """A reversed window is a caller error; equal bounds keep their meaning."""

    @pytest.mark.parametrize("constructor", [ValidTime.within, ValidTime.between])
    def test_start_after_end_raises_value_error(
        self, constructor: Callable[[str, str], ValidTime]
    ) -> None:
        with pytest.raises(ValueError, match="must not be after end"):
            constructor("2026-03-01", "2026-02-01")

    @pytest.mark.parametrize("constructor", [ValidTime.within, ValidTime.between])
    def test_equal_bounds_are_allowed(self, constructor: Callable[[str, str], ValidTime]) -> None:
        predicate = constructor("2026-02-01", "2026-02-01")

        assert predicate.start == predicate.end

    def test_the_order_is_by_instant_not_by_text(self) -> None:
        # By text "2026-01-01T03..." sorts after "2026-01-01T00:30...", yet the
        # +05:00 start is the earlier instant (2025-12-31T22:00Z), so it is a
        # valid window.
        predicate = ValidTime.within("2026-01-01T03:00:00+05:00", "2026-01-01T00:30:00+00:00")
        assert predicate.start == "2025-12-31T22:00:00+00:00"

        # The reverse spelling: the +02:00 start (01:00Z) is after 00:30Z.
        with pytest.raises(ValueError, match="must not be after end"):
            ValidTime.within("2026-01-01T03:00:00+02:00", "2026-01-01T00:30:00+00:00")

    def test_a_fraction_orders_after_the_whole_second(self) -> None:
        ValidTime.between("2026-02-01T00:00:00", "2026-02-01T00:00:00.5")
        with pytest.raises(ValueError, match="must not be after end"):
            ValidTime.between("2026-02-01T00:00:00.5", "2026-02-01T00:00:00")


class TestKindArguments:
    """``at`` takes one instant; the two-bound kinds need both."""

    def test_at_with_an_end_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="end must be None"):
            ValidTime(ValidTimeKind.AT, "2026-02-01", "2026-03-01")

    @pytest.mark.parametrize("kind", [ValidTimeKind.WITHIN, ValidTimeKind.BETWEEN])
    def test_a_two_bound_kind_without_an_end_raises_value_error(self, kind: ValidTimeKind) -> None:
        with pytest.raises(ValueError, match="needs both start and end"):
            ValidTime(kind, "2026-02-01")


class TestCompile:
    """The SQL each kind compiles to: the exact fragment, bound values in order."""

    START = "2026-02-01T00:00:00+00:00"
    END = "2026-03-01T00:00:00+00:00"

    def test_at(self) -> None:
        fragment, params = ValidTime.at(self.START).compile()

        assert fragment == (
            "((valid_from IS NULL OR valid_from <= ?) AND (valid_until IS NULL OR valid_until > ?))"
        )
        assert params == [self.START, self.START]

    def test_within_binds_the_end_first(self) -> None:
        fragment, params = ValidTime.within(self.START, self.END).compile()

        assert fragment == (
            "((valid_from IS NULL OR valid_from < ?) AND (valid_until IS NULL OR valid_until > ?))"
        )
        assert params == [self.END, self.START]

    def test_between_requires_both_bounds(self) -> None:
        fragment, params = ValidTime.between(self.START, self.END).compile()

        assert fragment == (
            "(valid_from IS NOT NULL AND valid_from >= ? "
            "AND valid_until IS NOT NULL AND valid_until <= ?)"
        )
        assert params == [self.START, self.END]

    @pytest.mark.parametrize(
        "predicate",
        [
            ValidTime.at(START),
            ValidTime.within(START, END),
            ValidTime.between(START, END),
        ],
    )
    def test_the_column_prefix_qualifies_every_column(self, predicate: ValidTime) -> None:
        plain, plain_params = predicate.compile()
        prefixed, prefixed_params = predicate.compile(column_prefix="t.")

        assert prefixed == plain.replace("valid_from", "t.valid_from").replace(
            "valid_until", "t.valid_until"
        )
        assert prefixed_params == plain_params
        assert "t.valid_from" in prefixed
        assert re.findall(r"(?<!t\.)valid_(?:from|until)", prefixed) == []

    def test_the_fragment_is_one_parenthesised_group(self) -> None:
        # It is ANDed into a WHERE next to other terms, so its OR must not escape.
        for predicate in (
            ValidTime.at(self.START),
            ValidTime.within(self.START, self.END),
            ValidTime.between(self.START, self.END),
        ):
            fragment, _ = predicate.compile()
            depth = 0
            for index, character in enumerate(fragment):
                depth += character == "("
                depth -= character == ")"
                assert depth > 0 or index == len(fragment) - 1, fragment
            assert fragment.startswith("(")
            assert fragment.endswith(")")
