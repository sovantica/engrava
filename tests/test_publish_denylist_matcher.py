"""The publish gate's matcher, sanitizer and positive control, on invented terms only."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tests._publish_denylist_support import (
    CONTROL_TERMS,
    DENYLIST,
    LONG_SPELLINGS,
    LONG_TERM,
    OVERLAP_TERMS,
    SHORT_TERM,
    SINGLE_TERM,
    WHITESPACE_SPELLINGS,
    assert_no_fragment,
    assert_no_term,
    load_module,
)

if TYPE_CHECKING:
    from types import ModuleType

SINGLES = ((SINGLE_TERM, 2), (SHORT_TERM, 3))
FORMS = (
    "{t}",
    "{t}_adapter",
    "my_{t}",
    "{t}-cli",
    "{t}.py",
    "dir/{t}/x",
    "see {t} here",
    "({t})",
    "{t}\n",
)


def _never_found(self: object, text: str) -> bool:
    return False


def _checks_no_name(self: object, unit: str, name: str, label: str | None = None) -> None:
    return None


def _removes_nothing(self: object, text: str) -> str:
    return text


@pytest.fixture(scope="module")
def gate() -> ModuleType:
    return load_module()


@pytest.fixture
def matcher(gate: ModuleType) -> object:
    return gate.Matcher(gate.parse_terms(DENYLIST))


class TestParseTerms:
    def test_one_term_per_non_blank_line_trimmed(self, gate: ModuleType) -> None:
        assert gate.parse_terms("a b\n\n  c  \r\nd\n") == ["a b", "c", "d"]

    def test_a_byte_order_mark_at_the_start_is_not_part_of_the_first_term(
        self, gate: ModuleType
    ) -> None:
        mark = "\N{ZERO WIDTH NO-BREAK SPACE}"
        assert gate.parse_terms(f"{mark}first term\nsecond") == ["first term", "second"]

    def test_a_lone_carriage_return_separates_terms(self, gate: ModuleType) -> None:
        assert gate.parse_terms("a\rb") == ["a", "b"]

    @pytest.mark.parametrize("raw", ["", "\n", "\n\n", "  \r\n \t ", " "])
    def test_nothing_left_is_an_error(self, gate: ModuleType, raw: str) -> None:
        with pytest.raises(gate.DenylistError):
            gate.parse_terms(raw)

    def test_the_position_counts_non_blank_lines(self, gate: ModuleType) -> None:
        found = gate.Matcher(gate.parse_terms("\n\nfirstterm\n\nsecondterm\n"))
        assert [span.term for span in found.spans("secondterm")] == [2]


class TestHits:
    @pytest.mark.parametrize("text", LONG_SPELLINGS)
    def test_every_spelling_of_the_long_term_hits(self, matcher: object, text: str) -> None:
        assert [span.term for span in matcher.spans(text)] == [1]  # type: ignore[attr-defined]

    @pytest.mark.parametrize("form", FORMS)
    @pytest.mark.parametrize("spelling", LONG_SPELLINGS)
    def test_the_long_term_hits_in_identifier_and_path_forms(
        self, matcher: object, spelling: str, form: str
    ) -> None:
        found = matcher.spans(form.format(t=spelling))  # type: ignore[attr-defined]
        assert [span.term for span in found] == [1]

    @pytest.mark.parametrize("form", FORMS)
    @pytest.mark.parametrize(("term", "number"), SINGLES)
    def test_a_single_word_term_hits_in_identifier_and_path_forms(
        self, matcher: object, term: str, number: int, form: str
    ) -> None:
        for spelling in (term, term.upper(), term.capitalize()):
            found = matcher.spans(form.format(t=spelling))  # type: ignore[attr-defined]
            assert [span.term for span in found] == [number]

    def test_a_hit_at_the_very_start_and_the_very_end(self, matcher: object) -> None:
        assert matcher.search(SHORT_TERM)  # type: ignore[attr-defined]
        assert matcher.search(f"x {SHORT_TERM}")  # type: ignore[attr-defined]
        assert matcher.search(f"{SHORT_TERM} x")  # type: ignore[attr-defined]

    def test_a_term_with_a_regular_expression_character_is_literal(self, gate: ModuleType) -> None:
        found = gate.Matcher(["a.c", "x+y"])
        assert found.search("a.c")
        assert not found.search("abc")
        assert found.search("x+y")
        assert not found.search("xxy")


class TestNoHit:
    @pytest.mark.parametrize(
        "text",
        [
            "xfrumbletonx",
            "frumbletons",
            "afrumbleton",
            "frumbleton2",
            "7frumbleton",
            "qzx",
            "xqz",
            "1qz",
            "qz2",
            "zorblaxquuxnode",
            "zorblax quuxnodes",
            "azorblax quuxnode",
            "zorblax.quuxnode",
            "frumble ton",
        ],
    )
    def test_a_term_inside_a_longer_alphanumeric_word_is_not_a_hit(
        self, matcher: object, text: str
    ) -> None:
        assert not matcher.search(text)  # type: ignore[attr-defined]
        assert matcher.spans(text) == []  # type: ignore[attr-defined]

    def test_a_non_ascii_letter_next_to_a_term_is_a_word_character(self, matcher: object) -> None:
        assert not matcher.search("\N{LATIN SMALL LETTER E WITH ACUTE}qz")  # type: ignore[attr-defined]
        assert not matcher.search("qz\N{LATIN SMALL LETTER E WITH ACUTE}")  # type: ignore[attr-defined]


class TestSanitizer:
    def test_every_match_becomes_the_constant_marker(
        self, gate: ModuleType, matcher: object
    ) -> None:
        cleaned = matcher.sanitize("my_zorblax-quuxnode.py and QZ")  # type: ignore[attr-defined]
        assert cleaned == f"my_{gate.MARKER}.py and {gate.MARKER}"

    def test_a_text_without_a_match_is_unchanged(self, matcher: object) -> None:
        assert matcher.sanitize("nothing to remove here") == "nothing to remove here"  # type: ignore[attr-defined]

    def test_overlapping_matches_of_different_terms_leave_no_part_of_either(
        self, gate: ModuleType
    ) -> None:
        overlapping = gate.Matcher(["ovlpa ovlpb", "ovlpb ovlpc"])
        assert overlapping.sanitize("x ovlpa ovlpb ovlpc y") == f"x {gate.MARKER} y"

    @pytest.mark.parametrize(
        "text",
        [
            "qzqz",
            "qz qz",
            "qz_qz",
            "xqz qz",
            "qz-qz-qz",
            "frumbleton qz zorblax-quuxnode",
            "zorblax quuxnode_frumbleton",
        ],
    )
    def test_the_sanitized_text_never_matches(self, matcher: object, text: str) -> None:
        cleaned = matcher.sanitize(text)  # type: ignore[attr-defined]
        assert not matcher.search(cleaned)  # type: ignore[attr-defined]

    def test_a_label_loses_control_characters_before_it_is_sanitized(self, matcher: object) -> None:
        assert matcher.label("a\nfake: line\x1b[0m") == "a?fake: line?[0m"  # type: ignore[attr-defined]


class TestControl:
    def test_the_control_passes_for_a_working_matcher(
        self, gate: ModuleType, matcher: object
    ) -> None:
        gate.run_control(matcher)

    def test_an_always_false_matcher_fails_the_control(
        self, gate: ModuleType, matcher: object, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(gate.Matcher, "search", _never_found)
        with pytest.raises(gate.DenylistError):
            gate.run_control(matcher)

    def test_a_matcher_that_misses_one_term_fails_the_control_and_names_its_position(
        self, gate: ModuleType, matcher: object, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        original = gate.Matcher.spans
        monkeypatch.setattr(
            gate.Matcher,
            "spans",
            lambda self, text: [span for span in original(self, text) if span.term != 3],
        )
        with pytest.raises(gate.DenylistError, match="term 3") as raised:
            gate.run_control(matcher)
        assert_no_term(str(raised.value))

    def test_a_matcher_with_the_wrong_boundary_fails_the_control(
        self, gate: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # With the underscore counted as a word character, "my_<term>" is no longer found.
        monkeypatch.setattr(gate, "_NOT_AFTER_ALNUM", r"(?<![^\W])")
        broken = gate.Matcher(gate.parse_terms(DENYLIST))
        with pytest.raises(gate.DenylistError):
            gate.run_control(broken)

    def test_a_name_check_that_finds_nothing_fails_the_control(
        self, gate: ModuleType, matcher: object, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(gate.Scanner, "scan_name", _checks_no_name)
        with pytest.raises(gate.DenylistError, match="term 1 was not flagged in a name"):
            gate.run_control(matcher)

    def test_a_sanitizer_that_removes_nothing_fails_the_control(
        self, gate: ModuleType, matcher: object, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(gate.Matcher, "sanitize", _removes_nothing)
        with pytest.raises(gate.DenylistError, match="not removed"):
            gate.run_control(matcher)

    def test_a_term_that_matches_the_marker_fails_the_control(self, gate: ModuleType) -> None:
        with pytest.raises(gate.DenylistError, match="marker"):
            gate.run_control(gate.Matcher(["*"]))

    def test_a_term_that_cannot_be_written_to_a_file_fails_the_control(
        self, gate: ModuleType
    ) -> None:
        # What the operating system hands over for a byte that is not UTF-8.
        unwritable = gate.Matcher(["bad\udcffterm"])
        with pytest.raises(gate.DenylistError, match="term 1 cannot be written"):
            gate.run_control(unwritable)

    def test_the_control_covers_the_long_term_in_every_separator(self, gate: ModuleType) -> None:
        spellings = gate._spellings(LONG_TERM)
        for expected in ("zorblax quuxnode", "zorblax-quuxnode", "zorblax_quuxnode"):
            assert expected in spellings
        assert "ZORBLAX-QUUXNODE" in spellings


class TestOverlappingOccurrences:
    """A term that overlaps itself or another term leaves no fragment of either occurrence."""

    @pytest.fixture
    def overlapping(self, gate: ModuleType) -> object:
        return gate.Matcher(list(OVERLAP_TERMS))

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("zorblax zorblax zorblax.txt", "[***].txt"),
            ("zorblax-zorblax_zorblax", "[***]"),
            ("zorblax_zorblax-zorblax", "[***]"),
            ("ZORBLAX zorblax-ZORBLAX_zorblax x", "[***] x"),
            ("a zorblax zorblax zorblax zorblax zorblax b", "a [***] b"),
            ("x ovlpa ovlpb ovlpc y", "x [***] y"),
            ("ovlpa-ovlpb_ovlpc", "[***]"),
            ("ovlpa_ovlpb-ovlpc.py", "[***].py"),
            ("zorblax zorblax zorblax ovlpa ovlpb ovlpc", "[***] [***]"),
        ],
    )
    def test_the_masked_text_has_no_term_and_no_fragment_of_one(
        self, overlapping: object, text: str, expected: str
    ) -> None:
        cleaned = overlapping.sanitize(text)  # type: ignore[attr-defined]
        assert cleaned == expected
        assert_no_fragment(OVERLAP_TERMS, cleaned)

    def test_every_occurrence_of_a_self_overlapping_term_is_a_span(
        self, overlapping: object
    ) -> None:
        found = overlapping.spans("zorblax zorblax zorblax")  # type: ignore[attr-defined]
        assert [(span.start, span.end) for span in found] == [(0, 15), (8, 23)]

    def test_two_terms_that_overlap_are_both_found(self, overlapping: object) -> None:
        found = overlapping.spans("ovlpa ovlpb ovlpc")  # type: ignore[attr-defined]
        assert [(span.term, span.start, span.end) for span in found] == [(2, 0, 11), (3, 6, 17)]

    def test_the_fragment_check_itself_catches_a_leftover(self) -> None:
        with pytest.raises(AssertionError):
            assert_no_fragment(OVERLAP_TERMS, "[***] zorblax.txt")


class TestControlCharactersInTerms:
    """A term that holds a control character is masked whole: the escape runs after masking."""

    @pytest.fixture
    def controlled(self, gate: ModuleType) -> object:
        return gate.Matcher(list(CONTROL_TERMS))

    @pytest.mark.parametrize("term", CONTROL_TERMS)
    def test_the_control_passes_and_the_term_is_found_as_written(
        self, gate: ModuleType, controlled: object, term: str
    ) -> None:
        gate.run_control(controlled)
        assert [span.term for span in controlled.spans(f"a/{term}.txt")] == [  # type: ignore[attr-defined]
            CONTROL_TERMS.index(term) + 1
        ]

    @pytest.mark.parametrize("term", CONTROL_TERMS)
    def test_a_label_holding_the_term_is_masked_before_its_controls_are_escaped(
        self, controlled: object, term: str
    ) -> None:
        cleaned = controlled.label(f"dir/{term}.txt")  # type: ignore[attr-defined]
        assert cleaned == "dir/[***].txt"
        assert_no_fragment(CONTROL_TERMS, cleaned)

    def test_a_control_character_next_to_a_term_is_escaped_and_the_term_is_masked(
        self, controlled: object
    ) -> None:
        cleaned = controlled.label("x\nzorblax\tquuxnode\x1b[0m")  # type: ignore[attr-defined]
        assert cleaned == "x?[***]?[0m"

    @pytest.mark.parametrize("spelling", [*LONG_SPELLINGS, *WHITESPACE_SPELLINGS])
    def test_a_term_written_with_a_tab_matches_every_spelling_of_it(
        self, gate: ModuleType, spelling: str
    ) -> None:
        tabbed = gate.Matcher(["zorblax\tquuxnode"])
        assert [(span.start, span.end) for span in tabbed.spans(spelling)] == [(0, len(spelling))]

    @pytest.mark.parametrize("spelling", [*LONG_SPELLINGS, *WHITESPACE_SPELLINGS])
    def test_a_term_written_with_a_no_break_space_matches_every_spelling_of_it(
        self, gate: ModuleType, spelling: str
    ) -> None:
        spaced = gate.Matcher(["zorblax\N{NO-BREAK SPACE}quuxnode"])
        assert [(span.start, span.end) for span in spaced.spans(spelling)] == [(0, len(spelling))]

    @pytest.mark.parametrize(
        "term", ["escone\x1besctwo", "delone\x7fdeltwo"], ids=["escape", "delete"]
    )
    def test_an_escape_or_delete_inside_a_term_matches_only_itself(
        self, gate: ModuleType, term: str
    ) -> None:
        literal = gate.Matcher([term])
        first, second = term.replace("\x1b", "\x00").replace("\x7f", "\x00").split("\x00")
        assert literal.search(term)
        for other in (" ", "-", "_", "\t", "\n", "\r\n", "\N{NO-BREAK SPACE}", ""):
            assert not literal.search(f"{first}{other}{second}")

    def test_the_list_loader_keeps_a_control_character_inside_a_term(
        self, gate: ModuleType
    ) -> None:
        assert gate.parse_terms("\tzorblax\tquuxnode\t\nsecond") == [
            "zorblax\tquuxnode",
            "second",
        ]


class TestWhitespaceInTheSeparatorClass:
    """Hyphen, underscore and any whitespace are one separator class; a run counts as one."""

    @pytest.fixture
    def long(self, gate: ModuleType) -> object:
        return gate.Matcher([LONG_TERM])

    @pytest.mark.parametrize("spelling", WHITESPACE_SPELLINGS)
    def test_every_whitespace_spelling_is_one_whole_span(self, long: object, spelling: str) -> None:
        found = long.spans(spelling)  # type: ignore[attr-defined]
        assert [(span.start, span.end) for span in found] == [(0, len(spelling))]

    @pytest.mark.parametrize("form", FORMS)
    @pytest.mark.parametrize("spelling", WHITESPACE_SPELLINGS)
    def test_whitespace_spellings_hit_in_identifier_and_path_forms(
        self, long: object, spelling: str, form: str
    ) -> None:
        assert long.search(form.format(t=spelling))  # type: ignore[attr-defined]

    @pytest.mark.parametrize("spelling", WHITESPACE_SPELLINGS)
    def test_the_whole_span_is_masked_across_the_break(
        self, gate: ModuleType, long: object, spelling: str
    ) -> None:
        assert long.sanitize(f"a {spelling} b") == f"a {gate.MARKER} b"  # type: ignore[attr-defined]
        assert long.label(f"dir/{spelling}.txt") == "dir/[***].txt"  # type: ignore[attr-defined]

    @pytest.mark.parametrize(
        "spelling", ["zorblax\n.quuxnode", "zorblax.\nquuxnode", "zorblaxquuxnode"]
    )
    def test_a_non_separator_between_the_words_is_not_a_hit(
        self, long: object, spelling: str
    ) -> None:
        assert not long.search(spelling)  # type: ignore[attr-defined]

    def test_the_outer_boundaries_reject_an_attached_word_character(self, long: object) -> None:
        assert not long.search("xzorblax\nquuxnode")  # type: ignore[attr-defined]
        assert not long.search("zorblax\nquuxnodex")  # type: ignore[attr-defined]
        assert long.search("x\nzorblax\nquuxnode\ny")  # type: ignore[attr-defined]

    def test_overlapping_occurrences_across_line_breaks_are_masked_whole(
        self, gate: ModuleType
    ) -> None:
        overlapping = gate.Matcher(list(OVERLAP_TERMS))
        cleaned = overlapping.sanitize("zorblax\nzorblax\r\nzorblax\t-zorblax")
        assert cleaned == "[***]"
        assert_no_fragment(OVERLAP_TERMS, cleaned)

    def test_the_control_writes_the_whitespace_spellings_too(self, gate: ModuleType) -> None:
        spellings = gate._spellings(LONG_TERM)
        for expected in ("zorblax\tquuxnode", "zorblax\nquuxnode", "zorblax\r\nquuxnode"):
            assert expected in spellings
        assert "zorblax\N{NO-BREAK SPACE}quuxnode" in spellings
        assert "ZORBLAX\N{LINE SEPARATOR}QUUXNODE" in spellings

    @pytest.mark.parametrize(
        "narrow",
        ["[-_ ]+", "[-_ \\t]+", "[-_ \\t\\r]+", "[-_\\t\\n\\r]+", "[-_ \\t\\n\\r]+"],
        ids=["space-only", "no-newline", "no-line-feed", "no-space", "no-no-break-space"],
    )
    def test_a_matcher_with_a_narrower_class_fails_the_control(
        self, gate: ModuleType, monkeypatch: pytest.MonkeyPatch, narrow: str
    ) -> None:
        monkeypatch.setattr(gate, "_SEPARATOR_CLASS", narrow)
        with pytest.raises(gate.DenylistError, match="term 1 was not flagged"):
            gate.run_control(gate.Matcher([LONG_TERM]))

    def test_a_matcher_that_keeps_whitespace_in_a_term_literal_fails_the_control(
        self, gate: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(gate, "_is_separator", lambda character: character in "-_")
        with pytest.raises(gate.DenylistError, match="term 1 was not flagged"):
            gate.run_control(gate.Matcher(["zorblax\tquuxnode"]))


class TestSeparatorsAtTheEndsOfATerm:
    """Leading and trailing separators are dropped when a term is compiled."""

    @pytest.mark.parametrize(
        "term", ["_zorblax", "zorblax_", "-zorblax-", "\tzorblax\n", "__ zorblax --"]
    )
    def test_a_term_behaves_as_its_core(self, gate: ModuleType, term: str) -> None:
        matcher = gate.Matcher([term])
        for text in ("zorblax", "x_zorblax", "a zorblax b", "-zorblax", "zorblax_", "zorblax\n"):
            assert matcher.search(text), text
        assert not matcher.search("xzorblax")
        assert not matcher.search("zorblaxx")

    def test_the_separators_around_the_core_are_not_masked(self, gate: ModuleType) -> None:
        matcher = gate.Matcher(["_zorblax_"])
        assert matcher.sanitize("a _zorblax_ b") == "a _[***]_ b"

    def test_interior_separators_still_take_every_spelling(self, gate: ModuleType) -> None:
        matcher = gate.Matcher(["_zorblax quuxnode_"])
        for spelling in LONG_SPELLINGS:
            assert matcher.search(spelling), spelling

    def test_the_control_passes_for_such_terms(self, gate: ModuleType) -> None:
        terms = ["_zorblax", "zorblax_", "-zorblax quuxnode-", "\tfrumbleton", "qz__"]
        gate.run_control(gate.Matcher(terms))

    @pytest.mark.parametrize("term", ["-", "_", "--", "_-_", " - ", "\t-\t"])
    def test_a_term_of_only_separators_is_refused(self, gate: ModuleType, term: str) -> None:
        with pytest.raises(gate.DenylistError, match="term 2 holds nothing but separators"):
            gate.Matcher(["fine", term])
