"""Unit tests for ``scripts/check_moved_functions_unchanged.py`` itself.

Each case calls the tool's own comparison function, ``_compare_function_sources``,
directly on synthetic whole-file source text -- no git ref, no real moved
function, no subprocess. That function is the one place the tool decides
"changed" versus "unchanged", so a regression in the decision itself, not a
reimplementation of it, is what these cases would catch.

The cases mirror the defects two earlier versions of the tool actually had:
a text-extract-plus-dedent step hid a docstring indentation change and raised
``IndentationError`` on a parenthesised decorator or an unindented multi-line
string; this version never extracts or re-parses a snippet at all, so those
inputs are exercised here specifically to pin that they no longer raise and
no longer compare equal when they should not.
"""

from __future__ import annotations

import ast
import textwrap

import scripts.check_moved_functions_unchanged as check_tool


def _compare(
    old_source: str,
    old_path: str,
    new_source: str,
    new_path: str,
    rewrites: list[tuple[str, str]] | None = None,
) -> str | None:
    """Dedent both sources and run the tool's own comparison on them."""
    parsed_rewrites = [check_tool._parse_rewrite(f"{old}=>{new}") for old, new in rewrites or []]
    return check_tool._compare_function_sources(
        textwrap.dedent(old_source),
        old_path,
        textwrap.dedent(new_source),
        new_path,
        parsed_rewrites,
    )


def test_docstring_indentation_change_is_reported_changed() -> None:
    """A docstring's literal content differs only in interior indentation.

    The string constant's bytes differ, so the two dumps differ -- an
    extract-and-dedent step could normalise this difference away, which is
    exactly the "false unchanged" an earlier version of this tool produced.
    """
    old_source = """
        def old_func():
            \"\"\"Summary.

            Detail line.
            \"\"\"
            return 1
    """
    new_source = """
        def new_func():
            \"\"\"Summary.

                Detail line.
            \"\"\"
            return 1
    """
    diff = _compare(old_source, "old_func", new_source, "new_func")
    assert diff is not None


def test_added_decorator_is_reported_changed() -> None:
    """A decorator present only on the new side is caught.

    ``decorator_list`` is a normal field of the function node compared
    directly -- not something a line-anchored text extraction could drop.
    """
    old_source = """
        def old_func():
            return 1
    """
    new_source = """
        @some_decorator
        def new_func():
            return 1
    """
    diff = _compare(old_source, "old_func", new_source, "new_func")
    assert diff is not None


def test_unchanged_parenthesised_decorator_is_reported_unchanged() -> None:
    """A parenthesised decorator, unchanged, compares equal and raises nothing.

    An earlier version of this tool raised ``IndentationError`` here: it
    relocated the function node to the decorator's line and re-parsed an
    extracted, dedented snippet. This version never extracts or re-parses
    anything -- it reads the node directly out of a single whole-file parse.
    """
    old_source = """
        class Old:
            @(
                staticmethod
            )
            def old_method():
                return 1
    """
    new_source = """
        class New:
            @(
                staticmethod
            )
            def new_method():
                return 1
    """
    diff = _compare(old_source, "Old.old_method", new_source, "New.new_method")
    assert diff is None


def test_unchanged_multiline_string_with_unindented_lines_is_reported_unchanged() -> None:
    """A multi-line string literal whose interior lines are not indented.

    The same extract-and-dedent step that hid the docstring change could
    also raise ``IndentationError`` reparsing a method whose body contains a
    multi-line string with lines flush to column zero, once lifted out of
    its original indentation context. This version compares the node from
    its single whole-file parse, so no such reparse ever happens.
    """
    old_source = '''
        class Old:
            def old_method(self):
                text = """
        Unindented line.
            Partially indented line.
        """
                return text
    '''
    new_source = '''
        class New:
            def new_method(self):
                text = """
        Unindented line.
            Partially indented line.
        """
                return text
    '''
    diff = _compare(old_source, "Old.old_method", new_source, "New.new_method")
    assert diff is None


def test_unchanged_function_moved_into_a_class_as_a_method_is_unchanged() -> None:
    """A module-level function relocated into a class, body and args identical."""
    old_source = """
        def old_func(self, x):
            return self._y + x
    """
    new_source = """
        class New:
            def new_func(self, x):
                return self._y + x
    """
    diff = _compare(old_source, "old_func", new_source, "New.new_func")
    assert diff is None


def test_rewrite_does_not_match_inside_a_longer_attribute_name() -> None:
    """``self._db=>self._core._db`` leaves an unrelated ``self._db_path`` alone.

    Whole-subtree matching compares each candidate's own structural dump
    against the pattern's; ``self._db_path`` is a different ``Attribute``
    (its ``attr`` is ``"_db_path"``, not ``"_db"``), so its dump never equals
    the pattern's and it is never touched -- unlike a literal substring
    replace, which would have matched the ``self._db`` prefix inside it too.
    """
    old_source = """
        class Old:
            def old_method(self):
                value = self._db_path
                return self._db.execute(value)
    """
    new_source = """
        class New:
            def new_method(self):
                value = self._db_path
                return self._core._db.execute(value)
    """
    diff = _compare(
        old_source,
        "Old.old_method",
        new_source,
        "New.new_method",
        rewrites=[("self._db", "self._core._db")],
    )
    assert diff is None


def test_changed_constant_is_reported_changed() -> None:
    """A single literal value changed inside an otherwise identical body."""
    old_source = """
        def old_func():
            return 42
    """
    new_source = """
        def new_func():
            return 43
    """
    diff = _compare(old_source, "old_func", new_source, "new_func")
    assert diff is not None


def test_rewrite_pattern_matches_regardless_of_context() -> None:
    """A rewritten reference matches whether it is read, assigned to or deleted.

    The matched node's own ``ctx`` -- not the pattern's (always ``Load``,
    since it is parsed in ``mode="eval"``) -- carries over to the
    replacement, so a rewrite declared once applies the same way to a read
    and to an assignment target.
    """
    old_source = """
        def old_func(self):
            self._db = None
            return self._db
    """
    new_source = """
        def new_func(self):
            self._core._db = None
            return self._core._db
    """
    diff = _compare(
        old_source,
        "old_func",
        new_source,
        "new_func",
        rewrites=[("self._db", "self._core._db")],
    )
    assert diff is None


def test_dump_ignoring_ctx_ignores_only_ctx() -> None:
    """Two subtrees differing only in ``ctx`` dump identically; a real diff still shows."""
    load_name = ast.parse("self._db", mode="eval").body
    store_name = ast.parse("self._db = 1").body[0].targets[0]
    assert check_tool._dump_ignoring_ctx(load_name) == check_tool._dump_ignoring_ctx(store_name)

    other_attr = ast.parse("self._db_path", mode="eval").body
    assert check_tool._dump_ignoring_ctx(load_name) != check_tool._dump_ignoring_ctx(other_attr)


def test_compound_tuple_assignment_rewrite_is_reported_unchanged() -> None:
    """A whole-tuple rewrite leaves a plain tuple assignment target reported unchanged.

    The rewrite pattern is parsed with ``mode="eval"``, so the replacement's
    own children -- the two attribute elements inside the tuple -- always
    carry a ``Load`` context, regardless of what the matched node's children
    actually were; only the outermost replacement node's own ``ctx`` is set
    to the matched node's (``Store``, here, since the tuple is an assignment
    target). The final comparison must not treat that leftover child
    ``ctx`` mismatch as a change.
    """
    old_source = """
        def old_func(self):
            (self._a, self._b) = (1, 2)
    """
    new_source = """
        def new_func(self):
            (self._core._a, self._core._b) = (1, 2)
    """
    diff = _compare(
        old_source,
        "old_func",
        new_source,
        "new_func",
        rewrites=[("(self._a, self._b)", "(self._core._a, self._core._b)")],
    )
    assert diff is None


def test_compound_tuple_del_rewrite_is_reported_unchanged() -> None:
    """The same compound rewrite applied to a ``del`` target is also reported unchanged.

    ``del (self._a, self._b)`` parses with every element's own ``ctx``
    already ``Del``, not ``Load`` -- the context the rewrite pattern itself
    was parsed in -- so this is the sharpest version of the same gap: the
    replacement's children stay at the pattern's ``Load``, while the real
    new source's children are genuinely ``Del``.
    """
    old_source = """
        def old_func(self):
            del (self._a, self._b)
    """
    new_source = """
        def new_func(self):
            del (self._core._a, self._core._b)
    """
    diff = _compare(
        old_source,
        "old_func",
        new_source,
        "new_func",
        rewrites=[("(self._a, self._b)", "(self._core._a, self._core._b)")],
    )
    assert diff is None


def _compare_slice(
    old_source: str,
    old_path: str,
    new_source: str,
    new_path: str,
    *,
    old_slice: slice,
    new_slice: slice,
    rewrites: list[tuple[str, str]] | None = None,
) -> str | None:
    """Dedent both sources and run the tool's slice-mode comparison on them."""
    parsed_rewrites = [check_tool._parse_rewrite(f"{old}=>{new}") for old, new in rewrites or []]
    return check_tool._compare_function_slice_sources(
        textwrap.dedent(old_source),
        old_path,
        textwrap.dedent(new_source),
        new_path,
        parsed_rewrites,
        old_slice=old_slice,
        new_slice=new_slice,
    )


def test_slice_mode_matches_a_prefix_despite_a_different_docstring() -> None:
    """Slice mode skips each function's own docstring at ``body[0]``.

    The two docstrings differ (and are excluded from both slices), but the
    three statements after them are identical -- proving a split can move
    the version-dispatch prefix of one function into a differently
    documented new one and still verify unchanged.
    """
    old_source = '''
        def old_func():
            """Old docstring."""
            a = 1
            b = 2
            return a + b
    '''
    new_source = '''
        def new_func():
            """A completely different new docstring."""
            a = 1
            b = 2
            return a + b
    '''
    diff = _compare_slice(
        old_source, "old_func", new_source, "new_func", old_slice=slice(1, 4), new_slice=slice(1, 4)
    )
    assert diff is None


def test_slice_mode_catches_a_dropped_statement() -> None:
    """A statement missing from the new slice is reported changed."""
    old_source = """
        def old_func():
            a = 1
            b = 2
            return a + b
    """
    new_source = """
        def new_func():
            a = 1
            return a + b
    """
    diff = _compare_slice(
        old_source, "old_func", new_source, "new_func", old_slice=slice(0, 3), new_slice=slice(0, 2)
    )
    assert diff is not None


def test_slice_mode_tail_matches_the_suffix_after_a_delegating_call() -> None:
    """The statements *after* a split point compare unchanged too.

    Mirrors ``ensure_schema``'s own split: the old function's tail
    (everything after its version-dispatch prefix) must equal the new
    function's tail (everything after its one-line delegating call).
    """
    old_source = """
        def old_func(self):
            self._dispatch()
            self._db.execute("PRAGMA foreign_keys=ON")
            self._probe()
    """
    new_source = """
        def new_func(self):
            self._migrator.dispatch()
            self._db.execute("PRAGMA foreign_keys=ON")
            self._probe()
    """
    diff = _compare_slice(
        old_source, "old_func", new_source, "new_func", old_slice=slice(1, 3), new_slice=slice(1, 3)
    )
    assert diff is None


def test_slice_mode_applies_the_rewrite_map_like_whole_function_mode() -> None:
    """A declared rewrite applies inside a slice comparison just as it does for a whole function."""
    old_source = """
        def old_func(self):
            a = 1
            return self._db
    """
    new_source = """
        def new_func(self):
            a = 1
            return self._core._db
    """
    diff = _compare_slice(
        old_source,
        "old_func",
        new_source,
        "new_func",
        old_slice=slice(0, 2),
        new_slice=slice(0, 2),
        rewrites=[("self._db", "self._core._db")],
    )
    assert diff is None


def test_sliced_qualified_name_parses_bounds_and_round_trips() -> None:
    """``[START:END]`` parses into integers; an empty bound parses as ``None``."""
    sliced = check_tool.SlicedQualifiedName.parse("pkg.mod:Class.method[1:5]")
    assert sliced.name == check_tool.QualifiedName(module="pkg.mod", in_module_path="Class.method")
    assert (sliced.start, sliced.end) == (1, 5)
    assert sliced.as_slice() == slice(1, 5)
    assert str(sliced) == "pkg.mod:Class.method[1:5]"

    open_ended = check_tool.SlicedQualifiedName.parse("pkg.mod:func[2:]")
    assert (open_ended.start, open_ended.end) == (2, None)

    whole_body = check_tool.SlicedQualifiedName.parse("pkg.mod:func")
    assert (whole_body.start, whole_body.end) == (None, None)
    assert str(whole_body) == "pkg.mod:func"


def test_compound_tuple_rewrite_still_catches_a_real_change() -> None:
    """Ignoring ``ctx`` in the final comparison does not swallow a genuine difference.

    The declared rewrite only accounts for renaming ``self._a``/``self._b``
    to ``self._core._a``/``self._core._b``; the new side instead has
    ``self._core._c`` where the rewritten old side has ``self._core._b`` --
    a real difference in ``Attribute.attr``, not a ``ctx`` artifact, so it
    must still be reported.
    """
    old_source = """
        def old_func(self):
            (self._a, self._b) = (1, 2)
    """
    new_source = """
        def new_func(self):
            (self._core._a, self._core._c) = (1, 2)
    """
    diff = _compare(
        old_source,
        "old_func",
        new_source,
        "new_func",
        rewrites=[("(self._a, self._b)", "(self._core._a, self._core._b)")],
    )
    assert diff is not None
