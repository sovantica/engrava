r"""Verify that a collaborator extraction moved functions unchanged.

A collaborator move is supposed to be mechanical: the function's behaviour
does not change, only where it lives and, for the state it reads through the
facade, what expression names that state. This script makes that claim
checkable instead of asserted: given a pre-move git ref, a list of
``old_qualified_name=new_qualified_name`` pairs, and an ordered rewrite map,
it

1. parses the *entire* old file, as it existed at the given ref, and the
   *entire* new file, from the working tree, with ``ast.parse`` -- never a
   re-parsed, dedented text snippet. Re-parsing an extracted, dedented
   snippet is how an earlier version of this script went wrong: dedenting
   can reindent a multi-line string literal that was never meant to move,
   and raise on a decorator written across several lines; it can also
   silently swallow a genuine docstring edit when the dedent happens to
   normalise both versions the same way;
2. locates each moved function by its qualified path (``_find_function``) in
   both trees -- unchanged from before;
3. on deep copies of the two function nodes, blanks the outermost node's own
   ``name`` to the same placeholder. The one change a move is allowed to
   make is renaming the function itself (for example ``metrics`` ->
   ``snapshot``); nothing nested inside the body is touched by this step;
4. applies the declared rewrite map to the old copy. Each ``OLD=>NEW`` is
   parsed once as a Python expression (``ast.parse(text, mode="eval").body``).
   An ``ast.NodeTransformer`` walks the old copy and replaces any subtree
   whose structural dump equals ``OLD``'s, ignoring ``ctx``, with a fresh
   deep copy of ``NEW``. Matching is whole-subtree only, so ``self._db``
   never matches inside ``self._db_path`` (a different ``Attribute.attr``,
   hence a different dump), and a renamed state reference matches whether
   the site reads it, assigns to it or deletes it -- the replacement's own
   outermost ``ctx`` is set to the matched node's, so relocating a reference
   never changes what kind of reference it is;
5. compares the two copies with the same ctx-stripping dump used for pattern
   matching (``_dump_ignoring_ctx``), not plain ``ast.dump`` -- decorators,
   every docstring constant exactly, defaults and annotations included,
   source positions and ``ctx`` excluded. A compound target such as
   ``(self._a, self._b) = (1, 2)`` rewritten element-by-element leaves the
   replacement tuple's own ``ctx`` set to ``Store`` but its freshly
   substituted children at their pattern's default ``Load``; since a real
   ``Load``/``Store``/``Del`` difference always comes with a different
   parent node, ``ctx`` adds nothing this comparison needs;
6. exits non-zero and prints a unified diff of the two dumps for every move
   that still differs beyond what the rewrite map explains.

A qualified name has the form ``<dotted.module.path>:<InClass.path.to.func>``,
for example ``pkg.mod:SomeClass.some_method`` for a method, or
``pkg.mod:some_function`` for a module-level function. The module path is
resolved to a file by straightforward package-path arithmetic (dots to
slashes, under ``src/``), not by importing anything -- the old ref's module
need not even be importable in isolation.

Usage, with a concrete example: a method ``_old_name`` moved out of
``SqliteFoo`` into a new ``BarCollaborator`` class in a sibling module, where
the move also renamed ``self._state`` reads to ``self._core._state``::

    python scripts/check_moved_functions_unchanged.py \
        --old-ref v0.7.0 \
        --move "pkg.store:SqliteFoo._old_name=pkg.store.core.bar:BarCollaborator.new_name" \
        --rewrite "self._state=>self._core._state"

``--move`` and ``--rewrite`` each repeat: once per moved function, and once
per subtree rewrite that function's move applied (a move with no rewrite
omits ``--rewrite`` entirely). Later extractions reuse this script with their
own arguments; nothing here is specific to any one collaborator. A move that
splits one function into several, or reshapes its signature, is out of this
script's scope by design -- it verifies "moved, not rewritten", not an
arbitrary diff.

**Slice mode** (``--move-slice``) covers the one case that *is* a split: a
hand-written edit divides one function's body between a new collaborator
method and a one-line delegating call left behind (``ensure_schema`` calling
``self._migrator.ensure_core()`` is the first example). ``--move-slice``
takes the same ``OLD=NEW`` qualified-name pair as ``--move``, but either side
may carry a ``[START:END]`` suffix selecting a Python-style slice of that
function's ``body`` statement list (``body[0]`` is the docstring, when there
is one; omitting the brackets, or leaving a bound empty as in ``[1:]`` or
``[:4]``, means exactly what the equivalent Python slice means). The two
selected statement lists -- not two whole functions, and with no name-blanking
step, since there is no enclosing function name to normalise -- are rewritten
and compared exactly like whole-function mode. ``--move`` and ``--move-slice``
may appear in the same invocation and share the one ``--rewrite`` list, so
run the two checks that need *different* rewrites (or none) as two separate
invocations::

    python scripts/check_moved_functions_unchanged.py \
        --old-ref HEAD~1 \
        --move-slice "pkg.store:Foo.ensure_schema[1:5]=pkg.bar:Bar.ensure_core[1:5]" \
        --rewrite "self._db=>self._core._db"

    python scripts/check_moved_functions_unchanged.py \
        --old-ref HEAD~1 \
        --move-slice "pkg.store:SqliteFoo.ensure_schema[5:8]=pkg.store:SqliteFoo.ensure_schema[2:5]"
"""

from __future__ import annotations

import argparse
import ast
import copy
import difflib
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPOSITORY_ROOT / "src"

FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


@dataclass(frozen=True)
class QualifiedName:
    """A moved function's location: a dotted module path plus an in-module path."""

    module: str
    in_module_path: str

    @classmethod
    def parse(cls, text: str) -> QualifiedName:
        """Parse ``<dotted.module.path>:<in.module.path>`` into a ``QualifiedName``."""
        module, sep, in_module_path = text.partition(":")
        if not sep:
            msg = f"qualified name {text!r} is missing the ':' separating module from function"
            raise ValueError(msg)
        return cls(module=module, in_module_path=in_module_path)

    def file_path(self) -> Path:
        """Return the source file this qualified name's module resolves to."""
        return SRC_ROOT.joinpath(*self.module.split(".")).with_suffix(".py")

    def __str__(self) -> str:
        """Return the original ``<module>:<in_module_path>`` spelling."""
        return f"{self.module}:{self.in_module_path}"


@dataclass(frozen=True)
class SlicedQualifiedName:
    """A :class:`QualifiedName` plus an optional ``[START:END]`` body slice.

    No brackets means the whole body (equivalent to Python's own ``[:]``);
    either bound may be left empty the same way a Python slice allows.
    """

    name: QualifiedName
    start: int | None
    end: int | None

    @classmethod
    def parse(cls, text: str) -> SlicedQualifiedName:
        """Parse ``<qualified name>`` or ``<qualified name>[START:END]``.

        Splits on the *last* ``[`` rather than with a regex, so the slice's
        own ``:`` is never confused with the one :meth:`QualifiedName.parse`
        itself splits on (``module:in_module_path``) -- a plain ``rpartition``
        cannot backtrack into the wrong field the way an overeager regex
        alternation could.
        """
        if text.endswith("]") and "[" in text:
            path_text, _, bracket = text.rpartition("[")
            bracket = bracket[:-1]  # drop the trailing "]"
            start_text, sep, end_text = bracket.partition(":")
            if not sep:
                msg = f"slice {text!r} is missing the ':' inside '[START:END]'"
                raise ValueError(msg)
            start = int(start_text) if start_text else None
            end = int(end_text) if end_text else None
        else:
            path_text, start, end = text, None, None
        return cls(name=QualifiedName.parse(path_text), start=start, end=end)

    def as_slice(self) -> slice:
        """Return this slice as a plain Python ``slice`` object."""
        return slice(self.start, self.end)

    def __str__(self) -> str:
        """Return the original ``<name>`` or ``<name>[START:END]`` spelling."""
        if self.start is None and self.end is None:
            return str(self.name)
        start_text = "" if self.start is None else str(self.start)
        end_text = "" if self.end is None else str(self.end)
        return f"{self.name}[{start_text}:{end_text}]"


def _read_source_at_ref(ref: str, path: Path) -> str:
    """Return *path*'s full text as it existed at git ref *ref*."""
    rel = path.relative_to(REPOSITORY_ROOT).as_posix()
    result = subprocess.run(  # noqa: S603
        ["git", "show", f"{ref}:{rel}"],  # noqa: S607
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout


def _find_function(tree: ast.Module, in_module_path: str) -> FunctionNode:
    """Locate the function named by a dot-separated in-module path.

    Each segment but the last may name a class; the last segment must name a
    function or coroutine function.
    """
    parts = in_module_path.split(".")
    body: list[ast.stmt] = tree.body
    node: ast.stmt | None = None
    for index, part in enumerate(parts):
        node = next(
            (
                item
                for item in body
                if isinstance(item, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                and item.name == part
            ),
            None,
        )
        if node is None:
            walked = ".".join(parts[: index + 1])
            msg = f"could not find {walked!r} (looking for {in_module_path!r})"
            raise LookupError(msg)
        body = getattr(node, "body", [])
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        msg = f"{in_module_path!r} resolved to a non-function node: {type(node)}"
        raise TypeError(msg)
    return node


def _dump_ignoring_ctx(value: object) -> str:
    """Render *value* structurally, like ``ast.dump``, but omit every ``ctx`` field.

    A rewrite pattern is parsed with ``ast.parse(expr, mode="eval")``, which
    always produces a ``Load`` context; the subtree it must match in real
    code can carry ``Store`` or ``Del`` instead (an assignment target, a
    ``del`` statement, a ``with ... as`` binding). Context is supplied by the
    surrounding statement, not part of what a pattern means, so the subtree
    comparison this backs ignores every ``ctx`` field entirely -- the
    caller re-applies the matched node's own context to the replacement
    afterward.
    """
    if isinstance(value, ast.AST):
        fields = ", ".join(
            f"{name}={_dump_ignoring_ctx(field_value)}"
            for name, field_value in ast.iter_fields(value)
            if name != "ctx"
        )
        return f"{type(value).__name__}({fields})"
    if isinstance(value, list):
        return "[" + ", ".join(_dump_ignoring_ctx(item) for item in value) + "]"
    return repr(value)


class _RewriteApplier(ast.NodeTransformer):
    """Apply a declared rewrite map to a copy of a function body.

    Each rewrite pairs an *old* pattern expression with a *new* one, both
    parsed once from the ``--rewrite "OLD=>NEW"`` text. A node matches a
    pattern when its structural dump (``_dump_ignoring_ctx``) equals the
    pattern's own -- whole subtrees only, so ``self._db`` never matches
    inside ``self._db_path`` (its ``Attribute.attr`` differs, hence its
    dump differs), and a pattern can never partially match a larger
    expression. On a match, the node is replaced outright by a fresh deep
    copy of the new pattern, with the copy's own outermost ``ctx`` set to
    the *matched* node's -- relocating a reference does not change whether
    it is read, assigned to or deleted. Nothing inside a freshly inserted
    replacement is examined for a further match.
    """

    def __init__(self, rewrites: list[tuple[ast.expr, ast.expr]]) -> None:
        self._rewrites = [(new, _dump_ignoring_ctx(old)) for old, new in rewrites]

    def visit(self, node: ast.AST) -> ast.AST:
        """Replace *node* if it matches a declared pattern, else recurse into it."""
        if isinstance(node, ast.expr):
            node_dump = _dump_ignoring_ctx(node)
            for new_pattern, old_dump in self._rewrites:
                if node_dump == old_dump:
                    replacement = copy.deepcopy(new_pattern)
                    if hasattr(node, "ctx"):
                        replacement.ctx = node.ctx
                    return replacement
        return super().generic_visit(node)


def _apply_rewrites(node: FunctionNode, rewrites: list[tuple[ast.expr, ast.expr]]) -> FunctionNode:
    """Return a deep copy of *node* with every declared rewrite applied."""
    working_copy = copy.deepcopy(node)
    _RewriteApplier(rewrites).visit(working_copy)
    return working_copy


def _apply_rewrites_to_stmts(
    stmts: list[ast.stmt], rewrites: list[tuple[ast.expr, ast.expr]]
) -> list[ast.stmt]:
    """Return a deep copy of a statement list with every declared rewrite applied.

    ``_RewriteApplier`` is an ``ast.NodeTransformer``; visiting a lone
    statement list has nothing to call ``.visit`` on directly, so the copy is
    wrapped in a throwaway ``ast.Module`` first -- ``generic_visit`` walks
    into its ``body`` list field exactly like any other, visiting (and
    possibly replacing) each statement and everything nested inside it.
    """
    container = ast.Module(body=copy.deepcopy(stmts), type_ignores=[])
    _RewriteApplier(rewrites).generic_visit(container)
    return container.body


def _normalised(node: FunctionNode) -> FunctionNode:
    """Return a deep copy of *node* with its own name blanked out.

    A move is allowed to rename the function (for example ``metrics`` ->
    ``snapshot``); everything else -- arguments, decorators, body, nested
    names -- must match exactly, so only the outermost node's ``name`` is
    normalised, not any name nested inside its body.
    """
    normalised = copy.deepcopy(node)
    normalised.name = "<moved-function>"
    return normalised


def _compare_function_sources(
    old_full_source: str,
    old_in_module_path: str,
    new_full_source: str,
    new_in_module_path: str,
    rewrites: list[tuple[ast.expr, ast.expr]],
    *,
    old_label: str = "old",
    new_label: str = "new",
) -> str | None:
    """Compare one moved function's AST across two full-file sources.

    Locates ``old_in_module_path`` in *old_full_source* and
    ``new_in_module_path`` in *new_full_source*, applies *rewrites* to a
    normalised copy of the old node, and compares it against a normalised
    copy of the new node with the same ctx-stripping dump used for pattern
    matching (decorators, docstrings, defaults and annotations included;
    only the outermost function name is blanked, since a move is allowed to
    rename it; ``ctx`` is ignored, since a substituted compound target's
    children can be left at a pattern's default context while the real
    change that context would catch always shows up as a different parent
    node instead). Returns ``None`` on a match, or a unified diff of the two
    dumps otherwise.

    Pure and git-free: takes whole-file source text directly rather than a
    git ref and a file path, so a test can call it on synthetic source
    without touching git or the filesystem.
    """
    old_node = _find_function(ast.parse(old_full_source), old_in_module_path)
    new_node = _find_function(ast.parse(new_full_source), new_in_module_path)

    rewritten_old = _apply_rewrites(_normalised(old_node), rewrites)
    normalised_new = _normalised(new_node)

    old_dump = _dump_ignoring_ctx(rewritten_old)
    new_dump = _dump_ignoring_ctx(normalised_new)
    if old_dump == new_dump:
        return None

    return "\n".join(
        difflib.unified_diff(
            old_dump.splitlines(),
            new_dump.splitlines(),
            fromfile=old_label,
            tofile=new_label,
            lineterm="",
        )
    )


def _compare_function_slice_sources(
    old_full_source: str,
    old_in_module_path: str,
    new_full_source: str,
    new_in_module_path: str,
    rewrites: list[tuple[ast.expr, ast.expr]],
    *,
    old_slice: slice,
    new_slice: slice,
    old_label: str = "old",
    new_label: str = "new",
) -> str | None:
    """Compare a slice of one function's body statements against another's.

    Unlike :func:`_compare_function_sources`, which proves two whole
    functions are the same modulo a rename, this proves one function's body
    is exactly a prefix, a suffix, or some other contiguous section of
    another's -- what a hand-written split needs, when one function's body
    is divided between a new collaborator method and a short delegating call
    left behind. There is no enclosing function name to blank out here (a
    statement list has no name of its own), so unlike the whole-function
    comparison this skips that step entirely and rewrites/compares the
    statement lists as they are.
    """
    old_node = _find_function(ast.parse(old_full_source), old_in_module_path)
    new_node = _find_function(ast.parse(new_full_source), new_in_module_path)

    rewritten_old_stmts = _apply_rewrites_to_stmts(old_node.body[old_slice], rewrites)
    new_stmts = copy.deepcopy(new_node.body[new_slice])

    old_dump = _dump_ignoring_ctx(rewritten_old_stmts)
    new_dump = _dump_ignoring_ctx(new_stmts)
    if old_dump == new_dump:
        return None

    return "\n".join(
        difflib.unified_diff(
            old_dump.splitlines(),
            new_dump.splitlines(),
            fromfile=old_label,
            tofile=new_label,
            lineterm="",
        )
    )


def _parse_rewrite(text: str) -> tuple[ast.expr, ast.expr]:
    """Parse ``<old expr>=><new expr>`` into an ``(old, new)`` pair of parsed expressions."""
    old_text, sep, new_text = text.partition("=>")
    if not sep:
        msg = f"rewrite {text!r} is missing the '=>' separating old from new"
        raise ValueError(msg)
    old_expr = ast.parse(old_text, mode="eval").body
    new_expr = ast.parse(new_text, mode="eval").body
    return old_expr, new_expr


def _parse_move(text: str) -> tuple[QualifiedName, QualifiedName]:
    """Parse ``<old qualname>=<new qualname>`` into a pair of ``QualifiedName``."""
    old, sep, new = text.partition("=")
    if not sep:
        msg = f"move {text!r} is missing the '=' separating old from new qualified name"
        raise ValueError(msg)
    return QualifiedName.parse(old), QualifiedName.parse(new)


def _parse_move_slice(text: str) -> tuple[SlicedQualifiedName, SlicedQualifiedName]:
    """Parse ``<old sliced qualname>=<new sliced qualname>`` into a pair."""
    old, sep, new = text.partition("=")
    if not sep:
        msg = f"move-slice {text!r} is missing the '=' separating old from new qualified name"
        raise ValueError(msg)
    return SlicedQualifiedName.parse(old), SlicedQualifiedName.parse(new)


def _check_one_move(
    old_ref: str,
    old_name: QualifiedName,
    new_name: QualifiedName,
    rewrites: list[tuple[ast.expr, ast.expr]],
) -> str | None:
    """Return ``None`` on a match, or a human-readable diff on a mismatch."""
    old_full_source = _read_source_at_ref(old_ref, old_name.file_path())
    new_full_source = new_name.file_path().read_text(encoding="utf-8")
    return _compare_function_sources(
        old_full_source,
        old_name.in_module_path,
        new_full_source,
        new_name.in_module_path,
        rewrites,
        old_label=f"{old_name} (rewritten, at {old_ref})",
        new_label=str(new_name),
    )


def _check_one_slice_move(
    old_ref: str,
    old: SlicedQualifiedName,
    new: SlicedQualifiedName,
    rewrites: list[tuple[ast.expr, ast.expr]],
) -> str | None:
    """Return ``None`` on a match, or a human-readable diff on a mismatch."""
    old_full_source = _read_source_at_ref(old_ref, old.name.file_path())
    new_full_source = new.name.file_path().read_text(encoding="utf-8")
    return _compare_function_slice_sources(
        old_full_source,
        old.name.in_module_path,
        new_full_source,
        new.name.in_module_path,
        rewrites,
        old_slice=old.as_slice(),
        new_slice=new.as_slice(),
        old_label=f"{old} (rewritten, at {old_ref})",
        new_label=str(new),
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-ref", required=True, help="Git ref the move started from.")
    parser.add_argument(
        "--move",
        action="append",
        default=[],
        dest="moves",
        metavar="OLD_QUALNAME=NEW_QUALNAME",
        help="A moved function, repeatable.",
    )
    parser.add_argument(
        "--move-slice",
        action="append",
        default=[],
        dest="move_slices",
        metavar="OLD_QUALNAME[START:END]=NEW_QUALNAME[START:END]",
        help="A statement-slice comparison, repeatable. See the module docstring.",
    )
    parser.add_argument(
        "--rewrite",
        action="append",
        default=[],
        dest="rewrites",
        metavar="OLD=>NEW",
        help="A subtree rewrite applied to the old source, repeatable.",
    )
    args = parser.parse_args(argv)
    if not args.moves and not args.move_slices:
        parser.error("at least one --move or --move-slice is required")
    return args


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    rewrites = [_parse_rewrite(text) for text in args.rewrites]
    moves = [_parse_move(text) for text in args.moves]
    move_slices = [_parse_move_slice(text) for text in args.move_slices]

    failures: list[tuple[object, object, str]] = []
    for old_name, new_name in moves:
        diff = _check_one_move(args.old_ref, old_name, new_name, rewrites)
        if diff is not None:
            failures.append((old_name, new_name, diff))

    slice_failures: list[tuple[object, object, str]] = []
    for old_sliced, new_sliced in move_slices:
        diff = _check_one_slice_move(args.old_ref, old_sliced, new_sliced, rewrites)
        if diff is not None:
            slice_failures.append((old_sliced, new_sliced, diff))

    for old_name, new_name, diff in failures:
        print(f"CHANGED: {old_name} -> {new_name}")
        print(diff)
        print()

    for old_sliced, new_sliced, diff in slice_failures:
        print(f"CHANGED (slice): {old_sliced} -> {new_sliced}")
        print(diff)
        print()

    total = len(moves) + len(move_slices)
    total_failures = len(failures) + len(slice_failures)
    if total_failures:
        print(f"{total_failures} of {total} move/slice comparisons changed beyond the rewrite map.")
        return 1

    print(f"All {total} move/slice comparisons unchanged modulo the declared rewrite map.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
