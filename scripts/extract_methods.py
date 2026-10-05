r"""Cut named methods out of one class and paste them into another's.

A collaborator extraction moves a block of methods out of ``SqliteEngravaCore``
into a focused class elsewhere, unchanged except for a small, declared set of
attribute-reference rewrites (``self._db`` -> ``self._core._db``, and the
occasional rename a facade or sibling call needs). Doing that entirely by
hand for a few dozen methods at once is exactly the kind of mechanical,
repetitive edit a slipped line or a stray rewrite hides inside -- this script
makes the move itself mechanical and reviewable (`git diff --color-moved`
over its output), instead of trusting a long manual edit.

What it does, given a list of method names, a target module and class, and a
rewrite map:

1. Parses ``--source`` with ``ast`` and locates each named method as a direct
   child of ``--source-class``, by its *original* name -- never a text
   search, so a method name that also appears in a comment or a docstring
   elsewhere in the file is never mistaken for the definition.
2. Groups the requested names into **maximal runs**: method names that sit
   consecutively in ``--source-class``'s body, with no method staying
   behind between them. A run is extracted as **one contiguous slice of raw
   lines**, from its first method's own line to its *last* method's own
   ``end_lineno`` -- never as several per-method slices glued back together.
   This matters because a method can end in a free-standing trailing
   comment with no statement of its own (seen in practice: a closing remark
   after an ``if`` block, with a blank line before it for visual
   separation) -- such a comment is invisible to ``ast`` entirely, attached
   to no node. A comment sitting *between two moved methods* is carried
   across unchanged because the run never looks at the first method's own
   end in the first place, only at the *last* one's; a comment sitting
   between the run's last method and the next, staying one is deliberately
   left where it is (see :func:`_group_into_runs`), since this script has no
   way to tell a trailing remark apart from a section header for what
   follows.
3. Never uses ``ast.unparse``, which would normalise whitespace and quote
   style and, since comments are not part of the AST at all, drop every
   ``# noqa`` and inline comment outright.
4. Applies the declared rewrites (``--rewrite OLD=>NEW``, each a dotted
   attribute path such as ``self._db=>self._core._db``) **token-wise**, with
   ``tokenize`` -- never a blind text substitution. A pattern matches only a
   contiguous run of ``NAME``/``OP`` *code* tokens, never text that happens
   to appear inside a string or a comment (so a docstring that mentions
   ``self._db`` in passing is untouched, and ``self._db_path`` is never
   mistaken for ``self._db`` plus trailing text -- tokenize already treats
   ``_db_path`` as one indivisible ``NAME`` token).
5. Applies every declared rename (``--method OLD=NEW``) the same token-wise
   way, across *every* extracted run at once -- not just the renamed
   method's own run -- so a sibling method in a *different* run that still
   calls ``self.OLD(...)`` (for example a registry entry built once, ahead
   of every step it dispatches to) is updated too.
6. Inserts the rewritten, renamed runs, in the order their first member was
   given on the command line, at the end of ``--target-class``'s body in
   ``--target`` (which must already exist, with the class and its
   ``__init__`` already written by hand -- a collaborator's constructor is
   never mechanical, so this tool does not attempt to generate one). Methods
   *within* a run keep their original relative order -- the contiguous-slice
   extraction in step 2 does not allow reordering them independently, which
   is deliberate: reordering untouched code is not a mechanical move.
7. Deletes every run from ``--source``, together with its own leading blank
   line (if the line right before it is blank), so the surviving members on
   either side of a deleted run end up separated by exactly the one blank
   line convention this project's own formatting already uses, with no
   manual clean-up pass needed.

This is deliberately narrower than a general refactoring tool: it moves named
methods whole, with simple dotted-attribute rewrites, into an already-scaffolded
target class. It does not split a method, does not reshape a signature, and
does not write delegating stubs for a public method some other change needs
to keep behind a one-line shim -- those stay manual, reviewed edits.

Usage::

    python scripts/extract_methods.py \
        --source src/engrava/infrastructure/sqlite/engrava_core.py \
        --source-class SqliteEngravaCore \
        --target src/engrava/infrastructure/sqlite/core/migrator.py \
        --target-class CoreSchemaMigrator \
        --method _core_migration_steps \
        --method _run_pending_core_migrations \
        --method _migrate_core_v4_to_v5=migrate_core_v4_to_v5 \
        --rewrite "self._db=>self._core._db"

Verify the result with ``scripts/check_moved_functions_unchanged.py``, which
compares each moved function's AST against its pre-move form modulo the same
rewrite map -- this script does the move, that one proves it.
"""

from __future__ import annotations

import argparse
import ast
import io
import sys
import tokenize
from dataclasses import dataclass
from pathlib import Path

FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


@dataclass(frozen=True)
class MethodSpec:
    """One ``--method`` argument: the name to cut, and its name after the move."""

    old_name: str
    new_name: str

    @classmethod
    def parse(cls, text: str) -> MethodSpec:
        """Parse ``<old name>`` or ``<old name>=<new name>`` into a ``MethodSpec``."""
        old, sep, new = text.partition("=")
        return cls(old_name=old, new_name=new if sep else old)


@dataclass(frozen=True)
class Rewrite:
    """One ``--rewrite`` argument: a dotted code pattern and its replacement."""

    old: str
    new: str

    @classmethod
    def parse(cls, text: str) -> Rewrite:
        """Parse ``<old pattern>=><new pattern>`` into a ``Rewrite``."""
        old, sep, new = text.partition("=>")
        if not sep:
            msg = f"rewrite {text!r} is missing the '=>' separating old from new"
            raise ValueError(msg)
        return cls(old=old, new=new)


def _pattern_tokens(text: str) -> list[tuple[int, str]]:
    """Tokenize a short code pattern (``self._db``, ``def _old_name``, ...).

    Reuses :mod:`tokenize` for the pattern itself, not a hand-rolled
    ``.``-splitter -- that makes any short, fixed token sequence a valid
    pattern (a dotted attribute path, a ``def <name>`` header, a bare call
    name), not only dotted attribute paths. Keyword and identifier tokens
    both come back as ``NAME`` from :mod:`tokenize` (unlike the ``ast`` /
    ``keyword`` modules, it draws no distinction), which is exactly what
    lets ``def`` and a following method name be one short ``NAME``/``NAME``
    pattern here.
    """
    toks = [
        t
        for t in tokenize.generate_tokens(io.StringIO(text).readline)
        if t.type
        not in (
            tokenize.ENCODING,
            tokenize.NEWLINE,
            tokenize.NL,
            tokenize.INDENT,
            tokenize.DEDENT,
            tokenize.ENDMARKER,
        )
    ]
    return [(t.type, t.string) for t in toks]


def _token_replace(source: str, patterns: list[tuple[str, str]]) -> str:
    """Replace every code-level occurrence of each pattern in *source*.

    Each pattern (``old``, ``new``) is itself tokenized (see
    :func:`_pattern_tokens`) into the exact, contiguous token sequence it
    must match. Matching walks the token stream produced by :mod:`tokenize`
    on *source*, so a match can only start and end on real code tokens --
    never inside a ``STRING`` or ``COMMENT`` token, and never a partial
    identifier (``_db_path`` tokenizes as one ``NAME``, so it can never be
    mistaken for ``_db`` plus leftover text). Patterns are tried
    longest-first at each position so two patterns sharing a prefix do not
    shadow each other.
    """
    toks = list(tokenize.generate_tokens(io.StringIO(source).readline))
    line_starts = [0]
    for line in source.splitlines(keepends=True):
        line_starts.append(line_starts[-1] + len(line))

    def offset(row: int, col: int) -> int:
        return line_starts[row - 1] + col

    parsed = [(_pattern_tokens(old), new) for old, new in patterns]
    # Longest pattern (by token count) first, so a prefix pattern never wins
    # over a more specific one starting at the same token.
    parsed.sort(key=lambda item: -len(item[0]))

    code_toks = [t for t in toks if t.type not in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE)]
    replacements: list[tuple[int, int, str]] = []
    i = 0
    while i < len(code_toks):
        matched = False
        for expected, new in parsed:
            n = len(expected)
            if i + n > len(code_toks):
                continue
            window = code_toks[i : i + n]
            if all(
                tok.type == exp_type and tok.string == exp_str
                for tok, (exp_type, exp_str) in zip(window, expected, strict=True)
            ):
                start = offset(*window[0].start)
                end = offset(*window[-1].end)
                replacements.append((start, end, new))
                i += n
                matched = True
                break
        if not matched:
            i += 1

    new_source = source
    for start, end, new in sorted(replacements, reverse=True):
        new_source = new_source[:start] + new + new_source[end:]
    return new_source


def _class_node(tree: ast.Module, class_name: str) -> ast.ClassDef:
    """Return the top-level ``ClassDef`` named *class_name* in *tree*."""
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return node
    msg = f"class {class_name!r} not found"
    raise LookupError(msg)


def _member_start(node: FunctionNode) -> int:
    """Return *node*'s own first line: its decorator's, if it has one, else its ``def``'s."""
    return node.decorator_list[0].lineno if node.decorator_list else node.lineno


@dataclass(frozen=True)
class Run:
    """A maximal run of consecutively requested methods, as one line range.

    ``start``/``content_end`` bound the text to extract (1-indexed,
    inclusive, no leading blank line -- see ``_delete_runs`` for how a
    deletion additionally swallows that leading blank).
    """

    start: int
    content_end: int
    first_cli_index: int


def _group_into_runs(members: list[FunctionNode], names: list[str]) -> list[Run]:
    """Group the requested method names into maximal contiguous runs.

    ``members`` is every direct method of the source class, in declaration
    order -- the full list, not just the requested ones, because two
    requested methods are only in the same run when no *unrequested*
    (staying) member sits between them in ``members``.

    A run's ``content_end`` is the **last requested method's own**
    ``end_lineno`` -- deliberately not extended forward to probe for a
    trailing comment past it. A comment between two methods *inside* the
    same run is already carried along for free (the run is one contiguous
    line slice, from its first method's start straight through its last
    method's ``end_lineno`` -- see step 2 of the module docstring), but a
    comment sitting between the *last* moved method and the *next, staying*
    one is exactly as likely to be a header for what follows (seen in
    practice: a ``# ---`` section banner introducing the next, unrelated
    group of methods) as a trailing remark on what was just moved -- and
    this tool has no way to tell those apart. Stopping at ``end_lineno``
    always leaves such a comment with the surviving code, which is the
    direction a human reviewing the diff finds easiest to fix if it guessed
    wrong: move the comment down by hand, rather than notice an extra
    paragraph that quietly migrated to the wrong file.
    """
    by_name = {m.name: i for i, m in enumerate(members)}
    cli_index_by_name = {name: i for i, name in enumerate(names)}
    requested_indices = sorted({by_name[name] for name in names})

    index_runs: list[list[int]] = []
    for index in requested_indices:
        if index_runs and index == index_runs[-1][-1] + 1:
            index_runs[-1].append(index)
        else:
            index_runs.append([index])

    runs: list[Run] = []
    for index_run in index_runs:
        first_member = members[index_run[0]]
        last_member = members[index_run[-1]]
        start = _member_start(first_member)
        if last_member.end_lineno is None:
            msg = f"{last_member.name} has no end_lineno (should be unreachable for parsed source)"
            raise ValueError(msg)
        content_end = last_member.end_lineno

        first_cli_index = min(cli_index_by_name[members[i].name] for i in index_run)
        runs.append(Run(start=start, content_end=content_end, first_cli_index=first_cli_index))

    return runs


def _extract(
    source_path: Path, class_name: str, names: list[str]
) -> tuple[list[str], list[Run], list[str]]:
    """Return (*source lines*, *the runs found*, *each run's raw extracted text*)."""
    lines = source_path.read_text(encoding="utf-8").splitlines(keepends=True)
    tree = ast.parse("".join(lines))
    cls = _class_node(tree, class_name)
    members = [
        item for item in cls.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    by_name = {item.name: item for item in members}
    missing = [n for n in names if n not in by_name]
    if missing:
        msg = f"method(s) not found on {class_name}: {missing}"
        raise LookupError(msg)

    runs = _group_into_runs(members, names)
    runs.sort(key=lambda r: r.first_cli_index)
    run_texts = ["".join(lines[run.start - 1 : run.content_end]) for run in runs]
    return lines, runs, run_texts


def _delete_runs(lines: list[str], runs: list[Run]) -> list[str]:
    """Delete every run's content from *lines*, each with its own leading blank line.

    Deleting ``[start, content_end]`` alone would leave the blank line that
    used to separate this run from the *previous* surviving member sitting
    right next to the blank line that already separates the *next*
    surviving member -- two blanks where the file's convention keeps one.
    Consuming the run's own leading blank line (when there is one) during
    deletion, while never including it in the extracted text in the first
    place (``_group_into_runs`` already excludes it), is what keeps that
    convention intact with no separate clean-up pass.
    """
    delete_ranges: list[tuple[int, int]] = []
    for run in runs:
        delete_start = run.start
        if delete_start > 1 and lines[delete_start - 2].strip() == "":
            delete_start -= 1
        delete_ranges.append((delete_start, run.content_end))

    result = lines
    for start, end in sorted(delete_ranges, reverse=True):
        result = result[: start - 1] + result[end:]
    return result


def _insert_into_class(target_text: str, class_name: str, run_texts: list[str]) -> str:
    r"""Append every run's (already rewritten) text to the end of *class_name*'s body.

    Each run's text already ends with its own last line's trailing newline
    (extracted straight from the source, never stripped), so joining runs
    with one extra ``"\n"`` between them -- and prefixing the whole block
    with one more -- inserts exactly the single blank line this project's
    own formatting convention keeps between methods, both between
    consecutive runs and between the target class's last existing member and
    the first inserted one.
    """
    tree = ast.parse(target_text)
    cls = _class_node(tree, class_name)
    members = [
        item for item in cls.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    if not members:
        msg = f"{class_name} has no existing method to anchor the insertion after"
        raise LookupError(msg)
    last = members[-1]
    if last.end_lineno is None:
        msg = f"{last.name} has no end_lineno (should be unreachable for parsed source)"
        raise ValueError(msg)
    lines = target_text.splitlines(keepends=True)
    insertion_point = last.end_lineno  # insert right after the last method's last line
    block = "\n" + "\n".join(run_texts)
    new_lines = [*lines[:insertion_point], block, *lines[insertion_point:]]
    return "".join(new_lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--source-class", required=True)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--target-class", required=True)
    parser.add_argument("--method", action="append", required=True, dest="methods")
    parser.add_argument("--rewrite", action="append", default=[], dest="rewrites")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would change without writing either file.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    method_specs = [MethodSpec.parse(m) for m in args.methods]
    rewrites = [Rewrite.parse(r) for r in args.rewrites]

    old_names = [m.old_name for m in method_specs]
    lines, runs, run_texts = _extract(args.source, args.source_class, old_names)

    # Rewrite declared attribute patterns, then every rename, across every
    # run's text at once -- not just the renamed method's own run -- so a
    # sibling in a *different* run that still calls ``self.OLD(...)`` (for
    # example a registry entry built once, ahead of every step it dispatches
    # to) is updated too.
    rename_patterns = [
        (f"self.{spec.old_name}", f"self.{spec.new_name}")
        for spec in method_specs
        if spec.old_name != spec.new_name
    ]
    def_patterns = [
        (f"def {spec.old_name}", f"def {spec.new_name}")
        for spec in method_specs
        if spec.old_name != spec.new_name
    ]
    attribute_patterns = [(r.old, r.new) for r in rewrites]

    rewritten_run_texts = []
    for run_text in run_texts:
        rewritten = _token_replace(run_text, attribute_patterns)
        rewritten = _token_replace(rewritten, rename_patterns)
        rewritten = _token_replace(rewritten, def_patterns)
        rewritten_run_texts.append(rewritten)

    new_target_text = _insert_into_class(
        args.target.read_text(encoding="utf-8"), args.target_class, rewritten_run_texts
    )
    new_source_lines = _delete_runs(lines, runs)
    new_source_text = "".join(new_source_lines)

    if args.dry_run:
        print(
            f"Would move {len(method_specs)} method(s) from {args.source_class} "
            f"to {args.target_class}:"
        )
        for spec in method_specs:
            arrow = f" (renamed to {spec.new_name})" if spec.new_name != spec.old_name else ""
            print(f"  {spec.old_name}{arrow}")
        return 0

    args.target.write_text(new_target_text, encoding="utf-8")
    args.source.write_text(new_source_text, encoding="utf-8")
    print(f"Moved {len(method_specs)} method(s): {args.source} -> {args.target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
