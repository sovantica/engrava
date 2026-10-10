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
   behind between them. Each run keeps its members' own `ast` nodes, in
   declaration order, rather than collapsing immediately to a single line
   range -- a run with a ``--stub`` member in the middle needs to treat that
   member differently from its neighbours (see below), which a single
   contiguous slice could not express.
3. Never uses ``ast.unparse``, which would normalise whitespace and quote
   style and, since comments are not part of the AST at all, drop every
   ``# noqa`` and inline comment outright. A non-stubbed member's own text is
   always a raw line slice; the exact text **between** two consecutive
   members of the same run is carried along the same way, as a raw slice of
   whatever sits between them (blank lines, or an inline comment) -- so a run
   with no ``--stub`` member reproduces the pre-existing whole-run slice
   byte-for-byte, and a run that does have one differs only where the stub
   split requires it.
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
   *within* a run keep their original relative order -- the member-by-member
   extraction in step 2 does not allow reordering them independently, which
   is deliberate: reordering untouched code is not a mechanical move.
7. Deletes every **non-stub** run from ``--source`` entirely, together with
   its own leading blank line (if the line right before it is blank), so the
   surviving members on either side of a deleted run end up separated by
   exactly the one blank line convention this project's own formatting
   already uses, with no manual clean-up pass needed. A run that holds a
   ``--stub`` member is not deleted outright -- see below.

**Stub mode** (``--stub NAME``, repeatable; each such name must also be given
as ``--method``, since a stub is extracted like any other named method before
this mode changes how its two halves are placed) covers the one public-method
shape this tool previously left to a manual edit: a method whose *signature
and docstring* must stay on the source class (unchanged, so callers and
documentation never move), while its *body* moves to the target like any
other extracted method, with the source left holding a one-line delegating
call instead:

* **In the source**, a stubbed method's own decorators, ``def`` line and
  original docstring are kept as raw text, completely unchanged (so a
  multi-line signature, an inline comment on the ``def`` line, or a ``# noqa``
  code there all survive exactly as written). A generated delegating call
  follows, at the docstring's own indentation: ``return await
  self.<--delegate-attr>.<name>(...)`` for an ``async def``, or ``return
  self.<--delegate-attr>.<name>(...)`` otherwise. Every parameter but ``self``
  is forwarded by keyword, in signature order (positional-or-keyword
  parameters, then keyword-only ones), one per line with a trailing comma --
  already in ``ruff format``'s own shape for a multi-line call, so the
  generated text needs no reformatting pass to satisfy ``ruff format
  --check``. A method with no parameters but ``self`` gets a bare ``(...)`` on
  one line; a method with ``*args`` or ``**kwargs``, which cannot be
  forwarded by a fixed keyword list, or with no docstring at all (there would
  be nothing to replace it with in the target), is refused with a
  ``ValueError`` naming the method and the reason.
* **In the target**, the same decorators and ``def`` line move across
  unchanged, but the *original* docstring is replaced by one generated
  one-line docstring reading "Body of :meth:`<source class>.<name>`; see its
  docstring." (wrapped in triple double quotes, like any other docstring).
  Everything after the docstring -- the method's real body -- moves exactly
  like a non-stubbed method's body would: a raw slice, with the declared
  rewrites and renames applied.
* **When a stubbed method sits inside a run** together with non-stubbed
  members, the run is not deleted or kept as one piece: every non-stubbed
  member in it is still extracted and deleted exactly as before, while every
  stubbed member keeps its reduced source form (decorators, ``def``, original
  docstring, generated call) in the run's original line span. The text between
  two members of the same run (raw, unrewritten) is reused on both sides
  exactly as the surrounding members are, which is what keeps a run with no
  stub in it byte-identical to the tool's pre-stub-mode behaviour.

This is deliberately narrower than a general refactoring tool: it moves named
methods whole (or, in stub mode, splits a public one into an unchanged
signature-plus-docstring and a moved body), with simple dotted-attribute
rewrites, into an already-scaffolded target class. It does not split a method
in any other way and does not reshape a signature.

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

With stub mode, for a public method whose signature and docstring stay on the
facade::

    python scripts/extract_methods.py \
        --source src/engrava/infrastructure/sqlite/engrava_core.py \
        --source-class SqliteEngravaCore \
        --target src/engrava/infrastructure/sqlite/core/retrieval.py \
        --target-class RetrievalEngine \
        --method recall --stub recall \
        --method search_hybrid --stub search_hybrid \
        --delegate-attr _retrieval \
        --rewrite "self._db=>self._core._db"

Verify the result with ``scripts/check_moved_functions_unchanged.py``, which
compares each moved function's AST against its pre-move form modulo the same
rewrite map -- this script does the move, that one proves it. Its slice mode
proves a stub's moved body (the statements after the docstring) is unchanged,
modulo the rewrite map; it compares body slices, not a call against a
signature, so it does not by itself prove a stub's forwarded call matches
that signature. That is what this tool's own unit tests cover (parsing the
generated call's keywords against the source method's parameters), and what
a per-move delegation test such as ``tests/core_split/test_retrieval_delegation.py``
re-proves against the real, moved code afterward.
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


def _member_end(node: FunctionNode) -> int:
    """Return *node*'s own last line, failing loudly if ``ast`` could not supply one."""
    if node.end_lineno is None:
        msg = f"{node.name} has no end_lineno (should be unreachable for parsed source)"
        raise ValueError(msg)
    return node.end_lineno


def _docstring_stmt(node: FunctionNode) -> ast.Expr | None:
    """Return *node*'s own docstring statement, or ``None`` if it has none.

    A docstring is the first body statement when it is a bare string-literal
    expression -- the same shape :func:`ast.get_docstring` recognises, kept
    here as the statement node itself (not just the string) so its own line
    span can be read directly.
    """
    if (
        node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
        and isinstance(node.body[0].value.value, str)
    ):
        return node.body[0]
    return None


def _stub_param_names(node: FunctionNode) -> list[str]:
    """Return every parameter name but ``self``, in call order.

    Positional-or-keyword parameters first, then keyword-only ones -- the two
    kinds a forwarding call can always pass by keyword. Refuses (raises
    ``ValueError``) a method declaring ``*args`` or ``**kwargs``, since
    neither can be forwarded through a fixed, named keyword list.
    """
    args = node.args
    if args.vararg is not None or args.kwarg is not None:
        msg = f"{node.name} takes *args or **kwargs; a stub cannot forward them by keyword"
        raise ValueError(msg)
    positional = [a.arg for a in (*args.posonlyargs, *args.args)]
    if positional and positional[0] == "self":
        positional = positional[1:]
    return [*positional, *(a.arg for a in args.kwonlyargs)]


def _stub_delegate_call(node: FunctionNode, delegate_attr: str, body_indent: str) -> str:
    """Return the generated ``return [await] self.<delegate_attr>.<name>(...)`` text.

    Every parameter but ``self`` is forwarded by keyword, in signature order,
    one per line with a trailing comma -- already in ``ruff format``'s own
    shape for a multi-line call (a "magic trailing comma" keeps it multi-line
    regardless of whether it would fit on one), so the caller never needs a
    separate reformatting pass. A method with no parameters but ``self``
    gets a bare, one-line ``(...)``, since there is nothing to list.
    """
    params = _stub_param_names(node)
    awaited = "await " if isinstance(node, ast.AsyncFunctionDef) else ""
    head = f"{body_indent}return {awaited}self.{delegate_attr}.{node.name}("
    if not params:
        return f"{head})\n"
    arg_indent = body_indent + "    "
    arg_lines = "\n".join(f"{arg_indent}{name}={name}," for name in params)
    return f"{head}\n{arg_lines}\n{body_indent})\n"


def _stub_pieces(
    lines: list[str],
    member: FunctionNode,
    source_class: str,
    delegate_attr: str,
) -> tuple[str, str]:
    """Return ``(text kept in the source, text inserted in the target)`` for one stub.

    The source keeps the member's own decorators, ``def`` line(s) and
    original docstring as raw text, unchanged, then appends a generated
    delegating call. The target gets the same decorators and ``def`` line(s),
    a generated one-line docstring in place of the original, then the
    member's real body (everything after the docstring), as a raw slice the
    caller still has to run through the declared rewrites -- exactly like a
    non-stubbed method's body.
    """
    docstring = _docstring_stmt(member)
    if docstring is None:
        msg = f"{member.name} has no docstring; --stub requires one to replace in the target"
        raise ValueError(msg)

    start = _member_start(member)
    end = _member_end(member)
    header_text = "".join(lines[start - 1 : docstring.lineno - 1])
    docstring_text = "".join(lines[docstring.lineno - 1 : docstring.end_lineno])
    tail_text = "".join(lines[docstring.end_lineno : end])
    body_indent = " " * docstring.col_offset

    delegate_call = _stub_delegate_call(member, delegate_attr, body_indent)
    source_text = header_text + docstring_text + delegate_call

    generated_docstring = (
        f'{body_indent}"""Body of :meth:`{source_class}.{member.name}`; see its docstring."""\n'
    )
    target_text = header_text + generated_docstring + tail_text

    return source_text, target_text


@dataclass(frozen=True)
class Run:
    """A maximal run of consecutively requested methods, as their own AST nodes.

    Kept as the member nodes themselves (not collapsed to a line range) so a
    ``--stub`` member in the middle of a run can be treated differently from
    its non-stubbed neighbours; ``start``/``content_end`` are still available
    as properties for the (common) case where none of a run's members are
    stubbed.
    """

    members: tuple[FunctionNode, ...]
    first_cli_index: int

    @property
    def start(self) -> int:
        """Return this run's own first line (its first member's own start)."""
        return _member_start(self.members[0])

    @property
    def content_end(self) -> int:
        """Return this run's own last line (its last member's own ``end_lineno``)."""
        return _member_end(self.members[-1])


def _group_into_runs(members: list[FunctionNode], names: list[str]) -> list[Run]:
    """Group the requested method names into maximal contiguous runs.

    ``members`` is every direct method of the source class, in declaration
    order -- the full list, not just the requested ones, because two
    requested methods are only in the same run when no *unrequested*
    (staying) member sits between them in ``members``.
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
        run_members = tuple(members[i] for i in index_run)
        first_cli_index = min(cli_index_by_name[members[i].name] for i in index_run)
        runs.append(Run(members=run_members, first_cli_index=first_cli_index))

    return runs


def _extract(source_path: Path, class_name: str, names: list[str]) -> tuple[list[str], list[Run]]:
    """Return (*source lines*, *the runs found*), without yet rewriting anything."""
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
    return lines, runs


def _run_target_text(
    lines: list[str],
    run: Run,
    stub_names: frozenset[str],
    source_class: str,
    delegate_attr: str,
) -> str:
    """Return the text this run contributes to the target class.

    Built member by member rather than as one contiguous slice, so a stubbed
    member can contribute its *target* piece (generated docstring plus real
    body) instead of its raw text. The text strictly between two consecutive
    members (blank lines, or an inline comment) is reused unchanged either
    way -- which is what makes a run with no stub in it reduce to exactly the
    old contiguous-slice behaviour: the per-member pieces plus the unchanged
    gaps between them reconstruct the same bytes a single slice would.
    """
    pieces: list[str] = []
    members = run.members
    for index, member in enumerate(members):
        if member.name in stub_names:
            _, target_piece = _stub_pieces(lines, member, source_class, delegate_attr)
        else:
            start = _member_start(member)
            target_piece = "".join(lines[start - 1 : _member_end(member)])
        pieces.append(target_piece)
        if index < len(members) - 1:
            gap_start = _member_end(member)
            gap_end = _member_start(members[index + 1]) - 1
            pieces.append("".join(lines[gap_start:gap_end]))
    return "".join(pieces)


def _source_replacement_for_run(
    lines: list[str],
    run: Run,
    stub_names: frozenset[str],
    source_class: str,
    delegate_attr: str,
) -> list[str] | None:
    """Return the lines that replace this run's span in the source, or ``None`` to delete it.

    ``None`` means the whole run disappears (no member of it is a stub): the
    caller deletes its span outright, consuming its own leading blank line,
    exactly as before stub mode existed. Otherwise, every non-stubbed member
    contributes nothing (fully removed) and every stubbed member contributes
    its reduced source form, joined by a single blank line -- the same
    one-blank-line convention the rest of this tool already keeps wherever
    moved content disappears.
    """
    stub_members = [m for m in run.members if m.name in stub_names]
    if not stub_members:
        return None
    pieces = [
        _stub_pieces(lines, member, source_class, delegate_attr)[0] for member in stub_members
    ]
    return "\n".join(pieces).splitlines(keepends=True)


def _apply_runs_to_source(
    lines: list[str],
    runs: list[Run],
    stub_names: frozenset[str],
    source_class: str,
    delegate_attr: str,
) -> list[str]:
    """Return *lines* with every run either deleted or replaced by its stub remainder.

    A run with no stubbed member is deleted outright, together with its own
    leading blank line (when the line right before it is blank) -- unchanged
    from this tool's pre-stub-mode behaviour, so the surviving members on
    either side of it end up separated by exactly the one blank line
    convention this project's formatting already uses. A run with at least
    one stubbed member is *replaced* in place by its reduced remainder
    instead: no leading blank line is consumed, since the replacement text
    itself starts exactly where the run used to.
    """
    replacements: list[tuple[int, int, list[str]]] = []
    for run in runs:
        replacement = _source_replacement_for_run(
            lines, run, stub_names, source_class, delegate_attr
        )
        if replacement is None:
            delete_start = run.start
            if delete_start > 1 and lines[delete_start - 2].strip() == "":
                delete_start -= 1
            replacements.append((delete_start, run.content_end, []))
        else:
            replacements.append((run.start, run.content_end, replacement))

    result = lines
    for start, end, new_lines in sorted(replacements, key=lambda r: r[0], reverse=True):
        result = result[: start - 1] + new_lines + result[end:]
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
        "--stub",
        action="append",
        default=[],
        dest="stubs",
        metavar="NAME",
        help=(
            "A method (also given as --method) whose signature and docstring stay on "
            "--source-class; only its body moves. Repeatable. Requires --delegate-attr."
        ),
    )
    parser.add_argument(
        "--delegate-attr",
        default=None,
        metavar="ATTR",
        help="The source-class attribute a --stub's generated call forwards through.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would change without writing either file.",
    )
    args = parser.parse_args(argv)
    old_names = [MethodSpec.parse(m).old_name for m in args.methods]
    unknown_stubs = [s for s in args.stubs if s not in old_names]
    if unknown_stubs:
        parser.error(f"--stub name(s) not also given as --method: {unknown_stubs}")
    if args.stubs and not args.delegate_attr:
        parser.error("--delegate-attr is required when --stub is used")
    return args


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    method_specs = [MethodSpec.parse(m) for m in args.methods]
    rewrites = [Rewrite.parse(r) for r in args.rewrites]
    stub_names = frozenset(args.stubs)

    old_names = [m.old_name for m in method_specs]
    lines, runs = _extract(args.source, args.source_class, old_names)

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
    for run in runs:
        run_text = _run_target_text(
            lines, run, stub_names, args.source_class, args.delegate_attr or ""
        )
        rewritten = _token_replace(run_text, attribute_patterns)
        rewritten = _token_replace(rewritten, rename_patterns)
        rewritten = _token_replace(rewritten, def_patterns)
        rewritten_run_texts.append(rewritten)

    new_target_text = _insert_into_class(
        args.target.read_text(encoding="utf-8"), args.target_class, rewritten_run_texts
    )
    new_source_lines = _apply_runs_to_source(
        lines, runs, stub_names, args.source_class, args.delegate_attr or ""
    )
    new_source_text = "".join(new_source_lines)

    if args.dry_run:
        print(
            f"Would move {len(method_specs)} method(s) from {args.source_class} "
            f"to {args.target_class}:"
        )
        members_by_name = {member.name: member for run in runs for member in run.members}
        for spec in method_specs:
            arrow = f" (renamed to {spec.new_name})" if spec.new_name != spec.old_name else ""
            stub_note = " [stub left behind]" if spec.old_name in stub_names else ""
            print(f"  {spec.old_name}{arrow}{stub_note}")
            if spec.old_name in stub_names:
                source_text, _ = _stub_pieces(
                    lines,
                    members_by_name[spec.old_name],
                    args.source_class,
                    args.delegate_attr or "",
                )
                print("    Stub left in the source:")
                for line in source_text.splitlines():
                    print(f"    | {line}")
        return 0

    args.target.write_text(new_target_text, encoding="utf-8")
    args.source.write_text(new_source_text, encoding="utf-8")
    print(f"Moved {len(method_specs)} method(s): {args.source} -> {args.target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
