"""FTS5 query classification and sanitisation -- pure functions with no store state.

Classifies a raw query as expert FTS5 syntax or bare natural language: an
expert query is normalized token-by-token and passed through for FTS5
itself to accept or reject, while a bare query's tokens are sanitized into
safe, OR-joined terms (a hyphenated or underscored word is followed by its
parts, so it also matches text written apart). An expert query can still
make FTS5 raise on the resulting ``MATCH`` (``"forum"?``, a phrase followed
by a character FTS5 does not accept there, is one) -- the caller retries
that failure through the bare path instead of treating this module's output
as guaranteed valid.
"""

from __future__ import annotations

import re
import string
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Sequence

#: A token is treated as an FTS5 column filter only when it targets a real
#: indexed column. ``thought_fts`` indexes exactly ``essence`` and ``content``
#: (see :meth:`SqliteEngravaCore.ensure_schema`); any other ``word:rest`` token
#: (URLs like ``http://...``, timestamps like ``12:30``) would make FTS5 read a
#: non-existent column and raise, so it is sanitized as a bare token instead.
_FTS_FIELD_FILTER_RE = re.compile(r"^(?:essence|content):.+", re.IGNORECASE)
_FTS_UNSAFE_CHAR_RE = re.compile(r"[^\w\-*]")
#: The characters the index tokenizer keeps inside a token (``tokenchars '-_'``).
#: A bare fragment holding one is also searched by the parts between them.
_FTS_PART_SEPARATOR_RE = re.compile(r"[-_]+")
#: Folds ASCII capitals only; see :func:`_fts_term_identity`.
_ASCII_LOWERCASE_TABLE = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)
#: Standalone uppercase boolean operators that switch a query into expert mode.
#: Lowercase ``and``/``or``/``not`` are ordinary words, not operators.
_FTS_BOOLEAN_OPERATORS = frozenset({"AND", "OR", "NOT"})
#: A balanced phrase: ``"`` and characters with any inner quote doubled, then ``"``. A
#: NUL (SQLite rejects it inside a ``MATCH`` string) and a surrogate code point (it
#: cannot be bound) keep a query off the repairs below.
_FTS_PHRASE = r'"(?:[^"\x00\ud800-\udfff]|"")*"'
#: Whitespace FTS5 itself accepts between tokens; form feed and vertical tab are not.
_FTS_SPACE = " \t\n\r"
#: A balanced phrase, an uppercase operator touching its opening parenthesis, one ASCII
#: bareword, and the closing parenthesis: the whole query (see :func:`_repair_expert_query`).
_FTS_PHRASE_OPERATOR_GROUP_RE = re.compile(
    rf"(?P<phrase>{_FTS_PHRASE})[ \t\n\r]+(?P<operator>AND|OR|NOT)\((?P<word>[A-Za-z0-9_]+)\)"
)
#: A balanced phrase and a detached ``*``: the whole query.
_FTS_PHRASE_DETACHED_STAR_RE = re.compile(rf"(?P<phrase>{_FTS_PHRASE})[ \t\n\r]+\*")


def _query_is_expert_syntax(query: str) -> bool:
    """Return ``True`` when a query should be parsed as expert FTS5 syntax.

    A query is expert syntax when it holds a *deliberate* FTS5 construct:

    * a **balanced** double-quoted phrase (an even number of ``"``) that wraps
      at least one token,
    * a standalone uppercase boolean operator (``AND``/``OR``/``NOT``), or
    * a whitelisted column filter (``essence:``/``content:``).

    An **odd/unbalanced** number of ``"`` is always bare: it can never form a
    deliberate phrase and would only yield an invalid MATCH. Incidental
    scare-quotes in a natural-language sentence (``he said "run"`` embedded in
    prose, an unterminated ``"quote``) therefore take the bare, sanitizing path
    rather than being misread as expert phrase syntax.

    Expert queries are normalized token by token and joined with spaces, and
    FTS5 evaluates the normalized expression with its own operators, phrases,
    column filters and implicit AND.

    Bare natural-language queries (none of the above) are instead OR-joined so
    function words cannot block a match; BM25's IDF weighting handles
    uninformative tokens at ranking time, within each of the two groups that added
    parts make (see :func:`_bare_fts_expressions`).

    Args:
        query: The raw user-facing query string.

    Returns:
        ``True`` for expert syntax, ``False`` for a bare natural-language query.

    """
    if query.count('"') % 2 == 1:
        # An unbalanced quote is never a deliberate phrase; take the bare path
        # so it is sanitized rather than passed through as broken expert syntax.
        return False
    if _has_balanced_quoted_phrase(query):
        return True
    for token in query.split():
        if token in _FTS_BOOLEAN_OPERATORS:
            return True
        if _FTS_FIELD_FILTER_RE.match(token.lstrip("(")):
            return True
    return False


def _has_balanced_quoted_phrase(query: str) -> bool:
    """Return ``True`` when ``query`` holds a balanced quoted phrase with content.

    A balanced quoted phrase is an even, non-zero number of ``"`` where at least
    one quoted span holds a non-whitespace token (so ``""`` or ``" "`` alone
    does not qualify). Splitting on ``"`` places quoted spans at the odd indices
    of the resulting list; the caller guarantees an even quote count, so those
    indices are exactly the inside-quote spans.

    Args:
        query: The raw user-facing query string (assumed to have an even ``"``
            count when a positive result is meaningful).

    Returns:
        ``True`` when at least one quoted span wraps a non-whitespace token.

    """
    # ``len(parts) - 1`` == quote count; an even quote count leaves the
    # inside-quote spans at the odd indices of the split. With no quotes the
    # range is empty and ``any`` is ``False``.
    parts = query.split('"')
    return any(parts[index].strip() for index in range(1, len(parts), 2))


def _normalize_fts_query(query: str) -> str:
    """Normalize a user-facing FTS query to SQLite FTS5-compatible syntax.

    Two query classes are handled:

    * **Expert syntax** (contains a quoted phrase or a standalone uppercase
      ``AND``/``OR``/``NOT``): each token is normalized in place and the tokens
      are joined with spaces, and FTS5 reads the result as its own syntax
      (phrase matching, implicit AND, boolean operators). Hyphenated
      identifiers such as ``REQ-FUNC*`` are still rewritten to the accepted form
      ``"REQ-FUNC"*``.

    * **Bare natural-language query** (no quotes, no uppercase operators): each
      token expands to zero or more sanitized terms and the terms are joined
      with ``OR``. This lets a question match any document sharing a content
      word, instead of requiring every function word ("what", "was", "my") to
      appear. BM25 IDF weighting generally gives uninformative tokens less
      weight, so no stopword list is needed; the index does no stemming. A
      fragment holding ``-`` or ``_`` (``metrics-router``) also contributes the
      parts between them as extra terms (``metrics``, ``router``), so a query
      for the joined word finds text that wrote the words apart. The search
      ranks the thoughts the query's own terms match before those found only
      through the parts (see :func:`_bare_fts_expressions`), so the IDF point
      holds within each group: a thought matching only an uninformative own
      term (``the`` in ``the a-b``) still ranks above one matching only parts.

    Unsafe characters (apostrophes, slashes, colons, ...) act as token
    boundaries rather than being deleted, so contractions and clitics like
    ``sister's`` or ``l'école`` split into matchable terms (``sister OR s``)
    instead of becoming an unindexed merged token.

    Args:
        query: The raw user-facing query string.

    Returns:
        An FTS5 MATCH expression. May be empty when no usable term remains.

    """
    if not _query_is_expert_syntax(query):
        return _bare_fts_expressions(query)[0]
    repaired = _repair_expert_query(query)
    if repaired is not None:
        return repaired
    terms: list[str] = []
    for token in query.split():
        terms.extend(_normalize_fts_token(token, expert=True))
    return " ".join(terms)


def _repair_expert_query(query: str) -> str | None:
    """Return the expression for the two whole-query shapes token-wise normalization breaks.

    FTS5 accepts both shapes, and normalizing them token by token changes their
    meaning: ``"well-architected" AND(x)`` becomes ``"well-architected" AND x)``,
    which FTS5 rejects (the search then runs the bare retry and loses the boolean),
    and ``"alpha" *`` loses its star, so the prefix query becomes an exact one. Each
    rule matches the *entire* query, after its leading and trailing space, tab, line
    feed and carriage return are stripped, so a query holding anything else keeps the
    token-wise result.

    * A balanced phrase, an uppercase ``AND``/``OR``/``NOT`` touching an opening
      parenthesis, one ASCII bareword (not itself an operator) and a closing
      parenthesis: the operator is separated from the parenthesis.
    * A balanced phrase and a detached ``*``: the star is attached to the phrase.

    Args:
        query: A raw query already classified as expert syntax.

    Returns:
        The repaired expression, or ``None`` when the query is neither shape.

    """
    stripped = query.strip(_FTS_SPACE)
    grouped = _FTS_PHRASE_OPERATOR_GROUP_RE.fullmatch(stripped)
    if grouped is not None and grouped["word"] not in _FTS_BOOLEAN_OPERATORS:
        return f"{grouped['phrase']} {grouped['operator']} ({grouped['word']})"
    starred = _FTS_PHRASE_DETACHED_STAR_RE.fullmatch(stripped)
    if starred is not None:
        return f"{starred['phrase']}*"
    return None


def _fts_exact_expression(query: str) -> str | None:
    """Return the exact expression the first ``MATCH`` of ``query`` is grouped by.

    :meth:`SqliteEngravaCore.search_fts` runs :func:`_normalize_fts_query`'s
    expression. When the query is bare and that expression gained parts, the thoughts
    matching any of the query's own terms (see :func:`_bare_fts_expressions`) rank
    ahead of those matching only the added parts.

    Args:
        query: The raw user-facing query string.

    Returns:
        The exact expression, or ``None`` for an expert query and for a bare query
        that adds no part.

    """
    if _query_is_expert_syntax(query):
        return None
    return _bare_fts_expressions(query)[1]


def _fts_parts_expression(query: str) -> str | None:
    """Return the parts expression the exact group's rows are weighed by.

    Along with :func:`_fts_exact_expression`: when the query is bare and its
    expression gained parts, this is the added parts alone, OR-joined as the
    expanded expression holds them.

    Args:
        query: The raw user-facing query string.

    Returns:
        The parts expression, or ``None`` for an expert query and for a bare query
        that adds no part.

    """
    if _query_is_expert_syntax(query):
        return None
    return _bare_fts_expressions_with_parts(query)[2]


def _normalize_fts_query_bare(query: str) -> str:
    """Normalize ``query`` through the bare (sanitizing) path unconditionally.

    Every token is sanitized into safe FTS5 fragments -- unsafe characters are
    dropped and wildcards are reduced to valid prefix markers
    (:func:`_collapse_fts_wildcards`) -- and the fragments are OR-joined, a
    fragment holding ``-`` or ``_`` being followed by its parts exactly as in a
    bare query. It yields an FTS5 MATCH expression, or the empty string when no
    indexable term remains. This is the
    execution-time fallback :meth:`SqliteEngravaCore.search_fts` retries with
    when the primary — possibly expert — normalization produced an expression
    that FTS5 rejected, so a stray hazardous character in an expert-looking
    query degrades to a bare match instead of silently returning nothing.

    Args:
        query: The raw user-facing query string.

    Returns:
        An FTS5 MATCH expression built from sanitized terms, or the empty
        string when the query holds no indexable term.

    """
    return _bare_fts_expressions(query)[0]


def _strip_fts_boundary_punctuation(raw: str) -> str:
    """Strip unsupported leading and trailing punctuation from a bare token.

    Args:
        raw: A single unquoted token.

    Returns:
        The token with leading/trailing characters that FTS5 cannot start or
        end a bare term with removed.

    """
    while raw and not (raw[0].isalnum() or raw[0] in {"_", '"'}):
        raw = raw[1:]

    while raw and not (raw[-1].isalnum() or raw[-1] in {"_", "*"}):
        raw = raw[:-1]

    return raw


def _collapse_fts_wildcards(fragment: str) -> str:
    """Reduce ``*`` wildcards in a bare fragment to FTS5-valid positions.

    FTS5 accepts ``*`` only as a prefix marker attached to a preceding term
    character (``foo*``, ``x*y*z``). A leading ``*``, a standalone ``*``, or a
    run of consecutive ``*`` (``foo**``, ``foo***bar``) is a syntax error. This
    keeps a ``*`` only when it directly follows a non-``*`` character and
    collapses each run to a single marker: no leading, standalone or
    consecutive ``*`` is left, and genuine prefix search (``foo*``) is
    preserved.

    Args:
        fragment: A safe fragment containing only word characters, ``-`` and
            ``*`` (as produced by the unsafe-character split).

    Returns:
        The fragment with every ``*`` reduced to a single prefix marker.
        May be the empty string when the fragment was nothing but wildcards.

    """
    collapsed: list[str] = []
    for char in fragment:
        if char == "*":
            # Keep a wildcard only when it attaches to a real term character;
            # this drops leading wildcards and every wildcard after the first in
            # a consecutive run.
            if collapsed and collapsed[-1] != "*":
                collapsed.append(char)
        else:
            collapsed.append(char)
    return "".join(collapsed)


def _sanitize_fts_bare_token(raw: str) -> list[str]:
    """Split an unquoted bare token into safe FTS5 fragments.

    Unsafe characters become fragment boundaries rather than being deleted, so
    a contraction or clitic such as ``sister's`` splits into ``["sister", "s"]``
    (which the ``unicode61`` tokenizer also produced at index time) instead of
    merging into an unindexed ``sisters``. Each fragment's wildcards are then
    reduced to FTS5-valid positions (see :func:`_collapse_fts_wildcards`) so a
    consecutive- or leading-``*`` shape such as ``foo**`` can never reach the
    ``MATCH`` as an invalid term.

    Args:
        raw: A single unquoted token, already paren-stripped.

    Returns:
        A list of non-empty safe fragments, in order. May be empty when the
        token holds no indexable characters.

    """
    stripped = _strip_fts_boundary_punctuation(raw)
    split = _FTS_UNSAFE_CHAR_RE.sub(" ", stripped)
    collapsed = (_collapse_fts_wildcards(fragment) for fragment in split.split())
    return [fragment for fragment in collapsed if fragment]


class _BareFtsTerm(NamedTuple):
    """One bare fragment's term and the extra terms for its parts.

    Attributes:
        term: The fragment formatted as an FTS5 term, as a bare query emits
            it.
        parts: The formatted parts of a fragment holding ``-`` or ``_`` (empty
            for any other fragment), in order, before any de-duplication.

    """

    term: str
    parts: tuple[str, ...]


def _bare_fts_fragment_parts(fragment: str) -> tuple[str, ...]:
    """Return the formatted parts of a bare fragment holding ``-`` or ``_``.

    The index tokenizer keeps ``-`` and ``_`` inside a token, so a query for
    ``metrics-router`` matches only that exact token and misses text written
    ``metrics router``. The fragment is therefore also searched by the parts
    between its ``-``/``_`` runs. A trailing ``*`` prefix marker stays on the
    last part (``metrics-rout*`` gives ``metrics`` and ``rout*``). A split
    creates new boundaries, so every part's wildcards are reduced again
    (:func:`_collapse_fts_wildcards`; ``foo-*bar`` gives ``bar``, not ``*bar``),
    a part left empty is dropped, and each part is formatted as a bare fragment
    (an uppercase ``AND``/``OR``/``NOT`` part is phrase-quoted).

    Args:
        fragment: A safe fragment from :func:`_sanitize_fts_bare_token`.

    Returns:
        The formatted parts, or an empty tuple when the fragment (without a
        trailing ``*``) holds neither ``-`` nor ``_``.

    """
    body = fragment.removesuffix("*")
    if not _FTS_PART_SEPARATOR_RE.search(body):
        return ()
    pieces = _FTS_PART_SEPARATOR_RE.split(body)
    if body != fragment:
        pieces[-1] += "*"
    return tuple(
        _format_fts_bare_fragment(part, in_bare_query=True)
        for part in map(_collapse_fts_wildcards, pieces)
        if part
    )


def _bare_fts_token_terms(token: str) -> list[_BareFtsTerm]:
    """Sanitize one bare token into its fragments' terms and parts.

    Args:
        token: A whitespace-delimited token from the raw query.

    Returns:
        One entry per safe fragment of the token, in order. Empty when the token
        holds no indexable characters.

    """
    raw = token.lstrip("(").rstrip(")")
    return [
        _BareFtsTerm(
            term=_format_fts_bare_fragment(fragment, in_bare_query=True),
            parts=_bare_fts_fragment_parts(fragment),
        )
        for fragment in _sanitize_fts_bare_token(raw)
    ]


def _fts_term_identity(term: str) -> str:
    """Return the key under which two emitted terms count as one term.

    The index uses the ``unicode61`` tokenizer, which folds case, so a part
    that differs from a query term only by ASCII case (``Router`` beside a typed
    ``router``) is the same term to FTS5, and adding it would make BM25 weight
    that term twice. Only ASCII capitals are folded here: a wider fold can
    merge two terms the tokenizer keeps apart, and a merged term is a lost
    match. Leaving a non-ASCII case or diacritic variant distinct (an accented
    capital beside its lowercase) costs a duplicate term at most.

    Args:
        term: A term as emitted into the expression, quotes and ``*`` included.

    Returns:
        The term with ASCII capitals lowered, every other character unchanged.

    """
    return term.translate(_ASCII_LOWERCASE_TABLE)


def _split_bare_fts_terms(entries: Sequence[_BareFtsTerm]) -> tuple[list[str], list[str]]:
    """Flatten bare terms and their parts into the terms of one query.

    Every term is emitted, in order, repeats and case
    included. A part follows its term, but only when the same complete term
    (``a`` and ``a*`` differ; ``a`` and ``A`` do not, see
    :func:`_fts_term_identity`) is not already one of the query's own terms or
    an earlier part, so the parts never repeat anything the query holds.

    Args:
        entries: The terms and parts of every fragment of the query, in order.

    Returns:
        The query's terms, ready to be joined with ``OR``, and, among them, the
        parts that were added, in the same order.

    """
    emitted = {_fts_term_identity(entry.term) for entry in entries}
    terms: list[str] = []
    added: list[str] = []
    for entry in entries:
        terms.append(entry.term)
        for part in entry.parts:
            identity = _fts_term_identity(part)
            if identity not in emitted:
                emitted.add(identity)
                terms.append(part)
                added.append(part)
    return terms, added


def _expand_bare_fts_terms(entries: Sequence[_BareFtsTerm]) -> list[str]:
    """Flatten bare terms and their parts into the terms of one query.

    See :func:`_split_bare_fts_terms` for the rule.

    Args:
        entries: The terms and parts of every fragment of the query, in order.

    Returns:
        The query's terms, ready to be joined with ``OR``.

    """
    return _split_bare_fts_terms(entries)[0]


def _bare_fts_expressions_with_parts(query: str) -> tuple[str, str | None, str | None]:
    """Normalize a whole query through the bare path into its three MATCH expressions.

    The first expression is the one a bare query (or the bare fallback) runs: the
    terms of every token, OR-joined, with the parts of hyphenated and underscored
    fragments added once (see :func:`_split_bare_fts_terms`). The second is the
    *exact expression*: the query's own terms OR-joined in order, repeats, case and
    prefix markers included, without any added part. The third is the *parts
    expression*: the added parts alone, OR-joined in the order and the format the
    first expression holds them. The second and the third are given only when at
    least one part was added, because only then do the expressions match different
    thoughts (``a-b A B`` adds none). :meth:`RetrievalEngine.search_fts` ranks the
    thoughts the exact expression matches ahead of those found only through parts,
    and weighs the parts of the first group from the third expression.

    Args:
        query: The raw user-facing query string.

    Returns:
        The expanded expression (the empty string when no indexable term remains),
        the exact expression and the parts expression; the last two are ``None``
        when no part was added.

    """
    entries = [entry for token in query.split() for entry in _bare_fts_token_terms(token)]
    terms, added = _split_bare_fts_terms(entries)
    expanded = " OR ".join(terms)
    if not added:
        return expanded, None, None
    return expanded, " OR ".join(entry.term for entry in entries), " OR ".join(added)


def _bare_fts_expressions(query: str) -> tuple[str, str | None]:
    """Normalize a whole query through the bare path into its MATCH expressions.

    Args:
        query: The raw user-facing query string.

    Returns:
        The expanded expression (the empty string when no indexable term remains)
        and the exact expression, or ``None`` when no part was added; see
        :func:`_bare_fts_expressions_with_parts`.

    """
    expanded, exact, _ = _bare_fts_expressions_with_parts(query)
    return expanded, exact


def _normalize_fts_token(token: str, *, expert: bool) -> list[str]:
    """Normalize a single token into zero or more FTS5 terms.

    Args:
        token: A whitespace-delimited token from the raw query.
        expert: ``True`` when the surrounding query is expert syntax. In expert
            mode quoted phrases and uppercase operators pass through unchanged;
            in bare mode every token is sanitized into plain OR-terms.

    Returns:
        The FTS5 terms this token contributes. A bare contraction may yield
        several terms (``sister's`` -> ``["sister", "s"]``), and a bare
        hyphenated or underscored word is followed by its parts
        (``metrics-router`` -> ``['"metrics-router"', "metrics", "router"]``);
        an empty or all-punctuation token yields ``[]``. Expert mode adds no
        parts.

    """
    if not token:
        return []
    if not expert:
        return _expand_bare_fts_terms(_bare_fts_token_terms(token))
    if '"' in token or token in _FTS_BOOLEAN_OPERATORS:
        return [token]

    leading = ""
    trailing = ""
    raw = token
    while raw.startswith("("):
        leading += "("
        raw = raw[1:]
    while raw.endswith(")"):
        trailing = ")" + trailing
        raw = raw[:-1]

    if _FTS_FIELD_FILTER_RE.match(raw):
        return [f"{leading}{raw}{trailing}"]

    fragments = _sanitize_fts_bare_token(raw)
    if not fragments:
        return []

    # Expert mode keeps each original token as one term, re-attaching any
    # parentheses the caller used for grouping.
    terms = [_format_fts_bare_fragment(fragment, in_bare_query=False) for fragment in fragments]
    terms[0] = f"{leading}{terms[0]}"
    terms[-1] = f"{terms[-1]}{trailing}"
    return terms


def _fragment_exposes_fts_operator(fragment: str) -> bool:
    """Report whether a bare fragment exposes an uppercase FTS5 boolean operator.

    In a bare, OR-joined query FTS5 reads an uppercase ``AND``/``OR``/``NOT`` as
    a boolean *operator*, never a term, so emitting one as a bareword yields an
    invalid ``MATCH`` (``forum OR NOT OR body`` and ``field*NOT`` both raise). A
    keyword is exposed when it forms a whole ``*``-delimited segment of the
    fragment: the entire fragment (``NOT``), the segment after a prefix marker
    (``field*NOT``) or before one (``NOT*field``). A keyword merely glued into a
    larger token (``NOTbar``) is an ordinary term and is *not* exposed. ``*`` is
    the only intra-fragment boundary to consider, because a hyphen already
    forces the fragment to be phrase-quoted upstream.

    Args:
        fragment: A safe fragment (word characters, ``-`` and ``*`` only) with
            any trailing prefix marker already stripped by the caller.

    Returns:
        ``True`` when a ``*``-delimited segment equals an uppercase FTS5 boolean
        operator, so the fragment must be phrase-quoted to parse as a literal.

    """
    return any(segment in _FTS_BOOLEAN_OPERATORS for segment in fragment.split("*"))


def _format_fts_bare_fragment(fragment: str, *, in_bare_query: bool) -> str:
    """Format a single sanitized fragment as an FTS5 term.

    Preserves a trailing ``*`` prefix marker and phrase-quotes a fragment that a
    bare term would otherwise misparse: a hyphenated identifier always (FTS5
    would read the hyphen as a column/operator), and — only in a bare, OR-joined
    query (``in_bare_query``) — a fragment that exposes an uppercase
    ``AND``/``OR``/``NOT`` (see :func:`_fragment_exposes_fts_operator`), which
    FTS5 would otherwise read as a boolean operator and reject. Phrase-quoting
    forces literal-term parsing while still matching the same case-folded
    documents. Expert-mode callers pass ``in_bare_query=False`` so a deliberate
    operator token is left byte-for-byte as the caller wrote it.

    Args:
        fragment: A safe fragment containing only word characters, ``-`` or a
            trailing ``*``.
        in_bare_query: ``True`` when the fragment belongs to a bare, OR-joined
            query, so an exposed uppercase boolean operator must be neutralized.

    Returns:
        The fragment rewritten as a valid FTS5 term.

    """
    suffix = ""
    if fragment.endswith("*"):
        fragment = fragment[:-1]
        suffix = "*"
    if "-" in fragment or (in_bare_query and _fragment_exposes_fts_operator(fragment)):
        return f'"{fragment}"{suffix}'
    return f"{fragment}{suffix}"
