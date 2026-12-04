"""The memory-scope convention: the grammar, the partition key and its selector.

A thought's scope is the string at ``metadata["scope"]``. The convention is a
soft tag: the store checks the grammar when a caller writes, keeps content-hash
deduplication and derived records inside one scope, and lets a caller select a
scope with an ordinary :class:`~engrava.domain.models.filters.MetadataFilter`.
It does not stop a caller from reading another scope; for that, use one store
file per tenant.

* **The grammar.** A scope is a string that fully matches
  ``^[a-z0-9][a-z0-9_.:-]{0,63}$``: flat and opaque, with no hierarchy and no
  wildcard.
* **The default scope.** The absent ``scope`` key and a JSON ``null`` both mean
  the default scope. A store that never writes a scope is one default scope.
* **The partition key.** Code that groups stored rows by scope uses
  :class:`ScopeKey`: the JSON type of the value together with its canonical JSON
  text. Keys keep the legacy values ``true`` and ``1`` apart, although SQLite's
  ``json_extract`` returns ``1`` for both and Python treats ``True == 1``.
* **The selector.** The default key and every valid key carry the
  :class:`~engrava.domain.models.filters.MetadataFilter` that selects their rows.
  An off-grammar key and the key of a row whose ``metadata_json`` is not valid
  JSON carry none: the filter grammar cannot select them (``EQ`` refuses objects
  and arrays, ``EQ True`` also matches ``1``, and a malformed row never matches a
  filter), and nothing needs to.

This module is pure: it reads no store and does no I/O.

Examples:
    >>> is_scope_name("team.ops:1")
    True
    >>> is_scope_name("Team")
    False
    >>> scope_key_of_metadata({}).is_default
    True
    >>> scope_key_of_metadata({"scope": "a"}).selector() is not None
    True
    >>> scope_key_of_metadata({"scope": 7}).is_valid
    False

"""

from __future__ import annotations

import enum
import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, NoReturn

from engrava.domain.models.filters import FieldOp, FieldPredicate, MetadataFilter

if TYPE_CHECKING:
    from collections.abc import Mapping

#: The metadata key that carries a thought's scope.
SCOPE_KEY: Final = "scope"

#: The JSON path of the scope inside ``metadata_json``.
SCOPE_PATH: Final = "$.scope"

#: The scope grammar, as documented. :func:`is_scope_name` applies it with
#: ``fullmatch`` (not ``match``), so a trailing newline is refused.
SCOPE_GRAMMAR: Final = "^[a-z0-9][a-z0-9_.:-]{0,63}$"

_SCOPE_RE: Final = re.compile(r"[a-z0-9][a-z0-9_.:-]{0,63}")

#: How much of an offending value an error message shows.
_SHOWN_VALUE_MAX_CHARS: Final = 80

#: The nesting limit of SQLite 3.42 and later, for a caller that has not measured its own.
_DEFAULT_JSON_MAX_DEPTH: Final = 1000

#: A JSON string, escapes included, or one bracket; a bracket inside a string is not nesting.
_JSON_STRING_OR_BRACKET: Final = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*"|[\[\]{}]', re.DOTALL)


class ScopeJsonType(enum.StrEnum):
    """The JSON type of a stored ``scope`` value, or ``MALFORMED``.

    Attributes:
        NULL: A JSON ``null``, or the key is absent (the default scope).
        BOOLEAN: ``true`` or ``false``.
        INTEGER: A JSON number without a fraction.
        REAL: A JSON number with a fraction or an exponent.
        STRING: A JSON string.
        OBJECT: A JSON object.
        ARRAY: A JSON array.
        MALFORMED: The row's ``metadata_json`` is not valid JSON, so it has no
            scope value to name.

    """

    NULL = "null"
    BOOLEAN = "boolean"
    INTEGER = "integer"
    REAL = "real"
    STRING = "string"
    OBJECT = "object"
    ARRAY = "array"
    MALFORMED = "malformed"


def is_scope_name(value: object) -> bool:
    """Return whether ``value`` is a string that fully matches the scope grammar.

    Args:
        value: Any value.

    Returns:
        ``True`` for a string within the grammar; ``False`` for everything
        else, ``None`` included (``None`` is the default scope, not a name).

    """
    return isinstance(value, str) and _SCOPE_RE.fullmatch(value) is not None


def require_valid_scope(value: object) -> str | None:
    """Return the scope a ``scope`` value names, or refuse a value outside the grammar.

    Args:
        value: The value at ``metadata["scope"]``; ``None`` for the default
            scope or an absent key.

    Returns:
        The scope name, or ``None`` for the default scope.

    Raises:
        ValueError: If ``value`` is a number, boolean, object, array, the empty
            string, or a string outside the grammar. The message names the
            value.

    """
    if value is None:
        return None
    if isinstance(value, str) and _SCOPE_RE.fullmatch(value) is not None:
        return value
    shown = repr(value)
    if len(shown) > _SHOWN_VALUE_MAX_CHARS:
        shown = shown[:_SHOWN_VALUE_MAX_CHARS] + "..."
    msg = f"metadata scope must be null or a string matching {SCOPE_GRAMMAR}; got {shown}"
    raise ValueError(msg)


def scope_of(metadata: Mapping[str, object]) -> str | None:
    """Return the scope a thought's metadata names, or refuse an invalid one.

    Args:
        metadata: A thought's metadata.

    Returns:
        The scope name, or ``None`` for the default scope (the key is absent or
        ``null``).

    Raises:
        ValueError: If the ``scope`` value is outside the grammar (see
            :func:`require_valid_scope`).

    """
    return require_valid_scope(metadata.get(SCOPE_KEY))


@dataclass(frozen=True, slots=True)
class ScopeKey:
    """The partition key of a row's scope: the JSON type and the canonical JSON text.

    Two rows are in one partition exactly when their keys are equal. The key is
    hashable, so it can index a mapping of partitions.

    Attributes:
        json_type: The JSON type of the stored value.
        text: The value as canonical JSON (sorted keys, no whitespace); empty for
            a malformed row.

    """

    json_type: ScopeJsonType
    text: str

    @property
    def is_default(self) -> bool:
        """Whether this is the default scope (the key is absent or ``null``)."""
        return self.json_type is ScopeJsonType.NULL

    @property
    def is_malformed(self) -> bool:
        """Whether the row's ``metadata_json`` is not valid JSON."""
        return self.json_type is ScopeJsonType.MALFORMED

    @property
    def is_valid(self) -> bool:
        """Whether this is the default scope or a string within the grammar."""
        return self.is_default or (
            self.json_type is ScopeJsonType.STRING and is_scope_name(json.loads(self.text))
        )

    @property
    def name(self) -> str | None:
        """The scope name of a valid key: the string, or ``None`` for the default scope.

        Raises:
            ValueError: If the key is off-grammar or malformed.

        """
        if self.is_default:
            return None
        if self.json_type is ScopeJsonType.STRING:
            return require_valid_scope(json.loads(self.text))
        msg = f"a {self.json_type.value} scope key has no scope name"
        raise ValueError(msg)

    def selector(self) -> MetadataFilter | None:
        """Return the filter that selects this key's rows, if one can.

        Returns:
            ``$.scope`` ``EQ None`` for the default key and ``$.scope`` ``EQ
            <name>`` for a valid string key; ``None`` for an off-grammar key and
            for the malformed key, which the filter grammar cannot select.

        """
        if not self.is_valid:
            return None
        return MetadataFilter([FieldPredicate(SCOPE_PATH, FieldOp.EQ, self.name)])


#: The key of the default scope: the absent key and a JSON ``null``.
DEFAULT_SCOPE_KEY: Final = ScopeKey(ScopeJsonType.NULL, "null")

#: The one key of every row whose ``metadata_json`` is not valid JSON.
MALFORMED_SCOPE_KEY: Final = ScopeKey(ScopeJsonType.MALFORMED, "")


def scope_key_of_value(value: object) -> ScopeKey:
    """Return the partition key of a decoded ``scope`` value.

    Args:
        value: The value at ``metadata["scope"]`` (``None`` for an absent key).
            A value that is not JSON-representable gets the malformed key.

    Returns:
        The key: the value's JSON type and its canonical JSON text.

    """
    if value is None:
        return DEFAULT_SCOPE_KEY
    # ``bool`` first: it subclasses ``int``.
    if isinstance(value, bool):
        json_type = ScopeJsonType.BOOLEAN
    elif isinstance(value, int):
        json_type = ScopeJsonType.INTEGER
    elif isinstance(value, float):
        json_type = ScopeJsonType.REAL
    elif isinstance(value, str):
        json_type = ScopeJsonType.STRING
    elif isinstance(value, dict):
        json_type = ScopeJsonType.OBJECT
    elif isinstance(value, list):
        json_type = ScopeJsonType.ARRAY
    else:
        return MALFORMED_SCOPE_KEY
    try:
        text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    except (TypeError, ValueError):
        return MALFORMED_SCOPE_KEY
    return ScopeKey(json_type, text)


def scope_key_of_metadata(metadata: Mapping[str, object]) -> ScopeKey:
    """Return the partition key of a thought's metadata.

    Args:
        metadata: A thought's metadata; an absent ``scope`` key is the default
            scope.

    Returns:
        The partition key.

    """
    return scope_key_of_value(metadata.get(SCOPE_KEY))


def _refuse_json_constant(constant: str) -> NoReturn:
    """Refuse ``NaN`` and the infinities, which SQLite's ``json_valid`` refuses too."""
    msg = f"{constant} is not valid JSON"
    raise ValueError(msg)


def first_pair_wins(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Build a JSON object the way SQLite's ``json_extract`` reads it: the first repeat wins.

    Pass it as ``object_pairs_hook`` when decoding a stored ``metadata_json``, so
    a hydrated record agrees with every ``json_extract``-based filter and lookup.
    Python's own decoder keeps the **last** value of a repeated key, SQLite the
    first. Only hand-written SQL or a restored snapshot can store a repeated key
    (a Python ``dict`` has none), so a document without one decodes to the same
    dict as Python's own decoder returns.

    Args:
        pairs: The key and value pairs of one object, in document order.

    Returns:
        The object, with the first value of every key.

    """
    document = dict(pairs)
    if len(document) == len(pairs):
        return document
    first: dict[str, object] = {}
    for key, value in pairs:
        first.setdefault(key, value)
    return first


def _nests_deeper_than_sqlite_reads(text: str, max_depth: int) -> bool:
    """Return whether ``text`` nests objects and arrays deeper than ``max_depth``.

    Counts the brackets that are outside strings, one at a time, so the answer
    does not depend on Python's recursion limit. A text with no more brackets
    than the limit cannot be deeper, and is not scanned.

    Args:
        text: JSON text, valid or not; the count of an invalid text is not
            meaningful, and the caller refuses it anyway.
        max_depth: The deepest nesting SQLite accepts.

    Returns:
        ``True`` when the nesting passes ``max_depth``.

    """
    if text.count("{") + text.count("[") <= max_depth:
        return False
    depth = 0
    for token in _JSON_STRING_OR_BRACKET.finditer(text):
        opener = token[0]
        if opener in "{[":
            depth += 1
            if depth > max_depth:
                return True
        elif opener in "}]":
            depth -= 1
    return False


def scope_key_of_json(
    metadata_json: str | None, *, max_depth: int = _DEFAULT_JSON_MAX_DEPTH
) -> ScopeKey:
    """Return the partition key of a stored ``metadata_json`` column.

    A document that is not valid JSON (the way SQLite's ``json_valid`` reads it:
    including one nested deeper than ``max_depth``) gets
    :data:`MALFORMED_SCOPE_KEY`, and so does one this interpreter cannot decode
    within its own recursion limit, which no record can hold either. A valid
    document that is not an object has no ``scope`` key, as ``json_extract``
    reads it, so it is the default scope. A document that repeats the ``scope``
    key (only hand-written SQL or a restored snapshot can store one) is read as
    ``json_extract`` reads it: the first one counts.

    This module is pure, so it cannot ask SQLite how deep it reads. The limit
    differs between SQLite releases (2000 levels before 3.42, 1000 since) and a
    build can set its own; the store passes the one it measured on the running
    library. The default is the limit of 3.42 and later, for a caller that reads
    no database.

    Args:
        metadata_json: The raw column text.
        max_depth: The deepest nesting SQLite's ``json_valid`` accepts.

    Returns:
        The partition key.

    """
    if metadata_json is None or _nests_deeper_than_sqlite_reads(metadata_json, max_depth):
        return MALFORMED_SCOPE_KEY
    try:
        document = json.loads(
            metadata_json,
            parse_constant=_refuse_json_constant,
            object_pairs_hook=first_pair_wins,
        )
        if not isinstance(document, dict):
            return DEFAULT_SCOPE_KEY
        return scope_key_of_value(document.get(SCOPE_KEY))
    except (ValueError, RecursionError):
        return MALFORMED_SCOPE_KEY
