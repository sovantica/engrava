"""The query that groups stored thoughts by scope, and the order partitions come back in.

A caller that must know every scope a store holds (dreaming works one scope partition
at a time) cannot decode every document cheaply, and must not derive a key from values
SQLite extracted (a number re-renders, and SQLite reads documents Python cannot decode).
:func:`scope_partition_query` therefore lets SQL decide a row's key in two cases only, and
hands every other row's whole document back for the domain decoder:

* the document is valid for SQLite and its ``scope`` member is absent or JSON ``null``:
  the default scope;
* the document is valid for SQLite and the member is a JSON string inside the scope
  grammar (``^[a-z0-9][a-z0-9_.:-]{0,63}$``): that name. A grammar name is plain ASCII,
  so SQL and Python cannot read it differently.

Every other row (a document SQLite calls invalid, a number, a boolean, an object, an
array, a string outside the grammar, and any document stored as a BLOB or NULL rather
than as text) comes back with its document and the id of one thought that holds it, and
the caller builds its key with :func:`~engrava.domain.scope.scope_key_of_json`, after
checking that the document can become metadata at all (a document that cannot is a
damaged record, and the id names it). The member is read with
:func:`~engrava.domain.models.filters.compile_path_read`, the reader the scope filter
uses, so a name found here is the name the filter selects. The functions are pure: they
read no database.
"""

from __future__ import annotations

from typing import Final

from engrava.domain.models.filters import compile_path_read
from engrava.domain.scope import SCOPE_PATH, ScopeKey

#: What a grouped row says about its key (the first column of the query).
DEFAULT_ROW: Final = 0
NAME_ROW: Final = 1
DOCUMENT_ROW: Final = 2

#: SQL that holds exactly for a text value inside the scope grammar. ``GLOB`` sees only
#: the text before a NUL character, so the NUL test is what refuses ``a`` plus NUL plus
#: more. A negated class also refuses every non-ASCII character.
_GRAMMAR_SQL: Final = (
    "typeof(v) = 'text' AND v GLOB '[a-z0-9]*' AND v NOT GLOB '*[^a-z0-9_.:-]*' "
    "AND length(v) <= 64 AND instr(v, char(0)) = 0"
)


def metadata_transport(column: str, *, utf8: bool) -> str:
    """Return the SQL that carries a stored ``metadata_json`` to Python without a decode.

    In a UTF-8 database the column travels as bytes (``CAST(... AS BLOB)``), so text the
    driver could not decode reaches the decoder instead of failing the fetch. In a UTF-16
    database a cast would hand back UTF-16 bytes, so the column is selected as it is.

    Args:
        column: SQL expression holding the document.
        utf8: Whether the database encoding is UTF-8.

    Returns:
        The select expression.

    """
    return f"CAST({column} AS BLOB)" if utf8 else column


def scope_partition_query(*, utf8: bool) -> tuple[str, list[object]]:
    """Return the query that groups the thoughts of one lifecycle status by scope.

    One row per distinct group, with four columns: the row kind (:data:`DEFAULT_ROW`,
    :data:`NAME_ROW` or :data:`DOCUMENT_ROW`), the scope name as bytes in the database
    encoding (``NAME_ROW`` only), the whole ``metadata_json`` as transported by
    :func:`metadata_transport` (``DOCUMENT_ROW`` only) and the smallest ``thought_id`` among
    the thoughts that hold that document (``DOCUMENT_ROW`` only), so a document that
    turns out to be damaged names a row. The caller binds the lifecycle status as the last
    positional parameter, after the ones returned here.

    Args:
        utf8: Whether the database encoding is UTF-8.

    Returns:
        The SQL and the positional parameters that precede the status.

    """
    read_sql, read_params = compile_path_read("m", SCOPE_PATH)
    document = metadata_transport("m", utf8=utf8)
    # ``LIMIT -1 OFFSET 0`` on the middle select keeps SQLite from flattening it into the
    # outer ones, which would copy the scope reader into every place that names ``v`` (19
    # reads per row); the clause works on every SQLite, where a MATERIALIZED CTE needs 3.35.
    sql = (
        "SELECT kind, "  # noqa: S608
        "CASE WHEN kind = 1 THEN CAST(v AS BLOB) END AS scope_name, "
        f"CASE WHEN kind = 2 THEN {document} END AS scope_document, "
        "MIN(CASE WHEN kind = 2 THEN thought_id END) AS document_thought_id "
        "FROM ("
        "SELECT thought_id, m, v, CASE "
        "WHEN ok IS NOT 1 THEN 2 "
        "WHEN v IS NULL THEN 0 "
        f"WHEN {_GRAMMAR_SQL} THEN 1 "
        "ELSE 2 END AS kind "
        "FROM ("
        f"SELECT thought_id, m, ok, CASE WHEN ok = 1 THEN {read_sql} END AS v "
        "FROM ("
        "SELECT thought_id, metadata_json AS m, "
        "CASE WHEN typeof(metadata_json) = 'text' THEN json_valid(metadata_json) END AS ok "
        "FROM thought WHERE lifecycle_status = ?"
        ") LIMIT -1 OFFSET 0"
        ")) GROUP BY kind, scope_name, scope_document"
    )
    return sql, read_params


def partition_order(key: ScopeKey) -> tuple[int, str, str]:
    """Order partition keys: the default, the valid names, the off-grammar keys, the malformed key.

    Args:
        key: A partition key.

    Returns:
        A sort key.

    """
    if key.is_default:
        return (0, "", "")
    if key.is_valid:
        return (1, key.name or "", "")
    if key.is_malformed:
        return (3, "", "")
    return (2, key.json_type.value, key.text)
