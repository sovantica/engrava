"""The guarded ``UPDATE`` statement builder shared by the store's write paths.

``_build_update_sql`` composes an ``UPDATE`` that assigns exactly the columns
an operation owns. The facade's ``update_thought``, ``update_edge`` and
``update_action`` build their statements with it, and so does the lifecycle
collaborator's ``restore_thought``. It lives in a helper module because the
facade and a collaborator both read it, and a collaborator may not import the
facade. The module imports nothing from this package.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable


def _build_update_sql(
    table: str,
    columns: Iterable[str],
    guard: str,
    *,
    bump_column: str | None = None,
) -> str:
    """Compose an UPDATE that assigns exactly ``columns``, optionally bumping a counter.

    Every update in the store writes a subset of its table's columns — the ones
    the operation owns — so the statement is shaped per call instead of being a
    frozen whole-record string. The table name, the column names and the guard
    are internal literals; every *value* is bound as a parameter.

    Args:
        table: Target table name.
        columns: Column names to assign, each bound to a ``?`` placeholder, in
            the order their values are passed.
        guard: The WHERE clause, its own placeholders included.
        bump_column: When given, an additional ``{bump_column} = {bump_column}
            + 1`` assignment is appended — a self-referential increment, not a
            bound value, which is why it is a separate parameter rather than
            one more entry in ``columns`` (which always binds a caller-supplied
            value). Used for the ``revision`` guard: the row's own current
            value is incremented in the same atomic statement that checks it,
            never read-then-written as two steps.

    Returns:
        The composed UPDATE statement.

    """
    assignments = ", ".join(f"{name} = ?" for name in columns)
    if bump_column is not None:
        bump_assignment = f"{bump_column} = {bump_column} + 1"
        assignments = f"{assignments}, {bump_assignment}" if assignments else bump_assignment
    return f"UPDATE {table} SET {assignments} WHERE {guard}"  # noqa: S608 -- table/columns/guard are internal literals; all values are bound
