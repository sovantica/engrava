"""Module-level constants the schema migrator and its bootstrap step use.

Moved out of ``engrava_core.py`` unchanged, alongside the methods that read
them (:class:`~engrava.infrastructure.sqlite.core.migrator.CoreSchemaMigrator`
and its ``ensure_core`` version dispatch). Kept in their own module rather
than ``migrator.py`` itself, so a future collaborator that needs one of them
too imports a plain data module, not the migrator class.
"""

from __future__ import annotations

from typing import Final

#: Databases below this ``user_version`` predate the incremental migration
#: ladder and are bootstrapped from the full ``schema_core.sql`` (which stamps
#: the head version itself) rather than stepped. A database at or above it is
#: upgraded through the ordered core-migration registry.
_CORE_SCHEMA_BOOTSTRAP_FLOOR = 2

#: The core schema version ``ensure_schema`` upgrades a database to. Must
#: equal the target of the last entry in
#: :meth:`CoreSchemaMigrator._core_migration_steps` — kept as its own
#: constant (rather than read off the registry, which needs an instance) so a
#: caller that has not opened a store yet — the CLI's schema-state gate, in
#: particular — can compare a database's stamped ``user_version`` against
#: head without one.
CORE_SCHEMA_HEAD_VERSION = 22

#: Target version of the one core-migration step that manages its own
#: transaction boundaries rather than running inside the single explicit
#: transaction :meth:`CoreSchemaMigrator._run_pending_core_migrations` opens
#: for every other step (see
#: :meth:`CoreSchemaMigrator._migrate_core_v11_to_v12` and
#: :meth:`CoreSchemaMigrator._recreate_child_tables_with_fk_atomically`).
#: ``PRAGMA foreign_keys`` is a documented no-op while a transaction is open —
#: this step must toggle it to rebuild ``edge`` / ``embedding`` / ``action``
#: with their foreign keys — and that no-op behaviour was verified empirically
#: against SQLite 3.31.1 (2020, compiled from the upstream amalgamation) and
#: 3.53.1 (current) before writing this constant: it is a stable, long-standing
#: engine constraint, not a stale assumption inherited without checking.
_FK_RECREATE_TARGET_VERSION: Final = 12

#: Core tables whose presence on a sub-floor database means it is a real,
#: populated store rather than an empty file — see
#: :meth:`CoreSchemaMigrator._has_any_core_table`.
_CORE_TABLE_NAMES = (
    "thought",
    "edge",
    "embedding",
    "action",
    "_metadata",
    "journal_entry",
    "extension_schema_versions",
)

#: The columns :func:`~engrava.domain.models._temporal.validate_iso8601_nullable`
#: covers, per table, as they stand at core-21: the ones the ``v20 -> v21`` step
#: rewrites once into the canonical UTC form (see
#: :meth:`CoreSchemaMigrator._normalise_stored_timestamps`). Pinned to that
#: schema version on purpose — a migration must keep doing what it did when it
#: shipped, so a column validated in some later version is not added here.
_CANONICAL_TIMESTAMP_COLUMNS: Final = (
    (
        "thought",
        (
            "created_at",
            "updated_at",
            "last_accessed_at",
            "expires_at",
            "valid_from",
            "valid_until",
            "archived_at",
        ),
    ),
    ("edge", ("valid_from", "valid_until")),
)

#: SQLite ``GLOB`` patterns for the canonical UTC form: what
#: ``datetime.isoformat()`` writes for an aware UTC instant — a whole second, or
#: a six-digit fraction that is never ``.000000`` (``isoformat`` omits a zero
#: fraction). A stored value matching them already has the canonical shape and is
#: not read back, even if it names an impossible date; everything else in a
#: migrated column is.
_CANONICAL_WHOLE_SECOND_GLOB: Final = (
    "[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]T[0-9][0-9]:[0-9][0-9]:[0-9][0-9]+00:00"
)
_CANONICAL_FRACTION_GLOB: Final = (
    "[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]T[0-9][0-9]:[0-9][0-9]:[0-9][0-9]"
    ".[0-9][0-9][0-9][0-9][0-9][0-9]+00:00"
)
_ZERO_FRACTION_GLOB: Final = "*.000000+00:00"

#: Rows read per page while the ``v20 -> v21`` step rewrites values without the
#: canonical shape, so a large store is never held in memory at once.
_TIMESTAMP_NORMALISATION_BATCH_SIZE: Final = 500
