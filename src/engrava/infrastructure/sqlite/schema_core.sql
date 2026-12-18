-- engrava: Core thought-graph schema (free-tier boundary — no internal-cognitive columns).
-- Version: core-22 (idx_thought_cycle_id, idx_thought_type_cycle_id and
--          idx_thought_type_id added next to idx_thought_updated_cycle and
--          idx_thought_type, which stay; the three embedding_generation_*
--          triggers and the two counters in _metadata that tell whether the
--          sqlite-vec index is current; the revision_floor value in _metadata
--          and the six <table>_revision_floor_delete / _insert triggers on
--          thought, edge and action that keep a row with a non-NULL id created
--          again under the id of a deleted one above the highest revision the
--          delete triggers recorded, up to the signed 64-bit maximum; no
--          table or column changes);
--          core-21 (thought.revision / edge.revision / action.revision - the
--          row-version guard column, INTEGER NOT NULL DEFAULT 0 on all three,
--          assigned revision + 1 by every guarded UPDATE in the same statement
--          that checks it (revision = revision + 1 WHERE id = ? AND
--          revision = ?);
--          appended last for column-order parity with the in-place ALTER ...
--          ADD COLUMN; not added to embedding, which is a carrier owned by its
--          thought rather than an independently updatable entity;
--          core-20 (thought.archived_at — the wall-clock instant the Memory
--          Hygiene loop archived a thought; nullable TEXT (UTC-normalised
--          ISO-8601), stamped only by the hygiene archive path and cleared on
--          restore, appended last for column-order parity with the in-place
--          ALTER ... ADD COLUMN; it backs the wall-clock restore window that
--          must elapse IN ADDITION to the cycle window before the irreversible
--          GC stage may reap a thought;
--          core-19 added edge.metadata_json — the generic structured-attribute
--          carrier mirroring thought.metadata_json; NOT NULL DEFAULT '{}' so
--          every existing edge reads back an empty mapping, appended last for
--          column-order parity with the in-place ALTER ... ADD COLUMN; keys
--          carry no reserved meaning and no secondary index is added;
--          core-18 added the Memory Hygiene forgetting-loop columns thought.pinned +
--          thought.archived_at_cycle; both nullable/defaulted so a store that
--          never enables hygiene reads back unchanged — pinned is the durable
--          never-forget marker, archived_at_cycle records the cycle hygiene
--          archived a thought and backs the cycle restore window;
--          core-17 added the opt-in thought.provenance capture column + the two
--          JSON expression indexes idx_thought_prov_session /
--          idx_thought_prov_actor on its identity fields; provenance is captured
--          and queryable only — it feeds no ranking / dreaming / edge path;
--          core-16 added the denormalised thought.action_outcome_score aggregate
--          + the idx_action_source_thought seek index that backs its recompute;
--          core-15 added the composite inbound edge index
--          edge(edge_type, to_thought_id) for edge-type-scoped inbound lookups;
--          core-14 added the hot-path indexes edge.to_thought_id,
--          embedding.owner_id, thought.updated_cycle, thought.thought_type)
--
-- ``user_version`` is stamped at the very END of this script (after every DDL
-- statement below), never here at the top. Stamping last means a bootstrap that
-- fails part-way leaves ``user_version = 0`` (unstamped): the next
-- ``ensure_schema()`` re-runs this idempotent (``IF NOT EXISTS``) script and
-- only reaches the stamp once the full head schema is present — the same
-- postcondition-before-stamp invariant the incremental migration ladder upholds.

CREATE TABLE IF NOT EXISTS thought (
    thought_id        TEXT    PRIMARY KEY,
    thought_type      TEXT    NOT NULL,
    essence           TEXT    NOT NULL,
    content           TEXT    NOT NULL,
    content_hash      TEXT,
    priority          TEXT    NOT NULL,
    lifecycle_status  TEXT    NOT NULL DEFAULT 'CREATED',
    created_cycle     INTEGER NOT NULL DEFAULT 0,
    updated_cycle     INTEGER NOT NULL DEFAULT 0,
    source            TEXT    NOT NULL DEFAULT 'human',
    confidence        REAL,
    embedding_ref     TEXT,
    source_type       TEXT    NOT NULL DEFAULT 'EXPERIENCE',
    confirmation_count INTEGER NOT NULL DEFAULT 0,
    consolidated_from TEXT,
    visibility        TEXT    NOT NULL DEFAULT 'selective',
    access_count      INTEGER NOT NULL DEFAULT 0,
    last_accessed_at  TEXT,
    created_at        TEXT,
    updated_at        TEXT,
    expires_at        TEXT,
    metadata_json     TEXT    NOT NULL DEFAULT '{}',
    -- Valid-time (world-time) axis. Declared last so a freshly created
    -- database matches the column order of one upgraded in place, where
    -- ``ALTER TABLE ADD COLUMN`` can only append.
    valid_from        TEXT,
    valid_until       TEXT,
    -- Denormalised action-outcome aggregate (core-16). Mean outcome value over
    -- the thought's terminal linked actions, or NULL when it has none. Appended
    -- last for the same column-order parity as the valid-time columns above.
    action_outcome_score REAL,
    -- Opt-in write-time provenance capture (core-17). A JSON document holding
    -- the ProvenanceContext sub-model (session_id / actor_id identity +
    -- retrieval_query / instruction_context / retrieval_context_ids synthesis
    -- context), or NULL when a thought carries no provenance — a NULL column is
    -- byte-identical to a pre-core-17 row. Appended last for the same
    -- column-order parity as the columns above. Provenance is an untrusted hint
    -- granted zero authority: it is captured and made queryable only and feeds
    -- no ranking / dreaming / edge-creation path.
    provenance        TEXT,
    -- Memory Hygiene forgetting-loop columns (core-18). Both nullable/defaulted
    -- and appended last for the same column-order parity as the columns above,
    -- so a database upgraded in place (ALTER ... ADD COLUMN can only append)
    -- matches a freshly created one. ``pinned`` is the durable never-forget
    -- marker: a pinned thought is never auto-archived or auto-GC'd by the
    -- hygiene loop (default 0 = not pinned). ``archived_at_cycle`` records the
    -- cycle at which the hygiene loop archived a thought (NULL when it was not
    -- archived by hygiene — a restore clears it back to NULL); it backs the
    -- cycle restore window, so a thought archived by any other path (TTL / manual)
    -- keeps NULL and is never reaped by hygiene GC. A store that never enables
    -- hygiene leaves both at their defaults and reads back unchanged.
    pinned            INTEGER NOT NULL DEFAULT 0,
    archived_at_cycle INTEGER,
    -- Wall-clock archival instant (core-20). The UTC-normalised ISO-8601 time
    -- the hygiene loop archived a thought, or NULL when it was not archived by
    -- hygiene (a restore clears it back to NULL, exactly like archived_at_cycle).
    -- Appended last for the same column-order parity as the columns above. It
    -- backs the wall-clock restore window: while gc_restore_window_seconds is
    -- greater than zero, the irreversible GC stage also requires archived_at to
    -- be at least that many seconds old, in addition to the cycle window. A
    -- hygiene-archived row with archived_at NULL (archived before this column
    -- existed) has no real-time stamp and is therefore never GC-eligible while
    -- the wall-clock window is active — the irreversible stage fails closed.
    archived_at       TEXT,
    -- Row-version guard (core-21). Incremented atomically by every guarded
    -- UPDATE (update_thought / restore_thought) as part of the same statement
    -- that checks it, so a write matches only the row this call actually
    -- read. NOT NULL DEFAULT 0 needs no backfill: a pre-existing row and a
    -- freshly inserted one both start at 0. Appended last for the same
    -- column-order parity as the columns above.
    revision          INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS edge (
    edge_id           TEXT PRIMARY KEY,
    from_thought_id   TEXT NOT NULL,
    to_thought_id     TEXT NOT NULL,
    edge_type         TEXT NOT NULL,
    weight            REAL NOT NULL DEFAULT 0.5,
    created_cycle     INTEGER NOT NULL DEFAULT 0,
    source            TEXT NOT NULL DEFAULT 'EXPERIENCE',
    decay_multiplier  REAL NOT NULL DEFAULT 1.0,
    valid_from        TEXT,
    valid_until       TEXT,
    -- Generic structured-attribute carrier (core-19), mirroring
    -- thought.metadata_json. NOT NULL DEFAULT '{}' so every existing edge reads
    -- back an empty mapping; appended last for column-order parity with the
    -- in-place ALTER ... ADD COLUMN (which can only append). Keys carry no
    -- reserved meaning; no secondary index (filtering is a full json_extract
    -- scan, as with thought metadata).
    metadata_json     TEXT NOT NULL DEFAULT '{}',
    -- Row-version guard (core-21). Same contract as thought.revision, guarding
    -- update_edge's UPDATE. Appended last for column-order parity.
    revision          INTEGER NOT NULL DEFAULT 0,
    UNIQUE(from_thought_id, to_thought_id, edge_type),
    FOREIGN KEY (from_thought_id) REFERENCES thought(thought_id) ON DELETE CASCADE,
    FOREIGN KEY (to_thought_id) REFERENCES thought(thought_id) ON DELETE CASCADE
);

-- ``embedding.owner_id`` references ``thought(thought_id)`` because every
-- embedding ingested by this codebase is keyed to a thought
-- (``owner_type='THOUGHT'`` on every insert). The polymorphic-looking
-- ``owner_type`` column is reserved for forward-compatibility but is not
-- currently exercised by any non-thought owner; the FK + CASCADE assumption
-- here is safe, and any future non-thought owner would have to revisit
-- this constraint.
CREATE TABLE IF NOT EXISTS embedding (
    embedding_id TEXT PRIMARY KEY,
    owner_type   TEXT    NOT NULL,
    owner_id     TEXT    NOT NULL,
    model_name   TEXT    NOT NULL,
    dimension    INTEGER NOT NULL,
    vector_blob  BLOB    NOT NULL,
    created_at   TEXT    NOT NULL,
    FOREIGN KEY (owner_id) REFERENCES thought(thought_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS action (
    action_id           TEXT PRIMARY KEY,
    source_thought_id   TEXT NOT NULL,
    action_type         TEXT NOT NULL,
    intent              TEXT NOT NULL,
    status              TEXT NOT NULL DEFAULT 'PLANNED',
    verification_status TEXT NOT NULL DEFAULT 'PENDING',
    raw_metrics_json    TEXT,
    -- Row-version guard (core-21). Same contract as thought.revision, guarding
    -- update_action's UPDATE, bumped only on an actual change (a no-op update
    -- returns before any write). Appended last for column-order parity.
    revision             INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (source_thought_id) REFERENCES thought(thought_id) ON DELETE CASCADE
);

-- -------------------------------------------------------------------
-- Generic key/value metadata
-- -------------------------------------------------------------------
-- Used for embedding model lock (embedding_model_name, embedding_dimension)
-- and future migration metadata (schema_version, created_at, etc.).

CREATE TABLE IF NOT EXISTS _metadata (
    key   TEXT PRIMARY KEY,
    value TEXT
);

-- -------------------------------------------------------------------
-- FTS5 full-text search index for topic-based retrieval
-- -------------------------------------------------------------------
-- content= syncs with the thought table via triggers.
-- content_rowid='rowid' uses the implicit rowid (thought is NOT
-- WITHOUT ROWID, so the implicit rowid column exists).
-- Only essence and content are indexed — sufficient for keyword recall.

CREATE VIRTUAL TABLE IF NOT EXISTS thought_fts USING fts5(
    essence,
    content,
    tokenize = "unicode61 tokenchars '-_'",
    content='thought',
    content_rowid='rowid'
);

CREATE TRIGGER IF NOT EXISTS thought_fts_insert
AFTER INSERT ON thought BEGIN
    INSERT INTO thought_fts(rowid, essence, content)
    VALUES (new.rowid, new.essence, new.content);
END;

CREATE TRIGGER IF NOT EXISTS thought_fts_delete
AFTER DELETE ON thought BEGIN
    INSERT INTO thought_fts(thought_fts, rowid, essence, content)
    VALUES ('delete', old.rowid, old.essence, old.content);
END;

CREATE TRIGGER IF NOT EXISTS thought_fts_update
AFTER UPDATE OF essence, content ON thought BEGIN
    INSERT INTO thought_fts(thought_fts, rowid, essence, content)
    VALUES ('delete', old.rowid, old.essence, old.content);
    INSERT INTO thought_fts(rowid, essence, content)
    VALUES (new.rowid, new.essence, new.content);
END;

-- -------------------------------------------------------------------
-- Embedding change counters
-- -------------------------------------------------------------------
-- ``embedding_generation`` counts every insert, update and delete on
-- ``embedding``, the deletes a foreign-key cascade makes and writes from
-- outside engrava included. The triggers run BEFORE the change, so an attempt
-- is counted even if a trigger of someone else's then vetoes or alters it, and
-- the index is never taken for current over a change that went uncounted.
-- ``vector_index_generation`` is brought level with it by a write that mirrors
-- its changes into ``embedding_vec`` in full. The index is current exactly when
-- its table exists and the two values are equal. -1 can never equal a count, so
-- it marks an index that has not been filled yet. Values are decimal text.

INSERT OR IGNORE INTO _metadata (key, value) VALUES ('embedding_generation', '0');
INSERT OR IGNORE INTO _metadata (key, value) VALUES ('vector_index_generation', '-1');

CREATE TRIGGER IF NOT EXISTS embedding_generation_insert
BEFORE INSERT ON embedding BEGIN
    UPDATE _metadata SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT)
    WHERE key = 'embedding_generation';
END;

CREATE TRIGGER IF NOT EXISTS embedding_generation_update
BEFORE UPDATE ON embedding BEGIN
    UPDATE _metadata SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT)
    WHERE key = 'embedding_generation';
END;

CREATE TRIGGER IF NOT EXISTS embedding_generation_delete
BEFORE DELETE ON embedding BEGIN
    UPDATE _metadata SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT)
    WHERE key = 'embedding_generation';
END;

-- -------------------------------------------------------------------
-- Revision floor
-- -------------------------------------------------------------------
-- A new row starts at revision 0, so a row deleted and created again under the
-- same id could be brought back to a revision an old token holds. The
-- ``revision_floor`` value is the highest revision recorded when a thought,
-- edge or action was deleted, or -1 while none is recorded. Each delete trigger
-- raises it to the revision of the row it removes, when that is higher. Each
-- insert trigger moves a new row with a non-null key that is at or below it to
-- one above it, so a re-created row starts above the highest revision the
-- delete triggers recorded. Both run for
-- every DELETE statement and every insert, a foreign-key cascade or a statement
-- from outside engrava included. While the floor is -1 an insert at revision 0
-- or above is left as it is. The one UPDATE an insert trigger runs sets
-- ``revision`` alone, so the full-text trigger, which fires on a change to
-- essence or content, does not run. Values are decimal text, and all of this
-- holds for revisions up to the signed 64-bit maximum, 9223372036854775807.

INSERT OR IGNORE INTO _metadata (key, value) VALUES ('revision_floor', '-1');

CREATE TRIGGER IF NOT EXISTS thought_revision_floor_delete
AFTER DELETE ON thought BEGIN
    UPDATE _metadata SET value = CAST(OLD.revision AS TEXT)
    WHERE key = 'revision_floor' AND CAST(value AS INTEGER) < OLD.revision;
END;

CREATE TRIGGER IF NOT EXISTS thought_revision_floor_insert
AFTER INSERT ON thought
WHEN NEW.revision <= (SELECT CAST(value AS INTEGER) FROM _metadata WHERE key = 'revision_floor')
BEGIN
    UPDATE thought
    SET revision = (SELECT CAST(value AS INTEGER) + 1 FROM _metadata WHERE key = 'revision_floor')
    WHERE thought_id = NEW.thought_id;
END;

CREATE TRIGGER IF NOT EXISTS edge_revision_floor_delete
AFTER DELETE ON edge BEGIN
    UPDATE _metadata SET value = CAST(OLD.revision AS TEXT)
    WHERE key = 'revision_floor' AND CAST(value AS INTEGER) < OLD.revision;
END;

CREATE TRIGGER IF NOT EXISTS edge_revision_floor_insert
AFTER INSERT ON edge
WHEN NEW.revision <= (SELECT CAST(value AS INTEGER) FROM _metadata WHERE key = 'revision_floor')
BEGIN
    UPDATE edge
    SET revision = (SELECT CAST(value AS INTEGER) + 1 FROM _metadata WHERE key = 'revision_floor')
    WHERE edge_id = NEW.edge_id;
END;

CREATE TRIGGER IF NOT EXISTS action_revision_floor_delete
AFTER DELETE ON action BEGIN
    UPDATE _metadata SET value = CAST(OLD.revision AS TEXT)
    WHERE key = 'revision_floor' AND CAST(value AS INTEGER) < OLD.revision;
END;

CREATE TRIGGER IF NOT EXISTS action_revision_floor_insert
AFTER INSERT ON action
WHEN NEW.revision <= (SELECT CAST(value AS INTEGER) FROM _metadata WHERE key = 'revision_floor')
BEGIN
    UPDATE action
    SET revision = (SELECT CAST(value AS INTEGER) + 1 FROM _metadata WHERE key = 'revision_floor')
    WHERE action_id = NEW.action_id;
END;

-- -------------------------------------------------------------------
-- CognitiveJournal: hash-linked mutation log
-- -------------------------------------------------------------------
-- Append-only audit trail for thought-graph mutations.  Each entry is
-- SHA-256 linked to the previous entry (parent_hash) for tamper evidence.

CREATE TABLE IF NOT EXISTS journal_entry (
    entry_id         TEXT    PRIMARY KEY,
    sequence_number  INTEGER NOT NULL UNIQUE,
    mutation_type    TEXT    NOT NULL,
    target_id        TEXT,
    delta            TEXT    NOT NULL,
    parent_hash      TEXT,
    entry_hash       TEXT    NOT NULL,
    created_at       TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_journal_target ON journal_entry(target_id, sequence_number);
CREATE INDEX IF NOT EXISTS idx_journal_type ON journal_entry(mutation_type);
CREATE INDEX IF NOT EXISTS idx_journal_seq ON journal_entry(sequence_number);

-- -------------------------------------------------------------------
-- Partial index for TTL / auto-expiry
-- -------------------------------------------------------------------
-- Only thoughts with a non-NULL expires_at are indexed.  Thoughts that
-- never expire (the vast majority) incur zero index overhead.

CREATE INDEX IF NOT EXISTS idx_thought_expires ON thought(expires_at)
    WHERE expires_at IS NOT NULL;

-- -------------------------------------------------------------------
-- Content-hash index for ingest deduplication (core-10)
-- -------------------------------------------------------------------
-- Enables O(log N) lookup of existing thoughts by SHA-256 content hash
-- when callers opt in to deduplication via
-- ``SqliteEngravaCore.create_thought(..., deduplicate=True)``.
-- Nullable column: pre-core-10 thoughts may have ``content_hash IS NULL``
-- until the explicit backfill utility script populates them.

CREATE INDEX IF NOT EXISTS idx_thought_content_hash ON thought(content_hash);

-- -------------------------------------------------------------------
-- Composite edge index for candidate expansion queries
-- -------------------------------------------------------------------
-- Supports _expand_via_consolidated_from and the giant-cluster guard:
--   SELECT ... FROM edge
--   WHERE edge_type = 'CONSOLIDATED_FROM' AND from_thought_id IN (...)
-- Also benefits _load_graph_signal and any future edge_type lookups.

CREATE INDEX IF NOT EXISTS idx_edge_type_from ON edge(edge_type, from_thought_id);

-- -------------------------------------------------------------------
-- Per-extension schema version tracking
-- -------------------------------------------------------------------
-- Tracks which SQL migration files have been applied for each extension.
-- extension_name matches ExtensionManifest.name.
-- version is the count of applied migration files (1-indexed).

CREATE TABLE IF NOT EXISTS extension_schema_versions (
    extension_name    TEXT PRIMARY KEY,
    version           INTEGER NOT NULL DEFAULT 0,
    applied_at        REAL NOT NULL,
    migration_file    TEXT,
    extension_version TEXT
);

-- -------------------------------------------------------------------
-- Valid-time (world-time) indexes for thought and edge
-- -------------------------------------------------------------------
-- The valid_from / valid_until columns form a second time axis ("valid
-- time" — when a fact is true in the world) alongside the transaction
-- time recorded by created_at. These indexes back range scans over that
-- axis. valid_until is partial (only non-NULL upper bounds are indexed)
-- because an open upper bound is the common case and incurs no overhead.
-- A fresh-bootstrap database must carry the same indexes as one upgraded
-- in place, so they are declared here as well as in the migration helper.

CREATE INDEX IF NOT EXISTS idx_thought_valid_from ON thought(valid_from);
CREATE INDEX IF NOT EXISTS idx_thought_valid_until ON thought(valid_until)
    WHERE valid_until IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_thought_valid_range ON thought(valid_from, valid_until);

CREATE INDEX IF NOT EXISTS idx_edge_valid_from ON edge(valid_from);
CREATE INDEX IF NOT EXISTS idx_edge_valid_until ON edge(valid_until)
    WHERE valid_until IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_edge_valid_range ON edge(valid_from, valid_until);

-- -------------------------------------------------------------------
-- Hot-path indexes for the core read queries (core-14)
-- -------------------------------------------------------------------
-- These back the equality and sort columns hit on every common read:
--   * idx_edge_to_thought   — get_edges (IN / BOTH direction) and the
--     reflection-consolidation scan filter edge on to_thought_id.
--   * idx_embedding_owner   — get_embedding looks up an embedding by its
--     owner thought; without an index this is a full table scan, and it
--     runs inside three dreaming loops.
--   * idx_thought_updated_cycle - a count over a cycle range reads this
--     narrow index, which is smaller than the composite one below and costs
--     less for it.
--   * idx_thought_type      - the scan for a source within a type reads this
--     narrow index in row order; the composite indexes below visit the table
--     in id order, not in row order.
--   * idx_thought_cycle_id  - list_thoughts orders by updated_cycle, then
--     thought_id, both descending, on every call; this index is read in that
--     order with no sort, and its updated_cycle prefix serves a cycle range.
--     A backward scan serves the ascending order of a MindQL FIND.
--   * idx_thought_type_cycle_id - thought_type equality (the reflection-id
--     scan on every search, list_thoughts filtering) with the same order, so
--     a type-filtered page is read in order whatever the share of the type,
--     with or without a min_cycle / max_cycle range.
--   * idx_thought_type_id   - thought_type equality with thought_id order,
--     the default order of a MindQL FIND.
-- Every key after the leading column is declared DESC up to the id, so a forward
-- scan yields ids descending, the direction of the tiebreak: a sort over another
-- column (priority, a wall time) then reads ids in the order its tiebreak
-- wants and displaces almost no row from its top-N. Each composite index ends
-- with lifecycle_status and expires_at, the filters a listing applies by default
-- (the expiry predicate) or often (a status): SQLite tests them on the index
-- entry, so a row it rejects costs no lookup in the table. Without them a
-- selective status read the table in id order to reject nearly every row.
-- A fresh-bootstrap database must carry the same indexes as one upgraded
-- in place, so they are declared here as well as in the migration helper.
-- The core-14 step created the two narrow indexes and the core-22 step adds
-- the three composite ones.

CREATE INDEX IF NOT EXISTS idx_edge_to_thought ON edge(to_thought_id);
CREATE INDEX IF NOT EXISTS idx_embedding_owner ON embedding(owner_id);
CREATE INDEX IF NOT EXISTS idx_thought_updated_cycle ON thought(updated_cycle);
CREATE INDEX IF NOT EXISTS idx_thought_cycle_id
    ON thought(updated_cycle DESC, thought_id DESC, lifecycle_status, expires_at);
CREATE INDEX IF NOT EXISTS idx_thought_type_cycle_id
    ON thought(thought_type, updated_cycle DESC, thought_id DESC, lifecycle_status, expires_at);
CREATE INDEX IF NOT EXISTS idx_thought_type_id
    ON thought(thought_type, thought_id DESC, lifecycle_status, expires_at);
-- idx_thought_type is created after the composite ones as a safeguard. When two
-- indexes cost the same, SQLite takes the one created last, and the scan for a source
-- within a type reads the table in row order through the narrow index and in id order
-- through a composite one. The composite indexes are wider, so
-- SQLite costs the narrow one lower whatever the order on the builds tested; the order
-- covers a build whose estimate ties. The core-22 step creates it again after the
-- composite ones for the same reason, so a migrated database plans like a fresh one.
CREATE INDEX IF NOT EXISTS idx_thought_type ON thought(thought_type);

-- -------------------------------------------------------------------
-- Composite inbound edge index for edge-type-scoped lookups (core-15)
-- -------------------------------------------------------------------
-- Mirrors idx_edge_type_from on the destination side. Inbound scans that
-- filter on both edge_type and to_thought_id (the CONSOLIDATED_FROM
-- source-resolution query) otherwise seek to_thought_id via
-- idx_edge_to_thought and test edge_type as a per-row residual; this
-- composite lets one seek satisfy both predicates:
--   SELECT ... FROM edge WHERE to_thought_id = ? AND edge_type = ?
-- EXPLAIN QUERY PLAN then reports
--   idx_edge_type_to (edge_type=? AND to_thought_id=?).

CREATE INDEX IF NOT EXISTS idx_edge_type_to ON edge(edge_type, to_thought_id);

-- -------------------------------------------------------------------
-- Action-by-source index for the outcome-score recompute (core-16)
-- -------------------------------------------------------------------
-- The action-outcome recompute resolves a thought's linked actions with
--   SELECT ... FROM action WHERE source_thought_id = ?
-- which, without an index, is a full scan of the action table. This index
-- turns that lookup into a seek so the recompute stays cheap even as the
-- action table grows. EXPLAIN QUERY PLAN then reports
--   SEARCH action USING INDEX idx_action_source_thought (source_thought_id=?).
-- A fresh-bootstrap database must carry the same index as one upgraded in
-- place, so it is declared here as well as in the migration helper.

CREATE INDEX IF NOT EXISTS idx_action_source_thought ON action(source_thought_id);

-- -------------------------------------------------------------------
-- Provenance identity indexes (core-17)
-- -------------------------------------------------------------------
-- JSON expression indexes on the two first-class identity fields of the opt-in
-- provenance sub-model. They make session / actor lookup a seek rather than a
-- full scan:
--   SELECT ... FROM thought WHERE json_extract(provenance,'$.session_id') = ?
-- EXPLAIN QUERY PLAN then reports
--   SEARCH thought USING INDEX idx_thought_prov_session (<expr>=?).
-- The descriptive provenance fields (retrieval_query / instruction_context /
-- retrieval_context_ids) are queryable through the same json_extract filter
-- machinery but are deliberately not indexed. A fresh-bootstrap database must
-- carry the same indexes as one upgraded in place, so they are declared here as
-- well as in the migration helper.

CREATE INDEX IF NOT EXISTS idx_thought_prov_session
    ON thought(json_extract(provenance, '$.session_id'));
CREATE INDEX IF NOT EXISTS idx_thought_prov_actor
    ON thought(json_extract(provenance, '$.actor_id'));

-- Stamp the schema version LAST: only a fully-applied head schema is marked
-- current. A DDL failure above leaves ``user_version = 0`` so the next
-- ``ensure_schema()`` re-runs this idempotent bootstrap rather than skipping
-- every migration against an incomplete schema (postcondition-before-stamp).
PRAGMA user_version = 22;
