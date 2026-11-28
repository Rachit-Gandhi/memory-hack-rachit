PRAGMA foreign_keys = ON;
-- Overwrite deleted content instead of leaving it in free pages.
PRAGMA secure_delete = ON;

-- All timestamps are UTC, 'YYYY-MM-DDTHH:MM:SSZ', so text order is time order.
-- Convert to local time (messages.utc_offset) for answers and calendar actions.

-- Raw evidence. Message text lives only in message_parts, so redaction has one
-- copy to mask.
CREATE TABLE IF NOT EXISTS messages (
    id              TEXT PRIMARY KEY,
    ts              TEXT NOT NULL CHECK (ts IS strftime('%Y-%m-%dT%H:%M:%SZ', ts)),
    -- Offset of the original timestamp, e.g. '+05:30'.
    utc_offset      TEXT NOT NULL CHECK (utc_offset GLOB '[+-][0-9][0-9]:[0-9][0-9]'),
    type            TEXT NOT NULL CHECK (type IN ('chat', 'event')),
    source          TEXT CHECK (source IN ('inbound', 'user', 'assistant')),
    op              TEXT
);

-- One row per chat turn or event text field (part: e.g. 'turns.0', 'data.body').
-- A forgotten clause is masked in place with a same-length filler, so offsets
-- held by other propositions stay valid.
CREATE TABLE IF NOT EXISTS message_parts (
    id              INTEGER PRIMARY KEY,
    message_id      TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    part            TEXT NOT NULL,
    author_role     TEXT NOT NULL CHECK (author_role IN ('user', 'assistant', 'other')),
    author          TEXT,
    text            TEXT NOT NULL,
    UNIQUE (message_id, part)
);

-- Fallback recall over the (already redacted) raw text. Join on rowid to
-- message_parts to label every hit with its author.
CREATE VIRTUAL TABLE IF NOT EXISTS message_parts_fts USING fts5(
    text, content='message_parts', content_rowid='id'
);
-- Remove old tokens from the index itself on update/delete (SQLite 3.42+).
INSERT INTO message_parts_fts(message_parts_fts, rank) VALUES ('secure-delete', 1);

CREATE TRIGGER IF NOT EXISTS message_parts_ai AFTER INSERT ON message_parts BEGIN
    INSERT INTO message_parts_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS message_parts_ad AFTER DELETE ON message_parts BEGIN
    INSERT INTO message_parts_fts(message_parts_fts, rowid, text)
        VALUES ('delete', old.id, old.text);
END;
CREATE TRIGGER IF NOT EXISTS message_parts_au AFTER UPDATE ON message_parts BEGIN
    INSERT INTO message_parts_fts(message_parts_fts, rowid, text)
        VALUES ('delete', old.id, old.text);
    INSERT INTO message_parts_fts(rowid, text) VALUES (new.id, new.text);
END;

-- Canonical, sourced claims. Values are typed JSON objects rather than prose.
-- valid_from/valid_to describe only when a claim is true in the modeled world;
-- event_start/event_end are when the thing it describes happens (e.g. an
-- appointment). There are deliberately no transaction-time columns.
-- A partial date ('May 2023') is widened in local time to the start or end of
-- that period, converted to UTC, and marked with its precision.
-- A fact slot is (subject, predicate, slot). slot is '' for single-valued
-- predicates; multi-valued ones use one slot per item, set by code. A change is
-- a new row with a higher version. Rows from other sources repeating the same
-- value share the version. The highest version that has started is in force, so
-- forgetting every row of it exposes the previous one. See proposition_versions.
-- Only 'stated', non-conflicting rows have a version.
--
-- Routines (routine_*) keep their LOCAL time and days in object; no occurrence
-- rows are generated. A one-day exception is a separate proposition dated by
-- event_start.
CREATE TABLE IF NOT EXISTS propositions (
    id              TEXT PRIMARY KEY,
    subject         TEXT NOT NULL REFERENCES entities(id),
    predicate       TEXT NOT NULL,
    slot            TEXT NOT NULL DEFAULT '',
    version         INTEGER CHECK (version >= 1),
    object_type     TEXT NOT NULL,
    object          TEXT NOT NULL CHECK (json_valid(object) AND json_type(object) = 'object'),
    valid_from      TEXT CHECK (valid_from IS strftime('%Y-%m-%dT%H:%M:%SZ', valid_from)),
    valid_from_precision TEXT CHECK (valid_from_precision IN ('minute', 'day', 'month', 'year')),
    valid_to        TEXT CHECK (valid_to IS strftime('%Y-%m-%dT%H:%M:%SZ', valid_to)),
    valid_to_precision TEXT CHECK (valid_to_precision IN ('minute', 'day', 'month', 'year')),
    event_start     TEXT CHECK (event_start IS strftime('%Y-%m-%dT%H:%M:%SZ', event_start)),
    event_start_precision TEXT CHECK (event_start_precision IN ('minute', 'day', 'month', 'year')),
    event_end       TEXT CHECK (event_end IS strftime('%Y-%m-%dT%H:%M:%SZ', event_end)),
    event_end_precision TEXT CHECK (event_end_precision IN ('minute', 'day', 'month', 'year')),
    status          TEXT NOT NULL CHECK (status IN (
                        'active', 'retracted', 'expired', 'conflicting'
                    )),
    -- Set on a claim from an untrusted source that challenges a current one. If
    -- the challenged row is forgotten, the claim stays 'conflicting', unlinked.
    conflicts_with  TEXT REFERENCES propositions(id) ON DELETE SET NULL,
    -- How firmly it was said. Only 'stated' facts may replace others.
    certainty       TEXT NOT NULL CHECK (certainty IN (
                        'stated', 'tentative', 'hypothetical'
                    )),
    -- Evidence span: character offsets into one message part, end exclusive.
    message_id      TEXT NOT NULL,
    part            TEXT NOT NULL,
    span_start      INTEGER NOT NULL CHECK (span_start >= 0),
    span_end        INTEGER NOT NULL,
    provenance      TEXT NOT NULL CHECK (json_valid(provenance) AND json_type(provenance) = 'object'),
    asserted_by     TEXT REFERENCES entities(id),
    observed_at     TEXT NOT NULL CHECK (observed_at IS strftime('%Y-%m-%dT%H:%M:%SZ', observed_at)),
    FOREIGN KEY (message_id, part) REFERENCES message_parts(message_id, part),
    CHECK (span_end > span_start),
    CHECK ((version IS NULL) = (certainty <> 'stated' OR status = 'conflicting')),
    CHECK (conflicts_with IS NULL OR (status = 'conflicting' AND conflicts_with <> id)),
    CHECK (valid_from IS NULL OR valid_to IS NULL OR valid_to >= valid_from),
    CHECK (event_start IS NULL OR event_end IS NULL OR event_end >= event_start),
    CHECK ((valid_from IS NULL) = (valid_from_precision IS NULL)),
    CHECK ((valid_to IS NULL) = (valid_to_precision IS NULL)),
    CHECK ((event_start IS NULL) = (event_start_precision IS NULL)),
    CHECK ((event_end IS NULL) = (event_end_precision IS NULL))
);

-- Entity identity is global within this user's memory. Aliases and handles are
-- JSON arrays of strings; attributes of an entity are propositions about it.
CREATE TABLE IF NOT EXISTS entities (
    id              TEXT PRIMARY KEY,
    canonical_name  TEXT NOT NULL,
    kind            TEXT NOT NULL CHECK (kind IN (
                        'person', 'organization', 'place', 'object', 'event', 'other'
                    )),
    aliases         TEXT NOT NULL DEFAULT '[]'
                        CHECK (json_valid(aliases) AND json_type(aliases) = 'array'),
    handles         TEXT NOT NULL DEFAULT '[]'
                        CHECK (json_valid(handles) AND json_type(handles) = 'array'),
    -- The app's own id or key for this object (e.g. an event id or ticket key),
    -- so updates are matched in code.
    external_id     TEXT,
    merged_into     TEXT REFERENCES entities(id),
    CHECK (merged_into IS NULL OR merged_into <> id)
);

-- Who may replace facts about an entity (a ticket, event, doc or person): the
-- user declared it, or the record names them (e.g. organizer or owner). Anyone
-- else's differing claim is stored as 'conflicting'. Trust is removed with the
-- proposition that established it.
CREATE TABLE IF NOT EXISTS trusted_users (
    entity_id       TEXT NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    trusted_id      TEXT NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    proposition_id  TEXT NOT NULL REFERENCES propositions(id) ON DELETE CASCADE,
    PRIMARY KEY (entity_id, trusted_id, proposition_id)
);

-- A proposition may mention multiple entities, with the exact surface form
-- and source span preserved for attribution and grounded recall.
CREATE TABLE IF NOT EXISTS mentions (
    proposition_id  TEXT NOT NULL REFERENCES propositions(id) ON DELETE CASCADE,
    entity_id       TEXT NOT NULL REFERENCES entities(id),
    surface_form    TEXT NOT NULL,
    span            TEXT NOT NULL CHECK (json_valid(span)),
    PRIMARY KEY (proposition_id, entity_id, surface_form, span)
);

-- Cached summaries for quicker answers, refreshed as messages arrive.
-- One per person. Built by code, with the model only as a fallback.
-- REVISIT: if upkeep costs too much, drop both derived_view tables and their
-- triggers. Every view must be linked to all the propositions it was built from.
CREATE TABLE IF NOT EXISTS derived_views (
    id              TEXT PRIMARY KEY,
    entity_id       TEXT NOT NULL UNIQUE REFERENCES entities(id) ON DELETE CASCADE,
    kind            TEXT NOT NULL,
    content         TEXT NOT NULL,
    generated_at    TEXT NOT NULL CHECK (generated_at IS strftime('%Y-%m-%dT%H:%M:%SZ', generated_at))
);

-- Normalized representation of each derived view's built_from proposition ids.
CREATE TABLE IF NOT EXISTS derived_view_propositions (
    derived_view_id TEXT NOT NULL REFERENCES derived_views(id) ON DELETE CASCADE,
    proposition_id  TEXT NOT NULL REFERENCES propositions(id) ON DELETE CASCADE,
    PRIMARY KEY (derived_view_id, proposition_id)
);

-- Forgotten propositions are hard deleted. This records only that a forget was
-- requested: no content, entity, name or hash of what was forgotten.
CREATE TABLE IF NOT EXISTS forget_records (
    id              TEXT PRIMARY KEY,
    message_id      TEXT NOT NULL REFERENCES messages(id),
    created_at      TEXT NOT NULL CHECK (created_at IS strftime('%Y-%m-%dT%H:%M:%SZ', created_at))
);

-- One row per version of a fact. starts_at is when it takes over (NULL: no known
-- start), ends_before when a later version does (NULL: none). Retracted rows do
-- not count. In force at time T:
--   (starts_at IS NULL OR starts_at <= T) AND (ends_before IS NULL OR ends_before > T)
-- then check each proposition's own valid_to.
CREATE VIEW IF NOT EXISTS proposition_versions AS
WITH versions AS (
    SELECT subject, predicate, slot, version,
           -- A stated start date wins; otherwise a change starts when first heard.
           COALESCE(MIN(valid_from),
                    CASE WHEN EXISTS (
                        SELECT 1 FROM propositions AS e
                         WHERE e.subject = p.subject AND e.predicate = p.predicate
                           AND e.slot = p.slot AND e.version < p.version
                           AND e.status <> 'retracted')
                    THEN MIN(observed_at) END) AS starts_at
      FROM propositions AS p
     WHERE version IS NOT NULL AND status <> 'retracted'
     GROUP BY subject, predicate, slot, version
)
SELECT v.*,
       (SELECT MIN(n.starts_at) FROM versions AS n
         WHERE n.subject = v.subject AND n.predicate = v.predicate
           AND n.slot = v.slot AND n.version > v.version) AS ends_before
  FROM versions AS v;

-- All rows sharing a version must assert the same value (canonical JSON).
CREATE TRIGGER IF NOT EXISTS propositions_version_bi BEFORE INSERT ON propositions
WHEN new.version IS NOT NULL AND new.status <> 'retracted' BEGIN
    SELECT RAISE(ABORT, 'version already holds a different value')
     WHERE EXISTS (SELECT 1 FROM propositions
                    WHERE subject = new.subject AND predicate = new.predicate
                      AND slot = new.slot AND version = new.version
                      AND status <> 'retracted' AND object <> new.object);
END;
CREATE TRIGGER IF NOT EXISTS propositions_version_bu
BEFORE UPDATE OF subject, predicate, slot, version, object, status ON propositions
WHEN new.version IS NOT NULL AND new.status <> 'retracted' BEGIN
    SELECT RAISE(ABORT, 'version already holds a different value')
     WHERE EXISTS (SELECT 1 FROM propositions
                    WHERE id <> old.id AND subject = new.subject
                      AND predicate = new.predicate AND slot = new.slot
                      AND version = new.version AND status <> 'retracted'
                      AND object <> new.object);
END;

-- A challenge to a deleted row moves to a repeat of it, if one survives.
CREATE TRIGGER IF NOT EXISTS propositions_conflict_bd BEFORE DELETE ON propositions BEGIN
    UPDATE propositions
       SET conflicts_with = (SELECT id FROM propositions
                              WHERE id <> old.id AND subject = old.subject
                                AND predicate = old.predicate AND slot = old.slot
                                AND version = old.version AND status <> 'retracted'
                              ORDER BY id LIMIT 1)
     WHERE conflicts_with = old.id;
END;

-- Any change to a fact slot (new version, repeat, challenge, edit or forget)
-- deletes every view built from that slot, so outdated or forgotten text never
-- waits for a rebuild.
CREATE TRIGGER IF NOT EXISTS propositions_views_ai AFTER INSERT ON propositions BEGIN
    DELETE FROM derived_views WHERE id IN (
        SELECT d.derived_view_id FROM derived_view_propositions AS d
          JOIN propositions AS p ON p.id = d.proposition_id
         WHERE p.subject = new.subject AND p.predicate = new.predicate
           AND p.slot = new.slot);
END;
CREATE TRIGGER IF NOT EXISTS propositions_views_bd BEFORE DELETE ON propositions BEGIN
    DELETE FROM derived_views WHERE id IN (
        SELECT d.derived_view_id FROM derived_view_propositions AS d
          JOIN propositions AS p ON p.id = d.proposition_id
         WHERE p.subject = old.subject AND p.predicate = old.predicate
           AND p.slot = old.slot);
END;
CREATE TRIGGER IF NOT EXISTS propositions_views_bu
BEFORE UPDATE OF subject, predicate, slot, version, object_type, object, status,
    certainty, valid_from, valid_from_precision, valid_to, valid_to_precision,
    event_start, event_start_precision, event_end, event_end_precision
ON propositions BEGIN
    DELETE FROM derived_views WHERE id IN (
        SELECT d.derived_view_id FROM derived_view_propositions AS d
          JOIN propositions AS p ON p.id = d.proposition_id
         WHERE p.subject = old.subject AND p.predicate = old.predicate
           AND p.slot = old.slot);
    DELETE FROM derived_views WHERE id IN (
        SELECT d.derived_view_id FROM derived_view_propositions AS d
          JOIN propositions AS p ON p.id = d.proposition_id
         WHERE p.subject = new.subject AND p.predicate = new.predicate
           AND p.slot = new.slot);
END;

CREATE INDEX IF NOT EXISTS idx_propositions_subject_status
    ON propositions(subject, status);
CREATE INDEX IF NOT EXISTS idx_propositions_predicate_status
    ON propositions(predicate, status);
CREATE INDEX IF NOT EXISTS idx_propositions_validity
    ON propositions(valid_from, valid_to);
CREATE INDEX IF NOT EXISTS idx_propositions_event_time
    ON propositions(event_start, event_end) WHERE event_start IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_propositions_source
    ON propositions(message_id, part, span_start);
CREATE INDEX IF NOT EXISTS idx_propositions_slot
    ON propositions(subject, predicate, slot, version);
CREATE UNIQUE INDEX IF NOT EXISTS idx_entities_external
    ON entities(kind, external_id) WHERE external_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_propositions_conflicts
    ON propositions(conflicts_with);
CREATE INDEX IF NOT EXISTS idx_trusted_users_proposition
    ON trusted_users(proposition_id);
CREATE INDEX IF NOT EXISTS idx_mentions_entity
    ON mentions(entity_id);
CREATE INDEX IF NOT EXISTS idx_derived_view_propositions_proposition
    ON derived_view_propositions(proposition_id);
