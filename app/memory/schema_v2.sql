-- TOS_Agent v3.2 Linger Memory Schema (SQLite WAL + FTS5)
-- Safe idempotent migration applied on startup via db_manager.init_linger_db().

CREATE TABLE IF NOT EXISTS wiki_pages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    slug TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'general',
    content_md TEXT NOT NULL,
    links_json TEXT NOT NULL DEFAULT '[]',
    source_refs_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS wiki_fts USING fts5(
    slug,
    title,
    content_md,
    category,
    content='wiki_pages',
    content_rowid='id',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS wiki_pages_ai AFTER INSERT ON wiki_pages BEGIN
    INSERT INTO wiki_fts(rowid, slug, title, content_md, category)
    VALUES (new.id, new.slug, new.title, new.content_md, new.category);
END;

CREATE TRIGGER IF NOT EXISTS wiki_pages_ad AFTER DELETE ON wiki_pages BEGIN
    INSERT INTO wiki_fts(wiki_fts, rowid, slug, title, content_md, category)
    VALUES ('delete', old.id, old.slug, old.title, old.content_md, old.category);
END;

CREATE TRIGGER IF NOT EXISTS wiki_pages_au AFTER UPDATE ON wiki_pages BEGIN
    INSERT INTO wiki_fts(wiki_fts, rowid, slug, title, content_md, category)
    VALUES ('delete', old.id, old.slug, old.title, old.content_md, old.category);
    INSERT INTO wiki_fts(rowid, slug, title, content_md, category)
    VALUES (new.id, new.slug, new.title, new.content_md, new.category);
END;

CREATE TABLE IF NOT EXISTS behavioral_rules (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    rule_key TEXT NOT NULL UNIQUE,
    rule_text TEXT NOT NULL,
    source_type TEXT NOT NULL CHECK(source_type IN ('implicit_pushback', 'implicit_expedite', 'direct')),
    confidence REAL NOT NULL DEFAULT 0.7,
    active INTEGER NOT NULL DEFAULT 1,
    hit_count INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS interaction_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT,
    event_type TEXT NOT NULL,
    topic_key TEXT NOT NULL,
    summary TEXT NOT NULL,
    user_reaction TEXT NOT NULL DEFAULT 'neutral' CHECK(user_reaction IN ('accepted', 'rejected', 'ignored', 'expedited', 'neutral')),
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS background_tasks (
    task_id TEXT PRIMARY KEY,
    plan_id TEXT NOT NULL,
    role TEXT NOT NULL,
    title TEXT NOT NULL,
    objective TEXT NOT NULL,
    priority INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'pending',
    payload_json TEXT NOT NULL DEFAULT '{}',
    result_json TEXT,
    error_text TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS approval_tickets (
    ticket_id TEXT PRIMARY KEY,
    action_type TEXT NOT NULL,
    summary TEXT NOT NULL,
    target_path TEXT,
    diff_preview TEXT,
    payload_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending', 'approved', 'rejected', 'expired')),
    created_at TEXT NOT NULL,
    resolved_at TEXT,
    reviewer_note TEXT
);

CREATE INDEX IF NOT EXISTS idx_interaction_logs_topic_reaction
    ON interaction_logs(topic_key, user_reaction);

CREATE INDEX IF NOT EXISTS idx_behavioral_rules_active_conf
    ON behavioral_rules(active, confidence DESC);

CREATE INDEX IF NOT EXISTS idx_background_tasks_status_prio
    ON background_tasks(status, priority);

CREATE INDEX IF NOT EXISTS idx_approval_tickets_status
    ON approval_tickets(status);
