"""Linger Memory subsystem exports: SQLite FTS5 manager, DreamingEngine, WikiSynthesizer."""

from app.memory.db_manager import (
    close_linger_connections,
    get_linger_db_path,
    get_wiki_page,
    init_linger_db,
    list_background_tasks,
    list_behavioral_rules,
    list_recent_interactions,
    list_wiki_pages,
    log_interaction_event,
    search_wiki_fts,
    upsert_background_task,
    upsert_behavioral_rule,
    upsert_wiki_page,
)
from app.memory.dreaming import DreamingEngine
from app.memory.wiki_synthesizer import WikiSynthesizer

__all__ = [
    "DreamingEngine",
    "WikiSynthesizer",
    "close_linger_connections",
    "get_linger_db_path",
    "get_wiki_page",
    "init_linger_db",
    "list_background_tasks",
    "list_behavioral_rules",
    "list_recent_interactions",
    "list_wiki_pages",
    "log_interaction_event",
    "search_wiki_fts",
    "upsert_background_task",
    "upsert_behavioral_rule",
    "upsert_wiki_page",
]
