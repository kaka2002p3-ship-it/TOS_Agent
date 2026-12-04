"""
Domain Skill 2: `research_kb` (2-Tier Knowledge Retrieval).
  - Tier 1: Queries `wiki_fts` + follows `[[slug]]` linked wiki pages in `linger_memory.db`.
  - Tier 2: Queries existing Hybrid BM25+Vector Book RAG (`app.book_rag.query_books`) with Strict PDF Lock.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from app.book_rag import _format_citation, _format_clean_excerpt, query_books
from app.memory.db_manager import get_wiki_page, init_linger_db, search_wiki_fts
from app.skills.base import BaseSkill


class ResearchKBSkill(BaseSkill):
    """Combines synthesized personal Wiki memory and grounded local textbook RAG."""

    def __init__(self, skill_dir: Path) -> None:
        super().__init__(skill_dir)
        init_linger_db()

    def _query_2tier(
        self,
        query: str,
        top_k: int = 4,
        book_filter: Optional[str] = None,
    ) -> Dict[str, Any]:
        q_text = str(query or "").strip()
        if not q_text:
            raise ValueError("query must not be empty.")

        tier1_hits = search_wiki_fts(q_text, limit=max(1, min(6, int(top_k))))
        seen_slugs = {p["slug"] for p in tier1_hits}
        linked_pages: List[Dict[str, Any]] = []
        for page in tier1_hits:
            for link_slug in page.get("links") or []:
                if link_slug in seen_slugs:
                    continue
                linked = get_wiki_page(link_slug)
                if linked is not None:
                    seen_slugs.add(link_slug)
                    linked_pages.append(linked)
                if len(linked_pages) >= 3:
                    break

        tier2_raw = query_books(
            query=q_text,
            book_filter=str(book_filter or ""),
            top_k=max(1, min(8, int(top_k))),
            use_llm=False,
        )
        book_chunks = []
        citations: List[str] = []
        for ch in tier2_raw.get("chunks") or []:
            cit = _format_citation(ch["book_title"], ch.get("section_title", ""), ch["page_or_section"])
            citations.append(cit)
            book_chunks.append(
                {
                    "book_title": ch["book_title"],
                    "citation": cit,
                    "excerpt": _format_clean_excerpt(ch.get("content", ""), max_len=360),
                    "score": round(float(ch.get("score", 0.0)), 4),
                }
            )

        return {
            "ok": True,
            "query": q_text,
            "tier1_wiki_hits": [
                {"slug": w["slug"], "title": w["title"], "category": w["category"], "links": w["links"], "content_md": w["content_md"][:500]}
                for w in tier1_hits
            ],
            "linked_wiki_pages": [
                {"slug": w["slug"], "title": w["title"], "content_md": w["content_md"][:350]}
                for w in linked_pages
            ],
            "tier2_found": bool(tier2_raw.get("found")),
            "locked_book_title": tier2_raw.get("locked_book_title"),
            "tier2_book_hits": book_chunks,
            "citations": citations,
        }

    def execute(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatch research_kb tools cleanly."""
        args = dict(arguments or {})
        if tool_name == "query_knowledge_2tier":
            return self._query_2tier(
                query=str(args.get("query", "")),
                top_k=int(args.get("top_k", 4)),
                book_filter=args.get("book_filter"),
            )
        raise ValueError(f"Unknown tool '{tool_name}' in skill '{self.name}'.")
