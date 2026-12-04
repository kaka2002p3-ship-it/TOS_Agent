"""
Wiki Synthesizer Worker (Pha Sleep, Priority 2):
Compiles recent conversations and interaction logs into structured `wiki_pages`
with internal `[[slug]]` cross-links indexed automatically by `wiki_fts`.
Supports fast deterministic offline synthesis as well as optional Priority 2 Ollama synthesis.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

from app.core.scheduler import PRIORITY_SLEEP_BACKGROUND, get_ollama_scheduler
from app.logging_utils import get_logger, log_event
from app.memory.db_manager import init_linger_db, list_recent_interactions, upsert_wiki_page
from app.security import mask_sensitive_data
from app.session_store import get_conversation_messages, list_conversations

_LOGGER = get_logger("memory.wiki_synthesizer")
_VN_TZ = timezone(timedelta(hours=7))


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", str(text or "").strip().lower()).strip("-")
    return cleaned[:64] or "daily-notes"


class WikiSynthesizer:
    """Sleep-phase knowledge distiller updating interconnected Markdown Wiki pages."""

    def __init__(self) -> None:
        init_linger_db()

    def synthesize_recent(self, use_llm: bool = False, max_conversations: int = 5) -> Dict[str, Any]:
        """
        Distill recent conversations and interaction logs into `wiki_pages`.
        Respects Priority 0 chat via `scheduler.yield_if_high_priority(PRIORITY_SLEEP_BACKGROUND)`.
        """
        scheduler = get_ollama_scheduler()
        if scheduler.yield_if_high_priority(PRIORITY_SLEEP_BACKGROUND):
            return {"status": "yielded_to_high_priority", "pages_written": 0, "pages": []}

        today = datetime.now(_VN_TZ).strftime("%Y-%m-%d")
        convs = list_conversations(limit=max_conversations)
        interactions = list_recent_interactions(limit=25)
        written_pages: List[Dict[str, Any]] = []

        overview_links: List[str] = []
        bullet_lines: List[str] = []

        for c in convs[:max_conversations]:
            if scheduler.yield_if_high_priority(PRIORITY_SLEEP_BACKGROUND):
                break
            title = mask_sensitive_data(str(c.get("title") or "Hội thoại gần đây").strip())
            conv_id = str(c.get("conversation_id") or "")
            slug = _slugify(f"topic-{conv_id or title}")
            overview_links.append(slug)

            turn_lines: List[str] = []
            conv_detail = get_conversation_messages(conv_id, limit=12) if conv_id else None
            raw_msgs = conv_detail.get("messages", []) if isinstance(conv_detail, dict) else []
            for idx, msg_row in enumerate(raw_msgs[-6:], start=1):
                q_txt = mask_sensitive_data(str(msg_row.get("query") or "").strip())[:220]
                a_txt = mask_sensitive_data(str(msg_row.get("reply") or "").strip())[:320]
                if q_txt or a_txt:
                    turn_lines.append(f"- **Lượt {idx} — Hỏi:** {q_txt}")
                    if a_txt:
                        turn_lines.append(f"  - **Đáp:** {a_txt}")

            first_q = mask_sensitive_data(str(raw_msgs[0].get("query") or "").strip())[:100] if raw_msgs else ""
            summary_hint = f" — `{first_q}`" if first_q else ""
            bullet_lines.append(
                f"- [[{slug}]]: {title} ({len(raw_msgs)} lượt{summary_hint}, cập nhật `{c.get('updated_at', today)}`)"
            )

            turns_section = (
                "## Nội dung hội thoại trích xuất\n" + "\n".join(turn_lines)
                if turn_lines
                else "Chưa ghi nhận lượt hỏi/đáp chi tiết trong phiên hội thoại này."
            )
            content_md = (
                f"# {title}\n\n"
                f"- **Conversation ID:** `{conv_id}`\n"
                f"- **Updated:** `{c.get('updated_at', today)}`\n"
                f"- **Số lượt trích xuất:** {len(raw_msgs)}\n"
                f"- **Liên kết:** [[daily-synthesis-{today}]] [[team-workspace]]\n\n"
                f"{turns_section}\n\n"
                f"Trang tri thức được tổng hợp tự động trong Pha Ngủ để phục vụ truy xuất 2 tầng (`research_kb`).\n"
            )
            page = upsert_wiki_page(
                slug=slug,
                title=title,
                content_md=content_md,
                category="conversation",
                links=[f"daily-synthesis-{today}", "team-workspace"],
                source_refs=[f"conv:{conv_id}"],
            )
            written_pages.append(page)

        if interactions:
            for item in interactions[:8]:
                t_key = str(item.get("topic_key") or "general")
                bullet_lines.append(
                    f"- Interaction `{t_key}` ({item.get('user_reaction', 'neutral')}): "
                    f"{mask_sensitive_data(str(item.get('summary') or ''))[:140]}"
                )

        if use_llm and bullet_lines and not scheduler.yield_if_high_priority(PRIORITY_SLEEP_BACKGROUND):
            try:
                from app.wake.tutor_synthesis import _call_ollama_chat

                summary_prompt = (
                    "Tóm tắt ngắn gọn bằng tiếng Việt (tối đa 5 gạch đầu dòng) các hoạt động gần đây sau:\n"
                    + "\n".join(bullet_lines[:10])
                )
                llm_out = _call_ollama_chat(
                    messages=[{"role": "user", "content": summary_prompt}],
                    temperature=0.1,
                    timeout=12.0,
                    priority=PRIORITY_SLEEP_BACKGROUND,
                )
                if llm_out:
                    bullet_lines.append("\n## Tóm tắt LLM (Priority 2)\n" + mask_sensitive_data(llm_out.strip()))
            except Exception as exc:
                log_event(_LOGGER, logging.WARNING, "wiki_llm_synthesis_fallback", error=exc)

        daily_slug = f"daily-synthesis-{today}"
        daily_md = (
            f"# Tổng hợp Tri thức Ngày {today}\n\n"
            + ("\n".join(bullet_lines) if bullet_lines else "- Chưa có tương tác mới cần tổng hợp.")
            + "\n\nXem thêm: [[team-workspace]]\n"
        )
        daily_page = upsert_wiki_page(
            slug=daily_slug,
            title=f"Tổng hợp Tri thức Ngày {today}",
            content_md=daily_md,
            category="daily",
            links=[*overview_links, "team-workspace"],
            source_refs=["sleep:wiki_synthesizer"],
        )
        written_pages.append(daily_page)

        log_event(_LOGGER, logging.INFO, "wiki_synthesis_completed", pages_written=len(written_pages))
        return {
            "status": "completed",
            "pages_written": len(written_pages),
            "pages": written_pages,
        }
