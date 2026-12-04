"""
Domain Skill 5: `info_digest` (Periodic Sleep Digest Compiler, Priority 2).
Gathers upcoming schedule events, `workspace/team.md` milestones, and recent
interaction signals, filters out topics suppressed by `DreamingEngine` pushback
rules, and publishes a Markdown digest into `wiki_pages` (`category="digest"`).
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

from app.core.scheduler import PRIORITY_SLEEP_BACKGROUND, get_ollama_scheduler
from app.logging_utils import get_logger, log_event
from app.memory.db_manager import init_linger_db, list_recent_interactions, upsert_wiki_page
from app.memory.dreaming import DreamingEngine
from app.skills.base import BaseSkill
from app.sleep.sandbox import load_schedule_data

_LOGGER = get_logger("skills.info_digest")
_VN_TZ = timezone(timedelta(hours=7))


class InfoDigestSkill(BaseSkill):
    """Sleep-phase noise-filtered daily digest publisher."""

    def __init__(self, skill_dir: Path) -> None:
        super().__init__(skill_dir)
        init_linger_db()

    def _compile_digest(self, max_items: int = 10) -> Dict[str, Any]:
        scheduler = get_ollama_scheduler()
        if scheduler.yield_if_high_priority(PRIORITY_SLEEP_BACKGROUND):
            return {"ok": False, "yielded": True, "reason": "High-priority user chat waiting."}

        dreaming = DreamingEngine()
        suppressed = dreaming.get_suppressed_topics()
        limit = max(1, min(30, int(max_items)))
        today = datetime.now(_VN_TZ).strftime("%Y-%m-%d")

        digest_sections: List[str] = [f"# Bản tin Tổng hợp Pha Ngủ ({today})", ""]
        filtered_out: List[str] = []

        if "schedule" not in suppressed and "lich_hoc" not in suppressed:
            schedule_rows = [
                r for r in load_schedule_data() if str(r.get("ngay_hoc") or "") >= today
            ][:limit]
            digest_sections.append("## 1. Lịch học sắp tới")
            if schedule_rows:
                for row in schedule_rows:
                    mon = str(row.get("mon_hoc") or row.get("mon") or "Môn học").strip()
                    gio = str(row.get("thoi_gian") or row.get("gio") or "").strip()
                    phong = str(row.get("phong_hoc") or row.get("phong") or "").strip()
                    meta = ", ".join(part for part in (gio, phong) if part)
                    digest_sections.append(
                        f"- {row.get('ngay_hoc_vn', row.get('ngay_hoc', ''))}: "
                        f"**{mon}**" + (f" ({meta})" if meta else "")
                    )
            else:
                digest_sections.append("- Không có lịch học mới sắp tới.")
            digest_sections.append("")
        else:
            filtered_out.append("schedule")

        from app.core.orchestrator import TeamOrchestrator

        if "team_plan" not in suppressed:
            plan = TeamOrchestrator().load_plan()
            digest_sections.append("## 2. Tiến độ Team Workspace ([[team-workspace]])")
            if plan.tasks:
                for t in plan.tasks[:limit]:
                    digest_sections.append(f"- `{t.task_id}` [{t.status.value}] **{t.role.value}**: {t.title}")
            else:
                digest_sections.append("- Chưa có task chạy ngầm đang mở.")
            digest_sections.append("")
        else:
            filtered_out.append("team_plan")

        interactions = list_recent_interactions(limit=limit)
        digest_sections.append("## 3. Tín hiệu tương tác gần đây")
        kept_interactions = 0
        for item in interactions:
            topic = str(item.get("topic_key") or "general")
            if topic in suppressed:
                filtered_out.append(topic)
                continue
            digest_sections.append(
                f"- `{topic}` ({item.get('user_reaction', 'neutral')}): {item.get('summary', '')}"
            )
            kept_interactions += 1
        if kept_interactions == 0:
            digest_sections.append("- Không có mục tương tác mới nào sau khi lọc nhiễu.")

        slug = f"digest-{today}"
        page = upsert_wiki_page(
            slug=slug,
            title=f"Bản tin Tổng hợp Ngày {today}",
            content_md="\n".join(digest_sections),
            category="digest",
            links=["team-workspace", f"daily-synthesis-{today}"],
            source_refs=["skill:info_digest"],
        )
        log_event(
            _LOGGER,
            logging.INFO,
            "info_digest_compiled",
            slug=slug,
            suppressed_count=len(filtered_out),
        )
        return {
            "ok": True,
            "slug": page["slug"],
            "title": page["title"],
            "category": page["category"],
            "filtered_topics": sorted(set(filtered_out)),
            "page": page,
        }

    def execute(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatch info_digest tools cleanly."""
        args = dict(arguments or {})
        if tool_name == "compile_sleep_digest":
            return self._compile_digest(max_items=int(args.get("max_items", 10)))
        raise ValueError(f"Unknown tool '{tool_name}' in skill '{self.name}'.")
