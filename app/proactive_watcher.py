"""
AnotherMe Proactive Watcher (Priority 2 Background Observer):
Monitors local signals (pending team.md tasks, awaiting ApprovalTickets, upcoming
schedule classes) without touching GPU VRAM, filters noisy alerts via `DreamingEngine`
behavioral rules, and logs structured proactive notices into `interaction_logs`.
Kept separate from `app/proactive.py` (Daily Briefing + Telegram bridge).
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Set, Tuple

from app.contracts.agent_contracts import TaskStatus
from app.core.approval_queue import ApprovalQueue
from app.core.event_bus import get_event_bus
from app.core.orchestrator import TeamOrchestrator
from app.core.scheduler import PRIORITY_SLEEP_BACKGROUND, get_ollama_scheduler
from app.logging_utils import get_logger, log_event
from app.memory.db_manager import init_linger_db, list_recent_interactions
from app.memory.dreaming import DreamingEngine
from app.sleep.sandbox import load_schedule_data

_LOGGER = get_logger("proactive_watcher")
_VN_TZ = timezone(timedelta(hours=7))


def _created_on_vn_date(created_at: Any, target_date: str) -> bool:
    raw = str(created_at or "").strip()
    if not raw:
        return True
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(_VN_TZ).strftime("%Y-%m-%d") == target_date
    except ValueError:
        return raw.startswith(target_date)


class AnotherMeWatcher:
    """Priority-2 proactive watcher obeying DreamingEngine pushback/expedite rules."""

    def __init__(self) -> None:
        init_linger_db()

    def run_watch_cycle(self) -> Dict[str, Any]:
        """
        Inspect local approvals, `workspace/team.md` pending tasks, and upcoming
        schedule events; suppress topics marked by `implicit_pushback` rules
        and deduplicate identical notices within the same UTC+7 day.
        """
        scheduler = get_ollama_scheduler()
        if scheduler.yield_if_high_priority(PRIORITY_SLEEP_BACKGROUND):
            return {"status": "yielded", "notices": [], "suppressed_topics": []}

        dreaming = DreamingEngine()
        suppressed = dreaming.get_suppressed_topics()
        today_vn = datetime.now(_VN_TZ).strftime("%Y-%m-%d")
        recent_logs = list_recent_interactions(limit=40)
        seen_today: Set[Tuple[str, str]] = {
            (str(row.get("topic_key") or ""), str(row.get("summary") or ""))
            for row in recent_logs
            if row.get("event_type") == "proactive_notice" and _created_on_vn_date(row.get("created_at"), today_vn)
        }
        notices: List[Dict[str, Any]] = []
        skipped_topics: List[str] = []

        def _emit_notice(topic_key: str, msg: str) -> None:
            dedup_key = (topic_key, msg)
            if dedup_key in seen_today:
                return
            seen_today.add(dedup_key)
            log_row = dreaming.record_interaction(
                event_type="proactive_notice",
                topic_key=topic_key,
                summary=msg,
                user_reaction="neutral",
            )
            payload = {"topic_key": topic_key, "message": msg, "log_id": log_row["id"]}
            notices.append(payload)
            get_event_bus().publish({"event_type": "proactive_notice", **payload})

        if "approvals" not in suppressed:
            pending_tickets = ApprovalQueue().list_pending(limit=10)
            if pending_tickets:
                msg = f"Có {len(pending_tickets)} yêu cầu phê duyệt đang chờ xác nhận (mới nhất: {pending_tickets[0].ticket_id})."
                _emit_notice("approvals", msg)
        else:
            skipped_topics.append("approvals")

        if "team_plan" not in suppressed:
            plan = TeamOrchestrator().load_plan()
            pending_tasks = [t for t in plan.tasks if t.status == TaskStatus.PENDING]
            if pending_tasks:
                msg = f"Kế hoạch '{plan.plan_id}' còn {len(pending_tasks)} tác vụ nền đang chờ xử lý."
                _emit_notice("team_plan", msg)
        else:
            skipped_topics.append("team_plan")

        if "schedule" not in suppressed and "lich_hoc" not in suppressed:
            upcoming = [r for r in load_schedule_data() if str(r.get("ngay_hoc") or "") == today_vn]
            if upcoming:
                class_parts: List[str] = []
                for row in upcoming:
                    mon = str(row.get("mon_hoc") or row.get("mon") or "Môn học").strip()
                    gio = str(row.get("thoi_gian") or row.get("gio") or "").strip()
                    phong = str(row.get("phong_hoc") or row.get("phong") or "").strip()
                    detail = ", ".join(part for part in (gio, f"phòng {phong}" if phong else "") if part)
                    class_parts.append(f"{mon} ({detail})" if detail else mon)
                msg = f"Hôm nay ({today_vn}) bạn có {len(upcoming)} buổi học: " + "; ".join(class_parts) + "."
                _emit_notice("schedule", msg)
        else:
            skipped_topics.append("schedule")

        log_event(
            _LOGGER,
            logging.INFO,
            "another_me_watch_cycle_done",
            notices_count=len(notices),
            suppressed_count=len(skipped_topics),
        )
        return {
            "status": "completed",
            "notices": notices,
            "suppressed_topics": sorted(set(skipped_topics)),
        }
