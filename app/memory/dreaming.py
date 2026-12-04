"""
Dreaming Engine (Implicit & Direct Reinforcement -> Behavioral Rules):
Learns user preferences cleanly from interaction_logs without fine-tuning the 7B model:
  - Implicit pushback: >= 2 rejected/ignored events on a topic -> suppress unsolicited notices
  - Implicit expedite: >= 2 expedited events on a topic -> prioritize concise/direct answers
  - Direct preference: explicit user instruction -> immediate high-confidence rule
Provides `get_active_rules_prompt(max_rules=10)` (< 300 tokens) for Wake System-2 prompts.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from app.logging_utils import get_logger, log_event
from app.memory.db_manager import (
    init_linger_db,
    list_behavioral_rules,
    list_recent_interactions,
    log_interaction_event,
    upsert_behavioral_rule,
)

_LOGGER = get_logger("memory.dreaming")


class DreamingEngine:
    """Reinforcement-based behavioral rule synthesizer running in Sleep / on reaction."""

    def __init__(self) -> None:
        init_linger_db()

    def record_interaction(
        self,
        event_type: str,
        topic_key: str,
        summary: str,
        user_reaction: str = "neutral",
        conversation_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Log a user interaction or proactive reaction into interaction_logs."""
        return log_interaction_event(
            event_type=event_type,
            topic_key=topic_key,
            summary=summary,
            user_reaction=user_reaction,
            conversation_id=conversation_id,
            metadata=metadata,
        )

    def record_direct_preference(
        self,
        rule_key: str,
        rule_text: str,
        confidence: float = 0.98,
    ) -> Dict[str, Any]:
        """Persist an explicit user instruction directly as a high-confidence rule."""
        rule = upsert_behavioral_rule(
            rule_key=f"direct_{rule_key}" if not rule_key.startswith("direct_") else rule_key,
            rule_text=rule_text,
            source_type="direct",
            confidence=confidence,
            active=True,
        )
        log_event(_LOGGER, logging.INFO, "dreaming_direct_rule_saved", rule_key=rule["rule_key"])
        return rule

    def consolidate_behavioral_rules(
        self,
        min_signals: int = 2,
        window_hours: Optional[int] = 24,
    ) -> Dict[str, Any]:
        """
        Scan recent interaction_logs within `window_hours` (default 24h) to promote
        repeated pushback/expedite signals and decay suppressed rules when accepted signals dominate.
        """
        logs = list_recent_interactions(limit=250)
        cutoff: Optional[datetime] = None
        if window_hours is not None and window_hours > 0:
            cutoff = datetime.now(timezone.utc) - timedelta(hours=int(window_hours))

        pushback_counts: Dict[str, int] = defaultdict(int)
        expedite_counts: Dict[str, int] = defaultdict(int)
        accepted_counts: Dict[str, int] = defaultdict(int)
        scanned = 0

        for row in logs:
            if cutoff is not None:
                raw_ts = str(row.get("created_at") or "").strip()
                try:
                    dt = datetime.fromisoformat(raw_ts)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    if dt < cutoff:
                        continue
                except ValueError:
                    pass
            scanned += 1
            topic = str(row.get("topic_key") or "").strip()
            reaction = str(row.get("user_reaction") or "").strip().lower()
            if not topic:
                continue
            if reaction in {"rejected", "ignored"}:
                pushback_counts[topic] += 1
            elif reaction == "expedited":
                expedite_counts[topic] += 1
            elif reaction == "accepted":
                accepted_counts[topic] += 1

        created_or_updated: List[Dict[str, Any]] = []
        threshold = max(1, int(min_signals))
        existing_rules = {r["rule_key"]: r for r in list_behavioral_rules(active_only=True, limit=50)}

        for topic, cnt in pushback_counts.items():
            if cnt >= threshold and accepted_counts[topic] <= cnt:
                conf = min(0.95, 0.70 + 0.05 * cnt)
                rule = upsert_behavioral_rule(
                    rule_key=f"pushback_{topic}",
                    rule_text=(
                        f"Không tự động làm phiền hoặc gửi thông báo lặp về chủ đề '{topic}' "
                        f"trừ khi người dùng chủ động hỏi."
                    ),
                    source_type="implicit_pushback",
                    confidence=conf,
                    active=True,
                )
                created_or_updated.append(rule)

        # Decay / deactivate stale pushback rule when user repeatedly accepts the topic
        for topic, acc_cnt in accepted_counts.items():
            p_key = f"pushback_{topic}"
            if p_key in existing_rules and acc_cnt >= threshold and acc_cnt > pushback_counts[topic]:
                deactivated = upsert_behavioral_rule(
                    rule_key=p_key,
                    rule_text=existing_rules[p_key]["rule_text"],
                    source_type="implicit_pushback",
                    confidence=0.3,
                    active=False,
                )
                created_or_updated.append(deactivated)

        for topic, cnt in expedite_counts.items():
            if cnt >= threshold:
                conf = min(0.95, 0.72 + 0.05 * cnt)
                rule = upsert_behavioral_rule(
                    rule_key=f"expedite_{topic}",
                    rule_text=(
                        f"Ưu tiên xử lý sớm, trả lời súc tích và đi thẳng vào kết quả cho chủ đề '{topic}'."
                    ),
                    source_type="implicit_expedite",
                    confidence=conf,
                    active=True,
                )
                created_or_updated.append(rule)

        log_event(
            _LOGGER,
            logging.INFO,
            "dreaming_consolidation_complete",
            scanned_logs=scanned,
            rules_updated=len(created_or_updated),
        )
        return {
            "scanned_logs": scanned,
            "rules_updated": len(created_or_updated),
            "rules": created_or_updated,
        }

    def get_suppressed_topics(self) -> set[str]:
        """Return topic_keys suppressed by active implicit_pushback rules."""
        suppressed: set[str] = set()
        for rule in list_behavioral_rules(active_only=True, limit=50):
            if rule.get("source_type") == "implicit_pushback":
                key = str(rule.get("rule_key") or "")
                if key.startswith("pushback_"):
                    suppressed.add(key[len("pushback_") :])
        return suppressed

    def get_active_rules_prompt(self, max_rules: int = 10, max_chars: int = 900) -> str:
        """
        Return a compact (< 300 tokens) behavioral rules addendum for Wake System-2 prompts.
        Returns empty string safely if no rules exist.
        """
        try:
            rules = list_behavioral_rules(active_only=True, limit=max_rules)
        except Exception as exc:
            log_event(_LOGGER, logging.WARNING, "dreaming_rules_read_failed", error=exc)
            return ""
        if not rules:
            return ""

        lines = ["\nLuật hành vi cá nhân hóa (bắt buộc tuân thủ):"]
        total_len = len(lines[0])
        for r in rules[:max_rules]:
            item = f"- {r['rule_text']}"
            if total_len + len(item) + 1 > max_chars:
                break
            lines.append(item)
            total_len += len(item) + 1
        return "\n".join(lines) if len(lines) > 1 else ""
