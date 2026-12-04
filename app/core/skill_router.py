"""
Dynamic Skill Router with FTS5 + Accent-Insensitive Keyword Scoring.
Selects AT MOST 2 most relevant domain skills per turn to keep 7B (`tos-v3`)
context lean and tool-calling reliable.
"""

from __future__ import annotations

import importlib
import logging
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.logging_utils import get_logger, log_event
from app.skills.base import BaseSkill, SkillMetadata
from app.wake.config import strip_vietnamese_accents

_LOGGER = get_logger("core.skill_router")
_SKILLS_ROOT = Path(__file__).resolve().parent.parent / "skills"

_ROUTE_STOPWORDS = frozenset(
    {
        "hom", "nay", "qua", "mai", "troi", "dep", "cua", "cho", "toi", "ban",
        "voi", "trong", "cac", "mot", "nhung", "la", "co", "khong", "hay",
        "va", "ve", "tu", "den", "khi", "sau", "truoc", "nay", "kia", "day",
        "nhu", "the", "nao", "gi", "sao", "tai", "duoc", "giup", "lam", "xem",
        "anh", "em", "minh", "nhe", "a", "o", "tai", "vi", "file",
    }
)
MIN_PRIMARY_SKILL_SCORE = 2.0
MIN_SECONDARY_SKILL_SCORE = 3.0

_SKILL_CLASS_MAP = {
    "swe_dev": "SWEDevSkill",
    "research_kb": "ResearchKBSkill",
    "local_data_ops": "LocalDataOpsSkill",
    "project_orchestrator": "ProjectOrchestratorSkill",
    "info_digest": "InfoDigestSkill",
}


class SkillRouter:
    """Discovers `app/skills/*/skill.yaml`, indexes with SQLite FTS5, and routes queries to <= 2 skills."""

    def __init__(self, skills_root: Optional[Path] = None) -> None:
        self.skills_root = (skills_root or _SKILLS_ROOT).resolve()
        self._skills: Dict[str, BaseSkill] = {}
        self._fts_conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._fts_lock = threading.RLock()
        self._discover_and_index()

    def _discover_and_index(self) -> None:
        with self._fts_lock:
            self._fts_conn.execute("DROP TABLE IF EXISTS skill_fts")
            self._fts_conn.execute(
                "CREATE VIRTUAL TABLE skill_fts USING fts5(name, triggers, description, tokenize='unicode61')"
            )
            for subdir in sorted(self.skills_root.iterdir()):
                if not subdir.is_dir():
                    continue
                manifest = subdir / "skill.yaml"
                handler_py = subdir / "handler.py"
                if not manifest.is_file() or not handler_py.is_file():
                    continue
                skill_name = subdir.name
                try:
                    mod = importlib.import_module(f"app.skills.{skill_name}.handler")
                    cls_name = _SKILL_CLASS_MAP.get(skill_name)
                    skill_cls = getattr(mod, cls_name) if cls_name and hasattr(mod, cls_name) else None
                    if skill_cls is None:
                        for obj in mod.__dict__.values():
                            if isinstance(obj, type) and issubclass(obj, BaseSkill) and obj is not BaseSkill:
                                skill_cls = obj
                                break
                    if skill_cls is None:
                        continue
                    instance: BaseSkill = skill_cls(subdir)
                    self._skills[instance.name] = instance
                    norm_triggers = " ".join(
                        strip_vietnamese_accents(t) + " " + t for t in instance.metadata.triggers
                    )
                    norm_desc = strip_vietnamese_accents(instance.metadata.description) + " " + instance.metadata.description
                    self._fts_conn.execute(
                        "INSERT INTO skill_fts(name, triggers, description) VALUES (?, ?, ?)",
                        (instance.name, norm_triggers, norm_desc),
                    )
                except Exception as exc:
                    log_event(_LOGGER, logging.WARNING, "skill_load_failed", skill=skill_name, error=exc)
            self._fts_conn.commit()

    def list_skills(self) -> List[SkillMetadata]:
        """Return metadata for all loaded domain skills."""
        return [s.metadata for s in self._skills.values()]

    def get_skill(self, skill_name: str) -> Optional[BaseSkill]:
        """Return loaded BaseSkill instance by name."""
        return self._skills.get(str(skill_name or "").strip())

    def route(self, query: str, max_skills: int = 2) -> List[SkillMetadata]:
        """
        Select up to `min(2, max_skills)` most relevant domain skills for `query`.
        Uses SQLite FTS5 BM25 on meaningful non-stopword tokens combined with
        accent-stripped trigger matching and relevance thresholds to avoid false-positive noise.
        """
        cap = max(1, min(2, int(max_skills)))
        norm_q = strip_vietnamese_accents(query)
        raw_tokens = [tok for tok in re.findall(r"[a-z0-9_]+", norm_q) if len(tok) >= 2]
        q_tokens = [tok for tok in raw_tokens if tok not in _ROUTE_STOPWORDS]
        scores: Dict[str, float] = {name: 0.0 for name in self._skills}

        if q_tokens:
            fts_expr = " OR ".join(f'"{t}"' for t in q_tokens[:10])
            with self._fts_lock:
                try:
                    rows = self._fts_conn.execute(
                        "SELECT name, bm25(skill_fts) AS rank FROM skill_fts WHERE skill_fts MATCH ?",
                        (fts_expr,),
                    ).fetchall()
                    for name, rank in rows:
                        if name in scores:
                            # Higher specificity for closer BM25 rank matches
                            scores[name] += max(0.8, 3.0 - min(2.0, abs(float(rank))))
                except sqlite3.OperationalError:
                    pass

        for name, skill in self._skills.items():
            for trig in skill.metadata.triggers:
                t_norm = strip_vietnamese_accents(trig)
                if not t_norm:
                    continue
                if " " in t_norm:
                    if t_norm in norm_q:
                        scores[name] += 4.5
                elif re.search(rf"\b{re.escape(t_norm)}\b", norm_q):
                    scores[name] += 3.0

        ranked: List[Tuple[float, str]] = [
            (sc, name) for name, sc in scores.items() if sc >= MIN_PRIMARY_SKILL_SCORE
        ]
        ranked.sort(key=lambda item: (-item[0], item[1]))
        if not ranked:
            return []

        top_score = ranked[0][0]
        selected: List[SkillMetadata] = [self._skills[ranked[0][1]].metadata]
        if cap > 1 and len(ranked) > 1:
            sec_score, sec_name = ranked[1]
            if sec_score >= MIN_SECONDARY_SKILL_SCORE and sec_score >= (0.55 * top_score):
                selected.append(self._skills[sec_name].metadata)
        return selected

    def build_compact_tool_prompt(self, query: str, max_skills: int = 2) -> str:
        """Build a concise tool-hint string covering AT MOST 2 routed skills."""
        selected = self.route(query, max_skills=max_skills)
        if not selected:
            return ""
        lines = ["Kỹ năng khả dụng (tối đa 2 skill phù hợp nhất):"]
        for meta in selected[:2]:
            skill = self._skills[meta.name]
            compact = skill.get_compact_schema()
            tool_names = ", ".join(t["name"] for t in compact["tools"])
            lines.append(f"- {meta.name}: {meta.description} | Tools: [{tool_names}]")
        return "\n".join(lines)

    def execute_skill_tool(
        self,
        skill_name: str,
        tool_name: str,
        arguments: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Validate and execute a tool on a discovered skill handler."""
        skill = self.get_skill(skill_name)
        if skill is None:
            raise KeyError(f"Skill '{skill_name}' not found.")
        return skill.execute(tool_name=tool_name, arguments=arguments)


_GLOBAL_ROUTER: Optional[SkillRouter] = None
_ROUTER_LOCK = threading.Lock()


def get_skill_router() -> SkillRouter:
    """Return process-wide SkillRouter singleton."""
    global _GLOBAL_ROUTER
    if _GLOBAL_ROUTER is None:
        with _ROUTER_LOCK:
            if _GLOBAL_ROUTER is None:
                _GLOBAL_ROUTER = SkillRouter()
    return _GLOBAL_ROUTER
