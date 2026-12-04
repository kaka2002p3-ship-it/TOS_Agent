"""
Team Orchestrator (Task Delegation + `workspace/team.md` Bidirectional Sync).
Decomposes multi-step user goals into `TaskContract` rows in SQLite `background_tasks`
and `workspace/team.md`, then executes background steps at Priority 1 (`PRIORITY_SUBAGENT`)
while respecting Priority 0 user chat preemption.
"""

from __future__ import annotations

import json
import logging
import os
import re
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.contracts.agent_contracts import SubAgentRole, TaskContract, TaskStatus, TeamPlanState
from app.core.scheduler import PRIORITY_SUBAGENT, get_ollama_scheduler
from app.core.skill_router import get_skill_router
from app.logging_utils import get_logger, log_event
from app.memory.db_manager import init_linger_db, upsert_background_task, upsert_wiki_page
from app.sleep.sandbox import get_data_dir
from app.wake.config import strip_vietnamese_accents

_LOGGER = get_logger("core.orchestrator")
BASE_DIR = Path(__file__).resolve().parent.parent.parent
_TABULAR_EXTS = frozenset({".csv", ".xlsx", ".json"})
_VN_TZ = timezone(timedelta(hours=7))


def _truncate_words(text: str, max_len: int = 96) -> str:
    """Truncate cleanly on word boundary so titles never chop mid-word."""
    clean = " ".join(str(text or "").split())
    if len(clean) <= max_len:
        return clean
    prefix = clean[:max_len]
    if max_len < len(clean) and not clean[max_len].isspace():
        cut = prefix.rsplit(" ", 1)[0]
        if len(cut) >= max_len // 2:
            prefix = cut
    return prefix.rstrip(" ,;:-") + "..."


def _format_research_report_md(objective: str, res: Dict[str, Any], report_slug: str) -> str:
    """Build structured Vietnamese Markdown report from 2-tier `research_kb` hits."""
    wiki_hits = list(res.get("tier1_wiki_hits") or [])
    book_hits = list(res.get("tier2_book_hits") or [])
    lines: List[str] = [
        f"# Báo cáo Nghiên cứu Tri thức ({_truncate_words(objective, 72)})",
        "",
        f"- **Mục tiêu:** {objective}",
        f"- **Mã trang Wiki:** `[[{report_slug}]]`",
        f"- **Tổng hợp:** {len(wiki_hits)} trang Wiki • {len(book_hits)} đoạn giáo trình",
        "",
        f"## Tầng 1 — Trang Wiki liên quan ({len(wiki_hits)})",
    ]
    if wiki_hits:
        for w in wiki_hits:
            snippet = _truncate_words(str(w.get("content_md") or "").replace("#", " "), 180)
            lines.append(f"- **{w.get('title', w.get('slug', 'Wiki'))}** (`[[{w.get('slug', '')}]]`): {snippet}")
    else:
        lines.append("- Không có trang Wiki khớp trực tiếp.")

    lines.extend(["", f"## Tầng 2 — Trích dẫn Giáo trình cục bộ ({len(book_hits)})"])
    if book_hits:
        for idx, ch in enumerate(book_hits, start=1):
            cit = ch.get("citation") or ch.get("book_title") or "Giáo trình"
            excerpt = str(ch.get("excerpt") or "").strip()
            lines.append(f"{idx}) [{cit}] {excerpt}")
    else:
        lines.append("- Không có đoạn giáo trình nào khớp.")
    return "\n".join(lines)


def _format_data_analyst_detail_md(file_name: str, result: Dict[str, Any]) -> str:
    """Format offline tabular statistics dictionary cleanly into Markdown."""
    cols = ", ".join(str(c) for c in (result.get("columns") or []))
    lines = [
        f"# Phân tích dữ liệu `{file_name}`",
        "",
        f"- **Số dòng:** `{result.get('rows', 0)}`",
        f"- **Cột:** {cols or '(trống)'}",
    ]
    num_stats = result.get("numeric_stats") or {}
    if num_stats:
        lines.append("")
        lines.append("## Thống kê cột số")
        for col, st in num_stats.items():
            lines.append(
                f"- `{col}`: count=`{st.get('count')}`, sum=`{st.get('sum')}`, "
                f"mean=`{st.get('mean')}`, min=`{st.get('min')}`, max=`{st.get('max')}`"
            )
    grouped = result.get("grouped_summary") or {}
    if grouped.get("totals"):
        lines.append("")
        lines.append(f"## Tổng `{grouped.get('metric')}` theo `{grouped.get('group_by')}`")
        for grp, total in grouped["totals"].items():
            lines.append(f"- **{grp}**: `{total}`")
    return "\n".join(lines)


def _select_tabular_file_for_objective(objective: str, files: List[Path]) -> Optional[Path]:
    """Select the upload matching `task.objective` by filename or stem, else newest file."""
    if not files:
        return None
    obj_low = str(objective or "").lower()
    obj_norm = strip_vietnamese_accents(obj_low)
    for path in files:
        if path.name.lower() in obj_low:
            return path
    for path in files:
        stem_norm = strip_vietnamese_accents(path.stem.lower())
        if len(stem_norm) >= 2 and re.search(rf"(?<![a-z0-9]){re.escape(stem_norm)}(?![a-z0-9])", obj_norm):
            return path
    return max(files, key=lambda p: (p.stat().st_mtime_ns, p.name))


def _build_data_analyst_code(objective: str) -> str:
    """Build AST-safe pure-Python analytics function computing column stats and grouped sums."""
    hints_literal = json.dumps(re.findall(r"[a-z0-9_]{2,}", strip_vietnamese_accents(objective)))
    return (
        "def analyze(rows):\n"
        f"    objective_hints = {hints_literal}\n"
        "    if not rows:\n"
        "        return {'rows': 0, 'columns': [], 'numeric_stats': {}, 'categorical_top': {}, 'grouped_summary': {}}\n"
        "    columns = list(rows[0].keys())\n"
        "    numeric_stats = {}\n"
        "    categorical_top = {}\n"
        "    for col in columns:\n"
        "        nums = []\n"
        "        freq = {}\n"
        "        for row in rows:\n"
        "            raw = row.get(col)\n"
        "            if raw is None or str(raw).strip() == '':\n"
        "                continue\n"
        "            s = str(raw).strip()\n"
        "            parsed = None\n"
        "            if isinstance(raw, (int, float)) and not isinstance(raw, bool):\n"
        "                parsed = float(raw)\n"
        "            else:\n"
        "                try:\n"
        "                    parsed = float(s.replace(',', ''))\n"
        "                except ValueError:\n"
        "                    parsed = None\n"
        "            if parsed is not None:\n"
        "                nums.append(parsed)\n"
        "            else:\n"
        "                freq[s] = freq.get(s, 0) + 1\n"
        "        if nums:\n"
        "            numeric_stats[col] = {\n"
        "                'count': len(nums),\n"
        "                'sum': round(sum(nums), 4),\n"
        "                'mean': round(sum(nums) / len(nums), 4),\n"
        "                'min': round(min(nums), 4),\n"
        "                'max': round(max(nums), 4),\n"
        "            }\n"
        "        elif freq:\n"
        "            top_items = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:3]\n"
        "            categorical_top[col] = [{'value': k, 'count': v} for k, v in top_items]\n"
        "    grouped_summary = {}\n"
        "    if categorical_top and numeric_stats:\n"
        "        cat_keys = list(categorical_top.keys())\n"
        "        num_keys = list(numeric_stats.keys())\n"
        "        cat_col = cat_keys[0]\n"
        "        for c in cat_keys:\n"
        "            if c.lower() in objective_hints:\n"
        "                cat_col = c\n"
        "                break\n"
        "        num_col = num_keys[0]\n"
        "        for c in num_keys:\n"
        "            if c.lower() in objective_hints:\n"
        "                num_col = c\n"
        "                break\n"
        "        buckets = {}\n"
        "        for row in rows:\n"
        "            key = str(row.get(cat_col) or '').strip()\n"
        "            raw_v = row.get(num_col)\n"
        "            if not key or raw_v is None:\n"
        "                continue\n"
        "            try:\n"
        "                val = float(str(raw_v).strip().replace(',', ''))\n"
        "            except ValueError:\n"
        "                continue\n"
        "            buckets[key] = round(buckets.get(key, 0.0) + val, 4)\n"
        "        if buckets:\n"
        "            grouped_summary = {\n"
        "                'group_by': cat_col,\n"
        "                'metric': num_col,\n"
        "                'totals': dict(sorted(buckets.items(), key=lambda kv: (-kv[1], kv[0]))[:10]),\n"
        "            }\n"
        "    return {\n"
        "        'rows': len(rows),\n"
        "        'columns': columns,\n"
        "        'numeric_stats': numeric_stats,\n"
        "        'categorical_top': categorical_top,\n"
        "        'grouped_summary': grouped_summary,\n"
        "    }\n"
    )


def get_team_md_path() -> Path:
    """
    Resolve `workspace/team.md` path cleanly.
    When `TOS_DATA_DIR` is overridden (e.g. pytest `tmp_path`), isolate `team.md`
    inside `get_data_dir() / "workspace" / "team.md"` so tests never mutate repo state.
    """
    explicit = os.getenv("TOS_TEAM_MD_PATH", "").strip()
    if explicit:
        return Path(explicit)
    if os.getenv("TOS_DATA_DIR"):
        return get_data_dir() / "workspace" / "team.md"
    return BASE_DIR / "workspace" / "team.md"


class TeamOrchestrator:
    """Decomposes goals into TaskContracts and orchestrates background execution."""

    def __init__(self, team_md_path: Optional[Path] = None) -> None:
        init_linger_db()
        self.team_md_path = team_md_path or get_team_md_path()

    def load_plan(self) -> TeamPlanState:
        """Load current `TeamPlanState` from `workspace/team.md`."""
        return TeamPlanState.load_from_file(self.team_md_path)

    def _sync_plan_to_storage(self, plan: TeamPlanState) -> None:
        plan.updated_at = datetime.now(timezone.utc).isoformat()
        plan.save_to_file(self.team_md_path)
        for task in plan.tasks:
            res_payload: Optional[Dict[str, Any]] = None
            if task.result_summary or task.result_detail_md or task.report_slug:
                res_payload = {
                    "summary": task.result_summary,
                    "detail_md": task.result_detail_md,
                    "report_slug": task.report_slug,
                }
            upsert_background_task(
                task_id=task.task_id,
                plan_id=plan.plan_id,
                role=task.role.value,
                title=task.title,
                objective=task.objective,
                priority=task.priority,
                status=task.status.value,
                payload={"constraints": task.constraints, "depends_on": task.depends_on},
                result=res_payload,
                error_text=task.error,
            )

    def create_or_update_plan(
        self,
        goal: str,
        tasks: Optional[List[Dict[str, Any]]] = None,
    ) -> TeamPlanState:
        """
        Decompose `goal` into TaskContracts (or use supplied tasks), write to
        `workspace/team.md` and SQLite `background_tasks`, and return the plan.
        """
        clean_goal = str(goal or "").strip()
        if not clean_goal:
            raise ValueError("goal must not be empty.")

        plan_id = f"plan-{uuid.uuid4().hex[:8]}"
        built_tasks: List[TaskContract] = []

        if tasks:
            for idx, item in enumerate(tasks, start=1):
                raw_role = str(item.get("role") or SubAgentRole.ORCHESTRATOR.value).strip()
                try:
                    role = SubAgentRole(raw_role)
                except ValueError:
                    role = SubAgentRole.__members__.get(raw_role.upper(), SubAgentRole.ORCHESTRATOR)
                built_tasks.append(
                    TaskContract(
                        task_id=str(item.get("task_id") or f"task-{idx}"),
                        title=str(item.get("title") or item.get("objective") or f"Step {idx}"),
                        role=role,
                        objective=str(item.get("objective") or item.get("title") or clean_goal),
                        constraints=[str(c) for c in (item.get("constraints") or [])],
                        priority=int(item.get("priority", 1)),
                        depends_on=[str(d) for d in (item.get("depends_on") or [])],
                    )
                )
        else:
            router = get_skill_router()
            routed_skills = router.route(clean_goal, max_skills=2)
            role_by_skill = {
                "swe_dev": SubAgentRole.SWE_DEV,
                "research_kb": SubAgentRole.RESEARCHER,
                "local_data_ops": SubAgentRole.DATA_ANALYST,
                "info_digest": SubAgentRole.DIGEST_WRITER,
                "project_orchestrator": SubAgentRole.ORCHESTRATOR,
            }
            first_role = role_by_skill.get(routed_skills[0].name, SubAgentRole.RESEARCHER) if routed_skills else SubAgentRole.RESEARCHER
            built_tasks = [
                TaskContract(
                    task_id="task-1",
                    title=f"Khảo sát ngữ cảnh & tri thức cho mục tiêu: {_truncate_words(clean_goal, 90)}",
                    role=first_role,
                    objective=clean_goal,
                    constraints=["Chỉ đọc an toàn", "Không thay đổi file khi chưa có ApprovalTicket"],
                    priority=1,
                ),
                TaskContract(
                    task_id="task-2",
                    title="Tổng hợp kết quả & cập nhật ghi chú Team Digest",
                    role=SubAgentRole.DIGEST_WRITER,
                    objective=f"Tổng hợp tiến độ mục tiêu '{clean_goal}' vào Wiki Digest",
                    constraints=["Tuân thủ behavioral_rules từ DreamingEngine"],
                    priority=2,
                    depends_on=["task-1"],
                ),
            ]

        plan = TeamPlanState(
            plan_id=plan_id,
            goal=clean_goal,
            tasks=built_tasks,
            notes=[
                f"Đã tạo kế hoạch '{plan_id}' gồm {len(built_tasks)} tác vụ cho mục tiêu: {clean_goal}",
            ],
        )
        self._sync_plan_to_storage(plan)
        log_event(_LOGGER, logging.INFO, "team_plan_synced", plan_id=plan_id, task_count=len(built_tasks))
        return plan

    def _run_task_contract(self, task: TaskContract) -> TaskContract:
        router = get_skill_router()
        now = datetime.now(timezone.utc).isoformat()
        task.status = TaskStatus.RUNNING
        task.updated_at = now
        try:
            if task.role == SubAgentRole.RESEARCHER:
                res = router.execute_skill_tool(
                    "research_kb",
                    "query_knowledge_2tier",
                    {"query": task.objective, "top_k": 3},
                )
                t1 = len(res.get("tier1_wiki_hits") or [])
                t2 = len(res.get("tier2_book_hits") or [])
                today_vn = datetime.now(_VN_TZ).strftime("%Y-%m-%d")
                report_slug = f"research-report-{today_vn}-{uuid.uuid4().hex[:6]}"
                detail_md = _format_research_report_md(task.objective, res, report_slug)
                wiki_links = [
                    str(w.get("slug")) for w in (res.get("tier1_wiki_hits") or []) if w.get("slug")
                ]
                upsert_wiki_page(
                    slug=report_slug,
                    title=f"Báo cáo Nghiên cứu: {_truncate_words(task.objective, 64)}",
                    content_md=detail_md,
                    category="research_report",
                    links=list(dict.fromkeys([*wiki_links, "team-workspace"])),
                    source_refs=["orchestrator:research_kb"],
                )
                task.report_slug = report_slug
                task.result_detail_md = detail_md
                task.result_summary = (
                    f"Truy xuất 2 tầng hoàn tất: {t1} trang Wiki, {t2} đoạn giáo trình "
                    f"(đã lưu báo cáo [[{report_slug}]])."
                )
                task.status = TaskStatus.COMPLETED
            elif task.role == SubAgentRole.SWE_DEV:
                res = router.execute_skill_tool(
                    "swe_dev",
                    "scan_project_tree",
                    {"subdir": "app", "max_depth": 2, "max_entries": 60},
                )
                entries = list(res.get("entries") or res.get("files") or [])
                if entries:
                    task.result_detail_md = "# Danh sách tệp đã quét (`app/`)\n" + "\n".join(
                        f"- `{e}`" for e in entries[:40]
                    )
                task.result_summary = f"Quét cây mã nguồn an toàn: {res.get('count', 0)} tệp."
                task.status = TaskStatus.COMPLETED
            elif task.role == SubAgentRole.DIGEST_WRITER:
                res = router.execute_skill_tool(
                    "info_digest",
                    "compile_sleep_digest",
                    {"max_items": 8},
                )
                task.report_slug = res.get("slug")
                page_md = str((res.get("page") or {}).get("content_md") or "").strip()
                task.result_detail_md = page_md or None
                task.result_summary = f"Đã xuất bản Wiki Digest: {res.get('slug', 'digest')}."
                task.status = TaskStatus.COMPLETED
            elif task.role == SubAgentRole.DATA_ANALYST:
                uploads_dir = get_data_dir() / "uploads"
                tabular_paths = (
                    sorted(
                        (
                            p
                            for p in uploads_dir.iterdir()
                            if p.is_file() and p.suffix.lower() in _TABULAR_EXTS
                        ),
                        key=lambda p: p.name,
                    )
                    if uploads_dir.exists()
                    else []
                )
                target_file = _select_tabular_file_for_objective(task.objective, tabular_paths)
                if target_file is not None:
                    res = router.execute_skill_tool(
                        "local_data_ops",
                        "analyze_tabular_file",
                        {
                            "file_name": target_file.name,
                            "analysis_code": _build_data_analyst_code(task.objective),
                            "base_subdir": "uploads",
                        },
                    )
                    if res.get("ok"):
                        stats = res.get("result") or {}
                        if isinstance(stats, dict):
                            task.result_detail_md = _format_data_analyst_detail_md(target_file.name, stats)
                        task.result_summary = f"Đã phân tích offline '{target_file.name}': {stats}."
                        task.status = TaskStatus.COMPLETED
                    else:
                        from app.skills.local_data_ops.handler import LocalDataOpsSkill

                        rows_fb = LocalDataOpsSkill._host_load_rows(target_file)
                        cols_fb = list(rows_fb[0].keys()) if rows_fb else []
                        task.result_detail_md = _format_data_analyst_detail_md(
                            target_file.name, {"rows": len(rows_fb), "columns": cols_fb}
                        )
                        task.result_summary = (
                            f"Đã phân tích dự phòng '{target_file.name}': "
                            f"{{'rows': {len(rows_fb)}, 'columns': {cols_fb}, 'fallback': True}}."
                        )
                        task.status = TaskStatus.COMPLETED
                else:
                    task.result_summary = "Thư mục uploads chưa có tệp .csv/.xlsx/.json cần phân tích."
                    task.status = TaskStatus.COMPLETED
            else:
                task.result_summary = f"Ghi nhận hoàn tất bước điều phối '{task.title}'."
                task.status = TaskStatus.COMPLETED
        except Exception as exc:
            task.status = TaskStatus.FAILED
            task.error = f"{type(exc).__name__}: {exc}"
        task.updated_at = datetime.now(timezone.utc).isoformat()
        return task

    def execute_plan_background(self, plan_id: Optional[str] = None) -> Dict[str, Any]:
        """Execute pending tasks across multi-pass dependency resolution under Priority 1."""
        scheduler = get_ollama_scheduler()
        plan = self.load_plan()
        if plan_id and plan.plan_id != plan_id:
            log_event(_LOGGER, logging.INFO, "execute_plan_id_mismatch", requested=plan_id, loaded=plan.plan_id)

        completed_ids = {t.task_id for t in plan.tasks if t.status == TaskStatus.COMPLETED}
        executed = 0
        yielded = False

        while True:
            progressed = False
            for idx, task in enumerate(plan.tasks):
                if task.status != TaskStatus.PENDING:
                    continue
                if any(dep not in completed_ids for dep in task.depends_on):
                    continue
                if scheduler.yield_if_high_priority(PRIORITY_SUBAGENT):
                    yielded = True
                    break
                plan.tasks[idx] = self._run_task_contract(task)
                if plan.tasks[idx].status == TaskStatus.COMPLETED:
                    completed_ids.add(plan.tasks[idx].task_id)
                executed += 1
                progressed = True
                self._sync_plan_to_storage(plan)
            if yielded or not progressed:
                break

        return {
            "plan_id": plan.plan_id,
            "executed": executed,
            "yielded": yielded,
            "tasks": [t.model_dump(mode="json") for t in plan.tasks],
        }
