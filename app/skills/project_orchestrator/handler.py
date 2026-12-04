"""
Domain Skill 4: `project_orchestrator` (Long-Horizon Planning & Team Delegation).
Converts goals into `TaskContract` milestones synced bidirectionally with
`workspace/team.md` and SQLite `background_tasks`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from app.skills.base import BaseSkill


class ProjectOrchestratorSkill(BaseSkill):
    """Synchronizes team plans with `workspace/team.md` and TeamOrchestrator."""

    def __init__(self, skill_dir: Path) -> None:
        super().__init__(skill_dir)

    def execute(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatch project_orchestrator tools cleanly."""
        args = dict(arguments or {})
        if tool_name != "sync_team_plan":
            raise ValueError(f"Unknown tool '{tool_name}' in skill '{self.name}'.")

        from app.core.orchestrator import TeamOrchestrator

        goal = str(args.get("goal", "")).strip()
        if not goal:
            raise ValueError("goal must not be empty.")
        raw_tasks: Optional[List[Dict[str, Any]]] = args.get("tasks")
        trigger = bool(args.get("trigger_execution", False))

        orchestrator = TeamOrchestrator()
        plan = orchestrator.create_or_update_plan(goal=goal, tasks=raw_tasks)
        exec_summary: Optional[Dict[str, Any]] = None
        if trigger:
            exec_summary = orchestrator.execute_plan_background(plan.plan_id)
            plan = orchestrator.load_plan()

        return {
            "ok": True,
            "plan": plan.model_dump(mode="json"),
            "team_md_path": str(orchestrator.team_md_path),
            "execution_summary": exec_summary,
        }
