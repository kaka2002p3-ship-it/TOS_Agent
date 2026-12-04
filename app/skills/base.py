"""
BaseSkill interface and YAML metadata loader for Linger Domain Skills in TOS_Agent.
Produces compact JSON tool schemas optimized for local 7B (`tos-v3`) context budgets.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List

import yaml
from pydantic import BaseModel, Field


class SkillToolSpec(BaseModel):
    """Schema describing one tool inside a domain skill."""

    name: str = Field(..., min_length=1, max_length=64)
    description: str = Field(..., min_length=1, max_length=320)
    parameters: Dict[str, Any] = Field(default_factory=dict)
    requires_approval: bool = False


class SkillMetadata(BaseModel):
    """Parsed metadata from a domain skill's `skill.yaml` manifest."""

    name: str = Field(..., min_length=1, max_length=64)
    version: str = Field(default="1.0.0")
    description: str = Field(..., min_length=1, max_length=400)
    triggers: List[str] = Field(default_factory=list)
    priority: int = Field(default=1, ge=0, le=2)
    tools: List[SkillToolSpec] = Field(default_factory=list)

    @classmethod
    def from_yaml(cls, yaml_path: Path) -> "SkillMetadata":
        """Load and validate a `skill.yaml` manifest using safe_load."""
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid YAML root in {yaml_path}")
        return cls.model_validate(raw)


class BaseSkill(ABC):
    """Abstract base class implemented by all 5 domain skill handlers."""

    def __init__(self, skill_dir: Path) -> None:
        self.skill_dir = skill_dir
        manifest_path = skill_dir / "skill.yaml"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing skill.yaml in {skill_dir}")
        self.metadata = SkillMetadata.from_yaml(manifest_path)

    @property
    def name(self) -> str:
        return self.metadata.name

    def get_compact_schema(self) -> Dict[str, Any]:
        """Return token-lean metadata + tool signatures suitable for 7B LLM routing."""
        return {
            "skill": self.metadata.name,
            "description": self.metadata.description,
            "tools": [
                {
                    "name": t.name,
                    "description": t.description,
                    "requires_approval": t.requires_approval,
                    "params": list((t.parameters.get("properties") or {}).keys()),
                }
                for t in self.metadata.tools
            ],
        }

    @abstractmethod
    def execute(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatch a tool call safely and return a JSON-serializable result dictionary."""
