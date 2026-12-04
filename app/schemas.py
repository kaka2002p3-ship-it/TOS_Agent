"""
Shared Pydantic v2 data contracts for the TOS (Wake-Sleep) Agent system.
All modules (Wake Engine, Sleep Engine, FastAPI Server, Tests) share these schemas.
"""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    """Incoming request payload for POST /api/v1/ask."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=3000,
        description="User query sent to the TOS Wake Engine.",
    )
    device_name: str = Field(
        default="iPhone_X",
        min_length=1,
        max_length=120,
        description="Identifier of the client device (e.g., iPhone_X, Web_Dashboard).",
    )
    conversation_id: Optional[str] = Field(
        default=None,
        max_length=120,
        description="Optional persistent chat conversation ID for grouping multi-turn history.",
    )
    deep_mode: bool = Field(
        default=False,
        description="When true, run Deep Tutor Synthesis using grounded local context and Ollama.",
    )


class AskResponse(BaseModel):
    """Response payload returned by POST /api/v1/ask."""

    reply: str = Field(..., description="Final response text returned to the user.")
    thinking: Optional[str] = Field(
        default=None,
        description="Quá trình suy nghĩ từng bước trước khi trả lời (câu hỏi mới / Deep Tutor / ReAct).",
    )
    mode: Literal["consolidated_tool", "react_reasoning"] = Field(
        ...,
        description="Execution path: 1-step consolidated tool or multi-step ReAct reasoning.",
    )
    tool_used: Optional[str] = Field(
        default=None,
        description="Name of the consolidated tool executed, if mode is consolidated_tool.",
    )
    steps_count: int = Field(
        ...,
        ge=1,
        description="Number of reasoning/execution steps taken.",
    )
    latency_ms: int = Field(
        ...,
        ge=0,
        description="End-to-end execution latency in milliseconds.",
    )
    conversation_id: Optional[str] = Field(
        default=None,
        description="Conversation ID where this turn was persisted, if supplied.",
    )


class CreateConversationRequest(BaseModel):
    """Optional request payload for POST /api/v1/conversations."""

    device_name: str = Field(default="Web_Chat", min_length=1, max_length=120)
    title: str = Field(default="Cuộc hội thoại mới", max_length=160)


class RenameConversationRequest(BaseModel):
    """Request payload for PATCH /api/v1/conversations/{conversation_id}."""

    title: str = Field(..., min_length=1, max_length=160)


class CreateMemoryRequest(BaseModel):
    """Request payload for POST /api/v1/memory/long-term."""

    fact_text: str = Field(..., min_length=1, max_length=1000)
    category: str = Field(default="note", max_length=40)
    device_name: str = Field(default="Web_Chat", max_length=120)


class ReActStep(BaseModel):
    """Single Thought-Action-Observation step during Wake ReAct reasoning."""

    step_id: int = Field(..., ge=1)
    thought: str
    action: str
    action_input: Dict[str, Any] = Field(default_factory=dict)
    observation: str


class WakeTraceRecord(BaseModel):
    """Persisted PII-masked trace record stored in data/wake_traces/."""

    trace_id: str
    timestamp: str
    device_name: str
    intent_signature: str
    masked_query: str
    steps: List[ReActStep]
    final_answer: str
    is_successful: bool


class ConsolidatedTool(BaseModel):
    """Self-synthesized, AST-verified reusable Python tool stored in data/tool_registry/."""

    tool_name: str = Field(
        ...,
        pattern=r"^[a-z_][a-z0-9_]{2,50}$",
        description="Unique snake_case Python function/tool identifier.",
    )
    intent_signature: str
    description: str
    parameters_schema: Dict[str, Any] = Field(default_factory=dict)
    python_code: str
    test_cases: List[Dict[str, Any]] = Field(default_factory=list)
    utterances: List[str] = Field(default_factory=list)
    created_at: str
    security_verified: bool


class SleepResponse(BaseModel):
    """Summary returned by POST /api/v1/sleep after consolidation and GC."""

    status: str
    consolidated_tools: List[str] = Field(default_factory=list)
    traces_processed: int = Field(default=0, ge=0)
    traces_deleted: int = Field(default=0, ge=0)
    sft_records_added: int = Field(default=0, ge=0)
