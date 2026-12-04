"""
TOS Wake Engine Facade (Pha Thức) with Modular `app.wake` Architecture:
  - Default Fast Mode (`deep_mode=False`): System-1 Fast Reflex + Two-Stage TF-IDF Router
    + AST-verified 1-step tools (< 35ms), plus automatic Deep Tutor handoff for open study/code queries.
  - Deep Tutor Mode (`deep_mode=True`): Grounded local context assembly + natural Ollama synthesis.
  - Preserves 100% backward-compatible imports for `main.py`, `eval_tos.py`, `scripts/`, and tests.
"""

import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, Optional

from app.logging_utils import get_logger, log_event
from app.schemas import AskRequest, AskResponse, ReActStep, WakeTraceRecord
from app.security import mask_sensitive_data
from app.session_store import append_chat_message
from app.wake import (
    BASE_DIR,
    _DYNAMIC_SCHEDULE_KW_CACHE,
    _FIELD_LABELS_VI,
    _MAX_SESSION_HISTORY,
    _SUBJECT_FILTER_KEYWORDS,
    _SYNONYM_REPLACEMENTS,
    _TEACHER_FILTER_KEYWORDS,
    _TOOL_REGISTRY_CACHE,
    _TOOL_UTTERANCE_ROUTES,
    _VECTOR_INDEX_CACHE,
    _VN_DOMAIN_HINT_TOKENS,
    _WEEKDAY_ALIAS_MAP,
    _PureTfidfIndex,
    _append_schedule_long_term_memories,
    _build_tool_index_document,
    _call_ollama_chat,
    _extract_parameters_for_tool,
    _extract_quoted_or_tail_text,
    _extract_relative_day_offset,
    _extract_weekday_keys,
    _find_related_schedule_memories,
    _format_tool_output,
    _handle_greeting_or_capability,
    _handle_long_term_memory_reflex,
    _handle_short_fragment_guardrail,
    _high_confidence_system1_match,
    _is_computational_task_query,
    _is_valid_trace_for_sleep,
    _parse_number_token,
    _persist_wake_trace,
    _prettify_schedule_summary,
    _record_session_turn,
    _resolve_followup_with_memory,
    _run_react_via_ollama,
    _solve_react_deterministic,
    _stream_ollama_chat,
    _tokenize_char_wb_ngrams,
    _tokenize_word_ngrams,
    _verify_candidate_deterministic,
    clear_session_memory,
    expand_vietnamese_synonyms,
    extract_bmi_params,
    extract_book_qa_params,
    extract_class_schedule_params,
    extract_compound_interest_params,
    extract_currency_params,
    extract_date_diff_params,
    extract_electricity_params,
    extract_installment_loan_params,
    extract_numbers_list_params,
    extract_parameters_deterministic,
    extract_pit_params,
    extract_savings_params,
    extract_shipping_params,
    extract_temperature_params,
    extract_vat_discount_params,
    extract_vn_calendar_params,
    extract_water_params,
    find_matching_tool,
    format_react_steps_as_thinking,
    get_data_dir,
    get_ollama_config,
    get_schedule_filter_keywords,
    get_session_memory,
    get_tool_registry_dir,
    get_tutor_model_name,
    get_wake_traces_dir,
    is_deep_tutor_intent,
    is_new_thinking_question,
    load_registered_tools,
    normalize_intent_signature,
    retrieve_top_k_tools,
    route_query_two_stage,
    run_deep_tutor_synthesis,
    run_deep_tutor_synthesis_with_thinking,
    run_new_question_thinking,
    should_verify_tool_output_with_llm,
    stream_deep_tutor_synthesis,
    stream_new_question_thinking,
    stream_verify_tool_output_with_llm,
    strip_vietnamese_accents,
    verify_and_select_tool,
    verify_tool_output_with_llm,
)


_LOGGER = get_logger("wake")


def _persist_turn_and_chat_history(
    request: AskRequest,
    resp: AskResponse,
    conv_id: Optional[str],
) -> AskResponse:
    if conv_id:
        append_chat_message(
            conversation_id=conv_id,
            device_name=request.device_name,
            query=request.query,
            reply=resp.reply,
            mode=resp.mode,
            tool_used=resp.tool_used,
            latency_ms=resp.latency_ms,
            thinking=resp.thinking,
        )
        resp.conversation_id = conv_id
    return resp


def _elapsed_ms(started: float) -> int:
    return max(1, int((time.perf_counter() - started) * 1000))


def _emit_deep_tutor(
    request: AskRequest,
    conv_id: Optional[str],
    session_key: str,
    started: float,
    streaming: bool,
) -> Iterator[tuple[str, Any]]:
    if streaming:
        final_reply = ""
        final_thinking = None
        tutor_tag = "tutor_synthesis"
        for ev_type, payload in stream_deep_tutor_synthesis(
            request.query,
            request.device_name,
            conversation_id=conv_id,
        ):
            if ev_type == "thinking":
                yield ("thinking", payload)
            elif ev_type == "delta":
                yield ("delta", payload)
            elif ev_type == "done":
                final_reply, tutor_tag, final_thinking = payload
    else:
        final_reply, tutor_tag, final_thinking = run_deep_tutor_synthesis_with_thinking(
            request.query,
            request.device_name,
            conversation_id=conv_id,
        )

    _record_session_turn(session_key, request.query, "consolidated_tool", None, None, None, final_reply)
    yield (
        "final",
        AskResponse(
            reply=final_reply,
            thinking=final_thinking,
            mode="consolidated_tool",
            tool_used=tutor_tag,
            steps_count=2 if final_thinking else 1,
            latency_ms=_elapsed_ms(started),
        ),
    )


def _try_handle_linger_slash_command(query: str) -> Optional[tuple[str, str]]:
    """
    Fast explicit slash-command dispatcher for Linger Skills/Approvals/Wiki/Team.
    Zero overhead on normal queries (early exit when query does not start with `/`).
    """
    raw = str(query or "").strip()
    if not raw.startswith("/"):
        return None
    parts = raw.split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    try:
        if cmd == "/approvals":
            from app.core.approval_queue import ApprovalQueue

            tickets = ApprovalQueue().list_pending(limit=20)
            if not tickets:
                return ("Hiện không có ApprovalTicket nào đang chờ duyệt.", "linger_approvals")
            lines = [f"Có {len(tickets)} yêu cầu phê duyệt đang chờ:"]
            for t in tickets[:10]:
                lines.append(f"- `{t.ticket_id}` [{t.action_type}] ({t.target_path or '-'}): {t.summary}")
            return ("\n".join(lines), "linger_approvals")

        if cmd == "/wiki":
            if not arg:
                return ("Hãy nhập từ khóa sau `/wiki`, ví dụ: `/wiki học máy`.", "research_kb")
            from app.core.skill_router import get_skill_router

            res = get_skill_router().execute_skill_tool("research_kb", "query_knowledge_2tier", {"query": arg, "top_k": 3})
            wiki_hits = res.get("tier1_wiki_hits") or []
            book_hits = res.get("tier2_book_hits") or []
            lines = [f"Kết quả truy vấn 2 tầng cho '{arg}':"]
            if wiki_hits:
                lines.append("**Tier 1 (Wiki FTS5):**")
                for w in wiki_hits[:3]:
                    lines.append(f"- [[{w['slug']}]] {w['title']}")
            if book_hits:
                lines.append("**Tier 2 (Hybrid Book RAG):**")
                for b in book_hits[:3]:
                    lines.append(f"- {b['citation']} {b['excerpt']}")
            if not wiki_hits and not book_hits:
                lines.append("Không tìm thấy kết quả trong Wiki hoặc kho giáo trình.")
            return ("\n".join(lines), "research_kb")

        if cmd == "/team":
            from app.core.orchestrator import TeamOrchestrator

            orch = TeamOrchestrator()
            if arg:
                plan = orch.create_or_update_plan(goal=arg)
                return (
                    f"Đã cập nhật `workspace/team.md` (plan `{plan.plan_id}`, {len(plan.tasks)} task) cho mục tiêu: {plan.goal}",
                    "project_orchestrator",
                )
            plan = orch.load_plan()
            lines = [f"**Kế hoạch Team (`{plan.plan_id}`):** {plan.goal}"]
            for t in plan.tasks[:10]:
                lines.append(f"- `{t.task_id}` [{t.status.value}] **{t.role.value}**: {t.title}")
            return ("\n".join(lines), "project_orchestrator")

        if cmd == "/digest":
            from app.core.skill_router import get_skill_router

            res = get_skill_router().execute_skill_tool("info_digest", "compile_sleep_digest", {"max_items": 8})
            return (f"Đã xuất bản Wiki Digest `{res.get('slug', '')}`: {res.get('title', '')}", "info_digest")

        if cmd == "/skills":
            from app.core.skill_router import get_skill_router

            router = get_skill_router()
            picked = router.route(arg or "tổng hợp", max_skills=2) if arg else router.list_skills()
            if not picked:
                return ("Không có skill chuyên biệt nào khớp trực tiếp với truy vấn này.", "skill_router")
            lines = ["Danh sách kỹ năng phù hợp:"]
            for m in picked:
                tools_str = ", ".join(t.name for t in m.tools)
                lines.append(f"- **{m.name}**: {m.description} (Tools: `{tools_str}`)")
            return ("\n".join(lines), "skill_router")
    except Exception as exc:
        log_event(_LOGGER, logging.WARNING, "linger_slash_command_failed", cmd=cmd, error=exc)
        return (f"Không thể thực thi lệnh `{cmd}`: {exc}", "linger_error")

    return None


def _execute_wake_events(
    request: AskRequest,
    session_key: str,
    conv_id: Optional[str] = None,
    force_react: bool = False,
    streaming: bool = False,
) -> Iterator[tuple[str, Any]]:
    """
    Unified Wake Phase orchestration pipeline yielding `("thinking" | "delta" | "final", payload)`
    so `process_ask` and `stream_ask` share identical routing, tool execution, verification, and fallback logic.
    """
    started = time.perf_counter()
    intent_signature = normalize_intent_signature(request.query)
    deep_mode = bool(getattr(request, "deep_mode", False))

    if not force_react:
        slash_res = _try_handle_linger_slash_command(request.query)
        if slash_res is not None:
            reply, slash_tool = slash_res
            _record_session_turn(session_key, request.query, "consolidated_tool", slash_tool, None, None, reply)
            yield (
                "final",
                AskResponse(
                    reply=reply,
                    mode="consolidated_tool",
                    tool_used=slash_tool,
                    steps_count=1,
                    latency_ms=_elapsed_ms(started),
                ),
            )
            return

        # 0A: Natural Vietnamese greeting & dynamic capability reflex
        conv = _handle_greeting_or_capability(request.query)
        if conv is not None:
            reply, conv_mode = conv
            _record_session_turn(session_key, request.query, "consolidated_tool", None, None, None, reply)
            yield (
                "final",
                AskResponse(
                    reply=reply,
                    mode="consolidated_tool",
                    tool_used=conv_mode,
                    steps_count=1,
                    latency_ms=_elapsed_ms(started),
                ),
            )
            return

        # 0A-2: Permanent Long-Term Memory reflex (save/recall/delete < 2ms)
        ltm = _handle_long_term_memory_reflex(request.query, request.device_name)
        if ltm is not None:
            reply, ltm_mode = ltm
            _record_session_turn(session_key, request.query, "consolidated_tool", None, None, None, reply)
            yield (
                "final",
                AskResponse(
                    reply=reply,
                    mode="consolidated_tool",
                    tool_used=ltm_mode,
                    steps_count=1,
                    latency_ms=_elapsed_ms(started),
                ),
            )
            return

        # Opt-in Deep Tutor Mode (never writes wake traces)
        if deep_mode:
            yield from _emit_deep_tutor(request, conv_id, session_key, started, streaming=streaming)
            return

        # 0B: Multi-turn short-term session memory follow-up resolution
        followup_resp = _resolve_followup_with_memory(request.query, session_key)
        if followup_resp is not None:
            yield ("final", followup_resp)
            return

        # 0C: Short/ambiguous fragment guardrail (no LLM call, no trace saved)
        guard = _handle_short_fragment_guardrail(request.query)
        if guard is not None:
            reply, guard_mode = guard
            _record_session_turn(session_key, request.query, "consolidated_tool", None, None, None, reply)
            yield (
                "final",
                AskResponse(
                    reply=reply,
                    mode="consolidated_tool",
                    tool_used=guard_mode,
                    steps_count=1,
                    latency_ms=_elapsed_ms(started),
                ),
            )
            return

        # Stage 1 & 2 Two-Stage Router
        matched_tool, _ = route_query_two_stage(request.query)
        if matched_tool is not None:
            try:
                from app.sleep_engine import execute_in_sandbox

                args = _extract_parameters_for_tool(matched_tool, request.query)
                timeout_val = 15.0 if matched_tool.tool_name == "book_qa_tool" else 2.0
                result = execute_in_sandbox(
                    matched_tool.python_code,
                    matched_tool.tool_name,
                    args,
                    timeout_sec=timeout_val,
                )
                reply = _format_tool_output(matched_tool, result)
                needs_check, check_reason = should_verify_tool_output_with_llm(
                    matched_tool,
                    request.query,
                    args,
                    result,
                )
                if needs_check:
                    v_reply = ""
                    v_thinking = None
                    accepted_tool = True
                    verified_ok = False
                    if streaming:
                        for ev_type, payload in stream_verify_tool_output_with_llm(
                            request.query,
                            matched_tool.tool_name,
                            args,
                            result,
                            reply,
                            check_reason,
                            conversation_id=conv_id,
                        ):
                            if ev_type == "thinking":
                                yield ("thinking", payload)
                            elif ev_type == "delta":
                                yield ("delta", payload)
                            elif ev_type == "done":
                                v_reply, v_thinking, accepted_tool = payload
                                verified_ok = bool(v_reply)
                    else:
                        verified = verify_tool_output_with_llm(
                            request.query,
                            matched_tool.tool_name,
                            args,
                            result,
                            reply,
                            check_reason,
                            conversation_id=conv_id,
                        )
                        if verified is not None:
                            v_reply, v_thinking, accepted_tool = verified
                            verified_ok = True

                    if verified_ok:
                        if accepted_tool:
                            _record_session_turn(
                                session_key,
                                request.query,
                                "consolidated_tool",
                                matched_tool.tool_name,
                                args,
                                result,
                                v_reply,
                            )
                            yield (
                                "final",
                                AskResponse(
                                    reply=v_reply,
                                    thinking=v_thinking,
                                    mode="consolidated_tool",
                                    tool_used=f"{matched_tool.tool_name}+llm_check",
                                    steps_count=2,
                                    latency_ms=_elapsed_ms(started),
                                ),
                            )
                        else:
                            _record_session_turn(
                                session_key,
                                request.query,
                                "react_reasoning",
                                None,
                                None,
                                None,
                                v_reply,
                            )
                            yield (
                                "final",
                                AskResponse(
                                    reply=v_reply,
                                    thinking=v_thinking,
                                    mode="react_reasoning",
                                    tool_used="thinking_synthesis",
                                    steps_count=2,
                                    latency_ms=_elapsed_ms(started),
                                ),
                            )
                        return

                _record_session_turn(
                    session_key,
                    request.query,
                    "consolidated_tool",
                    matched_tool.tool_name,
                    args,
                    result,
                    reply,
                )
                yield (
                    "final",
                    AskResponse(
                        reply=reply,
                        mode="consolidated_tool",
                        tool_used=matched_tool.tool_name,
                        steps_count=1,
                        latency_ms=_elapsed_ms(started),
                    ),
                )
                return
            except Exception as exc:
                log_event(
                    _LOGGER,
                    logging.WARNING,
                    "wake_tool_execution_fallback",
                    tool=matched_tool.tool_name,
                    query=request.query[:120],
                    error=exc,
                )

        # Auto-trigger Deep Tutor for open study plans, code generation, or comparative synthesis
        if is_deep_tutor_intent(request.query):
            yield from _emit_deep_tutor(request, conv_id, session_key, started, streaming=streaming)
            return

        # Think before answering genuinely new unseen open questions (never writes wake traces)
        if not _is_computational_task_query(intent_signature, request.query) and is_new_thinking_question(request.query):
            if streaming:
                final_reply = ""
                final_thinking = None
                think_tag = "thinking_synthesis"
                saw_done = False
                for ev_type, payload in stream_new_question_thinking(
                    request.query,
                    request.device_name,
                    conversation_id=conv_id,
                ):
                    if ev_type == "thinking":
                        yield ("thinking", payload)
                    elif ev_type == "delta":
                        yield ("delta", payload)
                    elif ev_type == "done":
                        final_reply, think_tag, final_thinking = payload
                        saw_done = True
                if saw_done and final_reply:
                    _record_session_turn(session_key, request.query, "react_reasoning", None, None, None, final_reply)
                    yield (
                        "final",
                        AskResponse(
                            reply=final_reply,
                            thinking=final_thinking,
                            mode="react_reasoning",
                            tool_used=think_tag,
                            steps_count=2 if final_thinking else 1,
                            latency_ms=_elapsed_ms(started),
                        ),
                    )
                    return
            else:
                think_res = run_new_question_thinking(
                    request.query,
                    request.device_name,
                    conversation_id=conv_id,
                )
                if think_res is not None:
                    reply, think_tag, thinking = think_res
                    _record_session_turn(session_key, request.query, "react_reasoning", None, None, None, reply)
                    yield (
                        "final",
                        AskResponse(
                            reply=reply,
                            thinking=thinking,
                            mode="react_reasoning",
                            tool_used=think_tag,
                            steps_count=2 if thinking else 1,
                            latency_ms=_elapsed_ms(started),
                        ),
                    )
                    return

    # Step 2B: Run ReAct reasoning ONLY for forced ReAct or eligible computational/data tasks
    masked_query = mask_sensitive_data(request.query)
    if force_react or _is_computational_task_query(intent_signature, masked_query):
        ollama_result = _run_react_via_ollama(intent_signature, masked_query)
    else:
        ollama_result = None
    if ollama_result is not None:
        steps, final_answer = ollama_result
    else:
        steps, final_answer = _solve_react_deterministic(intent_signature, masked_query)

    safe_answer = mask_sensitive_data(final_answer)
    safe_steps = [
        ReActStep(
            step_id=s.step_id,
            thought=mask_sensitive_data(s.thought),
            action=s.action,
            action_input=s.action_input,
            observation=mask_sensitive_data(s.observation),
        )
        for s in steps
    ]

    if _is_valid_trace_for_sleep(intent_signature, masked_query, safe_steps, safe_answer):
        trace_id = f"trace_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        record = WakeTraceRecord(
            trace_id=trace_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            device_name=request.device_name,
            intent_signature=intent_signature,
            masked_query=masked_query,
            steps=safe_steps,
            final_answer=safe_answer,
            is_successful=True,
        )
        _persist_wake_trace(record)

    _record_session_turn(
        session_key,
        request.query,
        "react_reasoning",
        None,
        None,
        None,
        safe_answer,
    )
    yield (
        "final",
        AskResponse(
            reply=safe_answer,
            thinking=format_react_steps_as_thinking(safe_steps),
            mode="react_reasoning",
            tool_used=None,
            steps_count=len(safe_steps),
            latency_ms=_elapsed_ms(started),
        ),
    )


def process_ask(request: AskRequest, force_react: bool = False) -> AskResponse:
    """
    Execute the Wake Phase pipeline for an incoming AskRequest and optionally persist
    the turn into permanent chat history when `request.conversation_id` is supplied.
    """
    conv_id = str(getattr(request, "conversation_id", None) or "").strip() or None
    session_key = f"{request.device_name}::{conv_id}" if conv_id else request.device_name
    resp = _process_ask_core(request, session_key=session_key, conv_id=conv_id, force_react=force_react)
    return _persist_turn_and_chat_history(request, resp, conv_id)


def stream_ask(request: AskRequest, force_react: bool = False) -> Iterator[Dict[str, Any]]:
    """
    SSE-friendly streaming Wake entrypoint backed by the unified `_execute_wake_events` pipeline.
    """
    conv_id = str(getattr(request, "conversation_id", None) or "").strip() or None
    session_key = f"{request.device_name}::{conv_id}" if conv_id else request.device_name
    streamed_delta = False
    final_resp: Optional[AskResponse] = None

    for ev_type, payload in _execute_wake_events(
        request,
        session_key=session_key,
        conv_id=conv_id,
        force_react=force_react,
        streaming=True,
    ):
        if ev_type == "thinking":
            yield {"event": "thinking", "content": payload}
        elif ev_type == "delta":
            streamed_delta = True
            yield {"event": "delta", "content": payload}
        elif ev_type == "final":
            final_resp = _persist_turn_and_chat_history(request, payload, conv_id)

    if final_resp is not None:
        if not streamed_delta:
            if final_resp.thinking:
                yield {"event": "thinking", "content": final_resp.thinking}
            yield {"event": "delta", "content": final_resp.reply}
        yield {"event": "done", **final_resp.model_dump()}


def _process_ask_core(
    request: AskRequest,
    session_key: str,
    conv_id: Optional[str] = None,
    force_react: bool = False,
) -> AskResponse:
    """Internal synchronous Wake execution core backed by `_execute_wake_events`."""
    for ev_type, payload in _execute_wake_events(
        request,
        session_key=session_key,
        conv_id=conv_id,
        force_react=force_react,
        streaming=False,
    ):
        if ev_type == "final":
            return payload
    raise RuntimeError("Unified wake pipeline ended without yielding final AskResponse.")
