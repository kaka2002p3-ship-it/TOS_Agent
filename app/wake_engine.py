"""
TOS Wake Engine Facade (Pha Thức) with Modular `app.wake` Architecture:
  - Default Fast Mode (`deep_mode=False`): System-1 Fast Reflex + Two-Stage TF-IDF Router
    + AST-verified 1-step tools (< 35ms), plus automatic Deep Tutor handoff for open study/code queries.
  - Deep Tutor Mode (`deep_mode=True`): Grounded local context assembly + natural Ollama synthesis.
  - Preserves 100% backward-compatible imports for `main.py`, `eval_tos.py`, `scripts/`, and tests.
"""

import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Iterator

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
    get_data_dir,
    get_ollama_config,
    get_schedule_filter_keywords,
    get_session_memory,
    get_tool_registry_dir,
    get_tutor_model_name,
    get_wake_traces_dir,
    is_deep_tutor_intent,
    load_registered_tools,
    normalize_intent_signature,
    retrieve_top_k_tools,
    route_query_two_stage,
    run_deep_tutor_synthesis,
    stream_deep_tutor_synthesis,
    strip_vietnamese_accents,
    verify_and_select_tool,
)


def _persist_turn_and_chat_history(
    request: AskRequest,
    resp: AskResponse,
    conv_id: str | None,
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
        )
        resp.conversation_id = conv_id
    return resp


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
    SSE-friendly streaming Wake entrypoint:
      - Streams Deep Tutor Synthesis tokens progressively whenever Deep Tutor path activates.
      - Executes System-1 tools or ReAct deterministically in 1-shot for structured queries.
    """
    conv_id = str(getattr(request, "conversation_id", None) or "").strip() or None
    session_key = f"{request.device_name}::{conv_id}" if conv_id else request.device_name
    started = time.perf_counter()
    deep_mode = bool(getattr(request, "deep_mode", False))

    if not force_react:
        # Fast reflexes (Greeting / LTM) take precedence even if deep_mode is toggled
        conv = _handle_greeting_or_capability(request.query)
        if conv is not None:
            reply, conv_mode = conv
            latency_ms = max(1, int((time.perf_counter() - started) * 1000))
            _record_session_turn(session_key, request.query, "consolidated_tool", None, None, None, reply)
            resp = _persist_turn_and_chat_history(
                request,
                AskResponse(reply=reply, mode="consolidated_tool", tool_used=conv_mode, steps_count=1, latency_ms=latency_ms),
                conv_id,
            )
            yield {"event": "delta", "content": resp.reply}
            yield {"event": "done", **resp.model_dump()}
            return

        ltm = _handle_long_term_memory_reflex(request.query, request.device_name)
        if ltm is not None:
            reply, ltm_mode = ltm
            latency_ms = max(1, int((time.perf_counter() - started) * 1000))
            _record_session_turn(session_key, request.query, "consolidated_tool", None, None, None, reply)
            resp = _persist_turn_and_chat_history(
                request,
                AskResponse(reply=reply, mode="consolidated_tool", tool_used=ltm_mode, steps_count=1, latency_ms=latency_ms),
                conv_id,
            )
            yield {"event": "delta", "content": resp.reply}
            yield {"event": "done", **resp.model_dump()}
            return

        should_stream_tutor = deep_mode
        if not should_stream_tutor and is_deep_tutor_intent(request.query):
            matched_tool, _ = route_query_two_stage(request.query)
            if matched_tool is None:
                should_stream_tutor = True

        if should_stream_tutor:
            final_reply = ""
            tutor_tag = "tutor_synthesis"
            for ev_type, payload in stream_deep_tutor_synthesis(
                request.query,
                request.device_name,
                conversation_id=conv_id,
            ):
                if ev_type == "delta":
                    yield {"event": "delta", "content": payload}
                elif ev_type == "done":
                    final_reply, tutor_tag = payload
            latency_ms = max(1, int((time.perf_counter() - started) * 1000))
            _record_session_turn(session_key, request.query, "consolidated_tool", None, None, None, final_reply)
            resp = _persist_turn_and_chat_history(
                request,
                AskResponse(
                    reply=final_reply,
                    mode="consolidated_tool",
                    tool_used=tutor_tag,
                    steps_count=1,
                    latency_ms=latency_ms,
                ),
                conv_id,
            )
            yield {"event": "done", **resp.model_dump()}
            return

    resp = process_ask(request, force_react=force_react)
    yield {"event": "delta", "content": resp.reply}
    yield {"event": "done", **resp.model_dump()}


def _process_ask_core(
    request: AskRequest,
    session_key: str,
    conv_id: str | None = None,
    force_react: bool = False,
) -> AskResponse:
    """Internal Wake execution core handling Fast Reflex, Deep Tutor, and ReAct paths."""
    started = time.perf_counter()
    intent_signature = normalize_intent_signature(request.query)
    deep_mode = bool(getattr(request, "deep_mode", False))

    if not force_react:
        # 0A: Natural Vietnamese greeting & dynamic capability reflex
        conv = _handle_greeting_or_capability(request.query)
        if conv is not None:
            reply, conv_mode = conv
            latency_ms = max(1, int((time.perf_counter() - started) * 1000))
            _record_session_turn(session_key, request.query, "consolidated_tool", None, None, None, reply)
            return AskResponse(
                reply=reply,
                mode="consolidated_tool",
                tool_used=conv_mode,
                steps_count=1,
                latency_ms=latency_ms,
            )

        # 0A-2: Permanent Long-Term Memory reflex (save/recall/delete < 2ms)
        ltm = _handle_long_term_memory_reflex(request.query, request.device_name)
        if ltm is not None:
            reply, ltm_mode = ltm
            latency_ms = max(1, int((time.perf_counter() - started) * 1000))
            _record_session_turn(session_key, request.query, "consolidated_tool", None, None, None, reply)
            return AskResponse(
                reply=reply,
                mode="consolidated_tool",
                tool_used=ltm_mode,
                steps_count=1,
                latency_ms=latency_ms,
            )

        # Opt-in Deep Tutor Mode (never writes wake traces)
        if deep_mode:
            reply, tutor_tag = run_deep_tutor_synthesis(request.query, request.device_name, conversation_id=conv_id)
            latency_ms = max(1, int((time.perf_counter() - started) * 1000))
            _record_session_turn(session_key, request.query, "consolidated_tool", None, None, None, reply)
            return AskResponse(
                reply=reply,
                mode="consolidated_tool",
                tool_used=tutor_tag,
                steps_count=1,
                latency_ms=latency_ms,
            )

        # 0B: Multi-turn short-term session memory follow-up resolution
        followup_resp = _resolve_followup_with_memory(request.query, session_key)
        if followup_resp is not None:
            return followup_resp

        # 0C: Short/ambiguous fragment guardrail (no LLM call, no trace saved)
        guard = _handle_short_fragment_guardrail(request.query)
        if guard is not None:
            reply, guard_mode = guard
            latency_ms = max(1, int((time.perf_counter() - started) * 1000))
            _record_session_turn(session_key, request.query, "consolidated_tool", None, None, None, reply)
            return AskResponse(
                reply=reply,
                mode="consolidated_tool",
                tool_used=guard_mode,
                steps_count=1,
                latency_ms=latency_ms,
            )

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
                latency_ms = max(1, int((time.perf_counter() - started) * 1000))
                _record_session_turn(
                    session_key,
                    request.query,
                    "consolidated_tool",
                    matched_tool.tool_name,
                    args,
                    result,
                    reply,
                )
                return AskResponse(
                    reply=reply,
                    mode="consolidated_tool",
                    tool_used=matched_tool.tool_name,
                    steps_count=1,
                    latency_ms=latency_ms,
                )
            except Exception:
                pass

        # Auto-trigger Deep Tutor for open study plans, code generation, or comparative synthesis
        if is_deep_tutor_intent(request.query):
            reply, tutor_tag = run_deep_tutor_synthesis(request.query, request.device_name, conversation_id=conv_id)
            latency_ms = max(1, int((time.perf_counter() - started) * 1000))
            _record_session_turn(session_key, request.query, "consolidated_tool", None, None, None, reply)
            return AskResponse(
                reply=reply,
                mode="consolidated_tool",
                tool_used=tutor_tag,
                steps_count=1,
                latency_ms=latency_ms,
            )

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

    latency_ms = max(1, int((time.perf_counter() - started) * 1000))
    _record_session_turn(
        session_key,
        request.query,
        "react_reasoning",
        None,
        None,
        None,
        safe_answer,
    )
    return AskResponse(
        reply=safe_answer,
        mode="react_reasoning",
        tool_used=None,
        steps_count=len(safe_steps),
        latency_ms=latency_ms,
    )
