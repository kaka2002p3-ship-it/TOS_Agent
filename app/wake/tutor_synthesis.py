"""
Ollama LLM bridge, ReAct reasoning wrapper, and Deep Tutor Synthesis mode
(combining local Book RAG excerpts, schedule context, and Long-Term Memories).
"""

import json
import logging
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterator, List, Optional, Tuple

import httpx

from app.book_rag import _format_clean_excerpt, _format_citation, query_books
from app.core.scheduler import get_ollama_scheduler
from app.logging_utils import get_logger, log_event
from app.schemas import ConsolidatedTool, ReActStep
from app.security import mask_sensitive_data
from app.session_store import get_conversation_messages, list_long_term_memories, search_long_term_memories
from app.wake.config import (
    _VN_DOMAIN_HINT_TOKENS,
    get_ollama_config,
    get_tutor_model_name,
    strip_vietnamese_accents,
)
from app.wake.extractors import get_schedule_filter_keywords

_LOGGER = get_logger("wake.tutor")


def _call_ollama_chat(
    messages: List[Dict[str, str]],
    temperature: float = 0.1,
    timeout: float = 15.0,
    model_override: Optional[str] = None,
    priority: int = 0,
) -> Optional[str]:
    """
    Call Ollama's OpenAI-compatible /chat/completions endpoint under OllamaPriorityScheduler.
    Returns None if Ollama is unreachable or disabled so fallback can run cleanly.
    """
    if os.getenv("TOS_DISABLE_OLLAMA", "0") == "1":
        return None

    base_url, default_model = get_ollama_config()
    model_name = (model_override or "").strip() or default_model
    endpoint = f"{base_url}/chat/completions"

    with get_ollama_scheduler().acquire_sync(priority=priority, label=f"chat:{model_name}"):
        for candidate_model in ([model_name, default_model] if model_name != default_model else [model_name]):
            payload = {
                "model": candidate_model,
                "messages": messages,
                "temperature": temperature,
            }
            try:
                with httpx.Client(timeout=timeout) as client:
                    resp = client.post(endpoint, json=payload)
                    if resp.status_code != 200:
                        continue
                    data = resp.json()
                    choices = data.get("choices") or []
                    if not choices:
                        continue
                    content = choices[0].get("message", {}).get("content")
                    if content:
                        return content
            except Exception as exc:
                log_event(_LOGGER, logging.WARNING, "ollama_chat_attempt_failed", model=candidate_model, error=exc)
                continue
    return None


def _invoke_ollama_chat(
    messages: List[Dict[str, str]],
    temperature: float = 0.1,
    timeout: float = 15.0,
    model_override: Optional[str] = None,
) -> Optional[str]:
    """
    Route Ollama calls through `app.wake_engine._call_ollama_chat` if tests monkeypatched
    the facade module, preserving 100% backward test compatibility.
    """
    facade = sys.modules.get("app.wake_engine")
    patched_fn = getattr(facade, "_call_ollama_chat", None) if facade is not None else None
    if patched_fn is not None and patched_fn is not _call_ollama_chat:
        return patched_fn(messages, temperature=temperature, timeout=timeout)
    return _call_ollama_chat(
        messages,
        temperature=temperature,
        timeout=timeout,
        model_override=model_override,
    )


def _run_react_via_ollama(intent_signature: str, masked_query: str) -> Optional[Tuple[List[ReActStep], str]]:
    """Attempt ReAct reasoning using Ollama LLM and parse structured JSON steps."""
    system_prompt = (
        "Ban la TOS Agent dang o Pha Thuc (Wake Phase). Hay suy nghi tung buoc ro rang bang tieng Viet "
        "trong truong `thought` cua vong lap ReAct, va tra ve DUY NHAT mot doi tuong JSON theo cau truc:\n"
        '{"steps": [{"step_id": 1, "thought": "Suy luan buoc 1...", "action": "...", '
        '"action_input": {}, "observation": "..."}], "final_answer": "..."}\n'
        "Khong dung markdown hay giai thich ngoai JSON."
    )
    rel_mems = search_long_term_memories(masked_query, top_k=3)
    mem_hint = (
        "\nGhi nho ca nhan: " + "; ".join(m["fact_text"] for m in rel_mems)
        if rel_mems
        else ""
    )
    raw = _invoke_ollama_chat(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Intent: {intent_signature}\nYeu cau: {masked_query}{mem_hint}"},
        ],
        temperature=0.1,
        timeout=15.0,
        model_override=get_ollama_config()[1],
    )
    if not raw:
        return None

    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        return None

    try:
        parsed = json.loads(match.group(0))
        raw_steps = parsed.get("steps") or []
        final_answer = str(parsed.get("final_answer") or "").strip()
        if not raw_steps or not final_answer:
            return None
        if '{"steps"' in final_answer or '"final_answer"' in final_answer:
            return None
        steps = [ReActStep.model_validate(s) for s in raw_steps]
        return steps, final_answer
    except Exception as exc:
        log_event(_LOGGER, logging.WARNING, "react_json_parse_failed", error=exc)
        return None


def _collect_schedule_context_for_tutor(query: str) -> str:
    """Collect matching semester schedule metadata when the query mentions subjects/exams/study planning."""
    norm = strip_vietnamese_accents(query)
    if not re.search(
        r"\b(?:lich|mon|thi|on tap|ke hoach|tuan|thu|ngay|giang vien)\b",
        norm,
    ):
        return ""
    try:
        from app.sleep_engine import load_schedule_data

        rows = load_schedule_data()
    except Exception as exc:
        log_event(_LOGGER, logging.WARNING, "tutor_schedule_load_failed", error=exc)
        return ""
    if not rows:
        return ""

    subj_kws, _ = get_schedule_filter_keywords()
    matched_subjs = {canon for kw, canon in subj_kws if re.search(rf"\b{re.escape(kw)}\b", norm)}
    relevant = [
        r
        for r in rows
        if not matched_subjs
        or any(strip_vietnamese_accents(s) in strip_vietnamese_accents(str(r.get("mon_hoc", ""))) for s in matched_subjs)
    ]
    if not relevant:
        return ""

    by_subj: Dict[str, Dict[str, Any]] = {}
    today_iso = datetime.now(timezone(timedelta(hours=7))).strftime("%Y-%m-%d")
    for r in relevant:
        mon = str(r.get("mon_hoc") or "").strip()
        if not mon:
            continue
        entry = by_subj.setdefault(
            mon,
            {
                "gv": str(r.get("giang_vien") or ""),
                "phong": str(r.get("phong_hoc") or ""),
                "upcoming": [],
                "past": [],
            },
        )
        label = f"{r.get('thu', '')} ({r.get('ngay_hoc_vn', '')})"
        if str(r.get("ngay_hoc") or "") >= today_iso:
            entry["upcoming"].append(label)
        else:
            entry["past"].append(label)

    lines = []
    for mon, info in list(by_subj.items())[:5]:
        total_cnt = len(info["upcoming"]) + len(info["past"])
        if info["upcoming"]:
            sess_preview = ", ".join(info["upcoming"][:4])
            lines.append(
                f"- {mon} (GV: {info['gv']}, còn {len(info['upcoming'])}/{total_cnt} buổi sắp tới; gần nhất: {sess_preview})"
            )
        else:
            lines.append(f"- {mon} (GV: {info['gv']}, {total_cnt} buổi — đã kết thúc trước ngày {today_iso})")
    return "\n".join(lines)


def _format_offline_tutor_fallback(
    query: str,
    book_res: Dict[str, Any],
    sched_ctx: str,
    mem_notes: List[str],
) -> str:
    """Structured deterministic synthesis fallback when Ollama is offline/disabled."""
    norm = strip_vietnamese_accents(query)
    chunks = book_res.get("chunks") or []
    parts: List[str] = []

    if re.search(r"\b(?:ke hoach on tap|len ke hoach|lo trinh|de cuong|on tap)\b", norm):
        days_m = re.search(r"(\d+)\s*ngay", norm)
        num_days = max(1, min(7, int(days_m.group(1)))) if days_m else 3
        parts.append(f"Gợi ý kế hoạch ôn tập {num_days} ngày (tổng hợp từ dữ liệu cục bộ):")
        if sched_ctx:
            parts.append(f"**Thông tin môn học liên quan:**\n{sched_ctx}")
        if chunks:
            parts.append("**Trọng tâm kiến thức trích từ giáo trình:**")
            for idx, ch in enumerate(chunks[: min(len(chunks), num_days + 1)], start=1):
                cit = _format_citation(ch["book_title"], ch.get("section_title", ""), ch["page_or_section"])
                day_idx = min(num_days, idx)
                parts.append(f"• **Ngày {day_idx}**: {cit} {_format_clean_excerpt(ch['content'], max_len=240)}")
        else:
            parts.append("• Ngày 1: Hệ thống hóa các khái niệm nền tảng và công thức trọng tâm.\n• Ngày 2: Làm lại bài tập thực hành & phân biệt các thuật toán chính.\n• Ngày 3: Tổng ôn câu hỏi lý thuyết cuối mỗi chương.")
    elif chunks:
        parts.append("Tổng hợp ngữ cảnh liên quan từ kho giáo trình:")
        for idx, ch in enumerate(chunks[:4], start=1):
            cit = _format_citation(ch["book_title"], ch.get("section_title", ""), ch["page_or_section"])
            parts.append(f"{idx}) {cit} {_format_clean_excerpt(ch['content'], max_len=360)}")
    else:
        parts.append(
            "Hiện chế độ tổng hợp AI đang chạy ngoại tuyến (không kết nối Ollama). "
            "Tôi chưa tìm thấy đoạn giáo trình khớp trực tiếp cho câu hỏi này; bạn hãy bật Ollama hoặc hỏi cụ thể tên chương/mục."
        )

    if mem_notes:
        parts.append("\n📌 Ghi nhớ liên quan:\n" + "\n".join(f"• {n}" for n in mem_notes))
    return "\n".join(parts)


def _stream_ollama_chat(
    messages: List[Dict[str, str]],
    temperature: float = 0.25,
    timeout: float = 45.0,
    model_override: Optional[str] = None,
    priority: int = 0,
) -> Iterator[str]:
    """
    Stream text delta chunks from Ollama's OpenAI-compatible /chat/completions endpoint
    under OllamaPriorityScheduler single-VRAM lock.
    Yields nothing when TOS_DISABLE_OLLAMA=1 or unreachable so fallback activates cleanly.
    """
    if os.getenv("TOS_DISABLE_OLLAMA", "0") == "1":
        return

    base_url, default_model = get_ollama_config()
    model_name = (model_override or "").strip() or default_model
    endpoint = f"{base_url}/chat/completions"

    with get_ollama_scheduler().acquire_sync(priority=priority, label=f"stream:{model_name}"):
        for candidate_model in ([model_name, default_model] if model_name != default_model else [model_name]):
            payload = {
                "model": candidate_model,
                "messages": messages,
                "temperature": temperature,
                "stream": True,
            }
            yielded_any = False
            try:
                with httpx.Client(timeout=timeout) as client:
                    with client.stream("POST", endpoint, json=payload) as resp:
                        if resp.status_code != 200:
                            continue
                        for raw_line in resp.iter_lines():
                            line = str(raw_line or "").strip()
                            if not line or not line.startswith("data:"):
                                continue
                            data_str = line[5:].strip()
                            if data_str == "[DONE]":
                                break
                            try:
                                obj = json.loads(data_str)
                            except json.JSONDecodeError:
                                continue
                            choices = obj.get("choices") or []
                            if not choices:
                                continue
                            delta = (choices[0].get("delta") or {}).get("content") or ""
                            if not delta:
                                delta = (choices[0].get("message") or {}).get("content") or ""
                            if delta:
                                yielded_any = True
                                yield str(delta)
                if yielded_any:
                    return
            except Exception as exc:
                log_event(_LOGGER, logging.WARNING, "ollama_stream_attempt_failed", model=candidate_model, error=exc)
                if yielded_any:
                    return
                continue


def _invoke_stream_ollama_chat(
    messages: List[Dict[str, str]],
    temperature: float = 0.25,
    timeout: float = 45.0,
    model_override: Optional[str] = None,
) -> Iterator[str]:
    """Route streaming calls through `app.wake_engine._stream_ollama_chat` if monkeypatched."""
    facade = sys.modules.get("app.wake_engine")
    patched_fn = getattr(facade, "_stream_ollama_chat", None) if facade is not None else None
    if patched_fn is not None and patched_fn is not _stream_ollama_chat:
        yield from patched_fn(messages, temperature=temperature, timeout=timeout)
        return
    yield from _stream_ollama_chat(
        messages,
        temperature=temperature,
        timeout=timeout,
        model_override=model_override,
    )


def _load_recent_conversation_turns(conversation_id: Optional[str], max_turns: int = 4) -> List[Dict[str, str]]:
    """Load recent persisted turns from SQLite chat_messages as alternating chat messages."""
    conv_id = str(conversation_id or "").strip()
    if not conv_id:
        return []
    try:
        conv = get_conversation_messages(conv_id, limit=max(2, max_turns * 2))
    except Exception as exc:
        log_event(_LOGGER, logging.WARNING, "tutor_history_load_failed", error=exc)
        return []
    if not conv or not isinstance(conv.get("messages"), list):
        return []

    turns: List[Dict[str, str]] = []
    for row in conv["messages"][-max_turns:]:
        q_txt = mask_sensitive_data(str(row.get("query") or "").strip())
        raw_a = re.sub(r"^\[(?:1-Step Tool|Memory Follow-up):\s*[^\]]+\]\s*", "", str(row.get("reply") or "").strip())
        a_txt = mask_sensitive_data(raw_a)
        if len(q_txt) > 500:
            q_txt = q_txt[:500].rstrip() + "..."
        if len(a_txt) > 700:
            a_txt = a_txt[:700].rstrip() + "..."
        if q_txt:
            turns.append({"role": "user", "content": q_txt})
        if a_txt:
            turns.append({"role": "assistant", "content": a_txt})
    return turns


_THINKING_SYSTEM_RULE = (
    "\n\nQuy trình suy nghĩ bắt buộc trước khi trả lời:\n"
    "- TRƯỚC KHI viết câu trả lời cho người dùng, hãy luôn suy nghĩ ngắn gọn từng bước bên trong cặp thẻ <think>...</think> bằng tiếng Việt (3-5 gạch đầu dòng): "
    "(1) xác định trọng tâm câu hỏi mới và điều kiện ràng buộc, "
    "(2) kiểm tra dữ liệu cục bộ/công cụ hay cần dùng kiến thức nền, "
    "(3) phác thảo hướng giải quyết & kiểm tra các trường hợp biên, "
    "(4) chốt cấu trúc câu trả lời rõ ràng.\n"
    "- SAU thẻ đóng </think>, mới viết câu trả lời hoàn chỉnh cho người dùng (không lặp lại thẻ <think>)."
)


def parse_thinking_and_reply(raw_text: str) -> Tuple[Optional[str], str]:
    """Split an LLM response into (thinking, reply), safely handling missing or unclosed <think> tags."""
    text = str(raw_text or "").strip()
    if not text:
        return None, ""
    closed = re.search(r"<think>(.*?)</think>", text, flags=re.IGNORECASE | re.DOTALL)
    if closed:
        thinking = closed.group(1).strip() or None
        reply = (text[: closed.start()] + text[closed.end() :]).strip()
        reply = re.sub(r"</?think>", "", reply, flags=re.IGNORECASE).strip()
        return thinking, reply

    unclosed = re.search(r"<think>(.*)$", text, flags=re.IGNORECASE | re.DOTALL)
    if unclosed:
        thinking = unclosed.group(1).strip() or None
        prefix = text[: unclosed.start()].strip()
        if prefix:
            return thinking, prefix
        return thinking, (thinking or "")

    cleaned = re.sub(r"</?think>", "", text, flags=re.IGNORECASE).strip()
    return None, cleaned


def iter_thinking_and_answer_events(token_iter: Iterator[str]) -> Iterator[Tuple[str, str]]:
    """
    Stateful streaming splitter converting token chunks into ("thinking", text) and ("delta", text)
    while buffering tag prefixes so `<think>` / `</think>` never leak across split token boundaries.
    """
    state = "INIT"
    buf = ""
    strip_answer_leading = False
    open_tag = "<think>"
    close_tag = "</think>"
    hold_tail = len(close_tag) - 1  # 7 chars

    for raw_chunk in token_iter:
        if not raw_chunk:
            continue
        buf += str(raw_chunk)

        while buf:
            if state == "INIT":
                trimmed = buf.lstrip()
                if not trimmed:
                    break
                lower_t = trimmed.lower()
                if lower_t.startswith(open_tag):
                    tag_end = buf.lower().find(open_tag) + len(open_tag)
                    buf = buf[tag_end:].lstrip("\r\n")
                    state = "THINKING"
                    continue
                if open_tag.startswith(lower_t):
                    break
                state = "ANSWER"
                yield ("delta", buf)
                buf = ""
                break

            if state == "THINKING":
                close_idx = buf.lower().find(close_tag)
                if close_idx != -1:
                    think_part = buf[:close_idx]
                    if think_part:
                        yield ("thinking", think_part)
                    buf = buf[close_idx + len(close_tag) :]
                    state = "ANSWER"
                    strip_answer_leading = True
                    continue
                if len(buf) > hold_tail:
                    emit = buf[:-hold_tail]
                    buf = buf[-hold_tail:]
                    if emit:
                        yield ("thinking", emit)
                break

            # state == "ANSWER"
            if strip_answer_leading:
                buf = buf.lstrip("\r\n")
                if not buf:
                    break
                strip_answer_leading = False
            yield ("delta", buf)
            buf = ""
            break

    if buf:
        if state == "INIT":
            yield ("delta", buf)
        elif state == "THINKING":
            tail = re.sub(r"</?think>", "", buf, flags=re.IGNORECASE)
            if tail:
                yield ("thinking", tail)
        else:
            if strip_answer_leading:
                buf = buf.lstrip("\r\n")
            if buf:
                yield ("delta", buf)


def format_react_steps_as_thinking(steps: List[ReActStep]) -> Optional[str]:
    """Format verified ReAct reasoning steps into readable Vietnamese thinking notes."""
    if not steps:
        return None
    if all(s.action in {"unverified_fallback", "direct_reasoning"} for s in steps):
        return None
    lines: List[str] = []
    for idx, step in enumerate(steps, start=1):
        thought = str(step.thought or "").strip()
        action = str(step.action or "").strip()
        obs = str(step.observation or "").strip()
        line = f"Bước {idx}: {thought}"
        if action:
            line += f" -> [{action}]"
        if obs:
            line += f" ({obs})"
        lines.append(line)
    text = "\n".join(lines).strip()
    return text or None


_WEEKDAYS_VI_TUTOR = (
    "Thứ 2",
    "Thứ 3",
    "Thứ 4",
    "Thứ 5",
    "Thứ 6",
    "Thứ 7",
    "Chủ Nhật",
)
_FAKE_TOOL_PREFIX_RE = re.compile(r"^\[(?:1-Step Tool|Memory Follow-up):\s*[^\]]+\]\s*", flags=re.IGNORECASE)


def _strip_fake_tool_prefix(text: str) -> str:
    return _FAKE_TOOL_PREFIX_RE.sub("", str(text or "")).strip()


def _run_grounded_tool_for_deep_mode(query: str) -> Optional[Tuple[str, str, Any]]:
    """
    Execute matching local deterministic/sandbox tool (< 5ms, 0 extra LLM calls) so Deep Tutor
    is grounded in exact schedule, calendar, calculation, or Book RAG facts instead of guessing.
    """
    from app.sleep_engine import execute_in_sandbox
    from app.wake.extractors import _extract_parameters_for_tool, _format_tool_output
    from app.wake.router import (
        _high_confidence_system1_match,
        _is_casual_chatter_ood,
        _verify_candidate_deterministic,
        retrieve_top_k_tools,
    )

    if _is_casual_chatter_ood(query):
        return None
    top_candidates = retrieve_top_k_tools(query, top_k=3)
    matched_tool = _high_confidence_system1_match(query, top_candidates)
    if matched_tool is None:
        matched_tool = _verify_candidate_deterministic(query, top_candidates)
    if matched_tool is None:
        return None
    try:
        args = _extract_parameters_for_tool(matched_tool, query)
        timeout_val = 15.0 if matched_tool.tool_name == "book_qa_tool" else 2.0
        result = execute_in_sandbox(
            matched_tool.python_code,
            matched_tool.tool_name,
            args,
            timeout_sec=timeout_val,
        )
        formatted = _strip_fake_tool_prefix(_format_tool_output(matched_tool, result))
        return matched_tool.tool_name, formatted, result
    except Exception as exc:
        log_event(_LOGGER, logging.WARNING, "tutor_grounded_tool_failed", tool_name=matched_tool.tool_name, error=exc)
        return None


def _prepare_deep_tutor_payload(
    query: str,
    device_name: str = "",
    conversation_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble real UTC+7 time, grounded tool/RAG facts, schedule context, LTM facts, and clean chat history."""
    from app.wake.extractors import extract_book_qa_params

    safe_query = mask_sensitive_data(query)
    now_vn = datetime.now(timezone(timedelta(hours=7)))
    weekday_vn = _WEEKDAYS_VI_TUTOR[now_vn.weekday()]
    time_banner = (
        f"{weekday_vn}, ngày {now_vn.strftime('%d/%m/%Y')} "
        f"({now_vn.strftime('%Y-%m-%d')}), giờ Việt Nam: {now_vn.strftime('%H:%M')} (UTC+7)"
    )

    grounded = _run_grounded_tool_for_deep_mode(query)
    book_res: Dict[str, Any] = {"found": False, "chunks": []}
    sched_ctx = ""

    if grounded is not None:
        g_tool_name, g_text, g_result = grounded
        if g_tool_name == "book_qa_tool" and isinstance(g_result, dict):
            book_res = dict(g_result)
            if not book_res.get("locked_book_title"):
                bf = extract_book_qa_params(query).get("book_filter", "").strip()
                if bf:
                    book_res["locked_book_title"] = bf
        if g_tool_name != "class_schedule_tool":
            sched_ctx = _collect_schedule_context_for_tutor(query)
    else:
        g_tool_name, g_text, g_result = "", "", None
        book_filter = extract_book_qa_params(query).get("book_filter", "")
        if book_filter or _should_lookup_books_for_new_question(query) or re.search(
            r"\b(?:on tap|ke hoach|so sanh|phan biet|hoc|bai thi)\b",
            strip_vietnamese_accents(query),
        ):
            book_res = query_books(query, book_filter=book_filter, top_k=4, use_llm=False)
        sched_ctx = _collect_schedule_context_for_tutor(query)

    chunks = (book_res.get("chunks") or []) if book_res.get("found") else []

    all_ltms = list_long_term_memories(limit=15)
    mem_notes = [
        str(m.get("fact_text") or "").strip()
        for m in all_ltms
        if m.get("fact_key") not in {"user_name", "user_profile"} and m.get("fact_text")
    ][:5]
    profile_facts = [
        str(m.get("fact_text") or "").strip()
        for m in all_ltms
        if m.get("fact_key") in {"user_name", "user_profile"} and m.get("fact_text")
    ]

    context_blocks: List[str] = [f"Thời gian thực tế hiện tại:\n- {time_banner}"]
    if grounded is not None and g_text and g_tool_name != "book_qa_tool":
        context_blocks.append(f"Kết quả tra cứu/tính toán CHÍNH XÁC từ công cụ cục bộ ({g_tool_name}):\n{g_text}")
    if profile_facts:
        context_blocks.append("Hồ sơ người học:\n" + "\n".join(f"- {p}" for p in profile_facts))
    if mem_notes:
        context_blocks.append("Ghi nhớ / nhắc nhở của người học:\n" + "\n".join(f"- {n}" for n in mem_notes))
    if sched_ctx:
        context_blocks.append("Dữ liệu thời khóa biểu liên quan:\n" + sched_ctx)
    locked_book = str(book_res.get("locked_book_title") or "").strip()
    if book_res.get("found"):
        if locked_book:
            context_blocks.append(f"Sách đang khóa truy vấn (CHỈ dùng nội dung sách này): {locked_book}")
        summary_txt = str(book_res.get("summary") or "").strip()
        if summary_txt:
            context_blocks.append("Tổng hợp chính xác từ kho giáo trình:\n" + summary_txt[:1800])
        if chunks:
            book_lines = []
            for idx, ch in enumerate(chunks[:5], start=1):
                cit = _format_citation(ch["book_title"], ch.get("section_title", ""), ch["page_or_section"])
                body = _format_clean_excerpt(ch["content"], max_len=520)
                book_lines.append(f"{idx}) {cit} {body}")
            context_blocks.append("Trích đoạn chi tiết từ kho giáo trình cục bộ:\n" + "\n".join(book_lines))
    elif locked_book or (grounded is not None and g_tool_name == "book_qa_tool"):
        missing_summary = str(book_res.get("summary") or "").strip()
        context_blocks.append(
            f"Sách người dùng hỏi: {locked_book or 'tài liệu cục bộ'} — KHÔNG TÌM THẤY nội dung khớp trong cuốn sách này. "
            f"Tuyệt đối KHÔNG lấy nội dung sách khác thế vào."
            + (f"\nChi tiết: {missing_summary}" if missing_summary else "")
        )

    system_prompt = (
        "[MODE:TUTOR] Bạn là TOS — Gia sư AI cá nhân chạy cục bộ của sinh viên. "
        "Hãy trả lời hoàn toàn bằng tiếng Việt tự nhiên, mạch lạc, dùng Markdown rõ ràng (tiêu đề nhỏ, gạch đầu dòng, bảng so sánh hoặc khối code Python nếu phù hợp).\n"
        "Quy tắc BẮT BUỘC:\n"
        "1. Tuyệt đối tuân theo 'Thời gian thực tế hiện tại' và 'Kết quả tra cứu/tính toán CHÍNH XÁC từ công cụ cục bộ' (nếu có); không tự đoán ngày hôm nay khác đi, không bịa lịch học hay con số tính toán.\n"
        "2. Khi người dùng hỏi cụ thể một cuốn sách/chương (ví dụ Hands-On Data Preprocessing vs GT Hoc may) mà ngữ cảnh báo KHÔNG TÌM THẤY, phải nói rõ không có thông tin khớp trong cuốn sách đó, tuyệt đối KHÔNG lấy nhầm nội dung sách khác thế vào.\n"
        "3. Khi trích dẫn nội dung từ sách có trong ngữ cảnh, giữ nguyên thẻ nguồn dạng [Tên sách - Mục - Trang] để người dùng bấm mở thẳng tới trang PDF.\n"
        "4. KHÔNG viết tiền tố giả dạng `[1-Step Tool: ...]` trong câu trả lời."
        + _THINKING_SYSTEM_RULE
    )
    try:
        from app.memory.dreaming import DreamingEngine

        rules_prompt = DreamingEngine().get_active_rules_prompt(max_rules=10)
        if rules_prompt:
            system_prompt += rules_prompt
    except Exception as exc:
        log_event(_LOGGER, logging.WARNING, "tutor_dreaming_rules_skip", error=exc)
    history_turns = _load_recent_conversation_turns(conversation_id, max_turns=4)
    user_prompt = (
        f"Câu hỏi / Yêu cầu: {safe_query}\n\n"
        + "Ngữ cảnh cục bộ đã truy xuất:\n"
        + "\n\n".join(context_blocks)
    )
    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    messages.extend(history_turns)
    messages.append({"role": "user", "content": user_prompt})
    return {
        "messages": messages,
        "book_res": book_res,
        "sched_ctx": sched_ctx,
        "mem_notes": mem_notes,
    }


_THINK_RAG_STOPWORDS = frozenset(
    {
        "tai", "sao", "cho", "hoi", "cach", "the", "nao", "voi", "cua", "nhung",
        "ngay", "mau", "trong", "khi", "ban", "mot", "cac", "nhu", "lam", "giup",
        "duoc", "nay", "kia", "day", "ve", "la", "gi", "co", "khong", "vao",
        "tai", "tu", "den", "tren", "duoi", "ngoai", "sau", "truoc",
    }
)


def _should_lookup_books_for_new_question(query: str) -> bool:
    """Only query local textbooks for unseen questions that plausibly relate to books/study/coding."""
    norm = strip_vietnamese_accents(query)
    return bool(
        re.search(
            r"\b(?:sach|tai lieu|giao trinh|chuong|hoc may|machine learning|deep learning|python|pandas|du lieu|mo hinh|thuat toan|mang no ron|no ron|hoi quy|phan loai|phan cum|tri tue nhan tao|toan|xac suat|thong ke|lap trinh)\b",
            norm,
        )
    )


def _filter_relevant_chunks_for_new_question(query: str, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep only chunks sharing >= 2 meaningful content tokens with the query."""
    q_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9]+", strip_vietnamese_accents(query))
        if len(tok) >= 3 and tok not in _THINK_RAG_STOPWORDS
    }
    if len(q_tokens) < 2:
        return []
    kept: List[Dict[str, Any]] = []
    for ch in chunks:
        blob = strip_vietnamese_accents(
            f"{ch.get('book_title', '')} {ch.get('section_title', '')} {ch.get('content', '')}"
        )
        c_tokens = set(re.findall(r"[a-z0-9]+", blob))
        if len(q_tokens & c_tokens) >= 2:
            kept.append(ch)
    return kept


def _prepare_new_question_thinking_payload(
    query: str,
    device_name: str = "",
    conversation_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble lightweight local context and explicit <think> reasoning prompt for brand-new unseen questions."""
    safe_query = mask_sensitive_data(query)
    book_res: Dict[str, Any] = {"found": False, "chunks": []}
    chunks: List[Dict[str, Any]] = []
    if _should_lookup_books_for_new_question(query):
        book_res = query_books(query, book_filter="", top_k=2, use_llm=False)
        raw_chunks = (book_res.get("chunks") or []) if book_res.get("found") else []
        chunks = _filter_relevant_chunks_for_new_question(query, raw_chunks)
    rel_mems = search_long_term_memories(safe_query, top_k=3)

    context_blocks: List[str] = []
    if rel_mems:
        context_blocks.append(
            "Ghi nhớ liên quan:\n" + "\n".join(f"- {m['fact_text']}" for m in rel_mems if m.get("fact_text"))
        )
    if chunks:
        book_lines = []
        for idx, ch in enumerate(chunks[:2], start=1):
            cit = _format_citation(ch["book_title"], ch.get("section_title", ""), ch["page_or_section"])
            book_lines.append(f"{idx}) {cit} {_format_clean_excerpt(ch['content'], max_len=400)}")
        context_blocks.append("Tài liệu cục bộ liên quan:\n" + "\n".join(book_lines))

    system_prompt = (
        "[MODE:THINK] Bạn là TOS — Trợ lý AI thông minh chạy cục bộ. "
        "Người dùng vừa đặt một CÂU HỎI MỚI chưa có sẵn công cụ System-1 chuyên biệt.\n"
        "Quy tắc:\n"
        "1. Chỉ sử dụng và trích dẫn ngữ cảnh cục bộ nếu nó trả lời trực tiếp câu hỏi; nếu không có ngữ cảnh cục bộ, hãy tự suy luận theo kiến thức khoa học chuẩn xác trong <think>...</think> rồi trả lời rõ ràng bằng tiếng Việt.\n"
        "2. Không bịa số liệu cá nhân, lịch học hoặc trích dẫn sách nếu không có trong ngữ cảnh cung cấp; nếu câu hỏi hỏi về dữ liệu riêng không tồn tại trong hệ thống cục bộ, hãy nói rõ giới hạn trung thực.\n"
        "3. Trả lời bằng tiếng Việt tự nhiên, mạch lạc, rõ ý."
        + _THINKING_SYSTEM_RULE
    )
    try:
        from app.core.skill_router import get_skill_router
        from app.memory.dreaming import DreamingEngine

        rules_prompt = DreamingEngine().get_active_rules_prompt(max_rules=10)
        if rules_prompt:
            system_prompt += rules_prompt
        skill_hint = get_skill_router().build_compact_tool_prompt(safe_query, max_skills=2)
        if skill_hint:
            system_prompt += f"\n{skill_hint}"
    except Exception as exc:
        log_event(_LOGGER, logging.WARNING, "thinking_linger_context_skip", error=exc)
    history_turns = _load_recent_conversation_turns(conversation_id, max_turns=3)
    user_prompt = (
        f"Câu hỏi mới: {safe_query}\n\n"
        + (
            "Ngữ cảnh tham khảo cục bộ:\n" + "\n\n".join(context_blocks)
            if context_blocks
            else "Đây là câu hỏi mở ngoài 19 công cụ nhanh; hãy suy luận kỹ trong <think>...</think> rồi trả lời chính xác."
        )
    )
    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    messages.extend(history_turns)
    messages.append({"role": "user", "content": user_prompt})
    return {"messages": messages, "book_res": book_res}


def run_deep_tutor_synthesis_with_thinking(
    query: str,
    device_name: str = "",
    conversation_id: Optional[str] = None,
) -> Tuple[str, str, Optional[str]]:
    """
    Deep Tutor Mode returning `(reply, tool_tag, thinking)`.
    Extracts `<think>...</think>` when emitted by Ollama and keeps `reply` clean.
    """
    prep = _prepare_deep_tutor_payload(query, device_name=device_name, conversation_id=conversation_id)
    book_res = prep["book_res"]
    if book_res.get("locked_book_title") and not book_res.get("found"):
        refusal = mask_sensitive_data(str(book_res.get("summary") or "Không tìm thấy thông tin trong cuốn sách đã chọn."))
        return refusal, "book_qa_tool", None
    llm_answer = _invoke_ollama_chat(
        messages=prep["messages"],
        temperature=0.25,
        timeout=35.0,
        model_override=get_tutor_model_name(),
    )
    if llm_answer and llm_answer.strip():
        raw_thinking, clean_reply = parse_thinking_and_reply(llm_answer)
        safe_thinking = mask_sensitive_data(raw_thinking) if raw_thinking else None
        safe_reply = mask_sensitive_data(_strip_fake_tool_prefix(clean_reply or llm_answer.strip()))
        return safe_reply, "tutor_synthesis", safe_thinking

    offline_reply = _format_offline_tutor_fallback(query, prep["book_res"], prep["sched_ctx"], prep["mem_notes"])
    return mask_sensitive_data(offline_reply), "tutor_synthesis_offline", None


def run_deep_tutor_synthesis(
    query: str,
    device_name: str = "",
    conversation_id: Optional[str] = None,
) -> Tuple[str, str]:
    """Backward-compatible wrapper returning `(reply, tool_tag)`."""
    reply, tag, _thinking = run_deep_tutor_synthesis_with_thinking(
        query,
        device_name=device_name,
        conversation_id=conversation_id,
    )
    return reply, tag


def stream_deep_tutor_synthesis(
    query: str,
    device_name: str = "",
    conversation_id: Optional[str] = None,
) -> Iterator[Tuple[str, Any]]:
    """
    Streaming Deep Tutor variant: yields ("thinking", chunk) during `<think>...</think>`,
    ("delta", chunk) for the answer, then ("done", (final_masked_reply, tool_tag, final_masked_thinking)).
    """
    prep = _prepare_deep_tutor_payload(query, device_name=device_name, conversation_id=conversation_id)
    book_res = prep["book_res"]
    if book_res.get("locked_book_title") and not book_res.get("found"):
        refusal = mask_sensitive_data(str(book_res.get("summary") or "Không tìm thấy thông tin trong cuốn sách đã chọn."))
        yield ("delta", refusal)
        yield ("done", (refusal, "book_qa_tool", None))
        return
    thinking_chunks: List[str] = []
    answer_chunks: List[str] = []
    saw_any = False

    token_stream = _invoke_stream_ollama_chat(
        messages=prep["messages"],
        temperature=0.25,
        timeout=45.0,
        model_override=get_tutor_model_name(),
    )
    for ev_type, chunk in iter_thinking_and_answer_events(token_stream):
        saw_any = True
        if ev_type == "thinking":
            thinking_chunks.append(chunk)
            yield ("thinking", chunk)
        else:
            answer_chunks.append(chunk)
            yield ("delta", chunk)

    if saw_any:
        final_thinking = mask_sensitive_data("".join(thinking_chunks).strip()) or None
        final_reply = mask_sensitive_data(_strip_fake_tool_prefix("".join(answer_chunks).strip()))
        if not final_reply and final_thinking:
            final_reply = final_thinking
            yield ("delta", final_reply)
        yield ("done", (final_reply, "tutor_synthesis", final_thinking))
        return

    offline_reply = mask_sensitive_data(
        _format_offline_tutor_fallback(query, prep["book_res"], prep["sched_ctx"], prep["mem_notes"])
    )
    yield ("delta", offline_reply)
    yield ("done", (offline_reply, "tutor_synthesis_offline", None))


def run_new_question_thinking(
    query: str,
    device_name: str = "",
    conversation_id: Optional[str] = None,
) -> Optional[Tuple[str, str, Optional[str]]]:
    """
    Reason step-by-step before answering a genuinely new unseen question via Ollama.
    Returns `(reply, "thinking_synthesis", thinking)` or None when Ollama is offline/disabled.
    """
    prep = _prepare_new_question_thinking_payload(query, device_name=device_name, conversation_id=conversation_id)
    llm_answer = _invoke_ollama_chat(
        messages=prep["messages"],
        temperature=0.25,
        timeout=35.0,
        model_override=get_tutor_model_name(),
    )
    if not llm_answer or not llm_answer.strip():
        return None
    raw_thinking, clean_reply = parse_thinking_and_reply(llm_answer)
    safe_thinking = mask_sensitive_data(raw_thinking) if raw_thinking else None
    safe_reply = mask_sensitive_data(clean_reply or llm_answer.strip())
    return safe_reply, "thinking_synthesis", safe_thinking


def stream_new_question_thinking(
    query: str,
    device_name: str = "",
    conversation_id: Optional[str] = None,
) -> Iterator[Tuple[str, Any]]:
    """
    Streaming variant for brand-new unseen questions: yields ("thinking", chunk),
    ("delta", chunk), then ("done", (final_reply, "thinking_synthesis", final_thinking)).
    Yields nothing when Ollama is offline/disabled so caller can fall back cleanly.
    """
    prep = _prepare_new_question_thinking_payload(query, device_name=device_name, conversation_id=conversation_id)
    thinking_chunks: List[str] = []
    answer_chunks: List[str] = []
    saw_any = False

    token_stream = _invoke_stream_ollama_chat(
        messages=prep["messages"],
        temperature=0.25,
        timeout=45.0,
        model_override=get_tutor_model_name(),
    )
    for ev_type, chunk in iter_thinking_and_answer_events(token_stream):
        saw_any = True
        if ev_type == "thinking":
            thinking_chunks.append(chunk)
            yield ("thinking", chunk)
        else:
            answer_chunks.append(chunk)
            yield ("delta", chunk)

    if not saw_any:
        return

    final_thinking = mask_sensitive_data("".join(thinking_chunks).strip()) or None
    final_reply = mask_sensitive_data("".join(answer_chunks).strip())
    if not final_reply and final_thinking:
        final_reply = final_thinking
        yield ("delta", final_reply)
    yield ("done", (final_reply, "thinking_synthesis", final_thinking))


_VERIFY_ADVISORY_RE = re.compile(
    r"\b(?:tu van|goi y|co nen|nen lam gi|nen an|che do an|giam can|danh gia|nhan xet|"
    r"co cao khong|co nhieu khong|co nang khong|co day qua khong|co on khong|co nguy hiem|"
    r"giai thich tai sao|giai thich vi sao|tai sao lai|sao dat the|sao ton nhieu|cach tiet kiem|sap xep thoi gian)\b"
)

_VERIFY_NUMERIC_TOOLS = frozenset(
    {
        "tinh_thue_vat_va_chiet_khau",
        "tinh_lai_suat_tiet_kiem",
        "tinh_chi_so_bmi",
        "tinh_tien_dien_sinh_hoat",
        "quy_doi_ngoai_te",
        "thong_ke_day_so",
        "tinh_thue_thu_nhap_ca_nhan",
        "tinh_lai_kep_dau_tu",
        "tinh_khoan_vay_tra_gop",
        "chuyen_doi_nhiet_do",
        "tinh_cuoc_van_chuyen",
        "tinh_tien_nuoc_sinh_hoat",
    }
)


def should_verify_tool_output_with_llm(
    tool: ConsolidatedTool,
    query: str,
    args: Dict[str, Any],
    result: Any,
) -> Tuple[bool, str]:
    """
    Selective LLM Output Verification trigger:
      Returns (True, reason) ONLY when extra advice/interpretation is requested,
      sandbox output looks suspiciously empty/zero/errored, hardcoded fallback defaults
      triggered, or a newly self-synthesized custom tool ran.
      Routine deterministic tool queries return (False, "") to keep <10ms fast reflex.
    """
    if os.getenv("TOS_DISABLE_OLLAMA", "0") == "1":
        return False, ""

    norm = strip_vietnamese_accents(query)
    is_explicit_book_lookup = tool.tool_name == "book_qa_tool" and bool(
        re.search(r"\b(?:trong sach|theo sach|giao trinh|tai lieu|trang\s+\d+|chuong\s+\d+)\b", norm)
    )

    if not is_explicit_book_lookup and _VERIFY_ADVISORY_RE.search(norm):
        return True, "interpretive_or_advisory"

    if isinstance(result, dict):
        if result.get("error"):
            return True, "empty_or_error_result"
        if result.get("found") is False and not is_explicit_book_lookup:
            return True, "empty_or_error_result"
        if tool.tool_name in _VERIFY_NUMERIC_TOOLS:
            numeric_keys = ("total_vnd", "final_amount", "tax_vnd", "bmi", "monthly_payment", "total_fee")
            for k in numeric_keys:
                if k in result and (result[k] is None or result[k] == 0):
                    return True, "empty_or_error_result"

    if tool.tool_name == "tinh_chi_so_bmi":
        has_w = bool(re.search(r"\d+(?:[.,]\d+)?\s*(?:kg|ky|can)\b", norm))
        has_h = bool(re.search(r"\b\d\s*m\s*\d{2}\b|\d+(?:[.,]\d+)?\s*(?:cm|m)\b", norm))
        if not (has_w and has_h):
            return True, "suspicious_default_args"
    elif tool.tool_name == "tinh_thue_thu_nhap_ca_nhan":
        if args.get("gross_income") == 20000000.0 and "20" not in query:
            return True, "suspicious_default_args"
    elif tool.tool_name == "tinh_khoang_cach_ngay":
        if args.get("start_date") == "2026-01-01" and "2026-01-01" not in query and "01/01/2026" not in query:
            return True, "suspicious_default_args"

    if tool.intent_signature not in _VN_DOMAIN_HINT_TOKENS:
        return True, "custom_tool_check"

    return False, ""


def _prepare_tool_output_verification_payload(
    query: str,
    tool_name: str,
    args: Dict[str, Any],
    result: Any,
    formatted_reply: str,
    reason: str,
    conversation_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble compact verification prompt so Ollama checks tool output & provides grounded advice."""
    safe_query = mask_sensitive_data(query)
    safe_formatted = mask_sensitive_data(formatted_reply)
    try:
        result_json = json.dumps(result, ensure_ascii=False, default=str)
    except Exception:
        result_json = str(result)
    if len(result_json) > 1200:
        result_json = result_json[:1200] + "...(truncated)"

    if reason == "interpretive_or_advisory":
        system_prompt = (
            "[MODE:VERIFY] Bạn là bộ kiểm chứng và diễn giải đầu ra của TOS Agent. "
            "Công cụ Python Sandbox vừa tính toán chính xác phần dữ liệu cho câu hỏi người dùng.\n"
            "ĐỊNH DẠNG BẮT BUỘC (dòng đầu tiên PHẢI mở thẻ <think>):\n"
            "<think>\n"
            "- Kiểm tra tham số trích xuất (`args`) khớp với dữ liệu người dùng nêu.\n"
            "- Xác nhận kết quả số học từ Python Sandbox hợp lệ.\n"
            "- Phác thảo nội dung giải thích/tư vấn bổ sung.\n"
            "</think>\n"
            "(Câu trả lời hoàn chỉnh bằng tiếng Việt: giữ nguyên chính xác mọi con số do Python Sandbox tính ra, "
            "không tự tính lại làm sai lệch, rồi giải thích/đánh giá/tư vấn rõ ràng theo yêu cầu người dùng.)"
        )
    else:
        system_prompt = (
            "[MODE:VERIFY] Bạn là bộ kiểm chứng đầu ra của TOS Agent. "
            "Hệ thống vừa chạy một công cụ Python Sandbox cho câu hỏi người dùng.\n"
            "ĐỊNH DẠNG BẮT BUỘC (dòng đầu tiên PHẢI mở thẻ <think>):\n"
            "<think>\n"
            "- Kiểm tra công cụ vừa chạy có đúng với yêu cầu câu hỏi không.\n"
            "- Kiểm tra tham số trích xuất (`args`) có khớp với số liệu người dùng nêu hay bị lấy mặc định sai.\n"
            "- Xác nhận kết quả số học từ Sandbox hợp lý.\n"
            "</think>\n"
            "SAU THẺ </think>:\n"
            "- Nếu công cụ ĐÚNG và `args` khớp: giữ nguyên chính xác mọi con số từ Sandbox và giải thích rõ ràng bằng tiếng Việt.\n"
            "- CHỈ mở đầu phần sau </think> bằng đúng chuỗi `[REJECT_TOOL] ` nếu công cụ bị nhầm hoàn toàn hoặc `args` trích sai dữ liệu đầu vào, rồi trả lời trực tiếp chính xác."
        )
    user_prompt = (
        f"Lý do cần kiểm tra: {reason}\n"
        f"Câu hỏi người dùng: {safe_query}\n"
        f"Công cụ đã chạy: {tool_name}\n"
        f"Tham số trích xuất: {json.dumps(args, ensure_ascii=False, default=str)}\n"
        f"Kết quả JSON từ Sandbox: {result_json}\n"
        f"Kết quả định dạng sẵn: {safe_formatted}"
    )
    history_turns = _load_recent_conversation_turns(conversation_id, max_turns=2)
    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    messages.extend(history_turns)
    messages.append({"role": "user", "content": user_prompt})
    return {"messages": messages}


def verify_tool_output_with_llm(
    query: str,
    tool_name: str,
    args: Dict[str, Any],
    result: Any,
    formatted_reply: str,
    reason: str,
    conversation_id: Optional[str] = None,
) -> Optional[Tuple[str, Optional[str], bool]]:
    """
    Verify/enrich a tool output via Ollama LLM.
    Returns `(final_reply, thinking, accepted_tool)` or None if Ollama is unreachable.
    """
    prep = _prepare_tool_output_verification_payload(
        query,
        tool_name,
        args,
        result,
        formatted_reply,
        reason,
        conversation_id=conversation_id,
    )
    llm_answer = _invoke_ollama_chat(
        messages=prep["messages"],
        temperature=0.2,
        timeout=35.0,
        model_override=get_tutor_model_name(),
    )
    if not llm_answer or not llm_answer.strip():
        return None
    raw_thinking, clean_reply = parse_thinking_and_reply(llm_answer)
    accepted_tool = True
    stripped_reply = clean_reply.lstrip()
    if stripped_reply.startswith("[REJECT_TOOL]"):
        accepted_tool = False
        clean_reply = stripped_reply[len("[REJECT_TOOL]") :].lstrip()
    safe_thinking = mask_sensitive_data(raw_thinking) if raw_thinking else None
    safe_reply = mask_sensitive_data(clean_reply or formatted_reply)
    return safe_reply, safe_thinking, accepted_tool


def stream_verify_tool_output_with_llm(
    query: str,
    tool_name: str,
    args: Dict[str, Any],
    result: Any,
    formatted_reply: str,
    reason: str,
    conversation_id: Optional[str] = None,
) -> Iterator[Tuple[str, Any]]:
    """
    Streaming selective LLM verification of a tool output.
    Yields ("thinking", chunk), ("delta", chunk), then ("done", (final_reply, final_thinking, accepted_tool)).
    Yields nothing when Ollama returns empty/unreachable so caller falls back cleanly.
    """
    prep = _prepare_tool_output_verification_payload(
        query,
        tool_name,
        args,
        result,
        formatted_reply,
        reason,
        conversation_id=conversation_id,
    )
    thinking_chunks: List[str] = []
    answer_chunks: List[str] = []
    saw_any = False
    prefix_buf = ""
    prefix_resolved = False
    accepted_tool = True
    reject_marker = "[REJECT_TOOL]"

    token_stream = _invoke_stream_ollama_chat(
        messages=prep["messages"],
        temperature=0.2,
        timeout=45.0,
        model_override=get_tutor_model_name(),
    )
    for ev_type, chunk in iter_thinking_and_answer_events(token_stream):
        saw_any = True
        if ev_type == "thinking":
            thinking_chunks.append(chunk)
            yield ("thinking", chunk)
            continue

        if prefix_resolved:
            answer_chunks.append(chunk)
            yield ("delta", chunk)
            continue

        prefix_buf += chunk
        stripped = prefix_buf.lstrip()
        if not stripped:
            continue
        if stripped.startswith(reject_marker):
            accepted_tool = False
            tail = stripped[len(reject_marker) :].lstrip()
            prefix_resolved = True
            prefix_buf = ""
            if tail:
                answer_chunks.append(tail)
                yield ("delta", tail)
        elif not reject_marker.startswith(stripped):
            prefix_resolved = True
            out = prefix_buf
            prefix_buf = ""
            answer_chunks.append(out)
            yield ("delta", out)

    if not prefix_resolved and prefix_buf:
        stripped = prefix_buf.lstrip()
        if stripped.startswith(reject_marker):
            accepted_tool = False
            tail = stripped[len(reject_marker) :].lstrip()
        else:
            tail = prefix_buf
        if tail:
            answer_chunks.append(tail)
            yield ("delta", tail)

    if not saw_any:
        return

    final_thinking = mask_sensitive_data("".join(thinking_chunks).strip()) or None
    final_reply = mask_sensitive_data("".join(answer_chunks).strip())
    if not final_reply:
        final_reply = mask_sensitive_data(formatted_reply if accepted_tool else (final_thinking or formatted_reply))
        yield ("delta", final_reply)
    yield ("done", (final_reply, final_thinking, accepted_tool))
