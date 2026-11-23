"""
Ollama LLM bridge, ReAct reasoning wrapper, and Deep Tutor Synthesis mode
(combining local Book RAG excerpts, schedule context, and Long-Term Memories).
"""

import json
import os
import re
import sys
from typing import Any, Dict, Iterator, List, Optional, Tuple

import httpx

from app.book_rag import _format_clean_excerpt, _format_citation, query_books
from app.schemas import ReActStep
from app.security import mask_sensitive_data
from app.session_store import get_conversation_messages, list_long_term_memories, search_long_term_memories
from app.wake.config import get_ollama_config, get_tutor_model_name, strip_vietnamese_accents
from app.wake.extractors import get_schedule_filter_keywords


def _call_ollama_chat(
    messages: List[Dict[str, str]],
    temperature: float = 0.1,
    timeout: float = 15.0,
    model_override: Optional[str] = None,
) -> Optional[str]:
    """
    Call Ollama's OpenAI-compatible /chat/completions endpoint.
    Returns None if Ollama is unreachable or disabled so fallback can run cleanly.
    """
    if os.getenv("TOS_DISABLE_OLLAMA", "0") == "1":
        return None

    base_url, default_model = get_ollama_config()
    model_name = (model_override or "").strip() or default_model
    endpoint = f"{base_url}/chat/completions"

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
        except Exception:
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
        "Ban la TOS Agent dang o Pha Thuc (Wake Phase). Hay suy luan theo vong lap ReAct "
        "va tra ve DUY NHAT mot doi tuong JSON theo cau truc:\n"
        '{"steps": [{"step_id": 1, "thought": "...", "action": "...", '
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
    except Exception:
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
    except Exception:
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
    for r in relevant:
        mon = str(r.get("mon_hoc") or "").strip()
        if not mon:
            continue
        entry = by_subj.setdefault(
            mon,
            {"gv": str(r.get("giang_vien") or ""), "phong": str(r.get("phong_hoc") or ""), "sessions": []},
        )
        entry["sessions"].append(f"{r.get('thu', '')} ({r.get('ngay_hoc_vn', '')})")

    lines = []
    for mon, info in list(by_subj.items())[:5]:
        sess_preview = ", ".join(info["sessions"][:4])
        lines.append(f"- {mon} (GV: {info['gv']}, tổng {len(info['sessions'])} buổi; các buổi: {sess_preview})")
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
) -> Iterator[str]:
    """
    Stream text delta chunks from Ollama's OpenAI-compatible /chat/completions endpoint.
    Yields nothing when TOS_DISABLE_OLLAMA=1 or unreachable so fallback activates cleanly.
    """
    if os.getenv("TOS_DISABLE_OLLAMA", "0") == "1":
        return

    base_url, default_model = get_ollama_config()
    model_name = (model_override or "").strip() or default_model
    endpoint = f"{base_url}/chat/completions"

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
        except Exception:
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
    except Exception:
        return []
    if not conv or not isinstance(conv.get("messages"), list):
        return []

    turns: List[Dict[str, str]] = []
    for row in conv["messages"][-max_turns:]:
        q_txt = mask_sensitive_data(str(row.get("query") or "").strip())
        a_txt = mask_sensitive_data(str(row.get("reply") or "").strip())
        if len(q_txt) > 500:
            q_txt = q_txt[:500].rstrip() + "..."
        if len(a_txt) > 700:
            a_txt = a_txt[:700].rstrip() + "..."
        if q_txt:
            turns.append({"role": "user", "content": q_txt})
        if a_txt:
            turns.append({"role": "assistant", "content": a_txt})
    return turns


def _prepare_deep_tutor_payload(
    query: str,
    device_name: str = "",
    conversation_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble grounded book chunks, schedule context, LTM facts, and recent conversation turns."""
    safe_query = mask_sensitive_data(query)
    book_res = query_books(query, book_filter="", top_k=4, use_llm=False)
    chunks = book_res.get("chunks") or []
    sched_ctx = _collect_schedule_context_for_tutor(query)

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

    context_blocks: List[str] = []
    if profile_facts:
        context_blocks.append("Hồ sơ người học:\n" + "\n".join(f"- {p}" for p in profile_facts))
    if mem_notes:
        context_blocks.append("Ghi nhớ / nhắc nhở của người học:\n" + "\n".join(f"- {n}" for n in mem_notes))
    if sched_ctx:
        context_blocks.append("Dữ liệu thời khóa biểu liên quan:\n" + sched_ctx)
    if chunks:
        book_lines = []
        for idx, ch in enumerate(chunks[:5], start=1):
            cit = _format_citation(ch["book_title"], ch.get("section_title", ""), ch["page_or_section"])
            body = _format_clean_excerpt(ch["content"], max_len=520)
            book_lines.append(f"{idx}) {cit} {body}")
        context_blocks.append("Trích đoạn từ kho giáo trình cục bộ:\n" + "\n".join(book_lines))

    system_prompt = (
        "[MODE:TUTOR] Bạn là TOS — Gia sư AI cá nhân chạy cục bộ của sinh viên. "
        "Hãy trả lời hoàn toàn bằng tiếng Việt tự nhiên, mạch lạc, dùng Markdown rõ ràng (tiêu đề nhỏ, gạch đầu dòng, bảng so sánh hoặc khối code Python nếu phù hợp).\n"
        "Quy tắc:\n"
        "1. Bám sát ngữ cảnh giáo trình, lịch học, ghi nhớ và các lượt trò chuyện trước đó; tuyệt đối không bịa số liệu hay tên trang sách.\n"
        "2. Khi trích dẫn nội dung từ sách, giữ nguyên thẻ nguồn dạng [Tên sách - Mục - Trang] để người dùng bấm mở thẳng tới trang PDF.\n"
        "3. Trả lời thẳng vào vấn đề, có đầu có đuôi, dễ hiểu."
    )
    history_turns = _load_recent_conversation_turns(conversation_id, max_turns=4)
    user_prompt = (
        f"Câu hỏi / Yêu cầu: {safe_query}\n\n"
        + (
            "Ngữ cảnh cục bộ đã truy xuất:\n" + "\n\n".join(context_blocks)
            if context_blocks
            else "Không có ngữ cảnh tài liệu khớp trực tiếp; hãy giải thích rõ ràng bằng kiến thức chuẩn."
        )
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


def run_deep_tutor_synthesis(
    query: str,
    device_name: str = "",
    conversation_id: Optional[str] = None,
) -> Tuple[str, str]:
    """
    Deep Tutor Mode: Gather grounded context from local books, class schedule, LTM, and
    multi-turn chat history (< 40ms), then synthesize via Ollama with natural Vietnamese tutoring
    instructions (never writes traces to data/wake_traces/).
    """
    prep = _prepare_deep_tutor_payload(query, device_name=device_name, conversation_id=conversation_id)
    llm_answer = _invoke_ollama_chat(
        messages=prep["messages"],
        temperature=0.25,
        timeout=35.0,
        model_override=get_tutor_model_name(),
    )
    if llm_answer and llm_answer.strip():
        return mask_sensitive_data(llm_answer.strip()), "tutor_synthesis"

    offline_reply = _format_offline_tutor_fallback(query, prep["book_res"], prep["sched_ctx"], prep["mem_notes"])
    return mask_sensitive_data(offline_reply), "tutor_synthesis_offline"


def stream_deep_tutor_synthesis(
    query: str,
    device_name: str = "",
    conversation_id: Optional[str] = None,
) -> Iterator[Tuple[str, Any]]:
    """
    Streaming Deep Tutor variant: yields ("delta", token_chunk) progressively during Ollama
    generation, then finishes with ("done", (final_masked_reply, tool_tag)).
    """
    prep = _prepare_deep_tutor_payload(query, device_name=device_name, conversation_id=conversation_id)
    collected: List[str] = []
    for chunk in _invoke_stream_ollama_chat(
        messages=prep["messages"],
        temperature=0.25,
        timeout=45.0,
        model_override=get_tutor_model_name(),
    ):
        collected.append(chunk)
        yield ("delta", chunk)

    full_text = "".join(collected).strip()
    if full_text:
        yield ("done", (mask_sensitive_data(full_text), "tutor_synthesis"))
        return

    offline_reply = mask_sensitive_data(
        _format_offline_tutor_fallback(query, prep["book_res"], prep["sched_ctx"], prep["mem_notes"])
    )
    yield ("delta", offline_reply)
    yield ("done", (offline_reply, "tutor_synthesis_offline"))
