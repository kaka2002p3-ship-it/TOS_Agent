"""
Two-Stage Tool Router (Pure-Python TF-IDF Vector Search + Verification Gatekeeper),
keyword conflict guardrails, deep-tutor intent detection, and trace validation helpers.
"""

import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.schemas import ConsolidatedTool, ReActStep, WakeTraceRecord
from app.security import safe_resolve_path
from app.wake.config import (
    _TOOL_UTTERANCE_ROUTES,
    _VN_DOMAIN_HINT_TOKENS,
    expand_vietnamese_synonyms,
    get_ollama_config,
    get_tool_registry_dir,
    get_wake_traces_dir,
    strip_vietnamese_accents,
)
from app.wake.extractors import get_schedule_filter_keywords


def is_deep_tutor_intent(query: str) -> bool:
    """
    Detect open-ended cognitive/learning intents that benefit from contextual synthesis
    rather than rigid 1-step tools or terse rejection (study plans, code generation,
    deep explanation/comparison without hitting a structured domain tool).
    """
    norm = expand_vietnamese_synonyms(strip_vietnamese_accents(query))
    if re.search(
        r"\b(?:ke hoach on tap|len ke hoach|lo trinh hoc|de cuong on tap|on tap \d+ ngay|chuan bi thi|meo thi|tu van hoc)\b",
        norm,
    ):
        return True
    if re.search(r"\b(?:on tap|ke hoach)\b", norm) and re.search(
        r"\b(?:mon|thi|cuoi ky|giua ky|hoc may|bai thi|ngay)\b",
        norm,
    ):
        return True
    if re.search(r"\b(?:viet code|doan code|viet ham|lap trinh|tao script|vi du code)\b", norm):
        return True
    if re.search(r"\b(?:so sanh|phan biet|khac nhau giua)\b", norm) and re.search(r"\b(?:va|voi|hay|so voi)\b", norm):
        return True
    if re.search(r"\b(?:giai thich de hieu|phan tich sau|huong dan chi tiet|tu van giup)\b", norm):
        return True
    return False


def normalize_intent_signature(query: str) -> str:
    """
    Map a Vietnamese or English user query to a canonical snake_case intent_signature.
    Uses word-boundary checks and conflict guardrails to prevent subject-name false triggers.
    """
    norm = expand_vietnamese_synonyms(strip_vietnamese_accents(query))

    if re.search(r"\b(?:tncn|thu nhap ca nhan|nguoi phu thuoc|giam tru gia canh)\b", norm) or (
        re.search(r"\b(?:tien thue|nop thue|dong thue|tinh thue)\b", norm)
        and re.search(r"\b(?:luong|thu nhap|thu ve|thang|nam)\b", norm)
        and "vat" not in norm
    ):
        return "tinh_thue_thu_nhap_ca_nhan"

    if re.search(r"\b(?:lai kep|dau tu tich luy)\b", norm):
        return "tinh_lai_kep_dau_tu"

    if re.search(r"\b(?:tra gop|khoan vay|vay ngan hang|emi)\b", norm):
        return "tinh_khoan_vay_tra_gop"

    if re.search(r"\bslug\b", norm) or (
        re.search(r"\burl\b", norm) and re.search(r"\b(?:chuan hoa|tao|tieu de)\b", norm)
    ):
        return "chuan_hoa_slug_url"

    if re.search(r"\b(?:trich xuat|loc|lay tat ca)\b", norm) and re.search(r"\b(?:email|url|link)\b", norm):
        return "trich_xuat_email_va_url"

    if re.search(r"\b(?:dem tu|so tu|dem ky tu|bao nhieu tu|bao nhieu ky tu)\b", norm):
        return "dem_tu_va_ky_tu"

    is_study_plan_or_code = bool(
        re.search(
            r"\b(?:ke hoach on tap|len ke hoach|lo trinh hoc|de cuong on tap|viet code|doan code|viet ham|lap trinh|tao script)\b",
            norm,
        )
        or (
            re.search(r"\b(?:on tap|ke hoach)\b", norm)
            and re.search(r"\b(?:thi|cuoi ky|giua ky|ngay)\b", norm)
        )
    )

    if (
        not is_study_plan_or_code
        and (
            re.search(
                r"\b(?:trong sach|tai lieu|giao trinh|tra cuu sach|theo sach|quyen sach|cuon sach|sach noi gi|sach noi sao|sach viet gi|tai lieu noi gi|doc sach|kho sach|sach do|quyen do|cuon do|noi dung sach|noi dung cua sach)\b"
                r"|\b(?:chuong|chapter)\s+\d{1,2}\b"
                r"|\b(?:muc|phan|section)\s*\d{1,2}\.\d{1,2}(?:\.\d{1,2})?\b"
                r"|\b(?:chi tiet|noi dung|giai thich|tom tat|doc|xem)\s+(?:ve\s+)?(?:muc\s+|phan\s+)?\d{1,2}\.\d{1,2}(?:\.\d{1,2})?\b",
                norm,
            )
            or (
                re.search(r"\b(?:giai thich|tom tat|tim|hoi|dinh nghia|khai niem|noi sao|noi ve|noi dung|so sanh|phan biet)\b", norm)
                and re.search(r"\b(?:trong sach|tai lieu|giao trinh|sach|chuong|chapter|muc)\b", norm)
            )
            or (
                re.search(
                    r"\b(?:cach xu ly|xu ly|chong|giai thich|khai niem|dinh nghia|cong thuc|tom tat|la gi|chi tiet|tung buoc|cac buoc|hoat dong|thuat toan|phuong phap|mo hinh|dao ham|so sanh|phan biet|uu diem|nhuoc diem|han che|phat hien|chuan hoa|phan cum|phan loai|hoi quy)\b",
                    norm,
                )
                and re.search(
                    r"\b(?:qua khop|overfitting|underfitting|duoi khop|khuyet thieu|missing data|missing values|pandas|boolean masking|entropy|gini|information gain|backpropagation|lan truyen nguoc|cay quyet dinh|decision tree|hoc may|machine learning|hoc co giam sat|supervised learning|hoc khong giam sat|unsupervised learning|hoi quy|regression|ridge|lasso|phan lop|classification|knn|lang gieng|k-means|kmeans|phan cum|clustering|phan cap|naive bayes|bayes|perceptron|svm|vector ho tro|sieu phang|margin|kernel|logistic|sigmoid|softmax|relu|gradient descent|ha doc|dao ham|learning rate|toc do hoc|loss function|ham mat mat|bias|variance|phuong sai|thien lech|outlier|ngoai lai|iqr|z-score|z score|boxplot|min-max|standardization|normalization|pca|dac trung|feature|no-ron|no ron|neural network|vanishing|exploding|silhouette|elbow|xac thuc cheo|cross validation|confusion matrix|ma tran nham lan)\b",
                    norm,
                )
            )
        )
        and not re.search(
            r"\b(?:tieu thuyet|truyen tranh|truyen cuoi|moi mua)\b|\b(?:mua|ban|tang)\b.*\bsach\b",
            norm,
        )
    ):
        return "book_qa_tool"

    has_explicit_sched_words = bool(
        re.search(
            r"\b(?:lich hoc|thoi khoa bieu|tkb|hoc mon gi|hoc nhung mon|nhung mon gi|cac mon hoc|co mon gi|tiet hoc|phong hoc|phong nao|hoc o dau|lich len lop|co tiet|len lop|google meet|link meet|hoc online|thay nao day|co nao day|ai day mon|day o dau)\b",
            norm,
        )
    )
    has_sched_trigger = has_explicit_sched_words
    blocks_loose_schedule = is_study_plan_or_code or bool(
        re.search(
            r"\b(?:la gi|dinh nghia|khai niem|giai thich|cong thuc|thuat toan|so sanh|phan biet|ke hoach|on tap|lo trinh|viet code|viet ham|lap trinh|de cuong"
            r"|giang bai|de hieu|kho hieu|dep trai|xinh gai|vui tinh|hay qua|tuyet voi|thich mon|chan mon)\b",
            norm,
        )
    )
    if (
        not has_sched_trigger
        and not blocks_loose_schedule
        and re.search(r"\b(?:hoc|tiet|mon|phong|meet|online|lich|day|khi nao|ngay nao|tuan|nao|o dau)\b", norm)
        and not re.search(r"\b(?:am lich|duong lich|can chi)\b", norm)
    ):
        if re.search(
            r"\b(?:thu\s*(?:2|3|4|5|6|7|hai|ba|tu|nam|sau|bay)|chu nhat|cn|tuan nay|tuan sau|tuan toi|tuan truoc|trong tuan|ca tuan)\b",
            norm,
        ):
            has_sched_trigger = True
        else:
            subj_kws, teacher_kws = get_schedule_filter_keywords()
            if any(re.search(rf"\b{re.escape(k)}\b", norm) for k, _ in subj_kws) or any(
                re.search(rf"\b{re.escape(k)}\b", norm) for k, _ in teacher_kws
            ):
                has_sched_trigger = True
    if has_sched_trigger:
        return "class_schedule_tool"

    if re.search(r"\b(?:khoang cach ngay|bao nhieu ngay|chenh lech|tu ngay)\b", norm) and re.search(
        r"\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4}", norm
    ):
        return "tinh_khoang_cach_ngay"

    if re.search(
        r"\b(?:am lich|duong lich|can chi|mung may|mung \d+|mong \d+|ram thang|tet am lich|tet nguyen dan|ngay am|lich am|lich van nien|xem ngay|ngay gio|may gio roi|hom nay ngay bao nhieu|hom nay la ngay may|hom nay ngay may|hom nay thu may|nay thu may)\b",
        norm,
    ) or (
        re.search(r"\b(?:hom nay|ngay mai|ngay kia|ngay mot|hom qua|hom kia|nay|bay gio|hien tai)\b", norm)
        and re.search(r"\b(?:ngay may|thu may|may gio|ngay bao nhieu|la ngay gi|nam nao|la thu|ngay gi|bao nhieu)\b", norm)
    ) or (
        re.search(r"\b(?:\d{1,2}/\d{1,2}/\d{4}|\d{4}-\d{2}-\d{2})\b", norm)
        and re.search(r"\b(?:thu may|ngay may|am lich|can chi)\b", norm)
    ):
        return "vn_calendar_tool"

    if re.search(r"\b(?:nhiet do|celsius|fahrenheit|kelvin|do c|do f)\b", norm) or "°c" in query.lower() or "°f" in query.lower():
        return "chuyen_doi_nhiet_do"

    if re.search(r"\b(?:cuoc van chuyen|phi ship|phi giao hang|van chuyen)\b", norm):
        return "tinh_cuoc_van_chuyen"

    if re.search(r"\b(?:tien nuoc|khoi nuoc|m3 nuoc|nuoc sinh hoat)\b", norm):
        return "tinh_tien_nuoc_sinh_hoat"

    if re.search(r"\b(?:tien dien|so dien|kwh|dien sinh hoat)\b", norm):
        return "tinh_tien_dien_sinh_hoat"

    if re.search(r"\b(?:vat|thue|chiet khau|giam gia)\b", norm) and (
        "%" in norm or re.search(r"\b(?:don hang|san pham|gia|tien|mua)\b", norm)
    ):
        return "tinh_thue_vat_va_chiet_khau"

    if re.search(r"\b(?:lai suat|tiet kiem|gui ngan hang|tien lai)\b", norm):
        return "tinh_lai_suat_tiet_kiem"

    if re.search(r"\bbmi\b", norm) or (
        re.search(r"\bchieu cao\b", norm) and re.search(r"\bcan nang\b", norm)
    ):
        return "tinh_chi_so_bmi"

    if re.search(r"\b(?:quy doi|ty gia|ngoai te|usd|eur|jpy)\b", norm):
        return "quy_doi_ngoai_te"

    if re.search(r"\b(?:trung binh|thong ke|tong day so|day so)\b", norm):
        return "thong_ke_day_so"

    tokens = re.findall(r"[a-z]+", norm)
    stop_words = {
        "tinh", "cho", "toi", "la", "bao", "nhieu", "cua", "va", "voi",
        "hay", "giup", "duoc", "thi", "sau", "khi", "mot", "cac", "nay",
    }
    filtered = [t for t in tokens if t not in stop_words][:5]
    if not filtered:
        return "tac_vu_tong_quat"
    return "_".join(filtered)[:50]


_TOOL_REGISTRY_CACHE: Dict[str, Any] = {
    "signature": None,
    "tools": [],
}

_VECTOR_INDEX_CACHE: Dict[str, Any] = {
    "signature": None,
    "tools": [],
    "word_vec": None,
    "char_vec": None,
    "word_mat": None,
    "char_mat": None,
}


def load_registered_tools() -> List[ConsolidatedTool]:
    """Load all valid ConsolidatedTool definitions from data/tool_registry/ (with mtime cache)."""
    registry_dir = get_tool_registry_dir()
    sig_items = []
    file_names = []
    try:
        with os.scandir(registry_dir) as it:
            for entry in it:
                if entry.is_file() and entry.name.endswith(".json"):
                    st = entry.stat()
                    sig_items.append((entry.name, st.st_mtime_ns, st.st_size))
                    file_names.append(entry.name)
    except OSError:
        return []
    sig_items.sort(key=lambda x: x[0])
    file_names.sort()
    sig = (str(registry_dir), tuple(sig_items))
    if _TOOL_REGISTRY_CACHE["signature"] == sig:
        return list(_TOOL_REGISTRY_CACHE["tools"])

    tools: List[ConsolidatedTool] = []
    for name in file_names:
        try:
            safe_path = safe_resolve_path(registry_dir, name)
            payload = json.loads(safe_path.read_text(encoding="utf-8"))
            tools.append(ConsolidatedTool.model_validate(payload))
        except Exception:
            continue
    _TOOL_REGISTRY_CACHE["signature"] = sig
    _TOOL_REGISTRY_CACHE["tools"] = tools
    return list(tools)


def find_matching_tool(intent_signature: str) -> Optional[ConsolidatedTool]:
    """Return a security-verified ConsolidatedTool whose intent_signature matches."""
    for tool in load_registered_tools():
        if tool.security_verified and tool.intent_signature == intent_signature:
            return tool
    return None


def _build_tool_index_document(tool: ConsolidatedTool) -> str:
    """Build bilingual searchable representation of a ConsolidatedTool for Vector Search."""
    schema_props = tool.parameters_schema.get("properties", tool.parameters_schema)
    param_keys = " ".join(str(k).replace("_", " ") for k in schema_props.keys())
    intent_words = tool.intent_signature.replace("_", " ")
    raw_doc = f"{tool.tool_name.replace('_', ' ')} {intent_words} {tool.description} {param_keys}"
    return f"{raw_doc} {strip_vietnamese_accents(raw_doc)}"


def _tokenize_word_ngrams(text: str) -> List[str]:
    """Extract lowercase word 1-grams and 2-grams for pure-Python TF-IDF."""
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    grams = list(tokens)
    for i in range(len(tokens) - 1):
        grams.append(f"{tokens[i]}_{tokens[i + 1]}")
    return grams


def _tokenize_char_wb_ngrams(text: str, min_n: int = 2, max_n: int = 4) -> List[str]:
    """Extract character n-grams inside word boundaries for fuzzy matching."""
    grams: List[str] = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        padded = f" {word} "
        for n in range(min_n, max_n + 1):
            if len(padded) >= n:
                grams.extend(padded[i : i + n] for i in range(len(padded) - n + 1))
    return grams


class _PureTfidfIndex:
    """Lightweight CPU/RAM TF-IDF cosine vector index with zero native DLL dependencies."""

    def __init__(self, docs: List[str], tokenizer_fn: Callable[[str], List[str]]) -> None:
        self._tokenizer = tokenizer_fn
        n_docs = len(docs)
        doc_tf: List[Counter] = [Counter(tokenizer_fn(doc)) for doc in docs]
        df: Counter = Counter()
        for counts in doc_tf:
            df.update(counts.keys())

        self._idf: Dict[str, float] = {
            term: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0
            for term, freq in df.items()
        }
        self._doc_vectors: List[Dict[str, float]] = [
            self._to_l2_vector(counts) for counts in doc_tf
        ]

    def _to_l2_vector(self, counts: Counter) -> Dict[str, float]:
        vec: Dict[str, float] = {}
        norm_sq = 0.0
        for term, tf in counts.items():
            idf = self._idf.get(term)
            if idf is None:
                continue
            weight = (1.0 + math.log(tf)) * idf if tf > 0 else 0.0
            vec[term] = weight
            norm_sq += weight * weight
        norm = math.sqrt(norm_sq)
        if norm > 0.0:
            for term in vec:
                vec[term] /= norm
        return vec

    def score(self, query: str) -> List[float]:
        q_vec = self._to_l2_vector(Counter(self._tokenizer(query)))
        if not q_vec:
            return [0.0] * len(self._doc_vectors)
        return [
            sum(q_weight * doc_vec.get(term, 0.0) for term, q_weight in q_vec.items())
            for doc_vec in self._doc_vectors
        ]


def retrieve_top_k_tools(
    query: str,
    tools: Optional[List[ConsolidatedTool]] = None,
    top_k: int = 3,
) -> List[Tuple[ConsolidatedTool, float]]:
    """
    Stage 1 — Local Vector Search (<10ms):
      Index description, intent_signature, and parameters_schema of verified tools
      using weighted word + char_wb TF-IDF cosine similarity and return Top-K candidates.
    """
    verified_tools = [t for t in (tools if tools is not None else load_registered_tools()) if t.security_verified]
    if not verified_tools:
        return []

    registry_key = str(get_tool_registry_dir())
    signature = (registry_key, tuple((t.tool_name, t.created_at, t.description) for t in verified_tools))

    if _VECTOR_INDEX_CACHE["signature"] != signature:
        docs = [_build_tool_index_document(t) for t in verified_tools]
        word_index = _PureTfidfIndex(docs, _tokenize_word_ngrams)
        char_index = _PureTfidfIndex(docs, _tokenize_char_wb_ngrams)

        utt_docs: List[str] = []
        utt_tool_indices: List[int] = []
        for idx, t in enumerate(verified_tools):
            utterances = list(getattr(t, "utterances", []) or []) + _TOOL_UTTERANCE_ROUTES.get(t.tool_name, [])
            for utt in utterances:
                utt_docs.append(f"{utt} {expand_vietnamese_synonyms(strip_vietnamese_accents(utt))}")
                utt_tool_indices.append(idx)

        utt_word_index = _PureTfidfIndex(utt_docs, _tokenize_word_ngrams) if utt_docs else None
        utt_char_index = _PureTfidfIndex(utt_docs, _tokenize_char_wb_ngrams) if utt_docs else None

        _VECTOR_INDEX_CACHE.update(
            {
                "signature": signature,
                "tools": verified_tools,
                "word_vec": word_index,
                "char_vec": char_index,
                "utt_word_vec": utt_word_index,
                "utt_char_vec": utt_char_index,
                "utt_tool_indices": utt_tool_indices,
            }
        )

    expanded_norm = expand_vietnamese_synonyms(strip_vietnamese_accents(query))
    query_doc = f"{query} {expanded_norm}"
    word_scores = _VECTOR_INDEX_CACHE["word_vec"].score(query_doc)
    char_scores = _VECTOR_INDEX_CACHE["char_vec"].score(query_doc)
    combined_scores = [0.55 * w + 0.45 * c for w, c in zip(word_scores, char_scores)]

    if _VECTOR_INDEX_CACHE.get("utt_word_vec") is not None:
        u_w = _VECTOR_INDEX_CACHE["utt_word_vec"].score(query_doc)
        u_c = _VECTOR_INDEX_CACHE["utt_char_vec"].score(query_doc)
        for tool_idx, w_s, c_s in zip(_VECTOR_INDEX_CACHE["utt_tool_indices"], u_w, u_c):
            u_score = 0.55 * w_s + 0.45 * c_s
            if u_score > combined_scores[tool_idx]:
                combined_scores[tool_idx] = u_score

    ranked = sorted(
        zip(verified_tools, combined_scores),
        key=lambda item: item[1],
        reverse=True,
    )
    return ranked[:top_k]


def _verify_candidate_deterministic(
    query: str,
    top_candidates: List[Tuple[ConsolidatedTool, float]],
) -> Optional[ConsolidatedTool]:
    """
    Deterministic Stage-2 verifier when Ollama is disabled/offline.
    Prevents misrouting unknown queries to unrelated tools while catching paraphrased queries.
    """
    if not top_candidates:
        return None

    norm_query = expand_vietnamese_synonyms(strip_vietnamese_accents(query))
    query_tokens = set(re.findall(r"[a-z0-9]+", norm_query))
    canonical_intent = normalize_intent_signature(query)

    is_casual_book_chatter = bool(
        re.search(r"\b(?:tieu thuyet|truyen tranh|truyen cuoi|moi mua)\b|\b(?:mua|ban|tang)\b.*\bsach\b", norm_query)
    )

    for tool, score in top_candidates:
        if tool.tool_name == "book_qa_tool" and is_casual_book_chatter:
            continue
        if tool.intent_signature == canonical_intent and score >= 0.08:
            return tool

    best_tool, best_score = top_candidates[0]
    if best_tool.tool_name == "book_qa_tool" and is_casual_book_chatter:
        return None
    if (
        best_tool.tool_name in {"class_schedule_tool", "book_qa_tool"}
        and canonical_intent != best_tool.intent_signature
        and is_deep_tutor_intent(query)
    ):
        return None
    if best_score < 0.22:
        return None

    hints = _VN_DOMAIN_HINT_TOKENS.get(best_tool.intent_signature)
    if hints:
        overlap = len(query_tokens & hints)
        if overlap >= 2 or (overlap >= 1 and best_score >= 0.28):
            return best_tool
        return None

    tool_tokens = set(re.findall(r"[a-z0-9]+", strip_vietnamese_accents(_build_tool_index_document(best_tool))))
    if len(query_tokens & tool_tokens) >= 2 and best_score >= 0.25:
        return best_tool
    return None


def _high_confidence_system1_match(
    query: str,
    top_candidates: List[Tuple[ConsolidatedTool, float]],
) -> Optional[ConsolidatedTool]:
    """
    System-1 Fast Reflex gate: returns a tool immediately (< 1ms) only when
    intent signature + semantic score or strong domain overlap unambiguously
    identify the target tool.
    """
    if not top_candidates:
        return None

    norm_query = expand_vietnamese_synonyms(strip_vietnamese_accents(query))
    query_tokens = set(re.findall(r"[a-z0-9]+", norm_query))
    canonical_intent = normalize_intent_signature(query)

    for tool, score in top_candidates:
        if tool.intent_signature == canonical_intent:
            if canonical_intent == "book_qa_tool" and not re.search(
                r"\b(?:tieu thuyet|truyen tranh|truyen cuoi|moi mua)\b|\b(?:mua|ban|tang)\b.*\bsach\b",
                norm_query,
            ):
                return tool
            if score >= 0.15:
                return tool

    best_tool, best_score = top_candidates[0]
    hints = _VN_DOMAIN_HINT_TOKENS.get(best_tool.intent_signature)
    if hints and best_score >= 0.42 and len(query_tokens & hints) >= 2:
        if (
            best_tool.tool_name in {"class_schedule_tool", "book_qa_tool"}
            and canonical_intent != best_tool.intent_signature
            and is_deep_tutor_intent(query)
        ):
            return None
        return best_tool

    return None


def verify_and_select_tool(
    query: str,
    top_candidates: List[Tuple[ConsolidatedTool, float]],
    llm_verify_fn: Optional[Callable[[List[Dict[str, str]]], Optional[str]]] = None,
) -> Optional[ConsolidatedTool]:
    """
    Stage 2 — Two-tier Verification (System-1 Fast Reflex + LLM Verification).
    Returns None if no tool truly fits (routing to Deep Tutor or ReAct reasoning).
    """
    from app.wake.tutor_synthesis import _invoke_ollama_chat

    if not top_candidates:
        return None

    if top_candidates[0][1] < 0.12:
        if normalize_intent_signature(query) == "book_qa_tool":
            norm_q_floor = expand_vietnamese_synonyms(strip_vietnamese_accents(query))
            if not re.search(r"\b(?:tieu thuyet|truyen tranh|truyen cuoi|moi mua)\b|\b(?:mua|ban|tang)\b.*\bsach\b", norm_q_floor):
                book_tool = find_matching_tool("book_qa_tool")
                if book_tool is not None and book_tool.security_verified:
                    return book_tool
        return None

    if llm_verify_fn is None:
        fast_match = _high_confidence_system1_match(query, top_candidates)
        if fast_match is not None:
            return fast_match
        canonical_intent = normalize_intent_signature(query)
        has_custom_candidate = any(t.intent_signature not in _VN_DOMAIN_HINT_TOKENS for t, _ in top_candidates)
        if (
            not has_custom_candidate
            and canonical_intent not in _VN_DOMAIN_HINT_TOKENS
            and not _is_computational_task_query(canonical_intent, query)
        ):
            return _verify_candidate_deterministic(query, top_candidates)

    candidate_map = {t.tool_name: t for t, _ in top_candidates}
    if llm_verify_fn is not None or os.getenv("TOS_DISABLE_OLLAMA", "0") != "1":
        candidates_summary = [
            {
                "tool_name": t.tool_name,
                "description": t.description,
                "parameters_schema": t.parameters_schema,
                "similarity": round(score, 4),
            }
            for t, score in top_candidates
        ]
        messages = [
            {
                "role": "system",
                "content": (
                    "Ban la Bo Dinh Tuyen (Router) cua he thong TOS. "
                    "Kiem tra xem trong danh sach Top-3 cong cu duoi day co cong cu nao "
                    "giai quyet TRON VEN yeu cau cua nguoi dung khong. "
                    "Neu khong co cong cu nao thuc su phu hop (vi du cau hoi kien thuc chung, tho ca, chao hoi, ke hoach on tap, viet code), "
                    'tra ve {"matched": false, "tool_name": null}. '
                    'Chi tra ve DUY NHAT mot doi tuong JSON: {"matched": true/false, "tool_name": "..."}.'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Yeu cau: {query}\n"
                    f"Top-3 ung vien:\n{json.dumps(candidates_summary, ensure_ascii=False, indent=2)}"
                ),
            },
        ]
        caller = llm_verify_fn or (
            lambda msgs: _invoke_ollama_chat(
                msgs,
                temperature=0.0,
                timeout=8.0,
                model_override=get_ollama_config()[1],
            )
        )
        raw = caller(messages)
        if raw:
            match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
            if match:
                try:
                    parsed = json.loads(match.group(0))
                    if parsed.get("matched") is False:
                        return None
                    chosen = str(parsed.get("tool_name") or "").strip()
                    if parsed.get("matched") is True and chosen in candidate_map:
                        return candidate_map[chosen]
                except Exception:
                    pass

    return _verify_candidate_deterministic(query, top_candidates)


def route_query_two_stage(
    query: str,
    top_k: int = 3,
    llm_verify_fn: Optional[Callable[[List[Dict[str, str]]], Optional[str]]] = None,
) -> Tuple[Optional[ConsolidatedTool], List[Tuple[ConsolidatedTool, float]]]:
    """Execute Two-Stage Semantic Vector + Verification routing."""
    top_candidates = retrieve_top_k_tools(query, top_k=top_k)
    selected = verify_and_select_tool(query, top_candidates, llm_verify_fn=llm_verify_fn)
    return selected, top_candidates


def _is_computational_task_query(intent_signature: str, query: str) -> bool:
    """Return True only for structured calculation/data-processing tasks eligible for ReAct/Sleep."""
    if is_deep_tutor_intent(query):
        return False
    calc_intents = set(_VN_DOMAIN_HINT_TOKENS.keys()) - {"vn_calendar_tool", "class_schedule_tool", "book_qa_tool"}
    if intent_signature in calc_intents:
        return True
    norm = strip_vietnamese_accents(query)
    has_task_verb = bool(
        re.search(r"\b(?:tinh|quy doi|chuyen doi|thong ke|dem|trich xuat|chuan hoa|phan tich)\b", norm)
    )
    has_number_or_data = bool(re.search(r"\d", query)) or (":" in query) or ('"' in query)
    return has_task_verb and has_number_or_data


def _is_valid_trace_for_sleep(
    intent_signature: str,
    query: str,
    steps: List[ReActStep],
    final_answer: str,
) -> bool:
    """Strict quality gate blocking fallback, conversational, short, or hallucinated traces from Sleep Loop."""
    if not final_answer or not final_answer.strip():
        return False
    if any(s.action in {"unverified_fallback", "direct_reasoning", "quantum_circuit_analysis"} for s in steps):
        return False
    if "Đã xử lý yêu cầu" in final_answer or "chưa có công cụ chuyên biệt" in final_answer:
        return False
    if len(query.strip()) < 6:
        return False
    if intent_signature in {"chao_hoi", "hoi_kha_nang", "cau_hoi_ngan", "tac_vu_tong_quat", "book_qa_tool"}:
        return False
    if not _is_computational_task_query(intent_signature, query):
        return False
    if (
        intent_signature not in _VN_DOMAIN_HINT_TOKENS
        and not re.search(r"\d", query)
        and re.search(r"\b(?:kwh|dong|vnd|lai suat|trieu)\b", strip_vietnamese_accents(final_answer))
    ):
        return False
    return True


def _persist_wake_trace(record: WakeTraceRecord) -> Path:
    """Safely persist a WakeTraceRecord JSON file into data/wake_traces/."""
    traces_dir = get_wake_traces_dir()
    filename = f"{record.trace_id}.json"
    target_path = safe_resolve_path(traces_dir, filename)
    target_path.write_text(record.model_dump_json(indent=2), encoding="utf-8")
    return target_path
