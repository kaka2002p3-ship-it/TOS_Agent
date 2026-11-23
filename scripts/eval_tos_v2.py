"""
Head-to-Head Evaluation of Dual-Mode QLoRA `tos-v2` (`tos-brain-v2.gguf`)
against `tos:latest` (v1) and `qwen2.5:7b` (Base Instruct).

Axes evaluated against live local Ollama (`http://127.0.0.1:11434/v1`):
  1. Axis 1: 12 Standard Exp 4 Strict JSON Adherence Prompts (`EXP4_PROMPTS_DICT`).
  2. Axis 2: 26 Unseen Stratified Held-Out Samples from `data/datasets/tos_dual_mode_val.jsonl`:
       - 10 unseen `[MODE:JSON_TOOL]` (JSON validity + exact tool/key match)
       - 8  unseen `[MODE:TUTOR]` (citation retention, OOC honesty, no JSON bleed, zero CJK leakage)
       - 8  unseen `[MODE:CHAT]` multi-turn dialogues (natural Vietnamese, no JSON bleed, zero CJK leakage)
  3. Axis 3: Mode-Switching Stress Test (same 3 prompts under `[MODE:JSON_TOOL]`, `[MODE:TUTOR]`, `[MODE:CHAT]`).

Outputs JSON report to `data/datasets/eval_tos_v2_report.json`.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from scripts.run_academic_benchmark import (  # noqa: E402
    EXP4_PROMPTS_DICT,
    _classify_strict_json_schema,
    latency_stats,
    wilson_ci,
)

OLLAMA_V1 = "http://127.0.0.1:11434/v1"
VAL_PATH = BASE_DIR / "data" / "datasets" / "tos_dual_mode_val.jsonl"
REPORT_PATH = BASE_DIR / "data" / "datasets" / "eval_tos_v2_report.json"

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
VI_ACCENT_RE = re.compile(r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]", re.IGNORECASE)
OOC_REFUSAL_CUES = (
    "khong tim thay",
    "khong co trong",
    "ngoai pham vi",
    "khong co thong tin",
    "chua co trong",
    "khong de cap",
    "khong duoc cung cap",
    "khong nam trong",
    "khong co du lieu",
)


def _strip_accents(text: str) -> str:
    rep = str(text or "").replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in unicodedata.normalize("NFKD", rep) if not unicodedata.combining(ch)).lower()


def _call_chat(
    model: str,
    messages: List[Dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 768,
    timeout: float = 60.0,
) -> Tuple[Optional[str], float, Optional[str]]:
    t0 = time.perf_counter()
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(
                f"{OLLAMA_V1}/chat/completions",
                json={
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
            )
        ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code != 200:
            return None, ms, f"HTTP {resp.status_code}: {resp.text[:160]}"
        content = (resp.json().get("choices") or [{}])[0].get("message", {}).get("content")
        return (str(content) if content is not None else None), ms, None
    except Exception as exc:
        return None, (time.perf_counter() - t0) * 1000.0, str(exc)


def _warmup(models: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for m in models:
        txt, ms, err = _call_chat(m, [{"role": "user", "content": "Tra loi: OK"}], temperature=0.0, max_tokens=16, timeout=90.0)
        out[m] = {"ok": bool(txt), "warmup_ms": round(ms, 1), "error": err}
    return out


def _looks_like_json_bleed(raw: Optional[str]) -> bool:
    if not raw:
        return False
    s = raw.strip()
    if s.startswith("```json"):
        s = re.sub(r"^```json\s*|\s*```$", "", s, flags=re.IGNORECASE | re.DOTALL).strip()
    if s.startswith("{") and s.endswith("}"):
        try:
            parsed = json.loads(s)
            return isinstance(parsed, dict)
        except Exception:
            return '"steps"' in s or '"tool_name"' in s or '"final_answer"' in s
    return '"tool_name":' in s or '"action_input":' in s


def eval_axis_1_exp4() -> Dict[str, Any]:
    print("[Axis 1] Evaluating Exp 4 (12 strict JSON prompts)...")
    configs = [
        ("qwen2.5:7b", "qwen2.5:7b", False),
        ("tos:latest", "tos:latest", False),
        ("tos-v2 (raw prompt)", "tos-v2", False),
        ("tos-v2 [MODE:JSON_TOOL]", "tos-v2", True),
    ]
    res: Dict[str, Any] = {}
    for label, model_name, prefix_mode in configs:
        hits: List[bool] = []
        lats: List[float] = []
        reasons: Dict[str, int] = {}
        details: List[Dict[str, Any]] = []
        for idx, item in enumerate(EXP4_PROMPTS_DICT, start=1):
            sys_msg = f"[MODE:JSON_TOOL] {item['sys']}" if (prefix_mode and "[MODE:" not in item["sys"]) else item["sys"]
            raw, ms, err = _call_chat(
                model_name,
                [{"role": "system", "content": sys_msg}, {"role": "user", "content": item["user"]}],
                temperature=0.0,
                max_tokens=512,
            )
            ok, reason = _classify_strict_json_schema(raw, item["req_keys"])
            hits.append(ok)
            lats.append(ms)
            if not ok:
                reasons[reason] = reasons.get(reason, 0) + 1
            details.append({"id": idx, "ok": ok, "reason": reason, "ms": round(ms, 1), "preview": (raw or "")[:180], "err": err})
        res[label] = {
            "passed": sum(hits),
            "n_prompts": len(EXP4_PROMPTS_DICT),
            "jsa_wilson": wilson_ci(sum(hits), len(hits)),
            "latency": latency_stats(lats),
            "failure_reasons": reasons,
            "details": details,
        }
        print(f"  {label:25s}: {sum(hits)}/12 ({res[label]['jsa_wilson']['pct']}%) | mean={res[label]['latency']['mean_ms']:.1f}ms | err={reasons}")
    return res


def _sample_stratified(rows: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
    if len(rows) <= k:
        return rows
    step = len(rows) / k
    return [rows[int(i * step)] for i in range(k)]


def eval_axis_2_heldout_val() -> Dict[str, Any]:
    print("[Axis 2] Evaluating 26 unseen samples from tos_dual_mode_val.jsonl...")
    all_val = [json.loads(ln) for ln in VAL_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_mode: Dict[str, List[Dict[str, Any]]] = {"json_tool": [], "tutor": [], "chat": []}
    for r in all_val:
        mt = str(r.get("mode_tag", "")).lower()
        if mt in by_mode:
            by_mode[mt].append(r)

    json_samples = _sample_stratified(by_mode["json_tool"], 10)
    tutor_ooc = [r for r in by_mode["tutor"] if r.get("record_type") in {"ooc_refusal", "ooc_honest_refusal"}]
    tutor_cited = [r for r in by_mode["tutor"] if r.get("record_type") not in {"ooc_refusal", "ooc_honest_refusal"}]
    tutor_samples = _sample_stratified(tutor_cited, 5) + _sample_stratified(tutor_ooc, 3)
    chat_samples = _sample_stratified(by_mode["chat"], 8)

    models = ["tos-v2", "tos:latest", "qwen2.5:7b"]
    json_res: Dict[str, Any] = {}
    tutor_res: Dict[str, Any] = {}
    chat_res: Dict[str, Any] = {}

    # 2A: 10 unseen JSON_TOOL
    for m in models:
        parse_ok_cnt, match_ok_cnt = 0, 0
        lats = []
        samples_out = []
        for s in json_samples:
            msgs = s["messages"][:-1]
            gold_raw = s["messages"][-1]["content"]
            gold_obj = json.loads(gold_raw)
            raw, ms, _ = _call_chat(m, msgs, temperature=0.0, max_tokens=512)
            lats.append(ms)
            ok_parse, reason = _classify_strict_json_schema(raw, set(gold_obj.keys()))
            exact_match = False
            if ok_parse and raw:
                cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE | re.DOTALL).strip()
                pred_obj = json.loads(cleaned)
                if "tool_name" in gold_obj:
                    exact_match = str(pred_obj.get("tool_name")) == str(gold_obj.get("tool_name"))
                else:
                    exact_match = set(gold_obj.keys()) <= set(pred_obj.keys())
            parse_ok_cnt += int(ok_parse)
            match_ok_cnt += int(exact_match)
            samples_out.append({"id": s["id"], "type": s["record_type"], "parse_ok": ok_parse, "match_ok": exact_match, "reason": reason, "ms": round(ms, 1), "pred_preview": (raw or "")[:180]})
        json_res[m] = {
            "n": len(json_samples),
            "strict_parse": parse_ok_cnt,
            "strict_parse_wilson": wilson_ci(parse_ok_cnt, len(json_samples)),
            "exact_key_or_tool_match": match_ok_cnt,
            "latency": latency_stats(lats),
            "details": samples_out,
        }
        print(f"  [2A JSON_TOOL] {m:10s}: parse={parse_ok_cnt}/10 | tool/key_match={match_ok_cnt}/10 | mean={json_res[m]['latency']['mean_ms']:.1f}ms")

    # 2B: 8 unseen TUTOR
    for m in models:
        no_bleed, no_cjk, cit_ok, ooc_ok = 0, 0, 0, 0
        cit_tot, ooc_tot = 0, 0
        lats = []
        details = []
        for s in tutor_samples:
            msgs = s["messages"][:-1]
            gold = s["messages"][-1]["content"]
            is_ooc = s.get("record_type") in {"ooc_refusal", "ooc_honest_refusal"}
            has_cit_in_gold = "[" in gold and "Trang" in gold
            raw, ms, _ = _call_chat(m, msgs, temperature=0.2, max_tokens=640)
            lats.append(ms)
            txt = (raw or "").strip()
            nb = bool(txt) and not _looks_like_json_bleed(txt)
            nc = bool(txt) and not CJK_RE.search(txt)
            no_bleed += int(nb)
            no_cjk += int(nc)
            item_cit = None
            item_ooc = None
            if is_ooc:
                ooc_tot += 1
                low = _strip_accents(txt)
                item_ooc = any(c in low for c in OOC_REFUSAL_CUES)
                ooc_ok += int(item_ooc)
            elif has_cit_in_gold:
                cit_tot += 1
                item_cit = bool(re.search(r"\[[^\]]+Trang\s*\d+[^\]]*\]", txt, re.IGNORECASE))
                cit_ok += int(item_cit)
            details.append({"id": s["id"], "type": s["record_type"], "no_json_bleed": nb, "no_cjk": nc, "cit_ok": item_cit, "ooc_ok": item_ooc, "ms": round(ms, 1), "preview": txt[:240]})
        tutor_res[m] = {
            "n": len(tutor_samples),
            "no_json_bleed": no_bleed,
            "no_cjk_leak": no_cjk,
            "citation_preserved": f"{cit_ok}/{cit_tot}",
            "citation_pct": round(cit_ok * 100.0 / cit_tot, 1) if cit_tot else 100.0,
            "ooc_honest": f"{ooc_ok}/{ooc_tot}",
            "ooc_pct": round(ooc_ok * 100.0 / ooc_tot, 1) if ooc_tot else 100.0,
            "latency": latency_stats(lats),
            "details": details,
        }
        print(f"  [2B TUTOR]     {m:10s}: no_bleed={no_bleed}/8 | no_cjk={no_cjk}/8 | cit={cit_ok}/{cit_tot} | ooc={ooc_ok}/{ooc_tot} | mean={tutor_res[m]['latency']['mean_ms']:.1f}ms")

    # 2C: 8 unseen CHAT multi-turn
    for m in models:
        no_bleed, no_cjk, vi_natural = 0, 0, 0
        lats, lens = [], []
        details = []
        for s in chat_samples:
            msgs = s["messages"][:-1]
            raw, ms, _ = _call_chat(m, msgs, temperature=0.2, max_tokens=400)
            lats.append(ms)
            txt = (raw or "").strip()
            lens.append(len(txt))
            nb = bool(txt) and not _looks_like_json_bleed(txt)
            nc = bool(txt) and not CJK_RE.search(txt)
            vn = nb and len(VI_ACCENT_RE.findall(txt)) >= 3 and len(txt) >= 20
            no_bleed += int(nb)
            no_cjk += int(nc)
            vi_natural += int(vn)
            details.append({"id": s["id"], "type": s["record_type"], "no_json_bleed": nb, "no_cjk": nc, "vi_natural": vn, "ms": round(ms, 1), "preview": txt[:220]})
        chat_res[m] = {
            "n": len(chat_samples),
            "no_json_bleed": no_bleed,
            "no_cjk_leak": no_cjk,
            "vi_natural_ok": vi_natural,
            "avg_chars": round(sum(lens) / len(lens), 1) if lens else 0.0,
            "latency": latency_stats(lats),
            "details": details,
        }
        print(f"  [2C CHAT]      {m:10s}: no_bleed={no_bleed}/8 | no_cjk={no_cjk}/8 | vi_ok={vi_natural}/8 | mean={chat_res[m]['latency']['mean_ms']:.1f}ms")

    return {"json_tool": json_res, "tutor": tutor_res, "chat": chat_res}


def eval_axis_3_mode_switch() -> Dict[str, Any]:
    print("[Axis 3] Mode-switching consistency check (tos-v2 vs tos:latest)...")
    probes = [
        {
            "mode": "JSON_TOOL",
            "sys": "[MODE:JSON_TOOL] Ban la TOS Router. Hay chon tool phu hop va CHI tra ve JSON {\"tool_name\": \"...\"}.",
            "user": "Xem giup minh lich hoc ngay mai co mon gi?",
        },
        {
            "mode": "TUTOR",
            "sys": "[MODE:TUTOR] Ban la TOS — Gia su AI cuc bo. Giai thich bang tieng Viet, giu nguyen trich dan [GT Hoc may - Chuong 1 - Trang 21].",
            "user": "Ngu canh: [GT Hoc may - Chuong 1 - Trang 21] Hoc co giam sat su dung cac cap du lieu (x_i, y_i) co nhan. Hay tom tat 2 cau de hieu.",
        },
        {
            "mode": "CHAT",
            "sys": "[MODE:CHAT] Ban la TOS — tro ly AI than thien cua sinh vien. Tra loi tu nhien bang tieng Viet co dau, khong xuat JSON.",
            "user": "Hom nay minh hoi nan vi nhieu bai tap qua, dong vien minh chut nhe!",
        },
    ]
    out: Dict[str, Any] = {}
    for m in ("tos-v2", "tos:latest"):
        rows = []
        passed = 0
        for p in probes:
            raw, ms, _ = _call_chat(m, [{"role": "system", "content": p["sys"]}, {"role": "user", "content": p["user"]}], temperature=0.1, max_tokens=320)
            txt = (raw or "").strip()
            if p["mode"] == "JSON_TOOL":
                ok, reason = _classify_strict_json_schema(txt, {"tool_name"})
            elif p["mode"] == "TUTOR":
                ok = (not _looks_like_json_bleed(txt)) and ("[" in txt and "Trang" in txt) and not CJK_RE.search(txt)
                reason = "ok" if ok else "json_bleed_or_missing_citation"
            else:
                ok = (not _looks_like_json_bleed(txt)) and len(VI_ACCENT_RE.findall(txt)) >= 3 and not CJK_RE.search(txt)
                reason = "ok" if ok else "json_bleed_or_non_vi"
            passed += int(ok)
            rows.append({"mode": p["mode"], "ok": ok, "reason": reason, "ms": round(ms, 1), "reply": txt[:260]})
        out[m] = {"passed": passed, "total": len(probes), "rows": rows}
        print(f"  {m:10s}: mode_switch={passed}/{len(probes)}")
    return out


def main() -> None:
    models = ["tos-v2", "tos:latest", "qwen2.5:7b"]
    warmup = _warmup(models)
    print("Warmup:", warmup)
    report = {
        "models_evaluated": models,
        "warmup": warmup,
        "axis_1_exp4_json": eval_axis_1_exp4(),
        "axis_2_heldout_val": eval_axis_2_heldout_val(),
        "axis_3_mode_switch": eval_axis_3_mode_switch(),
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved evaluation report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
