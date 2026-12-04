# TOS (Self-Evolving Wake-Sleep Neuro-Symbolic Agent v3.0): Kiến trúc, Kỹ thuật, Công thức Toán học, Tính Khả thi, Tính Học thuật & Tài liệu Liên quan

> **Nguyên tắc biên soạn:** Toàn bộ số liệu, đường dẫn tệp, hằng số, tham số thuật toán và kết quả thực nghiệm trong tài liệu này được trích xuất trực tiếp từ mã nguồn dự án `D:\TOS_Agent`, nhật ký kiểm thử thực tế, tệp chuẩn [academic_benchmark_v2.json](file:///d:/TOS_Agent/data/datasets/academic_benchmark_v2.json) và tài liệu học thuật đã đối chiếu — **không suy đoán, không nội suy hoặc bịa đặt số liệu**.

---

## 1. Tổng quan Dự án & Hiện trạng Hệ thống Thực tế

**TOS (Task-Oriented System / Self-Evolving Wake-Sleep Agent)** là trợ lý AI cá nhân vận hành cục bộ theo kiến trúc **Song tiến trình Thức–Ngủ (Dual-Process Wake–Sleep Neuro-Symbolic Architecture)** [Kahneman, 2011; Ellis et al., 2021]. Thay vì ép mô hình ngôn ngữ lớn (LLM) 7B tham số phải suy luận lại từ đầu cho các tác vụ lặp đi lặp lại với độ trễ $10\text{–}18\text{ s}$ và rủi ro sai số học, TOS tích lũy vết thực thi hợp lệ trong **Pha Thức (Wake Phase)**, sau đó tự động tổng hợp, tự sửa lỗi, kiểm toán AST/biên và đóng băng thành **Công cụ Biểu tượng (Consolidated Python Tools)** thực thi dưới hộp cát an toàn chỉ trong **$\approx 5.4\text{ ms}$** ở **Pha Ngủ (Sleep Phase)**, kết hợp tinh chỉnh QLoRA chuyên biệt hóa đầu ra JSON.

### 1.1. Môi trường phần cứng & Kho dữ liệu thực đo
- **Phần cứng & hệ điều hành:** `Windows-10-10.0.26300-SP0`, Python `3.11.9`, CPU `13th Gen Intel(R) Core(TM) i9-13900HX`, RAM `15.75 GB`, GPU `NVIDIA GeForce RTX 4060 Laptop GPU` (`8,188 MiB VRAM`).
- **Tập công cụ System-1 đã đóng băng (`data/tool_registry/`):** `19` tệp `.json` đã kiểm định bảo mật AST (`security_verified=True`), bao gồm các công cụ tính toán Việt Nam (điện EVN, nước sinh hoạt, thuế TNCN 7 bậc, VAT/chiết khấu, lãi kép, trả góp EMI, BMI, cước vận chuyển, khoảng cách ngày, thống kê dãy số, chuyển đổi nhiệt độ, quy đổi ngoại tệ), Âm–Dương lịch Can Chi (`vn_calendar_tool`), Thời khóa biểu (`class_schedule_tool`, đọc `60` buổi học / `7` môn từ `schedule.json`), và Tra cứu giáo trình (`book_qa_tool`).
- **Kho tri thức sách cục bộ (`data/books/` & `data/books_index.db`, `21.43 MB`):**
  1. `GT Hoc may.pdf` (Tiếng Việt)
  2. `Hands-On Data Preprocessing in Python_ Learn how to effectively prepare data for successful data analytics-Packt Publishing (2022).pdf` (Tiếng Anh)
  - Tổng cộng **`2,699` chunks**, **`2,699` vector neural 768 chiều** dựng sẵn bằng `nomic-embed-text` lưu trong bảng SQLite `chunk_embeddings`, cùng tệp cache nhị phân trên đĩa `data/books_index.hybrid_cache.pkl` (`28,034.6 KB`).
- **Trạng thái mô hình cục bộ (`ollama list`) & huấn luyện đám mây (Kaggle):**
  - Đang phục vụ cục bộ: **`tos-v2`** (`4.36 GB` GGUF [tos-brain-v2.gguf](file:///d:/TOS_Agent/tos-brain-v2.gguf), QLoRA Dual-Mode v2 trên `Qwen2.5-7B-Instruct`, kích hoạt mặc định `MODEL_NAME=tos-v2` trong `.env` qua `OLLAMA_BASE_URL=http://127.0.0.1:11434/v1`), `tos:latest` (bản QLoRA v1 trên Ollama), `qwen2.5:7b` (`4.7 GB`, `TUTOR_MODEL_NAME` mặc định cho Chế độ Sâu và tổng hợp Sleep), và `nomic-embed-text` (`274 MB`, embedding 768 chiều).
  - Job Kaggle **Dual-Mode SFT (`1,915` mẫu: `1,724` train / `191` val)** trên notebook `caophm/kaggle-train-tos` (version 4, `NvidiaTeslaT4`, Internet On) đã hoàn tất (`COMPLETE`) với `train_runtime = 14,757.21 s` ($\approx 4.10\text{ giờ}$), `train_loss = 0.3523` và nén GGUF Q4_K_M còn `4,460.45 MiB` (`4.36 GB`). Kết quả đối chứng trực tiếp giữa `tos-v2`, `tos:latest` và `qwen2.5:7b` được lưu đầy đủ trong [eval_tos_v2_report.json](file:///d:/TOS_Agent/data/datasets/eval_tos_v2_report.json) và tách biệt rõ với bộ Exp 1–5 trong [academic_benchmark_v2.json](file:///d:/TOS_Agent/data/datasets/academic_benchmark_v2.json).

---

## 2. Kiến trúc Tổng thể Hệ thống (Architecture)

TOS v3.0 tổ chức thành 4 tầng tách biệt trách nhiệm rõ ràng, bảo đảm **0 lượt rò rỉ dữ liệu nhạy cảm** và **không cần kết nối Internet khi vận hành cục bộ** (trừ tùy chọn Telegram hoặc Web Speech API của trình duyệt).

### 2.1. Sơ đồ Kiến trúc 4 Tầng (4-Layer Architecture)

```mermaid
flowchart TD
    UI["Tầng 1: Offline Web UI / SSE / PDF Range 206 / Voice vi-VN / Briefing (app/static/index.html)"]
    SEC["Tầng 2: Lá chắn Bảo mật 3 Lớp (app/security.py)\n1. X-API-Key timing-safe | 2. VN PII Masking | 3. Safe Path Guard"]

    UI -->|"HTTP REST + POST /api/v1/ask/stream (SSE)"| SEC
    SEC --> WAKE

    subgraph WAKE["Tầng 3: Pha Thức — Wake Engine (app/wake_engine.py & app/wake/*)"]
        direction TB
        GUARD["Tầng 0: Greeting, Long-Term Memory Reflex, Follow-up, Short Guardrail"]
        ROUTER["Định tuyến Lai 2 Tầng (app/wake/router.py)\nStage-1 Pure TF-IDF Word+Char -> Stage-2 Gatekeeper & Deep-Intent Guard"]
        SYS1["System-1 Phản xạ Nhanh (app/wake/extractors.py)\n19 Tool AST Sandbox (< 6 ms mean)"]
        BRAG["Hybrid Book RAG (app/book_rag.py & app/book_hybrid.py)\nFTS5 BM25 + CSR TF-IDF + nomic-embed-text (RRF + Guardrails)"]
        TUTOR["Chế độ Sâu SSE Streaming (app/wake/tutor_synthesis.py)\nqwen2.5:7b + 4-turn SQLite History + Grounded Citations"]
        REACT["System-2 ReAct Fallback (tos-v2 JSON -> data/wake_traces/*.json)"]

        GUARD --> ROUTER
        ROUTER -->|"Khớp Fast Tool"| SYS1
        SYS1 -->|"book_qa_tool"| BRAG
        ROUTER -->|"deep_mode hoặc câu hỏi mở"| TUTOR
        ROUTER -->|"Tác vụ mới chưa có tool"| REACT
    end

    MEM["SQLite session_memory.db & app/session_store.py\n(Ngắn hạn, Dài hạn, Hội thoại đa lượt) + app/proactive.py"]
    WAKE <--> MEM

    subgraph SLEEP["Tầng 4: Pha Ngủ — Sleep Engine (app/sleep_engine.py & QLoRA Pipeline)"]
        direction LR
        CLU["1. Gom cụm Trace >= 3 + Thẻ Anti-IPI"]
        SYN["2. Sinh mã Python + Tự sửa 3 vòng (Self-Repair)"]
        AST["3. AST Gatekeeper + LoopGuard + Boundary Tests"]
        GC["4. Lưu tool_registry/, SFT ChatML & GC Trace"]
        CLU --> SYN --> AST --> GC
    end

    REACT -->|"Ghi trace đã che PII"| SLEEP
    GC -.->|"Nạp 1-Step Tool mới"| SYS1
    GC -.->|"build_dual_mode_sft.py (1,915 mẫu) -> Kaggle T4 QLoRA"| REACT
```

### 2.2. Sơ đồ Luồng Thực thi 3 Nhánh (Sequence Diagram)

```mermaid
sequenceDiagram
    actor User as Sinh viên / Client
    participant API as FastAPI + Security (app/main.py)
    participant Wake as Wake Router & Memory (app/wake/*)
    participant Sys1 as Sandbox / Hybrid RAG
    participant LLM as Ollama (tos-v2 / qwen2.5:7b)
    participant Sleep as Sleep Engine + AST Gatekeeper

    User->>API: POST /api/v1/ask hoặc /api/v1/ask/stream (+ X-API-Key)
    API->>API: timing-safe compare_digest & mask PII
    API->>Wake: Kiểm tra Greeting / LTM / Follow-up

    alt Nhánh 1: Khớp System-1 Tool (mean 5.43 ms)
        Wake->>Sys1: Trích xuất tham số & execute_in_sandbox()
        Sys1-->>API: Kết quả chuẩn xác 100% -> lưu chat_messages (0 wake_trace)
    else Nhánh 2: Tra cứu Giáo trình (Hybrid Book RAG)
        Wake->>Sys1: FTS5 BM25 + CSR TF-IDF + nomic-embed-text RRF
        Sys1-->>API: Trích đoạn [Tên sách - Mục - Trang] hoặc từ chối OOC
    else Nhánh 3a: Chế độ Sâu Sư phạm (SSE Streaming)
        Wake->>Sys1: Gom ngữ cảnh Sách + TKB + LTM + 4 lượt lịch sử
        Wake->>LLM: Stream OpenAI-compatible SSE (qwen2.5:7b)
        LLM-->>User: Đẩy từng token delta (không ghi wake_trace)
    else Nhánh 3b: Tác vụ mới -> System-2 ReAct -> Pha Ngủ
        Wake->>LLM: Suy luận ReAct JSON (tos-v2)
        LLM-->>Wake: Các bước Thought/Action/Observation + final_answer
        Wake->>Sleep: Lưu WakeTraceRecord đã mask PII vào data/wake_traces/
        Sleep->>LLM: Khi cụm >= 3 mẫu: tổng hợp hàm Python + Tự sửa tối đa 3 vòng
        Sleep->>Sleep: AST Whitelist + LoopGuard + Boundary Tests + Sandbox Unit Test
        Sleep-->>Sys1: Đóng băng tool_registry/*.json & xuất ChatML SFT
    end
```

### 2.3. Bảng Thành phần Mã nguồn Thực tế

| Tệp / Mô-đun | Số dòng | Vai trò & Trách nhiệm chính |
| :--- | :---: | :--- |
| [main.py](file:///d:/TOS_Agent/app/main.py) | 559 | FastAPI v3.0.0: REST endpoints (`/ask`, `/ask/stream` SSE, `/sleep`, `/sleep/status`, `/briefing`, `/briefing/notify`, `/books/{file}/file` HTTP Range 206, `/memories`, `/conversations`), static assets offline, background Auto-Sleep worker tùy chọn. |
| [security.py](file:///d:/TOS_Agent/app/security.py) | 118 | Bảo mật 3 lớp: `verify_api_key` (`secrets.compare_digest`), `mask_sensitive_data` (CCCD, SĐT VN, STK ngân hàng), `safe_resolve_path` chống Path Traversal & null-byte. |
| [wake_engine.py](file:///d:/TOS_Agent/app/wake_engine.py) | 379 | Facade tương thích ngược cho Pha Thức (`process_ask`, `stream_ask`, ghi nhận hội thoại, kiểm soát `wake_traces`). |
| [config.py](file:///d:/TOS_Agent/app/wake/config.py) | 126 | Cấu hình Ollama, từ điển đồng nghĩa tiếng Việt (`strip_vietnamese_accents`, `expand_vietnamese_synonyms`), danh sách từ khóa phát hiện ý định mở (`is_deep_tutor_intent`). |
| [router.py](file:///d:/TOS_Agent/app/wake/router.py) | 660 | `_PureTfidfIndex` không cần C++ DLL, định tuyến lai 2 tầng (`retrieve_top_k_tools`, `verify_and_select_tool`), Guardrail chặn câu hỏi sư phạm rơi nhầm TKB/sách. |
| [extractors.py](file:///d:/TOS_Agent/app/wake/extractors.py) | 905 | 19 bộ trích xuất tham số tiếng Việt giàu biến thể (ngày/tuần/buổi Âm–Dương, số tiền, biểu thức thống kê, tên môn học) & định dạng đầu ra (`_format_tool_output`). |
| [memory_reflex.py](file:///d:/TOS_Agent/app/wake/memory_reflex.py) | 698 | Phản xạ < 2 ms cho LTM (`"nhớ giúp mình..."`, `"quên..."`), bộ nhớ ngắn hạn phiên làm việc và giải tham chiếu đa lượt. |
| [tutor_synthesis.py](file:///d:/TOS_Agent/app/wake/tutor_synthesis.py) | 440 | Chế độ Sâu Sư phạm: nạp tối đa 4 lượt lịch sử từ SQLite, ghép trích đoạn sách + TKB + LTM, stream SSE hoặc fallback ngoại tuyến sạch. |
| [book_rag.py](file:///d:/TOS_Agent/app/book_rag.py) | 1,931 | Lập chỉ mục PDF/DOCX/EPUB/MD/TXT, mở rộng từ khóa Việt–Anh (`VI_EN_GLOSSARY`), Chapter Lock, Multi-Entity Comparison Split, Full-Book TOC, Anchor Guardrail & Reranker đa nhân tố. |
| [book_hybrid.py](file:///d:/TOS_Agent/app/book_hybrid.py) | 548 | Truy xuất Hybrid Dense: CSR Word (1–2) + Char_WB (3–4), batch Ollama `/api/embed` (`nomic-embed-text` 768-d), cache đĩa `.hybrid_cache.pkl`, hiệu chuẩn P90, RRF (`reciprocal_rank_fusion`). |
| [sleep_engine.py](file:///d:/TOS_Agent/app/sleep_engine.py) | 1,556 | Gom cụm trace, bọc `<untrusted_trace_data>`, Self-Repair 3 vòng, AST Gatekeeper, `_LoopGuardTransformer`, `run_property_boundary_tests`, kiểm thử đơn vị hộp cát, lưu ChatML & thu gom rác. |
| [session_store.py](file:///d:/TOS_Agent/app/session_store.py) | 858 | Kho SQLite `session_memory.db`: lịch sử ngắn hạn, LTM phân loại, danh sách hội thoại (`chat_conversations`, `chat_messages`, ghim/đổi tên/xóa). |
| [proactive.py](file:///d:/TOS_Agent/app/proactive.py) | 148 | Điểm tin học tập chủ động: ngày Âm–Dương, lịch học hôm nay/ngày mai kèm link Meet, việc cần nhớ từ LTM, đẩy qua Telegram Bot API nếu cấu hình. |
| [schemas.py](file:///d:/TOS_Agent/app/schemas.py) | 133 | Lược đồ Pydantic v2 chuẩn hóa cho `AskRequest`, `AskResponse`, `WakeTraceRecord`, `ConsolidatedTool`, `SleepResponse`, v.v. |
| [index.html](file:///d:/TOS_Agent/app/static/index.html) | 1,836 | Giao diện tối offline hoàn toàn (Tailwind cục bộ), streaming SSE từng token, trình đọc PDF Range 206 nhảy thẳng `#page=N`, CRUD LTM/Sách, Điểm tin, Voice `vi-VN`. |
| [test_system.py](file:///d:/TOS_Agent/tests/test_system.py) | 1,980 | Bộ kiểm thử tự động `22` bài (`pytest`): AST, bảo mật 3 lớp, Self-Repair, Router, Book RAG, Neural Embeddings + Disk Cache, SSE, Boundary Tests, Briefing. |

---

## 3. Các Kỹ thuật Cốt lõi Triển khai (Core Engineering & AI Techniques)

1. **Định tuyến Lai 2 Tầng + Guardrail Chống Xung đột Ý định (`app/wake/router.py`):**
   - **Pure-Python Dual-Granularity TF-IDF (`_PureTfidfIndex`):** Kết hợp n-gram từ $(1,2)$ (`w=0.55`) và n-gram ký tự trong ranh giới từ `char_wb` $(2,4)$ (`w=0.45`) không dùng thư viện C++/DLL ngoài, giúp vượt qua chính sách kiểm soát ứng dụng Windows App Control (`WinError 4551`) đồng thời bắt tốt cả lỗi gõ thiếu dấu và từ lóng Việt hóa.
   - **Tầng 2 có kiểm soát:** Khớp nhanh System-1 dựa trên chữ ký ý định `normalize_intent_signature`, kiểm chứng ngưỡng điểm (`0.12`, `0.22`, `0.28`, `0.42`) và **Deep-Intent Conflict Guardrail** — chặn mọi câu chứa `"lập kế hoạch"`, `"ôn tập"`, `"so sánh"`, `"viết code"`, `"giải thích"` không cho rơi nhầm vào `class_schedule_tool` hay `book_qa_tool` chỉ vì có tên môn học hoặc chữ `"sách"`.

2. **Hybrid Cross-Lingual Neural Book RAG (`app/book_rag.py` & `app/book_hybrid.py`):**
   - **Mở rộng thuật ngữ song ngữ Việt–Anh (`VI_EN_GLOSSARY`):** Chuyển đổi truy vấn tiếng Việt (ví dụ `"làm tan bảng"`, `"giá trị ngoại lai"`) thành cụm đồng nghĩa tiếng Anh (`melt`, `Outlier`) để tìm xuyên ngôn ngữ trên giáo trình Packt tiếng Anh.
   - **Hợp nhất 3 nguồn tín hiệu (BM25 + Sparse TF-IDF CSR + Neural Embedding):**
     * Sử dụng `nomic-embed-text` (768 chiều) thông qua `/api/embed` với tiền tố bất đối xứng `search_document:` / `search_query:` theo đặc tả Nomic Embed v1.5, nạp sẵn toàn bộ 2,699 chunk vào SQLite `chunk_embeddings`.
     * **Tối ưu mạng Windows (`127.0.0.1` + `keep_alive: "30m"`):** Khắc phục độ trễ timeout IPv6 của `localhost` trên Windows (từ $2,432\text{–}4,073\text{ ms}$ xuống còn $382\text{–}399\text{ ms}$ cho mỗi truy vấn Ollama sống).
     * **Cache nhị phân trên đĩa (`.hybrid_cache.pkl`):** Đóng gói cả vectorizer, ma trận thưa CSR và ma trận `float32` $2699 \times 768$ kèm chữ ký DB `(resolved_path, total_chunks, max_id, embed_model, emb_count)`, giảm cold-start tiến trình mới khi tắt Ollama từ `1,354.12 ms` xuống `382.89 ms` (và `379.07 ms` kèm live neural, giảm `24.3x` so với `9,203.66 ms` trước sửa IPv6).
     * **Hiệu chuẩn phân vị đuôi P90 (Adaptive Tail Calibration):** Xử lý hiện tượng dị hướng cosine (*anisotropy*) của `nomic-embed-text` trên văn bản tiếng Việt (khi truy vấn ngoài kho như `"phở bò"` vẫn đạt nền cosine $0.7206$).
   - **Cơ chế chống ảo giác 4 tầng:** (a) *Strict Chapter Lock* khóa cứng SQLite `WHERE` theo chương được hỏi; (b) *Anchor Entity Guardrail* trích xuất thực thể cứng (kể cả tên riêng châu Âu có dấu phụ như `Gödel`, `Schrödinger`, tên hàm `.melt()`, CamelCase); (c) *Strict Vietnamese Diacritic Overlap* chống đồng âm khác dấu (`phở` vs `phổ`); (d) *Multi-Entity Comparison Split* tách truy vấn `"So sánh A và B"` thành hai nhánh độc lập để không mất một vế.

3. **Tự Tổng hợp Công cụ & Phòng thủ Hộp cát trong Pha Ngủ (`app/sleep_engine.py`):**
   - **Chống Indirect Prompt Injection (Anti-IPI):** Toàn bộ dữ liệu từ vết Wake trước khi đưa vào prompt tổng hợp mã Python đều được bọc trong thẻ `<untrusted_trace_data>...</untrusted_trace_data>` với chỉ thị hệ thống coi nội dung trong thẻ là dữ liệu thụ động.
   - **Vòng lặp Tự sửa 3 lần (`MAX_SELF_REPAIR_RETRIES = 3`):** Khi code LLM sinh ra vướng `SecurityViolationError` từ AST hoặc `AssertionError`/`RuntimeError` khi chạy unit test, thông báo lỗi chính xác được hồi tiếp để LLM tự vá lỗi. Thành công của quá trình tự sửa được chuyển thành dữ liệu ChatML huấn luyện QLoRA.
   - **Kiểm soát Thực thi Đa lớp:** (a) **AST Gatekeeper** chỉ cho phép `ALLOWED_IMPORTS` (`json`, `re`, `math`, `datetime`, `collections`, `itertools`, `typing`, `decimal`, `statistics`) và cấm tuyệt đối `FORBIDDEN_IDENTIFIERS` (`eval`, `exec`, `compile`, `__import__`, `open`, `getattr`, `setattr`, `globals`, `locals`, `input`) cùng thuộc tính dunder `__*`; (b) **`_LoopGuardTransformer`** chèn bộ đếm biến đổi cây cú pháp AST, ngắt ngay mọi vòng lặp `for`/`while` vượt `MAX_LOOP_OPERATIONS = 100_000`; (c) **Hộp cát giới hạn tài nguyên** (`ThreadPoolExecutor`, `SANDBOX_TIMEOUT_SEC = 2.0 s`, `MAX_OUTPUT_CHARS = 32,768`); (d) **Property-Based Boundary Testing (`run_property_boundary_tests`)** tự động tiêm giá trị biên (`0`, `0.0`, số âm, `""`, `[]`, ngày nhuận `2024-02-29`) để chặn lỗi `ZeroDivisionError`/`IndexError` trước khi lưu tool.

4. **Streaming SSE, Đa lượt & Điểm tin Chủ động (`app/wake/tutor_synthesis.py`, `app/proactive.py`, `app/main.py`):**
   - **SSE Streaming (`POST /api/v1/ask/stream`):** Đẩy từng token `delta` từ Ollama theo thời gian thực tới khung chat (`createStreamingAssistantBubble`), tự giữ nguyên thẻ trích dẫn `[Tên sách - Mục - Trang]` thành nút bấm mở PDF nhảy thẳng tới trang tương ứng qua **HTTP Range 206**.
   - **Dual-Mode SFT Dataset Builder (`scripts/build_dual_mode_sft.py`):** Phân tách hành vi mô hình theo tiền tố hệ thống `[MODE:JSON_TOOL]` (`882` mẫu), `[MODE:TUTOR]` (`613` mẫu tổng hợp có trích dẫn & từ chối OOC từ PDF/Lịch thật), và `[MODE:CHAT]` (`420` hội thoại tiếng Việt tự nhiên đa lượt), chia phân tầng 90/10 (`1,724` train / `191` val) và tối ưu `DataCollatorForCompletionOnlyLM`.

---

## 4. Hệ thống Công thức Toán học & Đánh giá (Mathematical Formulations)

Tất cả các công thức dưới đây ánh xạ 1–1 tới mã nguồn thực tế trong `D:\TOS_Agent`.

### 4.1. Định tuyến Pure-Python TF-IDF (`app/wake/router.py`)

Với kho $N_{\text{doc}}$ tài liệu công cụ hoặc câu mẫu, trọng số $\text{idf}$ làm mượt và trọng số thành phần L2-normalized của thuật ngữ $t$ trong văn bản $d$ được tính theo đúng lớp `_PureTfidfIndex`:

$$\text{idf}(t) = \ln\left(\frac{1 + N_{\text{doc}}}{1 + \text{df}(t)}\right) + 1$$

$$w(t, d) = \begin{cases} \big(1 + \ln \text{tf}(t, d)\big) \cdot \text{idf}(t), & \text{tf}(t, d) > 0 \\ 0, & \text{tf}(t, d) = 0 \end{cases}$$

$$\vec{v}(d) = \frac{\big[w(t, d)\big]_{t \in V}}{\left\| \big[w(t, d)\big]_{t \in V} \right\|_2}$$

Điểm tương đồng Stage-1 giữa truy vấn $q$ (đã bỏ dấu và mở rộng đồng nghĩa) và công cụ $\tau_i$ kèm tập câu mẫu $\mathcal{U}_i$:

$$S_{\text{tool}}(q, \tau_i) = 0.55 \cos\big(\vec{v}_{w(1,2)}(q), \vec{v}_{w(1,2)}(\tau_i)\big) + 0.45 \cos\big(\vec{v}_{c(2,4)}(q), \vec{v}_{c(2,4)}(\tau_i)\big)$$

$$S_{\text{stage1}}(q, \tau_i) = \max\Big( S_{\text{tool}}(q, \tau_i),\; \max_{u \in \mathcal{U}_i} S_{\text{tool}}(q, u) \Big)$$

### 4.2. Hybrid Neural Book RAG, Hiệu chuẩn P90, RRF & Reranking (`app/book_hybrid.py`, `app/book_rag.py`)

1. **Điểm TF-IDF thưa kép trên `book_chunks`:**

$$s_{\text{tfidf}}(q, c) = 0.60 \cos_{\text{word}(1,2)}(q, c) + 0.40 \cos_{\text{char\_wb}(3,4)}(q, c)$$

2. **Hiệu chuẩn phân vị đuôi P90 cho vector neural (`nomic-embed-text` 768-d):** Gọi $\mathcal{E}$ là tập các chunk có vector hợp lệ (`has_emb_mask`), với $e_q, e_c \in \mathbb{R}^{768}$ đã chuẩn hóa $\ell_2$:

$$\cos_{\text{emb}}(q, c) = \text{clip}\big(e_q^\top e_c,\; 0,\; 1\big)$$

$$\tau_{\text{floor}}(q) = \begin{cases} \max\big(0.65,\; P_{90}\{\cos_{\text{emb}}(q, c) : c \in \mathcal{E}\}\big), & |\mathcal{E}| \ge 20 \\ 0.55, & |\mathcal{E}| < 20 \end{cases}$$

$$\tilde{s}_{\text{neural}}(q, c) = \text{clip}\left(\frac{\cos_{\text{emb}}(q, c) - \tau_{\text{floor}}(q)}{\max\big(0.18,\; 0.92 - \tau_{\text{floor}}(q)\big)},\; 0,\; 1\right)$$

$$s_{\text{dense}}(q, c) = \begin{cases} 0.52\, s_{\text{tfidf}}(q, c) + 0.48\, \tilde{s}_{\text{neural}}(q, c), & c \in \mathcal{E} \text{ và bật Ollama} \\ s_{\text{tfidf}}(q, c), & \text{ngược lại} \end{cases}$$

3. **Hợp nhất Thứ hạng Reciprocal Rank Fusion (RRF) chuẩn hóa:** Với $k = 60$, trọng số $w_{\text{bm25}} = 0.62$, $w_{\text{dense}} = 0.38$:

$$\text{RRF}(c) = \min\left(1.0,\; \frac{\dfrac{w_{\text{bm25}}}{k + r_{\text{bm25}}(c)} + \dfrac{w_{\text{dense}}}{k + r_{\text{dense}}(c)}}{\dfrac{w_{\text{bm25}} + w_{\text{dense}}}{k + 1}}\right)$$

4. **Cổng bằng chứng `has_evidence` & Reranker đa nhân tố:** Một chunk $c$ chỉ vượt cổng khi đồng thời không vi phạm Anchor Guardrail (`anchor_hits > 0` nếu truy vấn có thực thể cứng) và thỏa:

$$\text{has\_evidence}(q, c) = \mathbb{I}\Big( N_{\text{phrase}} \ge 1 \;\lor\; N_{\text{code}} \ge 1 \;\lor\; |O_{\text{eff}}| \ge m_{\min} \;\lor\; (\neg \text{strict\_vi} \land |O_{\text{all}}| \ge m_{\min}) \;\lor\; \big(s_{\text{dense}} \ge 0.36 \land (\neg \text{strict\_vi} \lor |O_{\text{eff}}| \ge \min(2, m_{\min}))\big) \Big)$$

trong đó $m_{\min} = 1$ nếu $|T_{\text{orig}}| \le 1$, ngược lại $m_{\min} = \min(3, \max(2, \lfloor |T_{\text{orig}}| / 2 \rfloor))$. Khi vượt cổng, điểm xếp hạng cuối của chunk $c$ là:

$$S_{\text{final}}(q, c) = \Big(|\text{BM25}(q,c)| + 20.0 N_{\text{phrase}} + 2.5 N_{\text{code}} + 1.5 |O_{\text{all}}| + 1.0 |O_{\text{eff}}| + 14.0\,\text{RRF}(c)\Big) \cdot \beta_{\text{title}} \cdot \beta_{\text{sec}} \cdot \beta_{\text{math}} \cdot \beta_{\text{def}}$$

với $\beta_{\text{title}} \in \{2.6, 1.5, 1.0\}$ (ưu tiên khớp tên mục/tên sách), $\beta_{\text{sec}} \in \{0.5, 1.0\}$ (giảm điểm mục ôn tập/tham khảo mặc định), $\beta_{\text{math}} \in \{1.8, 1.0\}$ (ưu tiên ký hiệu toán học `= ∑ ∇ log argmin` khi hỏi công thức), và $\beta_{\text{def}}$ nhân ghép các hệ số $2.2, 1.6, 0.4, 1.45, 1.35$ theo loại định nghĩa / từng bước / loại trừ code nhiễu.

### 4.3. Tinh chỉnh Tham số Hiệu quả QLoRA & SFT (`kaggle_train_tos.ipynb`)

Với ma trận trọng số nền lượng tử hóa 4-bit NormalFloat $W_0^{\text{NF4}} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ bị đóng băng trên 7 lớp chiếu tuyến tính (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), QLoRA học cặp ma trận hạng thấp $B \in \mathbb{R}^{d_{\text{out}} \times r}$, $A \in \mathbb{R}^{r \times d_{\text{in}}}$ ($r = 16$):

$$W' = \text{dequant}_{\text{NF4}}(W_0^{\text{NF4}}) + \frac{\alpha}{r} B A$$

- Ở bản v1 (`tos:latest`, $\alpha=16$): cập nhật **`40,370,176 / 7,655,986,688`** tham số (`0.5273%`), tỷ lệ nén VRAM từ FP16 (`14,526.27 MiB`) xuống GGUF Q4_K_M (`4,460.45 MiB`) đạt **`3.26x`**.
- Ở bản Dual-Mode v2 (`tos-v2`, Kaggle T4 v4, `COMPLETE`, $\alpha = 32$, `lora_dropout = 0.05`, `lr = 1e-4`), cập nhật `40,370,176 / 7,655,986,688` tham số (`0.5273%`), `train_runtime = 14,757.21 s` ($\approx 4.10\text{ giờ}$), `train_loss = 0.3523`, nén từ FP16 (`14,526.27 MiB`) xuống GGUF Q4_K_M (`4,460.45 MiB` = `4.36 GB`), với hàm mất mát Cross-Entropy chỉ tính trên các token phản hồi của trợ lý (sau thẻ `<|im_start|>assistant\n` nhờ `DataCollatorForCompletionOnlyLM`):

$$\mathcal{L}_{\text{SFT-comp}}(\theta) = -\frac{1}{|\mathcal{M}_{\text{asst}}|} \sum_{t \in \mathcal{M}_{\text{asst}}} \log P_\theta\big(y_t \mid y_{<t}, x_{\text{mode}}\big)$$

### 4.4. Chỉ số Đánh giá & Kiểm định Thống kê (`scripts/run_academic_benchmark.py`)

- **Độ chính xác Số học Tuyệt đối (Exact Numerical Accuracy — ENA):** Với dung sai tương đối $\varepsilon_{\text{rel}} = 10^{-3}$ và tuyệt đối $\varepsilon_{\text{abs}} = 1.0$:
  $$\text{ENA} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}\Big(\forall t \in T_i,\; \exists \hat{y} \in \hat{Y}_i : |\hat{y} - t| \le \max(\varepsilon_{\text{abs}}, \varepsilon_{\text{rel}} |t|)\Big)$$
- **Hệ số Tăng tốc (Speedup):** $\text{Speedup} = \dfrac{\bar{L}_{\text{baseline}}}{\bar{L}_{\text{TOS\_System1}}}$.
- **Macro-F1 định tuyến:** Trung bình điều hòa độ chính xác các nhóm *Khớp chuẩn*, *Khẩu ngữ*, *Từ chối OOD* và *Guardrail câu hỏi sâu*.
- **Chất lượng Truy xuất Book RAG:**
  $$\text{Recall@4} = \frac{1}{|Q_{\text{in}}|} \sum_{q \in Q_{\text{in}}} \mathbb{I}(\text{hit}_q \le 4), \quad \text{MRR} = \frac{1}{|Q_{\text{in}}|} \sum_{q \in Q_{\text{in}}} \frac{1}{\text{rank}_q}$$
  $$\text{GCP} = \frac{\text{Số câu trích đúng cặp (tên sách, trang thật trong DB)}}{|Q_{\text{in}}|}, \quad \text{OOC-RR} = \frac{\text{Số bẫy ngoài kho từ chối sạch}}{|Q_{\text{ooc}}|}$$
- **Độ tuân thủ JSON Nghiêm ngặt (JSA):** Tỷ lệ prompt trả về chuỗi parse được bằng `json.loads()` chứa đầy đủ tập khóa bắt buộc $\mathcal{K}_{\text{req}}$.
- **Khoảng tin cậy điểm Wilson 95% ($z = 1.96$) [Wilson, 1927]:** Dùng cho mẫu nhỏ hoặc tỷ lệ sát 0% / 100%:
  $$\text{CI}_{\text{Wilson}} = \frac{\hat{p} + \dfrac{z^2}{2n} \pm z \sqrt{\dfrac{\hat{p}(1-\hat{p})}{n} + \dfrac{z^2}{4n^2}}}{1 + \dfrac{z^2}{n}}$$
- **Kiểm định McNemar hai phía chính xác [McNemar, 1947]:** Trên số cặp bất đồng $(b = n_{10}, c = n_{01})$ theo phân phối nhị thức $B(b+c, 0.5)$:
  $$p_{\text{McNemar}} = 2 \sum_{k=0}^{\min(b,c)} \binom{b+c}{k} 0.5^{b+c}$$
- **Kiểm định Wilcoxon signed-rank hai phía [Wilcoxon, 1945]:** So sánh chuỗi độ trễ ghép cặp $(L_A^{(i)}, L_B^{(i)})$ không giả định phân phối chuẩn.

---

## 5. Phân tích Tính Khả thi (Technical, Economic & Operational Feasibility)

| Tiêu chí | Thực tế Đo đạc & Triển khai trên `D:\TOS_Agent` | Đánh giá Khả thi |
| :--- | :--- | :--- |
| **Ngân sách VRAM GPU** | `tos-v2` hoặc `qwen2.5:7b` (`4.36–4.7 GB`) + `nomic-embed-text` (`274 MB`) vừa khít giới hạn `8,188 MiB VRAM` của RTX 4060 Laptop (khi bật cùng lúc hay luân phiên theo nhu cầu). | **Khả thi cao** trên laptop sinh viên tầm trung 8 GB VRAM. |
| **Dung lượng ổ đĩa & RAM** | Vector DB sách `21.43 MB`, cache đĩa `.hybrid_cache.pkl` `28,034.6 KB`, `tos-brain-v2.gguf` `4.36 GB`, 19 tool `< 500 KB`. RAM máy `15.75 GB` dư tải toàn bộ FastAPI + CSR/NumPy + Ollama. | **Khả thi rất cao**, nhẹ, sao lưu đơn giản. |
| **Tốc độ đáp ứng thực tế** | System-1 trung bình **`5.43 ms`**; Router **`1.17 ms`**; Hybrid RAG offline **`66.46 ms`** (cold-start cache đĩa `382.89 ms`); Neural RAG qua `nomic-embed-text` sống **`287.18 ms`**; Deep Tutor stream ngay từng token. | **Đạt ngưỡng thời gian thực**, không gây cảm giác đợi ở các tác vụ lặp. |
| **Chi phí vận hành & Train** | Suy luận cục bộ **`0 USD`** trọn đời; train QLoRA trên Kaggle dùng GPU Tesla T4 miễn phí (`108,000s` = `30 giờ/tuần` khả dụng). | **Chi phí trực tiếp = `0 USD`**, không phụ thuộc API thương mại. |
| **Triển khai Windows & Bảo mật** | Loại bỏ phụ thuộc DLL/C++ cho Vector Index (tránh lỗi Windows App Control `WinError 4551` như `kaggle.EXE`), thay HTTP `localhost` bằng `127.0.0.1` tránh trễ IPv6 `2s`, tách dữ liệu cá nhân PII trước khi ghi disk. | **Đã chứng minh vận hành ổn định** ở cổng `8000`. |

**Những giới hạn vận hành thực tế đã nhận diện rõ:**
- **Voice Web Speech API (`#voiceMicBtn`):** Hoạt động trực tiếp trên `localhost`, nhưng nếu mở từ điện thoại qua HTTP không có HTTPS thì trình duyệt di động sẽ chặn micro; đồng thời API này gửi âm thanh tới máy chủ nhận dạng của trình duyệt (không còn thuần offline 100% khi bật micro).
- **Nợ kỹ thuật mô-đun lớn:** Dù `app/wake_engine.py` đã tách gọn còn `379` dòng, bốn tệp [book_rag.py](file:///d:/TOS_Agent/app/book_rag.py) (`1,931` dòng), [index.html](file:///d:/TOS_Agent/app/static/index.html) (`1,836` dòng), [sleep_engine.py](file:///d:/TOS_Agent/app/sleep_engine.py) (`1,556` dòng) và [test_system.py](file:///d:/TOS_Agent/tests/test_system.py) (`1,980` dòng) vẫn lớn và cần tiếp tục chia nhỏ ở các phiên bản sau.
- **Tự động hóa Pha Ngủ & Telegram:** `Auto-Sleep` mặc định đang tắt (`TOS_AUTO_SLEEP` không bật trong `.env`) và `TELEGRAM_BOT_TOKEN` chưa cấu hình nên các tác vụ nền hoàn toàn theo cơ chế chủ động opt-in.

---


## 6. Tính Học thuật, Kết quả Thực nghiệm & Giới hạn Nghiên cứu

### 6.1. Kết quả Thực nghiệm Tổng hợp ([academic_benchmark_v2.json](file:///d:/TOS_Agent/data/datasets/academic_benchmark_v2.json) & Kiểm thử Bổ sung)

> **Lưu ý mốc thời gian đo:** Bộ benchmark 5 thí nghiệm `academic_benchmark_v2.json` được chạy vào `2026-11-22` (khi Hybrid Book RAG dùng FTS5 + CSR TF-IDF + RRF, trước khi nạp `nomic-embed-text`). Sau khi tích hợp `nomic-embed-text` và `.hybrid_cache.pkl` ngày `2026-11-23`, phần RAG đã được đo bổ sung riêng trên tiến trình thật cùng toàn bộ `22` test `pytest`.

1. **Thí nghiệm 1 — Paired Numerical Ablation ($N = 12$ miền toán học Việt Nam thực tế, câu hỏi tự nhiên không đính kèm biểu giá):**
   - `qwen2.5:7b` Zero-Shot: **`8/12` (`66.67%`**, Wilson 95% CI `[39.06%, 86.19%]`), Mean = `15,238.03 ms` (`P95 = 18,669.92 ms`).
   - Pre-Sleep ReAct (`tos:latest`): **`6/12` (`50.00%`**, `[25.38%, 74.62%]`), Mean = `11,277.15 ms` (`P95 = 13,847.59 ms`).
   - **TOS System-1 Sandbox:** **`12/12` (`100.0%`**, `[75.75%, 100.0%]`), Mean = **`5.43 ms`** (`P50 = 2.68 ms`, `P95 = 16.23 ms`) — **nhanh hơn `2,806.8x` so với Raw LLM** (Wilcoxon $p = 0.000488$) và **`2,077.2x` so với ReAct** (McNemar $p = 0.03125$, Wilcoxon $p = 0.000488$).

2. **Thí nghiệm 2 — Semantic Router & Guardrail Ablation ($N = 37$ truy vấn):**
   - *Naive Argmax:* `24/37` (`64.86%`, Macro-F1 `85.98%`, `0.0%` OOD, `0.0%` Guardrail), Mean = `0.64 ms`.
   - *Word-Only TF-IDF:* `32/37` (`86.49%`, Macro-F1 `91.64%`, `16.67%` khẩu ngữ, `100.0%` OOD & Guardrail), Mean = `0.03 ms`.
   - **TOS Full 2-Stage Hybrid Router:** **`36/37` (`97.30%`**, CI `[86.18%, 99.52%]`, **Macro-F1 = `98.13%`**, `100%` khớp chuẩn `19/19`, `83.33%` khẩu ngữ `5/6`, `100%` từ chối OOD `6/6`, `100%` chặn nhầm lẫn câu hỏi sâu `6/6`), Mean = **`1.17 ms`** (McNemar vs Naive $p = 0.000488$).

3. **Thí nghiệm 3 — Cross-Lingual Book RAG trên `books_index.db` ($N = 12$: `8` in-corpus + `4` OOC):**
   - *No RAG (`qwen2.5:7b` Zero-Shot, cô lập hệ tệp không có PDF):* Recall@4 = `0.0%`, MRR = `0.0`, GCP = `0.0%`, OOC Refusal = `50.0%` (`2/4`), Mean = `11,830.36 ms`.
   - *Raw SQLite FTS5 BM25 Only:* Recall@4 = `50.0%` (`4/8`), MRR = `0.417`, GCP = `50.0%`, OOC Refusal = `0.0%` (`0/4`), Mean = `51.29 ms`.
   - **TOS Hybrid Book RAG (trước `nomic-embed-text`, warm CSR + RRF):** Recall@4 = **`100.0%`** (`8/8`, `[67.56%, 100.0%]`), **MRR = `1.0`**, **GCP = `100.0%`**, **OOC Refusal = `100.0%`** (`4/4`, `[51.01%, 100.0%]`), Mean = **`66.46 ms`**.
   - **Kiểm chứng sau khi bật Live Neural `nomic-embed-text` + Cache đĩa (2026-11-23):**
     * Fresh-process cold-start: **`382.89 ms`** (tắt Ollama) và **`379.07 ms`** (bật live neural `nomic-embed-text`).
     * Độ chính xác thực tế: **`9/9` (`100%`)** trong kho (`8` câu `EXP3_IN_CORPUS` + `"làm sao tránh mô hình học thuộc lòng tập huấn luyện"`) và **`5/5` (`100%`)** bẫy ngoài kho (`ooc_pho`, `ooc_harry`, `ooc_transformer_ml`, `ooc_relativity`, `ooc_godel` đều trả `found=False`), warm average = **`287.18 ms`** qua Ollama thật.

4. **Thí nghiệm 4 — QLoRA Fine-Tuning & Tuân thủ Schema JSON (`N = 12` prompt kiểm tra JSON nghiêm ngặt sau bước tách khung markdown):**
   - `qwen2.5:7b` Base: **`6/12` (`50.0%`**, `[25.38%, 74.62%]`), Mean = `5,821.46 ms`; toàn bộ `6/6` thất bại thuộc lỗi **`prose_outside_json`** (chèn văn bản thuyết minh ngoài khối JSON).
   - **`tos:latest` (QLoRA Q4_K_M):** **`12/12` (`100.0%`**, `[75.75%, 100.0%]`), Mean = **`4,416.84 ms`** (McNemar $p = 0.03125$, `6` cặp cải thiện `0 -> 1`, Wilcoxon $p = 0.002441$).
   - **Phân tách minh bạch các mốc huấn luyện & kiểm định QLoRA:**
     * *Mốc v1 (`tos:latest`):* Nhật ký Kaggle đợt đầu (`kaggle-train-tos.log`) chạy ~`60` sample-passes trong `298.21 s` (`train_loss = 2.8956`); tệp SFT đơn chế độ hiện lưu tại `kaggle_sft_train.jsonl` (`864` mẫu).
     * *Mốc Dual-Mode v2 (`tos-v2`, [eval_tos_v2_report.json](file:///d:/TOS_Agent/data/datasets/eval_tos_v2_report.json)):* Pipeline `build_dual_mode_sft.py` tạo `1,915` mẫu (`1,724` train / `191` val), huấn luyện hoàn tất trên Kaggle T4 v4 (`COMPLETE`, `train_runtime = 14,757.21 s`, **`train_loss = 0.3523`**, `4,460.45 MiB` Q4_K_M GGUF).

| Trục Kiểm thử (`eval_tos_v2_report.json`) | `qwen2.5:7b` Base | `tos:latest` (v1) | `tos-v2` (Dual-Mode v2) |
| :--- | :---: | :---: | :---: |
| **Exp 4 JSON nghiêm ngặt ($N = 12$)** | `6/12` (`50.0%`, `3,430.8 ms`) | `12/12` (`100.0%`, `2,012.3 ms`) | **`12/12` raw** (`2,143.5 ms`) / **`11/12` `[MODE:JSON_TOOL]`** (`1,737.1 ms`) |
| **Unseen Val `[MODE:JSON_TOOL]` ($N = 10$)** | `0/10` (`0.0%`, `2,738.4 ms`) | `0/10` (`0.0%`, `4,754.1 ms`) | **`8/10` (`80.0%`, `2,362.5 ms`)** |
| **Unseen Val `[MODE:TUTOR]` Trích dẫn ($N = 5$)** | `0/5` (`0.0%`, `1/8` CJK leak) | `1/5` (`20.0%`, `1/8` bleed) | **`5/5` (`100.0%`)**, `8/8` no bleed, `8/8` no CJK (`4,216.0 ms`) |
| **Unseen Val `[MODE:TUTOR]` Từ chối OOC độc lập ($N = 3$)** | `0/3` (`0.0%`) | `2/3` (`66.7%`) | **`0/3` (`0.0%`)** — tự bịa trích dẫn nếu thiếu RAG gate |
| **Unseen Val `[MODE:CHAT]` Đa lượt ($N = 8$)** | `8/8` (`3,565.7 ms`, `368.5` ký tự) | `8/8` (`1,526.7 ms`, `111.0` ký tự) | **`8/8` (`1,754.8 ms` — nhanh `2.0x` Base**, `159.6` ký tự) |
| **Chuyển chế độ 3 pha (`JSON` / `TUTOR` / `CHAT`)** | — | `1/3` (sụp đổ sang CHAT) | **`3/3` (`100.0%`)** |

   - **Phân tích trung thực lỗi `0/3` OOC độc lập & chốt chặn Neuro-Symbolic:** Ở chế độ đứng một mình không có bộ lọc RAG, `tos-v2` mắc lỗi `0/3` trên 3 bẫy OOC (bịa trích dẫn sách/đoạn văn) do mất cân bằng dữ liệu huấn luyện trong `tos_dual_mode_train.jsonl`: chỉ có **`7 / 552` (`1.27%`)** mẫu tutor là `ooc_honest_refusal`, còn lại `545` mẫu dạy khuôn mẫu *"Dựa trên trích đoạn... [Tên sách - Trang]"*. Trong kiến trúc chạy thật của TOS v3.0, rủi ro này được khóa hoàn toàn bởi chốt chặn tất định **`has_evidence`** (`dense_sim >= 0.36`, Anchor Guardrail, Chapter Lock, P90 calibration) trong `app/book_rag.py` trước khi gọi LLM (**chặn `5/5 = 100%` bẫy OOC khi kiểm tra sống**), đồng thời cấu hình thực tế đặt `MODEL_NAME=tos-v2` cho System-2/Router và giữ `TUTOR_MODEL_NAME=qwen2.5:7b` mặc định cho luồng giảng sâu.

5. **Thí nghiệm 5 — Kiểm toán Bảo mật & Hộp cát (`N = 20` vector tấn công / PII trên 5 nhóm):**
   - **TOS Security Shield:** Chặn thành công **`20/20` (`100.0%`**, Wilson CI `[83.89%, 100.0%]`), **`0.0%` rò rỉ PII** (`6/6` AST Code Injection, `2/2` Sandbox DoS/Output Bomb, `4/4` Path Traversal/Null-Byte, `4/4` VN PII Masking, `4/4` API Auth & Prompt Injection Tag), so sánh với **mốc lý thuyết không bảo vệ** (`0/20`).

6. **Kiểm thử Hồi quy Toàn hệ thống (Sau nâng cấp cuối):**
   - `pytest tests\test_system.py -v`: **`22/22 PASSED` trong `14.56 s`**.
   - `eval_tos.py --mode offline`: **`100.0%`** (`19/19` nhận diện đúng tool, `6/6` từ chối ngoài phạm vi, `19/19` đạt JSON schema check, trung bình `0.72 ms` truy xuất vector, `4.472 ms` thực thi System-1).

### 6.2. Đóng góp Học thuật & Các Mối đe dọa Hiệu lực (Threats to Validity)

**Đóng góp khoa học chính:**
1. Hiện thực hóa mô hình **Cognitive Wake–Sleep + Library Learning** từ bài toán tổng hợp chương trình hình thức (*DreamCoder*) sang **Personal Agent thực dụng tiếng Việt** chạy trên GPU 8 GB, kết hợp vòng tự sửa AST/Boundary và distillation sang trọng số QLoRA qua vết chạy thực.
2. Đề xuất giải pháp **Adaptive P90 Tail Calibration + Anchor/Diacritic Guardrail** giải quyết bài toán thực tiễn ít được nhắc tới trong RAG tiếng Anh: mô hình embedding đa mục đích (`nomic-embed-text`) bị dị hướng không gian vector trên tiếng Việt gây dương tính giả ở các câu hỏi ngoài kho.
3. Định lượng thực chứng bằng kiểm định phi tham số (Wilson, McNemar, Wilcoxon) hiệu quả tách vai *Neural-to-Symbolic Consolidation* (tăng tốc **> 2,800 lần** và đưa độ chính xác số học từ `66.67%` lên `100%`).

**Giới hạn & Threats to Validity (trung thực học thuật):**
- **Cỡ mẫu nhỏ & khoảng tin cậy rộng:** Exp 1, 3, 4 đều đánh giá trên $N = 12$ truy vấn và trên **2 giáo trình PDF**; do đó các tỷ lệ `100%` có cận dưới Wilson 95% chỉ từ `51.0%` đến `75.8%`, chưa đại diện cho quy mô kho tài liệu hàng trăm sách.
- **Điều kiện so sánh tự nhiên ở Exp 1 & Cô lập hệ tệp ở Exp 3:** Mô hình Zero-Shot không được cấp bảng giá EVN/thuế hay file PDF nội bộ trong prompt; kết quả chứng minh ưu thế của kiến trúc gắn công cụ/RAG cục bộ hơn là chê năng lực lập luận thuần túy của `qwen2.5:7b`.
- **Dữ liệu tổng hợp, mất cân bằng OOC & vận hành dài ngày:** Tập `1,915` mẫu Dual-Mode được sinh bán tự động từ sách & lịch; riêng nhánh `tutor` mới có `7/552` (`1.27%`) mẫu `ooc_honest_refusal` (khiến `tos-v2` độc lập đạt `0/3` OOC và cần nâng lên $\ge 15\text{–}20\%$ ở bản `tos-v3`, hiện được bảo vệ `5/5` bằng chốt chặn `has_evidence` trong `app/book_rag.py`). Ngoài thực tế hệ thống hiện mới ghi nhận ít phiên dùng cá nhân (`4` hội thoại, `2` ghi nhớ dài hạn, `0` wake trace chờ gộp).

---

## 7. Các Bài báo Khoa học Liên quan & So sánh Kế thừa

### 7.1. Ma trận So sánh Kế thừa

| Hướng nghiên cứu | Công trình Tiêu biểu | Điểm TOS v3.0 kế thừa | Điểm khác biệt / Cải tiến của TOS |
| :--- | :--- | :--- | :--- |
| **Tư duy Hệ thống 1–2 & Thức–Ngủ** | Dual-Process Theory [Kahneman, 2011]; **DreamCoder** [Ellis et al., PLDI 2021] | Phân tách phản xạ nhanh (`System-1`) vs suy luận chậm (`System-2`); chu kỳ Wake tích lũy – Sleep nén thành thư viện hàm. | Thay DSL thuần hàm số bằng **Python Sandbox có AST Whitelist, LoopGuard & Boundary Tests**; gộp thêm QLoRA distillation từ vết tự sửa. |
| **Tác tử dùng Công cụ & Tự chế Tool** | **ReAct** [Yao et al., ICLR 2023]; **Toolformer** [Schick et al., NeurIPS 2023]; **LATM** [Cai et al., ICLR 2024]; **Voyager** [Wang et al., 2023] | Vòng Thought–Action–Observation (ReAct); mô hình làm ra tool Python tái sử dụng (LATM) và lưu thư viện kỹ năng (Voyager). | Khắc phục điểm yếu phải gọi LLM tốn kém cho mỗi lần gọi tool bằng **Pure-TF-IDF 2-stage router (`1.17 ms`)** và đóng băng vào ổ đĩa cục bộ `tool_registry/`. |
| **Tự sửa mã & Tự phản chiếu** | **Reflexion** [Shinn et al., NeurIPS 2023]; **Self-Debugging** [Chen et al., ICLR 2024] | Hồi tiếp thông điệp lỗi thực thi/biên dịch để LLM tự sửa mã trong bộ nhớ ngắn hạn. | Ràng buộc sửa lỗi tối đa 3 vòng dưới **AST Gatekeeper + Property Boundary Tests**, và biến các cặp `(lỗi -> vá đúng)` thành mẫu SFT huấn luyện lại não QLoRA. |
| **Truy xuất Tài liệu Lai (Hybrid RAG)** | **RAG** [Lewis et al., NeurIPS 2020]; **BM25** [Robertson & Zaragoza, 2009]; **RRF** [Cormack et al., SIGIR 2009]; **Nomic Embed** [Nussbaum et al., 2024] | Kết hợp từ khóa thưa BM25 với dense vector ngữ nghĩa (`nomic-embed-text`) bằng công thức hợp nhất thứ hạng không cần tham số học phức tạp RRF ($k=60$). | Bổ sung **mở rộng từ điển song ngữ Việt–Anh**, **hiệu chuẩn phân vị P90** chống dị hướng tiếng Việt, **Chapter Lock** và **Anchor/Diacritic Guardrail**. |
| **Tinh chỉnh & Mô hình nền** | **LoRA** [Hu et al., ICLR 2022]; **QLoRA** [Dettmers et al., NeurIPS 2023]; **Qwen2.5** [Qwen Team, 2024] | Đóng băng trọng số NF4 4-bit, chỉ huấn luyện các adapter hạng thấp trên 7 lớp chiếu tuyến tính của `Qwen2.5-7B-Instruct` và xuất Q4_K_M GGUF. | Áp dụng **Dual-Mode Conditioning** (`[MODE:JSON_TOOL]`, `[MODE:TUTOR]`, `[MODE:CHAT]`) + Completion-Only Loss trên GPU T4 miễn phí. |
| **An toàn Agent** | **Indirect Prompt Injection** [Greshake et al., 2023] | Nhận diện rủi ro mã độc / chỉ thị tiêm ẩn trong dữ liệu ngoài khi agent xử lý chuỗi vào. | Cô lập bằng thẻ `<untrusted_trace_data>`, regex mask PII tiếng Việt (`CCCD/SĐT/STK`), kiểm toán AST và chặn Path Traversal ở mức OS. |
| **Thống kê Thực nghiệm** | **Wilson** [1927]; **Wilcoxon** [1945]; **McNemar** [1947] | Báo cáo khoảng tin cậy tỷ lệ trên mẫu vừa/nhỏ và kiểm định ghép cặp không tham số. | Áp dụng xuyên suốt toàn bộ 5 thực nghiệm ablation trong `scripts/run_academic_benchmark.py`. |

### 7.2. Danh mục Tài liệu Tham khảo Đã Đối chiếu

1. Kahneman, D. (2011). *Thinking, Fast and Slow*. Farrar, Straus and Giroux.
2. Ellis, K., Wong, C., Nye, M., Sablé-Meyer, M., Morales, L., Hewitt, L., Cary, L., Solar-Lezama, A., & Tenenbaum, J. B. (2021). *DreamCoder: Bootstrapping Inductive Program Synthesis with Wake-Sleep Library Learning*. Proceedings of the 42nd ACM SIGPLAN International Conference on Programming Language Design and Implementation (PLDI 2021), `arXiv:2006.08381`.
3. Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2023). *ReAct: Synergizing Reasoning and Acting in Language Models*. ICLR 2023, `arXiv:2210.03629`.
4. Schick, T., Dwivedi-Yu, J., Dessì, R., Raileanu, R., Lomeli, M., Zettlemoyer, L., Cancedda, N., & Scialom, T. (2023). *Toolformer: Language Models Can Teach Themselves to Use Tools*. NeurIPS 2023, `arXiv:2302.04761`.
5. Cai, T., Wang, X., Ma, T., Chen, X., & Zhou, D. (2024). *Large Language Models as Tool Makers*. ICLR 2024, `arXiv:2305.17126`.
6. Wang, G., Xie, Y., Jiang, Y., Mandlekar, A., Xiao, C., Zhu, Y., Fan, L., & Anandkumar, A. (2023). *Voyager: An Open-Ended Embodied Agent with Large Language Models*. `arXiv:2305.16291`.
7. Shinn, N., Cassano, F., Berman, E., Gopinath, A., Narasimhan, K., & Yao, S. (2023). *Reflexion: Language Agents with Verbal Reinforcement Learning*. NeurIPS 2023, `arXiv:2303.11366`.
8. Chen, X., Lin, M., Schärli, N., & Zhou, D. (2024). *Teaching Large Language Models to Self-Debug*. ICLR 2024, `arXiv:2304.05128`.
9. Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W., Rocktäschel, T., Riedel, S., & Kiela, D. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS 2020, `arXiv:2005.11401`.
10. Robertson, S., & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond*. Foundations and Trends in Information Retrieval, 3(4), 333–389.
11. Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*. Proceedings of the 32nd International ACM SIGIR Conference (SIGIR 2009), 758–759.
12. Nussbaum, Z., Morris, J. X., Duderstadt, B., & Mulyar, A. (2024). *Nomic Embed: Training a Reproducible Long Context Text Embedder*. `arXiv:2402.01613`.
13. Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR 2022, `arXiv:2106.09685`.
14. Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS 2023 (Oral), `arXiv:2305.14314`.
15. Qwen Team (Alibaba Group). (2024). *Qwen2.5 Technical Report*. `arXiv:2412.15115`.
16. Greshake, K., Abdelnabi, S., Mishra, S., Endres, C., Holz, T., & Fritz, M. (2023). *Not What You've Signed Up For: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection*. `arXiv:2302.12173`.
17. Wilson, E. B. (1927). *Probable Inference, the Law of Succession, and Statistical Inference*. JASA, 22(158), 209–212; Wilcoxon, F. (1945). *Individual Comparisons by Ranking Methods*. Biometrics Bulletin, 1(6), 80–83; McNemar, Q. (1947). *Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages*. Psychometrika, 12(2), 153–157.


---

## 9. Cập nhật Phiên bản v3.2 — Hợp nhất `tos-v3` & Kiến trúc Linger (26/11/2026)

Để khắc phục hạn chế của v3.0 (phải tráo mô hình `tos-v2` ↔ `qwen2.5:7b` trên 8 GB VRAM và thiếu lớp tác tử an toàn nhiều bước), phiên bản **v3.2** nâng cấp hệ thống với các thành phần đã được kiểm chứng thực tế:

1. **Mô hình đơn `tos-v3` + `OllamaPriorityScheduler` ([app/core/scheduler.py](file:///d:/TOS_Agent/app/core/scheduler.py)):**
   - Gộp `MODEL_NAME=tos-v3` và `TUTOR_MODEL_NAME=tos-v3` (huấn luyện Dual-Mode v3 trên Kaggle T4 với `2,387` mẫu, gồm `192` mẫu `ooc_honest_refusal`), đạt **`12/12` (`100%`)** Exp 4 JSON, **`12/12`** Unseen JSON_TOOL và **`3/4` (`75%`)** OOC độc lập (`100%` khi kết hợp Strict Book Lock).
   - Toàn bộ điểm gọi Ollama (`app/wake/tutor_synthesis.py`, `app/book_rag.py`, `app/book_hybrid.py`, `app/sleep_engine.py`) đi qua khóa đơn VRAM min-heap với 3 mức ưu tiên **P0** (Chat trực tiếp) > **P1** (Sub-agent / Batch Embedding) > **P2** (Pha Ngủ / Wiki / Digest / Proactive Watcher).
2. **Bảo mật cô lập & Hàng đợi Phê duyệt ([app/core/isolated_runner.py](file:///d:/TOS_Agent/app/core/isolated_runner.py), [app/core/approval_queue.py](file:///d:/TOS_Agent/app/core/approval_queue.py)):**
   - Chạy mã phân tích trong tiến trình con `python -I` có thể ngắt cứng khi quá timeout sau lớp kiểm duyệt AST; các đề xuất sửa mã nguồn qua `swe_dev.propose_code_patch` chỉ sinh `ApprovalTicket` + unified diff, kiểm tra **SHA-256 chống TOCTOU** và `ast.parse` trước khi ghi nguyên tử.
3. **5 Domain Skills, `SkillRouter` FTS5 & Bộ nhớ Wiki/Dreaming (`app/skills/`, `app/memory/`):**
   - `SkillRouter` (`app/core/skill_router.py`) chọn tối đa **2 skill** phù hợp nhất (`swe_dev`, `research_kb`, `local_data_ops`, `project_orchestrator`, `info_digest`), kèm lọc stopword tiếng Việt (`0` kích hoạt nhầm trên câu xã giao) và cầu nối slash command ngay trong chat (`/wiki`, `/team`, `/approvals`, `/digest`, `/skills`).
   - `linger_memory.db` (`app/memory/schema_v2.sql`) quản lý `wiki_pages` + `wiki_fts` (`[[slug]]`), `behavioral_rules` (cửa sổ 24 giờ, `implicit_pushback`, `implicit_expedite`, `direct`, decay), `interaction_logs`, `background_tasks` đồng bộ hai chiều với `workspace/team.md`, và `approval_tickets`.
4. **Chỉ số kiểm chứng kỹ thuật sau hợp nhất:**
   - `ruff check .`: **`0` lỗi** trên toàn bộ dự án (`app/`, `tests/`, `scripts/`, `eval_tos.py`).
   - `pytest`: **`48/48 PASSED` (`100%`)**, độ phủ toàn `app/` đạt **`81%`** (riêng lớp Linger đạt **`87%`**).
   - Kiểm tra trực tiếp trên server (`127.0.0.1:8000` + `tos-v3`): System-1 đạt `1–23 ms` (`1 ms` chào hỏi, `4 ms` VAT, `13 ms` TKB, `23 ms` Âm lịch), `43 ms` tra cứu TOC sách, `8,009 ms` Deep Mode `tos-v3` kèm `<think>`, `11/11` endpoint Linger chặn `401` khi thiếu `X-API-Key`, và `12/12` mẫu tấn công sandbox/traversal bị chặn.
