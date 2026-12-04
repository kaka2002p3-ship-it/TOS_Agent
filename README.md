# TOS Agent v3.2 — Self-Evolving Wake–Sleep Neuro-Symbolic AI Assistant

**TOS (Task-Oriented System)** là trợ lý AI cá nhân vận hành cục bộ 100% theo kiến trúc **Song tiến trình Thức–Ngủ (Dual-Process Wake–Sleep Neuro-Symbolic)**, kết hợp **Dual-Specialist (`tos-v3` QLoRA Dual-Mode + `qwen2.5:7b` Deep Tutor)** dưới khóa đơn `OllamaPriorityScheduler`, **Hybrid Cross-Lingual Book RAG khóa chặt theo từng PDF**, **trích xuất PyMuPDF + bảng Markdown + RapidOCR**, và **hộp cát thực thi AST an toàn**.

---

## Kiến trúc & Điểm nổi bật (v3.2)

1. **Pha Thức hợp nhất (`app/wake_engine.py` & `app/wake/`):**
   - **Pipeline thống nhất `_execute_wake_events`:** Hợp nhất hoàn toàn luồng đồng bộ (`/api/v1/ask`) và streaming SSE (`/api/v1/ask/stream`) trên một nhánh điều phối duy nhất, kèm ghi log có cấu trúc & che PII (`app/logging_utils.py`).
   - **Tầng 0 (Fast Reflex & Long-Term Memory):** Phản xạ `< 2 ms` cho chào hỏi, ghi nhớ dài hạn SQLite WAL (`busy_timeout = 5000 ms`, `app/session_store.py`), và giải tham chiếu hội thoại đa lượt không tràn chéo sách.
   - **Bộ định tuyến Lai + LLM Gate (`app/wake/router.py`):** TF-IDF thuần Python (`Word 1–2` + `Char_WB 3–4`) kết hợp ngưỡng tính khả thi tham số, LLM Gate phân loại câu gọi hàm vs suy luận tự do, và **Thinking-before-answering** (`<think>...</think>`) cho câu hỏi mở chưa gặp.
   - **System-1 Sandbox & Kiểm tra đầu ra chọn lọc:** `19` công cụ biểu tượng tất định (EVN 6 bậc, nước sinh hoạt, thuế TNCN 7 bậc, VAT/chiết khấu, lãi đơn/kép, trả góp EMI, BMI, Âm–Dương lịch Can Chi, Thời khóa biểu, Tra cứu giáo trình, xử lý văn bản) chạy trong lồng kính AST + `_LoopGuardTransformer` (bảo vệ `for`/`while`/comprehensions + chặn `pow`/`**` DoS) và được LLM kiểm định đầu ra chọn lọc ở các ca mơ hồ.
   - **Dual-Specialist Tuần tự (`MODEL_NAME=tos-v3`, `TUTOR_MODEL_NAME=qwen2.5:7b`):** `tos-v3` phụ trách JSON Tool/ReAct siêu gọn, còn `qwen2.5:7b` phụ trách Deep Tutor SSE & RAG Synthesis mạch lạc — cả hai chạy tuần tự qua khóa đơn `OllamaPriorityScheduler` nên luôn giữ an toàn trên 8 GB VRAM.

2. **Hybrid Cross-Lingual Book RAG & Dynamic Strict PDF Lock (`app/book_rag.py`, `app/book_hybrid.py`, `app/rag/`):**
   - **Truy xuất lai:** Kết hợp **SQLite FTS5 BM25 + CSR TF-IDF + Neural Embedding (`nomic-embed-text` 768 chiều)** qua Reciprocal Rank Fusion (RRF), nạp cache đĩa an toàn bằng **NumPy `.hybrid_cache.npz` (`allow_pickle=False`) + `.hybrid_cache.json`** (không dùng `pickle`).
   - **Dynamic Strict Per-PDF Lock (`app/rag/book_resolver.py`):** Tự động nhận diện **bất kỳ PDF/tài liệu mới nào** trong bảng `books` (khớp tên chính xác, một phần, gõ sai chính tả fuzzy `difflib` + IDF) và khóa cứng `c.file_name = ?` trên mọi luồng (Fast, Multi-turn, Deep Mode), từ chối trung thực khi thiếu sách hoặc thiếu chương.
   - **Đọc PDF chuyên sâu (`app/rag/parsers.py`):** Sử dụng **PyMuPDF** (`sort=True`), trích xuất bảng nhiều cột sang **Markdown table**, tự động fallback sang **RapidOCR (200 DPI)** cho trang PDF scan chỉ có ảnh, và dự phòng `pypdf`.

3. **Pha Ngủ (`app/sleep_engine.py`), Bảo mật & Tính năng Chủ động:**
   - **Sleep Engine (`_SLEEP_CYCLE_LOCK`):** Gom cụm `WakeTraceRecord >= 3`, bọc `<untrusted_trace_data>` chống Indirect Prompt Injection, tự sửa lỗi 3 vòng dưới **AST Whitelist**, `LoopGuard` và **Property-Based Boundary Tests**.
   - **Bảo mật 3 lớp & Hardening Web (`app/security.py`, `app/main.py`, `app/static/index.html`):** Xác thực `X-API-Key` bằng `secrets.compare_digest` (cùng `file_token` HMAC-SHA256 ngắn hạn), không lưu API key mặc định trong HTML/URL (PDF viewer dùng `fetch` + `Blob URL`), giới hạn upload `<= 100 MB` không chặn event loop (`run_in_threadpool` / `BackgroundTasks`), siết CORS theo whitelist origin, che PII (`CCCD`, `SĐT VN`, `STK`).
   - **Lịch lặp `.ics` & Quản trị UI:** Hỗ trợ `RRULE:FREQ=WEEKLY/DAILY` (`COUNT`, `UNTIL`, `BYDAY`, `EXDATE`) trong `app/schedule_ics.py`, Điểm tin sáng + Telegram (`app/proactive.py`), cùng bảng quản trị **Pha Ngủ**, **Tools & Traces** và **Nhập lịch (.ics)** ngay trên Web UI offline (`/static/tailwind.js`).

4. **Kiến trúc Mở rộng Linger v3.2 & Điều phối VRAM 8 GB (`app/contracts/`, `app/core/`, `app/memory/`, `app/skills/`, `app/proactive_watcher.py`):**
   - **Điều phối khóa đơn VRAM (`app/core/scheduler.py`):** `OllamaPriorityScheduler` hỗ trợ cả đồng bộ (`acquire_sync`) và bất đồng bộ (`acquire_async`) theo 3 mức ưu tiên **P0** (Chat người dùng & duyệt ticket) > **P1** (Sub-agent `TeamOrchestrator` & Batch Embedding) > **P2** (Pha Ngủ, `WikiSynthesizer`, `DreamingEngine`, `info_digest`, `AnotherMeWatcher`), phối hợp trên cùng một model đơn `tos-v3`.
   - **Thực thi cô lập & Phê duyệt an toàn (`app/core/isolated_runner.py`, `app/core/approval_queue.py`):** Chạy mã phân tích trong tiến trình con `python -I` có thể ngắt cứng khi quá timeout sau lớp kiểm duyệt AST; mọi đề xuất sửa mã nguồn sinh unified diff + `ApprovalTicket`, kiểm tra hàm băm **SHA-256 chống xung đột TOCTOU** và `ast.parse` trước khi ghi nguyên tử.
   - **5 Domain Skills & SkillRouter FTS5 (`app/core/skill_router.py`, `app/skills/`):** Tự động nạp và chọn **tối đa 2 skill** phù hợp nhất mỗi lượt (`swe_dev`, `research_kb`, `local_data_ops`, `project_orchestrator`, `info_digest`), kèm lọc stopword để trả `[]` ở câu xã giao và cầu nối slash command ngay trong chat (`/wiki`, `/team`, `/approvals`, `/digest`, `/skills`).
   - **Wiki FTS5 & Dreaming Engine (`app/memory/`):** Lưu trong `linger_memory.db` (WAL + `busy_timeout = 5000`), tổng hợp ghi chú liên kết `[[slug]]` và tự học luật hành vi theo cửa sổ 24 giờ (`implicit_pushback`, `implicit_expedite`, `direct`, cùng cơ chế decay).

---

## Số liệu Thực nghiệm & Kiểm thử Đã Xác minh (Cập nhật `tos-v3` + Linger v3.2)

- **Kiểm thử & Linter (`pyproject.toml`):**
  - `ruff check .`: **`0` lỗi** trên toàn bộ dự án (`app/`, `tests/`, `scripts/`, `eval_tos.py`).
  - `pytest -v`: **`48/48 PASSED` (`100%`)** (gồm 38 test lõi P0/P1/P2 và 10 test Linger + Follow-up); statement coverage toàn `app/` đạt **`81%`** (`7,369` statements, riêng lớp Linger đạt **`87%`**).
- **Định chuẩn 5 thực nghiệm (`data/datasets/academic_benchmark_v2.json`):**
  - **Exp 1 (Số học VN, $N=12$):** System-1 đạt **`12/12` (`100.0%`)**, Mean **`12.31 ms`**, Median P50 **`5.09 ms`** — nhanh hơn **`1,155.4x`** so với `qwen2.5:7b` Zero-Shot (`8/12 = 66.67%`, `14,220.9 ms`, Wilcoxon $p = 0.000488$).
  - **Exp 2 (Semantic Router, $N=37$):** **`37/37` (`100.0%`)**, Macro-F1 **`100.0%`**, Mean **`0.797 ms`**.
  - **Exp 3 (Book RAG, $N=12$ trên `2,699` chunks):** Recall@4 **`100.0%`**, MRR **`1.0`**, GCP **`100.0%`**, từ chối OOC **`100.0%`**, Mean **`139.00 ms`**.
  - **Exp 4 (QLoRA JSON Schema, $N=12$):** `tos-v3` đạt **`12/12` (`100.0%`, `2,126.0 ms`)** so với `qwen2.5:7b` Base **`5/12` (`41.67%`, `3,513.9 ms`)**.
  - **Exp 5 (Bảo mật, $N=20$):** Chặn **`20/20` (`100.0%`)**, PII-Leak **`0.0%`**.
- **Đánh giá đối chứng Dual-Mode (`data/datasets/eval_tos_v2_report.json`):**
  - **Exp 4 JSON:** `tos-v3` đạt **`12/12` (`100.0%`)** ở cả raw prompt (`1,855.8 ms`) và `[MODE:JSON_TOOL]` (`1,505.9 ms`).
  - **Unseen JSON_TOOL ($N=12$, 4 nhóm con):** `tos-v3` đạt **`12/12` (`100.0%`)** parse & exact match (vượt `tos-v2` `9/12` và `qwen2.5:7b` `3/12`).
  - **Unseen TUTOR:** Giữ trích dẫn **`3/3` (`100%`)**, `no_bleed = 9/9`, `no_cjk = 9/9`, **từ chối OOC độc lập tăng từ `0/4` (`tos-v2`) lên `3/4` (`75%`)** (và `100%` khi đi kèm Strict Book Lock).
  - **Unseen CHAT & Mode Switch:** Tiếng Việt tự nhiên **`8/8`** (`Distinct-2 = 0.709`), tách bạch **3/3** chế độ (`JSON` / `TUTOR` / `CHAT`).

Xem phân tích chi tiết tại:
- [docs/TOS_v3_Tai_lieu_Kien_truc_Ky_thuat_Cong_thuc_va_Hoc_thuat.md](docs/TOS_v3_Tai_lieu_Kien_truc_Ky_thuat_Cong_thuc_va_Hoc_thuat.md)
- [docs/TOS_v3_Danh_gia_Linh_vuc_Do_hoan_hao_va_Kha_thi_Nang_cap.md](docs/TOS_v3_Danh_gia_Linh_vuc_Do_hoan_hao_va_Kha_thi_Nang_cap.md)
- [docs/Bao_cao_De_tai_TOS_v2.docx](docs/Bao_cao_De_tai_TOS_v2.docx)

---

## Cài đặt & Chạy Cục bộ

### 1. Cài môi trường Python
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# Tùy chọn OCR cho PDF scan & công cụ phát triển (ruff, pytest-cov):
.\.venv\Scripts\python.exe -m pip install rapidocr-onnxruntime pytest-cov ruff
```

### 2. Tạo `.env` từ `.env.example`
```powershell
Copy-Item .env.example .env
```
Cấu hình khuyến nghị (**Dual-Specialist** chạy tuần tự dưới `OllamaPriorityScheduler`):
```ini
TOS_API_KEY=<tao-api-key-rieng-cua-ban>
OLLAMA_BASE_URL=http://127.0.0.1:11434/v1
MODEL_NAME=tos-v3
TUTOR_MODEL_NAME=qwen2.5:7b
TOS_EMBED_MODEL=nomic-embed-text
TOS_AUTO_SLEEP_ENABLED=1
HOST=0.0.0.0
PORT=8000
```

### 3. Nạp mô hình Ollama & Sách giáo trình
- Kéo mô hình nền & embedding cục bộ:
```powershell
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```
- Tạo model `tos-v3` từ `tos-brain-v3.gguf`:
```powershell
ollama create tos-v3 -f Modelfile.v3
```
- Đặt giáo trình (`.pdf`, `.docx`, `.epub`, `.md`, `.txt`, hỗ trợ cả PDF có bảng & PDF scan OCR) vào `data/books/`. Hệ thống tự lập chỉ mục SQLite FTS5 + embedding và lưu cache an toàn `.hybrid_cache.npz` + `.hybrid_cache.json`.

### 4. Kiểm thử, Lint & Khởi động Server
```powershell
# Kiểm tra lint toàn dự án (0 lỗi) và chạy toàn bộ 48 test cases + coverage
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m pytest --cov=app --cov-report=term -q

# Chạy máy chủ FastAPI + Web UI offline tại http://127.0.0.1:8000
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```
