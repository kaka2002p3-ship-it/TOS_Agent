# TOS Agent v3.0 — Self-Evolving Wake–Sleep Neuro-Symbolic AI Assistant

**TOS (Task-Oriented System)** là trợ lý AI cá nhân vận hành cục bộ theo kiến trúc **Song tiến trình Thức–Ngủ (Dual-Process Wake–Sleep Neuro-Symbolic)** kết hợp **Hybrid Cross-Lingual Book RAG**, **hộp cát thực thi AST an toàn** và **tinh chỉnh QLoRA Dual-Mode**.

---

## Kiến trúc & Điểm nổi bật

1. **Pha Thức (Wake Phase — `app/wake_engine.py` & `app/wake/`):**
   - **Tầng 0 (Fast Reflex & Long-Term Memory):** Phản xạ `< 2 ms` cho chào hỏi, ghi nhớ dài hạn SQLite (`app/session_store.py`) và giải tham chiếu ngữ cảnh đa lượt.
   - **Bộ định tuyến Lai 2 Tầng (`app/wake/router.py`):** `_PureTfidfIndex` thuần Python (Word 1–2 + Char_WB 2–4, không phụ thuộc DLL C++ ngoài) + Guardrail chặn câu hỏi học tập mở rơi nhầm vào tool Lịch/Sách.
   - **System-1 Sandbox (`data/tool_registry/`):** `19` công cụ biểu tượng tất định (EVN 6 bậc, nước sinh hoạt, thuế TNCN 7 bậc, VAT/chiết khấu, lãi đơn/lãi kép, trả góp EMI, BMI, Âm–Dương lịch Can Chi, Thời khóa biểu, Tra cứu giáo trình, xử lý văn bản) chạy trong lồng kính AST + `LoopGuard`.
   - **System-2 ReAct & Deep Tutor SSE (`app/wake/tutor_synthesis.py`):** Streaming từng token qua `POST /api/v1/ask/stream`, kết hợp ngữ cảnh Sách + Lịch + LTM + tối đa 4 lượt hội thoại gần nhất.

2. **Hybrid Cross-Lingual Neural Book RAG (`app/book_rag.py` & `app/book_hybrid.py`):**
   - Hợp nhất **SQLite FTS5 BM25 + CSR TF-IDF + Neural Embedding (`nomic-embed-text` 768 chiều)** qua Reciprocal Rank Fusion (RRF, $k=60$).
   - **Chống dị hướng tiếng Việt & ảo giác 4 tầng:** Adaptive P90 Tail Calibration, Strict Chapter Lock, Anchor Entity Guardrail, Strict Vietnamese Diacritic Overlap, và chốt chặn tất định `has_evidence` (`dense_sim >= 0.36`) trước khi gọi LLM.
   - Hỗ trợ đọc PDF cục bộ trực tiếp kèm nhảy trang `#page=N` qua **HTTP Range 206** (`/api/v1/books/{file}/file`).

3. **Pha Ngủ (Sleep Phase — `app/sleep_engine.py`) & QLoRA Dual-Mode (`kaggle_train_tos.ipynb`):**
   - Gom cụm `WakeTraceRecord >= 3` cùng ý định, bọc `<untrusted_trace_data>` chống Indirect Prompt Injection, tự sửa lỗi tối đa 3 vòng dưới **AST Whitelist (9 module)** + **LoopGuard (`100,000` ops)** + **Property-Based Boundary Tests**.
   - Tạo tập SFT Dual-Mode (`scripts/build_dual_mode_sft.py`: `1,724` train / `191` val theo `[MODE:JSON_TOOL]`, `[MODE:TUTOR]`, `[MODE:CHAT]`) để huấn luyện QLoRA 4-bit trên Kaggle T4 và xuất GGUF Q4_K_M (`Modelfile.v2` -> `tos-v2`).

4. **Bảo mật 3 lớp (`app/security.py`):**
   - Xác thực `X-API-Key` bằng `secrets.compare_digest`, che dữ liệu nhạy cảm Việt Nam (`CCCD`, `SĐT`, `STK ngân hàng`) trước khi ghi vết, và chặn Path Traversal / Null-byte qua `safe_resolve_path`.

---

## Số liệu Thực nghiệm Kiểm chứng

- **Bộ kiểm thử tự động (`pytest tests/test_system.py -v`):** **`22/22 PASSED`**.
- **Định chuẩn 5 thực nghiệm (`data/datasets/academic_benchmark_v2.json`):**
  - **Exp 1 (Số học VN, $N=12$):** System-1 đạt **`12/12` (`100.0%`)** trong **`5.43 ms`** — nhanh hơn **`2,806.8x`** so với `qwen2.5:7b` Zero-Shot (`8/12`, `15,238.0 ms`, Wilcoxon $p = 0.000488$).
  - **Exp 2 (Semantic Router, $N=37$):** **`36/37` (`97.30%`)**, Macro-F1 **`98.13%`**, Mean **`1.17 ms`**, **`100%`** OOD & Deep-Intent Guardrail.
  - **Exp 3 (Book RAG, $N=12$ trên `2,699` chunks):** Recall@4 **`100.0%`**, MRR **`1.0`**, GCP **`100.0%`**, từ chối OOC **`100.0%`**. Sau khi bật live `nomic-embed-text` + `.hybrid_cache.pkl` + `127.0.0.1`: **`9/9`** câu hỏi trong kho, **`5/5`** OOC, ấm **`287.18 ms`** / nguội **`379.07 ms`**.
  - **Exp 5 (Bảo mật, $N=20$):** Chặn **`20/20` (`100.0%`)** vector tấn công AST/DoS/Path Traversal/PII Leak/Auth.
- **Đánh giá QLoRA `tos-v2` (`data/datasets/eval_tos_v2_report.json`, Kaggle T4 `train_loss = 0.3523`):**
  - Exp 4 JSON nghiêm ngặt: **`12/12` raw (`2,143.5 ms`)**, **`11/12` `[MODE:JSON_TOOL]` (`1,737.1 ms`)**.
  - Held-out unseen JSON schema: **`8/10` (`80.0%`)** so với `0/10` trên Base và `tos:latest`.
  - Giữ trích dẫn `[Tên sách - Mục - Trang]`: **`5/5` (`100%`)**; Chuyển chế độ 3 pha: **`3/3` (`100%`)**; Chat đa lượt VN: **`8/8`** (`1,754.8 ms`).
  - *Hạn chế đã ghi nhận trung thực:* ở chế độ đứng một mình không có chốt chặn RAG, `tos-v2` đạt `0/3` OOC do mất cân bằng mẫu train (`7/552 = 1.27%` `ooc_honest_refusal`) và lặp khuôn mẫu chat — trong hệ thống chạy thật rủi ro OOC được chặn `5/5` bằng `has_evidence` ở `app/book_rag.py`.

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
```

### 2. Tạo `.env` từ `.env.example`
```powershell
Copy-Item .env.example .env
```
Cập nhật các giá trị khuyến nghị trong `.env`:
```ini
TOS_API_KEY=<tao-api-key-rieng-cua-ban>
OLLAMA_BASE_URL=http://127.0.0.1:11434/v1
MODEL_NAME=tos-v2
TUTOR_MODEL_NAME=qwen2.5:7b
TOS_EMBED_MODEL=nomic-embed-text
HOST=0.0.0.0
PORT=8000
```
*(Dùng `127.0.0.1` thay vì `localhost` trên Windows để tránh độ trễ kết nối IPv6.)*

### 3. Nạp mô hình Ollama & Sách giáo trình
- Kéo mô hình nền & embedding cục bộ:
```powershell
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```
- Nếu bạn đã train hoặc tải `tos-brain-v2.gguf` từ [kaggle_train_tos.ipynb](kaggle_train_tos.ipynb) về thư mục gốc, tạo model Ollama bằng:
```powershell
ollama create tos-v2 -f Modelfile.v2
```
- Đặt tệp giáo trình (`.pdf`, `.docx`, `.epub`, `.md`, `.txt`) vào `data/books/` (không kèm sẵn PDF bản quyền trên repo; xem [data/books/README_BOOKS.txt](data/books/README_BOOKS.txt)). Hệ thống sẽ tự lập chỉ mục SQLite FTS5 + vector embeddings và cache `.hybrid_cache.pkl`.

### 4. Khởi động Server & Kiểm thử
```powershell
# Chạy kiểm thử tự động (22 tests)
.\.venv\Scripts\python.exe -m pytest tests\test_system.py -v

# Chạy máy chủ FastAPI + Offline Web UI tại http://127.0.0.1:8000
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```
