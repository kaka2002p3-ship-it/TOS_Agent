# AGENTS.md — Quy tắc Vận hành Kiến trúc Linger trong TOS_Agent v3.2

Tài liệu này quy định biên giới vận hành chuẩn cho mọi agent, sub-agent và kỹ năng chạy trong `TOS_Agent`.

## 1. Thứ tự Ưu tiên Tài nguyên & VRAM (`OllamaPriorityScheduler`)
- Hệ thống vận hành theo kiến trúc **Dual-Specialist (`MODEL_NAME=tos-v3` cho Router/Tool/JSON + `TUTOR_MODEL_NAME=qwen2.5:7b` cho Deep Tutor/RAG Synthesis)** + **`TOS_EMBED_MODEL=nomic-embed-text`** qua Ollama trên 8 GB VRAM.
- Mọi phiên suy luận/embedding Ollama đều đi qua khóa đơn `OllamaPriorityScheduler` (`app/core/scheduler.py`), đảm bảo **tối đa 1 phiên suy luận Ollama tại một thời điểm** (không nạp/suy luận song song gây tràn VRAM).
- Mức ưu tiên tuyệt đối:
  1. `Priority 0 (CRITICAL)`: Chat trực tiếp của người dùng (`/api/v1/ask`, `/api/v1/ask/stream`) và xử lý lệnh duyệt ticket.
  2. `Priority 1 (NORMAL)`: Tác vụ phân tích nền của `TeamOrchestrator` (`workspace/team.md`).
  3. `Priority 2 (BACKGROUND)`: Pha Ngủ & giám sát chủ động (`WikiSynthesizer`, `DreamingEngine`, `info_digest`, `AnotherMeWatcher`).
- Worker Priority 1 và 2 phải kiểm tra `scheduler.yield_if_high_priority()` giữa các bước và nhường GPU ngay khi có yêu cầu Priority 0.

## 2. Đường dẫn Nhanh System-1 vs System-2 + Nạp `behavioral_rules`
- Đường dẫn nhanh System-1 (`Greeting`, `Long-Term Memory`, `19 consolidated tools`, `Strict Per-PDF Book Lock`) giữ nguyên độ trễ `< 10 ms`, **không gọi DB thừa** trên fast-path.
- Ở các nhánh gọi LLM (`Deep Tutor`, `Thinking`), kẹp thêm `DreamingEngine().get_active_rules_prompt(max_rules=10)` (`< 300` tokens) vào system prompt.

## 3. Tuyển chọn Kỹ năng Động (`SkillRouter`)
- Trước khi gọi tác tử kỹ năng, `app/core/skill_router.py` truy vấn SQLite FTS5 + từ khóa không dấu và chọn **tối đa 2 skill phù hợp nhất** trong `app/skills/`:
  - `swe_dev` — Đọc mã nguồn an toàn, đề xuất patch (`ApprovalQueue`), chẩn đoán whitelist (`ruff`/`pytest`/`py_compile`).
  - `research_kb` — Truy vấn 2 tầng (`wiki_fts` + `[[slug]]` và Hybrid Book RAG).
  - `local_data_ops` — Phân tích CSV/Excel/JSON 100% offline (Host đọc an toàn + `IsolatedRunner` tính toán).
  - `project_orchestrator` — Đồng bộ kế hoạch đa bước với `workspace/team.md`.
  - `info_digest` — Tổng hợp bản tin Pha Ngủ lọc nhiễu theo `behavioral_rules`.

## 4. Biên giới An toàn (AST Sandbox + IsolatedRunner + ApprovalQueue)
- **Cấm thực thi mã không kiểm duyệt:** Mọi đoạn Python sinh ra từ tool/skill bắt buộc phải đi qua `app/sleep/sandbox.py` (`validate_ast_security`) và chạy trong subprocess cô lập `IsolatedRunner` (`python -I`, kill khi timeout).
- **Cấm tự ý sửa mã nguồn trên đĩa:** Mọi thay đổi mã qua `swe_dev.propose_code_patch` chỉ sinh unified diff + `ApprovalTicket` trong `ApprovalQueue`. Chỉ được ghi tệp khi người dùng duyệt qua `POST /api/v1/approvals/{ticket_id}/resolve`.
- **Bảo vệ dữ liệu nhạy cảm:** Mọi log, trace, trang wiki và thông báo lỗi đều đi qua `mask_sensitive_data()` (ẩn CCCD, SĐT, STK) và `sanitize_failure_text()` (ẩn đường dẫn tuyệt đối trên host).

## 5. Lệnh Kiểm thử Chuẩn
- Kiểm tra lint: `.\.venv\Scripts\ruff.exe check app tests\unit tests\api tests\conftest.py`
- Chạy toàn bộ test: `.\.venv\Scripts\python.exe -m pytest -v`
