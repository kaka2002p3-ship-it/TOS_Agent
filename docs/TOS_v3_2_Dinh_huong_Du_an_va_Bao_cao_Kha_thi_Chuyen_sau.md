# Báo cáo Chuyên sâu: Kiểm toán Toàn diện, Định hướng Chiến lược & Đánh giá Khả thi Tính năng Mới (`TOS_Agent v3.2 + Linger`)

> **Nguyên tắc biên soạn (Zero Fabrication):** Mọi số liệu phần cứng, kích thước tệp, vị trí dòng mã nguồn, kết quả thực nghiệm (`academic_benchmark_v2.json`, `eval_tos_v2_report.json`, `tos_dual_mode_stats.json`), lỗi tái lập và kết quả kiểm thử trong tài liệu này đều được kiểm toán trực tiếp trên mã nguồn và môi trường thực thi tại `D:\TOS_Agent` tính tới ngày `26/11/2026`. Các ước lượng kỹ thuật cho tính năng chưa triển khai (thời gian, RAM/VRAM dự kiến) được tách bạch rõ ràng khỏi số liệu đo thực tế.

---

## 1. Tóm tắt Điều hành & Định vị Chiến lược Dự án

### 1.1. Bức tranh Phần cứng & Nền tảng Thực đo
- **Môi trường phần cứng & HĐH:** `Windows-10-10.0.26300-SP0` (Windows 11), Python `3.11.9`, CPU `13th Gen Intel(R) Core(TM) i9-13900HX`, RAM **`15.75 GB`**, GPU `NVIDIA GeForce RTX 4060 Laptop GPU` với trần cứng **`8,188 MiB` VRAM**.
- **Ngân sách huấn luyện đám mây:** Kaggle Tesla T4 miễn phí (`30 giờ/tuần`, `0 USD`).
- **Tài sản mô hình & dữ liệu cục bộ đã kiểm kê:**
  - Mô hình fine-tune QLoRA Dual-Mode v3: [tos-brain-v3.gguf](file:///d:/TOS_Agent/tos-brain-v3.gguf) (`4,466.13 MB` / `4.36 GiB`, tạo qua [Modelfile.v3](file:///d:/TOS_Agent/Modelfile.v3) với `num_ctx = 4096`), cùng `qwen2.5:7b` (`~4.7 GB`) và `nomic-embed-text` (`274 MB` VRAM) chạy trên Ollama cục bộ.
  - Kho giáo trình (`2` PDF, `2,699` chunks, `2,699` vector 768 chiều): [books_index.db](file:///d:/TOS_Agent/data/books_index.db) (`26.87 MB`), `books_index.hybrid_cache.npz` (`24.17 MB`), `books_index.hybrid_cache.json` (`2.76 MB`), [glossary_vi_en.json](file:///d:/TOS_Agent/data/glossary_vi_en.json) (`5.2 KB`, 120 cặp Việt–Anh).
  - CSDL phiên & Linger: [session_memory.db](file:///d:/TOS_Agent/data/session_memory.db) (`500 KB`), [linger_memory.db](file:///d:/TOS_Agent/data/linger_memory.db) (`84 KB`, chứa `9` trang Wiki + `4` luật hành vi + `4` interaction logs), `data/tool_registry/` (`19` công cụ AST), [schedule.json](file:///d:/TOS_Agent/data/schedule.json) (`60` buổi học / `7` môn), [pricing_config.json](file:///d:/TOS_Agent/data/pricing_config.json) (`1.4 KB`).
- **Chỉ số nền tảng đã xác minh:**
  - `ruff check .`: **`0` lỗi** trên toàn dự án (`app/`, `tests/`, `scripts/`, `eval_tos.py`).
  - `pytest -v`: **`48/48 PASSED`** (`100%`, `15.88 s`), coverage toàn `app/` đạt **`81%`** (`7,371` statements; riêng lớp Linger đạt **`87%`**).

### 1.2. Tóm tắt Kết quả Định chuẩn Thực nghiệm Gốc
Trích từ [academic_benchmark_v2.json](file:///d:/TOS_Agent/data/datasets/academic_benchmark_v2.json) và [eval_tos_v2_report.json](file:///d:/TOS_Agent/data/datasets/eval_tos_v2_report.json):

| Thực nghiệm / Trục kiểm thử | Kết quả đối chứng (Baseline) | Kết quả `TOS_Agent` | Ý nghĩa thống kê & Giới hạn |
|---|---|---|---|
| **Exp 1: Tính toán VN (`n=12`)** | `qwen2.5:7b` Zero-Shot: **`66.67%`** (`8/12`, `14,220.9 ms`)<br>Pre-Sleep ReAct: **`25.0%`** (`3/12`, `9,667.4 ms`) | System-1 Python: **`100.0%`** (`12/12`, Wilson CI `75.75–100%`), Mean **`12.31 ms`**, P50 **`5.09 ms`** (nhanh hơn **`1,155.4x`** mean / **`2,717.3x`** median) | Wilcoxon latency `p = 0.000488`; cỡ mẫu nhỏ `n=12` |
| **Exp 2: Router (`n=37`)** | Naive Argmax: **`67.57%`** (`0%` OOD/Adv)<br>Word-only TF-IDF: **`86.49%`** (`1/6` khẩu ngữ) | Full Router: **`100.0%`** (`37/37`, Macro-F1 `100%`, Mean **`0.797 ms`**) | McNemar vs Naive `p = 0.000488`; vs Word-only `p = 0.0625` |
| **Exp 3: Book RAG (`n=12`)** | No-RAG LLM: Recall@4 **`0%`**, OOC `50%`<br>FTS5 BM25: Recall@4 **`50%`**, OOC `0%` | Hybrid RRF + Lock: Recall@4 **`100%`** (`8/8`), MRR **`1.0`**, GCP **`100%`**, OOC **`100%`** (`4/4`), Mean **`139.0 ms`** | Mới test trên `2` PDF (`n=12`); CI dưới OOC là `51.01%` |
| **Exp 4 & Val: QLoRA (`n=12+29`)** | `qwen2.5:7b` Base: Exp 4 `41.67%` (`5/12`), Val JSON `25%` (`3/12`), Tutor Cite `0/3`, OOC `2/4` (`50%`) | `tos-v3`: Exp 4 **`100%`** (`12/12`), Val JSON **`100%`** (`12/12`), Tutor Cite **`3/3`**, OOC độc lập **`3/4` (`75%`)**, Mode Switch **`3/3`** | McNemar Exp 4 `p = 0.015625`; `tos-v3` bị quên kiến thức mở (xem Mục 3) |
| **Exp 5: Bảo mật (`n=20`)** | Không bảo vệ: **`0%`** chặn, PII-Leak **`100%`** | TOS Shield: **`100.0%`** (`20/20`, CI `83.89–100%`), PII-Leak **`0.0%`** | Ma trận phòng thủ tất định |

### 1.3. Định vị Chiến lược Dự án (Strategic Positioning)
Không chạy theo hướng biến `TOS_Agent` thành một "hệ điều hành cloud đa agent cỡ lớn" (bị chặn bởi trần vật lý `8,188 MiB` VRAM và nguyên tắc bảo mật offline). Định vị chuẩn xác và có giá trị cao nhất cho dự án là:

> **"Edge-First, Verifiable Personal Neuro-Symbolic AI Workbench cho Laptop 8 GB VRAM"** — hợp nhất độ chính xác tất định `< 10 ms` của Pha Thức–Ngủ, cơ chế RAG khóa chặt theo từng PDF, hộp cát `python -I` + phê duyệt chống TOCTOU cho dữ liệu/mã nguồn cá nhân, và tự học thói quen offline không phụ thuộc cloud.

Hai mục tiêu của bạn bổ trợ trực tiếp cho nhau:
1. **Bảo vệ đề tài NCKH / Công bố khoa học (Ngắn hạn):** Đóng các lỗi biên vừa phát hiện (Mục 2.2), chuẩn hóa cấu hình Single-Model vs Dual-Specialist minh bạch, và mở rộng cỡ mẫu benchmark (`N >= 50` mỗi trục + bổ sung trục Suy luận tổng quát & 5 Skill Linger) để thu hẹp khoảng tin cậy Wilson 95%.
2. **Sản phẩm Trợ lý Cá nhân dùng hằng ngày (Trung hạn):** Khép kín các vòng tương tác đang bị hở giữa backend Linger và trải nghiệm người dùng: thông báo chủ động đẩy ra UI kèm nút phản hồi 1 chạm cho Dreaming, giao diện tải lên CSV/XLSX kết hợp `DATA_ANALYST` thực thụ, điều phối skill giới hạn 1–2 bước từ chat tự nhiên, và mở rộng lên 10–25 giáo trình/tài liệu.

---

## 2. Kiểm toán Thực trạng Codebase, Lỗi Thực tế & Độ lệch Vận hành

Kiểm kê từ **Agent 1**: Thư mục `app/` hiện có **`45` tệp `.py` (`15,439` dòng)** cùng [index.html](file:///d:/TOS_Agent/app/static/index.html) (`2,528` dòng, `128,118 B`) và `tailwind.js` (`407,279 B`). Toàn bộ `4` điểm gọi HTTP tới Ollama ([tutor_synthesis.py](file:///d:/TOS_Agent/app/wake/tutor_synthesis.py), [book_rag.py](file:///d:/TOS_Agent/app/book_rag.py), [book_hybrid.py](file:///d:/TOS_Agent/app/book_hybrid.py), [sleep_engine.py](file:///d:/TOS_Agent/app/sleep_engine.py)) đều đã đi qua khóa đơn `OllamaPriorityScheduler`. Tuy nhiên, quá trình kiểm toán sâu đã phát hiện **7 nhóm lỗi và độ lệch thực tế** cần xử lý dứt điểm:

### 2.1. Các lỗi chức năng thực tế đã tái lập được trên mã nguồn
1. **Sai tên trường `schedule.json` & lệch múi giờ UTC trong `AnotherMeWatcher` và `InfoDigestSkill`:**
   - Dữ liệu thật [schedule.json](file:///d:/TOS_Agent/data/schedule.json) (`60` dòng) dùng khóa **`mon_hoc`**, **`thoi_gian`**, **`phong_hoc`** (giống [proactive.py](file:///d:/TOS_Agent/app/proactive.py#L101-L104)).
   - Tuy nhiên [proactive_watcher.py](file:///d:/TOS_Agent/app/proactive_watcher.py#L77-L81) đọc `upcoming[0].get("mon", "môn học")` và `.get("gio", "")` $\rightarrow$ luôn sinh chuỗi lỗi *"Hôm nay (...) bạn có buổi học **môn học** lúc ."* và bỏ sót các buổi học sau buổi đầu tiên.
   - Tương tự, [info_digest/handler.py](file:///d:/TOS_Agent/app/skills/info_digest/handler.py#L40-L54) đọc `row.get('mon')`, `row.get('gio')`, `row.get('phong')` $\rightarrow$ sinh dòng digest hỏng `**Môn học** (, )`. Cả 2 tệp còn lấy `datetime.now(timezone.utc)` thay vì `UTC+7` (`_VN_TZ`), khiến lịch từ `00:00–06:59` giờ VN bị lệch 1 ngày. Hơn nữa `AnotherMeWatcher` chỉ ghi log nội bộ mà chưa có kênh đẩy ra UI và chưa khử trùng lặp thông báo giữa các chu kỳ.
2. **Lỗ hổng Guardrail với tên hàm không tồn tại bên trong sách thật (`.melt()` trong *GT Hoc may*):**
   - Thử nghiệm trực tiếp trên `books_index.db` xác nhận các câu như *"Trong sách GT Hoc may, hàm .quantum_warp() hoạt động thế nào?"*, *"Trong sách Hands-On Data Preprocessing, hàm SuperQuantumSort() hoạt động thế nào?"*, hay *"Trong sách GT Hoc may phương thức .melt() dùng làm gì?"* đều trả về **`found=True`** kèm 4 đoạn trích không liên quan.
   - **Nguyên nhân:** `book_chunks.norm_content` ghép sẵn `book_title` vào đầu mỗi chunk ([book_rag.py](file:///d:/TOS_Agent/app/book_rag.py#L262)), đồng thời `_extract_anchor_entities()` ([book_resolver.py](file:///d:/TOS_Agent/app/rag/book_resolver.py#L60-L75)) nhặt cả chữ viết hoa trong chính tên sách (`"Hoc"`, `"Hands-On"`, `"Preprocessing"`) vào `anchor_entities`. Trong khi đó [book_rag.py](file:///d:/TOS_Agent/app/book_rag.py#L1243-L1248) chỉ kiểm tra `if anchor_hits == 0:` theo logic **OR** và chưa bắt buộc khớp `code_method_tokens` (`L1213`).
3. **Xung đột từ khóa `"lập trình"` & lỗi biên Resolver (`"noi gi"`, `++`, khớp đơn từ `"python"`):**
   - [router.py](file:///d:/TOS_Agent/app/wake/router.py#L49) (`is_deep_tutor_intent`) và [router.py](file:///d:/TOS_Agent/app/wake/router.py#L123) (`is_study_plan_or_code`) bắt cứng `\blap trinh\b` ngay cả khi nằm trong cụm danh từ tên sách (*"Chương 1 sách Lập trình Rust nói gì?"*), đẩy truy vấn ra khỏi `book_qa_tool` nhanh `< 10 ms` sang Deep Tutor.
   - [book_resolver.py](file:///d:/TOS_Agent/app/rag/book_resolver.py#L153) khớp `noi ve` nhưng **thiếu `noi gi`**, làm câu *"Trong sách Lập trình C++ nói gì về con trỏ?"* rớt xuống `status="none"` (`locked_book_title=None`) rồi rơi vào *GT Hoc may Chương 14* (`L++` bị xóa dấu `+`).
   - Câu *"Sách Lập trình Python nâng cao có chương nào?"* bị **khóa nhầm (false-lock)** vào *Hands-On Data Preprocessing in Python* (`score = 18.0 >= 9.5`) chỉ nhờ 1 từ `"python"` (`idf = 1.8`) dù 3 từ `"lap"`, `"trinh"`, `"nang"`, `"cao"` trượt `100%`.
4. **`TeamOrchestrator` mới chạy mô phỏng/stub cho `DATA_ANALYST` & `SWE_DEV`:**
   - Trong [orchestrator.py](file:///d:/TOS_Agent/app/core/orchestrator.py#L163-L217), `DATA_ANALYST` bỏ qua `task.objective`, tự lấy file đầu bảng chữ cái `tabular_files[0]` và chạy hàm cứng chỉ đếm số dòng/tên cột; `SWE_DEV` luôn chạy `scan_project_tree`; `ORCHESTRATOR` là no-op; vòng lặp `execute_plan_background` (`L221-L251`) chỉ duyệt 1 lượt (dễ kẹt `depends_on` nghịch thứ tự) và không tự nối lại sau khi nhường `yield_if_high_priority`.
5. **`WikiSynthesizer` chưa rút trích nội dung hội thoại thực & nhánh `async`/LLM bỏ ngỏ:**
   - [wiki_synthesizer.py](file:///d:/TOS_Agent/app/memory/wiki_synthesizer.py#L52-L76) mới đọc danh sách metadata của `list_conversations()` (`title`, `conversation_id`), **chưa gọi `get_conversation_messages()`** nên các trang Wiki `topic-*` chưa mang tri thức thật từ nội dung trò chuyện; nhánh `use_llm=True` (`L86-103`) chưa bao giờ được [main.py](file:///d:/TOS_Agent/app/main.py#L121) kích hoạt; và `acquire_async()` trong [scheduler.py](file:///d:/TOS_Agent/app/core/scheduler.py#L125) hiện chưa có caller nào gọi trong `app/`.

### 2.2. Nợ kỹ thuật, Ngoại lệ & Độ lệch Đóng gói
- **Tệp đơn khối quá lớn & kết dính Regex nặng (`380+` lệnh `re.*` trong `app/`):**
  - [index.html](file:///d:/TOS_Agent/app/static/index.html) (`2,528` dòng), [book_rag.py](file:///d:/TOS_Agent/app/book_rag.py) (`1,451` dòng — riêng `query_books()` chiếm **`914` dòng**), [tutor_synthesis.py](file:///d:/TOS_Agent/app/wake/tutor_synthesis.py) (`1,191` dòng), [sleep_engine.py](file:///d:/TOS_Agent/app/sleep_engine.py) (`1,160` dòng — độ phủ mới **`41%`**), [extractors.py](file:///d:/TOS_Agent/app/wake/extractors.py) (`914` dòng, `87` regex), [main.py](file:///d:/TOS_Agent/app/main.py) (`904` dòng), [router.py](file:///d:/TOS_Agent/app/wake/router.py) (`842` dòng, `78` regex).
- **Ngoại lệ nuốt im lặng (`except Exception:` không log):** Tồn tại ở [tutor_synthesis.py](file:///d:/TOS_Agent/app/wake/tutor_synthesis.py#L139) (`L139, L155, L335, L537`), [book_hybrid.py](file:///d:/TOS_Agent/app/book_hybrid.py#L258) (`L258, L320`), [book_rag.py](file:///d:/TOS_Agent/app/book_rag.py#L529), và [sandbox.py](file:///d:/TOS_Agent/app/sleep/sandbox.py#L139) (`L139, L169`).
- **Tách đôi Sandbox:** `19` tool nhanh trong [wake_engine.py](file:///d:/TOS_Agent/app/wake_engine.py#L364) và [proactive.py](file:///d:/TOS_Agent/app/proactive.py#L36) vẫn chạy `exec()` in-process qua `ThreadPoolExecutor` (`sandbox.py:465`), trong khi chỉ `local_data_ops` chạy qua subprocess `python -I` có thể `kill` ở [isolated_runner.py](file:///d:/TOS_Agent/app/core/isolated_runner.py).
- **Độ lệch Cấu hình & Docker (`.env` vs Tài liệu vs Container):**
  - `.env` thực tế đang chạy **Dual-Specialist** (`MODEL_NAME=tos-v3`, `TUTOR_MODEL_NAME=qwen2.5:7b`, `TOS_AUTO_SLEEP_ENABLED=1`), trong khi [AGENTS.md](file:///d:/TOS_Agent/AGENTS.md) và [README.md](file:///d:/TOS_Agent/README.md) vẫn mô tả cấu hình **1 model duy nhất `tos-v3`**.
  - [docker-compose.yml](file:///d:/TOS_Agent/docker-compose.yml#L11-L16) vẫn đặt mặc định `MODEL_NAME=${MODEL_NAME:-tos-v2}`, `TOS_API_KEY=${TOS_API_KEY:-tos-secret-key-2026}`, `TOS_AUTO_SLEEP_ENABLED=0`.
  - [requirements.txt](file:///d:/TOS_Agent/requirements.txt) thiếu `ruff` (khiến tool `swe_dev.run_safe_diagnostic("ruff")` lỗi trong Docker) và thiếu `rapidocr-onnxruntime` (tắt OCR cho PDF scan trong Docker); [Dockerfile](file:///d:/TOS_Agent/Dockerfile) lại copy vào `/app/data` trống (do [.dockerignore](file:///d:/TOS_Agent/.dockerignore) loại `data/`) nên container mới khởi chạy không kèm `19` tool mặc định, đồng thời bind-mount `./data` + `./workspace` chạy dưới `USER tosuser` tiềm ẩn lỗi quyền ghi trên Linux và làm bẩn `git status` của `workspace/team.md`.

---

## 3. Phân tích Chuyên sâu Nguyên nhân `tos-v3` Quên Kiến thức Mở & Bài toán Chọn Mô hình

Qua kiểm toán [build_dual_mode_sft.py](file:///d:/TOS_Agent/scripts/build_dual_mode_sft.py), [tos_dual_mode_stats.json](file:///d:/TOS_Agent/data/datasets/tos_dual_mode_stats.json) và [eval_tos_v2_report.json](file:///d:/TOS_Agent/data/datasets/eval_tos_v2_report.json), nguyên nhân khiến `tos-v3` đạt `100%` JSON Tool nhưng bị "ngáo" ở câu hỏi mở (bịa `0 đồng`, lạc đề sang Laplace, lặp đề câu đố ốc sên kèm `(chương Học máy)`) nằm hoàn toàn ở **phân bố dữ liệu SFT**:

- **Cơ cấu `2,387` mẫu của `tos-v3` (`2,148` train / `239` val):**
  - `[MODE:JSON_TOOL]`: **`1,025` mẫu (`42.9%`)** (consolidated tool, param extraction, router verification, self-repair, PII safe).
  - `[MODE:TUTOR]`: **`832` mẫu (`34.9%`)** (book-grounded QA, comparison, study plan, **`192` mẫu `ooc_honest_refusal`**).
  - `[MODE:CHAT]`: **`530` mẫu (`22.2%`)** — nhưng **`100%` sinh từ template học tập/ML** (`ml_concepts` + `multi_themes`), thậm chí còn lọt chuỗi placeholder thô `[mẹo học kèm ví dụ]. (phần Tính chất đồng thời)` trong [eval_tos_v2_report.json](file:///d:/TOS_Agent/data/datasets/eval_tos_v2_report.json#L1680).
- **Khoảng trống `0%`:** Không có **bất kỳ mẫu nào** về suy luận logic tổng quát, toán đố mẹo, hội thoại đời thường không gắn giáo trình, chuẩn `<think>...</think>`, hay JSON schema của **5 Domain Skills Linger**. Do đó khi cập nhật trọng số LoRA (`lr=1.5e-4`, `3 epochs`), `tos-v3` bị *catastrophic forgetting* nhẹ trên các tác vụ ngoài 2 cuốn sách.

**So sánh hai chiến lược mô hình trên `8,188 MiB` VRAM:**

| Phương án | Hành vi VRAM & Độ trễ thực tế | Chất lượng đầu ra | Chi phí & Phán quyết |
|---|---|---|---|
| **Dual-Specialist hiện tại** (`MODEL_NAME=tos-v3` + `TUTOR_MODEL_NAME=qwen2.5:7b`) | Không thể nạp đồng thời (`4.36 GiB + ~4.7 GB > 8.0 GiB`). Tráo model tốn **`3.5–11.5 s`** khi đổi nhánh (đo thực tế trong `eval_tos_v2_report.json`), nhưng System-1 chạy `1–43 ms` không cần gọi LLM. | Giữ `12/12` JSON ở `tos-v3` và hết ngáo câu mở ở `qwen2.5:7b`. Tuy nhiên `qwen2.5:7b` chậm hơn `2.8x` ở Tutor (`9,786 ms` vs `3,443 ms`) và kém giữ tag trích dẫn (`0/3`). | `0` giờ train. **Khuyên dùng tạm ở Giai đoạn 1–2** (cần ghi rõ trong tài liệu). |
| **Nâng cấp `tos-v4` Data-Centric SFT** (Single-Model) | **1 model duy nhất (`~4.64 GiB` gồm embedding), 0 lượt tráo VRAM**, khôi phục quy tắc `AGENTS.md` §1 và tốc độ Tutor nhanh `2–3x`. | Giữ `12/12` JSON + `>= 90%` OOC + biết gọi 5 Linger skills, đồng thời nạp ~`45–50%` mẫu Replay suy luận mở & `<think>` đa dạng để trị dứt điểm quên tổng quát. | `~3–5` ngày làm dữ liệu + `~5–8` giờ train Kaggle T4 miễn phí. **Khuyên làm ở Giai đoạn 3 (có điều kiện).** |

---

## 4. Ma trận Đánh giá Tính Khả thi 8 Nhóm Tính năng Mới (F1–F8)

| Mã | Tính năng đề xuất | Phán quyết | Chi phí Tài nguyên (`8 GB VRAM / 15.75 GB RAM`) | Công sức & Rủi ro hồi quy | Tệp tác động chính |
|---|---|---|---|---|---|
| **F1** | **Agentic Skill Dispatch có giới hạn (`1–2` bước)** trong chat tự nhiên | **CÓ ĐIỀU KIỆN (GĐ 2)** | `0 MiB` VRAM thêm; `0 ms` lên System-1; `~3.5–8.0 s`/lượt kích hoạt skill | Trung bình (`2–3` ngày) / Rủi ro vừa (7B dễ sai JSON lồng nhau nếu chưa train `tos-v4`) | [wake_engine.py](file:///d:/TOS_Agent/app/wake_engine.py), [skill_router.py](file:///d:/TOS_Agent/app/core/skill_router.py), `app/wake/skill_dispatcher.py` *(mới)* |
| **F2** | **Vá dứt điểm lỗi biên RAG/Router/Watcher** (`.melt()`, `"lập trình"`, `"noi gi"`, `"python"` collision, `mon_hoc` + `UTC+7`) | **LÀM NGAY (GĐ 1 — P0)** | `0` VRAM, `0` RAM; phục hồi `< 10 ms` cho câu thiếu sách | Rất thấp (`0.5–1` ngày) / Rất thấp (chỉ siết điều kiện, bảo toàn `48/48` test) | [book_resolver.py](file:///d:/TOS_Agent/app/rag/book_resolver.py), [book_rag.py](file:///d:/TOS_Agent/app/book_rag.py), [router.py](file:///d:/TOS_Agent/app/wake/router.py), [proactive_watcher.py](file:///d:/TOS_Agent/app/proactive_watcher.py), [info_digest/handler.py](file:///d:/TOS_Agent/app/skills/info_digest/handler.py) |
| **F3** | **Đẩy thông báo chủ động thời gian thực (SSE Toast)** + nút phản hồi Dreaming 1 chạm | **NÊN LÀM (GĐ 2)** | `0` VRAM, `< 5 MB` RAM; `0 ms` lên fast-path | Thấp–Trung bình (`1.5–2` ngày) / Thấp (dùng `fetch` + `ReadableStream` giữ header `X-API-Key`) | [main.py](file:///d:/TOS_Agent/app/main.py), [proactive_watcher.py](file:///d:/TOS_Agent/app/proactive_watcher.py), [index.html](file:///d:/TOS_Agent/app/static/index.html), `app/core/event_bus.py` *(mới)* |
| **F4** | **Giao diện Upload CSV/XLSX & `DATA_ANALYST` phân tích theo mục tiêu** | **NÊN LÀM (GĐ 2)** | `0` VRAM cho upload/thống kê tất định; `1` call `P1` (`~1.5–3 s`) khi sinh code Python trong `python -I` | Thấp–Trung bình (`1.5–2` ngày) / Thấp (đã có `LocalDataOpsSkill` + `IsolatedRunner`) | [main.py](file:///d:/TOS_Agent/app/main.py), [orchestrator.py](file:///d:/TOS_Agent/app/core/orchestrator.py), [local_data_ops/handler.py](file:///d:/TOS_Agent/app/skills/local_data_ops/handler.py), [index.html](file:///d:/TOS_Agent/app/static/index.html) |
| **F5** | **Huấn luyện `tos-v4` SFT** (+ giữ Dual-Specialist làm mốc nền) | **CÓ ĐIỀU KIỆN (GĐ 3)** | `0` VRAM thêm; loại bỏ tráo VRAM `3.5–11.5 s`; `~5–8 h` Kaggle T4 (`0 USD`) | Trung bình–Cao (`3–5` ngày data + `1` ngày eval); giữ được Dual-Specialist nếu gate trượt | [build_dual_mode_sft.py](file:///d:/TOS_Agent/scripts/build_dual_mode_sft.py), [kaggle_train_tos.ipynb](file:///d:/TOS_Agent/kaggle_train_tos.ipynb), [eval_tos_v2.py](file:///d:/TOS_Agent/scripts/eval_tos_v2.py) |
| **F6** | **Mở rộng 10–50 giáo trình + Multi-Glossary + CPU ONNX Reranker** | **NÊN LÀM ĐẾN 25 SÁCH (GĐ 2)** / **RERANKER CÓ ĐIỀU KIỆN (GĐ 3)** | `10` sách: `~250 MB` RAM; `50` sách: `~1.0–1.5 GB` RAM; ONNX INT8 chạy CPU tốn `0 MiB` VRAM (`40–150 ms`/truy vấn) | Trung bình (`2–4` ngày) / Trung bình (phải thêm `yield_if_high_priority` & vector slicing) | [book_hybrid.py](file:///d:/TOS_Agent/app/book_hybrid.py), [glossary.py](file:///d:/TOS_Agent/app/rag/glossary.py), [book_resolver.py](file:///d:/TOS_Agent/app/rag/book_resolver.py), `app/rag/reranker.py` *(tùy chọn)* |
| **F7** | **Tái cấu trúc UI/Backend + Playwright E2E + Docker/CI chuẩn** | **NÊN LÀM (GĐ 1 & GĐ 2)** | `0` VRAM, `0` chi phí runtime (`playwright==1.63.0` đã cài sẵn trong `.venv`) | Trung bình (`2–3` ngày) / Rất thấp (tách UI trước F3/F4; giữ facade tương thích ngược) | [index.html](file:///d:/TOS_Agent/app/static/index.html), [book_rag.py](file:///d:/TOS_Agent/app/book_rag.py), [sleep_engine.py](file:///d:/TOS_Agent/app/sleep_engine.py), [Dockerfile](file:///d:/TOS_Agent/Dockerfile), [docker-compose.yml](file:///d:/TOS_Agent/docker-compose.yml) |
| **F8** | **MoE 100B+ NVMe Offload / Multi-LLM Song song / Kết nối Email–OS / MicroVM / Reranker GPU / Model 14B+** | **NO-GO (KHÔNG KHẢ THI)** | Vượt trần `8,188 MiB` VRAM & `15.75 GB` RAM hoặc vi phạm bảo mật 100% offline & Win11 KVM | Hủy hoại tốc độ `< 10 ms`, sụt token/s xuống `< 1–2 tok/s`, phơi nhiễm OAuth & IPI | *Không triển khai trong kiến trúc `TOS_Agent`* |

### Chi tiết Kỹ thuật Các Điểm Chốt Quan trọng (F1–F8)
- **Vì sao F1 chỉ nên gắn sau `route_query_two_stage() is None`:** Đặt dispatcher ở cuối nhánh routing giúp **0% ảnh hưởng** tới `19` công cụ System-1 (`5.09 ms` P50). Chỉ khi `SkillRouter.route()` đạt ngưỡng điểm (`>= 2.0`) và trả về `1–2` skill thì mới yêu cầu LLM phát 1 JSON `ToolCallRequest`, kiểm tra bằng Pydantic, cho phép tối đa `1` lần tự sửa từ `RedactedFailure` và bắt buộc dừng tạo `ApprovalTicket` nếu tool có `requires_approval = True` (`swe_dev.propose_code_patch`).
- **Vì sao F3 chọn SSE `fetch + ReadableStream` thay vì WebSocket / `EventSource` thuần:** API của TOS bảo vệ bằng header `X-API-Key`. Cả `EventSource` lẫn `WebSocket` gốc của trình duyệt đều không cho gắn header tùy biến an toàn (tránh lộ key qua query URL), trong khi mẫu `fetch()` + `ReadableStream` đã chạy ổn định sẵn ở `/api/v1/ask/stream`. Cần xây dựng thêm `app/core/event_bus.py` nhỏ gọn để thread nền `_auto_sleep_worker` phát sự kiện tới client async đang nghe `/api/v1/notifications/stream`.
- **Vì sao F5 nên ưu tiên `tos-v4` SFT trước, trì hoãn DPO:** Bộ dữ liệu `tos-v4` dự kiến `~3,800–4,500` mẫu (`28%` JSON + 5 Linger skills, `24%` Tutor/OOC `>= 220` mẫu + `<think>`, và `48%` Replay suy luận tổng quát / toán đố / hội thoại tự nhiên không dùng template lặp) với `lr = 7e-5`, `max_seq_length = 1536`, `1–1.5 epoch` trên T4 sẽ xử lý đúng gốc rễ quên kiến thức mà không gặp rủi ro tràn VRAM 16 GB của DPO.
- **Vì sao F6 dùng được Cross-Encoder không tốn VRAM:** Trong `.venv` **chưa cài** `sentence-transformers` (chạy PyTorch Reranker trên GPU sẽ đụng `tos-v3` trong `8,188 MiB` VRAM $\rightarrow$ **NO-GO**), nhưng **đã cài sẵn `onnxruntime==1.30.0`**. Nếu mở rộng lên $\ge 10$ sách, chỉ cần bật ONNX INT8 quantized cross-encoder chạy hoàn toàn trên CPU `i9-13900HX` cho Top 15–20 ứng viên sau RRF (`0 MiB` VRAM, ước tính `40–150 ms`), kích hoạt sau cờ `TOS_RERANKER_ENABLED=1`.
- **Vì sao F8 (`MoE 100B+ / PolyStrata`, Multi-LLM song song, OS/Email/GitHub live, MicroVM/call) là `NO-GO`:**
  1. *MoE 100B+ NVMe offload:* Bản nén 4-bit chiếm `~50–60 GB`; sau khi Windows 11 + FastAPI + trình duyệt chiếm `~6–8 GB` trên máy `15.75 GB RAM`, phần RAM còn lại không đủ giữ hot experts $\rightarrow$ đọc NVMe liên tục khiến tốc độ rớt xuống `< 0.5–2 tok/s` và mòn TBW SSD.
  2. *Multi-LLM song song:* Một model `4.36 GiB` + KV cache `4096` + `nomic-embed-text` + DWM Windows đã dùng `~5.8–6.8 GiB / 8,188 MiB`. Chạy 2 model 7B song song tràn VRAM ngay lập tức, phá quy tắc `OllamaPriorityScheduler`.
  3. *Connectors Email/GitHub/OS:* Phá vỡ cam kết offline `0.0%` PII leak (`Exp 5 = 20/20`) và mở bề mặt tấn công Indirect Prompt Injection từ email/PR vào model 7B.
  4. *MicroVM mỗi lệnh:* Firecracker yêu cầu Linux KVM; khởi tạo container/VM `200–2,000+ ms` sẽ phá nát lợi thế `5.09 ms` System-1 trên Windows 11.

---

## 5. Toán học Mở rộng Tài nguyên trên Laptop `8,188 MiB VRAM / 15.75 GB RAM`

| Quy mô kho sách | Số chunks ước tính | SQLite `books_index.db` | Cache `.npz` (`float32` / `float16`) | Tổng RAM nạp Hybrid Search | Yêu cầu tối ưu bắt buộc |
|---|---:|---:|---:|---:|---|
| **2 sách (Đo thực tế)** | **`2,699`** | **`26.87 MB`** | **`24.17 MB`** (`emb_mat` `8.29 MB`) | `~60–80 MB` | Đã ổn định (`139.0 ms` mean) |
| **10 sách (Ước tính tuyến tính)** | `~13,500` | `~135 MB` | `~120 MB` (`emb_mat` `~41.5 MB`) | `~220–280 MB` | Thêm `yield_if_high_priority` khi sync embedding |
| **50 sách (Ước tính tuyến tính)** | `~67,500` | `~675 MB` | `~600 MB` (`float16` giảm còn `~103 MB` emb) | `~1.0–1.5 GB` | Chuyển `emb_mat` sang `float16`, index slice theo `file_name` thay vòng lặp O(N), siết precision ở [book_resolver.py](file:///d:/TOS_Agent/app/rag/book_resolver.py) |

*Phân bổ VRAM hoạt động trên `8,188 MiB`:* Model `tos-brain-v3.gguf` (`4.36 GiB`) + `nomic-embed-text` (`274 MB`) + KV Cache (`num_ctx=4096`) + Windows DWM/CUDA overhead $\approx$ **`5.8–6.8 GiB`**, chừa khoảng đệm an toàn `~1.3–2.3 GiB` miễn không nạp song song `qwen2.5:7b` cùng lúc trong VRAM.

---

## 6. Lộ trình Triển khai 3 Giai đoạn & Cổng Nghiệm thu Bắt buộc

```mermaid
flowchart LR
    P1["Giai đoạn 1 (~1 tuần): GO NGAY\nF2 Vá lỗi biên RAG/Router/Watcher\nF7-A Tách index.html + Đồng bộ Docker/CI\nMinh bạch cấu hình Single vs Dual"]
    P2["Giai đoạn 2 (~2-3 tuần): GO\nF4 Upload CSV/XLSX + DATA_ANALYST\nF3 SSE Toast + 1-click Dreaming\nF1 Skill Dispatch 1-2 bước (có điều kiện)\nF6-A 10-25 sách + Multi-Glossary\nF7-B Tách book_rag/sleep_engine + Playwright"]
    P3["Giai đoạn 3 (~3-4 tuần): CÓ ĐIỀU KIỆN\nMở rộng Eval N >= 50 + Axis 4/5\nF5 Train tos-v4 Data-Centric SFT\nF6-B CPU ONNX INT8 Reranker (>=10 sách)"]
    NG["NO-GO VĨNH VIỄN (Trên 8 GB VRAM / Offline)\nMoE 100B+ NVMe | Multi-LLM song song\nConnectors Cloud OAuth | MicroVM/call"]

    P1 -->|"Gate 1: Ruff 0, 54+ pytest 100%, System-1 < 10ms"| P2
    P2 -->|"Gate 2: Playwright E2E pass, App Cov >= 85%"| P3
    P1 -.-> NG
```

### Cổng Nghiệm thu Định lượng Từng Giai đoạn
- **Giai đoạn 1 (~1 tuần — Ưu tiên làm ngay):**
  - *Hạng mục:* **F2** (fix `.melt()`, `"lập trình"`, `"noi gi"`, `"python"` collision, `mon_hoc` + `UTC+7` ở Watcher/Digest, `get_conversation_messages` trong `WikiSynthesizer`), **F7-A** (tách `app/static/index.html` thành `/static/css/` + `/static/js/` thuần offline không Node.js, đồng bộ `Dockerfile`/`docker-compose.yml` + bỏ fallback key yếu, thêm GitHub CI), ghi rõ cơ chế Dual-Specialist vs Single-Model trong `.env.example`/`README.md`.
  - *Gate 1:* `ruff check .` = `0` lỗi; `pytest -v` pass `100%` (`>= 54` tests gồm các ca hồi quy F2 + Watcher); Exp 1–5 không suy giảm (`System-1 P50 < 10 ms`).
- **Giai đoạn 2 (~2–3 tuần — Đóng vòng đời sản phẩm):**
  - *Hạng mục:* **F4** (`/api/v1/data/upload`, `files`, UI upload CSV/XLSX, `DATA_ANALYST` sinh phân tích theo mục tiêu qua `tos-v3` + fallback thống kê), **F3** (SSE `/api/v1/notifications/stream` + Toast 1-click reaction $\rightarrow$ Dreaming), **F1** (`app/wake/skill_dispatcher.py` post-System-1 tối đa 2 bước, Pydantic + `ApprovalQueue` cứng), **F6-A** (`data/glossaries/*.json`, vector slicing, `yield_if_high_priority` ở `sync_chunk_embeddings`), **F7-B** (tách `book_rag.py`/`sleep_engine.py` sau facade cũ + Playwright E2E chạy qua `playwright==1.63.0`).
  - *Gate 2:* Playwright E2E pass trên Chromium headless; `sleep_engine.py` coverage tăng từ `41%` lên `>= 70%`; tổng coverage `app/` đạt `>= 85%`; System-1 fast-path giữ nguyên `< 10 ms` P50.
- **Giai đoạn 3 (~3–4 tuần — Nâng tầm NCKH & Single-Model `tos-v4`):**
  - *Hạng mục:* Mở rộng bộ eval lên **`N >= 50`** cho Exp 2/3/4/OOC + thêm **Axis 4 (Suy luận tổng quát & Toán đố VN, `N >= 30`)** + **Axis 5 (5 Linger Skills JSON, `N >= 20`)**; thực hiện **F5 (`tos-v4` SFT)** và **F6-B (CPU ONNX INT8 Reranker nếu $\ge 10$ sách)**.
  - *Gate 3 (bắt buộc đạt đủ trước khi gộp về 1 model `tos-v4`):* JSON Tool `12/12` (`100%`), Linger 5-Skill JSON `>= 90%`, OOC độc lập `>= 90%`, Suy luận tổng quát Axis 4 đạt `>= 85%` so với `qwen2.5:7b` gốc với **`0%` rò placeholder**, đỉnh VRAM khi chạy kèm embedding `<= 7,500 MiB`.

---

## 7. Sổ Đăng ký Rủi ro & Biện pháp Giảm thiểu (Risk Register)

| Rủi ro | Mức độ | Khả năng | Biện pháp giảm thiểu trực tiếp trong code |
|---|---|---|---|
| **Mất cân bằng SFT mới (`tos-v4`) làm tụt độ chính xác JSON hoặc vẫn quên tổng quát** | Cao | Trung bình | Giữ `~48%` tỷ trọng Replay suy luận/chat không template; giữ Dual-Specialist (`tos-v3` + `qwen2.5:7b`) làm nhánh an toàn nếu trượt Gate 3 |
| **Tràn 8 GB VRAM hoặc lag khi người dùng reindex nhiều sách lúc đang chat** | Cao | Cao khi $\ge 10$ sách | Bổ sung `yield_if_high_priority(PRIORITY_SUBAGENT)` giữa mỗi batch trong `sync_chunk_embeddings()` ([book_hybrid.py](file:///d:/TOS_Agent/app/book_hybrid.py#L363-L381)) |
| **Tool 1-Step in-process treo thread khi chạy code phức tạp** | Trung bình | Thấp | Dần chuyển các tool mới/nặng sang `IsolatedRunner` (`python -I` killable) thay `ThreadPoolExecutor` ở [sandbox.py](file:///d:/TOS_Agent/app/sleep/sandbox.py#L471) |
| **Rò `X-API-Key` qua URL hoặc lỗi quyền ghi Docker trên Linux** | Trung bình | Trung bình | Giữ auth qua header ở `fetch` SSE (F3), gỡ fallback key mặc định trong [docker-compose.yml](file:///d:/TOS_Agent/docker-compose.yml#L11), bỏ mount đè file git `workspace/team.md` |
| **Kích thước mẫu Eval nhỏ gây phản biện hội đồng NCKH** | Trung bình | Cao | Mở rộng bộ benchmark từ `N=12` lên `N >= 50` ở Giai đoạn 3 và công bố minh bạch khoảng tin cậy Wilson 95% |

---

## 8. Kết luận & Hai Lựa chọn Hành động Ngay

Hệ thống **`TOS_Agent v3.2 + Linger`** hiện đã vượt ngưỡng demo ổn định (`48/48` pytest, `0` lỗi Ruff, System-1 `1–43 ms`, Strict PDF Lock, bảo mật `20/20`, GPU Priority Scheduler, `linger_memory.db` có dữ liệu thật và [Bao_cao_De_tai_TOS_v2.docx](file:///d:/TOS_Agent/docs/Bao_cao_De_tai_TOS_v2.docx) đã đồng bộ). Từ đây bạn có 2 hướng hành động rõ ràng:

- **Lựa chọn A — Chốt an toàn để Bảo vệ NCKH (Chỉ làm F2 + vá Watcher/Digest trong ~1 ngày):** Vá ngay `.melt()`, `"lập trình"`/`"noi gi"`/`"python"` collision, sửa `mon_hoc`/`UTC+7` trong `AnotherMeWatcher` & `info_digest`, đồng bộ 1 câu trong `.env.example`/`README.md` về Dual-Specialist hiện hành rồi **đóng băng code** cho buổi trình bày.
- **Lựa chọn B — Phát triển tiếp thành Sản phẩm Cá nhân Hoàn chỉnh (Đi hết Giai đoạn 1 $\rightarrow$ Giai đoạn 2 $\rightarrow$ Giai đoạn 3):** Khởi động từ **Giai đoạn 1 (F2 + F7-A)**, sau đó đóng vòng **Upload CSV/XLSX (F4)**, **Push Toast Dreaming (F3)**, **Skill Dispatch 1–2 bước (F1)** và cuối cùng **huấn luyện `tos-v4` (F5)** để quay lại 1 model đơn thực thụ trên 8 GB VRAM.
