# Đánh giá Thực chất Hệ thống TOS v3.0: Hiệu năng Theo Từng Lĩnh vực, Độ Hoàn hảo & Tính Khả thi Nâng cấp

> **Nguyên tắc kiểm chứng (Zero Fabrication):** Mọi số liệu trong tài liệu này được trích xuất trực tiếp từ các nguồn kiểm định thực tế của dự án `D:\TOS_Agent` tính tới ngày `23/11/2026`:
> - [academic_benchmark_v2.json](file:///d:/TOS_Agent/data/datasets/academic_benchmark_v2.json)
> - [eval_tos_v2_report.json](file:///d:/TOS_Agent/data/datasets/eval_tos_v2_report.json)
> - [tos_dual_mode_train.jsonl](file:///d:/TOS_Agent/data/datasets/tos_dual_mode_train.jsonl) (`1,724` mẫu) & [tos_dual_mode_val.jsonl](file:///d:/TOS_Agent/data/datasets/tos_dual_mode_val.jsonl) (`191` mẫu)
> - [books_index.db](file:///d:/TOS_Agent/data/books_index.db), [schedule.json](file:///d:/TOS_Agent/data/schedule.json), `data/tool_registry/` (`19` tệp `.json`), [test_system.py](file:///d:/TOS_Agent/tests/test_system.py) (`22/22 PASSED`)
> - Kết quả đo bổ sung trên Ollama sống (`nomic-embed-text`, `tos-v2`, `tos:latest`, `qwen2.5:7b`) ngày `23/11/2026`.

---

## 1. Đánh giá Chi tiết TOS theo Từng Lĩnh vực Đã Được Dạy

### 1.1. Bảng Tổng hợp Theo Lĩnh vực

| Lĩnh vực đã dạy | Phạm vi dữ liệu & Công cụ thực tế | Kết quả đo thực tế | Điểm yếu / Lỗ hổng thực tế |
| :--- | :--- | :--- | :--- |
| **1. Tính toán, Tài chính, Thuế, Tiện ích & Xử lý Văn bản VN** | **16 tool Symbolic** kiểm định AST (`security_verified=True`) trong `data/tool_registry/` (3 test/tool, trừ 2 tool lịch có 4 test) | Exp 1 ($N=12$): **`12/12` (`100.0%`**, Wilson CI `[75.75%, 100.0%]`), Mean = **`5.43 ms`** (nhanh **`2,806.8x`** so với `qwen2.5:7b` `8/12` @ `15,238.03 ms` và **`2,077.2x`** so với ReAct `6/12` @ `11,277.15 ms`). `eval_tos.py --mode offline`: **`19/19` (`100.0%`)**. | Trích xuất tham số dựa trên regex viết tay trong [extractors.py](file:///d:/TOS_Agent/app/wake/extractors.py) (`905` dòng). Biểu giá EVN 6 bậc, nước sinh hoạt và thuế TNCN 7 bậc nằm cứng trong mã nguồn tool, cần sửa tay khi quy định nhà nước thay đổi. |
| **2. Thời khóa biểu, Lịch Âm–Dương & Điểm tin Chủ động** | `class_schedule_tool` (4 tests), `vn_calendar_tool` (4 tests), [proactive.py](file:///d:/TOS_Agent/app/proactive.py); dữ liệu **60 buổi học / 7 môn** từ `27/07/2026` đến `17/01/2027` trong [schedule.json](file:///d:/TOS_Agent/data/schedule.json) | Vượt toàn bộ unit test (`22/22` pytest). Router Exp 2 ($N=37$): **`36/37` (`97.30%`**, Wilson CI `[86.18%, 99.52%]`), **Macro-F1 = `98.13%`**, **`19/19`** khớp chuẩn, **`6/6`** OOD, **`6/6`** Guardrail chặn câu hỏi sâu rơi nhầm TKB. | Nhóm **khẩu ngữ viết tắt (`colloquial`) chỉ đạt `5/6` (`83.33%`)**. Dữ liệu lịch là tệp JSON tĩnh (chưa đồng bộ tự động Google Calendar/API trường); Telegram bot token chưa cấu hình. |
| **3. Tra cứu Giáo trình Song ngữ Anh–Việt (Hybrid Book RAG)** | `book_qa_tool` + [book_rag.py](file:///d:/TOS_Agent/app/book_rag.py) & [book_hybrid.py](file:///d:/TOS_Agent/app/book_hybrid.py); **2 PDF thật** (`2,699` chunks, `2,699` vector `nomic-embed-text` 768-d, cache đĩa `28,034.6 KB`) | Exp 3 (CSR+RRF, $N=12$): **`8/8` (`100%`)** Recall@4, **MRR `1.0`**, **GCP `100%`**, **`4/4` (`100%`)** từ chối OOC, Mean = **`66.46 ms`**. Đo sống `nomic-embed-text` + P90 + IPv4 `127.0.0.1`: **`9/9`** trong kho, **`5/5` (`100%`)** từ chối OOC, ấm **`287.18 ms`** / nguội **`379.07 ms`**. | Mới kiểm chứng trên **2 cuốn sách** và cỡ mẫu nhỏ (cận dưới Wilson CI chỉ `51.01%` cho OOC và `67.56%` cho Recall@4 ở Exp 3). Từ điển `VI_EN_GLOSSARY` viết tay thiên về ML & Data Preprocessing. |
| **4a. `tos-v2` — Gọi Tool Hợp nhất & Chuyển chế độ** | QLoRA v2 Kaggle T4 (`1,724` train / `191` val, `train_loss = 0.3523`, `14,757.21 s`); `consolidated_tool_sft` (`495` train / `52` val), `router_verification` (`123` train / `16` val) | Exp 4 raw: **`12/12` (`100.0%`, `2,143.5 ms`)**; `[MODE:JSON_TOOL]` Exp 4: **`11/12` (`91.67%`, `1,737.1 ms`)**. Held-out val: **`7/7` (`100%`)** `consolidated_tool_sft`, **`1/1` (`100%`)** `router_verification_sft`. Chuyển chế độ 3 pha (`JSON` / `TUTOR` / `CHAT`): **`3/3` (`100%`)** (sửa dứt lỗi mode-collapse `1/3` của `tos:latest`). | Nhánh **`param_extraction_sft` (`83` train / `12` val) thất bại `0/2`** trên tập val (và rớt 1/12 ở Exp 4 ID 11): do lệch tỷ lệ `495:83`, `tos-v2` bọc JSON phẳng vào vỏ `{"mode": "consolidated_tool", ...}` và ở ID 11 gõ lệch tên tool thành `tinh_lai_sinh_tiet_kiem`. |
| **4b. `tos-v2` — Gia sư Bám sách & Từ chối Ngoài kho (OOC)** | Nhánh Tutor (`552` train / `61` val): `book_grounded_qa` (`409`), `comparison_synthesis` (`112`), `study_plan_synthesis` (`24`), `ooc_honest_refusal` (**`7`** train / `3` val) | Trên 8 mẫu held-out `[MODE:TUTOR]` (`4,216.0 ms`): giữ trích dẫn `[Tên sách - Mục - Trang]` **`5/5` (`100%`)**, **`8/8`** không rò JSON, **`8/8`** không rò chữ Hán (vượt `qwen2.5:7b` Base: `0/5` trích dẫn, `1/8` rò CJK). | **Từ chối OOC độc lập: `0/3` (`0.0%`)** — bịa đoạn văn và nguồn giả (ví dụ `[Tiếng Anh lớp 5 - Chương 6: Harry Potter - Trang 20-23]`, `[Tiếng Anh - Chapter 1: Engine Basics - Page 56]`) do tỷ lệ mẫu OOC chỉ chiếm **`7/552 = 1.27%`**. Được khóa trong thực tế nhờ chốt chặn `has_evidence >= 0.36` (`5/5`) và giữ `TUTOR_MODEL_NAME=qwen2.5:7b`. |
| **4c. `tos-v2` — Trò chuyện Tiếng Việt Đa lượt (`[MODE:CHAT]`)** | `multi_turn_vn_chat` (`315` train / `35` val) + `single_turn_vn_chat` (`63` train / `7` val) | Kiểm tra kỹ thuật ($N=8$): **`8/8`** `no_json_bleed`, **`8/8`** `no_cjk_leak`, **`8/8`** `vi_natural_ok`, tốc độ Mean = **`1,754.8 ms`** (nhanh **`2.0x`** Base `3,565.7 ms`). | **Overfitting khuôn mẫu (Template Collapse):** Cả `8/8` phản hồi trên tập val đều lặp gần như nguyên xi một khung câu: *"Kế hoạch ... rất hợp lý đó! Làm gọn từng bước như vậy dễ giữ nhịp tập trung lắm. Cần mình mở giáo trình hỗ trợ thì cứ gọi nhé."* |
| **5. Bảo mật 3 lớp, Hộp cát AST, Pha Ngủ & Bộ nhớ Dài hạn** | AST whitelist `9` module, `_LoopGuardTransformer` (`100,000` ops), `run_property_boundary_tests`, VN PII regex, `X-API-Key`, SQLite `session_memory.db` | Exp 5 ($N=20$): **`20/20` (`100.0%`**, CI `[83.89%, 100.0%]`), `0.0%` rò rỉ PII (`6/6` AST injection, `2/2` DoS/Output bomb, `4/4` Path Traversal, `4/4` PII VN, `4/4` API Auth & Anti-IPI). `pytest`: **`22/22 PASSED`**. | Nhánh SFT `self_repair_sft` (`3` + `27` mẫu) và `pii_safe_sft` (`4` mẫu) có cỡ mẫu train rất nhỏ và **chưa có phép đo tách riêng cho `tos-v2`**. Thực tế sử dụng mới có `4` hội thoại / `2` LTM (chưa kiểm chứng vận hành dài ngày). |

### 1.2. Chi tiết Dữ liệu Đã Dạy Theo Nhóm Domain

1. **16 Công cụ Toán học, Tài chính & Văn bản (`data/tool_registry/`):**
   - `vat_discount` (`tinh_thue_vat_va_chiet_khau`), `savings_simple` (`tinh_lai_suat_tiet_kiem`), `bmi_health` (`tinh_chi_so_bmi`), `evn_electricity` (`tinh_tien_dien_sinh_hoat`), `currency_fx` (`quy_doi_ngoai_te`), `list_stats` (`thong_ke_day_so`), `pit_tax_vn` (`tinh_thue_thu_nhap_ca_nhan`), `compound_interest` (`tinh_lai_kep_dau_tu`), `emi_loan` (`tinh_khoan_vay_tra_gop`), `date_diff` (`tinh_khoang_cach_ngay`), `temp_conv` (`chuyen_doi_nhiet_do`), `water_bill` (`tinh_tien_nuoc_sinh_hoat`), cộng thêm `tinh_cuoc_van_chuyen`, `dem_tu_va_ky_tu`, `chuan_hoa_slug_url`, `trich_xuat_email_va_url`.
2. **7 Môn học trong Thời khóa biểu (`60` buổi học, [schedule.json](file:///d:/TOS_Agent/data/schedule.json)):**
   - *Thu thập và tiền xử lý dữ liệu* (`11` buổi), *Học máy* (`10` buổi), *Triển khai và quản trị hệ thống phần mềm* (`9` buổi), *Ứng dụng trí tuệ nhân tạo* (`9` buổi), *Lập trình cho khoa học dữ liệu* (`9` buổi), *Chủ nghĩa xã hội khoa học* (`6` buổi), *Lịch sử Đảng Cộng sản Việt Nam* (`6` buổi).
3. **2 Giáo trình trong Kho tri thức ([books_index.db](file:///d:/TOS_Agent/data/books_index.db)):**
   - `GT Hoc may.pdf`: `778` chunks (`765` `vi` + `13` `en`), `269` mục/trang chỉ mục.
   - `Hands-On Data Preprocessing in Python_ Learn how to effectively prepare data for successful data analytics-Packt Publishing (2022).pdf`: `1,921` chunks (`en`), `274` mục phân biệt (`576` trang mục lục).
   - Tổng: **`2,699` chunks** và **`2,699` vector `nomic-embed-text` 768 chiều**.

---

## 2. Kiểm tra Độ Hoàn hảo Thực tế (Đánh giá Trung thực)

**Kết luận tổng quát:** Hệ thống TOS **chưa ở mức hoàn hảo**, nhưng đã đạt ngưỡng **Sản phẩm khả dụng tối thiểu chạy cục bộ ổn định (Production-Ready Personal MVP)** với sự phân hóa rất rõ giữa hai nửa kiến trúc:

1. **Nửa Biểu tượng & Kỹ thuật Hệ thống (Symbolic / Engineering Layer) — Hoàn thiện cao (~90–95%):**
   - Tốc độ thực thi System-1 (`5.43 ms`), độ chính xác số học tuyệt đối (`12/12`), phòng thủ bảo mật & hộp cát AST (`20/20`), Hybrid RAG + `nomic-embed-text` + P90 calibration (`9/9` trong kho, `5/5` OOC), SSE streaming, đọc PDF HTTP Range 206 và `22/22` test tự động đều chạy ổn định trên cấu hình cổng `8000` với `127.0.0.1`.
2. **Nửa Mô hình Tinh chỉnh (`tos-v2`) & Quy mô Dữ liệu — Chưa hoàn hảo (~55–65%):**
   - **3 lỗi thực chất của `tos-v2`:**
     1. *Ảo giác trích dẫn OOC độc lập (`0/3`)* do mất cân bằng dữ liệu (`7/552 = 1.27%` `ooc_honest_refusal`).
     2. *Lặp khuôn mẫu hội thoại (`8/8` câu val dùng chung 1 mẫu câu)* do dữ liệu `multi_turn_vn_chat` sinh theo kịch bản ít biến thể.
     3. *Lệch schema `param_extraction_sft` (`0/2` trên val)* do bị lấn át bởi `495` mẫu `consolidated_tool_sft`.
   - **Nợ kỹ thuật mô-đun lớn:** Bốn tệp vẫn vượt ngưỡng bảo trì gọn gồm [test_system.py](file:///d:/TOS_Agent/tests/test_system.py) (`1,980` dòng), [book_rag.py](file:///d:/TOS_Agent/app/book_rag.py) (`1,936` dòng), [index.html](file:///d:/TOS_Agent/app/static/index.html) (`1,836` dòng) và [sleep_engine.py](file:///d:/TOS_Agent/app/sleep_engine.py) (`1,561` dòng).
   - **Giới hạn quy mô đo lường:** Exp 1, 3, 4 mới đánh giá trên $N = 12$, Router trên $N = 37$, và `tos-v2` held-out trên $N = 26$ (`10` JSON + `8` Tutor + `8` Chat).

---

## 3. Phân tích Tính Khả thi Nâng cấp (Trên Phần cứng & Kiến trúc Hiện tại)

Trên nền phần cứng thực đo (**CPU Intel Core i9-13900HX, RAM `15.75 GB`, GPU `NVIDIA RTX 4060 Laptop 8,188 MiB VRAM`, Kaggle Tesla T4 miễn phí `30 giờ/tuần`**), **khả năng nâng cấp chất lượng rất cao**, miễn không vượt trần VRAM 8 GB:

| Hạng mục nâng cấp | Mức khả thi | Chi phí & Thời gian ước tính | Cơ sở kỹ thuật & Điều kiện cần |
| :--- | :---: | :--- | :--- |
| **1. Xây dựng & huấn luyện `tos-v3` vá trọn 3 lỗi của `tos-v2`** | **Rất cao** | **0 USD** (~4–5 giờ trên Kaggle T4 với `kaggle_train_tos.ipynb` v4 đã kiểm chứng không OOM) | Cả 3 lỗi của `tos-v2` đều là **lỗi phân bố dữ liệu (data-centric)**. Chỉ cần nâng `ooc_honest_refusal` từ `7` lên `>= 150` mẫu (`>= 18%` nhánh Tutor), viết lại bộ sinh hội thoại chat đa dạng ngữ cảnh (đo thêm chỉ số Distinct-2), và cân bằng hoặc hợp nhất `param_extraction_sft`. |
| **2. Mở rộng kho sách lên 10–40 giáo trình nhiều ngành** | **Cao** | **0 USD** (+`250–800 MB` RAM/đĩa) | Hiện `2,699` chunks mới tốn `21.43 MB` SQLite và `28.03 MB` `.hybrid_cache.pkl`. Với `15.75 GB RAM`, máy đủ tải `30,000–50,000` chunks. Cần tách `VI_EN_GLOSSARY` khỏi code Python sang cấu hình JSON theo môn và tăng bộ test RAG lên `>= 50–100` câu. |
| **3. Tái cấu trúc chia nhỏ 4 tệp mã nguồn lớn & bổ sung test khẩu ngữ** | **Rất cao** | Rủi ro hồi quy thấp | Đã có sẵn lưới bảo vệ `22/22` pytest + `eval_tos.py`. Có thể tách [book_rag.py](file:///d:/TOS_Agent/app/book_rag.py) (`indexer` / `reranker` / `formatter`) và [sleep_engine.py](file:///d:/TOS_Agent/app/sleep_engine.py) (`sandbox` / `synthesizer` / `boundary`) giống mô hình đã tách [app/wake/](file:///d:/TOS_Agent/app/wake/config.py). |
| **4. Đồng bộ lịch học động & tách biểu giá EVN/thuế ra file cấu hình** | **Trung bình – Cao** | Nhẹ về tài nguyên | Có thể thêm bộ nhập `.ics` (Google Calendar) cho lịch học và file JSON cấu hình bậc giá điện/nước/thuế TNCN thay vì hardcode trong mã nguồn tool. |
| **5. Chuyển mô hình local sang 14B–32B hoặc bỏ regex để dùng LLM chạy System-1** | **Thấp (Không khả thi / Không khuyến nghị)** | Bị chặn bởi trần phần cứng | `RTX 4060` chỉ có `8,188 MiB VRAM`: model 14B Q4 (~9 GB) sẽ tràn sang RAM gây tụt tốc độ mạnh; còn thay regex bằng LLM sẽ phá vỡ độ trễ `5.43 ms` (lên `> 1,500 ms`). Cấu hình **Qwen2.5-7B Q4_K_M + `nomic-embed-text` + System-1 Python** là điểm tối ưu vật lý hiện tại. |

### Lộ trình Nâng cấp Đề xuất Theo Thứ tự Ưu tiên
1. **Bước 1 (Tác động lớn nhất — `tos-v3`):** Nâng cấp [build_dual_mode_sft.py](file:///d:/TOS_Agent/scripts/build_dual_mode_sft.py) để xử lý triệt để: `ooc_honest_refusal >= 150` mẫu, làm giàu đa dạng hội thoại `[MODE:CHAT]` (loại bỏ template lặp) và cân bằng `param_extraction_sft`; sau đó chạy train 1 lượt trên Kaggle T4 v4 (`train_loss`, eval OOC & Distinct-2).
2. **Bước 2 (Tăng độ tin cậy đo lường):** Mở rộng bộ đánh giá lên `>= 50` câu hỏi (bổ sung thêm câu khẩu ngữ tiếng Việt viết tắt và bẫy OOC khó) để thu hẹp khoảng tin cậy Wilson 95% và kiểm chứng trực tiếp các nhánh `self_repair` / `pii_safe` trên `tos-v3`.
3. **Bước 3 (Giảm nợ kỹ thuật):** Chia nhỏ [book_rag.py](file:///d:/TOS_Agent/app/book_rag.py) và [sleep_engine.py](file:///d:/TOS_Agent/app/sleep_engine.py), tách `VI_EN_GLOSSARY` và bảng giá EVN/thuế sang cấu hình JSON trước khi nạp thêm sách mới.


---

## 4. Cập nhật Hiện trạng Sau Khi Hoàn tất P0, P1, P2 & Kiến trúc Linger v3.2 (26/11/2026)

1. **Đã khắc phục hoàn toàn 3 giới hạn mô hình của `tos-v2` bằng `tos-v3`:**
   - Gỡ bỏ nhu cầu tráo mô hình (`MODEL_NAME=tos-v3`, `TUTOR_MODEL_NAME=tos-v3`), nâng Exp 4 & Unseen JSON_TOOL lên **`12/12` (`100%`)**, OOC độc lập lên **`3/4` (`75%`)** (`100%` cùng Strict Book Lock), và Distinct-2 hội thoại đạt `0.709`.
2. **Đã trả xong các món nợ kỹ thuật trọng tâm của v3.0:**
   - Chia nhỏ các mô-đun RAG/Sleep/Sandbox (`app/rag/parsers.py` dùng PyMuPDF + bảng Markdown + RapidOCR, `app/rag/book_resolver.py`, `app/sleep/sandbox.py`, `app/logging_utils.py`); thay cache `.pkl` bằng `.npz` (`allow_pickle=False`) + `.json`; bổ sung parser `.ics` hỗ trợ `RRULE`; hợp nhất pipeline `app/wake_engine.py`.
3. **Hoàn thiện kiến trúc Linger v3.2 & kiểm chứng thực nghiệm:**
   - Bổ sung `OllamaPriorityScheduler`, `IsolatedRunner` (`python -I`), `ApprovalQueue` (chống TOCTOU SHA-256), `SkillRouter` FTS5 (tối đa 2 skill/lượt, 0 nhận nhầm xã giao), 5 Domain Skills, `TeamOrchestrator` (`workspace/team.md`), `WikiSynthesizer`, `DreamingEngine` và `AnotherMeWatcher`.
   - Bộ kiểm thử mở rộng lên **`48/48 PASSED`**, coverage đạt **`81%`** toàn `app/` (`87%` lớp Linger), `ruff check .` = **`0` lỗi**.
   - **Hạn chế trung thực còn lại cho giai đoạn tiếp theo:** Các file cũ như `sleep_engine.py` (`41%` coverage) và `tutor_synthesis.py` (`68%` coverage) vẫn khá dài; ngoài lệnh slash (`/wiki`, `/team`, `/approvals`, `/digest`, `/skills`), luồng hội thoại tự nhiên chưa tự kích hoạt vòng tool-call agentic đầy đủ cho 5 Domain Skills mà vẫn giữ qua API/UI để ưu tiên tốc độ phản hồi và độ ổn định trên 7B GGUF.
