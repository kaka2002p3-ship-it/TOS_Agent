KHO SÁCH & TÀI LIỆU CỤC BỘ (TOS LOCAL CROSS-LINGUAL BOOK RAG)
=============================================================

1. Định dạng tệp được hỗ trợ:
   - .pdf   (Sách giáo trình, bài báo khoa học, slide)
   - .docx  (Tài liệu Microsoft Word)
   - .epub  (Sách điện tử EPUB)
   - .md    (Tài liệu Markdown)
   - .txt   (Văn bản thuần UTF-8)

2. Cách nạp sách vào hệ thống:
   - Bước 1: Chép (hoặc kéo thả) các file sách trực tiếp vào thư mục này:
       D:\TOS_Agent\data\books\
   - Bước 2: Gọi API nạp tăng tiến (chỉ quét file mới hoặc file vừa sửa đổi):
       POST http://100.100.223.35:8000/api/v1/books/reindex
       Header: X-API-Key: <TOS_API_KEY trong file .env>
     (Hoặc hỏi trực tiếp TOS — hệ thống sẽ tự động phát hiện và nạp sách mới ngay khi bạn hỏi.)

3. Kiểm tra & Xóa sách:
   - Xem danh sách sách đã nạp: GET  /api/v1/books
   - Xóa sách khỏi chỉ mục:    DELETE /api/v1/books/<ten_file>

4. Cách hỏi đáp với TOS (hỗ trợ hỏi tiếng Việt tìm sách tiếng Anh & ngược lại):
   - "Trong sách giải thích khái niệm lan truyền ngược là gì?"
   - "Theo giáo trình Học máy, quá khớp (Overfitting) được xử lý thế nào?"
   - "Tài liệu nói gì về cơ chế chú ý (Attention Mechanism)?"
