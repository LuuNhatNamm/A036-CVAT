# A-036 · Phân công chạy AI cho CVAT

**Phú giữ CVAT và dữ liệu chung. Ba người chạy ba mô hình trên máy riêng.** Mỗi người chỉ cần bật máy chạy AI của mình khi có tác vụ. Máy Phú phải hoạt động, không ngủ và có mạng khi nhóm truy cập CVAT.

| Phụ trách | Máy | Công việc | Gói |
|---|---|---|---|
| Chu Thiên Phú | RTX 3060 | Giữ CVAT, tài khoản, dữ liệu, sao lưu và chạy SegFormer-B2 REAL | `A036_Phu.zip` |
| Nguyễn Việt Anh | RTX 4050 6 GB | Chạy SegFormer-B0 V8 Stage 1 BLV | `A036_VietAnh.zip` |
| Lưu Nhật Nam | RTX 3050 Laptop 4 GB | Chạy SegMAN-S Run 5, bước 10.368 | `A036_Nam.zip` |

## Cách dùng chung

1. Phú tạo mạng NetBird riêng, mời nhóm và chỉ cho thiết bị thành viên truy cập cổng CVAT trên máy Phú. Phú tạo tài khoản CVAT riêng cho từng người. Cách cấu hình máy chủ có trong `A036_Phu/HUONG_DAN.txt`.
2. Mỗi người giải nén đúng gói, đặt `best.pt` của chính lượt train được ghi trong `HUONG_DAN.txt` bên cạnh `run.py`. Không gửi token, checkpoint hay dữ liệu dự án lên repo công khai.
3. Chạy `check` rồi `test` trên cùng một ảnh phố. Kiểm tra `preview.png` và `train_id.png`. Kiểm tra VRAM thực tế trên từng máy. Nếu Nam thiếu VRAM, thử `--fast` với cạnh ngắn 512 px. Điểm mIoU của cấu hình đầy đủ không áp dụng cho chế độ nhanh.
4. Phú tạo project 19 lớp bằng `labels.json`. Tạo ba task trống từ cùng 3–5 ảnh thử, đặt tên `A036-PHU-B2`, `A036-VANH-B0` và `A036-NAM-R5`. Giao quyền xem ảnh và tạo nhãn cho đúng người. Ghi URL máy chủ, slug tổ chức (nếu có) và ID của từng task.
5. Từng người chạy lệnh `task` trên máy mình. SDK tải ảnh từ CVAT của Phú, chạy dự đoán tại máy người phụ trách rồi gửi mask về đúng task. Không sửa task cùng lúc. Từng người có thể đọc lại mask ngay trên CVAT. Để so sánh, giữ ba task riêng cho đến khi QC xong.
6. QC thử lớp road, các vật nhỏ, ranh giới và ảnh tối. Mỗi lớp có mặt tạo một mask ngữ nghĩa, gồm cả những vùng rời nhau. Chỉ chuyển sang lô lớn khi cả ba bản thử đều đúng. Sao lưu dữ liệu và xuất bản sao project trước khi sửa hàng loạt.

## Tình huống mất kết nối

- **Phú tắt máy** — CVAT của nhóm và B2 ngừng phục vụ. Không thể lấy task mới hoặc gửi kết quả. Bật lại máy, Docker và NetBird, kiểm tra CVAT trước khi chạy lại.
- **Nam hoặc Việt Anh tắt máy** — Chỉ tác vụ trên máy đó bị gián đoạn. CVAT, các máy còn lại và kết quả đã lưu trên máy Phú vẫn dùng được.
- **Task đã có nhãn** — Công cụ dừng trước khi gửi thêm. Nếu mất mạng giữa lúc tải lên, hãy xem lại task trước khi thử lại.
- **Dữ liệu** — CVAT lưu trên máy Phú. SDK có thể lưu cache ảnh trên máy chạy AI. Dùng tài khoản riêng, làm việc trên thiết bị được phép và thống nhất cách xóa cache sau dự án.

## Phạm vi triển khai

Ba gói dùng CVAT SDK ở chế độ chạy theo task. Người phụ trách model chủ động chạy lệnh cho từng lô. Không cần mở cổng AI trên máy Nam hoặc Việt Anh. Gói chưa thêm ba nút chọn model vào Automatic Annotation. Muốn bấm trực tiếp từ CVAT Community cần tích hợp Nuclio và dịch vụ dự đoán từ xa riêng.

Chưa có checkpoint chính thức trong ZIP, chưa cài phần mềm trên máy Phú hay Việt Anh và chưa có URL máy chủ thật. Runner GitHub của A-036 độc lập với CVAT, không cần chia sẻ tài khoản runner.

[Tài liệu CVAT SDK](https://docs.cvat.ai/docs/api_sdk/sdk/auto-annotation/) · [CVAT Community](https://docs.cvat.ai/docs/administration/community/basics/installation/) · [Quản lý quyền NetBird](https://docs.netbird.io/manage/access-control/manage-network-access) · [Tích hợp model trên giao diện](https://docs.cvat.ai/docs/annotation/auto-annotation/ai-models/)

