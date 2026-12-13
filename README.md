# A-036 · Gán nhãn phân đoạn trên CVAT

Máy Phú giữ CVAT và dữ liệu chung. Mỗi thành viên chạy một mô hình trên GPU của mình rồi gửi mask của 19 lớp về task được giao. Máy Phú cần bật và kết nối mạng trong thời gian nhóm làm việc.

## Chọn gói theo máy

| Thành viên | GPU | Vai trò | Gói tải về | Cài đặt |
|---|---|---|---|---|
| Chu Thiên Phú | RTX 3060 | CVAT Community 2.83.0 và SegFormer-B2 REAL | [A036_Phu.zip](./A036_Phu.zip) | [Windows và Docker](profiles/Phu/HUONG_DAN.txt) |
| Nguyễn Việt Anh | RTX 4050 6 GB | SegFormer-B0 V8 Stage 1 BLV | [A036_VietAnh.zip](./A036_VietAnh.zip) | [Windows](profiles/VietAnh/HUONG_DAN.txt) |
| Lưu Nhật Nam | RTX 3050 Laptop 4 GB | SegMAN-S Run 5, bước 10.368 | [A036_Nam.zip](./A036_Nam.zip) | [WSL2 hoặc Linux với CUDA, NATTEN và Oflex](profiles/Nam/HUONG_DAN.txt) |

Mở liên kết ZIP trên GitHub, chọn **Download raw file** rồi giải nén. Đọc `HUONG_DAN.txt` của máy mình trước khi cài. Xem [phân công và quy trình QC](PHAN_CONG.md) để thống nhất cách so sánh ba mô hình.

## Chạy thử với cùng 3–5 ảnh

1. **Phú** thiết lập CVAT trên mạng riêng NetBird, tạo tài khoản cho từng thành viên và tạo project theo [19 lớp mask](labels.json). Tạo ba task trống có cùng bộ ảnh. Gửi địa chỉ CVAT, ID task riêng và slug tổ chức nếu có cho từng người.
2. **Mỗi thành viên** đặt `best.pt` đúng lượt train cạnh `run.py` trong gói đã giải nén. Checkpoint và ảnh do nhóm tự chuẩn bị. Dùng Python của môi trường ghi trong hướng dẫn từng máy.
3. Chạy `check` và `test` trước. Đối chiếu `preview.png` và `train_id.png` trong `outputs/` với ảnh gốc. Khi dự đoán đúng kích thước và lớp, chạy `task` để gửi mask.

```sh
python run.py check
python run.py test --image "anh_thu.jpg"
python run.py task --server "https://cvat.example.org" --task 123
```

**URL và ID trên chỉ là ví dụ.** Thay bằng thông tin Phú cung cấp trước khi chạy. Nhập Personal Access Token của CVAT tại lời nhắc ẩn rồi xác nhận đúng ID. Chỉ chạy trên task trống và tránh chỉnh sửa cùng lúc. Không đưa token hoặc dữ liệu dự án vào Git.

Mỗi người khởi chạy dự đoán bằng lệnh cho từng task qua CVAT SDK. Gói này chưa tích hợp nút chọn mô hình trong giao diện Automatic Annotation. Cần kiểm thử với trọng số thật trên từng GPU trước khi chạy lô lớn.

## Kiểm tra và đóng gói lại

Mã chung nằm trong `common/`, cấu hình từng máy nằm trong `profiles/`. Chạy lệnh dưới đây tại thư mục gốc của repo bằng Python 3.11 trở lên. Trình đóng gói chỉ dùng thư viện chuẩn.

| Lệnh | Kết quả |
|---|---|
| `python build.py --check` | Kiểm tra từng tệp trong ba ZIP ở thư mục gốc với mã nguồn, phát hiện tệp thừa, thiếu, trùng hoặc khác nội dung. |
| `python build.py` | Tạo và kiểm tra ba gói mới trong `dist/`. |
| `python build.py --check --out-dir dist` | Kiểm tra lại các gói vừa tạo. |

Chạy `run.py` trong gói đã giải nén để có đủ cấu hình tương ứng với máy.
