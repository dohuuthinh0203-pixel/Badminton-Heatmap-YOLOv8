# Hệ thống theo dõi vận động viên và vẽ bản đồ nhiệt (Heatmap) trong cầu lông bằng YOLOv8

- **Sinh viên thực hiện:** Đỗ Hữu Thịnh (MSSV: 23134053)
- **Môn học:** Nhập môn Trí tuệ nhân tạo
- **Giảng viên hướng dẫn:** Bùi Hà Đức

## Cấu trúc thư mục
- `app.py`: Mã nguồn chính (nhận diện bằng YOLOv8, biến đổi phối cảnh Homography, làm mờ Gaussian và vẽ bản đồ nhiệt 2D).
- `best.pt`: Trọng số mô hình YOLOv8 đã huấn luyện.
- `heatmap_near_player.png`: Ảnh kết quả bản đồ nhiệt của vận động viên ở nửa sân gần camera.

## Video Demo
https://youtu.be/G01oMRD8AhA

## Cách chạy
```bash
pip install ultralytics opencv-python numpy
python app.py
