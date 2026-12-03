# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt`, dùng thống nhất cho baseline và các vòng train.
- **Bộ test:** 30 ảnh; 78 box `car`, 14 box `truck`, 9 box `pedestrian`.
- **Chọn 20 ảnh vòng 0:** Dùng `al.py init --seed 42`. Đối chiếu seed này tái tạo đúng danh sách hiện tại; ảnh được trải trên 7 đoạn ghi (6 đoạn có 3 ảnh, R10 có 2 ảnh) và cách nhau ít nhất 3 giây trong cùng đoạn. Mục tiêu là có mẫu ở nhiều đoạn ghi.
- **Quy ước bổ sung:** Không có quy ước riêng nào được ghi lại; áp dụng hướng dẫn trong `docs/GUIDELINE.md`, gồm ngưỡng box cao tối thiểu 16 px.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.844 | 0.888 | 0.861 | 0.874 | 0.971 | 0.651 | 0.910 |
| round0 | 20 | 0.818 | 0.924 | 0.842 | 0.881 | 0.958 | 0.729 | 0.769 |
| round1 | 35 | 0.872 | 0.848 | 0.881 | 0.864 | 0.947 | 0.782 | 0.889 |
| round2 | 50 | 0.898 | 0.877 | 0.921 | 0.899 | 0.975 | 0.842 | 0.878 |

`round2` đạt mAP50 0.898, tăng 0.054 so với baseline. Điểm từng phase có thể tăng hoặc giảm; round0 thấp hơn baseline.

## 3. Từng vòng active learning

| Vòng | Ảnh đã duyệt / ảnh được chọn | Box giữ / chỉnh / đổi lớp / thêm / xóa | Ảnh bất định tiêu biểu và lý do |
|---|---:|---|---|
| round1 | 15 / 15 | 48 / 8 / 3 / 12 / 6 | `d19_051.jpg` có uncertainty 0.9647 với 5 dự đoán; `d19_271.jpg` đạt 0.9424 với 6 dự đoán. Điểm cao nghĩa là confidence của box gần 0.5 theo công thức chọn ảnh. |
| round2 | 15 / 15 | 37 / 1 / 0 / 4 / 8 | `d19_121.jpg` có uncertainty 0.8790 với 5 dự đoán; `d19_012.jpg` đạt 0.7829 với 8 dự đoán. `d19_057.jpg` và `d19_061.jpg` không có box dự đoán, mỗi ảnh nhận uncertainty 0.5. |

## 4. Phân tích

- **Baseline so với round2:** mAP50 tăng từ 0.844 lên 0.898. AP50 `truck` tăng nhiều nhất, từ 0.651 lên 0.842 (+0.191). `truck` vẫn là lớp có AP50 thấp nhất ở round2; bộ test chỉ có 14 box truck. AP50 `car` tăng nhẹ từ 0.971 lên 0.975, còn `pedestrian` giảm từ 0.910 xuống 0.878. Các lớp truck và pedestrian có ít mẫu test (14 và 9 box), nên một số dự đoán có thể làm điểm thay đổi đáng kể.
- **Lỗi theo ID ở round2:** Bỏ sót một `pedestrian` trong `d19_266.jpg` (FN). Trong `d19_024.jpg`, model dự đoán nhầm một box `truck` trên box ground-truth `car` (IoU 0.974, confidence 0.611), cho thấy model còn nhầm giữa hai lớp xe.
- **Ảnh vòng 0 và ảnh model chọn:** Vòng 0 dùng seed 42 để phủ đều các đoạn ghi. Các vòng sau chọn ảnh chưa gán theo uncertainty; ví dụ model chọn `d19_051.jpg` và `d19_271.jpg` cho round1, rồi `d19_121.jpg` và `d19_012.jpg` cho round2. Cách chọn dựa trên confidence của model thay vì phân bố ngẫu nhiên như vòng 0.

## 5. Giới hạn

- Bộ test có 30 ảnh từ ba đoạn ghi R04, R05 và R06. Kết quả có thể chưa đại diện cho các tuyến đường, thời tiết hoặc điều kiện ánh sáng khác.
- Dừng sau round2; round3 là tùy chọn và chưa được gán nhãn/train. Nếu có thêm hai giờ, sẽ soát 15 ảnh trong `selections/round3.txt`, import nhãn và train/evaluate round3 trên cùng bộ test.
