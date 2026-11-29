# Kế hoạch dự án — một người phụ trách

Chủ dự án tự thực hiện và chịu trách nhiệm toàn bộ repository. Các mục chia theo hai thành viên trước đây đã được gộp và bỏ.

## Trạng thái hiện tại

- Hoàn thành phạm vi dự án nghiên cứu: EDA, tạo đặc trưng, chia thời gian, baseline, ba thử nghiệm, so sánh, đánh giá cuối một lần và CLI dự đoán. Chi tiết theo bước và nhật ký ở `PROJECT_TRACKER.md`.
- Báo cáo tổng kết: `reports/final_project_report.md`.
- Mô hình/pipeline hiện hành: `models/vietnam_house_lasso.pkl` (Lasso FISTA tối đa 200 vòng).
- Tập test đã được dùng một lần cho báo cáo hiện tại; không dùng lại để chọn mô hình hoặc siêu tham số.
- Kiểm tra optimizer và ứng viên 1.000 vòng chỉ sử dụng dữ liệu tổng hợp/train/CV/validation; artifact cuối vẫn là cấu hình 200 vòng.
- Lưới alpha/đường học mới nhất tìm ứng viên alpha=0,00001/1.000 vòng (CV RMSE log 0,4916 ± 0,0157; validation 0,4722), nhưng còn cải thiện ở biên 1.000 vòng, relative step cao hơn tolerance và chưa có test độc lập. CLI/artifact chưa đổi.
- Web local có ba trang tổng quan thị trường, form dự đoán và đánh giá validation/CV. Không yêu cầu ngày đăng, cố định năm 2026 với mốc thời gian nội bộ 2026-03-30; số liệu tổng quan dùng train+validation, không mở test.

Phạm vi bài tập hiện tại đã hoàn thành với artifact alpha=0,001/200 vòng. Đây không phải khẳng định mô hình tối ưu tuyệt đối: ứng viên nghiên cứu mới chưa có đánh giá độc lập. Việc nâng cấp mô hình phụ thuộc dữ liệu mới, không phải lý do để chấm lại test cũ.

## Việc cần làm nếu tiếp tục cải thiện mô hình

1. Không mở rộng tinh chỉnh trên cùng holdout mãi; ứng viên alpha thấp cần được khóa bằng quy trình CV định trước và kiểm chứng trên dữ liệu thời gian mới.
2. Ghi metric cả thang log và VND, độ ổn định theo fold, thời gian huấn luyện, phân tích lỗi theo nhóm giá/thời gian và giới hạn dữ liệu.
3. Không gán kết quả test cũ cho cấu hình mới. Muốn có đánh giá cuối độc lập cho mô hình mới, cần thu thập dữ liệu mới theo thời gian và thiết kế holdout mới trước khi thử nghiệm.
4. Chỉ tiếp tục chọn/đánh giá ứng viên mới khi có snapshot sau 2026-03-30 và đã định nghĩa holdout thời gian mới trước khi huấn luyện; giữ dữ liệu gốc ngoài Git.

## Đóng gói/triển khai

CLI một căn nhà có tại `src/predict_house.py`; form web local tại `src/web_app.py`. Giao diện cố định năm 2026 với mốc tham chiếu 03/2026. Docker chưa cần nếu chưa có yêu cầu triển khai hoặc chạy đồng nhất trên CI.
