# Theo dõi dự án: Dự đoán giá nhà theo thời điểm

## Thông tin dự án

- **Bài toán hiện tại:** Hồi quy giá niêm yết bất động sản từ thuộc tính tin đăng và thời điểm đăng tin.
- **Dataset đã chọn:** [tinixai/vietnam-real-estates](https://huggingface.co/datasets/tinixai/vietnam-real-estates), Parquet, 3.500.744 tin đăng; giấy phép CC BY-NC 4.0.
- **Diễn giải mục tiêu:** `price` là giá niêm yết trong tin, không phải giá giao dịch đã chốt; `published_at` là ngày đăng tin.
- **Ràng buộc:** Mô hình cuối do dự án tự xây dựng và huấn luyện; chia dữ liệu theo thời gian; chỉ fit tiền xử lý trên train; chỉ đánh giá test một lần ở cuối; cố định random seed.
- **Trạng thái tổng thể:** Nghiên cứu ban đầu và CLI hoàn thành; tinh chỉnh khám phá tìm ứng viên mới nhưng chưa hội tụ/độc lập, artifact cũ vẫn giữ.
- **Cập nhật gần nhất:** 2026-11-29 — rà soát trạng thái và đồng bộ hướng dẫn; không dùng lại test.

## Cấu trúc thư mục

```text
data/
  raw/                  # Dữ liệu gốc, không chỉnh sửa
  processed/            # Dữ liệu đã xử lý (nếu cần lưu)
src/
  models/                # Mô hình tự cài và huấn luyện
reports/
  figures/               # Biểu đồ và hình trong báo cáo
examples/                # JSON input mẫu cho CLI dự đoán
models/                  # Artifact Lasso + preprocessing
PROJECT_TRACKER.md
PROJECT_PLAN.md
reports/final_project_report.md
README.md
requirements.txt
```

## Tiến độ và tiêu chí hoàn thành

| Bước | Công việc | Trạng thái | Điều kiện hoàn thành / ghi chú |
|---|---|---|---|
| 0 | Chọn, tải và mô tả dataset | ✅ Hoàn thành | Đã tải và xác nhận đủ 10 shard Parquet, tổng 3.500.744 dòng; nguồn, giấy phép, schema và `published_at` được ghi trong `README.md`/báo cáo. King County CSV được giữ lại nhưng không dùng. |
| 1 | EDA | ✅ Hoàn thành | Đã chạy `src/eda.py` trên 3.500.744 dòng. Báo cáo số liệu, bảng tháng và 3 biểu đồ ở `reports/01_eda.md` và `reports/figures/`. Phân tích dùng giá đăng tin, không phải giá giao dịch. |
| 2 | Tiền xử lý và tạo đặc trưng | ✅ Hoàn thành | Chốt chỉ loại `Nhà`; còn 1.493.988 tin có giá dương/ngày hợp lệ. Đặc trưng thời gian và pipeline impute/clip/scale/encode đã được kiểm tra chạy lại trong môi trường sạch; mỗi phép fit theo fold-fit. |
| 3 | Chia dữ liệu theo thời gian | ✅ Hoàn thành | Căn theo ngày: train 69,88% (2025-06-01–2025-12-16), validation 15,15% (2025-12-17–2026-02-08), test 14,97% (2026-02-09–2026-03-30). Đã tạo 5 expanding-window folds chỉ trong train. Tập test được giữ riêng đến bước 9. |
| 4 | Baseline | ✅ Hoàn thành | Median và NumPy OLS trên log diện tích + thời gian; validation và 5-fold CV trong `reports/04_baseline.md`. Chưa đọc test. |
| 5 | Thử nghiệm 1: Ridge/Lasso NumPy | ✅ Hoàn thành | FISTA trên CSR, preprocessing fit theo fold; Lasso giữ làm ứng viên theo rubric. Giới hạn 200 vòng vẫn chưa đạt tolerance; nghiệm gần đúng. |
| 6 | Thử nghiệm 2: MLP | ✅ Hoàn thành | MLP NumPy, dropout 0,20, Adam, early stopping; sample tối đa 50.000/fold. Kém Lasso trên log error, giữ làm đối chứng phi tuyến; xem `reports/06_exp2_mlp.md`. |
| 7 | Thử nghiệm 3: mô hình nâng cao | ✅ Hoàn thành | Autoencoder NumPy + Ridge head; kém Lasso trên validation/CV; xem `reports/07_exp3_hybrid.md`. |
| 8 | So sánh và chọn mô hình | ✅ Hoàn thành | Rubric trọng số chọn Lasso (4,35/5); xem `reports/09_model_comparison.md`. Test chưa dùng ở bước chọn. |
| 9 | Đánh giá cuối | ✅ Hoàn thành | Đánh giá test một lần; báo cáo metric, phần dư theo tháng/nhóm giá và hệ số ở `reports/10_final_test.md`. |
| 10 | Đóng gói và báo cáo | ✅ Hoàn thành | Pipeline và Lasso tự cài ở `models/vietnam_house_lasso.pkl`; CLI JSON, web local ba trang (market, predict, validation/CV), README và báo cáo tổng kết. Docker vẫn là tùy chọn. |

## Nhật ký thử nghiệm

| ID | Ngày | Thử nghiệm / thay đổi | Cấu hình và dữ liệu | Kết quả validation | Time-series CV (mean ± std) | Quyết định / lý do |
|---|---|---|---|---|---|---|
| 1 | 2026-11-25 | Baseline median + NumPy OLS | Train theo thời gian; OLS dùng log diện tích + thời gian | OLS RMSE/MAE log 0,701/0,529 | 0,727 ± 0,020 / 0,543 ± 0,011 | Mốc đối chiếu; yếu hơn Lasso |
| 2 | 2026-11-25 | TN1 Ridge/Lasso NumPy | FISTA, alpha Ridge 0,01/Lasso 0,001; giới hạn ban đầu 200 vòng | Lasso RMSE/MAE log 0,509/0,360 | 0,529 ± 0,015 / 0,379 ± 0,012 | Thắng rubric hiện tại; chưa hội tụ ở 200 vòng |
| 3 | 2026-11-25 | TN2 NumPy MLP | 64 ReLU, dropout 0,2, tối đa 50.000 mẫu/fold | RMSE/MAE log 0,798/0,614 | 0,584 ± 0,020 / 0,389 ± 0,012 | Giữ làm đối chứng phi tuyến; yếu hơn Lasso ở validation |
| 4 | 2026-11-25 | TN3 autoencoder + Ridge head | Biểu diễn tự học, sample tối đa 50.000/fold | RMSE/MAE log 0,650/0,490 | 0,633 ± 0,018 / 0,461 ± 0,015 | Loại khỏi ứng viên thắng |
| 5 | 2026-11-26 | CLI dự đoán một căn nhà | Artifact Lasso hiện hành + JSON input mẫu | Smoke check mẫu: 18.824.395.878 VND | Không áp dụng | Luồng CLI chạy được; đây là giá niêm yết |
| 6 | 2026-11-28 | Chẩn đoán FISTA trên 30.000 dòng train | So sánh power iteration/eigsh; chạy đến 2.000 vòng | 1.000 vòng đạt relative step 0,000064 trên lát train | Chưa áp dụng | Sai số power iteration không đáng kể; giới hạn vòng là điểm chính |
| 7 | 2026-11-28 | TN1 ứng viên tối đa 1.000 vòng | Đủ train, 5 expanding CV fold và validation; không đọc test | RMSE/MAE log 0,5098/0,3608; relative step 9,82e-5 | RMSE 0,5300 ± 0,0156; MAE 0,3796 ± 0,0124 | 200 vòng nhỉnh hơn nhẹ trên validation và cả 5 fold; giữ artifact 200 vòng theo generalization, công khai chưa hội tụ |
| 8 | 2026-11-28 | Chạy lại pipeline trong `.venv` | EDA, prepare, split, baseline, TN1, MLP, hybrid, residual, compare; không chạy final test | Kết quả làm tròn khớp báo cáo; test untouched | 5 fold được tạo lại | CLI/requirements hoạt động; pin scikit-learn 1.8.0 cho artifact |
| 9 | 2026-11-28 | Lưới alpha Lasso | Alpha 0,0001–0,01; 200 vòng; train/CV/validation | Alpha 0,0001: RMSE/MAE log 0,4806/0,3420 | RMSE/MAE 0,4997 ± 0,0161 / 0,3576 ± 0,0112 | Cải thiện rõ so alpha 0,001; tiếp tục đường học, chưa thay artifact/test |
| 10 | 2026-11-28 | Đường học alpha 0,0001 | 50–1.000 vòng trên 5 fold + validation | 500 vòng: RMSE/MAE log 0,4785/0,3404 | RMSE/MAE 0,4979 ± 0,0159 / 0,3561 ± 0,0111 | Ứng viên mới; relative step 0,00095 còn trên tolerance, cần holdout mới |
| 11 | 2026-11-28 | Tinh chỉnh alpha thấp | Alpha 0,00001–0,001; 200 vòng, train/CV/validation | Alpha 1e-5: RMSE/MAE log 0,4775/0,3402 | RMSE/MAE 0,4965 ± 0,0160 / 0,3557 ± 0,0111 | Tốt nhất trong lưới; vẫn chọn ở biên thấp, kiểm tra thêm đường học |
| 12 | 2026-11-28 | Đường học alpha 1e-5 | 50–1.000 vòng trên 5 fold + validation | 1.000 vòng: RMSE/MAE log 0,4722/0,3364 | RMSE/MAE 0,4916 ± 0,0157 / 0,3518 ± 0,0109 | Còn cải thiện ở biên 1.000; relative step 0,000308 > tolerance; không thay artifact/test |

## Mẫu ghi cho mỗi thử nghiệm

1. **Giả thuyết và cấu hình:** đặc trưng, kiến trúc/siêu tham số, seed và cách huấn luyện.
2. **Kết quả:** validation và time-series CV; nêu metric, thang đo, mean ± std.
3. **Điểm tốt:** chỉ ghi điều được số liệu/biểu đồ hỗ trợ.
4. **Điểm chưa đạt:** nêu số liệu, biểu đồ hoặc dấu hiệu overfit/drift liên quan.
5. **Kết luận:** giữ hay loại và lý do.

## Quy tắc chống rò rỉ và tái lập

- Sắp xếp theo thời điểm giao dịch trước khi chia; không chia ngẫu nhiên.
- Scaler, encoder, thống kê theo khu vực và mọi phép biến đổi có bước `fit` chỉ học từ phần train của fold tương ứng.
- Không dùng thông tin tương lai để tạo đặc trưng; kiểm tra riêng đặc trưng giá/m² theo khu vực.
- Không điều chỉnh siêu tham số hoặc chọn mô hình dựa trên test.
- Ghi seed, phiên bản dữ liệu, cấu hình và metric cho mỗi lần chạy.
- Dùng tập test duy nhất một lần trong bước đánh giá cuối; ghi ngày và commit/config đã khóa.

## Rủi ro cần theo dõi

- Rò rỉ dữ liệu qua chia ngẫu nhiên, tiền xử lý fit toàn bộ dữ liệu hoặc thống kê khu vực.
- Mốc thời gian/định dạng ngày không nhất quán hoặc dataset không đủ các giai đoạn.
- Ngoại lai giá nhà làm metric nhạy; cần báo cáo cả nhiều metric và phân tích theo nhóm.
- MLP/mô hình phức tạp có thể overfit hoặc kém ổn định giữa các fold.
- MAPE không ổn định khi giá thật bằng hoặc gần 0; ghi rõ cách xử lý nếu gặp trường hợp này.

## Quyết định và vấn đề cần xác nhận

- Dataset cuối cùng: **tinixai/vietnam-real-estates**; file cần có trong `data/raw/vietnam-real-estates/`.
- Trường thời gian: **`published_at` (ngày đăng tin), không phải ngày giao dịch**.
- Phạm vi loại tài sản cho mô hình: **Chỉ `Nhà` (theo lựa chọn của người dùng).**
- Dữ liệu đã chuẩn bị: **1.493.988 tin; `data/processed/houses.parquet`, đã sắp xếp theo `published_at`.**
- Random seed: **42** cho power iteration và các bước lấy mẫu thử nghiệm.
- Trạng thái lấy dữ liệu: **Đủ 10 shard; 3.500.744 dòng Parquet đã được kiểm tra metadata.**
- Kết quả EDA thực đo: **Đã ghi tại `reports/01_eda.md`; đây là giá niêm yết, phạm vi thời gian 2025-06-01 đến 2026-03-30.**

## Trạng thái hoàn tất

- Phạm vi dự án nghiên cứu, CLI và web local đã hoàn thành; Docker là tùy chọn triển khai.
- Web có trang tổng quan địa phương dùng train+validation, trang dự đoán ẩn ngày đăng và trang validation/CV. Tập test cũ không được đọc lại.
- Dự đoán web cố định năm 2026, mốc nội bộ 2026-03-30; hiển thị mốc tham chiếu 03/2026, không gọi đây là dự báo trung bình năm.
- Artifact hiện tại chỉ được bảo chứng bởi đánh giá test alpha=0,001/200 vòng trong `reports/10_final_test.md`.
- Ứng viên alpha=1e-5/1.000 vòng chỉ có kết quả train/CV/validation, còn cải thiện ở biên khảo sát và chưa hội tụ theo tolerance; chưa triển khai ứng viên này.
- Chỉ mở lại việc nâng cấp mô hình khi có dữ liệu mới sau snapshot hiện tại. Định nghĩa holdout tương lai trước khi chọn mô hình, rồi chấm holdout đó một lần.
