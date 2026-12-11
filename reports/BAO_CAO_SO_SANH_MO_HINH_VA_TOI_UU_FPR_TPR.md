# Báo cáo so sánh mô hình & tối ưu hóa FPR/TPR

*Hệ thống Phát hiện Giao dịch Gian lận Tín dụng — sinh tự động lúc 2026-12-11 07:33 UTC*

## 1. Tóm tắt

- Bốn mô hình được so sánh trên cùng 179,732 giao dịch (tỉ lệ gian lận 0.40%, mất cân bằng ~1:251), chia theo thời gian.
- **XGBoost** tốt nhất: PR-AUC **0.820**, ROC-AUC 0.993, TPR 76.7% khi FPR được giới hạn ở 0,1%.
- Mô hình không giám sát tốt nhất (Isolation Forest) chỉ đạt PR-AUC 0.277: phát hiện được "bất thường" nhưng nhiều giao dịch bất thường lại hợp lệ, nên FPR cao hơn hẳn.
- Cấu hình production (`threshold.strategy = cost`): TPR **80.6%**, FPR **0.316%** (31.6 báo nhầm / 10.000 giao dịch hợp lệ), precision 49.4%, chặn 85.9% giá trị gian lận.
- Độ trễ suy luận 1 giao dịch: XGBoost 0.32 ms; toàn bộ API (Feast + Redis + model) p50 ≈ 7.98 ms (< 50 ms).

## 2. Dữ liệu và thiết lập thí nghiệm

| Tập | Số giao dịch | Số gian lận | Tỉ lệ gian lận | Khoảng thời gian |
|---|---:|---:|---:|---|
| Train | 125,812 | 548 | 0.44% | 2026-10-13 → 2026-11-23 |
| Validation | 26,960 | 62 | 0.23% | 2026-11-23 → 2026-12-02 |
| Test | 26,960 | 103 | 0.38% | 2026-12-02 → 2026-12-11 |

- 35 feature: thuộc tính giao dịch, hồ sơ & thống kê lịch sử (Feast, point-in-time), velocity thời gian thực (Redis).
- Chia theo thời gian (không xáo trộn) để mô phỏng đúng việc dự đoán tương lai.
- Ngưỡng luôn được chọn trên **validation** và đo trên **test**.
- PR-AUC là thước đo chính: với dữ liệu mất cân bằng nặng, ROC-AUC dễ cao giả tạo vì số lượng giao dịch hợp lệ (TN) quá lớn.

## 3. So sánh bốn mô hình

| Mô hình | Loại | PR-AUC | KTC 95% | ROC-AUC | TPR @ FPR 0,1% | TPR @ FPR 0,5% | TPR @ FPR 1% | Train (s) | Latency 1 GD (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | Có giám sát | **0.820** | 0.76–0.88 | 0.993 | 76.7% | 84.5% | 88.3% | 2.6 | 0.32 |
| Random Forest | Có giám sát | **0.692** | 0.62–0.77 | 0.991 | 64.1% | 79.6% | 84.5% | 16.1 | 22.21 |
| Isolation Forest | Không giám sát | **0.277** | 0.19–0.38 | 0.925 | 29.1% | 37.9% | 41.7% | 2.0 | 24.21 |
| Autoencoder | Không giám sát | **0.159** | 0.08–0.24 | 0.772 | 17.5% | 23.3% | 26.2% | 10.3 | 9.91 |

*TPR @ FPR x: ngưỡng chọn trên validation sao cho FPR ≤ x, sau đó đo TPR thực tế trên test. KTC 95%: khoảng tin cậy bootstrap của PR-AUC (test chỉ có 103 gian lận).*

Tại ngưỡng tối ưu F1 (chọn trên validation):

| Mô hình | Precision | Recall (TPR) | FPR | F1 | % giá trị gian lận chặn được |
|---|---:|---:|---:|---:|---:|
| XGBoost | 98.6% | 67.0% | 0.004% | 0.798 | 76.1% |
| Random Forest | 63.1% | 63.1% | 0.141% | 0.631 | 77.3% |
| Isolation Forest | 67.6% | 24.3% | 0.045% | 0.357 | 52.3% |
| Autoencoder | 31.1% | 13.6% | 0.115% | 0.189 | 11.9% |

![ROC](figures/roc_log_fpr.png)

![Precision-Recall](figures/precision_recall.png)

**Nhận xét**

- Mô hình có giám sát (XGBoost, Random Forest) học được *mẫu hình gian lận cụ thể* (vị trí xa nhà, giao dịch dồn dập, ngành hàng rủi ro, merchant có lịch sử gian lận) nên vượt xa mô hình không giám sát.
- Isolation Forest và Autoencoder không cần nhãn, phù hợp phát hiện kiểu gian lận *mới* chưa có nhãn, nhưng gắn cờ cả những giao dịch hợp lệ hiếm gặp (du lịch, mua sắm lớn) → precision thấp. Có thể dùng làm tín hiệu bổ trợ (thêm điểm bất thường làm feature) hoặc giám sát kiểu gian lận mới.
- XGBoost nhanh hơn Random Forest cả khi train lẫn suy luận, xử lý NaN tự nhiên, có giải thích SHAP gốc → được chọn cho production.

## 4. Xử lý mất cân bằng lớp (XGBoost)

| Chiến lược | Số mẫu train | PR-AUC | KTC 95% | ROC-AUC | TPR @ FPR 0,1% | TPR @ FPR 0,5% | Brier | Điểm TB giao dịch hợp lệ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Không xử lý (scale_pos_weight=1) | 125,812 | 0.820 | 0.76–0.88 | 0.993 | 76.7% | 83.5% | 0.0012 | 0.0009 |
| Trọng số lớp (scale_pos_weight=229) | 125,812 | 0.825 | 0.77–0.88 | 0.993 | 77.7% | 84.5% | 0.0011 | 0.0010 |
| Undersampling 1:20 | 11,508 | 0.800 | 0.74–0.86 | 0.993 | 72.8% | 82.5% | 0.0024 | 0.0082 |

- **Trọng số lớp (scale_pos_weight=229)**: PR-AUC +0.005 so với không xử lý (khoảng tin cậy chồng lấp → không khác biệt có ý nghĩa); Brier 0.0012 → 0.0011; điểm trung bình của giao dịch hợp lệ 0.0009 → 0.0010 (×1.1).
- **Undersampling 1:20**: PR-AUC -0.019 so với không xử lý (khoảng tin cậy chồng lấp → không khác biệt có ý nghĩa); Brier 0.0012 → 0.0024; điểm trung bình của giao dịch hợp lệ 0.0009 → 0.0082 (×9.4).
- Undersampling bỏ phần lớn giao dịch hợp lệ và làm điểm số bị phóng đại rõ rệt — ngưỡng DECLINE cố định (0,9) sẽ mất ý nghĩa nếu không hiệu chỉnh lại xác suất.
- Production giữ `scale_pos_weight = 1` (xác suất sát thực tế, đơn giản) và xử lý mất cân bằng ở **bước chọn ngưỡng** (mục 5) cùng PR-AUC làm metric early-stopping; trọng số lớp là lựa chọn thay thế hợp lệ nếu sau này cho thấy cải thiện ổn định trên nhiều lần đánh giá.

## 5. Tối ưu hóa FPR/TPR (XGBoost)

### 5.1 Các chiến lược chọn ngưỡng

| Chiến lược (chọn trên validation) | Ngưỡng | TPR | FPR | Precision | Báo nhầm / 10k | Cảnh báo / ngày | % giá trị chặn | Chi phí test (USD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tối đa F1 | 0.511 | 67.0% | 0.004% | 98.6% | 0.4 | 7.9 | 76.1% | 9,311 |
| FPR ≤ 0.1% | 0.132 | 76.7% | 0.074% | 79.8% | 7.4 | 11.1 | 82.4% | 7,047 |
| FPR ≤ 0.5% | 0.025 | 84.5% | 0.607% | 34.8% | 60.7 | 28.1 | 87.9% | 6,355 |
| TPR ≥ 80% | 0.003 | 95.1% | 3.932% | 8.5% | 393.2 | 129.5 | 97.5% | 11,532 |
| Tối thiểu chi phí (FP = $10) ✅ | 0.052 | 80.6% | 0.316% | 49.4% | 31.6 | 18.9 | 85.9% | 6,341 |

Chi phí = tiền gian lận bị bỏ lọt + $10 × số báo nhầm (chi phí review + phiền hà khách hàng). ✅ = cấu hình đang dùng trong production.

- Cấu hình đang dùng cũng có chi phí thấp nhất trên test (6,341 USD).
- Ngưỡng tối đa F1 cho precision rất cao nhưng bỏ lọt nhiều gian lận; hạ ngưỡng về vùng 0,02–0,05 tăng TPR thêm 10–20 điểm % với FPR vẫn < 1%.

![Threshold trade-off](figures/threshold_tradeoff.png)

### 5.2 Bảng điểm vận hành theo ngưỡng (test)

| Ngưỡng | TPR | FPR | Precision | Báo nhầm / 10k | % giá trị chặn |
|---:|---:|---:|---:|---:|---:|
| 0.02 | 85.4% | 0.748% | 30.4% | 74.8 | 88.7% |
| 0.05 | 80.6% | 0.328% | 48.5% | 32.8 | 85.9% |
| 0.10 | 77.7% | 0.115% | 72.1% | 11.5 | 83.1% |
| 0.20 | 73.8% | 0.037% | 88.4% | 3.7 | 81.0% |
| 0.30 | 70.9% | 0.019% | 93.6% | 1.9 | 78.3% |
| 0.40 | 68.0% | 0.007% | 97.2% | 0.7 | 77.2% |
| 0.50 | 67.0% | 0.004% | 98.6% | 0.4 | 76.1% |
| 0.60 | 64.1% | 0.000% | 100.0% | 0.0 | 71.1% |
| 0.70 | 60.2% | 0.000% | 100.0% | 0.0 | 69.3% |
| 0.80 | 56.3% | 0.000% | 100.0% | 0.0 | 66.8% |
| 0.90 | 49.5% | 0.000% | 100.0% | 0.0 | 61.9% |
| 0.95 | 34.0% | 0.000% | 100.0% | 0.0 | 37.4% |

### 5.3 Độ nhạy theo chi phí của một báo nhầm

| Chi phí 1 báo nhầm (USD) | Ngưỡng tối ưu | TPR | FPR | Precision |
|---:|---:|---:|---:|---:|
| 2 | 0.052 | 80.6% | 0.316% | 49.4% |
| 5 | 0.052 | 80.6% | 0.316% | 49.4% |
| 10 | 0.052 | 80.6% | 0.316% | 49.4% |
| 25 | 0.052 | 80.6% | 0.316% | 49.4% |
| 50 | 0.213 | 73.8% | 0.034% | 89.4% |
| 100 | 0.213 | 73.8% | 0.034% | 89.4% |

![Cost curve](figures/cost_curve.png)

## 6. Độ trễ của service (yêu cầu < 50 ms)

Đo bằng `scripts/benchmark_latency.py`: request HTTP thật tới `/v1/predict` (Feast online + Redis velocity + XGBoost + SHAP), client chạy trên cùng máy.

| Client đồng thời | Worker | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Server p99 (ms) | Đạt < 50 ms (p99) |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 4 | 87 | 8.0 | 24.4 | 25.5 | 22.7 | ✅ |
| 4 | 4 | 234 | 12.9 | 29.3 | 31.1 | 25.6 | ✅ |
| 8 | 4 | 285 | 28.4 | 45.9 | 53.8 | 39.1 | ❌ |

- Suy luận model thuần: XGBoost 0.32 ms / giao dịch; biến đổi feature viết bằng numpy thuần (~0,5 ms, trước đây ~35 ms với pandas).
- Redis: 3–4 round-trip / request (cache idempotency, Feast online, velocity MULTI, ghi cache), mỗi round-trip ~0,1–1 ms.
- Khi số request đồng thời vượt số core, độ trễ tăng do xếp hàng → scale ngang (`WEB_CONCURRENCY`, số replica) theo throughput mục tiêu.

## 7. Khuyến nghị cấu hình

- **Mô hình:** XGBoost, `scale_pos_weight = 1`, early stopping theo PR-AUC.
- **Hai ngưỡng:** `REVIEW` theo chiến lược tối thiểu chi phí (hoặc FPR mục tiêu nếu đội review có năng lực giới hạn); `DECLINE` ở 0,9 để chỉ tự động từ chối các ca gần như chắc chắn.
- Khi chi phí báo nhầm tăng (khách hàng VIP, mùa cao điểm), dịch ngưỡng lên theo bảng 5.3; thay đổi chỉ cần sửa `configs/config.yaml` và retrain, không đổi code.
- Theo dõi TPR/FPR thực tế từ nhãn phản hồi (`/v1/feedback`); auto-retrain khi recall < 60% hoặc FPR > 3%.

*Lưu ý: kết quả trên dữ liệu tổng hợp; với dữ liệu thật cần chạy lại `make compare`.*
