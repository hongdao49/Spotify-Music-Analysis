# Spotify Audio Features Analysis Dashboard

Dự án phân tích các đặc trưng âm thanh và mức độ phổ biến của bài hát trên Spotify. Dự án triển khai quy trình xử lý dữ liệu, phân tích khám phá (EDA), phân loại (Classification), hồi quy (Regression), phân cụm (Clustering) và trực quan hóa kết quả bằng Streamlit Dashboard.

## 1. Mục tiêu dự án

- Phân tích phân phối các đặc trưng âm thanh của bài hát.
- So sánh mức độ phổ biến giữa các thể loại âm nhạc.
- Phân tích mối liên hệ giữa đặc trưng âm thanh và Popularity.
- Xây dựng mô hình phân loại bài hát phổ biến và không phổ biến.
- Xây dựng mô hình dự đoán điểm Popularity.
- Phân cụm bài hát dựa trên đặc trưng âm thanh.
- Xây dựng Dashboard tương tác để khám phá và trình bày kết quả.

## 2. Dữ liệu và đơn vị quan sát

- File dữ liệu gốc: `data/raw/SpotifyFeatures.csv`.
- File dữ liệu sau xử lý: `data/processed/spotify_clean.csv`.
- Nguồn dữ liệu: [Bổ sung tên tác giả, bộ dữ liệu và URL Kaggle chính xác sau khi xác minh].

**Đơn vị quan sát:** Một bản ghi bài hát – thể loại (track–genre record). Một `track_id` có thể xuất hiện ở nhiều thể loại khác nhau.

Quy tắc xử lý:
- Chỉ loại bỏ các dòng trùng lặp hoàn toàn.
- Không loại bỏ bản ghi chỉ vì trùng `track_id`.
- Loại bỏ bản ghi thiếu `track_id`, Popularity hoặc các đặc trưng âm thanh bắt buộc, ngoại trừ `duration_ms`.
- Các giá trị thiếu trong biến phân loại được thay bằng `Unknown`.
- `duration_ms` được giữ lại nếu thiếu và xử lý bằng Median Imputation trong Pipeline.

**Biến mục tiêu:**
- Regression: `popularity`, giá trị từ 0 đến 100.
- Classification: `popularity_class`, bằng 1 nếu `popularity >= 60`, ngược lại bằng 0.

## 3. Đặc trưng sử dụng

### 3.1. Audio Features

Dự án sử dụng 10 đặc trưng âm thanh:

1. `danceability`
2. `energy`
3. `loudness`
4. `speechiness`
5. `acousticness`
6. `instrumentalness`
7. `liveness`
8. `valence`
9. `tempo`
10. `duration_ms`

### 3.2. Categorical Features

- `genre`
- `key`
- `mode`
- `time_signature`

### 3.3. Metadata

- `track_id`
- `track_name`
- `artist_name`

Metadata được sử dụng để định danh, tra cứu và chia dữ liệu theo nhóm. Không đưa trực tiếp các biến này vào ma trận đặc trưng của mô hình.

### 3.4. Hai cấu hình đặc trưng

| Cấu hình | Đặc trưng đầu vào |
|---|---|
| `audio_only` | 10 Audio Features |
| `audio_categorical` | 10 Audio Features + 4 Categorical Features |

## 4. Phương pháp thực hiện

### 4.1. Tiền xử lý dữ liệu

- Kiểm tra các cột bắt buộc và kiểu dữ liệu.
- Loại bỏ dòng trùng hoàn toàn.
- Kiểm tra giá trị thiếu và miền giá trị.
- Tạo biến `duration_min`.
- Tạo nhãn `popularity_class`.
- Xây dựng Data Dictionary và Cleaning Report.

### 4.2. Exploratory Data Analysis (EDA)

- Thống kê mô tả.
- Phân tích phân phối đặc trưng âm thanh.
- Phân tích tương quan.
- So sánh đặc trưng âm thanh giữa các nhóm Popularity.
- Phân tích Popularity theo Genre.

### 4.3. Classification

Ngưỡng phân loại:
- Popular: `popularity >= 60`.
- Not Popular: `popularity < 60`.

Các mô hình:
- Dummy Classifier.
- Logistic Regression.
- Decision Tree.
- Random Forest.

Quy trình đánh giá:
- Chia Train/Test theo nhóm `track_id` bằng StratifiedGroupKFold.
- Sử dụng 5 folds cho Cross-Validation trên tập Train.
- Chọn mô hình theo F1-score trung bình.
- Huấn luyện lại mô hình tốt nhất trên toàn bộ Train.
- Đánh giá cuối cùng trên Test.

Các chỉ số đánh giá:
- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- PR-AUC.
- Confusion Matrix.

### 4.4. Regression

Biến mục tiêu: `popularity`.

Các mô hình:
- Dummy Regressor.
- Ridge Regression.
- Decision Tree Regressor.
- Random Forest Regressor.

Quy trình đánh giá:
- Chia Train/Test theo nhóm `track_id` bằng GroupShuffleSplit.
- Sử dụng GroupKFold với 5 folds trên Train.
- Chọn mô hình theo MAE trung bình thấp nhất.
- Huấn luyện lại mô hình tốt nhất trên toàn bộ Train.
- Đánh giá cuối cùng trên Test.

Các chỉ số:
- MAE.
- RMSE.
- R².

### 4.5. Clustering

- Thuật toán: K-Means.
- Đầu vào: 10 Audio Features.
- Không sử dụng Popularity làm biến đầu vào phân cụm.
- Tiền xử lý: Median Imputation và StandardScaler.
- Thử nghiệm số cụm K từ 2 đến 8.
- Đánh giá bằng Inertia và Silhouette Score.
- Tính Silhouette trên mẫu tối đa 12.000 bản ghi.
- Chọn K có Silhouette Score cao nhất.
- Sử dụng PCA hai thành phần để trực quan hóa kết quả.

Sau phân cụm, nhóm phân tích quy mô cụm, đặc trưng trung bình, trung vị, Popularity và phân bố Genre.

## 5. Cấu hình thực nghiệm

| Tham số | Giá trị |
|---|---:|
| Random State | 42 |
| Test Size | 0.20 |
| Cross-Validation | 5 folds |
| Classification Threshold | 60 |
| Clustering K | 2–8 |
| Silhouette Sample | Tối đa 12.000 |

Lưu ý: Classification sử dụng StratifiedGroupKFold; Regression sử dụng GroupShuffleSplit và GroupKFold. Số dòng thực tế trong các tập có thể không đúng chính xác tỷ lệ 80:20 do chia theo nhóm `track_id`.

## 6. Cài đặt môi trường trên Windows / VS Code

Mở Terminal tại thư mục gốc dự án.

Tạo môi trường ảo nếu chưa có:

```powershell
py -m venv .venv312
```

Kích hoạt môi trường:

```powershell
.\.venv312\Scripts\Activate.ps1
```

Nếu PowerShell chặn kích hoạt:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv312\Scripts\Activate.ps1
```

Cài đặt thư viện:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 7. Chạy toàn bộ pipeline

Từ thư mục gốc `Spotify_Music_Analysis`:

```powershell
python scripts/run_all.py
```

Pipeline lần lượt thực hiện:

1. `scripts/prepare_data.py`
2. `scripts/run_eda.py`
3. `scripts/train_classification.py`
4. `scripts/train_regression.py`
5. `scripts/run_clustering.py`

Có thể chạy riêng từng công đoạn:

```powershell
python scripts/prepare_data.py
python scripts/run_eda.py
python scripts/train_classification.py
python scripts/train_regression.py
python scripts/run_clustering.py
```

## 8. Khởi động Streamlit Dashboard

```powershell
python -m streamlit run dashboard/app.py
```

Dashboard gồm 6 trang:

1. Overview – Tổng quan dữ liệu.
2. Data Quality – Chất lượng dữ liệu.
3. EDA – Phân tích khám phá.
4. Classification – Kết quả phân loại.
5. Regression – Kết quả hồi quy.
6. Clustering – Kết quả phân cụm.

Dừng Dashboard bằng:

```text
Ctrl + C
```

## 9. Cấu trúc thư mục kết quả

| Thư mục | Nội dung |
|---|---|
| `data/raw/` | Dữ liệu gốc |
| `data/processed/` | Dữ liệu sạch, Data Dictionary, Cleaning Report |
| `reports/figures/` | Biểu đồ phân tích và đánh giá |
| `reports/metrics/` | Các bảng chỉ số, báo cáo chia tập và kết quả Cross-Validation |
| `reports/predictions/` | Kết quả dự đoán, phân cụm và phân tích lỗi |
| `models/classification/` | Mô hình phân loại tốt nhất |
| `models/regression/` | Mô hình hồi quy tốt nhất |
| `models/clustering/` | Mô hình K-Means và bộ tiền xử lý |
| `scripts/` | Các script chạy pipeline |
| `src/` | Mã nguồn xử lý dữ liệu, EDA và mô hình |
| `dashboard/` | Ứng dụng Streamlit |

## 10. Lưu ý phương pháp và giới hạn

- Các bước imputation, scaling và encoding của Classification và Regression được đặt trong Pipeline để tránh rò rỉ dữ liệu.
- Chia tập theo nhóm `track_id` nhằm hạn chế cùng một bài hát xuất hiện đồng thời ở Train và Test.
- Clustering được thực hiện trên toàn bộ dữ liệu đã xử lý, không sử dụng quy trình Train/Test như Classification và Regression.
- Popularity có thể thay đổi theo thời điểm thu thập dữ liệu.
- Các bản ghi cùng `track_id` có thể xuất hiện ở nhiều Genre.
- Dataset không có trường ngày/năm phát hành nên không thể kết luận xu hướng Popularity theo thời gian.
- Phân tích dữ liệu quan sát chỉ cho thấy mối liên hệ, không chứng minh quan hệ nhân quả.
- Cần chạy lại pipeline và kiểm tra các file kết quả mới nhất trước khi sử dụng số liệu trong báo cáo.

## 11. Lệnh sử dụng thường xuyên

```powershell
# Kích hoạt môi trường
.\.venv312\Scripts\Activate.ps1

# Chạy toàn bộ pipeline
python scripts/run_all.py

# Khởi động Dashboard
python -m streamlit run dashboard/app.py

# Kiểm tra cú pháp Dashboard
python -m py_compile .\dashboard\app.py
```
# Spotify Audio Features Analysis Dashboard

Dự án phân tích các đặc trưng âm thanh và mức độ phổ biến của bài hát trên Spotify. Dự án triển khai quy trình xử lý dữ liệu, phân tích khám phá (EDA), phân loại (Classification), hồi quy (Regression), phân cụm (Clustering) và trực quan hóa kết quả bằng Streamlit Dashboard.

## 1. Mục tiêu dự án

- Phân tích phân phối các đặc trưng âm thanh của bài hát.
- So sánh mức độ phổ biến giữa các thể loại âm nhạc.
- Phân tích mối liên hệ giữa đặc trưng âm thanh và Popularity.
- Xây dựng mô hình phân loại bài hát phổ biến và không phổ biến.
- Xây dựng mô hình dự đoán điểm Popularity.
- Phân cụm bài hát dựa trên đặc trưng âm thanh.
- Xây dựng Dashboard tương tác để khám phá và trình bày kết quả.

## 2. Dữ liệu và đơn vị quan sát

- File dữ liệu gốc: `data/raw/SpotifyFeatures.csv`.
- File dữ liệu sau xử lý: `data/processed/spotify_clean.csv`.
- Nguồn dữ liệu: [Bổ sung tên tác giả, bộ dữ liệu và URL Kaggle chính xác sau khi xác minh].

**Đơn vị quan sát:** Một bản ghi bài hát – thể loại (track–genre record). Một `track_id` có thể xuất hiện ở nhiều thể loại khác nhau.

Quy tắc xử lý:
- Chỉ loại bỏ các dòng trùng lặp hoàn toàn.
- Không loại bỏ bản ghi chỉ vì trùng `track_id`.
- Loại bỏ bản ghi thiếu `track_id`, Popularity hoặc các đặc trưng âm thanh bắt buộc, ngoại trừ `duration_ms`.
- Các giá trị thiếu trong biến phân loại được thay bằng `Unknown`.
- `duration_ms` được giữ lại nếu thiếu và xử lý bằng Median Imputation trong Pipeline.

**Biến mục tiêu:**
- Regression: `popularity`, giá trị từ 0 đến 100.
- Classification: `popularity_class`, bằng 1 nếu `popularity >= 60`, ngược lại bằng 0.

## 3. Đặc trưng sử dụng

### 3.1. Audio Features

Dự án sử dụng 10 đặc trưng âm thanh:

1. `danceability`
2. `energy`
3. `loudness`
4. `speechiness`
5. `acousticness`
6. `instrumentalness`
7. `liveness`
8. `valence`
9. `tempo`
10. `duration_ms`

### 3.2. Categorical Features

- `genre`
- `key`
- `mode`
- `time_signature`

### 3.3. Metadata

- `track_id`
- `track_name`
- `artist_name`

Metadata được sử dụng để định danh, tra cứu và chia dữ liệu theo nhóm. Không đưa trực tiếp các biến này vào ma trận đặc trưng của mô hình.

### 3.4. Hai cấu hình đặc trưng

| Cấu hình | Đặc trưng đầu vào |
|---|---|
| `audio_only` | 10 Audio Features |
| `audio_categorical` | 10 Audio Features + 4 Categorical Features |

## 4. Phương pháp thực hiện

### 4.1. Tiền xử lý dữ liệu

- Kiểm tra các cột bắt buộc và kiểu dữ liệu.
- Loại bỏ dòng trùng hoàn toàn.
- Kiểm tra giá trị thiếu và miền giá trị.
- Tạo biến `duration_min`.
- Tạo nhãn `popularity_class`.
- Xây dựng Data Dictionary và Cleaning Report.

### 4.2. Exploratory Data Analysis (EDA)

- Thống kê mô tả.
- Phân tích phân phối đặc trưng âm thanh.
- Phân tích tương quan.
- So sánh đặc trưng âm thanh giữa các nhóm Popularity.
- Phân tích Popularity theo Genre.

### 4.3. Classification

Ngưỡng phân loại:
- Popular: `popularity >= 60`.
- Not Popular: `popularity < 60`.

Các mô hình:
- Dummy Classifier.
- Logistic Regression.
- Decision Tree.
- Random Forest.

Quy trình đánh giá:
- Chia Train/Test theo nhóm `track_id` bằng StratifiedGroupKFold.
- Sử dụng 5 folds cho Cross-Validation trên tập Train.
- Chọn mô hình theo F1-score trung bình.
- Huấn luyện lại mô hình tốt nhất trên toàn bộ Train.
- Đánh giá cuối cùng trên Test.

Các chỉ số đánh giá:
- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- PR-AUC.
- Confusion Matrix.

### 4.4. Regression

Biến mục tiêu: `popularity`.

Các mô hình:
- Dummy Regressor.
- Ridge Regression.
- Decision Tree Regressor.
- Random Forest Regressor.

Quy trình đánh giá:
- Chia Train/Test theo nhóm `track_id` bằng GroupShuffleSplit.
- Sử dụng GroupKFold với 5 folds trên Train.
- Chọn mô hình theo MAE trung bình thấp nhất.
- Huấn luyện lại mô hình tốt nhất trên toàn bộ Train.
- Đánh giá cuối cùng trên Test.

Các chỉ số:
- MAE.
- RMSE.
- R².

### 4.5. Clustering

- Thuật toán: K-Means.
- Đầu vào: 10 Audio Features.
- Không sử dụng Popularity làm biến đầu vào phân cụm.
- Tiền xử lý: Median Imputation và StandardScaler.
- Thử nghiệm số cụm K từ 2 đến 8.
- Đánh giá bằng Inertia và Silhouette Score.
- Tính Silhouette trên mẫu tối đa 12.000 bản ghi.
- Chọn K có Silhouette Score cao nhất.
- Sử dụng PCA hai thành phần để trực quan hóa kết quả.

Sau phân cụm, nhóm phân tích quy mô cụm, đặc trưng trung bình, trung vị, Popularity và phân bố Genre.

## 5. Cấu hình thực nghiệm

| Tham số | Giá trị |
|---|---:|
| Random State | 42 |
| Test Size | 0.20 |
| Cross-Validation | 5 folds |
| Classification Threshold | 60 |
| Clustering K | 2–8 |
| Silhouette Sample | Tối đa 12.000 |

Lưu ý: Classification sử dụng StratifiedGroupKFold; Regression sử dụng GroupShuffleSplit và GroupKFold. Số dòng thực tế trong các tập có thể không đúng chính xác tỷ lệ 80:20 do chia theo nhóm `track_id`.

## 6. Cài đặt môi trường trên Windows / VS Code

Mở Terminal tại thư mục gốc dự án.

Tạo môi trường ảo nếu chưa có:

```powershell
py -m venv .venv312
```

Kích hoạt môi trường:

```powershell
.\.venv312\Scripts\Activate.ps1
```

Nếu PowerShell chặn kích hoạt:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv312\Scripts\Activate.ps1
```

Cài đặt thư viện:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 7. Chạy toàn bộ pipeline

Từ thư mục gốc `Spotify_Music_Analysis`:

```powershell
python scripts/run_all.py
```

Pipeline lần lượt thực hiện:

1. `scripts/prepare_data.py`
2. `scripts/run_eda.py`
3. `scripts/train_classification.py`
4. `scripts/train_regression.py`
5. `scripts/run_clustering.py`

Có thể chạy riêng từng công đoạn:

```powershell
python scripts/prepare_data.py
python scripts/run_eda.py
python scripts/train_classification.py
python scripts/train_regression.py
python scripts/run_clustering.py
```

## 8. Khởi động Streamlit Dashboard

```powershell
python -m streamlit run dashboard/app.py
```

Dashboard gồm 6 trang:

1. Overview – Tổng quan dữ liệu.
2. Data Quality – Chất lượng dữ liệu.
3. EDA – Phân tích khám phá.
4. Classification – Kết quả phân loại.
5. Regression – Kết quả hồi quy.
6. Clustering – Kết quả phân cụm.

Dừng Dashboard bằng:

```text
Ctrl + C
```

## 9. Cấu trúc thư mục kết quả

| Thư mục | Nội dung |
|---|---|
| `data/raw/` | Dữ liệu gốc |
| `data/processed/` | Dữ liệu sạch, Data Dictionary, Cleaning Report |
| `reports/figures/` | Biểu đồ phân tích và đánh giá |
| `reports/metrics/` | Các bảng chỉ số, báo cáo chia tập và kết quả Cross-Validation |
| `reports/predictions/` | Kết quả dự đoán, phân cụm và phân tích lỗi |
| `models/classification/` | Mô hình phân loại tốt nhất |
| `models/regression/` | Mô hình hồi quy tốt nhất |
| `models/clustering/` | Mô hình K-Means và bộ tiền xử lý |
| `scripts/` | Các script chạy pipeline |
| `src/` | Mã nguồn xử lý dữ liệu, EDA và mô hình |
| `dashboard/` | Ứng dụng Streamlit |

## 10. Lưu ý phương pháp và giới hạn

- Các bước imputation, scaling và encoding của Classification và Regression được đặt trong Pipeline để tránh rò rỉ dữ liệu.
- Chia tập theo nhóm `track_id` nhằm hạn chế cùng một bài hát xuất hiện đồng thời ở Train và Test.
- Clustering được thực hiện trên toàn bộ dữ liệu đã xử lý, không sử dụng quy trình Train/Test như Classification và Regression.
- Popularity có thể thay đổi theo thời điểm thu thập dữ liệu.
- Các bản ghi cùng `track_id` có thể xuất hiện ở nhiều Genre.
- Dataset không có trường ngày/năm phát hành nên không thể kết luận xu hướng Popularity theo thời gian.
- Phân tích dữ liệu quan sát chỉ cho thấy mối liên hệ, không chứng minh quan hệ nhân quả.
- Cần chạy lại pipeline và kiểm tra các file kết quả mới nhất trước khi sử dụng số liệu trong báo cáo.

## 11. Lệnh sử dụng thường xuyên

```powershell
# Kích hoạt môi trường
.\.venv312\Scripts\Activate.ps1

# Chạy toàn bộ pipeline
python scripts/run_all.py

# Khởi động Dashboard
python -m streamlit run dashboard/app.py

# Kiểm tra cú pháp Dashboard
python -m py_compile .\dashboard\app.py
```
