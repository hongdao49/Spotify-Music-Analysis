
import sys
from pathlib import Path

# Thêm thư mục gốc dự án vào Python path
sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
)

from src.data.loader import load_clean_data
from src.models.classification import train_classifiers


if __name__ == "__main__":

    # Đọc dữ liệu đã làm sạch
    df = load_clean_data()

    # Huấn luyện và đánh giá mô hình
    cv_summary, final_metrics = train_classifiers(df)

    print("\n===== CROSS-VALIDATION SUMMARY =====")
    print(cv_summary.to_string(index=False))

    print("\n===== FINAL TEST METRICS =====")
    print(final_metrics.to_string(index=False))

    print("\nClassification training completed successfully.")
