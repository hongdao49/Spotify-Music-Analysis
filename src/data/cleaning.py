
import pandas as pd

from src.config import AUDIO_FEATURES


# Các cột bắt buộc theo thiết kế nghiên cứu
CATEGORICAL_FEATURES = [
    "genre",
    "key",
    "mode",
    "time_signature",
]

METADATA_COLUMNS = [
    "artist_name",
    "track_name",
    "track_id",
]

REQUIRED_COLUMNS = [
    *CATEGORICAL_FEATURES,
    *METADATA_COLUMNS,
    "popularity",
    "duration_ms",
    *AUDIO_FEATURES,
]

NUMERIC_COLUMNS = [
    "popularity",
    "duration_ms",
    *AUDIO_FEATURES,
]


# Mô tả các biến trong bộ dữ liệu
COLUMN_DESCRIPTIONS = {
    "genre": "Thể loại âm nhạc của bản ghi bài hát.",
    "artist_name": "Tên nghệ sĩ hoặc nhóm nghệ sĩ.",
    "track_name": "Tên bài hát; giá trị thiếu được thay bằng Unknown.",
    "track_id": (
        "Mã định danh bài hát. Có thể xuất hiện ở nhiều thể loại; "
        "được sử dụng để nhóm khi chia train/test."
    ),
    "popularity": (
        "Điểm phổ biến từ 0 đến 100. "
        "Là biến mục tiêu của Regression và cơ sở tạo nhãn Classification."
    ),
    "acousticness": (
        "Mức độ tin cậy bài hát có đặc tính acoustic, trong khoảng 0–1."
    ),
    "danceability": (
        "Mức độ phù hợp của bài hát với hoạt động nhảy, trong khoảng 0–1."
    ),
    "duration_ms": "Thời lượng bài hát tính bằng mili giây.",
    "duration_min": (
        "Thời lượng bài hát tính bằng phút, được chuyển đổi từ duration_ms."
    ),
    "energy": "Mức năng lượng của bài hát, trong khoảng 0–1.",
    "instrumentalness": (
        "Mức độ dự đoán bài hát không có giọng hát, trong khoảng 0–1."
    ),
    "key": "Tông nhạc được biểu diễn dưới dạng phân loại.",
    "liveness": (
        "Khả năng bản ghi được thực hiện trực tiếp, trong khoảng 0–1."
    ),
    "loudness": "Độ lớn âm thanh trung bình, tính bằng decibel (dB).",
    "mode": "Chế độ âm nhạc trưởng hoặc thứ.",
    "speechiness": (
        "Mức độ hiện diện của lời nói trong bản ghi, trong khoảng 0–1."
    ),
    "tempo": "Tốc độ nhịp điệu của bài hát, tính bằng BPM.",
    "time_signature": "Nhịp phách của bài hát, biểu diễn dưới dạng phân loại.",
    "valence": (
        "Mức độ tích cực về mặt cảm xúc của bài hát, trong khoảng 0–1."
    ),
    "popularity_class": (
        "Nhãn nhị phân: 1 nếu popularity >= 60; ngược lại bằng 0."
    ),
}


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Làm sạch dữ liệu Spotify.

    Nguyên tắc:
    - Chỉ xóa các dòng trùng hoàn toàn.
    - Giữ các bản ghi có cùng track_id nhưng khác genre.
    - Không tự ý thay đổi giá trị popularity.
    - Không tạo nhóm track_id giả từ giá trị thiếu.
    - Giữ lại duration_ms thiếu để pipeline có thể impute.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    # 1. Kiểm tra các cột bắt buộc
    missing_columns = sorted(
        set(REQUIRED_COLUMNS) - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {missing_columns}"
        )

    result = df.copy()

    # 2. Loại bỏ dòng trùng hoàn toàn
    before_dedup = len(result)

    result = result.drop_duplicates().copy()

    removed_duplicates = before_dedup - len(result)

    # 3. Chuyển các cột số về dạng numeric
    for col in NUMERIC_COLUMNS:
        result[col] = pd.to_numeric(
            result[col],
            errors="coerce"
        )

    # 4. Không thể chia nhóm an toàn nếu thiếu track_id
    result = result.dropna(subset=["track_id"]).copy()

    result["track_id"] = result["track_id"].astype("string").str.strip()

    invalid_track_id = (
        result["track_id"].isna()
        | result["track_id"].eq("")
    )

    result = result.loc[~invalid_track_id].copy()

    # 5. Xử lý các trường metadata và categorical
    text_columns = [
        "genre",
        "artist_name",
        "track_name",
        "key",
        "mode",
        "time_signature",
    ]

    for col in text_columns:
        result[col] = (
            result[col]
            .astype("string")
            .str.strip()
            .fillna("Unknown")
        )

        result.loc[result[col].eq(""), col] = "Unknown"

    # 6. Loại các dòng không có target hoặc audio features cốt lõi
    required_numeric = [
    "popularity",
    *[
        col for col in AUDIO_FEATURES
        if col != "duration_ms"
    ],
]

    before_missing = len(result)

    result = result.dropna(
        subset=required_numeric
    ).copy()

    removed_missing = before_missing - len(result)

    # 7. Kiểm tra miền giá trị Popularity
    invalid_popularity = (
        (result["popularity"] < 0)
        | (result["popularity"] > 100)
    )

    if invalid_popularity.any():
        count = int(invalid_popularity.sum())

        raise ValueError(
            f"Found {count} records with popularity outside 0–100. "
            "Inspect the raw data before deciding how to handle them."
        )

    # 8. Kiểm tra các đặc trưng âm thanh có miền 0–1
    bounded_features = [
        col for col in AUDIO_FEATURES
        if col in {
            "acousticness",
            "danceability",
            "energy",
            "instrumentalness",
            "liveness",
            "speechiness",
            "valence",
        }
    ]

    for col in bounded_features:
        invalid = (
            (result[col] < 0)
            | (result[col] > 1)
        )

        if invalid.any():
            count = int(invalid.sum())

            raise ValueError(
                f"Found {count} invalid values in {col}. "
                "Inspect the raw data before cleaning."
            )

    # 9. Kiểm tra duration và tempo
    for col in ["duration_ms", "tempo"]:
        invalid = result[col].notna() & (result[col] <= 0)

        if invalid.any():
            count = int(invalid.sum())

            raise ValueError(
                f"Found {count} non-positive values in {col}."
            )

    # 10. Tạo biến dẫn xuất
    result["duration_min"] = (
        result["duration_ms"] / 60000
    )

    result["popularity_class"] = (
        result["popularity"] >= 60
    ).astype("int8")

    # 11. Đưa về index liên tục
    result = result.reset_index(drop=True)

    # 12. Lưu thông tin kiểm tra để phục vụ báo cáo
    result.attrs["cleaning_report"] = {
        "rows_before": int(len(df)),
        "rows_after": int(len(result)),
        "removed_exact_duplicates": int(removed_duplicates),
        "removed_missing_target_or_audio": int(removed_missing),
        "unique_track_id": int(result["track_id"].nunique()),
        "remaining_missing": int(result.isna().sum().sum()),
    }

    return result


def build_data_dictionary(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Tạo từ điển dữ liệu từ DataFrame sau xử lý.
    """

    rows = []

    for col in df.columns:
        rows.append({
            "column": col,
            "dtype": str(df[col].dtype),
            "missing": int(df[col].isna().sum()),
            "unique": int(df[col].nunique(dropna=True)),
            "description": COLUMN_DESCRIPTIONS.get(
                col,
                "Chưa có mô tả; cần kiểm tra nguồn dữ liệu."
            ),
        })

    return pd.DataFrame(rows)
