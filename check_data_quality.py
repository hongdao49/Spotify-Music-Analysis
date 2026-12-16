
import pandas as pd
from pathlib import Path

# Đọc dữ liệu gốc
file_path = Path("data/raw/SpotifyFeatures.csv")
df = pd.read_csv(file_path)

print("\n===== 1. KÍCH THƯỚC DỮ LIỆU =====")
print("Số dòng:", len(df))
print("Số cột:", len(df.columns))

print("\n===== 2. KIỂU DỮ LIỆU =====")
print(df.dtypes)

print("\n===== 3. GIÁ TRỊ THIẾU =====")
print(df.isnull().sum())

print("\n===== 4. DÒNG TRÙNG HOÀN TOÀN =====")
print("Số dòng trùng:", df.duplicated().sum())

print("\n===== 5. TRACK_ID =====")
if "track_id" in df.columns:
    print("Số track_id duy nhất:", df["track_id"].nunique())
    print("Số dòng thuộc track_id lặp:",
          df.duplicated(subset=["track_id"], keep=False).sum())

print("\n===== 6. POPULARITY THEO TRACK_ID =====")
if {"track_id", "popularity"}.issubset(df.columns):
    popularity_counts = (
        df.groupby("track_id")["popularity"].nunique()
    )
    print("Số track_id có nhiều giá trị popularity:",
          (popularity_counts > 1).sum())

print("\n===== 7. GENRE THEO TRACK_ID =====")
if {"track_id", "genre"}.issubset(df.columns):
    genre_counts = df.groupby("track_id")["genre"].nunique()
    print("Số track_id thuộc nhiều genre:",
          (genre_counts > 1).sum())

print("\n===== 8. THỐNG KÊ DỮ LIỆU SỐ =====")
print(df.describe().T)

print("\n===== HOÀN TẤT KIỂM TRA =====")

print("\n===== 9. KIỂM TRA POPULARITY THEO NHÓM =====")

df["popularity_class"] = (
    df["popularity"] >= 60
).astype(int)

group_check = df.groupby("track_id").agg(
    popularity_min=("popularity", "min"),
    popularity_max=("popularity", "max"),
    popularity_unique=("popularity", "nunique"),
    label_unique=("popularity_class", "nunique"),
    genre_unique=("genre", "nunique"),
    record_count=("track_id", "size")
)

print("Track_id có Popularity khác nhau:",
      (group_check["popularity_unique"] > 1).sum())

print("Track_id có nhãn Popularity khác nhau:",
      (group_check["label_unique"] > 1).sum())

print("Track_id có nhiều Genre:",
      (group_check["genre_unique"] > 1).sum())

print("\n===== 10. VÍ DỤ TRACK_ID CÓ NHÃN KHÁC NHAU =====")

conflicting_ids = group_check[
    group_check["label_unique"] > 1
].head(10).index

print(
    df[df["track_id"].isin(conflicting_ids)][
        ["track_id", "track_name", "genre", "popularity"]
    ].sort_values("track_id").to_string(index=False)
)

print("\n===== 11. KIỂM TRA MIỀN GIÁ TRỊ =====")

numeric_columns = [
    "popularity",
    "acousticness",
    "danceability",
    "duration_ms",
    "energy",
    "instrumentalness",
    "liveness",
    "loudness",
    "speechiness",
    "tempo",
    "valence"
]

print(df[numeric_columns].agg(["min", "max"]).T)

print("\n===== 12. KIỂM TRA DURATION =====")

print("Số bài có thời lượng trên 10 phút:",
      (df["duration_ms"] > 600000).sum())

print("Số bài có thời lượng trên 30 phút:",
      (df["duration_ms"] > 1800000).sum())

print("Số bài có thời lượng trên 60 phút:",
      (df["duration_ms"] > 3600000).sum())

print("\n===== HOÀN TẤT KIỂM TRA CHI TIẾT =====")
