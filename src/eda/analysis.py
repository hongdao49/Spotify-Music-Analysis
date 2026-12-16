from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import StandardScaler

from src.config import (
    AUDIO_FEATURES,
    FIGURES_DIR,
    METRICS_DIR,
    CLASSIFICATION_THRESHOLD,
)

sns.set_theme(style="whitegrid", context="notebook")


def _save_figure(fig, filename: str) -> None:
    """Lưu biểu đồ vào FIGURES_DIR và đóng figure sau khi lưu."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / filename,
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)


def _validate_columns(df: pd.DataFrame) -> None:
    """Kiểm tra các cột bắt buộc trước khi thực hiện EDA."""
    required = [
        *AUDIO_FEATURES,
        "popularity",
        "genre",
    ]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(
            f"Thiếu các cột cần thiết cho EDA: {missing}"
        )

    if df.empty:
        raise ValueError("DataFrame đầu vào không có bản ghi nào.")

    non_numeric = [
        col
        for col in [*AUDIO_FEATURES, "popularity"]
        if not pd.api.types.is_numeric_dtype(df[col])
    ]

    if non_numeric:
        raise TypeError(
            f"Các cột sau phải có kiểu dữ liệu số: {non_numeric}"
        )


def save_eda_outputs(df: pd.DataFrame) -> pd.DataFrame:
    """
    Thực hiện phân tích khám phá dữ liệu Spotify.

    Đầu vào:
        df: DataFrame đã được làm sạch.

    Đầu ra:
        - Các biểu đồ PNG trong FIGURES_DIR.
        - Các bảng thống kê CSV trong METRICS_DIR.
        - Trả về bảng thống kê mô tả (index là tên đặc trưng).
    """
    _validate_columns(df)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    data = df.copy()

    # Chuẩn hóa kiểu dữ liệu số để bảo đảm phép tính EDA nhất quán.
    numeric_columns = [*AUDIO_FEATURES, "popularity"]
    for col in numeric_columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    # =====================================================
    # 1. DESCRIPTIVE STATISTICS
    # =====================================================

    summary = data[numeric_columns].describe().T

    summary["missing"] = data[numeric_columns].isna().sum()
    summary["missing_rate"] = (
        summary["missing"] / len(data) * 100
    )

    # Lưu tên đặc trưng thành cột riêng, tránh sinh cột Unnamed: 0.
    summary_output = (
        summary.rename_axis("feature")
        .reset_index()
    )

    summary_output.to_csv(
        METRICS_DIR / "descriptive_statistics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # =====================================================
    # 2. POPULARITY DISTRIBUTION
    # =====================================================

    popularity_values = data["popularity"].dropna()

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.hist(
        popularity_values,
        bins=30,
        edgecolor="black",
        alpha=0.8,
    )

    ax.axvline(
        CLASSIFICATION_THRESHOLD,
        linestyle="--",
        linewidth=2,
        label=f"Threshold = {CLASSIFICATION_THRESHOLD}",
    )

    ax.set_title("Phân phối điểm Popularity")
    ax.set_xlabel("Popularity")
    ax.set_ylabel("Số bản ghi")
    ax.legend()

    _save_figure(fig, "popularity_distribution.png")

    # =====================================================
    # 3. AUDIO FEATURE DISTRIBUTIONS
    # =====================================================

    feature_count = len(AUDIO_FEATURES)

    fig, axes = plt.subplots(
        nrows=5,
        ncols=2,
        figsize=(14, 18),
    )

    axes = axes.flatten()

    for ax, col in zip(axes, AUDIO_FEATURES):
        sns.histplot(
            data=data,
            x=col,
            bins=35,
            kde=True,
            ax=ax,
        )

        ax.set_title(f"Phân phối {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Số bản ghi")

    for ax in axes[feature_count:]:
        ax.set_visible(False)

    _save_figure(fig, "audio_features_distributions.png")

    # =====================================================
    # 4. AUDIO FEATURE BOXPLOTS
    # =====================================================

    # Mỗi đặc trưng có một trục riêng để tránh khác biệt thang đo
    # (ví dụ loudness, duration_ms và các biến nằm trong khoảng 0-1).
    fig, axes = plt.subplots(
        nrows=5,
        ncols=2,
        figsize=(14, 18),
    )

    axes = axes.flatten()

    for ax, col in zip(axes, AUDIO_FEATURES):
        sns.boxplot(
            data=data,
            x=col,
            ax=ax,
        )

        ax.set_title(f"Boxplot {col}")
        ax.set_xlabel(col)

    for ax in axes[feature_count:]:
        ax.set_visible(False)

    _save_figure(fig, "audio_features_boxplots.png")

    # =====================================================
    # 5. CORRELATION HEATMAP
    # =====================================================

    corr = data[
        [*AUDIO_FEATURES, "popularity"]
    ].corr(numeric_only=True)

    corr.to_csv(
    METRICS_DIR / "correlation_matrix.csv",
    index=True,
    index_label="feature",
    encoding="utf-8-sig",
)

    fig, ax = plt.subplots(figsize=(12, 9))

    sns.heatmap(
        corr,
        cmap="coolwarm",
        center=0,
        annot=True,
        fmt=".2f",
        square=True,
        ax=ax,
    )

    ax.set_title(
        "Ma trận tương quan giữa Audio Features và Popularity"
    )

    _save_figure(fig, "correlation_heatmap.png")

    # =====================================================
    # 6. TOP GENRES BY RECORD COUNT
    # =====================================================

    top_count = (
        data["genre"]
        .dropna()
        .value_counts()
        .head(15)
        .sort_values()
    )

    top_count.to_csv(
        METRICS_DIR / "top_genres_by_count.csv",
        encoding="utf-8-sig",
    )

    fig, ax = plt.subplots(figsize=(10, 7))

    top_count.plot(
        kind="barh",
        ax=ax,
    )

    ax.set_title("15 thể loại có nhiều bản ghi nhất")
    ax.set_xlabel("Số bản ghi")
    ax.set_ylabel("Thể loại")

    _save_figure(fig, "top_genres_by_count.png")

    # =====================================================
    # 7. TOP GENRES BY MEAN POPULARITY
    # =====================================================

    genre_stats = (
        data.dropna(subset=["genre", "popularity"])
        .groupby("genre")["popularity"]
        .agg(["mean", "median", "count"])
        .sort_values("mean", ascending=False)
    )

    genre_stats.to_csv(
        METRICS_DIR / "genre_popularity_statistics.csv",
        encoding="utf-8-sig",
    )

    # Chỉ giữ các thể loại có ít nhất 30 bản ghi để hạn chế
    # việc xếp hạng bị chi phối bởi nhóm có quá ít quan sát.
    eligible_genres = genre_stats[
        genre_stats["count"] >= 30
    ]

    top_genre_popularity = (
        eligible_genres
        .head(15)["mean"]
        .sort_values()
    )

    fig, ax = plt.subplots(figsize=(10, 7))

    top_genre_popularity.plot(
        kind="barh",
        ax=ax,
    )

    ax.set_title(
        "15 thể loại có Popularity trung bình cao nhất "
        "(tối thiểu 30 bản ghi)"
    )

    ax.set_xlabel("Popularity trung bình")
    ax.set_ylabel("Thể loại")

    _save_figure(fig, "top_genres_by_popularity.png")

    # =====================================================
    # 8. POPULAR VS LESS POPULAR
    # =====================================================

    data["popularity_group"] = (
        data["popularity"] >= CLASSIFICATION_THRESHOLD
    ).map({
        True: "Popular",
        False: "Less Popular",
    })

    group_stats = (
        data.groupby("popularity_group")[AUDIO_FEATURES]
        .mean()
        .T
    )

    # Lưu giá trị trung bình gốc để có thể diễn giải theo đơn vị
    # thực tế của từng đặc trưng.
    group_stats.to_csv(
        METRICS_DIR / "audio_features_by_popularity_group.csv",
        encoding="utf-8-sig",
    )

    
    # Chuẩn hóa theo trung bình và độ lệch chuẩn của toàn bộ dữ liệu.
    # Không chuẩn hóa chỉ dựa trên hai giá trị trung bình của hai nhóm.
    if not group_stats.empty and group_stats.notna().any().any():
        scaler = StandardScaler()

        scaler.fit(data[AUDIO_FEATURES].dropna())

        scaled_values = scaler.transform(group_stats)

        group_stats_scaled = pd.DataFrame(
            scaled_values,
            index=group_stats.index,
            columns=group_stats.columns,
        )

        fig, ax = plt.subplots(figsize=(13, 7))

        group_stats_scaled.plot(
            kind="bar",
            ax=ax,
        )

        ax.set_title(
            "So sánh đặc trưng âm thanh giữa hai nhóm Popularity "
            "(chuẩn hóa Z-score)"
        )

        ax.set_xlabel("Nhóm Popularity")
        ax.set_ylabel("Giá trị trung bình chuẩn hóa (Z-score)")
        ax.tick_params(axis="x", rotation=0)
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.legend(title="Đặc trưng âm thanh")

        _save_figure(
            fig,
            "audio_features_by_popularity_group.png",
        )


    # =====================================================
    # 9. SUMMARY REPORT
    # =====================================================

    popular_mask = (
        data["popularity"] >= CLASSIFICATION_THRESHOLD
    )
    less_popular_mask = (
        data["popularity"] < CLASSIFICATION_THRESHOLD
    )

    report = pd.DataFrame({
        "metric": [
            "total_records",
            "unique_track_id",
            "unique_genres",
            "mean_popularity",
            "median_popularity",
            "popular_records",
            "less_popular_records",
            "popular_rate_percent",
        ],
        "value": [
            len(data),
            (
                data["track_id"].nunique()
                if "track_id" in data.columns
                else None
            ),
            data["genre"].nunique(),
            data["popularity"].mean(),
            data["popularity"].median(),
            int(popular_mask.sum()),
            int(less_popular_mask.sum()),
            popular_mask.mean() * 100,
        ],
    })

    report.to_csv(
        METRICS_DIR / "eda_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return summary