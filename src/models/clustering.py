
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA

from src.config import (
    AUDIO_FEATURES,
    RANDOM_STATE,
    CLUSTER_MODEL_PATH,
    METRICS_DIR,
    PREDICTIONS_DIR,
    FIGURES_DIR,
)


def run_clustering(df: pd.DataFrame, k_values=range(2, 9)):
    """Thực hiện K-Means, đánh giá số cụm và phân tích đặc điểm cụm."""

    required_columns = (
        list(AUDIO_FEATURES)
        + ["track_id", "track_name", "genre", "popularity"]
    )

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Thiếu các cột dữ liệu: {missing_columns}"
        )

    if len(df) < 3:
        raise ValueError("Không đủ dữ liệu để thực hiện phân cụm.")

    if df[AUDIO_FEATURES].isna().all().any():
        raise ValueError("Có đặc trưng âm thanh bị thiếu toàn bộ dữ liệu.")

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    CLUSTER_MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    data = df.copy()

    # Không dùng Popularity làm đầu vào K-Means.
    X = data[list(AUDIO_FEATURES)]

    prep = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    X_scaled = prep.fit_transform(X)

    # Chọn mẫu cố định để tính Silhouette.
    rng = np.random.RandomState(RANDOM_STATE)
    sample_size = min(12000, len(X_scaled))

    sample_idx = rng.choice(
        len(X_scaled),
        size=sample_size,
        replace=False,
    )

    sample_data = X_scaled[sample_idx]

    valid_k_values = [
        int(k) for k in k_values
        if 2 <= int(k) < len(data)
        and int(k) < sample_size
    ]

    if not valid_k_values:
        raise ValueError("Không có giá trị K hợp lệ.")

    rows = []

    for k in valid_k_values:

        print(f"Evaluating K-Means with K={k}")

        model = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=RANDOM_STATE,
        )

        labels = model.fit_predict(X_scaled)

        sample_labels = labels[sample_idx]

        sil = silhouette_score(
            sample_data,
            sample_labels,
        )

        rows.append({
            "k": k,
            "inertia": model.inertia_,
            "silhouette": sil,
        })

    scores = pd.DataFrame(rows)

    # Chọn K có Silhouette Score cao nhất.
    best_k = int(
        scores.loc[scores["silhouette"].idxmax(), "k"]
    )

    print(f"\nBest K: {best_k}")

    final_model = KMeans(
        n_clusters=best_k,
        n_init=10,
        random_state=RANDOM_STATE,
    )

    labels = final_model.fit_predict(X_scaled)

    result = data.copy()
    result["cluster"] = labels

    # Thống kê đặc điểm từng cụm.
    profile = (
        result.groupby("cluster")[AUDIO_FEATURES + ["popularity"]]
        .mean()
        .round(4)
    )

    sizes = (
        result["cluster"]
        .value_counts()
        .sort_index()
        .rename("records")
    )

    profile = profile.join(sizes)

    profile["percentage"] = (
        profile["records"] / len(result) * 100
    ).round(2)

    # Tính trung vị để hỗ trợ phân tích cụm.
    median_profile = (
        result.groupby("cluster")[AUDIO_FEATURES + ["popularity"]]
        .median()
        .round(4)
    )

    # Phân bố thể loại theo cụm.
    genre_profile = pd.crosstab(
        result["cluster"],
        result["genre"],
        normalize="index",
    ).mul(100).round(2)

    # Elbow chart.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        scores["k"],
        scores["inertia"],
        marker="o",
    )
    ax.set_title("Elbow Method - K-Means")
    ax.set_xlabel("Number of clusters (K)")
    ax.set_ylabel("Inertia")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "clustering_elbow.png",
        dpi=160,
    )
    plt.close(fig)

    # Silhouette chart.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        scores["k"],
        scores["silhouette"],
        marker="o",
    )
    ax.axvline(
        best_k,
        linestyle="--",
        label=f"Best K = {best_k}",
    )
    ax.set_title("Silhouette Score by K")
    ax.set_xlabel("Number of clusters (K)")
    ax.set_ylabel("Silhouette Score")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "clustering_silhouette.png",
        dpi=160,
    )
    plt.close(fig)

    # PCA 2 chiều để trực quan hóa.
    pca = PCA(
        n_components=2,
        random_state=RANDOM_STATE,
    )

    X_pca = pca.fit_transform(X_scaled)

    pca_df = pd.DataFrame({
        "PC1": X_pca[:, 0],
        "PC2": X_pca[:, 1],
        "cluster": labels,
    })

    # Lấy mẫu để vẽ biểu đồ dễ quan sát.
    plot_idx = rng.choice(
        len(pca_df),
        size=min(15000, len(pca_df)),
        replace=False,
    )

    plot_data = pca_df.iloc[plot_idx]

    fig, ax = plt.subplots(figsize=(9, 7))

    scatter = ax.scatter(
        plot_data["PC1"],
        plot_data["PC2"],
        c=plot_data["cluster"],
        cmap="tab10",
        s=8,
        alpha=0.55,
    )

    ax.set_title(
        f"K-Means Clusters Visualized by PCA (K={best_k})"
    )
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.legend(
        *scatter.legend_elements(),
        title="Cluster",
    )

    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "clustering_pca.png",
        dpi=160,
    )
    plt.close(fig)

    # Lưu bảng kết quả.
    scores.to_csv(
        METRICS_DIR / "clustering_scores.csv",
        index=False,
        encoding="utf-8-sig",
    )

    profile.to_csv(
        METRICS_DIR / "cluster_profiles.csv",
        encoding="utf-8-sig",
    )

    median_profile.to_csv(
        METRICS_DIR / "cluster_median_profiles.csv",
        encoding="utf-8-sig",
    )

    genre_profile.to_csv(
        METRICS_DIR / "cluster_genre_distribution.csv",
        encoding="utf-8-sig",
    )

    pca_df.to_csv(
        PREDICTIONS_DIR / "cluster_pca_coordinates.csv",
        index=False,
        encoding="utf-8-sig",
    )

    result[
        ["track_id", "track_name", "genre", "popularity", "cluster"]
    ].to_csv(
        PREDICTIONS_DIR / "cluster_assignments.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Lưu mô hình và bộ tiền xử lý.
    joblib.dump(
        {
            "preprocessor": prep,
            "model": final_model,
            "features": AUDIO_FEATURES,
            "k": best_k,
            "pca": pca,
        },
        CLUSTER_MODEL_PATH,
    )

    print("\n===== CLUSTERING RESULTS =====")
    print(scores.to_string(index=False))
    print("\nCluster profiles:")
    print(profile.to_string())
    print("\nPCA explained variance ratio:")
    print(pca.explained_variance_ratio_)
    print(
        "Total explained variance:",
        round(pca.explained_variance_ratio_.sum(), 4),
    )

    return scores, profile, best_k
