
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.metrics import (
    roc_curve,
    precision_recall_curve,
    auc,
)

from src.config import (
    AUDIO_FEATURES,
    CLASSIFICATION_THRESHOLD,
    METRICS_DIR,
    FIGURES_DIR,
    PREDICTIONS_DIR,
)
from src.data.loader import load_clean_data


# ============================================================
# 1. PAGE CONFIGURATION & THEME
# ============================================================

st.set_page_config(
    page_title="Spotify Music Analytics",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

GREEN = "#1DB954"
GREEN_LIGHT = "#1ED760"
BG = "#0B0B0B"
SIDEBAR = "#080808"
CARD = "#181818"
CARD_HOVER = "#242424"
TEXT = "#F5F5F5"
MUTED = "#B3B3B3"
BORDER = "#292929"
BLUE = "#5B9BD5"
YELLOW = "#F4B942"


st.markdown(
    """
    <style>
    @import url(
        'https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap'
    );

    :root {
        --green: #1DB954;
        --green-light: #1ED760;
        --background: #0B0B0B;
        --sidebar: #080808;
        --card: #181818;
        --card-hover: #242424;
        --text: #F5F5F5;
        --muted: #B3B3B3;
        --border: #292929;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif !important;
    }

    .stApp {
        background: var(--background);
        color: var(--text);
    }

    [data-testid="stHeader"] {
        background: rgba(11, 11, 11, 0.96);
    }

    [data-testid="stSidebar"] {
        background: var(--sidebar);
        border-right: 1px solid var(--border);
    }

    [data-testid="stSidebar"] * {
        font-family: 'DM Sans', sans-serif;
    }

    .block-container {
        max-width: 1500px;
        padding-top: 2.1rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3, h4 {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-weight: 700 !important;
        color: var(--text) !important;
        letter-spacing: -0.7px;
    }

    h1 {
        font-size: 2.35rem !important;
        letter-spacing: -1.4px;
    }

    h2 {
        font-size: 1.55rem !important;
    }

    h3 {
        font-size: 1.18rem !important;
    }

    p, label {
        font-family: 'DM Sans', sans-serif !important;
    }

    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #202020, #151515);
        border: 1px solid #303030;
        border-radius: 16px;
        padding: 19px;
        transition: all 0.2s ease;
    }

    [data-testid="stMetric"]:hover {
        background: var(--card-hover);
        border-color: #444444;
        transform: translateY(-2px);
    }

    [data-testid="stMetricLabel"] {
        color: var(--muted) !important;
        font-size: 0.88rem;
        font-weight: 500;
    }

    [data-testid="stMetricValue"] {
        color: var(--green) !important;
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-weight: 700;
        letter-spacing: -1px;
    }

    [data-testid="stSidebar"] [role="radiogroup"] {
        gap: 7px;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label {
        border-radius: 10px;
        padding: 8px 10px;
        transition: background 0.2s ease;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: #202020;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label p {
        font-size: 0.94rem;
        font-weight: 600;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: #193322;
        color: var(--green);
    }

    div[data-baseweb="select"] > div {
        background-color: #202020;
        border-color: #353535;
        border-radius: 10px;
    }

    div.stButton > button {
        background: var(--green);
        color: #000000;
        border: none;
        border-radius: 30px;
        font-weight: 700;
        transition: all 0.2s ease;
    }

    div.stButton > button:hover {
        background: var(--green-light);
        color: #000000;
        transform: scale(1.02);
    }

    hr {
        border-color: var(--border);
        margin-top: 1.5rem;
        margin-bottom: 1.5rem;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 12px;
        overflow: hidden;
    }

    [data-testid="stImage"] img {
        border-radius: 12px;
    }

    .spotify-brand {
        display: block;
        width: 100%;
        color: #1ED760 !important;
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-size: 32px !important;
        font-weight: 800 !important;
        line-height: 1.5 !important;
        letter-spacing: -1.5px;
        white-space: nowrap;
        padding: 0;
        margin: 0;
    }

    .spotify-tagline {
        display: block;
        width: 100%;
        color: #E5E5E5 !important;
        font-family: 'DM Sans', sans-serif !important;
        font-size: 10px !important;
        font-weight: 700 !important;
        letter-spacing: 3.5px;
        line-height: 1.8;
        margin-top: 5px;
        padding-bottom: 5px;
        white-space: nowrap;
    }

    [data-testid="stSidebar"] .stMarkdown,
    [data-testid="stSidebar"] .stMarkdown p,
    [data-testid="stSidebar"] .stMarkdown span,
    [data-testid="stSidebar"] .stMarkdown div,
    [data-testid="stSidebar"] .stCaption,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] small {
        color: #FFFFFF !important;
    }

    [data-testid="stSidebar"] .stCaption,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #D0D0D0 !important;
        font-weight: 700 !important;
        letter-spacing: 0.5px;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label p {
        color: #FFFFFF !important;
        font-size: 14px;
        font-weight: 600;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: #202020 !important;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: #193322 !important;
        border-radius: 10px;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
        color: #1ED760 !important;
        font-weight: 700 !important;
    }

    .section-label {
        color: #1DB954;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 2px;
        margin-bottom: 5px;
    }

    .page-description {
        color: #B3B3B3;
        font-size: 15px;
        margin-top: -10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 2. DATA ACCESS
# ============================================================

@st.cache_data
def get_data():
    return load_clean_data()


@st.cache_data
def read_csv(path_string):
    path = Path(path_string)

    if not path.exists():
        return None

    try:
        return pd.read_csv(path)
    except Exception as exc:
        st.warning(f"Không thể đọc {path.name}: {exc}")
        return None


def load_metric(filename):
    return read_csv(str(METRICS_DIR / filename))


def load_prediction(filename):
    return read_csv(str(PREDICTIONS_DIR / filename))


def show_table(data, height=350):
    if data is not None and not data.empty:
        st.dataframe(
            data,
            use_container_width=True,
            height=height,
            hide_index=True,
        )
    else:
        st.info("Không có dữ liệu để hiển thị.")


def metric_card(label, value):
    st.metric(label, value)


def page_header(title, subtitle):
    st.markdown(
        '<div class="section-label">SPOTIFY MUSIC ANALYTICS</div>',
        unsafe_allow_html=True,
    )
    st.title(title)
    st.markdown(
        f'<div class="page-description">{subtitle}</div>',
        unsafe_allow_html=True,
    )
    st.divider()


def dark_chart(fig, height=400):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor=CARD,
        plot_bgcolor=CARD,
        font=dict(
            family="DM Sans, sans-serif",
            color=TEXT,
            size=12,
        ),
        margin=dict(l=35, r=25, t=55, b=40),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=TEXT),
        ),
        title_font=dict(
            family="Plus Jakarta Sans, sans-serif",
            size=17,
            color=TEXT,
        ),
    )

    fig.update_xaxes(
        gridcolor="#303030",
        zerolinecolor="#555555",
    )

    fig.update_yaxes(
        gridcolor="#303030",
        zerolinecolor="#555555",
    )

    return fig


def show_chart(fig, height=400):
    st.plotly_chart(
        dark_chart(fig, height),
        use_container_width=True,
        config={"displaylogo": False},
    )


def show_image(filename, caption=None):
    path = FIGURES_DIR / filename

    if path.exists():
        st.image(
            str(path),
            caption=caption,
            use_container_width=True,
        )
    else:
        st.warning(f"Không tìm thấy biểu đồ: {filename}")


def add_kpi_row(items):
    columns = st.columns(len(items))

    for col, (label, value) in zip(columns, items):
        with col:
            metric_card(label, value)


def format_number(value, digits=4):
    try:
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def format_count(value):
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return str(value)


def require_columns(data, columns, description):
    if data is None:
        st.error(f"Không tìm thấy dữ liệu: {description}.")
        return False

    missing = [col for col in columns if col not in data.columns]

    if missing:
        st.error(
            f"{description} thiếu các cột bắt buộc: {missing}"
        )
        return False

    return True


# ============================================================
# 3. LOAD DATA
# ============================================================

try:
    df = get_data()
except Exception as exc:
    st.error(f"Không thể tải dữ liệu: {exc}")
    st.stop()

if df is None or df.empty:
    st.error("Bộ dữ liệu không có bản ghi.")
    st.stop()

required_columns = [
    "track_id",
    "track_name",
    "artist_name",
    "genre",
    "popularity",
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    st.error(f"Thiếu các cột: {missing_columns}")
    st.stop()


# ============================================================
# 4. SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div style="
            display: block;
            width: 100%;
            padding: 12px 0 24px 0;
            margin: 0;
            box-sizing: border-box;
        ">
            <div class="spotify-brand">● Spotify</div>
            <div class="spotify-tagline">MUSIC ANALYTICS</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption("MAIN MENU")

    pages = [
        "Overview",
        "Data Quality",
        "EDA",
        "Classification",
        "Regression",
        "Clustering",
    ]

    page = st.radio(
        "Navigation",
        pages,
        label_visibility="collapsed",
    )

    st.divider()

    st.caption("DATASET INFORMATION")
    st.write(f"Records: **{len(df):,}**")
    st.write(f"Unique tracks: **{df['track_id'].nunique():,}**")
    st.write(f"Genres: **{df['genre'].nunique():,}**")

    st.divider()

    st.caption("Spotify Music Analysis")
    st.caption("Data Science Project")


# ============================================================
# 5. OVERVIEW
# ============================================================

if page == "Overview":

    page_header(
        "Music Analytics Overview",
        "Khám phá dữ liệu âm nhạc, đặc trưng âm thanh và mức độ phổ biến.",
    )

    total_records = len(df)
    unique_tracks = df["track_id"].nunique()
    unique_artists = df["artist_name"].nunique()
    unique_genres = df["genre"].nunique()
    avg_popularity = df["popularity"].mean()

    popular_count = (
        df["popularity"] >= CLASSIFICATION_THRESHOLD
    ).sum()

    popular_rate = popular_count / total_records * 100

    add_kpi_row([
        ("Total Records", f"{total_records:,}"),
        ("Unique Tracks", f"{unique_tracks:,}"),
        ("Artists", f"{unique_artists:,}"),
        ("Genres", f"{unique_genres:,}"),
        ("Avg. Popularity", f"{avg_popularity:.2f}"),
    ])

    st.divider()

    left, right = st.columns([1.35, 1])

    with left:
        st.subheader("Popularity Distribution")

        popularity_bins = pd.cut(
            df["popularity"],
            bins=20,
            include_lowest=True,
        )

        popularity_counts = (
            popularity_bins.value_counts()
            .sort_index()
            .reset_index()
        )

        popularity_counts.columns = [
            "Popularity Range",
            "Records",
        ]

        popularity_counts["Popularity Range"] = (
            popularity_counts["Popularity Range"].astype(str)
        )

        fig = px.bar(
            popularity_counts,
            x="Popularity Range",
            y="Records",
            color_discrete_sequence=[GREEN],
        )

        show_chart(fig, 380)

    with right:
        st.subheader("Popularity Groups")

        class_data = pd.DataFrame({
            "Group": ["Not Popular", "Popular"],
            "Records": [
                total_records - popular_count,
                popular_count,
            ],
        })

        fig = px.pie(
            class_data,
            names="Group",
            values="Records",
            hole=0.68,
            color="Group",
            color_discrete_map={
                "Popular": GREEN,
                "Not Popular": "#535353",
            },
        )

        show_chart(fig, 380)

    st.caption(
        f"Popularity threshold: {CLASSIFICATION_THRESHOLD} | "
        f"Popular records: {popular_rate:.2f}%"
    )

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Top Genres by Records")

        genre_count = (
            df["genre"]
            .value_counts()
            .head(10)
            .reset_index()
        )

        genre_count.columns = ["Genre", "Records"]

        fig = px.bar(
            genre_count,
            x="Records",
            y="Genre",
            orientation="h",
            color="Records",
            color_continuous_scale=["#14532D", GREEN],
        )

        fig.update_yaxes(categoryorder="total ascending")
        show_chart(fig, 420)

    with right:
        st.subheader("Top Genres by Popularity")

        genre_pop = (
            df.groupby("genre")["popularity"]
            .mean()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )

        genre_pop.columns = [
            "Genre",
            "Average Popularity",
        ]

        fig = px.bar(
            genre_pop,
            x="Average Popularity",
            y="Genre",
            orientation="h",
            color="Average Popularity",
            color_continuous_scale=["#14532D", GREEN],
        )

        fig.update_yaxes(categoryorder="total ascending")
        show_chart(fig, 420)

    st.divider()

    st.subheader("Dataset Preview")
    show_table(df.head(20))


# ============================================================
# 6. DATA QUALITY
# ============================================================

elif page == "Data Quality":

    page_header(
        "Data Quality Monitoring",
        "Kiểm tra tính đầy đủ, tính nhất quán và các vấn đề trong bộ dữ liệu.",
    )

    missing_total = int(df.isna().sum().sum())
    duplicate_total = int(df.duplicated().sum())

    repeated_ids = (
        df["track_id"].value_counts() > 1
    ).sum()

    popularity_variation = (
        df.groupby("track_id")["popularity"].nunique() > 1
    ).sum()

    add_kpi_row([
        ("Missing Values", f"{missing_total:,}"),
        ("Exact Duplicates", f"{duplicate_total:,}"),
        ("Repeated Track IDs", f"{repeated_ids:,}"),
        ("Popularity Conflicts", f"{popularity_variation:,}"),
    ])

    st.divider()

    st.subheader("Column Quality Report")

    quality = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing": df.isna().sum().values,
        "Unique Values": df.nunique().values,
    })

    quality["Missing Rate (%)"] = (
        quality["Missing"] / len(df) * 100
    )

    show_table(quality, 450)

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Missing Values")

        missing = (
            df.isna().sum()
            .sort_values(ascending=False)
        )

        missing = missing[missing > 0]

        if not missing.empty:
            missing_df = missing.reset_index()
            missing_df.columns = ["Column", "Missing"]

            fig = px.bar(
                missing_df,
                x="Missing",
                y="Column",
                orientation="h",
                color="Missing",
                color_continuous_scale=["#14532D", GREEN],
            )

            show_chart(fig)
        else:
            st.success("Không có giá trị thiếu.")

    with right:
        st.subheader("Repeated Track IDs")

        repeated = df["track_id"].value_counts()
        repeated = repeated[repeated > 1].head(15)

        repeated_df = repeated.reset_index()
        repeated_df.columns = ["Track ID", "Records"]

        fig = px.bar(
            repeated_df,
            x="Records",
            y="Track ID",
            orientation="h",
            color="Records",
            color_continuous_scale=["#14532D", GREEN],
        )

        fig.update_yaxes(categoryorder="total ascending")
        show_chart(fig)

    st.info(
        "Không loại bỏ bản ghi chỉ vì track_id bị lặp. "
        "Một bài hát có thể được gán cho nhiều thể loại."
    )

    label_variation = (
        df.assign(
            label=(
                df["popularity"] >= CLASSIFICATION_THRESHOLD
            ).astype(int)
        )
        .groupby("track_id")["label"]
        .nunique()
    )

    label_variation = label_variation[label_variation > 1]

    st.subheader("Classification Label Consistency")

    st.metric(
        "Track IDs with conflicting labels",
        f"{len(label_variation):,}",
    )

    st.caption(
        "Một track_id có thể có nhiều giá trị Popularity "
        "và dẫn đến nhãn phân loại không thống nhất."
    )


# ============================================================
# 7. EDA
# ============================================================

elif page == "EDA":

    page_header(
        "Exploratory Data Analysis",
        "Phân tích phân phối, tương quan và đặc trưng âm thanh.",
    )

    features = [
        col for col in AUDIO_FEATURES + [
            "popularity",
            "duration_min",
        ]
        if col in df.columns
    ]

    selected_feature = st.selectbox(
        "Select Audio Feature",
        features,
    )

    left, right = st.columns([1.3, 1])

    with left:
        st.subheader(f"Distribution: {selected_feature}")

        values = df[selected_feature].dropna()

        fig = px.histogram(
            x=values,
            nbins=40,
            labels={
                "x": selected_feature,
                "y": "Frequency",
            },
            color_discrete_sequence=[GREEN],
        )

        show_chart(fig)

    with right:
        st.subheader("Descriptive Statistics")

        stats = (
            df[selected_feature]
            .describe()
            .reset_index()
        )

        stats.columns = ["Statistic", "Value"]
        show_table(stats)

    st.divider()

    st.subheader("Audio Features Overview")

    feature_options = [
        col for col in AUDIO_FEATURES
        if col in df.columns
    ]

    selected_features = st.multiselect(
        "Choose features for boxplot",
        feature_options,
        default=feature_options[:5],
    )

    if selected_features:
        # Chuẩn hóa riêng từng đặc trưng để so sánh phân phối
        # trên cùng thang đo dù các đặc trưng có đơn vị khác nhau.
        box_source = df[selected_features].astype(float).copy()

        feature_means = box_source.mean()
        feature_stds = box_source.std().replace(0, np.nan)

        box_source = (
            box_source - feature_means
        ) / feature_stds

        box_data = box_source.melt(
            var_name="Feature",
            value_name="Z-score",
        ).dropna()

        fig = px.box(
            box_data,
            x="Feature",
            y="Z-score",
            color="Feature",
            points=False,
            color_discrete_sequence=[
                GREEN,
                BLUE,
                YELLOW,
                "#C77DFF",
                "#FF6B6B",
            ],
        )

        fig.update_layout(
            title="Phân phối các đặc trưng âm thanh (Z-score)",
            yaxis_title="Giá trị chuẩn hóa (Z-score)",
            xaxis_title="Đặc trưng âm thanh",
        )

        show_chart(fig, 500)

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Audio Feature Distributions")
        show_image("audio_features_distributions.png")

    with right:
        st.subheader("Popularity by Audio Features")
        show_image("audio_features_by_popularity_group.png")

    st.divider()

    st.subheader("Correlation Matrix")

    correlation = load_metric("correlation_matrix.csv")

    if correlation is not None and not correlation.empty:
        if "feature" in correlation.columns:
            correlation = correlation.set_index("feature")
        elif "Unnamed: 0" in correlation.columns:
            correlation = correlation.set_index("Unnamed: 0")
        else:
            correlation = correlation.set_index(
                correlation.columns[0]
            )

        correlation.index.name = "Feature"

        fig = px.imshow(
            correlation,
            text_auto=".2f",
            color_continuous_scale="RdYlGn",
            aspect="auto",
        )

        show_chart(fig, 650)
    else:
        st.warning("Không tìm thấy correlation_matrix.csv.")

    st.divider()

    st.subheader("Genre Analysis")

    genre_counts = (
        df["genre"]
        .value_counts()
        .head(15)
        .reset_index()
    )

    genre_counts.columns = ["Genre", "Records"]

    genre_popularity = (
        df.dropna(subset=["genre", "popularity"])
        .groupby("genre")["popularity"]
        .agg(["mean", "count"])
    )

    genre_popularity = (
        genre_popularity[
            genre_popularity["count"] >= 30
        ]
        .sort_values("mean", ascending=False)
        .head(15)
        .reset_index()
    )

    genre_popularity = genre_popularity[
        ["genre", "mean"]
    ]

    genre_popularity.columns = [
        "Genre",
        "Average Popularity",
    ]

    left, right = st.columns(2)

    with left:
        fig = px.bar(
            genre_counts,
            x="Records",
            y="Genre",
            orientation="h",
            color_discrete_sequence=[GREEN],
        )

        fig.update_yaxes(categoryorder="total ascending")
        show_chart(fig, 480)

    with right:
        fig = px.bar(
            genre_popularity,
            x="Average Popularity",
            y="Genre",
            orientation="h",
            color_discrete_sequence=[GREEN],
        )

        fig.update_yaxes(categoryorder="total ascending")
        show_chart(fig, 480)

    st.divider()

    descriptive = load_metric("descriptive_statistics.csv")

    if descriptive is not None:
        st.subheader("Descriptive Statistics Table")

        if "Unnamed: 0" in descriptive.columns:
            descriptive = descriptive.rename(
                columns={"Unnamed: 0": "feature"}
            )

        show_table(descriptive, 400)


# ============================================================
# 8. CLASSIFICATION
# ============================================================

elif page == "Classification":

    page_header(
        "Classification Model Evaluation",
        f"Phân loại bài hát phổ biến với Popularity >= {CLASSIFICATION_THRESHOLD}.",
    )

    # CV results are used for model comparison.
    cv_metrics = load_metric("classification_cv_summary.csv")

    # Final Test results are used only for final evaluation.
    final_metrics = load_metric(
        "classification_final_test_metrics.csv"
    )

    predictions = load_prediction(
        "classification_test_predictions.csv"
    )

    confusion = load_metric(
        "classification_final_confusion_matrix.csv"
    )

    split = load_metric("classification_split_report.csv")

    if not require_columns(
        cv_metrics,
        [
            "configuration",
            "model",
            "f1_mean",
            "f1_std",
            "accuracy_mean",
            "precision_mean",
            "recall_mean",
            "roc_auc_mean",
            "pr_auc_mean",
        ],
        "Classification CV Summary",
    ):
        st.stop()

    if not require_columns(
        final_metrics,
        [
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "pr_auc",
            "configuration",
            "model",
        ],
        "Classification Final Test Metrics",
    ):
        st.stop()

    if len(final_metrics) != 1:
        st.warning(
            "File final_test_metrics nên chỉ chứa một dòng "
            "đại diện cho mô hình cuối cùng."
        )

    best = final_metrics.iloc[0]

    st.subheader("Selected Classification Model")

    add_kpi_row([
        ("Best Model", str(best["model"])),
        ("Configuration", str(best["configuration"])),
        ("Test F1-score", format_number(best["f1"])),
        ("Test ROC-AUC", format_number(best["roc_auc"])),
    ])

    st.caption(
        "Mô hình được lựa chọn dựa trên Cross-Validation "
        "trên tập Train. Các chỉ số Test bên dưới chỉ dùng "
        "để đánh giá cuối cùng."
    )

    st.divider()

    # --------------------------------------------------------
    # CV MODEL COMPARISON
    # --------------------------------------------------------

    st.subheader("Cross-Validation Model Comparison")

    cv_metric_options = {
        "F1-score": ("f1_mean", "f1_std"),
        "Accuracy": ("accuracy_mean", "accuracy_std"),
        "Precision": ("precision_mean", "precision_std"),
        "Recall": ("recall_mean", "recall_std"),
        "ROC-AUC": ("roc_auc_mean", "roc_auc_std"),
        "PR-AUC": ("pr_auc_mean", "pr_auc_std"),
    }

    selected_cv_metric = st.selectbox(
        "Select CV Metric",
        list(cv_metric_options.keys()),
    )

    mean_col, std_col = cv_metric_options[selected_cv_metric]

    chart_data = cv_metrics.copy()

    chart_data["Model Configuration"] = (
        chart_data["configuration"].astype(str)
        + " | "
        + chart_data["model"].astype(str)
    )

    fig = px.bar(
        chart_data,
        x="Model Configuration",
        y=mean_col,
        error_y=std_col if std_col in chart_data.columns else None,
        color="configuration",
        barmode="group",
        color_discrete_sequence=[GREEN, BLUE],
        labels={
            mean_col: f"Mean {selected_cv_metric}",
            "Model Configuration": "Model",
        },
    )

    fig.update_xaxes(tickangle=-30)
    show_chart(fig, 480)

    with st.expander("View Full Cross-Validation Results"):
        show_table(cv_metrics)

    st.info(
        "Các mô hình được so sánh bằng giá trị trung bình "
        "Cross-Validation trên tập Train. F1-score là chỉ số "
        "chính để lựa chọn mô hình."
    )

    st.divider()

    # --------------------------------------------------------
    # FINAL TEST METRICS
    # --------------------------------------------------------

    st.subheader("Final Test Evaluation")

    add_kpi_row([
        ("Accuracy", format_number(best["accuracy"])),
        ("Precision", format_number(best["precision"])),
        ("Recall", format_number(best["recall"])),
        ("F1-score", format_number(best["f1"])),
        ("ROC-AUC", format_number(best["roc_auc"])),
        ("PR-AUC", format_number(best["pr_auc"])),
    ])

    st.caption(
        f"Final model: {best['model']} | "
        f"Configuration: {best['configuration']}"
    )

    st.divider()

    # --------------------------------------------------------
    # FINAL CONFUSION MATRIX
    # --------------------------------------------------------

    st.subheader("Final Test Confusion Matrix")

    if confusion is not None and not confusion.empty:

        cm_data = confusion.copy()

        # Actual CSV format:
        # Unnamed: 0, pred_0, pred_1
        if "Unnamed: 0" in cm_data.columns:
            cm_data = cm_data.set_index("Unnamed: 0")
        else:
            cm_data = cm_data.set_index(cm_data.columns[0])

        expected_rows = ["actual_0", "actual_1"]

        if all(row in cm_data.index for row in expected_rows):
            cm_data = cm_data.loc[expected_rows]

        expected_cols = [
            col for col in ["pred_0", "pred_1"]
            if col in cm_data.columns
        ]

        if len(expected_cols) == 2:
            cm_values = cm_data[expected_cols].to_numpy()

            fig = px.imshow(
                cm_values,
                x=["Predicted 0", "Predicted 1"],
                y=["Actual 0", "Actual 1"],
                text_auto=True,
                color_continuous_scale=[
                    "#202020",
                    "#14532D",
                    GREEN,
                ],
                aspect="auto",
            )

            show_chart(fig, 420)
        else:
            st.warning("Cấu trúc Confusion Matrix không hợp lệ.")
    else:
        st.warning(
            "Không tìm thấy classification_final_confusion_matrix.csv."
        )

    st.divider()

    # --------------------------------------------------------
    # FINAL TEST ROC AND PRECISION-RECALL
    # --------------------------------------------------------

    st.subheader("ROC & Precision-Recall Curves")

    if require_columns(
        predictions,
        [
            "actual",
            "predicted",
            "probability_popular",
        ],
        "Classification Test Predictions",
    ):

        model_predictions = predictions.dropna(
            subset=[
                "actual",
                "predicted",
                "probability_popular",
            ]
        ).copy()

        y_true = model_predictions["actual"].astype(int)
        y_prob = model_predictions["probability_popular"].astype(float)

        if y_true.nunique() == 2:

            fpr, tpr, _ = roc_curve(y_true, y_prob)
            roc_value = auc(fpr, tpr)

            precision_curve, recall_curve, _ = (
                precision_recall_curve(y_true, y_prob)
            )

            left, right = st.columns(2)

            with left:
                fig = go.Figure()

                fig.add_trace(
                    go.Scatter(
                        x=fpr,
                        y=tpr,
                        mode="lines",
                        name=f"ROC AUC = {roc_value:.4f}",
                        line=dict(color=GREEN, width=3),
                    )
                )

                fig.add_trace(
                    go.Scatter(
                        x=[0, 1],
                        y=[0, 1],
                        mode="lines",
                        name="Random baseline",
                        line=dict(
                            color="#888888",
                            dash="dash",
                        ),
                    )
                )

                fig.update_layout(
                    title="ROC Curve",
                    xaxis_title="False Positive Rate",
                    yaxis_title="True Positive Rate",
                )

                show_chart(fig)

            with right:
                fig = go.Figure()

                fig.add_trace(
                    go.Scatter(
                        x=recall_curve,
                        y=precision_curve,
                        mode="lines",
                        name="Precision-Recall",
                        line=dict(color=GREEN, width=3),
                    )
                )

                fig.update_layout(
                    title="Precision-Recall Curve",
                    xaxis_title="Recall",
                    yaxis_title="Precision",
                )

                show_chart(fig)

            st.divider()

            # ------------------------------------------------
            # ERROR ANALYSIS
            # ------------------------------------------------

            st.subheader("Prediction Error Analysis")

            fp = model_predictions[
                (model_predictions["actual"] == 0)
                & (model_predictions["predicted"] == 1)
            ]

            fn = model_predictions[
                (model_predictions["actual"] == 1)
                & (model_predictions["predicted"] == 0)
            ]

            errors = model_predictions[
                model_predictions["actual"]
                != model_predictions["predicted"]
            ]

            add_kpi_row([
                ("Total Errors", f"{len(errors):,}"),
                ("False Positives", f"{len(fp):,}"),
                ("False Negatives", f"{len(fn):,}"),
            ])

            left, right = st.columns(2)

            with left:
                st.markdown("**False Positive Examples**")
                show_table(fp.head(20))

            with right:
                st.markdown("**False Negative Examples**")
                show_table(fn.head(20))

            with st.expander("View All Incorrect Predictions"):
                show_table(errors.head(500))

        else:
            st.warning(
                "Không thể tạo ROC và Precision-Recall Curve "
                "vì tập dự đoán chỉ có một lớp."
            )

    st.divider()

    # --------------------------------------------------------
    # SPLIT REPORT
    # --------------------------------------------------------

    if split is not None:
        st.subheader("Train-Test Split Report")
        show_table(split)

        if "overlapping_track_ids" in split.columns:
            overlap = int(split.iloc[0]["overlapping_track_ids"])

            if overlap == 0:
                st.success(
                    "Không có track_id trùng giữa Train và Test."
                )
            else:
                st.error(
                    f"Phát hiện {overlap:,} track_id trùng giữa Train và Test."
                )


# ============================================================
# 9. REGRESSION
# ============================================================

elif page == "Regression":

    page_header(
        "Regression Model Evaluation",
        "Dự đoán điểm Popularity từ các đặc trưng âm thanh và thể loại.",
    )

    # CV results for model comparison.
    cv_metrics = load_metric("regression_cv_summary.csv")

    # Final Test results for final evaluation.
    final_metrics = load_metric(
        "regression_final_test_metrics.csv"
    )

    predictions = load_prediction(
        "regression_test_predictions.csv"
    )

    split = load_metric("regression_split_report.csv")

    if not require_columns(
        cv_metrics,
        [
            "configuration",
            "model",
            "mae_mean",
            "mae_std",
            "rmse_mean",
            "rmse_std",
            "r2_mean",
            "r2_std",
        ],
        "Regression CV Summary",
    ):
        st.stop()

    if not require_columns(
        final_metrics,
        [
            "mae",
            "rmse",
            "r2",
            "configuration",
            "model",
        ],
        "Regression Final Test Metrics",
    ):
        st.stop()

    best = final_metrics.iloc[0]

    st.subheader("Selected Regression Model")

    add_kpi_row([
        ("Best Model", str(best["model"])),
        ("Configuration", str(best["configuration"])),
        ("Test MAE", format_number(best["mae"])),
        ("Test R²", format_number(best["r2"])),
    ])

    st.caption(
        "Mô hình được lựa chọn dựa trên Cross-Validation "
        "trên tập Train. Tập Test chỉ được sử dụng để đánh giá "
        "mô hình cuối cùng."
    )

    st.divider()

    # --------------------------------------------------------
    # CV MODEL COMPARISON
    # --------------------------------------------------------

    st.subheader("Cross-Validation Model Comparison")

    regression_metric_options = {
        "MAE": ("mae_mean", "mae_std"),
        "RMSE": ("rmse_mean", "rmse_std"),
        "R²": ("r2_mean", "r2_std"),
    }

    selected_cv_metric = st.selectbox(
        "Select CV Metric",
        list(regression_metric_options.keys()),
    )

    mean_col, std_col = regression_metric_options[
        selected_cv_metric
    ]

    chart_data = cv_metrics.copy()

    chart_data["Model Configuration"] = (
        chart_data["configuration"].astype(str)
        + " | "
        + chart_data["model"].astype(str)
    )

    fig = px.bar(
        chart_data,
        x="Model Configuration",
        y=mean_col,
        error_y=std_col if std_col in chart_data.columns else None,
        color="configuration",
        barmode="group",
        color_discrete_sequence=[GREEN, BLUE],
        labels={
            mean_col: f"Mean CV {selected_cv_metric}",
            "Model Configuration": "Model",
        },
    )

    fig.update_xaxes(tickangle=-30)

    if selected_cv_metric in ["MAE", "RMSE"]:
        fig.update_layout(
            yaxis_title=f"{selected_cv_metric} (lower is better)"
        )
    else:
        fig.update_layout(
            yaxis_title="R² (higher is better)"
        )

    show_chart(fig, 460)

    with st.expander("View Full Cross-Validation Results"):
        show_table(cv_metrics)

    st.info(
        "MAE và RMSE càng thấp càng tốt. R² càng cao càng tốt. "
        "CV được dùng để so sánh và lựa chọn mô hình."
    )

    st.divider()

    # --------------------------------------------------------
    # FINAL TEST METRICS
    # --------------------------------------------------------

    st.subheader("Final Test Evaluation")

    add_kpi_row([
        ("MAE", format_number(best["mae"])),
        ("RMSE", format_number(best["rmse"])),
        ("R²", format_number(best["r2"])),
    ])

    st.caption(
        f"Final model: {best['model']} | "
        f"Configuration: {best['configuration']}"
    )

    st.divider()

    # --------------------------------------------------------
    # FINAL TEST PREDICTIONS
    # --------------------------------------------------------

    if require_columns(
        predictions,
        [
            "actual_popularity",
            "predicted_popularity",
            "residual",
            "absolute_error",
        ],
        "Regression Test Predictions",
    ):

        model_data = predictions.dropna(
            subset=[
                "actual_popularity",
                "predicted_popularity",
                "residual",
            ]
        ).copy()

        sample = model_data.sample(
            min(5000, len(model_data)),
            random_state=42,
        )

        st.subheader("Actual vs Predicted Popularity")

        fig = px.scatter(
            sample,
            x="actual_popularity",
            y="predicted_popularity",
            opacity=0.5,
            color_discrete_sequence=[GREEN],
        )

        fig.add_trace(
            go.Scatter(
                x=[0, 100],
                y=[0, 100],
                mode="lines",
                name="Ideal prediction",
                line=dict(
                    color="#FFFFFF",
                    dash="dash",
                ),
            )
        )

        fig.update_layout(
            xaxis_title="Actual Popularity",
            yaxis_title="Predicted Popularity",
        )

        show_chart(fig, 500)

        st.divider()

        left, right = st.columns(2)

        with left:
            st.subheader("Residual Distribution")

            fig = px.histogram(
                model_data,
                x="residual",
                nbins=50,
                color_discrete_sequence=[GREEN],
            )

            show_chart(fig)

        with right:
            st.subheader("Residual vs Actual")

            fig = px.scatter(
                sample,
                x="actual_popularity",
                y="residual",
                opacity=0.5,
                color_discrete_sequence=[GREEN],
            )

            fig.add_hline(
                y=0,
                line_dash="dash",
                line_color="white",
            )

            fig.update_layout(
                xaxis_title="Actual Popularity",
                yaxis_title="Residual",
            )

            show_chart(fig)

        st.divider()

        st.subheader("Absolute Error Distribution")

        fig = px.histogram(
            model_data,
            x="absolute_error",
            nbins=50,
            color_discrete_sequence=[BLUE],
        )

        fig.update_layout(
            xaxis_title="Absolute Error",
            yaxis_title="Frequency",
        )

        show_chart(fig)

        with st.expander("View Prediction Results"):
            show_table(model_data.head(500))

    st.divider()

    if split is not None:
        st.subheader("Train-Test Split Report")
        show_table(split)

        if "overlapping_track_ids" in split.columns:
            overlap = int(split.iloc[0]["overlapping_track_ids"])

            if overlap == 0:
                st.success(
                    "Không có track_id trùng giữa Train và Test."
                )
            else:
                st.error(
                    f"Phát hiện {overlap:,} track_id trùng giữa Train và Test."
                )


# ============================================================
# 10. CLUSTERING
# ============================================================

elif page == "Clustering":

    page_header(
        "Music Clustering Analysis",
        "Khám phá các nhóm bài hát bằng thuật toán K-Means.",
    )

    scores = load_metric("clustering_scores.csv")
    profiles = load_metric("cluster_profiles.csv")
    median_profiles = load_metric("cluster_median_profiles.csv")
    assignments = load_prediction("cluster_assignments.csv")
    pca = load_prediction("cluster_pca_coordinates.csv")
    genre_distribution = load_metric("cluster_genre_distribution.csv")

    if scores is not None and not scores.empty:

        if {"k", "silhouette"}.issubset(scores.columns):

            valid_scores = scores.dropna(subset=["silhouette"])

            if not valid_scores.empty:

                best = valid_scores.loc[
                    valid_scores["silhouette"].idxmax()
                ]

                add_kpi_row([
                    ("Best K", str(int(best["k"]))),
                    (
                        "Silhouette Score",
                        f"{best['silhouette']:.4f}",
                    ),
                    ("K Evaluated", str(len(valid_scores))),
                ])

            st.divider()

            left, right = st.columns(2)

            with left:
                st.subheader("Elbow Method")
                show_image("clustering_elbow.png")

            with right:
                st.subheader("Silhouette Score")
                show_image("clustering_silhouette.png")

            st.subheader("Silhouette Comparison")

            fig = px.line(
                scores,
                x="k",
                y="silhouette",
                markers=True,
                color_discrete_sequence=[GREEN],
            )

            fig.update_layout(
                xaxis_title="Number of Clusters (K)",
                yaxis_title="Silhouette Score",
            )

            show_chart(fig)

            with st.expander("View Clustering Scores"):
                show_table(scores)

        else:
            st.warning(
                "clustering_scores.csv thiếu cột k hoặc silhouette."
            )
    else:
        st.warning("Không tìm thấy clustering_scores.csv.")

    st.divider()

    # --------------------------------------------------------
    # PCA VISUALIZATION
    # --------------------------------------------------------

    if pca is not None:

        if require_columns(
            pca,
            ["PC1", "PC2", "cluster"],
            "Clustering PCA Coordinates",
        ):

            st.subheader("PCA Cluster Visualization")

            fig = px.scatter(
                pca,
                x="PC1",
                y="PC2",
                color=pca["cluster"].astype(str),
                color_discrete_sequence=[
                    GREEN,
                    BLUE,
                    YELLOW,
                    "#C77DFF",
                    "#FF6B6B",
                ],
                opacity=0.65,
                render_mode="webgl",
            )

            fig.update_layout(
                xaxis_title="Principal Component 1",
                yaxis_title="Principal Component 2",
                legend_title="Cluster",
            )

            show_chart(fig, 600)

            st.caption(
                "PCA chỉ dùng để trực quan hóa trong hai chiều. "
                "Hai thành phần chính không thể hiện toàn bộ "
                "thông tin của 10 đặc trưng âm thanh."
            )

    else:
        st.warning("Không tìm thấy cluster_pca_coordinates.csv.")

    st.divider()

    # --------------------------------------------------------
    # CLUSTER PROFILES
    # --------------------------------------------------------

    if profiles is not None:

        st.subheader("Cluster Profiles")

        if "records" in profiles.columns:

            left, right = st.columns(2)

            with left:
                fig = px.bar(
                    profiles,
                    x="cluster",
                    y="records",
                    color="cluster",
                    color_discrete_sequence=[
                        GREEN,
                        BLUE,
                        YELLOW,
                    ],
                )

                show_chart(fig)

            with right:
                fig = px.pie(
                    profiles,
                    names=profiles["cluster"].astype(str),
                    values="records",
                    hole=0.65,
                    color_discrete_sequence=[
                        GREEN,
                        BLUE,
                        YELLOW,
                    ],
                )

                show_chart(fig)

        profile_features = [
            col for col in AUDIO_FEATURES
            if col in profiles.columns
        ]

        if profile_features:

            selected_feature = st.selectbox(
                "Compare Cluster Feature",
                profile_features,
            )

            fig = px.bar(
                profiles,
                x="cluster",
                y=selected_feature,
                color="cluster",
                color_discrete_sequence=[
                    GREEN,
                    BLUE,
                    YELLOW,
                ],
            )

            show_chart(fig)

        with st.expander("View Full Cluster Profiles"):
            show_table(profiles)

    if median_profiles is not None:

        with st.expander("View Median Cluster Profiles"):
            show_table(median_profiles)

    if genre_distribution is not None:

        st.divider()
        st.subheader("Genre Distribution by Cluster")
        show_table(genre_distribution, 450)

    # --------------------------------------------------------
    # CLUSTER ASSIGNMENT EXPLORER
    # --------------------------------------------------------

    if assignments is not None:

        if "cluster" in assignments.columns:

            st.divider()
            st.subheader("Cluster Assignment Explorer")

            cluster_options = sorted(
                assignments["cluster"].dropna().unique()
            )

            selected_cluster = st.selectbox(
                "Select Cluster",
                cluster_options,
            )

            cluster_data = assignments[
                assignments["cluster"] == selected_cluster
            ]

            st.metric(
                "Records in Selected Cluster",
                f"{len(cluster_data):,}",
            )

            if "popularity" in cluster_data.columns:
                cluster_data = cluster_data.sort_values(
                    "popularity",
                    ascending=False,
                )

            show_table(cluster_data.head(100), 450)

    st.info(
        "Popularity được dùng để mô tả hồ sơ cụm sau khi phân nhóm, "
        "không phải đặc trưng đầu vào của K-Means."
    )


# ============================================================
# 11. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="
        text-align:center;
        color:#777777;
        padding:15px;
        font-family:'DM Sans',sans-serif;
    ">
        <span style="color:#1DB954;font-weight:800">
            ● Spotify Music Analytics
        </span>
        &nbsp; | &nbsp; Data Science Project
    </div>
    """,
    unsafe_allow_html=True,
)
