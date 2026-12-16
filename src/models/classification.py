
import joblib
import pandas as pd

from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix

from src.config import (
    AUDIO_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_CONFIGURATIONS,
    CLASSIFICATION_THRESHOLD,
    RANDOM_STATE,
    TEST_SIZE,
    N_SPLITS,
    CLASSIFICATION_MODEL_PATH,
    METRICS_DIR,
    PREDICTIONS_DIR,
)

from src.evaluation.metrics import classification_metrics


# =========================================================
# 1. PREPROCESSING
# =========================================================

def build_preprocessor(feature_columns):
    """
    Tạo quy trình tiền xử lý riêng cho đặc trưng số
    và đặc trưng phân loại.
    """

    numeric_features = [
        col for col in feature_columns
        if col in AUDIO_FEATURES
    ]

    categorical_features = [
        col for col in feature_columns
        if col in CATEGORICAL_FEATURES
    ]

    transformers = []

    if numeric_features:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])

        transformers.append(
            ("numeric", numeric_pipeline, numeric_features)
        )

    if categorical_features:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])

        transformers.append(
            ("categorical", categorical_pipeline, categorical_features)
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


# =========================================================
# 2. MODEL CONFIGURATION
# =========================================================

def build_models(feature_columns):
    """
    Khởi tạo các mô hình với cùng quy trình tiền xử lý.
    """

    models = {
        "Dummy": DummyClassifier(
            strategy="most_frequent"
        ),

        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=12,
            min_samples_leaf=30,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    result = {}

    for name, model in models.items():
        result[name] = Pipeline([
            ("preprocessor", build_preprocessor(feature_columns)),
            ("model", model),
        ])

    return result


# =========================================================
# 3. POSITIVE CLASS PROBABILITY
# =========================================================

def get_positive_probability(model, X):
    """
    Lấy xác suất thuộc lớp Popular (nhãn 1).
    Không phụ thuộc vào vị trí cố định của lớp trong predict_proba.
    """

    if not hasattr(model, "predict_proba"):
        raise TypeError(
            "Mô hình không hỗ trợ predict_proba()."
        )

    probabilities = model.predict_proba(X)
    classes = list(model.named_steps["model"].classes_)

    if 1 not in classes:
        raise ValueError(
            "Không tìm thấy lớp 1 (Popular) trong mô hình."
        )

    positive_index = classes.index(1)

    return probabilities[:, positive_index]


# =========================================================
# 4. DATA SPLITTING
# =========================================================

def split_group_train_test(X, y, groups):
    """
    Chia Train/Test theo nhóm track_id.
    Đảm bảo cùng một track_id không xuất hiện ở cả hai tập.
    """

    holdout_splits = max(
        2,
        round(1 / TEST_SIZE),
    )

    splitter = StratifiedGroupKFold(
        n_splits=holdout_splits,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups)
    )

    X_train = X.iloc[train_idx].copy()
    X_test = X.iloc[test_idx].copy()

    y_train = y.iloc[train_idx].copy()
    y_test = y.iloc[test_idx].copy()

    groups_train = groups.iloc[train_idx].copy()
    groups_test = groups.iloc[test_idx].copy()

    overlap = (
        set(groups_train).intersection(set(groups_test))
    )

    if overlap:
        raise RuntimeError(
            f"Có {len(overlap)} track_id xuất hiện ở cả Train và Test."
        )

    if y_train.nunique() < 2:
        raise ValueError(
            "Tập Train chỉ có một lớp. Không thể huấn luyện phân loại."
        )

    if y_test.nunique() < 2:
        raise ValueError(
            "Tập Test chỉ có một lớp. Không thể đánh giá ROC-AUC."
        )

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        groups_train,
        groups_test,
        train_idx,
        test_idx,
    )


# =========================================================
# 5. CROSS-VALIDATION MODEL SELECTION
# =========================================================

def evaluate_models_with_cv(
    X_train,
    y_train,
    groups_train,
):
    """
    So sánh các mô hình bằng Stratified Group K-Fold
    chỉ trên tập Train.

    Hai cấu hình đặc trưng sử dụng cùng các folds.
    """

    cv_splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    # Tạo folds một lần để mọi cấu hình sử dụng cùng cách chia.
    cv_splits = list(
        cv_splitter.split(
            X_train,
            y_train,
            groups_train,
        )
    )

    fold_rows = []

    for config_name, feature_columns in FEATURE_CONFIGURATIONS.items():

        X_config = X_train[list(feature_columns)]

        models = build_models(feature_columns)

        for model_name, model_template in models.items():

            print(
                f"\nCV: {config_name} | {model_name}"
            )

            for fold_number, (train_idx, valid_idx) in enumerate(
                cv_splits,
                start=1,
            ):

                X_fold_train = X_config.iloc[train_idx]
                X_fold_valid = X_config.iloc[valid_idx]

                y_fold_train = y_train.iloc[train_idx]
                y_fold_valid = y_train.iloc[valid_idx]

                model = clone(model_template)

                model.fit(
                    X_fold_train,
                    y_fold_train,
                )

                pred = model.predict(X_fold_valid)

                prob = get_positive_probability(
                    model,
                    X_fold_valid,
                )

                values = classification_metrics(
                    y_fold_valid,
                    pred,
                    prob,
                )

                values["configuration"] = config_name
                values["model"] = model_name
                values["fold"] = fold_number

                fold_rows.append(values)

    cv_results = pd.DataFrame(fold_rows)

    metric_columns = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
    ]

    cv_summary = (
        cv_results
        .groupby(
            ["configuration", "model"],
            as_index=False,
        )[metric_columns]
        .agg(["mean", "std"])
    )

    cv_summary.columns = [
        "_".join(
            str(part)
            for part in column
            if str(part)
        ).rstrip("_")
        if isinstance(column, tuple)
        else column
        for column in cv_summary.columns
    ]

    cv_summary = cv_summary.sort_values(
        by="f1_mean",
        ascending=False,
    ).reset_index(drop=True)

    return cv_results, cv_summary


# =========================================================
# 6. FINAL TRAINING AND TEST EVALUATION
# =========================================================

def train_classifiers(df: pd.DataFrame):
    """
    Quy trình phân loại hoàn chỉnh:

    1. Kiểm tra dữ liệu.
    2. Chia Train/Test theo track_id.
    3. Chọn mô hình bằng Cross-Validation trên Train.
    4. Huấn luyện lại mô hình tốt nhất trên toàn bộ Train.
    5. Đánh giá cuối cùng trên Test.
    6. Lưu mô hình và các kết quả.
    """

    required_columns = (
        list(AUDIO_FEATURES)
        + list(CATEGORICAL_FEATURES)
        + [
            "popularity",
            "track_id",
        ]
    )

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Thiếu các cột dữ liệu cần thiết: {missing_columns}"
        )

    data = df.copy()

    # Loại các dòng thiếu thông tin định danh hoặc target.
    data = data.dropna(
        subset=["track_id", "popularity"]
    ).copy()

    data["popularity"] = pd.to_numeric(
        data["popularity"],
        errors="coerce",
    )

    data = data.dropna(
        subset=["popularity"]
    ).copy()

    if data.empty:
        raise ValueError(
            "Không còn dữ liệu hợp lệ để huấn luyện."
        )

    # Tạo target nhị phân.
    y = (
        data["popularity"] >= CLASSIFICATION_THRESHOLD
    ).astype(int)

    if y.nunique() < 2:
        raise ValueError(
            "Target chỉ có một lớp. Cần kiểm tra dữ liệu popularity."
        )

    # Chuẩn bị đặc trưng và nhóm.
    X_all = data[
        list(AUDIO_FEATURES)
        + list(CATEGORICAL_FEATURES)
    ].copy()

    groups = data["track_id"].astype(str)

    # -----------------------------------------------------
    # A. GROUP TRAIN/TEST SPLIT
    # -----------------------------------------------------

    (
        X_train_all,
        X_test_all,
        y_train,
        y_test,
        groups_train,
        groups_test,
        train_idx,
        test_idx,
    ) = split_group_train_test(
        X_all,
        y,
        groups,
    )

    train_groups = set(groups_train)
    test_groups = set(groups_test)

    overlap = train_groups.intersection(test_groups)

    split_report = pd.DataFrame([{
        "train_rows": len(X_train_all),
        "test_rows": len(X_test_all),
        "train_track_ids": len(train_groups),
        "test_track_ids": len(test_groups),
        "overlapping_track_ids": len(overlap),
        "train_positive_rate": y_train.mean(),
        "test_positive_rate": y_test.mean(),
        "test_size_config": TEST_SIZE,
        "cv_splits": N_SPLITS,
    }])

    # -----------------------------------------------------
    # B. CROSS-VALIDATION
    # -----------------------------------------------------

    cv_results, cv_summary = evaluate_models_with_cv(
        X_train_all,
        y_train,
        groups_train,
    )

    # Chọn mô hình theo F1 trung bình trên các folds.
    best_row = cv_summary.iloc[0]

    best_config = best_row["configuration"]
    best_model_name = best_row["model"]

    best_key = (
        f"{best_config} | {best_model_name}"
    )

    print("\n===== BEST MODEL FROM CROSS-VALIDATION =====")
    print("Best model:", best_key)
    print("Mean CV F1:", best_row["f1_mean"])

    # -----------------------------------------------------
    # C. REFIT BEST MODEL ON FULL TRAIN
    # -----------------------------------------------------

    best_features = FEATURE_CONFIGURATIONS[
        best_config
    ]

    X_train = X_train_all[list(best_features)]
    X_test = X_test_all[list(best_features)]

    best_model = build_models(
        best_features
    )[best_model_name]

    print("\nRefitting best model on full training set...")

    best_model.fit(
        X_train,
        y_train,
    )

    # -----------------------------------------------------
    # D. FINAL TEST EVALUATION
    # -----------------------------------------------------

    final_pred = best_model.predict(X_test)

    final_prob = get_positive_probability(
        best_model,
        X_test,
    )

    final_metrics = classification_metrics(
        y_test,
        final_pred,
        final_prob,
    )

    final_metrics["configuration"] = best_config
    final_metrics["model"] = best_model_name
    final_metrics["cv_mean_f1"] = best_row["f1_mean"]
    final_metrics["cv_std_f1"] = best_row["f1_std"]

    final_metrics_df = pd.DataFrame([
        final_metrics
    ])

    # -----------------------------------------------------
    # E. CONFUSION MATRIX
    # -----------------------------------------------------

    cm = confusion_matrix(
        y_test,
        final_pred,
        labels=[0, 1],
    )

    cm_df = pd.DataFrame(
        cm,
        index=["actual_0", "actual_1"],
        columns=["pred_0", "pred_1"],
    )

    # -----------------------------------------------------
    # F. FINAL TEST PREDICTIONS AND ERRORS
    # -----------------------------------------------------

    test_predictions = pd.DataFrame({
        "row_index": X_test.index,
        "track_id": groups_test.values,
        "actual": y_test.values,
        "predicted": final_pred,
        "probability_popular": final_prob,
    })

    test_predictions["is_correct"] = (
        test_predictions["actual"]
        == test_predictions["predicted"]
    )

    test_errors = test_predictions[
        test_predictions["is_correct"] == False
    ].copy()

    # -----------------------------------------------------
    # G. SAVE OUTPUTS
    # -----------------------------------------------------

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    PREDICTIONS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    CLASSIFICATION_MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    cv_results.to_csv(
        METRICS_DIR / "classification_cv_fold_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    cv_summary.to_csv(
        METRICS_DIR / "classification_cv_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    final_metrics_df.to_csv(
        METRICS_DIR / "classification_final_test_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    split_report.to_csv(
        METRICS_DIR / "classification_split_report.csv",
        index=False,
        encoding="utf-8-sig",
    )

    cm_df.to_csv(
        METRICS_DIR / "classification_final_confusion_matrix.csv",
        encoding="utf-8-sig",
    )

    test_predictions.to_csv(
        PREDICTIONS_DIR / "classification_test_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    test_errors.to_csv(
        PREDICTIONS_DIR / "classification_test_errors.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Lưu mô hình tốt nhất và thông tin thực nghiệm.
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_model_name,
            "configuration": best_config,
            "features": list(best_features),
            "threshold": CLASSIFICATION_THRESHOLD,
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "n_splits": N_SPLITS,
            "cv_mean_f1": best_row["f1_mean"],
            "cv_std_f1": best_row["f1_std"],
            "final_test_metrics": final_metrics,
        },
        CLASSIFICATION_MODEL_PATH,
    )

    # -----------------------------------------------------
    # H. PRINT RESULTS
    # -----------------------------------------------------

    print("\n===== CROSS-VALIDATION SUMMARY =====")
    print(cv_summary.to_string(index=False))

    print("\n===== FINAL TEST RESULTS =====")
    print(final_metrics_df.to_string(index=False))

    print("\n===== CONFUSION MATRIX =====")
    print(cm_df)

    print("\nBest model:", best_key)
    print("Train rows:", len(X_train))
    print("Test rows:", len(X_test))
    print("Overlapping track_id:", len(overlap))
    print("Test errors:", len(test_errors))

    print("\nSaved model:", CLASSIFICATION_MODEL_PATH)

    return cv_summary, final_metrics_df
