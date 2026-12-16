
import joblib
import pandas as pd

from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import GroupShuffleSplit, GroupKFold

from src.config import (
    AUDIO_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_CONFIGURATIONS,
    RANDOM_STATE,
    TEST_SIZE,
    N_SPLITS,
    REGRESSION_MODEL_PATH,
    METRICS_DIR,
    PREDICTIONS_DIR,
)

from src.evaluation.metrics import regression_metrics


# =========================================================
# 1. PREPROCESSING
# =========================================================

def build_preprocessor(feature_columns):
    """Tiền xử lý đặc trưng số và đặc trưng phân loại."""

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
    """Khởi tạo các mô hình hồi quy."""

    models = {
        "Dummy (mean)": DummyRegressor(
            strategy="mean"
        ),

        "Ridge Regression": Ridge(
            alpha=1.0
        ),

        "Decision Tree": DecisionTreeRegressor(
            max_depth=12,
            min_samples_leaf=30,
            random_state=RANDOM_STATE,
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_leaf=10,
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
# 3. GROUP TRAIN/TEST SPLIT
# =========================================================

def split_group_train_test(X, y, groups):
    """
    Chia Train/Test theo track_id.
    Không để cùng track_id xuất hiện ở cả hai tập.
    """

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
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

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        groups_train,
        groups_test,
    )


# =========================================================
# 4. CROSS-VALIDATION MODEL SELECTION
# =========================================================

def evaluate_models_with_cv(
    X_train,
    y_train,
    groups_train,
):
    """
    So sánh 8 trường hợp mô hình bằng GroupKFold
    trên tập Train.

    Lựa chọn mô hình theo MAE trung bình.
    """

    if groups_train.nunique() < N_SPLITS:
        raise ValueError(
            f"Số nhóm track_id phải >= N_SPLITS ({N_SPLITS})."
        )

    cv_splitter = GroupKFold(
        n_splits=N_SPLITS
    )

    # Tạo folds một lần để hai cấu hình sử dụng cùng cách chia.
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

                values = regression_metrics(
                    y_fold_valid,
                    pred,
                )

                values["configuration"] = config_name
                values["model"] = model_name
                values["fold"] = fold_number

                fold_rows.append(values)

    cv_results = pd.DataFrame(fold_rows)

    metric_columns = [
        "mae",
        "rmse",
        "r2",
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

    # MAE trung bình thấp nhất là tốt nhất.
    cv_summary = cv_summary.sort_values(
        by="mae_mean",
        ascending=True,
    ).reset_index(drop=True)

    return cv_results, cv_summary


# =========================================================
# 5. MAIN TRAINING FUNCTION
# =========================================================

def train_regressors(df: pd.DataFrame):
    """
    Quy trình hồi quy hoàn chỉnh:

    1. Kiểm tra dữ liệu.
    2. Chia Train/Test theo track_id.
    3. Chọn mô hình bằng Group Cross-Validation trên Train.
    4. Huấn luyện lại mô hình tốt nhất trên toàn bộ Train.
    5. Đánh giá cuối cùng trên Test.
    6. Lưu mô hình và kết quả.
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

    data["popularity"] = pd.to_numeric(
        data["popularity"],
        errors="coerce",
    )

    data = data.dropna(
        subset=["track_id", "popularity"]
    ).copy()

    if data.empty:
        raise ValueError(
            "Không còn dữ liệu hợp lệ để huấn luyện."
        )

    X_all = data[
        list(AUDIO_FEATURES)
        + list(CATEGORICAL_FEATURES)
    ].copy()

    y = data["popularity"].astype(float)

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
        "train_mean_popularity": y_train.mean(),
        "test_mean_popularity": y_test.mean(),
        "train_std_popularity": y_train.std(),
        "test_std_popularity": y_test.std(),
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

    best_row = cv_summary.iloc[0]

    best_config = best_row["configuration"]
    best_model_name = best_row["model"]

    best_key = (
        f"{best_config} | {best_model_name}"
    )

    print("\n===== BEST MODEL FROM CROSS-VALIDATION =====")
    print("Best model:", best_key)
    print("Mean CV MAE:", best_row["mae_mean"])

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

    final_metrics = regression_metrics(
        y_test,
        final_pred,
    )

    final_metrics["configuration"] = best_config
    final_metrics["model"] = best_model_name
    final_metrics["cv_mean_mae"] = best_row["mae_mean"]
    final_metrics["cv_std_mae"] = best_row["mae_std"]

    final_metrics_df = pd.DataFrame([
        final_metrics
    ])

    # -----------------------------------------------------
    # E. FINAL TEST PREDICTIONS AND ERRORS
    # -----------------------------------------------------

    test_predictions = pd.DataFrame({
        "row_index": X_test.index,
        "track_id": groups_test.values,
        "actual_popularity": y_test.values,
        "predicted_popularity": final_pred,
        "residual": y_test.values - final_pred,
    })

    test_predictions["absolute_error"] = (
        test_predictions["residual"].abs()
    )

    test_predictions["is_correct_within_5_points"] = (
        test_predictions["absolute_error"] <= 5
    )

    # Các trường hợp sai số lớn hơn 5 điểm.
    test_errors = test_predictions[
        test_predictions["absolute_error"] > 5
    ].copy()

    # -----------------------------------------------------
    # F. SAVE OUTPUTS
    # -----------------------------------------------------

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    PREDICTIONS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REGRESSION_MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    cv_results.to_csv(
        METRICS_DIR / "regression_cv_fold_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    cv_summary.to_csv(
        METRICS_DIR / "regression_cv_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    final_metrics_df.to_csv(
        METRICS_DIR / "regression_final_test_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    split_report.to_csv(
        METRICS_DIR / "regression_split_report.csv",
        index=False,
        encoding="utf-8-sig",
    )

    test_predictions.to_csv(
        PREDICTIONS_DIR / "regression_test_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    test_errors.to_csv(
        PREDICTIONS_DIR / "regression_test_errors.csv",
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
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "n_splits": N_SPLITS,
            "cv_mean_mae": best_row["mae_mean"],
            "cv_std_mae": best_row["mae_std"],
            "final_test_metrics": final_metrics,
        },
        REGRESSION_MODEL_PATH,
    )

    # -----------------------------------------------------
    # G. PRINT RESULTS
    # -----------------------------------------------------

    print("\n===== REGRESSION CROSS-VALIDATION SUMMARY =====")
    print(cv_summary.to_string(index=False))

    print("\n===== REGRESSION FINAL TEST RESULTS =====")
    print(final_metrics_df.to_string(index=False))

    print("\n===== REGRESSION SPLIT REPORT =====")
    print(split_report.to_string(index=False))

    print("\nBest model:", best_key)
    print("Train rows:", len(X_train))
    print("Test rows:", len(X_test))
    print("Overlapping track_id:", len(overlap))
    print("Large-error rows (> 5 points):", len(test_errors))

    print("\nSaved model:", REGRESSION_MODEL_PATH)

    return cv_summary, final_metrics_df
