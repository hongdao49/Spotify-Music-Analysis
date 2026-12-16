
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


def classification_metrics(y_true, y_pred, y_prob):
    """
    Đánh giá mô hình Classification.

    Quy ước:
    - Class 0: Không phổ biến.
    - Class 1: Phổ biến.
    - Positive class: 1.

    y_prob là xác suất dự đoán của lớp Popular.
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob, dtype=float)

    if not (
        len(y_true) == len(y_pred) == len(y_prob)
    ):
        raise ValueError(
            "y_true, y_pred và y_prob phải có cùng số phần tử."
        )

    if len(y_true) == 0:
        raise ValueError("Không thể đánh giá tập dữ liệu rỗng.")

    if not np.isfinite(y_prob).all():
        raise ValueError(
            "y_prob chứa giá trị NaN hoặc vô hạn."
        )

    if ((y_prob < 0) | (y_prob > 1)).any():
        raise ValueError(
            "y_prob phải nằm trong khoảng 0–1."
        )

    if not set(np.unique(y_true)).issubset({0, 1}):
        raise ValueError(
            "y_true chỉ được chứa nhãn 0 và 1."
        )

    if not set(np.unique(y_pred)).issubset({0, 1}):
        raise ValueError(
            "y_pred chỉ được chứa nhãn 0 và 1."
        )

    # ROC-AUC và AP không thể đánh giá đầy đủ
    # nếu tập dữ liệu thực tế chỉ có một lớp.
    if len(np.unique(y_true)) < 2:
        roc_auc = np.nan
        pr_auc = np.nan
    else:
        roc_auc = roc_auc_score(y_true, y_prob)
        pr_auc = average_precision_score(y_true, y_prob)

    return {
        "accuracy": accuracy_score(y_true, y_pred),

        "precision": precision_score(
            y_true,
            y_pred,
            pos_label=1,
            zero_division=0,
        ),

        "recall": recall_score(
            y_true,
            y_pred,
            pos_label=1,
            zero_division=0,
        ),

        "f1": f1_score(
            y_true,
            y_pred,
            pos_label=1,
            zero_division=0,
        ),

        "roc_auc": roc_auc,

        "pr_auc": pr_auc,
    }


def regression_metrics(y_true, y_pred):
    """
    Đánh giá mô hình Regression.

    MAE: Sai số tuyệt đối trung bình.
    RMSE: Căn bậc hai sai số bình phương trung bình.
    R2: Hệ số xác định.
    """

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if len(y_true) != len(y_pred):
        raise ValueError(
            "y_true và y_pred phải có cùng số phần tử."
        )

    if len(y_true) == 0:
        raise ValueError("Không thể đánh giá tập dữ liệu rỗng.")

    if not (
        np.isfinite(y_true).all()
        and np.isfinite(y_pred).all()
    ):
        raise ValueError(
            "Dữ liệu Regression chứa NaN hoặc vô hạn."
        )

    return {
        "mae": mean_absolute_error(y_true, y_pred),

        "rmse": np.sqrt(
            mean_squared_error(y_true, y_pred)
        ),

        "r2": r2_score(y_true, y_pred),
    }
