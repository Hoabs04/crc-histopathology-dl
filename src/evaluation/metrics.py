"""Tính toán Accuracy, Macro-F1, Balanced Accuracy, Precision/Recall/F1 từng lớp và Confusion Matrix 9x9."""

from typing import Any, Dict, Optional, Sequence
import warnings

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from src.utils.constants import CLASS_NAMES


def compute_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    class_names: Sequence[str] = CLASS_NAMES,
) -> Dict[str, Any]:
    """Tổng hợp đầy đủ các chỉ số phân loại đa lớp và ma trận nhầm lẫn 9x9."""
    y_true_arr = np.asarray(y_true, dtype=np.int64).ravel()
    y_pred_arr = np.asarray(y_pred, dtype=np.int64).ravel()

    if y_true_arr.size == 0:
        raise ValueError("y_true không được rỗng.")
    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError(
            f"Kích thước y_true {y_true_arr.shape} và y_pred {y_pred_arr.shape} không khớp."
        )

    num_classes = len(class_names)
    labels = list(range(num_classes))

    accuracy = float(accuracy_score(y_true_arr, y_pred_arr))
    macro_f1 = float(f1_score(y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true_arr, y_pred_arr, labels=labels, average="weighted", zero_division=0))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        balanced_acc = float(balanced_accuracy_score(y_true_arr, y_pred_arr))

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        average=None,
        zero_division=0,
    )

    per_class: Dict[str, Dict[str, float | int]] = {}
    for idx, name in enumerate(class_names):
        per_class[str(name)] = {
            "precision": float(precision[idx]),
            "recall": float(recall[idx]),
            "f1": float(f1[idx]),
            "support": int(support[idx]),
        }

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)

    auc_roc_macro: Optional[float] = None
    if y_prob is not None:
        y_prob_arr = np.asarray(y_prob, dtype=np.float64)
        if y_prob_arr.ndim == 2 and y_prob_arr.shape == (y_true_arr.shape[0], num_classes):
            try:
                auc_roc_macro = float(
                    roc_auc_score(
                        y_true_arr,
                        y_prob_arr,
                        multi_class="ovr",
                        average="macro",
                        labels=labels,
                    )
                )
            except ValueError:
                # Tránh lỗi khi batch/dry-run nhỏ không có đủ toàn bộ 9 lớp trong y_true
                auc_roc_macro = None

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "balanced_accuracy": balanced_acc,
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "auc_roc_macro": auc_roc_macro,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }
