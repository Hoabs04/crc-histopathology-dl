"""Vẽ Confusion Matrix 9x9 (chuẩn hóa & tuyệt đối) và phân tích cặp lớp dễ nhầm (STR-MUS, TUM-NORM, MUC-DEB)."""

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix

from src.utils.constants import CLASS_NAMES, CLASS_TO_IDX, CONFUSABLE_PAIRS, IDX_TO_CLASS


def plot_confusion_matrix(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    save_path: Union[str, Path],
    normalize: bool = True,
    class_names: Sequence[str] = CLASS_NAMES,
    title: Optional[str] = None,
) -> Path:
    """Vẽ và lưu biểu đồ Confusion Matrix 9x9 (chuẩn hóa theo hàng hoặc số lượng tuyệt đối)."""
    y_true_arr = np.asarray(y_true, dtype=np.int64).ravel()
    y_pred_arr = np.asarray(y_pred, dtype=np.int64).ravel()
    if y_true_arr.size == 0 or y_true_arr.shape != y_pred_arr.shape:
        raise ValueError("y_true và y_pred phải không rỗng và có cùng kích thước.")

    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        matrix_to_plot = np.divide(
            cm.astype(np.float64),
            row_sums,
            out=np.zeros_like(cm, dtype=np.float64),
            where=row_sums > 0,
        )
        fmt = ".2f"
        default_title = "Confusion Matrix 9x9 (Normalized)"
    else:
        matrix_to_plot = cm
        fmt = "d"
        default_title = "Confusion Matrix 9x9 (Counts)"

    dest = Path(save_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(
        matrix_to_plot,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=list(class_names),
        yticklabels=list(class_names),
        cbar=True,
        square=True,
        linewidths=0.5,
        linecolor="#e2e8f0",
        ax=ax,
    )
    ax.set_xlabel("Nhãn dự đoán (Predicted Label)", fontsize=11)
    ax.set_ylabel("Nhãn thực tế (True Label)", fontsize=11)
    ax.set_title(title or default_title, fontsize=12, fontweight="bold", pad=12)

    fig.tight_layout()
    fig.savefig(dest, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return dest


def save_confusion_matrices(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    output_dir: Union[str, Path] = "results/figures",
    prefix: str = "eval",
    class_names: Sequence[str] = CLASS_NAMES,
) -> Dict[str, Path]:
    """Lưu đồng thời cả 2 biểu đồ Confusion Matrix (số lượng tuyệt đối và chuẩn hóa)."""
    out_dir = Path(output_dir)
    counts_path = plot_confusion_matrix(
        y_true=y_true,
        y_pred=y_pred,
        save_path=out_dir / f"{prefix}_confusion_matrix_counts.png",
        normalize=False,
        class_names=class_names,
        title=f"{prefix} — Confusion Matrix (Số lượng mẫu)",
    )
    norm_path = plot_confusion_matrix(
        y_true=y_true,
        y_pred=y_pred,
        save_path=out_dir / f"{prefix}_confusion_matrix_normalized.png",
        normalize=True,
        class_names=class_names,
        title=f"{prefix} — Confusion Matrix (Chuẩn hóa theo lớp thật)",
    )
    return {"counts": counts_path, "normalized": norm_path}


def analyze_confusable_pairs(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    filepaths: Optional[Sequence[Union[str, Path]]] = None,
    y_prob: Optional[np.ndarray] = None,
    pairs: Sequence[Tuple[str, str]] = CONFUSABLE_PAIRS,
    max_examples: int = 12,
) -> Dict[str, Any]:
    """Thống kê nhầm lẫn hai chiều cho các cặp mô dễ nhầm (STR-MUS, TUM-NORM, MUC-DEB) và trích mẫu tiêu biểu."""
    y_true_arr = np.asarray(y_true, dtype=np.int64).ravel()
    y_pred_arr = np.asarray(y_pred, dtype=np.int64).ravel()
    if y_true_arr.size == 0 or y_true_arr.shape != y_pred_arr.shape:
        raise ValueError("y_true và y_pred phải không rỗng và cùng chiều dài.")

    n_samples = y_true_arr.shape[0]
    paths_str: List[Optional[str]] = (
        [Path(p).as_posix() for p in filepaths]
        if filepaths is not None
        else [None] * n_samples
    )
    if len(paths_str) != n_samples:
        raise ValueError("Độ dài filepaths không khớp số lượng mẫu.")

    confidences: np.ndarray
    if y_prob is not None:
        prob_arr = np.asarray(y_prob, dtype=np.float64)
        confidences = prob_arr[np.arange(n_samples), y_pred_arr]
    else:
        confidences = np.ones(n_samples, dtype=np.float64)

    labels = list(range(len(CLASS_NAMES)))
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)
    confusable_set = {frozenset((a, b)) for a, b in pairs}

    pair_reports: Dict[str, Dict[str, Any]] = {}
    for cls_a, cls_b in pairs:
        idx_a = CLASS_TO_IDX[cls_a]
        idx_b = CLASS_TO_IDX[cls_b]
        sup_a = int(cm[idx_a].sum())
        sup_b = int(cm[idx_b].sum())
        a_to_b = int(cm[idx_a, idx_b])
        b_to_a = int(cm[idx_b, idx_a])

        pair_errors: List[Dict[str, Any]] = []
        for i in range(n_samples):
            if (y_true_arr[i] == idx_a and y_pred_arr[i] == idx_b) or (
                y_true_arr[i] == idx_b and y_pred_arr[i] == idx_a
            ):
                pair_errors.append(
                    {
                        "index": int(i),
                        "filepath": paths_str[i],
                        "true_label": IDX_TO_CLASS[int(y_true_arr[i])],
                        "pred_label": IDX_TO_CLASS[int(y_pred_arr[i])],
                        "confidence": round(float(confidences[i]), 4),
                    }
                )
        pair_errors.sort(key=lambda item: item["confidence"], reverse=True)

        pair_key = f"{cls_a}-{cls_b}"
        pair_reports[pair_key] = {
            "pair": [cls_a, cls_b],
            "support_a": sup_a,
            "support_b": sup_b,
            f"{cls_a}_as_{cls_b}_count": a_to_b,
            f"{cls_a}_as_{cls_b}_rate": float(a_to_b / sup_a) if sup_a > 0 else 0.0,
            f"{cls_b}_as_{cls_a}_count": b_to_a,
            f"{cls_b}_as_{cls_a}_rate": float(b_to_a / sup_b) if sup_b > 0 else 0.0,
            "total_pair_confusions": a_to_b + b_to_a,
            "examples": pair_errors[:max_examples],
        }

    correct_all: List[Dict[str, Any]] = []
    incorrect_all: List[Dict[str, Any]] = []
    for i in range(n_samples):
        t_lbl = IDX_TO_CLASS[int(y_true_arr[i])]
        p_lbl = IDX_TO_CLASS[int(y_pred_arr[i])]
        entry = {
            "index": int(i),
            "filepath": paths_str[i],
            "true_label": t_lbl,
            "pred_label": p_lbl,
            "confidence": round(float(confidences[i]), 4),
            "is_confusable_pair": frozenset((t_lbl, p_lbl)) in confusable_set if t_lbl != p_lbl else False,
        }
        if t_lbl == p_lbl:
            correct_all.append(entry)
        else:
            incorrect_all.append(entry)

    correct_all.sort(key=lambda item: item["confidence"], reverse=True)
    # Ưu tiên các lỗi có độ tự tin cao và thuộc các cặp mô dễ nhầm
    incorrect_all.sort(
        key=lambda item: (bool(item["is_confusable_pair"]), item["confidence"]),
        reverse=True,
    )

    return {
        "confusable_pairs": pair_reports,
        "total_samples": int(n_samples),
        "total_correct": len(correct_all),
        "total_incorrect": len(incorrect_all),
        "correct_examples": correct_all[:max_examples],
        "incorrect_examples": incorrect_all[:max_examples],
    }


def export_representative_examples_csv(
    analysis: Dict[str, Any],
    save_path: Union[str, Path],
) -> Path:
    """Lưu danh sách các ảnh dự đoán đúng/sai tiêu biểu ra file CSV."""
    dest = Path(save_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    for group_name, key in [("correct", "correct_examples"), ("incorrect", "incorrect_examples")]:
        for item in analysis.get(key, []):
            rows.append({"outcome": group_name, **item})

    fieldnames = ["outcome", "index", "filepath", "true_label", "pred_label", "confidence", "is_confusable_pair"]
    with dest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return dest
