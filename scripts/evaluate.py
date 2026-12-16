"""Entry point đánh giá độc lập mô hình trên tập kiểm thử ngoài CRC-VAL-HE-7K."""

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

if __package__ in (None, ""):
    _PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))

from src.datasets.crc_dataset import CRCDataset
from src.datasets.split_data import _ensure_external_test_isolation
from src.evaluation.benchmark import benchmark_model
from src.evaluation.confusion import (
    analyze_confusable_pairs,
    export_representative_examples_csv,
    save_confusion_matrices,
)
from src.evaluation.metrics import compute_classification_metrics
from src.models.factory import load_model_from_checkpoint
from src.preprocessing.macenko import MacenkoNormalizer
from src.preprocessing.transforms import get_eval_transforms
from src.utils.config import load_config
from src.utils.constants import CLASS_NAMES, DEFAULT_IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD


def parse_args() -> argparse.Namespace:
    """Phân tích tham số dòng lệnh cho script đánh giá độc lập trên CRC-VAL-HE-7K."""
    parser = argparse.ArgumentParser(description="Đánh giá mô hình trên tập độc lập CRC-VAL-HE-7K.")
    parser.add_argument("--config", type=str, required=True, help="Đường dẫn YAML config của mô hình.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Đường dẫn file trọng số .pth.")
    parser.add_argument("--exp-name", type=str, default=None, help="Tên riêng của lần thử nghiệm để lưu kết quả đánh giá.")
    parser.add_argument("--test-dir", type=str, default=None, help="Ghi đè đường dẫn CRC-VAL-HE-7K.")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size khi đánh giá.")
    parser.add_argument("--num-workers", type=int, default=0, help="Số worker cho DataLoader.")
    parser.add_argument("--device", type=str, default=None, help="Thiết bị chạy ('cuda' hoặc 'cpu').")
    parser.add_argument("--output-dir", type=str, default=None, help="Ghi đè thư mục gốc results/.")
    parser.add_argument("--with-benchmark", action="store_true", help="Đo kèm Params, FLOPs và latency.")
    parser.add_argument("--no-progress", action="store_true", help="Tắt thanh tiến trình tqdm.")
    return parser.parse_args()


def _save_per_class_csv(per_class: Dict[str, Dict[str, Any]], save_path: Path) -> Path:
    """Lưu bảng chỉ số Precision/Recall/F1/Support từng lớp ra file CSV."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["class_name", "precision", "recall", "f1", "support"]
    with save_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for cls_name in CLASS_NAMES:
            stats = per_class.get(cls_name, {})
            writer.writerow(
                {
                    "class_name": cls_name,
                    "precision": round(float(stats.get("precision", 0.0)), 6),
                    "recall": round(float(stats.get("recall", 0.0)), 6),
                    "f1": round(float(stats.get("f1", 0.0)), 6),
                    "support": int(stats.get("support", 0)),
                }
            )
    return save_path


@torch.no_grad()
def evaluate_external_test(args: argparse.Namespace) -> Dict[str, Any]:
    """Đánh giá mô hình trên tập kiểm thử độc lập CRC-VAL-HE-7K và xuất báo cáo đầy đủ."""
    cfg = load_config(args.config)
    data_cfg = cfg.get("data", {})
    prep_cfg = cfg.get("preprocessing", {})
    train_cfg = cfg.get("training", {})
    paths_cfg = cfg.get("paths", {})
    model_cfg = cfg.get("model", {})

    train_dir = Path(data_cfg.get("train_dir", "data/NCT-CRC-HE-100K"))
    test_dir = Path(args.test_dir or data_cfg.get("test_dir", "data/CRC-VAL-HE-7K"))

    # Ràng buộc bắt buộc: CRC-VAL-HE-7K phải tách biệt tuyệt đối với tập 100K
    _ensure_external_test_isolation(train_dir, test_dir)

    device_str = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)

    configured_model_name = model_cfg.get("name")
    model, model_name, ckpt_meta = load_model_from_checkpoint(
        checkpoint_path=args.checkpoint,
        model_name=configured_model_name,
        device=device,
    )

    ckpt_prep = ckpt_meta.get("config", {}).get("preprocessing", {})
    use_macenko = bool(ckpt_prep.get("use_macenko", prep_cfg.get("use_macenko", False)))
    img_size = int(data_cfg.get("img_size", DEFAULT_IMG_SIZE))
    mean = prep_cfg.get("imagenet_mean", IMAGENET_MEAN)
    std = prep_cfg.get("imagenet_std", IMAGENET_STD)

    normalizer = MacenkoNormalizer(enabled=use_macenko)
    eval_tf = get_eval_transforms(img_size=img_size, mean=mean, std=std)
    test_ds = CRCDataset.from_directory(test_dir, transform=eval_tf, normalizer=normalizer)

    batch_size = int(args.batch_size or train_cfg.get("batch_size", 64))
    loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=(device.type == "cuda"),
    )

    all_probs: List[np.ndarray] = []
    all_preds: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    iterator = tqdm(loader, desc=f"Evaluating {model_name} on {test_dir.name}", disable=bool(args.no_progress))
    for images, targets in iterator:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        all_probs.append(probs.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_targets.append(targets.numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs)
    filepaths = [fp for fp, _ in test_ds.samples]

    metrics = compute_classification_metrics(y_true, y_pred, y_prob=y_prob, class_names=CLASS_NAMES)
    pair_analysis = analyze_confusable_pairs(y_true, y_pred, filepaths=filepaths, y_prob=y_prob)

    exp_name = str(
        getattr(args, "exp_name", None)
        or ckpt_meta.get("experiment_name")
        or cfg.get("experiment_name")
        or model_name
    )
    if args.output_dir:
        out_root = Path(args.output_dir)
        metrics_dir = out_root / "metrics"
        figures_dir = out_root / "figures"
    else:
        metrics_dir = Path(paths_cfg.get("metrics_dir", "results/metrics"))
        figures_dir = Path(paths_cfg.get("figures_dir", "results/figures"))

    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    prefix = f"{exp_name}_external_test"
    cm_paths = save_confusion_matrices(y_true, y_pred, output_dir=figures_dir, prefix=prefix)
    per_class_csv = _save_per_class_csv(metrics["per_class"], metrics_dir / f"{prefix}_per_class.csv")
    examples_csv = export_representative_examples_csv(pair_analysis, metrics_dir / f"{prefix}_examples.csv")

    bench_stats = None
    if args.with_benchmark:
        bench_stats = benchmark_model(model, device=device, img_size=img_size, warmup_runs=3, timed_runs=10)

    effective_cfg = ckpt_meta.get("config") or cfg
    eff_train = effective_cfg.get("training", {})
    eff_model = effective_cfg.get("model", {})
    hyperparameters = {
        "lr": eff_train.get("lr"),
        "batch_size": eff_train.get("batch_size"),
        "epochs": eff_train.get("epochs"),
        "optimizer": eff_train.get("optimizer"),
        "weight_decay": eff_train.get("weight_decay"),
        "drop_rate": eff_model.get("drop_rate"),
        "drop_path_rate": eff_model.get("drop_path_rate"),
        "label_smoothing": eff_train.get("label_smoothing"),
        "loss": eff_train.get("loss"),
        "use_macenko": use_macenko,
    }

    report_payload: Dict[str, Any] = {
        "experiment_name": exp_name,
        "model_name": model_name,
        "checkpoint": str(args.checkpoint),
        "external_test_dir": str(test_dir),
        "num_test_samples": len(test_ds),
        "use_macenko": use_macenko,
        "hyperparameters": hyperparameters,
        "metrics": metrics,
        "error_analysis": pair_analysis,
        "benchmark": bench_stats,
        "artifacts": {
            "confusion_matrix_counts": str(cm_paths["counts"]),
            "confusion_matrix_normalized": str(cm_paths["normalized"]),
            "per_class_csv": str(per_class_csv),
            "examples_csv": str(examples_csv),
        },
    }
    json_path = metrics_dir / f"{prefix}_metrics.json"
    json_path.write_text(json.dumps(report_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    report_payload["artifacts"]["metrics_json"] = str(json_path)
    return report_payload


def main() -> None:
    """Entry point CLI."""
    args = parse_args()
    report = evaluate_external_test(args)
    m = report["metrics"]
    auc_str = f"{m['auc_roc_macro']:.4f}" if m["auc_roc_macro"] is not None else "N/A"
    print(
        f"[EVAL DONE] {report['model_name']} | samples={report['num_test_samples']} | "
        f"Acc={m['accuracy']:.4f} | Macro-F1={m['macro_f1']:.4f} | "
        f"BalAcc={m['balanced_accuracy']:.4f} | AUC-ROC={auc_str}"
    )
    print(f"  - Metrics JSON: {report['artifacts']['metrics_json']}")
    print(f"  - Confusion Matrices: {report['artifacts']['confusion_matrix_normalized']}")


if __name__ == "__main__":
    main()
