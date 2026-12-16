"""Entry point huấn luyện mô hình phân loại mô bệnh học CRC (hỗ trợ --dry-run)."""

import argparse
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

if __package__ in (None, ""):
    _PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))

from src.datasets.crc_dataset import CRCDataset
from src.models.factory import build_model_from_config
from src.preprocessing.macenko import build_macenko_normalizer
from src.preprocessing.transforms import get_eval_transforms, get_train_transforms
from src.training.losses import compute_class_weights
from src.training.trainer import Trainer
from src.utils.config import load_config, save_run_metadata
from src.utils.constants import CLASS_NAMES, DEFAULT_IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD
from src.utils.seed import seed_everything, seed_worker


def parse_args() -> argparse.Namespace:
    """Phân tích tham số dòng lệnh cho pipeline huấn luyện."""
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình phân loại mô bệnh học CRC.")
    parser.add_argument("--config", type=str, required=True, help="Đường dẫn YAML config của mô hình.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chạy thử nhanh 1-2 epoch trên tập mẫu nhỏ (tự tạo ảnh giả lập nếu chưa có dữ liệu thật).",
    )
    parser.add_argument("--dry-run-epochs", type=int, default=2, help="Số epoch khi chạy --dry-run.")
    parser.add_argument("--dry-run-samples", type=int, default=36, help="Số ảnh mẫu train khi --dry-run.")

    macenko_group = parser.add_mutually_exclusive_group()
    macenko_group.add_argument("--use-macenko", action="store_true", help="Bật chuẩn hóa Macenko.")
    macenko_group.add_argument("--no-macenko", action="store_true", help="Tắt chuẩn hóa Macenko.")

    parser.add_argument("--exp-name", type=str, default=None, help="Tên riêng cho lần thử nghiệm (tránh ghi đè checkpoint/log cũ).")
    parser.add_argument("--weighted-ce", action="store_true", help="Bật Weighted CrossEntropyLoss theo tần suất lớp.")
    parser.add_argument("--no-pretrained", action="store_true", help="Không tải trọng số ImageNet pretrained.")
    parser.add_argument("--epochs", type=int, default=None, help="Ghi đè số epoch.")
    parser.add_argument("--batch-size", type=int, default=None, help="Ghi đè batch_size.")
    parser.add_argument("--lr", type=float, default=None, help="Ghi đè learning rate.")
    parser.add_argument("--weight-decay", type=float, default=None, help="Ghi đè weight_decay.")
    parser.add_argument("--drop-rate", type=float, default=None, help="Ghi đè dropout rate của classifier head.")
    parser.add_argument("--drop-path-rate", type=float, default=None, help="Ghi đè drop_path_rate (stochastic depth).")
    parser.add_argument("--label-smoothing", type=float, default=None, help="Ghi đè label_smoothing cho CrossEntropyLoss.")
    parser.add_argument("--patience", type=int, default=None, help="Ghi đè số epoch early stopping patience.")
    parser.add_argument("--optimizer", type=str, default=None, help="Ghi đè optimizer (ví dụ: adamw, sgd).")
    parser.add_argument("--warmup-epochs", type=int, default=None, help="Ghi đè số warmup epochs.")
    parser.add_argument("--seed", type=int, default=None, help="Ghi đè random seed.")
    parser.add_argument("--device", type=str, default=None, help="Thiết bị chạy ('cuda' hoặc 'cpu').")
    parser.add_argument("--output-dir", type=str, default=None, help="Thư mục gốc lưu checkpoint/logs/metrics.")
    return parser.parse_args()


def _create_ephemeral_samples(
    tmp_dir: Path,
    num_train: int,
    num_val: int,
    img_size: int,
) -> Tuple[List[Tuple[Path, int]], List[Tuple[Path, int]]]:
    """Tạo bộ ảnh giả lập 9 lớp trong thư mục tạm phục vụ --dry-run khi chưa tải dataset."""
    rng = np.random.default_rng(42)
    train_samples: List[Tuple[Path, int]] = []
    val_samples: List[Tuple[Path, int]] = []

    for split_name, count, bucket in [
        ("train", num_train, train_samples),
        ("val", num_val, val_samples),
    ]:
        split_dir = tmp_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            label_idx = i % len(CLASS_NAMES)
            arr = rng.integers(30, 230, size=(img_size, img_size, 3), dtype=np.uint8)
            fp = split_dir / f"{CLASS_NAMES[label_idx]}_{i:04d}.png"
            Image.fromarray(arr, mode="RGB").save(fp)
            bucket.append((fp, label_idx))

    return train_samples, val_samples


def _subsample_stratified(samples: List[Tuple[Path, int]], max_samples: int) -> List[Tuple[Path, int]]:
    """Lấy mẫu nhỏ phân bổ đều qua các lớp có mặt để chạy --dry-run trên dữ liệu thật."""
    if len(samples) <= max_samples:
        return samples
    by_class: Dict[int, List[Tuple[Path, int]]] = {}
    for item in samples:
        by_class.setdefault(item[1], []).append(item)

    selected: List[Tuple[Path, int]] = []
    idx = 0
    while len(selected) < max_samples:
        added_any = False
        for cls_idx in sorted(by_class.keys()):
            cls_list = by_class[cls_idx]
            if idx < len(cls_list):
                selected.append(cls_list[idx])
                added_any = True
                if len(selected) >= max_samples:
                    break
        if not added_any:
            break
        idx += 1
    return selected


def run_training(args: argparse.Namespace) -> Dict[str, Any]:
    """Thiết lập cấu hình, nạp dữ liệu, khởi tạo mô hình và chạy huấn luyện."""
    cfg = load_config(args.config)
    proj_cfg = cfg.setdefault("project", {})
    data_cfg = cfg.setdefault("data", {})
    prep_cfg = cfg.setdefault("preprocessing", {})
    train_cfg = cfg.setdefault("training", {})
    model_cfg = cfg.setdefault("model", {})

    if args.use_macenko:
        prep_cfg["use_macenko"] = True
    elif args.no_macenko:
        prep_cfg["use_macenko"] = False

    if getattr(args, "exp_name", None):
        cfg["experiment_name"] = str(args.exp_name).strip()
    if args.weighted_ce:
        train_cfg["loss"] = "weighted_ce"
    if args.no_pretrained:
        model_cfg["pretrained"] = False
    if args.epochs is not None:
        train_cfg["epochs"] = int(args.epochs)
    if args.batch_size is not None:
        train_cfg["batch_size"] = int(args.batch_size)
    if args.lr is not None:
        train_cfg["lr"] = float(args.lr)
    if getattr(args, "weight_decay", None) is not None:
        train_cfg["weight_decay"] = float(args.weight_decay)
    if getattr(args, "drop_rate", None) is not None:
        model_cfg["drop_rate"] = float(args.drop_rate)
    if getattr(args, "drop_path_rate", None) is not None:
        model_cfg["drop_path_rate"] = float(args.drop_path_rate)
    if getattr(args, "label_smoothing", None) is not None:
        train_cfg["label_smoothing"] = float(args.label_smoothing)
    if getattr(args, "patience", None) is not None:
        train_cfg["patience"] = int(args.patience)
    if getattr(args, "optimizer", None):
        train_cfg["optimizer"] = str(args.optimizer).strip().lower()
    if getattr(args, "warmup_epochs", None) is not None:
        train_cfg["warmup_epochs"] = int(args.warmup_epochs)
    if getattr(args, "seed", None) is not None:
        proj_cfg["seed"] = int(args.seed)

    seed = int(proj_cfg.get("seed", 42))
    seed_everything(seed)

    img_size = int(data_cfg.get("img_size", DEFAULT_IMG_SIZE))
    mean = prep_cfg.get("imagenet_mean", IMAGENET_MEAN)
    std = prep_cfg.get("imagenet_std", IMAGENET_STD)
    normalizer = build_macenko_normalizer(cfg)

    train_tf = get_train_transforms(img_size=img_size, mean=mean, std=std)
    eval_tf = get_eval_transforms(img_size=img_size, mean=mean, std=std)

    device_str = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)

    train_csv = Path(data_cfg.get("train_csv", "data/splits/train_split.csv"))
    val_csv = Path(data_cfg.get("val_csv", "data/splits/val_split.csv"))

    tmp_ctx = tempfile.TemporaryDirectory() if args.dry_run else None
    try:
        if args.dry_run:
            train_cfg["epochs"] = int(args.dry_run_epochs)
            train_cfg["batch_size"] = min(int(train_cfg.get("batch_size", 64)), 8)
            num_workers = 0
            if train_csv.is_file() and val_csv.is_file():
                base_train = CRCDataset.from_csv(train_csv)
                base_val = CRCDataset.from_csv(val_csv)
                tr_samples = _subsample_stratified(base_train.samples, max(9, int(args.dry_run_samples)))
                va_samples = _subsample_stratified(base_val.samples, max(9, int(args.dry_run_samples) // 2))
            else:
                assert tmp_ctx is not None
                tr_samples, va_samples = _create_ephemeral_samples(
                    Path(tmp_ctx.name),
                    num_train=max(9, int(args.dry_run_samples)),
                    num_val=max(9, int(args.dry_run_samples) // 2),
                    img_size=img_size,
                )
            train_ds = CRCDataset(samples=tr_samples, transform=train_tf, normalizer=normalizer)
            val_ds = CRCDataset(samples=va_samples, transform=eval_tf, normalizer=normalizer)
        else:
            if not train_csv.is_file() or not val_csv.is_file():
                raise FileNotFoundError(
                    f"Không tìm thấy manifest split ({train_csv}, {val_csv}). "
                    "Hãy chạy 'python -m src.datasets.split_data --config configs/base.yaml' trước "
                    "hoặc dùng '--dry-run' để chạy thử trên ảnh giả lập."
                )
            num_workers = int(data_cfg.get("num_workers", 4))
            train_ds = CRCDataset.from_csv(train_csv, transform=train_tf, normalizer=normalizer)
            val_ds = CRCDataset.from_csv(val_csv, transform=eval_tf, normalizer=normalizer)

        pin_memory = bool(data_cfg.get("pin_memory", True)) and device.type == "cuda"
        generator = torch.Generator().manual_seed(seed)

        train_loader = DataLoader(
            train_ds,
            batch_size=int(train_cfg.get("batch_size", 64)),
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_init_fn=seed_worker if num_workers > 0 else None,
            generator=generator,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=int(train_cfg.get("batch_size", 64)),
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_init_fn=seed_worker if num_workers > 0 else None,
        )

        class_weights = None
        if str(train_cfg.get("loss", "cross_entropy")).lower() == "weighted_ce":
            train_labels = [lbl for _, lbl in train_ds.samples]
            class_weights = compute_class_weights(train_labels)

        model = build_model_from_config(cfg)
        trainer = Trainer(
            model=model,
            config=cfg,
            device=device,
            class_weights=class_weights,
            output_dir=args.output_dir,
            show_progress=not args.dry_run,
        )

        save_run_metadata(
            cfg,
            trainer.logs_dir,
            filename=f"{trainer.experiment_name}_config_snapshot.yaml",
        )
        return trainer.fit(train_loader, val_loader)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main() -> None:
    """Entry point CLI."""
    args = parse_args()
    summary = run_training(args)
    print(
        f"[DONE] Huấn luyện hoàn tất | best_epoch={summary['best_epoch']} | "
        f"best_val_macro_f1={summary['best_val_macro_f1']:.4f} | "
        f"checkpoint={summary['best_checkpoint']}"
    )


if __name__ == "__main__":
    main()
