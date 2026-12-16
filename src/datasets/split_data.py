"""Kiểm tra khớp nhãn 9 lớp và chia Stratified Split 85/15 (patch-level) trên NCT-CRC-HE-100K.

Lưu ý phương pháp luận:
- Bộ dữ liệu NCT-CRC-HE-100K chỉ cung cấp các patch 224x224 theo nhãn lớp (không kèm ID bệnh nhân/WSI),
  vì vậy phép chia 85% Train / 15% Validation được thực hiện ở mức **patch-level stratified split**.
- Bộ dữ liệu CRC-VAL-HE-7K được giữ tách biệt hoàn toàn làm **Independent External Test Set**,
  tuyệt đối không trộn vào quá trình chia tập 100K.
"""

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

if __package__ in (None, ""):
    _PROJECT_ROOT = Path(__file__).resolve().parents[2]
    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))

from src.datasets.crc_dataset import is_supported_image
from src.utils.config import load_config
from src.utils.constants import CLASS_NAMES, CLASS_TO_IDX


def scan_image_folder(
    data_dir: Union[str, Path],
    strict_classes: bool = True,
) -> List[Tuple[Path, str, int]]:
    """Quét thư mục ImageFolder, kiểm tra khớp 9 lớp CLASS_TO_IDX và thu thập danh sách ảnh."""
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu: {root}")

    subdirs = sorted([p for p in root.iterdir() if p.is_dir()], key=lambda p: p.name)
    found_classes = {p.name for p in subdirs}
    expected_classes = set(CLASS_TO_IDX.keys())

    if strict_classes:
        missing = sorted(expected_classes - found_classes)
        unexpected = sorted(found_classes - expected_classes)
        if missing or unexpected:
            raise ValueError(
                f"Thư mục lớp tại {root} không khớp CLASS_TO_IDX. Thiếu: {missing}, Dư: {unexpected}"
            )

    records: List[Tuple[Path, str, int]] = []
    for class_name in CLASS_NAMES:
        class_dir = root / class_name
        if not class_dir.is_dir():
            continue
        label_idx = CLASS_TO_IDX[class_name]
        for file_path in sorted(class_dir.iterdir(), key=lambda p: p.name):
            if file_path.is_file() and is_supported_image(file_path):
                records.append((file_path, class_name, label_idx))

    if not records:
        raise ValueError(f"Không tìm thấy ảnh hợp lệ nào trong thư mục: {root}")
    return records


def _format_manifest_path(file_path: Path, relative_to: Optional[Path]) -> str:
    """Định dạng đường dẫn lưu vào CSV (ưu tiên POSIX tương đối theo relative_to nếu có thể)."""
    if relative_to is not None:
        try:
            return file_path.resolve().relative_to(relative_to.resolve()).as_posix()
        except ValueError:
            pass
    try:
        return file_path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return file_path.resolve().as_posix()


def _ensure_external_test_isolation(train_dir: Path, external_test_dir: Path) -> None:
    """Đảm bảo thư mục Train/Val (100K) và External Test (7K) hoàn toàn tách biệt."""
    resolved_train = train_dir.resolve()
    resolved_test = external_test_dir.resolve()
    if resolved_train == resolved_test:
        raise ValueError(
            f"Phát hiện rò rỉ dữ liệu: train_dir và external_test_dir trùng nhau ({resolved_train})."
        )
    if resolved_train in resolved_test.parents or resolved_test in resolved_train.parents:
        raise ValueError(
            "Phát hiện rò rỉ dữ liệu: train_dir và external_test_dir nằm lồng nhau "
            f"({resolved_train} vs {resolved_test})."
        )


def create_stratified_splits(
    data_dir: Union[str, Path],
    output_dir: Union[str, Path],
    val_ratio: float = 0.15,
    seed: int = 42,
    external_test_dir: Optional[Union[str, Path]] = None,
    relative_to: Optional[Union[str, Path]] = None,
) -> Tuple[Path, Path]:
    """Chia Stratified Train/Val (85/15, patch-level) cố định theo seed và xuất CSV manifest."""
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio phải nằm trong khoảng (0, 1), nhận được: {val_ratio!r}")

    data_path = Path(data_dir)
    if external_test_dir is not None:
        _ensure_external_test_isolation(data_path, Path(external_test_dir))

    records = scan_image_folder(data_path, strict_classes=True)
    rel_base = Path(relative_to) if relative_to is not None else None

    filepaths = [_format_manifest_path(rec[0], rel_base) for rec in records]
    labels = [rec[1] for rec in records]
    label_indices = [rec[2] for rec in records]

    class_counts: Dict[str, int] = {name: 0 for name in CLASS_NAMES}
    for name in labels:
        class_counts[name] += 1
    empty_or_tiny = {name: cnt for name, cnt in class_counts.items() if cnt < 2}
    if empty_or_tiny:
        raise ValueError(f"Mỗi lớp cần tối thiểu 2 ảnh để chia stratified split, phát hiện: {empty_or_tiny}")

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    train_indices, val_indices = next(splitter.split(filepaths, label_indices))

    train_set = set(train_indices.tolist())
    val_set = set(val_indices.tolist())
    if train_set & val_set:
        raise RuntimeError("Lỗi nội bộ: phát hiện mẫu trùng lặp giữa Train và Val.")

    train_df = pd.DataFrame(
        {
            "filepath": [filepaths[i] for i in train_indices],
            "label": [labels[i] for i in train_indices],
            "label_idx": [label_indices[i] for i in train_indices],
        }
    )
    val_df = pd.DataFrame(
        {
            "filepath": [filepaths[i] for i in val_indices],
            "label": [labels[i] for i in val_indices],
            "label_idx": [label_indices[i] for i in val_indices],
        }
    )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    train_csv_path = out_path / "train_split.csv"
    val_csv_path = out_path / "val_split.csv"
    summary_json_path = out_path / "split_summary.json"

    train_df.to_csv(train_csv_path, index=False)
    val_df.to_csv(val_csv_path, index=False)

    summary = {
        "split_type": "patch-level stratified split",
        "note": (
            "NCT-CRC-HE-100K được chia 85/15 theo tầng ở mức patch-level. "
            "CRC-VAL-HE-7K được giữ tách biệt hoàn toàn làm Independent External Test Set."
        ),
        "seed": seed,
        "val_ratio": val_ratio,
        "total_images": len(records),
        "train_count": len(train_df),
        "val_count": len(val_df),
        "per_class_counts": {
            cls_name: {
                "total": class_counts[cls_name],
                "train": int((train_df["label"] == cls_name).sum()),
                "val": int((val_df["label"] == cls_name).sum()),
            }
            for cls_name in CLASS_NAMES
        },
    }
    summary_json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    return train_csv_path, val_csv_path


def parse_args() -> argparse.Namespace:
    """Phân tích tham số dòng lệnh cho script chia tập dữ liệu."""
    parser = argparse.ArgumentParser(
        description="Tạo Stratified Split 85/15 (patch-level) cho NCT-CRC-HE-100K."
    )
    parser.add_argument("--config", type=str, default="configs/base.yaml", help="Đường dẫn file YAML config.")
    parser.add_argument("--data-dir", type=str, default=None, help="Ghi đè đường dẫn thư mục NCT-CRC-HE-100K.")
    parser.add_argument("--output-dir", type=str, default=None, help="Ghi đè thư mục lưu CSV manifest.")
    parser.add_argument("--val-ratio", type=float, default=None, help="Tỷ lệ tập Validation (mặc định 0.15).")
    parser.add_argument("--seed", type=int, default=None, help="Random seed cố định (mặc định 42).")
    parser.add_argument(
        "--external-test-dir",
        type=str,
        default=None,
        help="Đường dẫn CRC-VAL-HE-7K để kiểm tra tách biệt chống rò rỉ dữ liệu.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point CLI tạo file train_split.csv và val_split.csv."""
    args = parse_args()
    cfg = load_config(args.config)
    data_cfg = cfg.get("data", {})
    proj_cfg = cfg.get("project", {})

    data_dir = args.data_dir or data_cfg.get("train_dir", "data/NCT-CRC-HE-100K")
    output_dir = args.output_dir or data_cfg.get("splits_dir", "data/splits")
    val_ratio = args.val_ratio if args.val_ratio is not None else float(data_cfg.get("val_ratio", 0.15))
    seed = args.seed if args.seed is not None else int(proj_cfg.get("seed", 42))
    external_test_dir = args.external_test_dir or data_cfg.get("test_dir")

    train_csv, val_csv = create_stratified_splits(
        data_dir=data_dir,
        output_dir=output_dir,
        val_ratio=val_ratio,
        seed=seed,
        external_test_dir=external_test_dir,
    )
    print(f"[INFO] Đã tạo patch-level stratified split (seed={seed}, val_ratio={val_ratio}):")
    print(f"  - Train manifest: {train_csv}")
    print(f"  - Val manifest  : {val_csv}")
    print("  - Lưu ý: CRC-VAL-HE-7K được giữ tách biệt làm Independent External Test Set.")


if __name__ == "__main__":
    main()
