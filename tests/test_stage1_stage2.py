"""Unit & integration tests cho Chặng 1 & Chặng 2 trên dữ liệu giả lập (dummy images)."""

import json
from pathlib import Path
import random
import subprocess
import sys
from typing import Dict

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from scripts.check_dataset import inspect_dataset, run_dataset_checks
from src.datasets.crc_dataset import CRCDataset, load_rgb_image
from src.datasets.split_data import create_stratified_splits
from src.utils.config import load_config, save_run_metadata
from src.utils.constants import CLASS_DESCRIPTIONS_VI, CLASS_NAMES, CLASS_TO_IDX, IDX_TO_CLASS, NUM_CLASSES
from src.utils.seed import seed_everything


def _create_dummy_dataset(
    root_dir: Path,
    per_class: int = 20,
    size: tuple[int, int] = (224, 224),
) -> Dict[str, int]:
    """Tạo bộ ảnh giả lập 9 lớp gồm xen kẽ .tif, .png và .jpg."""
    exts = [".tif", ".png", ".jpg"]
    counts: Dict[str, int] = {}
    rng = np.random.default_rng(42)

    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = root_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
            img = Image.fromarray(arr, mode="RGB")
            ext = exts[(cls_idx + i) % len(exts)]
            img.save(cls_dir / f"{cls_name}_{i:03d}{ext}")
        counts[cls_name] = per_class
    return counts


def test_constants_order_and_mappings() -> None:
    """Kiểm tra CLASS_NAMES đúng thứ tự alphabet ADI->TUM và ánh xạ 2 chiều khớp."""
    assert NUM_CLASSES == 9
    assert list(CLASS_NAMES) == sorted(CLASS_NAMES)
    assert CLASS_NAMES[0] == "ADI" and CLASS_NAMES[-1] == "TUM"
    assert len(CLASS_TO_IDX) == 9 and len(IDX_TO_CLASS) == 9
    for idx, name in enumerate(CLASS_NAMES):
        assert CLASS_TO_IDX[name] == idx
        assert IDX_TO_CLASS[idx] == name
        assert name in CLASS_DESCRIPTIONS_VI and len(CLASS_DESCRIPTIONS_VI[name]) > 0


def test_seed_everything_reproducibility() -> None:
    """Kiểm tra seed_everything cố định đồng nhất random, numpy và torch."""
    seed_everything(42)
    r1 = random.random()
    n1 = float(np.random.rand())
    t1 = torch.rand(3)

    seed_everything(42)
    r2 = random.random()
    n2 = float(np.random.rand())
    t2 = torch.rand(3)

    assert r1 == r2
    assert n1 == n2
    assert torch.equal(t1, t2)

    with pytest.raises(ValueError):
        seed_everything(-1)


def test_config_load_merge_and_snapshot(tmp_path: Path) -> None:
    """Kiểm tra merge base.yaml + resnet50.yaml, kiểu dữ liệu số học và lưu snapshot."""
    cfg = load_config("configs/resnet50.yaml")
    assert cfg["project"]["seed"] == 42
    assert cfg["project"]["num_classes"] == 9
    assert cfg["data"]["img_size"] == 224
    assert cfg["data"]["val_ratio"] == pytest.approx(0.15)
    assert cfg["preprocessing"]["use_macenko"] is False
    assert cfg["training"]["batch_size"] == 64
    assert cfg["training"]["optimizer"] == "adamw"
    assert isinstance(cfg["training"]["lr"], float) and cfg["training"]["lr"] == pytest.approx(1e-4)
    assert isinstance(cfg["training"]["weight_decay"], float) and cfg["training"]["weight_decay"] == pytest.approx(1e-2)
    assert cfg["training"]["scheduler"] == "cosine"
    assert cfg["training"]["epochs"] == 25
    assert cfg["training"]["patience"] == 15

    snap_path = save_run_metadata(cfg, tmp_path)
    assert snap_path.is_file()
    reloaded = load_config(snap_path)
    assert "run_metadata" in reloaded
    assert "torch_version" in reloaded["run_metadata"]


def test_stratified_split_reproducible_and_isolated(tmp_path: Path) -> None:
    """Kiểm tra StratifiedShuffleSplit 85/15 (patch-level), seed=42 và chống rò rỉ với 7K."""
    train_root = tmp_path / "NCT-CRC-HE-100K"
    test_root = tmp_path / "CRC-VAL-HE-7K"
    splits_dir = tmp_path / "splits"
    _create_dummy_dataset(train_root, per_class=20)
    _create_dummy_dataset(test_root, per_class=4)

    train_csv, val_csv = create_stratified_splits(
        data_dir=train_root,
        output_dir=splits_dir,
        val_ratio=0.15,
        seed=42,
        external_test_dir=test_root,
    )
    assert train_csv.is_file() and val_csv.is_file()
    summary = json.loads((splits_dir / "split_summary.json").read_text(encoding="utf-8"))
    assert summary["split_type"] == "patch-level stratified split"
    assert summary["train_count"] == 153
    assert summary["val_count"] == 27

    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    assert len(train_df) == 153 and len(val_df) == 27
    assert set(train_df["filepath"]).isdisjoint(set(val_df["filepath"]))
    assert all(cnt == 17 for cnt in train_df["label"].value_counts().to_dict().values())
    assert all(cnt == 3 for cnt in val_df["label"].value_counts().to_dict().values())

    # Chạy lại lần 2 phải ra kết quả giống hệt
    splits_dir_2 = tmp_path / "splits_2"
    train_csv_2, val_csv_2 = create_stratified_splits(
        data_dir=train_root,
        output_dir=splits_dir_2,
        val_ratio=0.15,
        seed=42,
    )
    assert train_csv.read_text(encoding="utf-8") == train_csv_2.read_text(encoding="utf-8")
    assert val_csv.read_text(encoding="utf-8") == val_csv_2.read_text(encoding="utf-8")

    # Trộn/trùng thư mục train và external test phải báo lỗi
    with pytest.raises(ValueError):
        create_stratified_splits(
            data_dir=train_root,
            output_dir=splits_dir,
            external_test_dir=train_root,
        )


def test_crc_dataset_csv_and_imagefolder_and_errors(tmp_path: Path) -> None:
    """Kiểm tra CRCDataset đọc được .tif/.png/.jpg từ CSV & ImageFolder và báo lỗi ảnh hỏng."""
    train_root = tmp_path / "NCT-CRC-HE-100K"
    splits_dir = tmp_path / "splits"
    _create_dummy_dataset(train_root, per_class=10)
    train_csv, _ = create_stratified_splits(train_root, splits_dir, val_ratio=0.2, seed=42)

    tf = transforms.Compose([transforms.ToTensor()])
    ds_csv = CRCDataset.from_csv(train_csv, transform=tf)
    ds_dir = CRCDataset.from_directory(train_root, transform=tf)

    assert len(ds_csv) == 72
    assert len(ds_dir) == 90

    img_tensor, label = ds_csv[0]
    assert isinstance(img_tensor, torch.Tensor)
    assert img_tensor.shape == (3, 224, 224)
    assert 0 <= label < 9

    loader = DataLoader(ds_csv, batch_size=8, shuffle=False)
    batch_imgs, batch_labels = next(iter(loader))
    assert batch_imgs.shape == (8, 3, 224, 224)
    assert batch_labels.shape == (8,)

    # Kiểm tra lỗi với file rỗng & file sai định dạng
    empty_tif = tmp_path / "empty.tif"
    empty_tif.write_bytes(b"")
    with pytest.raises(ValueError):
        load_rgb_image(empty_tif)


def test_check_dataset_pass_and_detects_anomalies(tmp_path: Path) -> None:
    """Kiểm tra scripts/check_dataset.py phát hiện đúng ảnh hỏng, sai kích thước, sai kênh màu & CLI exit code."""
    train_root = tmp_path / "NCT-CRC-HE-100K"
    test_root = tmp_path / "CRC-VAL-HE-7K"
    _create_dummy_dataset(train_root, per_class=4, size=(224, 224))
    _create_dummy_dataset(test_root, per_class=4, size=(224, 224))

    report_ok = run_dataset_checks(train_root, test_root, show_progress=False)
    assert report_ok["overall_passed"] is True
    assert report_ok["alignment"]["aligned"] is True

    # Kiểm tra CLI trả exit code 0 trên dữ liệu sạch
    res_ok = subprocess.run(
        [
            sys.executable,
            "scripts/check_dataset.py",
            "--train-dir",
            str(train_root),
            "--test-dir",
            str(test_root),
            "--no-progress",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_ok.returncode == 0

    # Tiêm lỗi: ảnh rỗng, ảnh sai size (128x128), ảnh grayscale (1 kênh)
    (train_root / "ADI" / "corrupted.tif").write_bytes(b"")
    Image.new("RGB", (128, 128)).save(train_root / "TUM" / "wrong_size.png")
    Image.new("L", (224, 224)).save(train_root / "MUC" / "grayscale.png")

    bad_report = inspect_dataset(train_root, show_progress=False)
    assert bad_report["passed"] is False
    assert len(bad_report["corrupted_files"]) == 1
    assert len(bad_report["size_mismatches"]) == 1
    assert len(bad_report["channel_mismatches"]) == 1

    # Kiểm tra CLI trả exit code 1 khi có lỗi
    res_bad = subprocess.run(
        [
            sys.executable,
            "scripts/check_dataset.py",
            "--train-dir",
            str(train_root),
            "--skip-test",
            "--no-progress",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_bad.returncode == 1
