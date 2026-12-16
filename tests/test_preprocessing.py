"""Unit & integration tests cho Chặng 3 & Chặng 4: Macenko, Transforms, Model Factory, Metrics, Losses & Dry-run."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch

from src.evaluation.metrics import compute_classification_metrics
from src.models.factory import SUPPORTED_MODELS, build_model
from src.preprocessing.macenko import MacenkoNormalizer, build_macenko_normalizer
from src.preprocessing.transforms import (
    RandomRotate90,
    denormalize_tensor,
    get_eval_transforms,
    get_train_transforms,
)
from src.training.losses import build_criterion, compute_class_weights
from src.utils.constants import CLASS_NAMES


def _make_synthetic_he_image(size: int = 224, shift: int = 0) -> np.ndarray:
    """Tạo ảnh H&E tổng hợp có vùng nhân tím (H), mô đệm hồng (E) và khoảng sáng nền."""
    rng = np.random.default_rng(123 + shift)
    img = np.full((size, size, 3), 238, dtype=np.int16)

    # Vùng Eosin (hồng)
    img[20:140, 20:180] = np.array([225 - shift, 130 - shift, 175 - shift])
    # Vùng Hematoxylin (tím đậm)
    img[50:120, 60:150] = np.array([95 + shift, 55 + shift, 145 - shift])

    noise = rng.integers(-8, 9, size=(size, size, 3), dtype=np.int16)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def test_macenko_disabled_passthrough() -> None:
    """Khi use_macenko=False, MacenkoNormalizer trả về ảnh giống hệt đầu vào."""
    img = _make_synthetic_he_image()
    norm = build_macenko_normalizer({"preprocessing": {"use_macenko": False}})
    out, normalized_flag = norm.normalize(img)

    assert normalized_flag is False
    assert out.shape == (224, 224, 3)
    assert out.dtype == np.uint8
    assert np.array_equal(out, img)


def test_macenko_background_safe_fallback() -> None:
    """Ảnh nền trắng BACK hoặc quá ít pixel mô phải fallback an toàn, không lỗi / NaN."""
    white_img = np.full((224, 224, 3), 248, dtype=np.uint8)
    mostly_white = white_img.copy()
    mostly_white[:5, :5] = [100, 60, 140]  # < 1% diện tích mô

    norm = MacenkoNormalizer(enabled=True)
    for sample in (white_img, mostly_white):
        out, normalized_flag = norm.normalize(sample)
        assert normalized_flag is False
        assert out.shape == (224, 224, 3)
        assert out.dtype == np.uint8
        assert np.array_equal(out, sample)


def test_macenko_normalizes_he_and_fit() -> None:
    """MacenkoNormalizer chuẩn hóa được ảnh H&E tổng hợp và hỗ trợ fit() từ ảnh tham chiếu."""
    ref_img = _make_synthetic_he_image(shift=0)
    target_img = _make_synthetic_he_image(shift=15)

    norm = MacenkoNormalizer(enabled=True)
    norm.fit(ref_img)
    out, normalized_flag = norm.normalize(target_img)

    assert normalized_flag is True
    assert out.shape == (224, 224, 3)
    assert out.dtype == np.uint8
    assert np.all(np.isfinite(out))


def test_transforms_shapes_and_morphology() -> None:
    """Kiểm tra get_train_transforms & get_eval_transforms xuất tensor (3, 224, 224)."""
    arr_224 = _make_synthetic_he_image(size=224)
    arr_300 = _make_synthetic_he_image(size=300)
    pil_300 = Image.fromarray(arr_300, mode="RGB")

    train_tf = get_train_transforms(224)
    eval_tf = get_eval_transforms(224)

    for inp in (arr_224, arr_300, pil_300):
        t_train = train_tf(inp)
        t_eval = eval_tf(inp)
        assert isinstance(t_train, torch.Tensor) and t_train.shape == (3, 224, 224)
        assert isinstance(t_eval, torch.Tensor) and t_eval.shape == (3, 224, 224)
        assert t_train.dtype == torch.float32 and torch.isfinite(t_train).all()
        assert t_eval.dtype == torch.float32 and torch.isfinite(t_eval).all()

    # Eval transform phải tất định
    assert torch.equal(eval_tf(pil_300), eval_tf(pil_300))

    # RandomRotate90 bảo toàn tập giá trị pixel (không nội suy)
    rot90 = RandomRotate90(p=1.0)
    pil_224 = Image.fromarray(arr_224, mode="RGB")
    rotated = rot90(pil_224)
    assert rotated.size == (224, 224)
    assert np.sum(np.asarray(rotated)) == np.sum(arr_224)

    restored = denormalize_tensor(eval_tf(pil_224))
    assert restored.shape == (224, 224, 3) and restored.dtype == np.uint8


@pytest.mark.parametrize("model_name", SUPPORTED_MODELS)
def test_build_model_four_architectures(model_name: str) -> None:
    """Kiểm tra khởi tạo và forward pass 4 kiến trúc timm với đầu ra 9 lớp."""
    model = build_model(model_name, num_classes=9, pretrained=False)
    model.eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (2, 9)
    assert torch.isfinite(logits).all()


def test_build_model_invalid_name_raises() -> None:
    """Tên mô hình không hợp lệ phải báo ValueError."""
    with pytest.raises(ValueError):
        build_model("unknown_backbone", num_classes=9, pretrained=False)


def test_metrics_and_losses_computation() -> None:
    """Kiểm tra compute_classification_metrics (9x9 CM, per-class) và các hàm loss."""
    y_true = np.arange(9).repeat(2)
    y_pred = y_true.copy()
    y_pred[0] = 1
    y_prob = np.full((18, 9), 0.05, dtype=np.float64)
    for idx, cls_idx in enumerate(y_true):
        y_prob[idx, cls_idx] = 0.60

    metrics = compute_classification_metrics(y_true, y_pred, y_prob=y_prob)
    assert set(CLASS_NAMES) == set(metrics["per_class"].keys())
    cm = np.asarray(metrics["confusion_matrix"])
    assert cm.shape == (9, 9)
    assert 0.0 < metrics["accuracy"] < 1.0
    assert 0.0 < metrics["macro_f1"] < 1.0
    assert 0.0 < metrics["balanced_accuracy"] < 1.0
    assert metrics["auc_roc_macro"] is not None

    weights = compute_class_weights(y_true, num_classes=9)
    assert weights.shape == (9,)
    logits = torch.randn(4, 9, requires_grad=True)
    targets = torch.tensor([0, 2, 5, 8], dtype=torch.long)

    for loss_name, kw in [
        ("cross_entropy", {}),
        ("weighted_ce", {"class_weights": weights}),
        ("focal", {"class_weights": weights}),
    ]:
        criterion = build_criterion(loss_name, **kw)
        loss_val = criterion(logits, targets)
        assert loss_val.ndim == 0 and torch.isfinite(loss_val)


def test_train_cli_dry_run_end_to_end(tmp_path: Path) -> None:
    """Chạy scripts/train.py --config configs/resnet50.yaml --dry-run và xác nhận lưu best.pth + logs."""
    result = subprocess.run(
        [
            sys.executable,
            "scripts/train.py",
            "--config",
            "configs/resnet50.yaml",
            "--dry-run",
            "--dry-run-epochs",
            "2",
            "--dry-run-samples",
            "18",
            "--no-pretrained",
            "--device",
            "cpu",
            "--output-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"STDERR:\n{result.stderr}\nSTDOUT:\n{result.stdout}"

    best_ckpt = tmp_path / "checkpoints" / "resnet50_baseline" / "best.pth"
    history_csv = tmp_path / "logs" / "resnet50_baseline_history.csv"
    metrics_json = tmp_path / "metrics" / "resnet50_baseline_metrics.json"

    assert best_ckpt.is_file()
    assert history_csv.is_file()
    assert metrics_json.is_file()

    history_df = pd.read_csv(history_csv)
    assert len(history_df) == 2
    assert "val_macro_f1" in history_df.columns

    metrics_data = json.loads(metrics_json.read_text(encoding="utf-8"))
    assert len(metrics_data["best_metrics"]["confusion_matrix"]) == 9
