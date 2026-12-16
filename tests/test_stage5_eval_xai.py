"""Unit & integration tests cho Chặng 5: Confusion Matrix, Benchmark, Grad-CAM (4 kiến trúc) & CLI Evaluate."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from scripts.evaluate import evaluate_external_test
from scripts.export_gradcam import export_gradcam_samples
from src.evaluation.benchmark import benchmark_model
from src.evaluation.confusion import analyze_confusable_pairs, save_confusion_matrices
from src.explainability.gradcam import (
    generate_gradcam_overlay,
    save_gradcam_comparison,
    swin_reshape_transform,
)
from src.models.factory import SUPPORTED_MODELS, build_model
from src.utils.constants import CLASS_NAMES, CLASS_TO_IDX


def _build_dummy_external_test_dir(root_dir: Path, per_class: int = 2) -> None:
    """Tạo thư mục ảnh giả lập 9 lớp cho tập kiểm thử độc lập CRC-VAL-HE-7K."""
    rng = np.random.default_rng(99)
    for cls_name in CLASS_NAMES:
        cls_dir = root_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(per_class):
            arr = rng.integers(30, 230, size=(224, 224, 3), dtype=np.uint8)
            Image.fromarray(arr, mode="RGB").save(cls_dir / f"{cls_name}_{idx:02d}.png")


def test_confusion_matrices_and_confusable_pairs(tmp_path: Path) -> None:
    """Kiểm tra vẽ 2 biểu đồ Confusion Matrix 9x9 và phân tích cặp nhầm STR-MUS, TUM-NORM, MUC-DEB."""
    y_true = np.array([CLASS_TO_IDX[c] for c in CLASS_NAMES] * 2)
    y_pred = y_true.copy()
    # Cố tình tạo lỗi nhầm STR -> MUS và TUM -> NORM
    str_pos = int(np.where(y_true == CLASS_TO_IDX["STR"])[0][0])
    tum_pos = int(np.where(y_true == CLASS_TO_IDX["TUM"])[0][0])
    y_pred[str_pos] = CLASS_TO_IDX["MUS"]
    y_pred[tum_pos] = CLASS_TO_IDX["NORM"]

    filepaths = [f"dummy/{CLASS_NAMES[t]}_{i}.tif" for i, t in enumerate(y_true)]
    paths_dict = save_confusion_matrices(y_true, y_pred, output_dir=tmp_path, prefix="unit_cm")
    assert paths_dict["counts"].is_file() and paths_dict["counts"].stat().st_size > 0
    assert paths_dict["normalized"].is_file() and paths_dict["normalized"].stat().st_size > 0

    analysis = analyze_confusable_pairs(y_true, y_pred, filepaths=filepaths)
    pairs = analysis["confusable_pairs"]
    assert pairs["STR-MUS"]["STR_as_MUS_count"] == 1
    assert pairs["TUM-NORM"]["TUM_as_NORM_count"] == 1
    assert pairs["MUC-DEB"]["total_pair_confusions"] == 0
    assert analysis["total_incorrect"] == 2
    assert len(analysis["incorrect_examples"]) == 2
    assert len(analysis["correct_examples"]) > 0


def test_benchmark_model_does_not_pollute_state_dict() -> None:
    """Đo Params, FLOPs (thop) và latency trên ResNet-50 mà không làm bẩn state_dict gốc."""
    model = build_model("resnet50", num_classes=9, pretrained=False)
    orig_keys = set(model.state_dict().keys())

    stats = benchmark_model(model, device="cpu", img_size=224, warmup_runs=1, timed_runs=2)
    assert stats["total_params"] > 20_000_000
    assert stats["flops"] > 1_000_000_000
    assert stats["latency_ms_per_image"] > 0.0
    assert set(model.state_dict().keys()) == orig_keys


def test_swin_reshape_transform_3d_and_4d() -> None:
    """Kiểm tra swin_reshape_transform hỗ trợ cả tensor 3D (B, 49, C) và 4D NHWC (B, 7, 7, C)."""
    t_4d = torch.randn(2, 7, 7, 768)
    out_4d = swin_reshape_transform(t_4d, height=7, width=7)
    assert out_4d.shape == (2, 768, 7, 7)

    t_3d = torch.randn(2, 49, 768)
    out_3d = swin_reshape_transform(t_3d, height=7, width=7)
    assert out_3d.shape == (2, 768, 7, 7)


@pytest.mark.parametrize("model_name", SUPPORTED_MODELS)
def test_gradcam_all_four_architectures(model_name: str, tmp_path: Path) -> None:
    """Kiểm tra sinh Grad-CAM overlay 224x224 RGB cho cả 4 kiến trúc CNN & Swin Transformer."""
    model = build_model(model_name, num_classes=9, pretrained=False).eval()
    x = torch.randn(1, 3, 224, 224)
    rgb = np.full((224, 224, 3), 210, dtype=np.uint8)

    overlay = generate_gradcam_overlay(model, model_name, x, rgb, target_category=8)
    assert overlay.shape == (224, 224, 3)
    assert overlay.dtype == np.uint8

    comp_path = save_gradcam_comparison(
        original_rgb=rgb,
        overlay_rgb=overlay,
        save_path=tmp_path / f"{model_name}_cam.png",
        true_label="TUM",
        pred_label="TUM",
        confidence=0.91,
    )
    assert comp_path.is_file()


def test_evaluate_and_export_gradcam_end_to_end(tmp_path: Path) -> None:
    """Kiểm tra evaluate_external_test (trên tập 7K tách biệt) và export_gradcam_samples."""
    ext_test_dir = tmp_path / "CRC-VAL-HE-7K"
    _build_dummy_external_test_dir(ext_test_dir, per_class=2)

    model = build_model("resnet50", num_classes=9, pretrained=False)
    ckpt_path = tmp_path / "best.pth"
    torch.save(
        {
            "epoch": 1,
            "model_name": "resnet50",
            "model_state_dict": model.state_dict(),
            "config": {"model": {"name": "resnet50"}, "preprocessing": {"use_macenko": False}},
        },
        ckpt_path,
    )

    out_dir = tmp_path / "results"
    eval_args = argparse.Namespace(
        config="configs/resnet50.yaml",
        checkpoint=str(ckpt_path),
        test_dir=str(ext_test_dir),
        batch_size=8,
        num_workers=0,
        device="cpu",
        output_dir=str(out_dir),
        with_benchmark=False,
        no_progress=True,
    )
    report = evaluate_external_test(eval_args)
    assert report["num_test_samples"] == 18
    assert Path(report["artifacts"]["metrics_json"]).is_file()
    assert Path(report["artifacts"]["per_class_csv"]).is_file()
    assert Path(report["artifacts"]["confusion_matrix_normalized"]).is_file()

    # Phải từ chối nếu cố tình truyền test_dir trùng với train_dir (data/NCT-CRC-HE-100K)
    leak_args = argparse.Namespace(**{**vars(eval_args), "test_dir": "data/NCT-CRC-HE-100K"})
    with pytest.raises(ValueError):
        evaluate_external_test(leak_args)

    cam_out = tmp_path / "gradcam_out"
    cam_args = argparse.Namespace(
        config="configs/resnet50.yaml",
        checkpoint=str(ckpt_path),
        data_dir=str(ext_test_dir),
        output_dir=str(cam_out),
        num_samples=4,
        max_scan=9,
        device="cpu",
        no_progress=True,
    )
    manifest = export_gradcam_samples(cam_args)
    assert manifest["total_exported"] == 4
    assert Path(manifest["manifest_path"]).is_file()
