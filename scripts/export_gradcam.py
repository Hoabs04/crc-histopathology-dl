"""CLI script xuất bộ ảnh Grad-CAM mẫu (cả dự đoán đúng và sai tiêu biểu) phục vụ báo cáo."""

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
import torch
from tqdm import tqdm

if __package__ in (None, ""):
    _PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))

from src.datasets.crc_dataset import CRCDataset, load_rgb_image
from src.explainability.gradcam import compute_gradcam, save_gradcam_comparison
from src.models.factory import load_model_from_checkpoint
from src.preprocessing.macenko import MacenkoNormalizer
from src.preprocessing.transforms import get_eval_transforms
from src.utils.config import load_config
from src.utils.constants import CONFUSABLE_PAIRS, DEFAULT_IMG_SIZE, IDX_TO_CLASS, IMAGENET_MEAN, IMAGENET_STD


def parse_args() -> argparse.Namespace:
    """Phân tích tham số dòng lệnh xuất bộ ảnh Grad-CAM mẫu."""
    parser = argparse.ArgumentParser(description="Xuất bộ ảnh Grad-CAM mẫu (đúng & sai) phục vụ báo cáo.")
    parser.add_argument("--config", type=str, default="configs/resnet50.yaml", help="Đường dẫn YAML config.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Đường dẫn file trọng số .pth.")
    parser.add_argument("--data-dir", type=str, default=None, help="Thư mục ảnh cần trích xuất (mặc định CRC-VAL-HE-7K).")
    parser.add_argument("--output-dir", type=str, default="results/figures/gradcam", help="Thư mục lưu ảnh Grad-CAM.")
    parser.add_argument("--num-samples", type=int, default=18, help="Tổng số mẫu Grad-CAM cần xuất.")
    parser.add_argument("--max-scan", type=int, default=None, help="Giới hạn số mẫu quét tối đa để xuất nhanh.")
    parser.add_argument("--device", type=str, default=None, help="Thiết bị chạy ('cuda' hoặc 'cpu').")
    parser.add_argument("--no-progress", action="store_true", help="Tắt thanh tiến trình tqdm.")
    return parser.parse_args()


def export_gradcam_samples(args: argparse.Namespace) -> Dict[str, Any]:
    """Quét tập ảnh, chọn mẫu dự đoán đúng & sai tiêu biểu và lưu ảnh so sánh Grad-CAM."""
    cfg = load_config(args.config)
    data_cfg = cfg.get("data", {})
    prep_cfg = cfg.get("preprocessing", {})
    model_cfg = cfg.get("model", {})

    data_dir = Path(args.data_dir or data_cfg.get("test_dir", "data/CRC-VAL-HE-7K"))
    device_str = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)

    model, model_name, ckpt_meta = load_model_from_checkpoint(
        checkpoint_path=args.checkpoint,
        model_name=model_cfg.get("name"),
        device=device,
    )

    ckpt_prep = ckpt_meta.get("config", {}).get("preprocessing", {})
    use_macenko = bool(ckpt_prep.get("use_macenko", prep_cfg.get("use_macenko", False)))
    img_size = int(data_cfg.get("img_size", DEFAULT_IMG_SIZE))
    mean = prep_cfg.get("imagenet_mean", IMAGENET_MEAN)
    std = prep_cfg.get("imagenet_std", IMAGENET_STD)

    normalizer = MacenkoNormalizer(enabled=use_macenko)
    eval_tf = get_eval_transforms(img_size=img_size, mean=mean, std=std)
    dataset = CRCDataset.from_directory(data_dir)

    samples = dataset.samples
    if args.max_scan is not None and len(samples) > int(args.max_scan):
        # Lấy đều qua toàn bộ dataset để phủ đủ 9 lớp
        step = max(1, len(samples) // int(args.max_scan))
        samples = samples[::step][: int(args.max_scan)]

    confusable_set = {frozenset(pair) for pair in CONFUSABLE_PAIRS}
    correct_candidates: List[Dict[str, Any]] = []
    incorrect_candidates: List[Dict[str, Any]] = []

    with torch.no_grad():
        for fp, true_idx in tqdm(samples, desc="Scanning predictions", disable=bool(args.no_progress)):
            pil_img = load_rgb_image(fp)
            rgb_arr = normalizer(np.asarray(pil_img)) if use_macenko else np.asarray(pil_img)
            x = eval_tf(rgb_arr).unsqueeze(0).to(device)
            logits = model(x)
            probs = torch.softmax(logits, dim=1)[0]
            pred_idx = int(torch.argmax(probs).item())
            conf = float(probs[pred_idx].item())

            true_name = IDX_TO_CLASS[true_idx]
            pred_name = IDX_TO_CLASS[pred_idx]
            item = {
                "filepath": fp,
                "true_idx": true_idx,
                "pred_idx": pred_idx,
                "true_label": true_name,
                "pred_label": pred_name,
                "confidence": conf,
                "is_confusable_pair": frozenset((true_name, pred_name)) in confusable_set,
            }
            if pred_idx == true_idx:
                correct_candidates.append(item)
            else:
                incorrect_candidates.append(item)

    correct_candidates.sort(key=lambda r: r["confidence"], reverse=True)
    incorrect_candidates.sort(key=lambda r: (bool(r["is_confusable_pair"]), r["confidence"]), reverse=True)

    total_quota = max(1, int(args.num_samples))
    half_quota = total_quota // 2
    chosen_incorrect = incorrect_candidates[:half_quota]
    chosen_correct = correct_candidates[: total_quota - len(chosen_incorrect)]
    if len(chosen_correct) < total_quota - len(chosen_incorrect):
        extra_needed = total_quota - len(chosen_incorrect) - len(chosen_correct)
        chosen_incorrect = incorrect_candidates[: half_quota + extra_needed]

    out_root = Path(args.output_dir)
    exported: List[Dict[str, Any]] = []

    for group_name, bucket in [("correct", chosen_correct), ("incorrect", chosen_incorrect)]:
        group_dir = out_root / group_name
        group_dir.mkdir(parents=True, exist_ok=True)
        for rank, item in enumerate(bucket, start=1):
            fp = item["filepath"]
            pil_img = load_rgb_image(fp)
            orig_arr = np.asarray(pil_img)
            proc_arr = normalizer(orig_arr) if use_macenko else orig_arr
            x = eval_tf(proc_arr)

            cam_res = compute_gradcam(
                model=model,
                model_name=model_name,
                input_tensor=x,
                rgb_image=proc_arr,
                target_category=item["pred_idx"],
            )
            fig_name = f"{rank:02d}_true-{item['true_label']}_pred-{item['pred_label']}_{fp.stem}.png"
            saved_fig = save_gradcam_comparison(
                original_rgb=orig_arr,
                overlay_rgb=cam_res["overlay_rgb"],
                save_path=group_dir / fig_name,
                true_label=item["true_label"],
                pred_label=item["pred_label"],
                confidence=item["confidence"],
            )
            exported.append(
                {
                    "group": group_name,
                    "source_image": fp.as_posix(),
                    "gradcam_figure": saved_fig.as_posix(),
                    "true_label": item["true_label"],
                    "pred_label": item["pred_label"],
                    "confidence": round(item["confidence"], 4),
                }
            )

    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "gradcam_manifest.json"
    manifest = {
        "model_name": model_name,
        "checkpoint": str(args.checkpoint),
        "total_exported": len(exported),
        "num_correct_exported": len(chosen_correct),
        "num_incorrect_exported": len(chosen_incorrect),
        "items": exported,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def main() -> None:
    """Entry point CLI."""
    args = parse_args()
    manifest = export_gradcam_samples(args)
    print(
        f"[GRADCAM DONE] Đã xuất {manifest['total_exported']} ảnh "
        f"(đúng: {manifest['num_correct_exported']}, sai: {manifest['num_incorrect_exported']}) -> "
        f"{manifest['manifest_path']}"
    )


if __name__ == "__main__":
    main()
