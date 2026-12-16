"""Đo số lượng tham số (Parameters), độ phức tạp tính toán (FLOPs qua thop) và thời gian suy luận (ms/ảnh)."""

import copy
import csv
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import thop
import torch
import torch.nn as nn

from src.models.factory import SUPPORTED_MODELS, build_model
from src.utils.constants import DEFAULT_IMG_SIZE


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Đếm tổng số tham số và số tham số huấn luyện được của mô hình."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
    }


@torch.no_grad()
def measure_flops(
    model: nn.Module,
    img_size: int = DEFAULT_IMG_SIZE,
    device: Union[str, torch.device] = "cpu",
) -> Dict[str, float]:
    """Đo MACs và FLOPs trên bản sao deepcopy của mô hình để không làm bẩn state_dict."""
    target_device = torch.device(device)
    model_copy = copy.deepcopy(model).to(target_device).eval()
    dummy = torch.zeros(1, 3, int(img_size), int(img_size), device=target_device)

    macs_raw, _ = thop.profile(model_copy, inputs=(dummy,), verbose=False)
    macs = float(macs_raw)
    flops = macs * 2.0
    return {
        "macs": macs,
        "flops": flops,
        "gmacs": macs / 1.0e9,
        "gflops": flops / 1.0e9,
    }


@torch.no_grad()
def measure_latency(
    model: nn.Module,
    device: Union[str, torch.device] = "cpu",
    img_size: int = DEFAULT_IMG_SIZE,
    warmup_runs: int = 5,
    timed_runs: int = 20,
    batch_size: int = 1,
) -> Dict[str, float]:
    """Đo thời gian suy luận trung bình (ms/ảnh) và thông lượng (ảnh/giây)."""
    if timed_runs <= 0 or batch_size <= 0:
        raise ValueError("timed_runs và batch_size phải dương.")

    target_device = torch.device(device)
    model = model.to(target_device).eval()
    dummy = torch.randn(int(batch_size), 3, int(img_size), int(img_size), device=target_device)

    for _ in range(max(0, int(warmup_runs))):
        _ = model(dummy)
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)

    per_image_ms: List[float] = []
    for _ in range(int(timed_runs)):
        if target_device.type == "cuda":
            torch.cuda.synchronize(target_device)
        t0 = time.perf_counter()
        _ = model(dummy)
        if target_device.type == "cuda":
            torch.cuda.synchronize(target_device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_image_ms.append(elapsed_ms / float(batch_size))

    mean_ms = float(np.mean(per_image_ms))
    std_ms = float(np.std(per_image_ms))
    throughput = 1000.0 / mean_ms if mean_ms > 0.0 else 0.0
    return {
        "latency_ms_per_image": round(mean_ms, 4),
        "latency_std_ms": round(std_ms, 4),
        "throughput_img_per_sec": round(throughput, 2),
    }


def benchmark_model(
    model: nn.Module,
    device: Union[str, torch.device] = "cpu",
    img_size: int = DEFAULT_IMG_SIZE,
    warmup_runs: int = 5,
    timed_runs: int = 20,
) -> Dict[str, Any]:
    """Đo tổng hợp Parameters, MACs/FLOPs và tốc độ suy luận (ms/ảnh) cho một mô hình."""
    param_stats = count_parameters(model)
    flop_stats = measure_flops(model, img_size=img_size, device=device)
    latency_stats = measure_latency(
        model,
        device=device,
        img_size=img_size,
        warmup_runs=warmup_runs,
        timed_runs=timed_runs,
    )
    return {
        **param_stats,
        "params_millions": round(param_stats["total_params"] / 1.0e6, 3),
        **flop_stats,
        **latency_stats,
        "device": str(device),
        "img_size": int(img_size),
    }


def benchmark_all_models(
    model_names: Sequence[str] = SUPPORTED_MODELS,
    device: Union[str, torch.device] = "cpu",
    img_size: int = DEFAULT_IMG_SIZE,
    warmup_runs: int = 3,
    timed_runs: int = 10,
    output_dir: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """Benchmark toàn bộ 4 kiến trúc mô hình và tùy chọn lưu bảng so sánh CSV/JSON."""
    results: List[Dict[str, Any]] = []
    for name in model_names:
        model = build_model(name, pretrained=False)
        stats = benchmark_model(
            model=model,
            device=device,
            img_size=img_size,
            warmup_runs=warmup_runs,
            timed_runs=timed_runs,
        )
        results.append({"model_name": name, **stats})

    if output_dir is not None and results:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "benchmark_models.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        csv_file = out_path / "benchmark_models.csv"
        with csv_file.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)

    return results
