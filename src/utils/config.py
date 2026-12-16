"""Đọc/gộp file YAML config (base + model) và lưu metadata cấu hình cho mỗi lần chạy."""

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import platform
from typing import Any, Dict, Optional, Set, Union

import torch
import yaml


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Gộp đệ quy hai dictionary mà không làm thay đổi dữ liệu gốc."""
    merged = deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _resolve_base_config_path(config_path: Path, base_ref: Union[str, Path]) -> Path:
    """Tìm đường dẫn file base_config theo CWD hoặc tương đối với file config hiện tại."""
    candidate = Path(base_ref)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    relative_candidate = config_path.parent / candidate
    if relative_candidate.exists():
        return relative_candidate
    raise FileNotFoundError(
        f"Không tìm thấy file base_config '{base_ref}' (đã kiểm tra '{candidate}' và '{relative_candidate}')."
    )


def _validate_config(config: Dict[str, Any]) -> None:
    """Kiểm tra các giá trị cấu hình cốt lõi nếu có mặt trong config."""
    project = config.get("project", {})
    if "num_classes" in project:
        num_classes = project["num_classes"]
        if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes <= 0:
            raise ValueError(f"project.num_classes phải là số nguyên dương, nhận được: {num_classes!r}")

    data = config.get("data", {})
    if "val_ratio" in data:
        val_ratio = float(data["val_ratio"])
        if not (0.0 < val_ratio < 1.0):
            raise ValueError(f"data.val_ratio phải nằm trong khoảng (0, 1), nhận được: {val_ratio!r}")
    if "img_size" in data:
        img_size = data["img_size"]
        if isinstance(img_size, bool) or not isinstance(img_size, int) or img_size <= 0:
            raise ValueError(f"data.img_size phải là số nguyên dương, nhận được: {img_size!r}")

    preprocessing = config.get("preprocessing", {})
    if "use_macenko" in preprocessing and not isinstance(preprocessing["use_macenko"], bool):
        raise ValueError(
            f"preprocessing.use_macenko phải là kiểu bool (true/false), nhận được: {preprocessing['use_macenko']!r}"
        )

    model = config.get("model", {})
    if "name" in model:
        valid_models = ("resnet50", "densenet121", "convnext_tiny", "swin_tiny_patch4_window7_224")
        if model["name"] not in valid_models:
            raise ValueError(f"model.name='{model['name']}' không thuộc danh sách hỗ trợ: {valid_models}")

    training = config.get("training", {})
    if "batch_size" in training:
        bs = training["batch_size"]
        if isinstance(bs, bool) or not isinstance(bs, int) or bs <= 0:
            raise ValueError(f"training.batch_size phải là số nguyên dương, nhận được: {bs!r}")
    if "lr" in training:
        lr = training["lr"]
        if isinstance(lr, bool) or not isinstance(lr, (int, float)) or float(lr) <= 0.0:
            raise ValueError(f"training.lr phải là số thực dương (ví dụ 1.0e-4), nhận được: {lr!r}")
    if "weight_decay" in training:
        wd = training["weight_decay"]
        if isinstance(wd, bool) or not isinstance(wd, (int, float)) or float(wd) < 0.0:
            raise ValueError(f"training.weight_decay phải là số thực không âm, nhận được: {wd!r}")


def _load_config_recursive(
    config_path: Path,
    base_config_path: Optional[Union[str, Path]],
    visited: Set[Path],
) -> Dict[str, Any]:
    resolved_path = config_path.resolve()
    if resolved_path in visited:
        raise ValueError(f"Phát hiện vòng lặp kế thừa base_config tại: {resolved_path}")
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file config: {config_path}")

    visited.add(resolved_path)
    with resolved_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)

    if loaded is None:
        loaded = {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Nội dung YAML phải là dictionary ở cấp gốc: {config_path}")

    base_ref = base_config_path if base_config_path is not None else loaded.get("base_config")
    if base_ref is not None:
        resolved_base = _resolve_base_config_path(resolved_path, base_ref)
        base_cfg = _load_config_recursive(resolved_base, None, visited)
        merged = deep_merge(base_cfg, loaded)
    else:
        merged = deepcopy(loaded)

    return merged


def load_config(
    config_path: Union[str, Path],
    base_config_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Đọc file YAML config và tự động gộp với base_config nếu được khai báo."""
    merged = _load_config_recursive(Path(config_path), base_config_path, set())
    _validate_config(merged)
    return merged


def save_config(config: Dict[str, Any], output_path: Union[str, Path]) -> Path:
    """Lưu dictionary cấu hình ra file YAML UTF-8."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)
    return dest


def save_run_metadata(
    config: Dict[str, Any],
    output_dir: Union[str, Path],
    filename: str = "config_snapshot.yaml",
) -> Path:
    """Lưu bản sao cấu hình kèm thông tin môi trường chạy cho mỗi lần thực nghiệm."""
    snapshot = deepcopy(config)
    cuda_available = torch.cuda.is_available()
    snapshot["run_metadata"] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": str(platform.python_version()),
        "torch_version": str(torch.__version__),
        "cuda_available": bool(cuda_available),
        "gpu_name": str(torch.cuda.get_device_name(0)) if cuda_available else None,
    }
    return save_config(snapshot, Path(output_dir) / filename)
