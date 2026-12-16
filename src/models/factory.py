"""Factory khởi tạo và nạp checkpoint cho 4 kiến trúc mạng (ResNet-50, DenseNet-121, ConvNeXt-Tiny, Swin-Tiny)."""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import timm
import torch
import torch.nn as nn

from src.utils.constants import NUM_CLASSES

SUPPORTED_MODELS: Tuple[str, ...] = (
    "resnet50",
    "densenet121",
    "convnext_tiny",
    "swin_tiny_patch4_window7_224",
)


def build_model(
    model_name: str,
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    drop_rate: float = 0.0,
    drop_path_rate: float = 0.0,
    **kwargs: Any,
) -> nn.Module:
    """Khởi tạo mô hình từ thư viện timm với classification head num_classes lớp."""
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Kiến trúc '{model_name}' không được hỗ trợ. Danh sách hợp lệ: {SUPPORTED_MODELS}"
        )
    if num_classes <= 0:
        raise ValueError(f"num_classes phải là số nguyên dương, nhận được: {num_classes}")

    create_kwargs: Dict[str, Any] = {
        "pretrained": bool(pretrained),
        "num_classes": int(num_classes),
        "drop_rate": float(drop_rate),
        **kwargs,
    }
    if drop_path_rate and float(drop_path_rate) > 0.0:
        create_kwargs["drop_path_rate"] = float(drop_path_rate)

    try:
        model = timm.create_model(model_name, **create_kwargs)
    except TypeError:
        if "drop_path_rate" in create_kwargs:
            create_kwargs.pop("drop_path_rate")
            model = timm.create_model(model_name, **create_kwargs)
        else:
            raise
    return model


create_model = build_model


def build_model_from_config(
    config: Dict[str, Any],
    pretrained_override: Optional[bool] = None,
) -> nn.Module:
    """Khởi tạo mô hình từ dictionary cấu hình YAML."""
    model_cfg = config.get("model", {})
    proj_cfg = config.get("project", {})

    model_name = model_cfg.get("name")
    if not model_name:
        raise ValueError("Thiếu trường 'model.name' trong file cấu hình.")

    num_classes = int(model_cfg.get("num_classes", proj_cfg.get("num_classes", NUM_CLASSES)))
    pretrained = (
        bool(pretrained_override)
        if pretrained_override is not None
        else bool(model_cfg.get("pretrained", True))
    )
    drop_rate = float(model_cfg.get("drop_rate", 0.0))
    drop_path_rate = float(model_cfg.get("drop_path_rate", 0.0))

    return build_model(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=pretrained,
        drop_rate=drop_rate,
        drop_path_rate=drop_path_rate,
    )


def load_model_from_checkpoint(
    checkpoint_path: Union[str, Path],
    model_name: Optional[str] = None,
    num_classes: int = NUM_CLASSES,
    device: Union[str, torch.device] = "cpu",
) -> Tuple[nn.Module, str, Dict[str, Any]]:
    """Nạp mô hình và trọng số từ file checkpoint (.pth), trả về (model, model_name, metadata)."""
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Không tìm thấy file checkpoint: {ckpt_file}")

    target_device = torch.device(device)
    payload = torch.load(ckpt_file, map_location=target_device, weights_only=False)

    if isinstance(payload, dict) and "model_state_dict" in payload:
        state_dict = payload["model_state_dict"]
        ckpt_cfg = payload.get("config", {})
        resolved_name = (
            model_name
            or payload.get("model_name")
            or ckpt_cfg.get("model", {}).get("name")
        )
        resolved_classes = int(
            ckpt_cfg.get("model", {}).get(
                "num_classes",
                ckpt_cfg.get("project", {}).get("num_classes", num_classes),
            )
        )
        meta: Dict[str, Any] = {
            k: v for k, v in payload.items() if k not in ("model_state_dict", "optimizer_state_dict")
        }
    elif isinstance(payload, dict):
        state_dict = payload
        resolved_name = model_name
        resolved_classes = int(num_classes)
        meta = {}
    else:
        raise ValueError(f"Định dạng checkpoint không hợp lệ tại: {ckpt_file}")

    if not resolved_name:
        raise ValueError(
            "Không xác định được model_name từ checkpoint; vui lòng truyền model_name hoặc file YAML config."
        )

    model = build_model(
        model_name=str(resolved_name),
        num_classes=resolved_classes,
        pretrained=False,
    )
    model.load_state_dict(state_dict, strict=True)
    model.to(target_device)
    model.eval()
    return model, str(resolved_name), meta
