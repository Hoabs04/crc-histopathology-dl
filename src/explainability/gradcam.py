"""Sinh bản đồ nhiệt Grad-CAM cho 4 kiến trúc CNN & Swin Transformer (kèm reshape_transform 7x7)."""

from pathlib import Path
from typing import Any, Callable, Dict, Optional, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import torch
import torch.nn as nn

from src.utils.constants import DEFAULT_IMG_SIZE, IDX_TO_CLASS


def swin_reshape_transform(
    tensor: torch.Tensor,
    height: int = 7,
    width: int = 7,
) -> torch.Tensor:
    """Chuyển đổi activation của Swin Transformer (3D token hoặc 4D NHWC) về dạng (B, C, 7, 7)."""
    if tensor.ndim == 4:
        if tensor.shape[1] == height and tensor.shape[2] == width:
            return tensor.permute(0, 3, 1, 2).contiguous()
        if tensor.shape[2] == height and tensor.shape[3] == width:
            return tensor.contiguous()
        raise ValueError(
            f"Không thể ánh xạ tensor 4D shape {tuple(tensor.shape)} về lưới ({height}, {width})."
        )

    if tensor.ndim == 3:
        if tensor.shape[1] != height * width:
            raise ValueError(
                f"Số lượng token {tensor.shape[1]} không khớp height*width={height * width}."
            )
        reshaped = tensor.reshape(tensor.size(0), height, width, tensor.size(2))
        return reshaped.permute(0, 3, 1, 2).contiguous()

    raise ValueError(f"Tensor Swin không hợp lệ cho reshape_transform: shape={tuple(tensor.shape)}")


def get_target_layer(model: nn.Module, model_name: str) -> nn.Module:
    """Trả về layer mục tiêu chuẩn để trích xuất Grad-CAM theo từng kiến trúc."""
    name = model_name.strip()
    if name == "resnet50":
        return model.layer4[-1]  # type: ignore[index]
    if name == "densenet121":
        return model.features.norm5  # type: ignore[attr-defined]
    if name == "convnext_tiny":
        return model.stages[-1].blocks[-1]  # type: ignore[index]
    if name == "swin_tiny_patch4_window7_224":
        return model.layers[-1].blocks[-1].norm1  # type: ignore[attr-defined,index]
    raise ValueError(f"Kiến trúc '{model_name}' chưa được định nghĩa target_layer cho Grad-CAM.")


def get_reshape_transform(model_name: str) -> Optional[Callable[[torch.Tensor], torch.Tensor]]:
    """Trả về hàm reshape_transform tương ứng (chỉ bật cho Swin Transformer)."""
    if model_name.strip() == "swin_tiny_patch4_window7_224":
        return swin_reshape_transform
    return None


def _prepare_rgb_224(
    rgb_image: Union[np.ndarray, Image.Image],
    target_size: int = DEFAULT_IMG_SIZE,
) -> np.ndarray:
    """Chuẩn hóa ảnh nền về mảng RGB uint8 kích thước (target_size, target_size, 3)."""
    if isinstance(rgb_image, Image.Image):
        pil_img = rgb_image.convert("RGB")
    else:
        arr = np.asarray(rgb_image)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"rgb_image phải có shape (H, W, 3), nhận được: {arr.shape}")
        if arr.dtype != np.uint8:
            scale = 255.0 if np.issubdtype(arr.dtype, np.floating) and float(np.max(arr)) <= 1.0 else 1.0
            arr = np.clip(arr * scale, 0, 255).astype(np.uint8)
        pil_img = Image.fromarray(arr, mode="RGB")

    if pil_img.size != (target_size, target_size):
        pil_img = pil_img.resize((target_size, target_size), resample=Image.Resampling.BILINEAR)
    return np.asarray(pil_img, dtype=np.uint8)


def compute_gradcam(
    model: nn.Module,
    model_name: str,
    input_tensor: torch.Tensor,
    rgb_image: Union[np.ndarray, Image.Image],
    target_category: Optional[int] = None,
    image_weight: float = 0.55,
) -> Dict[str, Any]:
    """Tính bản đồ nhiệt Grad-CAM và trả về ảnh overlay RGB 224x224 cùng bản đồ xám [0, 1]."""
    model.eval()
    device = next(model.parameters()).device

    x = input_tensor.to(device)
    if x.ndim == 3:
        x = x.unsqueeze(0)
    if x.ndim != 4 or x.shape[0] != 1:
        raise ValueError(f"input_tensor phải có shape (1, 3, H, W) hoặc (3, H, W), nhận được: {tuple(x.shape)}")

    target_size = int(x.shape[-1])
    rgb_uint8 = _prepare_rgb_224(rgb_image, target_size=target_size)
    rgb_float = np.clip(rgb_uint8.astype(np.float32) / 255.0, 0.0, 1.0)

    target_layer = get_target_layer(model, model_name)
    reshape_fn = get_reshape_transform(model_name)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = int(torch.argmax(probs).item())

    resolved_target = int(target_category) if target_category is not None else pred_idx
    targets = [ClassifierOutputTarget(resolved_target)]

    with torch.enable_grad():
        x_grad = x.detach().clone().requires_grad_(True)
        with GradCAM(
            model=model,
            target_layers=[target_layer],
            reshape_transform=reshape_fn,
        ) as cam:
            grayscale_cam = cam(input_tensor=x_grad, targets=targets)[0]

    overlay_rgb = show_cam_on_image(
        rgb_float,
        grayscale_cam,
        use_rgb=True,
        image_weight=float(image_weight),
    )

    return {
        "overlay_rgb": np.asarray(overlay_rgb, dtype=np.uint8),
        "grayscale_cam": np.asarray(grayscale_cam, dtype=np.float32),
        "target_category": resolved_target,
        "predicted_category": pred_idx,
        "predicted_confidence": float(probs[pred_idx].item()),
    }


def generate_gradcam_overlay(
    model: nn.Module,
    model_name: str,
    input_tensor: torch.Tensor,
    rgb_image: Union[np.ndarray, Image.Image],
    target_category: Optional[int] = None,
    image_weight: float = 0.55,
) -> np.ndarray:
    """Trả về ảnh RGB uint8 (224, 224, 3) phủ bản đồ nhiệt Grad-CAM trên ảnh mô gốc."""
    result = compute_gradcam(
        model=model,
        model_name=model_name,
        input_tensor=input_tensor,
        rgb_image=rgb_image,
        target_category=target_category,
        image_weight=image_weight,
    )
    return result["overlay_rgb"]


def save_gradcam_comparison(
    original_rgb: Union[np.ndarray, Image.Image],
    overlay_rgb: np.ndarray,
    save_path: Union[str, Path],
    true_label: Optional[Union[str, int]] = None,
    pred_label: Optional[Union[str, int]] = None,
    confidence: Optional[float] = None,
) -> Path:
    """Lưu ảnh so sánh song song: Ảnh gốc | Nhãn thật & Nhãn dự đoán | Bản đồ nhiệt Grad-CAM."""
    orig_224 = _prepare_rgb_224(original_rgb, target_size=overlay_rgb.shape[0])
    dest = Path(save_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    true_str = (
        IDX_TO_CLASS.get(true_label, str(true_label))
        if isinstance(true_label, int)
        else (true_label or "N/A")
    )
    pred_str = (
        IDX_TO_CLASS.get(pred_label, str(pred_label))
        if isinstance(pred_label, int)
        else (pred_label or "N/A")
    )
    conf_text = f" ({confidence * 100.0:.1f}%)" if confidence is not None else ""
    is_match = (true_label is not None and pred_label is not None and true_str == pred_str)
    status_color = "#15803d" if is_match else ("#b91c1c" if true_label is not None else "#1e293b")

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.0))
    axes[0].imshow(orig_224)
    axes[0].set_title("Ảnh gốc (224×224)", fontsize=10, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(overlay_rgb)
    axes[1].set_title(f"Grad-CAM (Focus: {pred_str})", fontsize=10, fontweight="bold")
    axes[1].axis("off")

    fig.suptitle(
        f"Nhãn thật: {true_str}  |  Dự đoán: {pred_str}{conf_text}",
        fontsize=11,
        fontweight="bold",
        color=status_color,
        y=0.98,
    )
    fig.tight_layout()
    fig.savefig(dest, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return dest
