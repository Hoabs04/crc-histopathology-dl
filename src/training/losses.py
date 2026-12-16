"""Hàm mất mát cho bài toán phân loại 9 lớp: CrossEntropyLoss, Weighted CE và Focal Loss."""

from typing import Any, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.constants import NUM_CLASSES


class FocalLoss(nn.Module):
    """Focal Loss đa lớp hỗ trợ tùy chọn trọng số lớp (class weights)."""

    def __init__(
        self,
        weight: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if gamma < 0.0:
            raise ValueError(f"gamma phải không âm, nhận được: {gamma}")
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"reduction không hợp lệ: {reduction}")
        self.register_buffer("weight", weight if weight is not None else None)
        self.gamma: float = float(gamma)
        self.reduction: str = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Tính Focal Loss từ raw logits (B, C) và nhãn nguyên (B,)."""
        ce_loss = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce_loss)
        loss = ((1.0 - pt) ** self.gamma) * ce_loss

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def compute_class_weights(
    labels: Sequence[int] | np.ndarray,
    num_classes: int = NUM_CLASSES,
) -> torch.Tensor:
    """Tính trọng số nghịch đảo tần suất lớp (chuẩn hóa trung bình = 1.0)."""
    arr = np.asarray(labels, dtype=np.int64).ravel()
    if arr.size == 0:
        raise ValueError("Danh sách nhãn rỗng, không thể tính class weights.")

    counts = np.bincount(arr, minlength=num_classes).astype(np.float64)
    weights = np.zeros(num_classes, dtype=np.float64)
    nonzero = counts > 0
    if not np.any(nonzero):
        raise ValueError("Không có lớp hợp lệ nào trong labels.")

    total = float(arr.size)
    weights[nonzero] = total / (float(np.sum(nonzero)) * counts[nonzero])
    weights[nonzero] /= float(np.mean(weights[nonzero]))
    return torch.tensor(weights, dtype=torch.float32)


def build_criterion(
    loss_name: str = "cross_entropy",
    class_weights: Optional[Any] = None,
    label_smoothing: float = 0.0,
    focal_gamma: float = 2.0,
    device: Optional[Union[str, torch.device]] = None,
) -> nn.Module:
    """Khởi tạo hàm loss theo cấu hình ('cross_entropy', 'weighted_ce', 'focal')."""
    name = loss_name.strip().lower()
    weight_tensor: Optional[torch.Tensor] = None
    if class_weights is not None:
        weight_tensor = torch.as_tensor(class_weights, dtype=torch.float32)
        if device is not None:
            weight_tensor = weight_tensor.to(device)

    if name == "cross_entropy":
        return nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=float(label_smoothing))

    if name == "weighted_ce":
        if weight_tensor is None:
            raise ValueError("loss='weighted_ce' yêu cầu truyền class_weights.")
        return nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=float(label_smoothing))

    if name == "focal":
        return FocalLoss(weight=weight_tensor, gamma=float(focal_gamma))

    raise ValueError(
        f"Hàm loss '{loss_name}' không được hỗ trợ. Chọn một trong: cross_entropy, weighted_ce, focal."
    )
