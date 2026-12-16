"""Pipeline biến đổi ảnh bảo toàn hình thái mô: Resize 224x224, Flip/Rotate90, Normalize ImageNet."""

import random
from typing import Sequence, Union

import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from torchvision.transforms import functional as TF

from src.utils.constants import DEFAULT_IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD


class ToPILIfNeeded:
    """Chuyển đổi numpy RGB (H, W, 3) hoặc PIL.Image sang PIL.Image RGB."""

    def __call__(self, image: Union[np.ndarray, Image.Image]) -> Image.Image:
        if isinstance(image, Image.Image):
            return image.convert("RGB") if image.mode != "RGB" else image
        arr = np.asarray(image)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Ảnh đầu vào phải có shape (H, W, 3), nhận được: {arr.shape}")
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")


class ResizeIfNeeded:
    """Resize ảnh về kích thước (img_size, img_size) chỉ khi kích thước hiện tại khác mục tiêu."""

    def __init__(self, img_size: int = DEFAULT_IMG_SIZE) -> None:
        if img_size <= 0:
            raise ValueError(f"img_size phải dương, nhận được: {img_size}")
        self.img_size: int = int(img_size)

    def __call__(self, image: Image.Image) -> Image.Image:
        if image.size == (self.img_size, self.img_size):
            return image
        return TF.resize(
            image,
            [self.img_size, self.img_size],
            interpolation=transforms.InterpolationMode.BILINEAR,
        )


class RandomRotate90:
    """Xoay ngẫu nhiên bội số 90 độ (0, 90, 180, 270) không nội suy để bảo toàn cấu trúc mô."""

    def __init__(self, p: float = 1.0) -> None:
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"p phải nằm trong [0, 1], nhận được: {p}")
        self.p: float = float(p)

    def __call__(self, image: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return image
        k = random.randint(0, 3)
        if k == 1:
            return image.transpose(Image.Transpose.ROTATE_90)
        if k == 2:
            return image.transpose(Image.Transpose.ROTATE_180)
        if k == 3:
            return image.transpose(Image.Transpose.ROTATE_270)
        return image


def get_train_transforms(
    img_size: int = DEFAULT_IMG_SIZE,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> transforms.Compose:
    """Tạo pipeline augmentation cho tập Train (Flip ngang/dọc, Rotate90, Normalize ImageNet)."""
    return transforms.Compose(
        [
            ToPILIfNeeded(),
            ResizeIfNeeded(img_size=img_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            RandomRotate90(p=1.0),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(mean), std=list(std)),
        ]
    )


def get_eval_transforms(
    img_size: int = DEFAULT_IMG_SIZE,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> transforms.Compose:
    """Tạo pipeline tiền xử lý cố định cho Val/Test và suy luận Web."""
    return transforms.Compose(
        [
            ToPILIfNeeded(),
            ResizeIfNeeded(img_size=img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(mean), std=list(std)),
        ]
    )


get_val_transforms = get_eval_transforms


def denormalize_tensor(
    tensor: torch.Tensor,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> np.ndarray:
    """Khôi phục tensor đã Normalize ImageNet về ảnh numpy RGB uint8 (H, W, 3)."""
    t = tensor.detach().cpu().clone()
    if t.ndim != 3 or t.shape[0] != 3:
        raise ValueError(f"Tensor phải có shape (3, H, W), nhận được: {tuple(t.shape)}")
    mean_t = torch.tensor(mean, dtype=t.dtype).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=t.dtype).view(3, 1, 1)
    img = (t * std_t + mean_t).clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return (img * 255.0).round().astype(np.uint8)
