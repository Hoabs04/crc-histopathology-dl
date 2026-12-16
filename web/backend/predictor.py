"""Pipeline suy luận cho Web Demo: Kiểm tra đầu vào -> Tiền xử lý (Macenko) -> Suy luận -> Grad-CAM."""

import base64
import io
import os
from pathlib import Path
import time
from typing import Any, Dict, Optional, Union

import numpy as np
from PIL import Image, UnidentifiedImageError
import torch

from src.datasets.crc_dataset import _array_to_rgb_pil, is_supported_image
from src.explainability.gradcam import generate_gradcam_overlay
from src.models.factory import SUPPORTED_MODELS, build_model, load_model_from_checkpoint
from src.preprocessing.macenko import MacenkoNormalizer
from src.preprocessing.transforms import ResizeIfNeeded, get_eval_transforms
from src.utils.constants import (
    CLASS_DESCRIPTIONS_VI,
    CLASS_NAMES,
    CLASS_NAMES_EN,
    CLASS_NAMES_VI,
    DEFAULT_IMG_SIZE,
    MEDICAL_DISCLAIMER_VI,
    SUPPORTED_IMAGE_EXTENSIONS,
)

try:
    import tifffile
except ImportError:  # pragma: no cover
    tifffile = None  # type: ignore[assignment]

MAX_UPLOAD_BYTES: int = 25 * 1024 * 1024  # 25 MB
LOW_CONFIDENCE_THRESHOLD_PCT: float = 60.0


class InvalidImageError(ValueError):
    """Ngoại lệ cho dữ liệu ảnh upload không hợp lệ (ánh xạ sang HTTP 400)."""


def _rgb_to_png_data_uri(rgb_array: np.ndarray) -> str:
    """Mã hóa mảng ảnh RGB uint8 sang chuỗi Data URI PNG base64."""
    pil_img = Image.fromarray(np.asarray(rgb_array, dtype=np.uint8), mode="RGB")
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _discover_default_checkpoint(search_dir: Union[str, Path] = "checkpoints") -> Optional[Path]:
    """Tự động tìm checkpoint best.pth mới nhất nếu người dùng chưa truyền đường dẫn cụ thể."""
    env_ckpt = os.environ.get("CRC_CHECKPOINT_PATH")
    if env_ckpt:
        candidate = Path(env_ckpt)
        if candidate.is_file():
            return candidate

    root = Path(search_dir)
    if not root.is_dir():
        return None
    candidates = sorted(root.rglob("*.pth"), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


class CRCPredictor:
    """Bộ suy luận đóng gói mô hình phân loại 9 lớp mô CRC và sinh Grad-CAM (< 2s/ảnh)."""

    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        use_macenko: bool = False,
        img_size: int = DEFAULT_IMG_SIZE,
        allow_uninitialized_fallback: bool = True,
    ) -> None:
        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(resolved_device)
        self.img_size: int = int(img_size)
        self.resize_op = ResizeIfNeeded(img_size=self.img_size)
        self.eval_transform = get_eval_transforms(img_size=self.img_size)

        ckpt_candidate = Path(checkpoint_path) if checkpoint_path else _discover_default_checkpoint()
        self.checkpoint_path: Optional[Path] = None
        self.checkpoint_loaded: bool = False

        default_arch = model_name or os.environ.get("CRC_MODEL_NAME") or "resnet50"
        if default_arch not in SUPPORTED_MODELS:
            raise ValueError(f"model_name '{default_arch}' không thuộc {SUPPORTED_MODELS}")

        if ckpt_candidate is not None and ckpt_candidate.is_file():
            model, loaded_name, meta = load_model_from_checkpoint(
                checkpoint_path=ckpt_candidate,
                model_name=model_name,
                device=self.device,
            )
            self.model = model
            self.model_name = loaded_name
            self.checkpoint_path = ckpt_candidate
            self.checkpoint_loaded = True
            ckpt_macenko = meta.get("config", {}).get("preprocessing", {}).get("use_macenko")
            self.use_macenko = bool(ckpt_macenko) if ckpt_macenko is not None else bool(use_macenko)
        elif checkpoint_path is not None and not allow_uninitialized_fallback:
            raise FileNotFoundError(f"Không tìm thấy file checkpoint: {checkpoint_path}")
        else:
            self.model_name = default_arch
            self.model = build_model(self.model_name, num_classes=len(CLASS_NAMES), pretrained=False)
            self.model.to(self.device)
            self.model.eval()
            self.use_macenko = bool(use_macenko)

        self.macenko_normalizer = MacenkoNormalizer(enabled=True)

        # Warmup 1 pass để đảm bảo request đầu tiên qua Web API luôn đạt latency thấp (< 2s)
        with torch.no_grad():
            dummy = torch.zeros(1, 3, self.img_size, self.img_size, device=self.device)
            _ = self.model(dummy)

    def validate_and_decode(self, image_bytes: bytes, filename: str = "upload.png") -> Image.Image:
        """Kiểm tra tính hợp lệ của file upload và giải mã về PIL.Image RGB."""
        clean_name = (filename or "").strip()
        if not clean_name or not is_supported_image(clean_name):
            allowed = ", ".join(SUPPORTED_IMAGE_EXTENSIONS)
            raise InvalidImageError(
                f"Định dạng file '{Path(clean_name).suffix or clean_name}' không được hỗ trợ. "
                f"Chỉ chấp nhận: {allowed}."
            )

        if not image_bytes or len(image_bytes) == 0:
            raise InvalidImageError("File tải lên bị rỗng (0 bytes).")

        if len(image_bytes) > MAX_UPLOAD_BYTES:
            raise InvalidImageError("Kích thước file vượt quá giới hạn 25 MB.")

        suffix = Path(clean_name).suffix.lower()
        if suffix in (".tif", ".tiff") and tifffile is not None:
            try:
                arr = tifffile.imread(io.BytesIO(image_bytes))
                return _array_to_rgb_pil(arr, Path(clean_name))
            except Exception:
                pass

        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                rgb_img = img.convert("RGB")
                rgb_img.load()
                return rgb_img
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise InvalidImageError(
                f"Không thể đọc dữ liệu ảnh từ '{clean_name}' (file bị hỏng hoặc sai cấu trúc)."
            ) from exc

    def predict(
        self,
        image_bytes: bytes,
        filename: str = "upload.png",
        use_macenko: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Chạy trọn pipeline tiền xử lý -> suy luận 9 lớp -> Grad-CAM và trả về kết quả JSON."""
        t0 = time.perf_counter()

        pil_rgb = self.validate_and_decode(image_bytes=image_bytes, filename=filename)
        pil_224 = self.resize_op(pil_rgb)
        orig_rgb_224 = np.asarray(pil_224, dtype=np.uint8)

        eff_macenko = self.use_macenko if use_macenko is None else bool(use_macenko)
        if eff_macenko:
            proc_rgb_224, macenko_applied = self.macenko_normalizer.normalize(orig_rgb_224)
        else:
            proc_rgb_224 = orig_rgb_224
            macenko_applied = False

        input_tensor = self.eval_transform(proc_rgb_224).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(input_tensor)
            probs_arr = torch.softmax(logits, dim=1)[0].cpu().numpy()

        pred_idx = int(np.argmax(probs_arr))
        pred_code = CLASS_NAMES[pred_idx]
        confidence = float(probs_arr[pred_idx])
        confidence_pct = round(confidence * 100.0, 2)

        gradcam_rgb_224 = generate_gradcam_overlay(
            model=self.model,
            model_name=self.model_name,
            input_tensor=input_tensor,
            rgb_image=proc_rgb_224,
            target_category=pred_idx,
        )

        orig_b64 = _rgb_to_png_data_uri(orig_rgb_224)
        proc_b64 = _rgb_to_png_data_uri(proc_rgb_224)
        gradcam_b64 = _rgb_to_png_data_uri(gradcam_rgb_224)

        probabilities: Dict[str, float] = {
            cls_code: round(float(probs_arr[i]), 6)
            for i, cls_code in enumerate(CLASS_NAMES)
        }
        probabilities_detail = [
            {
                "code": cls_code,
                "name_en": CLASS_NAMES_EN[cls_code],
                "name_vi": CLASS_NAMES_VI[cls_code],
                "description_vi": CLASS_DESCRIPTIONS_VI[cls_code],
                "probability": round(float(probs_arr[i]), 6),
                "percent": round(float(probs_arr[i]) * 100.0, 2),
            }
            for i, cls_code in enumerate(CLASS_NAMES)
        ]

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "predicted_label": {
                "code": pred_code,
                "index": pred_idx,
                "name_en": CLASS_NAMES_EN[pred_code],
                "name_vi": CLASS_NAMES_VI[pred_code],
                "description_vi": CLASS_DESCRIPTIONS_VI[pred_code],
            },
            "predicted_class": pred_code,
            "confidence": round(confidence, 6),
            "confidence_percent": confidence_pct,
            "low_confidence_warning": bool(confidence_pct < LOW_CONFIDENCE_THRESHOLD_PCT),
            "probabilities": probabilities,
            "probabilities_detail": probabilities_detail,
            "images": {
                "original_base64": orig_b64,
                "preprocessed_base64": proc_b64,
                "gradcam_base64": gradcam_b64,
            },
            "original_image_base64": orig_b64,
            "gradcam_image_base64": gradcam_b64,
            "macenko_enabled": eff_macenko,
            "macenko_applied": macenko_applied,
            "model_name": self.model_name,
            "checkpoint_loaded": self.checkpoint_loaded,
            "inference_time_ms": elapsed_ms,
            "disclaimer": MEDICAL_DISCLAIMER_VI,
        }
