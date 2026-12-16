"""Chuẩn hóa màu nhuộm H&E theo phương pháp Macenko (hỗ trợ bật/tắt và fallback an toàn cho vùng BACK)."""

from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
from PIL import Image

# Ma trận tham chiếu H&E chuẩn (chuẩn hóa L2 theo từng cột: [Hematoxylin, Eosin])
_RAW_HE_REF = np.array(
    [
        [0.5626, 0.2159],
        [0.7201, 0.8012],
        [0.4062, 0.5581],
    ],
    dtype=np.float64,
)
DEFAULT_HE_REF: np.ndarray = _RAW_HE_REF / np.linalg.norm(_RAW_HE_REF, axis=0, keepdims=True)
DEFAULT_MAX_C_REF: np.ndarray = np.array([1.9705, 1.0308], dtype=np.float64)


def _to_rgb_uint8(image: Union[np.ndarray, Image.Image]) -> np.ndarray:
    """Chuyển đổi PIL.Image hoặc numpy array sang mảng RGB uint8 có shape (H, W, 3)."""
    if isinstance(image, Image.Image):
        arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
        return arr

    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Ảnh đầu vào phải có shape (H, W, 3), nhận được: {arr.shape}")

    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating):
            scale = 255.0 if float(np.max(arr)) <= 1.0 else 1.0
            arr = np.clip(arr * scale, 0.0, 255.0).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


class MacenkoNormalizer:
    """Bộ chuẩn hóa màu nhuộm H&E Macenko có ngưỡng an toàn cho patch nền trắng (BACK)."""

    def __init__(
        self,
        enabled: bool = True,
        io: int = 240,
        alpha: float = 1.0,
        beta: float = 0.15,
        min_tissue_ratio: float = 0.05,
        min_tissue_pixels: int = 50,
        reference_image: Optional[Union[np.ndarray, Image.Image]] = None,
    ) -> None:
        if io <= 0:
            raise ValueError(f"io phải dương, nhận được: {io}")
        if not (0.0 < alpha < 50.0):
            raise ValueError(f"alpha phải nằm trong (0, 50), nhận được: {alpha}")
        if beta <= 0.0:
            raise ValueError(f"beta phải dương, nhận được: {beta}")
        if not (0.0 <= min_tissue_ratio <= 1.0):
            raise ValueError(f"min_tissue_ratio phải nằm trong [0, 1], nhận được: {min_tissue_ratio}")

        self.enabled: bool = bool(enabled)
        self.io: int = int(io)
        self.alpha: float = float(alpha)
        self.beta: float = float(beta)
        self.min_tissue_ratio: float = float(min_tissue_ratio)
        self.min_tissue_pixels: int = int(min_tissue_pixels)

        self.he_ref: np.ndarray = DEFAULT_HE_REF.copy()
        self.max_c_ref: np.ndarray = DEFAULT_MAX_C_REF.copy()

        if reference_image is not None:
            self.fit(reference_image)

    def _estimate_stain_matrix(
        self, rgb: np.ndarray
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Ước lượng ma trận H&E (3x2), mật độ quang (N, 3) và max concentration (2,)."""
        flat = rgb.reshape(-1, 3).astype(np.float64)
        n_pixels = flat.shape[0]
        if n_pixels == 0:
            return None

        od = np.maximum(-np.log((flat + 1.0) / float(self.io)), 0.0)
        tissue_mask = np.linalg.norm(od, axis=1) >= self.beta
        od_hat = od[tissue_mask]

        min_req = max(
            min(self.min_tissue_pixels, n_pixels // 2),
            int(self.min_tissue_ratio * n_pixels),
        )
        if od_hat.shape[0] < max(min_req, 3):
            return None

        cov = np.cov(od_hat, rowvar=False)
        if cov.shape != (3, 3) or not np.all(np.isfinite(cov)):
            return None

        eigvals, eigvecs = np.linalg.eigh(cov)
        if not np.all(np.isfinite(eigvals)) or eigvals[2] < 1e-6:
            return None

        v1 = eigvecs[:, 2]
        if float(np.mean(od_hat @ v1)) < 0.0:
            v1 = -v1
        v2 = eigvecs[:, 1]

        proj1 = od_hat @ v1
        proj2 = od_hat @ v2
        phi = np.arctan2(proj2, proj1)

        min_phi = float(np.percentile(phi, self.alpha))
        max_phi = float(np.percentile(phi, 100.0 - self.alpha))

        vec1 = v1 * np.cos(min_phi) + v2 * np.sin(min_phi)
        vec2 = v1 * np.cos(max_phi) + v2 * np.sin(max_phi)

        norm1 = float(np.linalg.norm(vec1))
        norm2 = float(np.linalg.norm(vec2))
        if norm1 < 1e-6 or norm2 < 1e-6:
            return None
        vec1 /= norm1
        vec2 /= norm2

        if float(np.linalg.norm(np.cross(vec1, vec2))) < 1e-3:
            return None

        # Sắp xếp Hematoxylin (hấp thụ đỏ lớn hơn) ở cột 0, Eosin ở cột 1
        he = np.column_stack([vec1, vec2]) if vec1[0] >= vec2[0] else np.column_stack([vec2, vec1])

        concentrations, _, _, _ = np.linalg.lstsq(he, od.T, rcond=None)
        if not np.all(np.isfinite(concentrations)):
            return None

        max_c = np.percentile(concentrations, 99.0, axis=1)
        if not np.all(np.isfinite(max_c)) or np.any(max_c <= 1e-6):
            return None

        return he, od, max_c

    def fit(self, target_image: Union[np.ndarray, Image.Image]) -> "MacenkoNormalizer":
        """Cập nhật ma trận H&E tham chiếu từ một ảnh mô bệnh học chuẩn."""
        rgb = _to_rgb_uint8(target_image)
        estimated = self._estimate_stain_matrix(rgb)
        if estimated is None:
            raise ValueError("Ảnh tham chiếu không đủ pixel mô hoặc thiếu phương sai màu H&E để fit Macenko.")
        he, _, max_c = estimated
        self.he_ref = he
        self.max_c_ref = max_c
        return self

    def normalize(self, image: Union[np.ndarray, Image.Image]) -> Tuple[np.ndarray, bool]:
        """Chuẩn hóa màu Macenko; trả về (ảnh RGB uint8, cờ đã chuẩn hóa hay fallback)."""
        rgb = _to_rgb_uint8(image)
        if not self.enabled:
            return rgb.copy(), False

        estimated = self._estimate_stain_matrix(rgb)
        if estimated is None:
            return rgb.copy(), False

        he, od, max_c = estimated
        concentrations, _, _, _ = np.linalg.lstsq(he, od.T, rcond=None)
        if not np.all(np.isfinite(concentrations)):
            return rgb.copy(), False

        c_norm = concentrations * (self.max_c_ref[:, None] / max_c[:, None])
        reconstructed = float(self.io) * np.exp(-(self.he_ref @ c_norm).T)
        if not np.all(np.isfinite(reconstructed)):
            return rgb.copy(), False

        out = np.clip(reconstructed, 0.0, 255.0).reshape(rgb.shape).astype(np.uint8)
        return out, True

    def __call__(self, image: Union[np.ndarray, Image.Image]) -> np.ndarray:
        """Chuẩn hóa ảnh và trả về mảng RGB uint8."""
        normalized, _ = self.normalize(image)
        return normalized


def build_macenko_normalizer(config: Dict[str, Any]) -> MacenkoNormalizer:
    """Khởi tạo MacenkoNormalizer từ dictionary cấu hình YAML."""
    prep_cfg = config.get("preprocessing", {})
    enabled = bool(prep_cfg.get("use_macenko", False))
    return MacenkoNormalizer(enabled=enabled)
