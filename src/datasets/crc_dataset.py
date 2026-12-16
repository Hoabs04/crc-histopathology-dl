"""PyTorch Dataset đọc ảnh mô bệnh học .tif/.tiff/.png/.jpg/.jpeg ở không gian màu RGB."""

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset

from src.utils.constants import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    NUM_CLASSES,
    SUPPORTED_IMAGE_EXTENSIONS,
)

try:
    import tifffile
except ImportError:  # pragma: no cover - fallback khi môi trường chưa cài tifffile
    tifffile = None  # type: ignore[assignment]


def is_supported_image(path: Union[str, Path]) -> bool:
    """Kiểm tra phần mở rộng của file có thuộc định dạng ảnh hỗ trợ hay không."""
    return Path(path).suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS


def _array_to_rgb_pil(array: np.ndarray, source_path: Path) -> Image.Image:
    """Chuẩn hóa mảng numpy từ tifffile về PIL.Image RGB uint8 (H, W, 3)."""
    arr = np.asarray(array)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3:
        if arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        elif arr.shape[2] == 4:
            arr = arr[:, :, :3]
        elif arr.shape[0] in (1, 3, 4) and arr.shape[2] not in (3, 4):
            arr = np.moveaxis(arr, 0, -1)
            if arr.shape[2] == 1:
                arr = np.repeat(arr, 3, axis=2)
            elif arr.shape[2] == 4:
                arr = arr[:, :, :3]
    else:
        raise ValueError(f"Kích thước tensor ảnh không hợp lệ {arr.shape} tại {source_path}")

    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Không thể chuyển đổi sang ảnh RGB 3 kênh từ shape {arr.shape} tại {source_path}")

    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating):
            scale = 255.0 if arr.max() <= 1.0 else 1.0
            arr = np.clip(arr * scale, 0, 255).astype(np.uint8)
        elif arr.dtype == np.uint16:
            arr = (arr >> 8).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)

    return Image.fromarray(arr, mode="RGB")


def load_rgb_image(image_path: Union[str, Path]) -> Image.Image:
    """Đọc file ảnh (.tif/.tiff/.png/.jpg/.jpeg) và trả về đối tượng PIL.Image ở hệ màu RGB."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file ảnh: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"File ảnh bị rỗng (0 bytes): {path}")
    if not is_supported_image(path):
        raise ValueError(f"Định dạng ảnh không được hỗ trợ '{path.suffix}': {path}")

    if path.suffix.lower() in (".tif", ".tiff") and tifffile is not None:
        try:
            arr = tifffile.imread(str(path))
            return _array_to_rgb_pil(arr, path)
        except Exception:
            # Fallback sang Pillow nếu tifffile thiếu codec (ví dụ LZW/JPEG trong TIFF)
            pass

    try:
        with Image.open(path) as img:
            rgb_img = img.convert("RGB")
            rgb_img.load()
            return rgb_img
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Không thể giải mã ảnh (file có thể bị hỏng): {path}") from exc


def _resolve_manifest_path(raw_path: str, root_dir: Optional[Path]) -> Path:
    """Giải quyết đường dẫn ảnh từ CSV (tuyệt đối, tương đối theo CWD hoặc root_dir)."""
    candidate = Path(raw_path)
    if candidate.exists() or root_dir is None:
        return candidate
    joined = root_dir / candidate
    return joined if joined.exists() else candidate


def _load_samples_from_csv(
    csv_path: Path,
    root_dir: Optional[Path] = None,
) -> List[Tuple[Path, int]]:
    """Đọc danh sách (filepath, label_idx) từ file CSV manifest."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file manifest CSV: {csv_path}")

    df = pd.read_csv(csv_path)
    if "filepath" not in df.columns:
        raise ValueError(f"File CSV thiếu cột bắt buộc 'filepath': {csv_path}")

    has_idx = "label_idx" in df.columns
    has_label = "label" in df.columns
    if not has_idx and not has_label:
        raise ValueError(f"File CSV phải có cột 'label_idx' hoặc 'label': {csv_path}")

    samples: List[Tuple[Path, int]] = []
    for row_idx, row in df.iterrows():
        raw_fp = str(row["filepath"]).strip()
        if not raw_fp:
            raise ValueError(f"Đường dẫn ảnh rỗng tại dòng {row_idx} trong {csv_path}")
        resolved_fp = _resolve_manifest_path(raw_fp, root_dir)

        if has_idx and pd.notna(row["label_idx"]):
            label_idx = int(row["label_idx"])
        else:
            label_name = str(row["label"]).strip()
            if label_name not in CLASS_TO_IDX:
                raise ValueError(f"Nhãn không hợp lệ '{label_name}' tại dòng {row_idx} trong {csv_path}")
            label_idx = CLASS_TO_IDX[label_name]

        if not (0 <= label_idx < NUM_CLASSES):
            raise ValueError(f"label_idx={label_idx} ngoài phạm vi [0, {NUM_CLASSES - 1}] tại dòng {row_idx}")
        samples.append((resolved_fp, label_idx))

    if not samples:
        raise ValueError(f"File manifest CSV không chứa mẫu dữ liệu nào: {csv_path}")
    return samples


def _load_samples_from_directory(data_dir: Path) -> List[Tuple[Path, int]]:
    """Quét thư mục cấu trúc ImageFolder (9 thư mục lớp ADI..TUM)."""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu: {data_dir}")

    subdirs = sorted([p for p in data_dir.iterdir() if p.is_dir()], key=lambda p: p.name)
    found_names = {p.name for p in subdirs}
    expected_names = set(CLASS_NAMES)
    missing = sorted(expected_names - found_names)
    unexpected = sorted(found_names - expected_names)
    if missing or unexpected:
        raise ValueError(
            f"Cấu trúc thư mục lớp không khớp tại {data_dir}. Thiếu: {missing}, Dư: {unexpected}"
        )

    samples: List[Tuple[Path, int]] = []
    for class_name in CLASS_NAMES:
        class_dir = data_dir / class_name
        label_idx = CLASS_TO_IDX[class_name]
        for file_path in sorted(class_dir.iterdir(), key=lambda p: p.name):
            if file_path.is_file() and is_supported_image(file_path):
                samples.append((file_path, label_idx))

    if not samples:
        raise ValueError(f"Không tìm thấy ảnh hợp lệ nào trong thư mục: {data_dir}")
    return samples


class CRCDataset(Dataset[Tuple[Any, int]]):
    """PyTorch Dataset đọc ảnh mô bệnh học CRC từ CSV manifest, thư mục ImageFolder hoặc danh sách mẫu."""

    def __init__(
        self,
        source: Optional[Union[str, Path]] = None,
        samples: Optional[Sequence[Tuple[Union[str, Path], int]]] = None,
        root_dir: Optional[Union[str, Path]] = None,
        transform: Optional[Callable[..., Any]] = None,
        normalizer: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> None:
        if (source is None) == (samples is None):
            raise ValueError("Phải truyền đúng một trong hai tham số 'source' hoặc 'samples'.")

        self.root_dir: Optional[Path] = Path(root_dir) if root_dir is not None else None
        self.transform = transform
        self.normalizer = normalizer
        self.classes: List[str] = list(CLASS_NAMES)
        self.class_to_idx: Dict[str, int] = dict(CLASS_TO_IDX)

        if samples is not None:
            parsed: List[Tuple[Path, int]] = []
            for fp, label_idx in samples:
                idx = int(label_idx)
                if not (0 <= idx < NUM_CLASSES):
                    raise ValueError(f"label_idx={idx} ngoài phạm vi [0, {NUM_CLASSES - 1}].")
                parsed.append((_resolve_manifest_path(str(fp), self.root_dir), idx))
            if not parsed:
                raise ValueError("Danh sách samples truyền vào đang rỗng.")
            self.samples: List[Tuple[Path, int]] = parsed
        else:
            src_path = Path(source)  # type: ignore[arg-type]
            if src_path.is_dir():
                self.samples = _load_samples_from_directory(src_path)
            elif src_path.suffix.lower() == ".csv":
                self.samples = _load_samples_from_csv(src_path, root_dir=self.root_dir)
            else:
                raise FileNotFoundError(f"Nguồn dữ liệu không tồn tại hoặc không hợp lệ: {src_path}")

    @classmethod
    def from_csv(
        cls,
        csv_path: Union[str, Path],
        root_dir: Optional[Union[str, Path]] = None,
        transform: Optional[Callable[..., Any]] = None,
        normalizer: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> "CRCDataset":
        """Khởi tạo CRCDataset từ file CSV manifest."""
        return cls(source=csv_path, root_dir=root_dir, transform=transform, normalizer=normalizer)

    @classmethod
    def from_directory(
        cls,
        data_dir: Union[str, Path],
        transform: Optional[Callable[..., Any]] = None,
        normalizer: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> "CRCDataset":
        """Khởi tạo CRCDataset trực tiếp từ thư mục ImageFolder 9 lớp."""
        return cls(source=data_dir, transform=transform, normalizer=normalizer)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[Any, int]:
        image_path, label_idx = self.samples[index]
        image = load_rgb_image(image_path)

        if self.normalizer is not None:
            normalized = self.normalizer(np.asarray(image))
            image = Image.fromarray(np.asarray(normalized, dtype=np.uint8), mode="RGB")

        if self.transform is not None:
            transform_module = getattr(type(self.transform), "__module__", "")
            if "albumentations" in transform_module:
                transformed = self.transform(image=np.asarray(image))
                output_image = transformed["image"]
            else:
                output_image = self.transform(image)
        else:
            output_image = image

        return output_image, label_idx
