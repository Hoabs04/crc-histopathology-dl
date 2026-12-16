"""CLI script kiểm tra toàn vẹn bộ dữ liệu NCT-CRC-HE-100K & CRC-VAL-HE-7K.

Kiểm tra:
1. Đủ 9 thư mục lớp đúng thứ tự chuẩn (ADI -> TUM), không thừa/thiếu lớp.
2. Đếm số lượng ảnh từng lớp và phát hiện file không phải ảnh.
3. Phát hiện ảnh rỗng (0 bytes) hoặc ảnh hỏng không giải mã được.
4. Kiểm tra kích thước ảnh (224x224) và số kênh màu gốc (3 kênh RGB).
5. Kiểm tra khớp nhãn giữa tập 100K (Train/Val) và tập 7K (Independent External Test Set).
"""

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

if __package__ in (None, ""):
    _PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))

from src.datasets.crc_dataset import is_supported_image, load_rgb_image
from src.utils.config import load_config
from src.utils.constants import CLASS_NAMES, CLASS_TO_IDX, DEFAULT_IMG_SIZE

try:
    import tifffile
except ImportError:  # pragma: no cover
    tifffile = None  # type: ignore[assignment]

_MODE_CHANNELS: Dict[str, int] = {
    "1": 1,
    "L": 1,
    "P": 1,
    "RGB": 3,
    "YCbCr": 3,
    "LAB": 3,
    "HSV": 3,
    "RGBA": 4,
    "CMYK": 4,
    "I": 1,
    "F": 1,
}


def _probe_raw_image_info(image_path: Path) -> Tuple[Tuple[int, int], int, str]:
    """Đọc kích thước (width, height), số kênh gốc và mode của file ảnh."""
    if image_path.suffix.lower() in (".tif", ".tiff") and tifffile is not None:
        try:
            arr = tifffile.imread(str(image_path))
            if arr.ndim == 2:
                return (int(arr.shape[1]), int(arr.shape[0])), 1, "L"
            if arr.ndim == 3:
                if arr.shape[2] in (1, 3, 4):
                    return (int(arr.shape[1]), int(arr.shape[0])), int(arr.shape[2]), f"TIFF-{arr.shape[2]}C"
                if arr.shape[0] in (1, 3, 4):
                    return (int(arr.shape[2]), int(arr.shape[1])), int(arr.shape[0]), f"TIFF-{arr.shape[0]}C"
            raise ValueError(f"Shape TIFF bất thường: {arr.shape}")
        except Exception:
            pass

    try:
        with Image.open(image_path) as img:
            size = (int(img.width), int(img.height))
            mode = img.mode
            channels = _MODE_CHANNELS.get(mode, len(img.getbands()))
            return size, channels, mode
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Không đọc được metadata ảnh: {image_path}") from exc


def inspect_dataset(
    data_dir: Union[str, Path],
    expected_size: Tuple[int, int] = (DEFAULT_IMG_SIZE, DEFAULT_IMG_SIZE),
    expected_channels: int = 3,
    max_samples_per_class: Optional[int] = None,
    show_progress: bool = True,
) -> Dict[str, Any]:
    """Kiểm tra cấu trúc thư mục, số lượng lớp, ảnh hỏng, kích thước và kênh màu của một bộ dữ liệu."""
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục dataset: {root}")

    subdirs = sorted([p for p in root.iterdir() if p.is_dir()], key=lambda p: p.name)
    found_classes = sorted([p.name for p in subdirs])
    expected_set = set(CLASS_NAMES)
    found_set = set(found_classes)

    missing_classes = sorted(expected_set - found_set)
    extra_classes = sorted(found_set - expected_set)

    class_counts: Dict[str, int] = {name: 0 for name in CLASS_NAMES}
    non_image_files: List[str] = []
    corrupted_files: List[Dict[str, str]] = []
    size_mismatches: List[Dict[str, Any]] = []
    channel_mismatches: List[Dict[str, Any]] = []
    observed_sizes: Dict[str, int] = {}
    observed_modes: Dict[str, int] = {}

    files_to_check: List[Tuple[str, Path]] = []
    for class_name in CLASS_NAMES:
        class_dir = root / class_name
        if not class_dir.is_dir():
            continue
        all_files = sorted([p for p in class_dir.iterdir() if p.is_file()], key=lambda p: p.name)
        valid_images: List[Path] = []
        for fp in all_files:
            if is_supported_image(fp):
                valid_images.append(fp)
            else:
                non_image_files.append(fp.as_posix())
        class_counts[class_name] = len(valid_images)
        subset = valid_images[:max_samples_per_class] if max_samples_per_class is not None else valid_images
        for fp in subset:
            files_to_check.append((class_name, fp))

    iterator = tqdm(
        files_to_check,
        desc=f"Checking {root.name}",
        unit="img",
        disable=not show_progress,
    )
    for _, fp in iterator:
        if fp.stat().st_size == 0:
            corrupted_files.append({"path": fp.as_posix(), "error": "File rỗng (0 bytes)"})
            continue
        try:
            size, channels, mode = _probe_raw_image_info(fp)
            # Xác thực giải mã pixel đầy đủ sang RGB
            rgb_img = load_rgb_image(fp)
            if rgb_img.size != size:
                raise ValueError(f"Kích thước sau decode không khớp: {rgb_img.size} != {size}")
        except Exception as exc:
            corrupted_files.append({"path": fp.as_posix(), "error": str(exc)})
            continue

        size_key = f"{size[0]}x{size[1]}"
        observed_sizes[size_key] = observed_sizes.get(size_key, 0) + 1
        observed_modes[mode] = observed_modes.get(mode, 0) + 1

        if size != expected_size:
            size_mismatches.append(
                {"path": fp.as_posix(), "actual": list(size), "expected": list(expected_size)}
            )
        if channels != expected_channels:
            channel_mismatches.append(
                {"path": fp.as_posix(), "actual": channels, "expected": expected_channels, "mode": mode}
            )

    total_images = sum(class_counts.values())
    empty_classes = [name for name in CLASS_NAMES if class_counts[name] == 0]
    passed = (
        not missing_classes
        and not extra_classes
        and not empty_classes
        and total_images > 0
        and not corrupted_files
        and not size_mismatches
        and not channel_mismatches
    )

    return {
        "dataset_dir": str(root),
        "passed": passed,
        "expected_classes": list(CLASS_NAMES),
        "found_classes": found_classes,
        "missing_classes": missing_classes,
        "extra_classes": extra_classes,
        "empty_classes": empty_classes,
        "class_counts": class_counts,
        "total_images": total_images,
        "checked_images": len(files_to_check),
        "corrupted_files": corrupted_files,
        "size_mismatches": size_mismatches,
        "channel_mismatches": channel_mismatches,
        "non_image_files": non_image_files,
        "observed_sizes": observed_sizes,
        "observed_modes": observed_modes,
    }


def verify_label_alignment(train_report: Dict[str, Any], test_report: Dict[str, Any]) -> Dict[str, Any]:
    """Kiểm tra khớp bộ 9 nhãn và tính tách biệt giữa tập 100K và tập External Test 7K."""
    train_classes = set(train_report.get("found_classes", []))
    test_classes = set(test_report.get("found_classes", []))
    expected = set(CLASS_TO_IDX.keys())

    train_dir = Path(train_report["dataset_dir"]).resolve()
    test_dir = Path(test_report["dataset_dir"]).resolve()
    is_isolated = (
        train_dir != test_dir
        and train_dir not in test_dir.parents
        and test_dir not in train_dir.parents
    )

    labels_match = (train_classes == expected) and (test_classes == expected)
    return {
        "aligned": labels_match and is_isolated,
        "labels_match": labels_match,
        "is_isolated": is_isolated,
        "train_only_classes": sorted(train_classes - test_classes),
        "test_only_classes": sorted(test_classes - train_classes),
    }


def run_dataset_checks(
    train_dir: Union[str, Path],
    test_dir: Optional[Union[str, Path]] = None,
    expected_size: Tuple[int, int] = (DEFAULT_IMG_SIZE, DEFAULT_IMG_SIZE),
    max_samples_per_class: Optional[int] = None,
    show_progress: bool = True,
) -> Dict[str, Any]:
    """Chạy kiểm tra toàn diện cho tập Train/Val (100K) và tập Test độc lập (7K)."""
    train_report = inspect_dataset(
        data_dir=train_dir,
        expected_size=expected_size,
        max_samples_per_class=max_samples_per_class,
        show_progress=show_progress,
    )

    result: Dict[str, Any] = {
        "train_dataset": train_report,
        "test_dataset": None,
        "alignment": None,
        "overall_passed": train_report["passed"],
    }

    if test_dir is not None:
        test_report = inspect_dataset(
            data_dir=test_dir,
            expected_size=expected_size,
            max_samples_per_class=max_samples_per_class,
            show_progress=show_progress,
        )
        alignment = verify_label_alignment(train_report, test_report)
        result["test_dataset"] = test_report
        result["alignment"] = alignment
        result["overall_passed"] = bool(
            train_report["passed"] and test_report["passed"] and alignment["aligned"]
        )

    return result


def _print_summary(report: Dict[str, Any]) -> None:
    """In báo cáo kiểm tra dữ liệu ra màn hình console."""
    for key, title in [("train_dataset", "NCT-CRC-HE-100K (Train/Val)"), ("test_dataset", "CRC-VAL-HE-7K (External Test)")]:
        ds = report.get(key)
        if ds is None:
            continue
        status = "PASS" if ds["passed"] else "FAIL"
        print(f"\n=== [{status}] {title}: {ds['dataset_dir']} ===")
        print(f"Tổng ảnh: {ds['total_images']} | Đã kiểm tra: {ds['checked_images']}")
        print(f"Phân bố lớp: {ds['class_counts']}")
        print(f"Kích thước quan sát: {ds['observed_sizes']} | Mode màu: {ds['observed_modes']}")
        if ds["missing_classes"]:
            print(f"  [!] Thiếu lớp: {ds['missing_classes']}")
        if ds["extra_classes"]:
            print(f"  [!] Dư lớp lạ: {ds['extra_classes']}")
        if ds["corrupted_files"]:
            print(f"  [!] Ảnh hỏng/rỗng ({len(ds['corrupted_files'])}): {ds['corrupted_files'][:5]}")
        if ds["size_mismatches"]:
            print(f"  [!] Sai kích thước ({len(ds['size_mismatches'])}): {ds['size_mismatches'][:5]}")
        if ds["channel_mismatches"]:
            print(f"  [!] Sai số kênh màu ({len(ds['channel_mismatches'])}): {ds['channel_mismatches'][:5]}")
        if ds["non_image_files"]:
            print(f"  [!] File không phải ảnh ({len(ds['non_image_files'])})")

    alignment = report.get("alignment")
    if alignment is not None:
        align_status = "PASS" if alignment["aligned"] else "FAIL"
        print(f"\n=== [{align_status}] Kiểm tra khớp nhãn & tách biệt 100K vs 7K ===")
        print(f"  - Khớp 9 lớp: {alignment['labels_match']}")
        print(f"  - Tách biệt hoàn toàn (không trộn dữ liệu): {alignment['is_isolated']}")


def parse_args() -> argparse.Namespace:
    """Phân tích tham số dòng lệnh."""
    parser = argparse.ArgumentParser(description="Kiểm tra toàn vẹn bộ dữ liệu CRC Histopathology.")
    parser.add_argument("--config", type=str, default="configs/base.yaml", help="Đường dẫn file YAML config.")
    parser.add_argument("--train-dir", type=str, default=None, help="Ghi đè đường dẫn NCT-CRC-HE-100K.")
    parser.add_argument("--test-dir", type=str, default=None, help="Ghi đè đường dẫn CRC-VAL-HE-7K.")
    parser.add_argument("--skip-test", action="store_true", help="Chỉ kiểm tra tập train_dir, bỏ qua test_dir.")
    parser.add_argument("--img-size", type=int, default=None, help="Kích thước cạnh ảnh kỳ vọng (mặc định 224).")
    parser.add_argument(
        "--max-samples-per-class",
        type=int,
        default=None,
        help="Giới hạn số ảnh đọc thử mỗi lớp (để chạy kiểm tra nhanh).",
    )
    parser.add_argument("--report-json", type=str, default=None, help="Đường dẫn lưu báo cáo JSON.")
    parser.add_argument("--no-progress", action="store_true", help="Tắt thanh tiến trình tqdm.")
    return parser.parse_args()


def main() -> None:
    """Entry point CLI kiểm tra dữ liệu."""
    args = parse_args()
    cfg = load_config(args.config)
    data_cfg = cfg.get("data", {})

    train_dir = args.train_dir or data_cfg.get("train_dir", "data/NCT-CRC-HE-100K")
    test_dir = None if args.skip_test else (args.test_dir or data_cfg.get("test_dir"))
    img_size = args.img_size or int(data_cfg.get("img_size", DEFAULT_IMG_SIZE))

    report = run_dataset_checks(
        train_dir=train_dir,
        test_dir=test_dir,
        expected_size=(img_size, img_size),
        max_samples_per_class=args.max_samples_per_class,
        show_progress=not args.no_progress,
    )
    _print_summary(report)

    if args.report_json:
        out_path = Path(args.report_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[INFO] Đã lưu báo cáo JSON tại: {out_path}")

    sys.exit(0 if report["overall_passed"] else 1)


if __name__ == "__main__":
    main()
