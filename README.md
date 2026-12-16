# CRC Histopathology Deep Learning (`crc-histopathology-dl`)

Hệ thống phân loại ảnh mô bệnh học ung thư đại trực tràng (**9 lớp mô H&E**: `ADI`, `BACK`, `DEB`, `LYM`, `MUC`, `MUS`, `NORM`, `STR`, `TUM`) sử dụng 4 kiến trúc Deep Learning (`ResNet-50`, `DenseNet-121`, `ConvNeXt-Tiny`, `Swin-Tiny`), tích hợp chuẩn hóa màu nhuộm **Macenko**, giải thích mô hình **Grad-CAM**, đánh giá hiệu năng **Params/FLOPs/Latency**, và **FastAPI Web Demo**.

> **Khuyến cáo y khoa:** *Hệ thống chỉ phục vụ mục đích nghiên cứu, tham khảo, không thay thế kết luận chẩn đoán của bác sĩ.*

---

## 1. Quy ước dữ liệu & Phương pháp luận

- **`NCT-CRC-HE-100K`** (100,000 ảnh `224×224` RGB): chia **85% Train / 15% Validation** theo tầng ở mức **patch-level** (`StratifiedShuffleSplit`, cố định `seed=42`), lưu manifest tại `data/splits/train_split.csv` và `data/splits/val_split.csv`.
- **`CRC-VAL-HE-7K`** (7,180 ảnh `224×224` RGB): giữ tách biệt hoàn toàn làm **Independent External Test Set**, tuyệt đối không trộn với tập 100K.

Xem chi tiết hướng dẫn tải dữ liệu từ Zenodo / Kaggle tại [`data/README.md`](data/README.md).

---

## 2. Cài đặt môi trường

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## 3. Kiểm tra dữ liệu & Tạo Stratified Split

```powershell
# 1. Kiểm tra toàn vẹn 9 lớp, kích thước 224x224, kênh RGB, ảnh hỏng & khớp nhãn 100K vs 7K
python scripts/check_dataset.py --config configs/base.yaml --report-json results/logs/dataset_check.json

# 2. Chia Stratified Split 85/15 (patch-level, seed=42) trên NCT-CRC-HE-100K
python -m src.datasets.split_data --config configs/base.yaml
```

---

## 4. Huấn luyện 4 kiến trúc mô hình

```powershell
# Chạy thử nhanh 2 epoch (dry-run, tự sinh ảnh giả lập nếu chưa tải dataset thật)
python scripts/train.py --config configs/resnet50.yaml --dry-run --no-pretrained

# Huấn luyện chính thức 4 kiến trúc (lưu checkpoint tốt nhất theo val_macro_f1)
python scripts/train.py --config configs/resnet50.yaml
python scripts/train.py --config configs/densenet121.yaml
python scripts/train.py --config configs/convnext_tiny.yaml
python scripts/train.py --config configs/swin_tiny.yaml

# Tùy chọn bật chuẩn hóa màu Macenko hoặc Weighted Cross-Entropy
python scripts/train.py --config configs/swin_tiny.yaml --use-macenko --weighted-ce
```

Kết quả mỗi lần huấn luyện tự động lưu tại:
- Trọng số tốt nhất: `checkpoints/<experiment_name>/best.pth`
- Lịch sử theo epoch: `results/logs/<experiment_name>_history.csv` & `.json`
- Tổng hợp validation metrics: `results/metrics/<experiment_name>_metrics.json`

---

## 5. Đánh giá độc lập trên `CRC-VAL-HE-7K`, Benchmark & Grad-CAM

```powershell
# Đánh giá độc lập trên CRC-VAL-HE-7K kèm đo Parameters, FLOPs (thop) và Latency (ms/ảnh)
python scripts/evaluate.py --config configs/resnet50.yaml --checkpoint checkpoints/resnet50_baseline/best.pth --with-benchmark
python scripts/evaluate.py --config configs/densenet121.yaml --checkpoint checkpoints/densenet121/best.pth --with-benchmark
python scripts/evaluate.py --config configs/convnext_tiny.yaml --checkpoint checkpoints/convnext_tiny/best.pth --with-benchmark
python scripts/evaluate.py --config configs/swin_tiny.yaml --checkpoint checkpoints/swin_tiny/best.pth --with-benchmark

# Xuất bộ ảnh so sánh Grad-CAM mẫu (cả dự đoán đúng và sai tiêu biểu STR-MUS, TUM-NORM, MUC-DEB)
python scripts/export_gradcam.py --config configs/swin_tiny.yaml --checkpoint checkpoints/swin_tiny/best.pth --num-samples 18
```

Sản phẩm đầu ra phục vụ báo cáo:
- Chỉ số & phân tích lỗi cặp nhầm: `results/metrics/<experiment_name>_external_test_metrics.json`, `*_per_class.csv`, `*_examples.csv`
- Confusion Matrix 9×9 (chuẩn hóa & số lượng tuyệt đối): `results/figures/<experiment_name>_external_test_confusion_matrix_*.png`
- Bộ ảnh đối chiếu Grad-CAM: `results/figures/gradcam/correct/`, `results/figures/gradcam/incorrect/`, `gradcam_manifest.json`

---

## 6. Khởi chạy Web Demo (FastAPI + Frontend Tiếng Việt)

Mặc định hệ thống tự động tìm file `.pth` mới nhất trong `checkpoints/` (hoặc chỉ định qua biến môi trường `CRC_CHECKPOINT_PATH`):

```powershell
# Tùy chọn chỉ định checkpoint mô hình tốt nhất:
$env:CRC_CHECKPOINT_PATH="checkpoints/swin_tiny/best.pth"

# Khởi chạy cả Backend API và giao diện Web chỉ bằng 1 lệnh:
uvicorn web.backend.app:app --reload --host 127.0.0.1 --port 8000
```

Mở trình duyệt tại `http://127.0.0.1:8000` để tải ảnh patch `.tif` / `.png` / `.jpg`, bật/tắt chuẩn hóa Macenko, xem đối chiếu song song **Ảnh tiêu bản gốc & Bản đồ nhiệt Grad-CAM**, cùng biểu đồ thanh xác suất 9 lớp.

---

## 7. Kiểm thử tự động (`pytest`)

```powershell
python -B -m pytest tests/ -v
```
