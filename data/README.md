# Hướng dẫn chuẩn bị dữ liệu

Dự án sử dụng 2 bộ dữ liệu chuẩn của Kather et al. (9 lớp mô đại trực tràng nhuộm H&E, kích thước patch `224x224` định dạng `.tif`):

1. **`NCT-CRC-HE-100K`**: 100,000 ảnh không chồng lấp dùng để chia Stratified Train/Val (`85/15`).
2. **`CRC-VAL-HE-7K`**: 7,180 ảnh độc lập dùng làm tập Test đánh giá cuối cùng.

## Nguồn tải chính thức
- **Zenodo**: [100,000 histological images of human colorectal cancer and healthy tissue (DOI: 10.5281/zenodo.1214456)](https://zenodo.org/records/1214456)
- **Kaggle**: Tìm kiếm dataset `NCT-CRC-HE-100K` và tải qua `kaggle datasets download`.

## Cấu trúc thư mục sau khi giải nén

```text
data/
├── NCT-CRC-HE-100K/
│   ├── ADI/
│   ├── BACK/
│   ├── DEB/
│   ├── LYM/
│   ├── MUC/
│   ├── MUS/
│   ├── NORM/
│   ├── STR/
│   └── TUM/
├── CRC-VAL-HE-7K/
│   ├── ADI/ ... TUM/
└── splits/
    ├── train.csv
    └── val.csv
```
