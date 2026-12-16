"""Hằng số tên lớp, ánh xạ nhãn và mô tả y khoa tiếng Việt/Anh cho 9 lớp NCT-CRC-HE-100K."""

from typing import Dict, Tuple

CLASS_NAMES: Tuple[str, ...] = (
    "ADI",
    "BACK",
    "DEB",
    "LYM",
    "MUC",
    "MUS",
    "NORM",
    "STR",
    "TUM",
)

NUM_CLASSES: int = len(CLASS_NAMES)
CLASS_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS: Dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}

CLASS_NAMES_EN: Dict[str, str] = {
    "ADI": "Adipose Tissue",
    "BACK": "Background",
    "DEB": "Debris",
    "LYM": "Lymphocytes",
    "MUC": "Mucus",
    "MUS": "Smooth Muscle",
    "NORM": "Normal Colon Mucosa",
    "STR": "Cancer-associated Stroma",
    "TUM": "Colorectal Adenocarcinoma Epithelium",
}

CLASS_NAMES_VI: Dict[str, str] = {
    "ADI": "Mô mỡ",
    "BACK": "Nền kính không có mô",
    "DEB": "Mảnh vụn tế bào / hoại tử",
    "LYM": "Bạch cầu lympho",
    "MUC": "Chất nhầy",
    "MUS": "Mô cơ trơn",
    "NORM": "Niêm mạc đại tràng bình thường",
    "STR": "Mô đệm liên quan ung thư",
    "TUM": "Biểu mô ung thư tuyến đại trực tràng",
}

CLASS_DESCRIPTIONS_VI: Dict[str, str] = {
    "ADI": "Mô mỡ (Adipose tissue)",
    "BACK": "Nền kính không có mô (Background)",
    "DEB": "Mảnh vụn tế bào / hoại tử (Debris)",
    "LYM": "Bạch cầu lympho (Lymphocytes)",
    "MUC": "Chất nhầy (Mucus)",
    "MUS": "Mô cơ trơn (Smooth muscle)",
    "NORM": "Niêm mạc đại tràng bình thường (Normal colon mucosa)",
    "STR": "Mô đệm liên quan ung thư (Cancer-associated stroma)",
    "TUM": "Biểu mô ung thư tuyến đại trực tràng (Colorectal adenocarcinoma epithelium)",
}

MEDICAL_DISCLAIMER_VI: str = (
    "Hệ thống chỉ phục vụ mục đích nghiên cứu, tham khảo, không thay thế kết luận chẩn đoán của bác sĩ."
)

SUPPORTED_IMAGE_EXTENSIONS: Tuple[str, ...] = (
    ".tif",
    ".tiff",
    ".png",
    ".jpg",
    ".jpeg",
)

CONFUSABLE_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("STR", "MUS"),
    ("TUM", "NORM"),
    ("MUC", "DEB"),
)

DEFAULT_IMG_SIZE: int = 224
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
