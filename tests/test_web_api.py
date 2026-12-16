"""Kiểm thử Web API FastAPI (.png/.tif hợp lệ, latency < 2.0s, Grad-CAM base64, HTTP 400 cho file lỗi)."""

import base64
import io
import time

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from src.utils.constants import CLASS_NAMES, MEDICAL_DISCLAIMER_VI
from web.backend.app import create_app
from web.backend.predictor import CRCPredictor


@pytest.fixture(scope="module")
def api_client() -> TestClient:
    """Khởi tạo TestClient dùng chung CRCPredictor trên CPU để kiểm thử sát thực tế."""
    predictor = CRCPredictor(
        checkpoint_path=None,
        model_name="resnet50",
        device="cpu",
        use_macenko=False,
    )
    application = create_app(predictor=predictor)
    return TestClient(application)


def _encode_synthetic_he_bytes(fmt: str = "PNG", size: int = 224) -> bytes:
    """Sinh byte ảnh mô H&E giả lập ở định dạng PNG hoặc TIFF."""
    rng = np.random.default_rng(2026)
    img = np.full((size, size, 3), 236, dtype=np.int16)
    img[25:185, 25:195] = [218, 128, 172]  # Vùng mô đệm Eosin
    img[55:145, 65:155] = [92, 56, 142]    # Vùng nhân Hematoxylin
    noise = rng.integers(-6, 7, size=(size, size, 3), dtype=np.int16)
    rgb = np.clip(img + noise, 0, 255).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format=fmt)
    return buf.getvalue()


def test_health_classes_and_static_frontend(api_client: TestClient) -> None:
    """Kiểm tra endpoint /api/health, /api/classes và trang chủ static HTML."""
    health_res = api_client.get("/api/health")
    assert health_res.status_code == 200
    health_data = health_res.json()
    assert health_data["status"] == "ok"
    assert health_data["disclaimer"] == MEDICAL_DISCLAIMER_VI

    classes_res = api_client.get("/api/classes")
    assert classes_res.status_code == 200
    classes_data = classes_res.json()
    assert len(classes_data) == 9
    assert [c["code"] for c in classes_data] == list(CLASS_NAMES)

    home_res = api_client.get("/")
    assert home_res.status_code == 200
    assert "text/html" in home_res.headers.get("content-type", "")
    assert "không thay thế kết luận chẩn đoán của bác sĩ" in home_res.text


@pytest.mark.parametrize(
    ("filename", "pil_format", "mime_type", "use_macenko"),
    [
        ("patch_sample.png", "PNG", "image/png", "false"),
        ("patch_sample.tif", "TIFF", "image/tiff", "true"),
    ],
)
def test_predict_valid_images_and_latency(
    api_client: TestClient,
    filename: str,
    pil_format: str,
    mime_type: str,
    use_macenko: str,
) -> None:
    """Upload .png và .tif hợp lệ: HTTP 200, đủ 9 lớp xác suất, Grad-CAM base64, khuyến cáo, latency < 2.0s."""
    img_bytes = _encode_synthetic_he_bytes(fmt=pil_format, size=224)

    t0 = time.perf_counter()
    response = api_client.post(
        "/api/predict",
        files={"file": (filename, img_bytes, mime_type)},
        data={"use_macenko": use_macenko},
    )
    elapsed_sec = time.perf_counter() - t0

    assert response.status_code == 200, response.text
    payload = response.json()

    # Kiểm tra độ trễ < 2.0 giây
    assert elapsed_sec < 2.0, f"Thời gian phản hồi vượt ngưỡng 2.0s: {elapsed_sec:.3f}s"
    assert 0.0 < payload["inference_time_ms"] < 2000.0

    # Kiểm tra nhãn dự đoán tiếng Anh + tiếng Việt & khuyến cáo y khoa
    pred_lbl = payload["predicted_label"]
    assert pred_lbl["code"] in CLASS_NAMES
    assert len(pred_lbl["name_en"]) > 0
    assert len(pred_lbl["name_vi"]) > 0
    assert payload["disclaimer"] == MEDICAL_DISCLAIMER_VI

    # Kiểm tra phân phối xác suất đủ 9 lớp, tổng xấp xỉ 1.0
    probs = payload["probabilities"]
    assert set(probs.keys()) == set(CLASS_NAMES)
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-3)
    assert 0.0 <= payload["confidence_percent"] <= 100.0

    # Kiểm tra ảnh gốc và Grad-CAM base64 giải mã lại đúng ảnh RGB 224x224
    for key in ("original_image_base64", "gradcam_image_base64"):
        uri = payload[key]
        assert uri.startswith("data:image/png;base64,")
        raw_png = base64.b64decode(uri.split(",", 1)[1])
        with Image.open(io.BytesIO(raw_png)) as decoded:
            assert decoded.mode == "RGB"
            assert decoded.size == (224, 224)


@pytest.mark.parametrize(
    ("filename", "content", "mime_type"),
    [
        ("report.txt", b"Day khong phai la file anh", "text/plain"),
        ("empty_patch.png", b"", "image/png"),
        ("corrupted_patch.tif", b"not-a-valid-tiff-binary-stream", "image/tiff"),
        ("corrupted_patch.jpg", b"\xff\xd8\xff\x00broken-jpeg", "image/jpeg"),
    ],
)
def test_predict_rejects_invalid_file_format_or_corrupt(
    api_client: TestClient,
    filename: str,
    content: bytes,
    mime_type: str,
) -> None:
    """Upload sai định dạng (.txt), file rỗng (0 byte) hoặc ảnh hỏng đều phải trả HTTP 400 rõ ràng."""
    response = api_client.post(
        "/api/predict",
        files={"file": (filename, content, mime_type)},
    )
    assert response.status_code == 400
    body = response.json()
    assert "detail" in body and len(body["detail"]) > 0
