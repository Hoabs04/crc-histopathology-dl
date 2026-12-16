"""FastAPI server phục vụ phân loại 9 lớp mô bệnh học CRC, giải thích Grad-CAM và giao diện Web Demo."""

from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from src.utils.constants import (
    CLASS_DESCRIPTIONS_VI,
    CLASS_NAMES,
    CLASS_NAMES_EN,
    CLASS_NAMES_VI,
    MEDICAL_DISCLAIMER_VI,
)
from web.backend.predictor import CRCPredictor, InvalidImageError

FRONTEND_DIR: Path = Path(__file__).resolve().parents[1] / "frontend"


def get_predictor(request: Request) -> CRCPredictor:
    """Lấy hoặc khởi tạo lazy singleton CRCPredictor gắn trên app.state."""
    predictor: Optional[CRCPredictor] = getattr(request.app.state, "predictor", None)
    if predictor is None:
        predictor = CRCPredictor()
        request.app.state.predictor = predictor
    return predictor


def create_app(predictor: Optional[CRCPredictor] = None) -> FastAPI:
    """Khởi tạo ứng dụng FastAPI kèm CORS, API endpoints và static frontend."""
    application = FastAPI(
        title="CRC Histopathology Classification & Grad-CAM API",
        description="Hệ thống phân loại 9 lớp mô bệnh học ung thư đại trực tràng và giải thích Grad-CAM.",
        version="1.0.0",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if predictor is not None:
        application.state.predictor = predictor

    @application.get("/api/health")
    async def health_check(request: Request) -> Dict[str, Any]:
        """Kiểm tra trạng thái sẵn sàng của dịch vụ và mô hình đang nạp."""
        pred = get_predictor(request)
        return {
            "status": "ok",
            "model_name": pred.model_name,
            "checkpoint_loaded": pred.checkpoint_loaded,
            "disclaimer": MEDICAL_DISCLAIMER_VI,
        }

    @application.get("/api/classes")
    async def list_classes() -> List[Dict[str, Any]]:
        """Trả về danh mục 9 lớp mô bệnh học chuẩn (mã, tên tiếng Anh, tiếng Việt)."""
        return [
            {
                "index": idx,
                "code": code,
                "name_en": CLASS_NAMES_EN[code],
                "name_vi": CLASS_NAMES_VI[code],
                "description_vi": CLASS_DESCRIPTIONS_VI[code],
            }
            for idx, code in enumerate(CLASS_NAMES)
        ]

    @application.post("/api/predict")
    async def predict_image(
        request: Request,
        file: UploadFile = File(...),
        use_macenko: Optional[bool] = Form(default=None),
    ) -> Dict[str, Any]:
        """Nhận file ảnh (.tif/.tiff/.png/.jpg/.jpeg), phân loại 9 lớp và sinh bản đồ nhiệt Grad-CAM."""
        pred = get_predictor(request)
        content = await file.read()
        try:
            return pred.predict(
                image_bytes=content,
                filename=file.filename or "",
                use_macenko=use_macenko,
            )
        except InvalidImageError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    if FRONTEND_DIR.is_dir():
        application.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

    return application


app = create_app()
