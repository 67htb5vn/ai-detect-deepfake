"""
Phishing API router
POST /api/v1/phishing/analyze
"""
import logging  # logging: ghi log
from fastapi import APIRouter, HTTPException  # APIRouter: nhóm API; HTTPException: trả lỗi HTTP

from schemas.phishing import PhishingRequest, PhishingResponse  # Khuôn dữ liệu yêu cầu và phản hồi
from services.phishing_service import analyze_phishing  # Hàm phân tích phishing

router = APIRouter(prefix="/api/v1/phishing", tags=["phishing"])  # Mọi API trong file bắt đầu bằng /api/v1/phishing
logger = logging.getLogger(__name__)  # Bộ ghi log của file này


@router.post("/analyze", response_model=PhishingResponse)  # POST /analyze: phân tích trang web
async def analyze(request: PhishingRequest) -> PhishingResponse:  # Nhận URL, nội dung và đặc trưng DOM
    """
    Phân tích URL + nội dung trang web để phát hiện Phishing/Scam.

    - **url**: URL trang web
    - **content**: Nội dung text (từ content script, max 2000 ký tự)
    - **dom**: DOM features (forms, external links, suspicious keywords...)
    """
    # URLs may contain session tokens, identifiers or other private query data.
    logger.info("[Phishing] Analysis request received")  # Ghi log nhưng cố ý không ghi URL để tránh lộ dữ liệu riêng tư
    try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
        return await analyze_phishing(request)  # Phân tích và trả kết quả
    except ValueError as e:  # Bắt lỗi dữ liệu đầu vào
        raise HTTPException(status_code=422, detail=str(e)) from e  # Trả lỗi 422
    except Exception as e:  # Bắt mọi lỗi khác
        logger.error(f"[Phishing] Unexpected error: {e}", exc_info=True)  # Ghi lỗi đầy đủ vào log
        raise HTTPException(status_code=500, detail=f"Phishing analysis failed: {str(e)}")  # Trả lỗi 500
