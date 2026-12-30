"""
Deepfake API router
POST /api/v1/deepfake/analyze
"""
import logging  # logging: ghi log
from fastapi import APIRouter, Header, HTTPException  # APIRouter: nhóm API; Header: đọc header; HTTPException: trả lỗi HTTP
from config import get_settings  # Hàm lấy cấu hình

from schemas.deepfake import DeepfakeRequest, DeepfakeResponse, ScanSessionRequest, VideoAnalysisRequest  # Khuôn dữ liệu của yêu cầu và phản hồi
from services.deepfake_service import analyze_deepfake, analyze_video_frames  # Hai hàm phân tích chính: ảnh và khung hình video
from services.model_adapters.registry import get_configured_deepfake_detector_names  # Lấy tên các mô hình đã cấu hình
from services.scan_session_service import ScanSessionError, claim_request, finish_session, release_request, start_session  # Quản lý phiên quét: mở, xin lượt, trả lượt, đóng

router = APIRouter(prefix="/api/v1/deepfake", tags=["deepfake"])  # Mọi API trong file bắt đầu bằng /api/v1/deepfake
logger = logging.getLogger(__name__)  # Bộ ghi log của file này


@router.post("/session")  # POST /session: mở phiên quét mới
async def create_scan_session(request: ScanSessionRequest) -> dict:  # Nhận chế độ quét (ảnh hoặc video)
    try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
        return {"session_id": await start_session(request.mode)}  # Tạo phiên và trả về mã phiên
    except ScanSessionError as error:  # Bắt lỗi của phiên quét
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error  # Đổi thành lỗi HTTP với mã trạng thái tương ứng


@router.delete("/session/{session_id}")  # DELETE /session/{mã}: đóng phiên quét
async def close_scan_session(session_id: str) -> dict:  # Nhận mã phiên từ đường dẫn
    await finish_session(session_id)  # Xóa phiên khỏi bộ nhớ
    return {"ok": True}  # Báo thành công


@router.post("/analyze", response_model=DeepfakeResponse)  # POST /analyze: phân tích ảnh
async def analyze(request: DeepfakeRequest, session_id: str | None = Header(default=None, alias="X-Scan-Session-ID")) -> DeepfakeResponse:  # Nhận yêu cầu và mã phiên (nằm trong header, có thể không có)
    """
    Phân tích hình ảnh/video trên trang web để phát hiện Deepfake.

    - **url**: URL trang web đang xét
    - **media**: Danh sách media items thu thập từ content script
    """
    kinds = {item.type for item in request.media}  # kinds: tập hợp các loại media trong yêu cầu
    if (request.detector_model is not None  # Nếu người dùng có chọn mô hình
            and request.detector_model not in get_configured_deepfake_detector_names()):  # mà mô hình đó không có trong cấu hình
        raise HTTPException(status_code=422, detail="The requested Deepfake detector is not configured.")  # trả lỗi 422 (dữ liệu không hợp lệ)
    max_items = min(10, get_settings().max_media_per_request)  # Giới hạn số ảnh: không quá 10 và không quá cấu hình
    if len(request.media) > max_items:  # Nếu gửi quá số ảnh cho phép
        raise HTTPException(status_code=422, detail=f"Mỗi phiên quét ảnh chỉ hỗ trợ tối đa {max_items} ảnh.")  # trả lỗi 422
    if len(kinds) > 1:  # Nếu lẫn cả ảnh và video
        raise HTTPException(status_code=422, detail="Không thể quét ảnh và video trong cùng một phiên.")  # trả lỗi: không quét chung trong một phiên
    if any(item.type != "image" for item in request.media):  # Nếu có mục không phải ảnh
        raise HTTPException(  # trả lỗi
            status_code=422,  # Mã 422: dữ liệu không hợp lệ
            detail="Backend hiện chỉ hỗ trợ phân tích ảnh; video/iframe chưa có pipeline trích xuất frame.",  # Giải thích: địa chỉ này chỉ nhận ảnh
        )
    claimed = False  # claimed: đã xin được lượt xử lý trong phiên chưa
    try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
        if session_id:  # Nếu có mã phiên
            await claim_request(session_id, "image", [item.id for item in request.media], max_items)  # xin lượt xử lý cho các ảnh này
            claimed = True  # Ghi nhớ đã xin lượt để lát nữa trả lại
        logger.info(f"[Deepfake] Analyzing {len(request.media)} media items from {request.url[:60]}")  # Ghi log số ảnh và 60 ký tự đầu của URL
        return await analyze_deepfake(request)  # Phân tích và trả kết quả
    except ScanSessionError as error:  # Bắt lỗi của phiên quét
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error  # Đổi thành lỗi HTTP tương ứng
    except Exception as e:  # Bắt mọi lỗi khác
        logger.error(f"[Deepfake] Unexpected error: {e}", exc_info=True)  # Ghi lỗi đầy đủ vào log
        raise HTTPException(status_code=500, detail=f"Deepfake analysis failed: {str(e)}")  # Trả lỗi 500 (lỗi máy chủ)
    finally:  # Luôn chạy dù có lỗi hay không
        if claimed:  # Nếu đã xin lượt
            await release_request(session_id)  # trả lượt lại cho phiên


@router.post("/video/analyze", response_model=DeepfakeResponse)  # POST /video/analyze: phân tích các khung hình của video
async def analyze_video(request: VideoAnalysisRequest) -> DeepfakeResponse:  # Nhận danh sách khung hình do extension trích sẵn
    if (request.detector_model is not None  # Nếu người dùng có chọn mô hình
            and request.detector_model not in get_configured_deepfake_detector_names()):  # mà mô hình đó không có trong cấu hình
        raise HTTPException(status_code=422, detail="The requested Deepfake detector is not configured.")  # trả lỗi 422
    if len(request.frames) > min(10, get_settings().max_media_per_request):  # Nếu số khung hình vượt giới hạn
        raise HTTPException(status_code=422, detail="Số frame gửi lên vượt giới hạn cấu hình của máy chủ.")  # trả lỗi 422
    if request.segment_end_seconds - request.segment_start_seconds > 120:  # Nếu đoạn video dài hơn 120 giây
        raise HTTPException(status_code=422, detail="Đoạn video được chọn không được vượt quá 120 giây.")  # trả lỗi 422
    if request.segment_end_seconds > request.duration_seconds:  # Nếu điểm kết thúc vượt quá độ dài video
        raise HTTPException(status_code=422, detail="Đoạn video được chọn vượt quá thời lượng video.")  # trả lỗi 422
    claimed = False  # claimed: đã xin được lượt chưa
    try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
        await claim_request(request.session_id, "video", [request.id], min(10, get_settings().max_media_per_request))  # Xin lượt xử lý video trong phiên
        claimed = True  # Ghi nhớ đã xin lượt
        return await analyze_video_frames(request)  # Phân tích các khung hình và trả kết quả
    except ScanSessionError as error:  # Bắt lỗi của phiên quét
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error  # Đổi thành lỗi HTTP tương ứng
    except ValueError as error:  # Bắt lỗi dữ liệu đầu vào
        raise HTTPException(status_code=422, detail=str(error)) from error  # Trả lỗi 422
    finally:  # Luôn chạy dù có lỗi hay không
        if claimed:  # Nếu đã xin lượt
            await release_request(request.session_id)  # trả lượt lại cho phiên
