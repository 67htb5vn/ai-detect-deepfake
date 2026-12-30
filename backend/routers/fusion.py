"""Full Security Scan orchestration and model-agnostic fusion API."""  # Mô tả file: API quét toàn bộ, chạy hai mô hình rồi kết hợp kết quả
import asyncio  # asyncio: lập trình bất đồng bộ
import logging  # logging: ghi log
import time  # time: đo thời gian

from fastapi import APIRouter, HTTPException  # APIRouter: nhóm API; HTTPException: trả lỗi HTTP

from schemas.deepfake import DeepfakeRequest, MediaItem  # Khuôn dữ liệu của phần deepfake
from schemas.model import FusionBranch, NormalizedPrediction, PipelineStatus  # Khuôn kết quả chuẩn hóa dùng chung
from schemas.phishing import FusionRequest, FusionResponse, PhishingRequest  # Khuôn dữ liệu của phần fusion và phishing
from services.deepfake_service import analyze_deepfake  # Hàm phân tích deepfake
from services.fusion_engine import fusion_engine  # Bộ kết hợp kết quả hai nhánh
from services.media_relation import fuse_multimodal_evidence, inspect_media_relations  # Tìm quan hệ giữa ảnh và nội dung trang, rồi kết hợp bằng chứng
from services.model_adapters.registry import get_configured_deepfake_detector_names  # Lấy tên các mô hình đã cấu hình
from services.phishing_service import analyze_phishing  # Hàm phân tích phishing

router = APIRouter(prefix="/api/v1/fusion", tags=["fusion"])  # Mọi API trong file bắt đầu bằng /api/v1/fusion
logger = logging.getLogger(__name__)  # Bộ ghi log của file này


def _normalized_branch(response, branch_name: str) -> FusionBranch:  # Đưa kết quả của một nhánh về khuôn chung
    explanation = []  # Mặc định chưa có phần giải thích
    if branch_name == "phishing":  # Nếu là nhánh phishing
        explanation = [signal.model_dump() for signal in response.signals]  # lấy các tín hiệu làm phần giải thích
    response_summary = response.model_dump(mode="json")  # Đổi kết quả thành dict có thể ghi ra JSON
    if branch_name == "deepfake":  # Nếu là nhánh deepfake
        response_summary["items"] = [{**item, "src": item.get("id", "image")}  # thay trường src bằng id để khỏi gửi lại dữ liệu ảnh nặng
                                     for item in response_summary.get("items", [])]  # làm vậy cho từng ảnh trong danh sách
    return FusionBranch(  # Tạo một nhánh kết quả
        status=response.status,  # Trạng thái của nhánh
        result=NormalizedPrediction(  # Kết quả đã chuẩn hóa
            status=response.status,  # status: trạng thái
            classification=response.classification,  # classification: nhãn phân loại
            score=response.overall_score,  # score: điểm tổng 0-100
            score_type=response.score_type,  # score_type: loại điểm (đã hiệu chỉnh xác suất hay chưa)
            confidence=response.confidence,  # confidence: độ tin cậy, nếu mô hình có cung cấp
            processing_time_ms=response.processing_time_ms,  # Thời gian xử lý (mili giây)
            metadata={"model_version": response.model_version, "response": response_summary},  # metadata: phiên bản mô hình và kết quả gốc
            explanation=explanation,  # explanation: phần giải thích
            explanation_method=(response.model_explanation.method if branch_name == "phishing" else response.explanation.method),  # Phương pháp giải thích của từng nhánh
        ),
        error=response.error,  # error: thông báo lỗi nếu có
    )


@router.post("/analyze", response_model=FusionResponse)  # POST /analyze: quét toàn bộ trang
async def analyze(request: FusionRequest) -> FusionResponse:  # Nhận URL, ảnh, nội dung và HTML của trang
    """Collect two already-normalized pipeline outputs and fuse only valid results."""  # Mô tả hàm: lấy kết quả hai nhánh, chỉ kết hợp kết quả hợp lệ
    if len(request.media) > 10:  # Nếu gửi hơn 10 ảnh
        raise HTTPException(status_code=422, detail="A full scan accepts at most 10 images.")  # trả lỗi 422
    if (request.detector_model is not None  # Nếu người dùng có chọn mô hình
            and request.detector_model not in get_configured_deepfake_detector_names()):  # mà mô hình đó không có trong cấu hình
        raise HTTPException(status_code=422, detail="The requested Deepfake detector is not configured.")  # trả lỗi 422
    if any(media.get("type", "image") != "image" for media in request.media):  # Nếu có mục không phải ảnh
        raise HTTPException(status_code=422, detail="Full scan currently accepts images; scan video through the video pipeline.")  # trả lỗi: video phải dùng API riêng
    try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
        media = [MediaItem(id=str(item.get("id", f"media_{i}")), src=str(item.get("src", "")), type="image")  # Đổi từng ảnh trong yêu cầu thành MediaItem
                 for i, item in enumerate(request.media)]  # duyệt kèm số thứ tự để đặt id khi thiếu
        df_request = DeepfakeRequest(url=request.url, media=media,  # Tạo yêu cầu cho nhánh deepfake
                                     detector_model=request.detector_model)  # kèm tên mô hình được chọn
        ph_request = PhishingRequest(url=request.url, model_url=request.model_url,  # Tạo yêu cầu cho nhánh phishing
                                     content=request.content, html_snapshot=request.html_snapshot, dom=request.dom)  # kèm nội dung, HTML và đặc trưng DOM
        started = time.perf_counter()  # Bắt đầu đo thời gian
        results = await asyncio.gather(  # Chạy hai nhánh đồng thời và chờ cả hai xong
            analyze_deepfake(df_request), analyze_phishing(ph_request), return_exceptions=True  # return_exceptions: một nhánh lỗi thì nhánh kia vẫn có kết quả
        )
        branches = []  # branches: danh sách kết quả hai nhánh
        for name, result in zip(("deepfake", "phishing"), results):  # Ghép tên nhánh với kết quả tương ứng
            if isinstance(result, asyncio.CancelledError):  # Nếu nhánh bị hủy
                branches.append(FusionBranch(status=PipelineStatus.CANCELLED, error="Branch was cancelled."))  # ghi trạng thái CANCELLED
            elif isinstance(result, BaseException):  # Nếu nhánh gặp lỗi
                logger.warning("[Fusion] %s branch failed: %s", name, result, exc_info=result)  # ghi cảnh báo vào log
                branches.append(FusionBranch(status=PipelineStatus.MODEL_ERROR, error=str(result)[:240]))  # đánh dấu MODEL_ERROR, cắt thông báo còn 240 ký tự
            else:  # Trường hợp còn lại
                branches.append(_normalized_branch(result, name))  # chạy tốt thì chuẩn hóa kết quả
        fused = fusion_engine.combine(branches[0], branches[1])  # Kết hợp hai nhánh để ra khuyến nghị
        deepfake_output = results[0].model_dump(mode="json") if not isinstance(results[0], BaseException) else {}  # Kết quả deepfake dạng dict, lỗi thì để rỗng
        fused.media_relation = await inspect_media_relations(request.media, deepfake_output)  # Xem ảnh nằm ở đâu và liên quan gì tới nội dung trang
        phishing_output = results[1].model_dump(mode="json") if not isinstance(results[1], BaseException) else {}  # Kết quả phishing dạng dict, lỗi thì để rỗng
        fused.multimodal_fusion = fuse_multimodal_evidence(  # Kết hợp bằng chứng: trang + ảnh + quan hệ giữa chúng
            phishing_output, deepfake_output, fused.media_relation,  # ba nguồn bằng chứng đưa vào
        )
        fused.processing_time_ms = round((time.perf_counter() - started) * 1000, 1)  # Tổng thời gian xử lý (mili giây)
        return fused  # Trả kết quả cuối cùng
    except ValueError as error:  # Bắt lỗi dữ liệu đầu vào
        raise HTTPException(status_code=422, detail=str(error)) from error  # Trả lỗi 422
    except HTTPException:  # Lỗi HTTP đã tạo sẵn
        raise  # thì ném lại nguyên vẹn
    except Exception as error:  # Bắt mọi lỗi khác
        logger.exception("[Fusion] Request failed")  # Ghi lỗi đầy đủ vào log
        raise HTTPException(status_code=500, detail="Full scan orchestration failed.") from error  # Trả lỗi 500 nhưng không lộ chi tiết nội bộ
