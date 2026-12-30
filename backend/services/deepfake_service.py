"""Deepfake input pipeline, independent from model architecture and weights."""  # Mô tả file: xử lý đầu vào deepfake, không phụ thuộc vào mô hình cụ thể
import asyncio  # asyncio: chạy nhiều việc đồng thời
import base64  # base64: mã hóa dữ liệu nhị phân thành chữ
import binascii  # binascii: bắt lỗi giải mã base64
import io  # io: luồng dữ liệu trong bộ nhớ
import logging  # logging: ghi log
import time  # time: đo thời gian
from urllib.parse import urlparse  # urlparse: tách URL thành từng phần

import httpx  # httpx: tải ảnh qua HTTP
import numpy as np  # numpy: tính toán trên mảng số
from PIL import Image, UnidentifiedImageError  # PIL: mở và kiểm tra ảnh

from config import get_settings  # Hàm lấy cấu hình
from schemas.deepfake import (  # Nhập các khuôn dữ liệu
    DeepfakeRequest, DeepfakeResponse, FrameFinding, MediaItem, MediaResult, VideoAnalysisRequest,  # Khuôn yêu cầu, phản hồi, khung hình, media
    XAIFactor, XAIResult,  # Khuôn yếu tố giải thích
)
from schemas.explanations import ExplanationBundle, ExplanationItem, ExplanationStatus  # Khuôn phần giải thích
from schemas.model import ModelPrediction, NormalizedPrediction, PipelineStatus, ScoreType  # Khuôn kết quả mô hình và trạng thái
from services.model_adapters.registry import get_deepfake_adapter  # Lấy bộ chuyển đổi mô hình deepfake
from services.explanation_aggregation import aggregate_explanations, normalize_model_explanation  # Gộp và chuẩn hóa phần giải thích

logger = logging.getLogger(__name__)  # Bộ ghi log của file này
def _flagged_threshold() -> float:  # Ngưỡng để coi là giả
    return float(get_settings().deepfake_threshold) * 100.0  # Đổi ngưỡng 0-1 sang thang 0-100


async def download_image(url: str) -> np.ndarray | None:  # Tải và giải mã một ảnh, trả về mảng số hoặc None
    """Validate and decode one browser-provided image, without model preprocessing."""  # Mô tả hàm: chỉ kiểm tra và giải mã, chưa xử lý cho mô hình
    settings = get_settings()  # Đọc cấu hình
    max_bytes = settings.max_image_size_mb * 1024 * 1024  # Đổi giới hạn MB sang byte
    try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
        if url.startswith("data:image/"):  # Ảnh được nhúng thẳng trong URL
            header, encoded = url.split(",", 1)  # Tách phần khai báo và phần dữ liệu
            if ";base64" not in header:  # Không phải base64
                return None  # thì từ chối
            raw = base64.b64decode(encoded, validate=True)  # Giải mã base64 thành dữ liệu nhị phân
            if len(raw) > max_bytes:  # Ảnh nặng quá giới hạn
                return None  # thì từ chối
        else:  # Trường hợp còn lại
            parsed = urlparse(url)  # URL thường thì tách ra để kiểm tra
            if parsed.scheme not in ("http", "https") or not parsed.hostname:  # Chỉ nhận http/https và phải có tên miền
                return None  # không đúng thì từ chối
            chunks: list[bytes] = []  # chunks: các mảnh dữ liệu tải về
            size = 0  # size: tổng dung lượng đã tải
            async with httpx.AsyncClient(timeout=settings.request_timeout_seconds, follow_redirects=True,  # Mở kết nối HTTP, có giới hạn thời gian, tự theo chuyển hướng
                                         headers={"User-Agent": "AIWebExtension/1.0"}) as client:  # Khai báo tên chương trình khi tải
                async with client.stream("GET", url) as response:  # Tải theo từng mảnh thay vì tải hết một lần
                    if response.status_code != 200 or not response.headers.get("content-type", "").startswith("image/"):  # Tải lỗi hoặc nội dung không phải ảnh
                        return None  # thì từ chối
                    async for chunk in response.aiter_bytes():  # Nhận từng mảnh dữ liệu
                        size += len(chunk)  # Cộng dồn dung lượng
                        if size > max_bytes:  # Vượt giới hạn
                            return None  # dừng ngay, từ chối
                        chunks.append(chunk)  # Lưu mảnh vừa tải
            raw = b"".join(chunks)  # Ghép các mảnh lại
        with Image.open(io.BytesIO(raw)) as image:  # Mở ảnh từ bộ nhớ
            image.verify()  # Kiểm tra file ảnh có bị hỏng không
        with Image.open(io.BytesIO(raw)) as image:  # Mở lại lần nữa vì verify() làm đối tượng ảnh hết dùng được
            return np.asarray(image.convert("RGB"))  # Đổi sang RGB và trả về mảng số
    except (ValueError, binascii.Error, UnidentifiedImageError, OSError, httpx.HTTPError) as error:  # Bắt các lỗi giải mã, ảnh hỏng, lỗi mạng
        logger.info("[DeepfakePipeline] Input rejected: %s", str(error)[:160])  # Ghi log lý do từ chối
        return None  # Trả về None


async def _analyze_single_media(item: MediaItem, detector_model: str | None = None) -> MediaResult:  # Phân tích một ảnh
    started = time.perf_counter()  # Bắt đầu đo thời gian
    if item.type != "image":  # Không phải ảnh
        return MediaResult(id=item.id, src=item.src, type=item.type, deepfake_score=None,  # trả về kết quả rỗng
                           classification=None, status=PipelineStatus.NO_DATA,  # trạng thái: không có dữ liệu
                           model_version="", error="This pipeline accepts image inputs only.", face_detected=False,  # kèm lý do: chỉ nhận ảnh
                           explanation=ExplanationBundle(message="No model explanation is available for this input."))  # kèm lời nhắn phần giải thích
    image = await download_image(item.analysis_data_url or item.src)  # Lấy ảnh do extension gửi, không có thì tải từ địa chỉ gốc
    if image is None:  # Không đọc được ảnh
        return MediaResult(id=item.id, src=item.src, type=item.type, deepfake_score=None,  # trả về kết quả rỗng
                           classification=None, status=PipelineStatus.NO_DATA, model_version="",  # trạng thái: không có dữ liệu
                           error="Image could not be validated or decoded.", face_detected=False,  # kèm lý do: ảnh không đọc được
                           explanation=ExplanationBundle(message="No model explanation is available because the image was not decoded."))  # kèm lời nhắn phần giải thích
    try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
        adapter = get_deepfake_adapter(detector_model)  # Lấy mô hình theo tên người dùng chọn
        prediction = await asyncio.to_thread(adapter.predict, image)  # Chạy mô hình ở luồng khác để không chặn máy chủ
    except Exception:  # Mô hình gặp lỗi
        logger.exception("[DeepfakePipeline] Model adapter failed")  # ghi lỗi vào log
        prediction = NormalizedPrediction(  # tạo kết quả báo lỗi
            status=PipelineStatus.MODEL_ERROR,  # trạng thái: lỗi mô hình
            metadata={"model_version": "deepfake-adapter-error"},  # phiên bản: ghi rõ là lỗi
        )
    model_version = str(prediction.metadata.get("model_version") or  # Lấy phiên bản mô hình
                        prediction.metadata.get("model", {}).get("version", "deepfake-unconfigured"))  # không có thì tìm trong thông tin mô hình
    face_detected = bool(prediction.metadata.get("face_detected", False))  # Có tìm thấy khuôn mặt không
    error = None  # error: mặc định không có lỗi
    if prediction.status == PipelineStatus.MODEL_NOT_CONFIGURED:  # Mô hình chưa cấu hình
        error = prediction.metadata.get("model", {}).get("error", "Deepfake model is not configured.")  # lấy lý do từ thông tin mô hình
    elif prediction.status == PipelineStatus.MODEL_ERROR:  # Mô hình chạy lỗi
        error = next((str(item.get("message")) for item in prediction.explanation if item.get("message")),  # lấy lời nhắn lỗi đầu tiên
                     "Deepfake inference failed.")  # không có thì dùng câu mặc định
    elif prediction.status == PipelineStatus.NO_DATA:  # Không có dữ liệu
        error = str(prediction.metadata.get("no_data_reason") or "No usable face was detected; this input was not classified.")  # thường là do không tìm thấy khuôn mặt
    elif prediction.status == PipelineStatus.PARTIAL:  # Chỉ xong một phần
        model_rows = prediction.metadata.get("model_predictions", [])  # lấy kết quả của từng mô hình
        if isinstance(model_rows, list):  # Nếu đúng là danh sách
            completed_count = sum(1 for item in model_rows if isinstance(item, dict)  # đếm số mô hình đã xong
                                  and item.get("status") == PipelineStatus.COMPLETED.value  # có trạng thái hoàn thành
                                  and item.get("score") is not None)  # và có điểm số
            error = f"{completed_count}/{len(model_rows)} configured models returned results; no ensemble score is available."  # báo bao nhiêu mô hình đã trả kết quả
    explanation = normalize_model_explanation(  # Chuẩn hóa phần giải thích
        prediction.explanation, prediction.status, "DEEPFAKE_MODEL",  # Đưa vào giải thích thô, trạng thái, nguồn
        prediction.explanation_method, scope=item.id,  # phương pháp và mã ảnh
    )
    score_type = prediction.score_type or (  # Xác định loại điểm
        ScoreType.MODEL_SCORE_UNCALIBRATED if prediction.status == PipelineStatus.COMPLETED  # Mặc định là điểm thô chưa hiệu chỉnh
        else ScoreType.MOCK if prediction.status == PipelineStatus.MOCK else None  # hoặc điểm giả lập
    )
    artifacts = prediction.metadata.get("artifacts", [])  # Các ảnh giải thích (Grad-CAM)
    artifacts = [str(value)[:1_000_000] for value in artifacts[:3] if isinstance(value, str)] if isinstance(artifacts, list) else []  # Giữ tối đa 3 ảnh, giới hạn độ dài mỗi ảnh
    model_predictions = prediction.metadata.get("model_predictions", [])  # Kết quả của từng mô hình
    model_predictions = model_predictions if isinstance(model_predictions, list) else []  # Sai định dạng thì thay bằng danh sách rỗng
    return MediaResult(  # Tạo kết quả cho ảnh này
        id=item.id, src=item.src, type=item.type,  # Mã, địa chỉ và loại
        deepfake_score=prediction.score if prediction.status == PipelineStatus.COMPLETED else None,  # Chỉ trả điểm khi mô hình chạy xong
        score_type=score_type,  # Loại điểm
        classification=prediction.classification if prediction.status == PipelineStatus.COMPLETED else None,  # Chỉ trả nhãn khi mô hình chạy xong
        confidence=prediction.confidence if prediction.status == PipelineStatus.COMPLETED else None,  # Chỉ trả độ tin cậy khi mô hình chạy xong
        status=prediction.status, model_version=model_version,  # Trạng thái và phiên bản
        model_predictions=model_predictions,  # Kết quả từng mô hình
        face_bbox=prediction.metadata.get("face_bbox"),  # Khung khuôn mặt
        face_count=int(prediction.metadata.get("face_count", 1 if face_detected else 0) or 0),  # Số khuôn mặt
        face_findings=prediction.metadata.get("face_findings", []),  # Kết quả từng khuôn mặt
        grad_cam_available=bool(prediction.metadata.get("grad_cam_available", False)),  # Có ảnh Grad-CAM không
        artifacts=artifacts, face_detected=face_detected, error=error, explanation=explanation,  # Ảnh giải thích, có mặt không, lỗi, phần giải thích
        processing_time_ms=prediction.processing_time_ms if prediction.processing_time_ms is not None else round((time.perf_counter() - started) * 1000, 1),  # Thời gian xử lý, mô hình không báo thì tự tính
    )


async def analyze_deepfake(request: DeepfakeRequest) -> DeepfakeResponse:  # Phân tích nhiều ảnh trong một yêu cầu
    started = time.perf_counter()  # Bắt đầu đo thời gian
    maximum = min(10, get_settings().max_media_per_request)  # Số ảnh tối đa
    if len(request.media) > maximum:  # Quá số ảnh
        raise ValueError(f"At most {maximum} images may be submitted per scan.")  # báo lỗi
    if any(item.type != "image" for item in request.media):  # Có mục không phải ảnh
        raise ValueError("Deepfake image pipeline accepts images only; use the video pipeline for video.")  # báo lỗi
    if not request.media:  # Không có ảnh nào
        return DeepfakeResponse(success=False, status=PipelineStatus.NO_DATA, overall_score=None,  # trả về phản hồi rỗng
                                media_count=0, flagged_count=0, items=[], xai=XAIResult(factors=[]),  # số ảnh bằng 0
                                model_version="", error="No image was selected.",  # kèm lý do
                                explanation=ExplanationBundle(message="No media was available to explain."))  # kèm lời nhắn phần giải thích
    results = await asyncio.gather(*(  # Phân tích mọi ảnh đồng thời
        _analyze_single_media(item, request.detector_model) for item in request.media  # mỗi ảnh một tác vụ
    ))
    statuses = {result.status for result in results}  # Tập hợp trạng thái của các ảnh
    if PipelineStatus.COMPLETED in statuses:  # Có ảnh đã xong
        status = PipelineStatus.COMPLETED if statuses == {PipelineStatus.COMPLETED} else PipelineStatus.PARTIAL  # xong hết là hoàn thành, còn lại là một phần
    elif PipelineStatus.PARTIAL in statuses:  # Có ảnh xong một phần
        status = PipelineStatus.PARTIAL  # trạng thái chung là một phần
    elif PipelineStatus.MOCK in statuses:  # Có kết quả giả lập
        status = PipelineStatus.MOCK  # trạng thái chung là giả lập
    elif PipelineStatus.MODEL_ERROR in statuses:  # Có ảnh bị lỗi mô hình
        status = PipelineStatus.MODEL_ERROR  # trạng thái chung là lỗi mô hình
    elif PipelineStatus.MODEL_NOT_CONFIGURED in statuses:  # Mô hình chưa cấu hình
        status = PipelineStatus.MODEL_NOT_CONFIGURED  # trạng thái chung là chưa cấu hình
    else:  # Trường hợp còn lại
        status = PipelineStatus.NO_DATA  # trạng thái chung là không có dữ liệu
    valid = [result.deepfake_score for result in results if result.status == PipelineStatus.COMPLETED and result.deepfake_score is not None]  # Điểm của các ảnh đã xong
    # A top-level branch score is meaningful only when every submitted item
    # produced a real model result. Per-item completed results remain available.
    score = round(max(valid), 1) if valid and status == PipelineStatus.COMPLETED else None  # Điểm chung = điểm cao nhất, chỉ tính khi mọi ảnh đều xong
    return DeepfakeResponse(  # Tạo phản hồi
        success=status in (PipelineStatus.COMPLETED, PipelineStatus.MOCK), status=status,  # Thành công khi hoàn thành hoặc giả lập
        classification=("DEEPFAKE" if score is not None and score >= _flagged_threshold() else "AUTHENTIC") if score is not None else None,  # Điểm từ ngưỡng trở lên là DEEPFAKE, dưới là AUTHENTIC
        overall_score=score,  # Điểm chung
        score_type=(ScoreType.MODEL_SCORE_UNCALIBRATED if status == PipelineStatus.COMPLETED else ScoreType.MOCK if status == PipelineStatus.MOCK else None),  # Loại điểm
        media_count=len(results), flagged_count=sum(1 for value in valid if value >= _flagged_threshold()) if status == PipelineStatus.COMPLETED else None,  # Số ảnh và số ảnh bị nghi giả
        items=results,  # Kết quả từng ảnh
        xai=XAIResult(factors=_legacy_factors(aggregate_explanations([item.explanation for item in results]))),  # Yếu tố giải thích theo khuôn cũ
        explanation=aggregate_explanations([item.explanation for item in results]),  # Phần giải thích đã gộp
        model_version=next((result.model_version for result in results if result.model_version), ""),  # Lấy phiên bản đầu tiên có giá trị
        processing_time_ms=round((time.perf_counter() - started) * 1000, 1),  # Tổng thời gian xử lý
        error="; ".join(dict.fromkeys(result.error for result in results if result.error)) or None,  # Gộp các lỗi, bỏ trùng
    )


async def analyze_video_frames(request: VideoAnalysisRequest) -> DeepfakeResponse:  # Phân tích các khung hình của một video
    """Validate a bounded segment and run its browser-captured frames through the image pipeline."""  # Mô tả hàm: kiểm tra đoạn video rồi cho từng khung hình chạy như ảnh
    started = time.perf_counter()  # Bắt đầu đo thời gian
    settings = get_settings()  # Đọc cấu hình
    if len(request.frames) > min(10, settings.max_media_per_request):  # Quá số khung hình
        raise ValueError("Frame count exceeds the configured server limit.")  # báo lỗi
    if request.segment_end_seconds <= request.segment_start_seconds:  # Điểm kết thúc không nằm sau điểm bắt đầu
        raise ValueError("Segment end must follow segment start.")  # báo lỗi
    if request.segment_end_seconds > request.duration_seconds:  # Đoạn chọn dài hơn video
        raise ValueError("Selected segment exceeds the video duration.")  # báo lỗi
    if request.segment_end_seconds - request.segment_start_seconds > 120:  # Đoạn chọn dài hơn 120 giây
        raise ValueError("Video analysis segments cannot exceed 120 seconds.")  # báo lỗi
    timestamps = [frame.timestamp_seconds for frame in request.frames]  # Lấy thời điểm của từng khung hình
    if any(not request.segment_start_seconds <= point <= request.segment_end_seconds for point in timestamps):  # Có khung hình nằm ngoài đoạn đã chọn
        raise ValueError("A frame timestamp is outside the selected segment.")  # báo lỗi
    if timestamps != sorted(timestamps) or len(set(timestamps)) != len(timestamps):  # Thời điểm không tăng dần hoặc bị trùng
        raise ValueError("Frame timestamps must be unique and increasing.")  # báo lỗi
    frame_request = DeepfakeRequest(url=request.url, detector_model=request.detector_model, media=[  # Đóng gói các khung hình thành yêu cầu phân tích ảnh
        MediaItem(id=f"{request.id}_frame_{i + 1}", src=frame.data_url, type="image")  # mỗi khung hình là một ảnh, đặt mã theo số thứ tự
        for i, frame in enumerate(request.frames)  # duyệt kèm số thứ tự
    ])
    frame_response = await analyze_deepfake(frame_request)  # Chạy phân tích ảnh cho mọi khung hình
    completed = [item for item in frame_response.items if item.status == PipelineStatus.COMPLETED and item.deepfake_score is not None]  # Các khung hình đã có điểm
    score = round(sum(item.deepfake_score for item in completed) / len(completed), 1) if completed and frame_response.status == PipelineStatus.COMPLETED else None  # Điểm video = trung bình điểm các khung hình, chỉ khi mọi khung đều xong
    status = frame_response.status  # Trạng thái chung
    representative = next((item for item in completed if item.face_bbox), None)  # Khung hình đại diện: khung đầu tiên có khuôn mặt
    summary = MediaResult(  # Tạo kết quả tóm tắt cho video
        id=request.id, src=request.src, type="video", deepfake_score=score,  # Mã, địa chỉ, loại, điểm
        score_type=(ScoreType.MODEL_SCORE_UNCALIBRATED if status == PipelineStatus.COMPLETED else ScoreType.MOCK if status == PipelineStatus.MOCK else None),  # Loại điểm
        classification=("DEEPFAKE" if score is not None and score >= _flagged_threshold() else "AUTHENTIC") if score is not None else None,  # Nhãn theo ngưỡng
        confidence=None, status=status, model_version=frame_response.model_version,  # Không có độ tin cậy; trạng thái và phiên bản
        model_predictions=_aggregate_video_model_predictions(frame_response.items),  # Gộp kết quả của từng mô hình qua các khung hình
        face_bbox=representative.face_bbox if representative else None,  # Khung khuôn mặt của khung hình đại diện
        face_count=max((item.face_count for item in completed), default=0),  # Số khuôn mặt nhiều nhất trong một khung hình
        face_findings=[finding for item in completed for finding in item.face_findings],  # Gom kết quả mọi khuôn mặt
        client_filter_stats=request.client_filter_stats,  # Thống kê bước lọc ở extension
        grad_cam_available=any(item.grad_cam_available for item in completed),  # Có khung nào có ảnh Grad-CAM không
        artifacts=next((item.artifacts for item in completed if item.artifacts), []),  # Lấy ảnh giải thích của khung đầu tiên có
        face_detected=any(item.face_detected for item in completed),  # Có khung nào thấy mặt không
        error=frame_response.error, analyzed_segment_start_seconds=request.segment_start_seconds,  # Lỗi và điểm bắt đầu đoạn
        analyzed_segment_end_seconds=request.segment_end_seconds, analyzed_frame_count=len(request.frames),  # Điểm kết thúc đoạn và số khung hình
        processing_time_ms=frame_response.processing_time_ms,  # Thời gian xử lý
        explanation=frame_response.explanation,  # Phần giải thích
        frame_findings=[FrameFinding(  # Kết quả từng khung hình
            timestamp_seconds=frame.timestamp_seconds,  # Thời điểm
            status=item.status,  # Trạng thái
            score=item.deepfake_score if item.status == PipelineStatus.COMPLETED else None,  # Điểm, chỉ khi đã xong
            classification=item.classification if item.status == PipelineStatus.COMPLETED else None,  # Nhãn, chỉ khi đã xong
            model_version=item.model_version,  # Phiên bản mô hình
            model_predictions=item.model_predictions,  # Kết quả từng mô hình
            face_bbox=item.face_bbox,  # Khung khuôn mặt
            face_count=item.face_count,  # Số khuôn mặt
            face_findings=item.face_findings,  # Kết quả từng khuôn mặt
            artifacts=item.artifacts,  # Ảnh giải thích
            explanation=item.explanation,  # Phần giải thích
        ) for frame, item in zip(request.frames, frame_response.items)],  # Ghép từng khung hình với kết quả của nó
    )
    return DeepfakeResponse(  # Tạo phản hồi
        success=status in (PipelineStatus.COMPLETED, PipelineStatus.MOCK), status=status,  # Thành công khi hoàn thành hoặc giả lập
        classification=summary.classification, confidence=None, overall_score=score,  # Nhãn và điểm của video
        media_count=1, flagged_count=(sum(1 for item in completed if item.deepfake_score >= _flagged_threshold()) if status == PipelineStatus.COMPLETED else None),  # 1 video, kèm số khung hình bị nghi giả
        items=[summary], xai=frame_response.xai, explanation=frame_response.explanation, model_version=summary.model_version,  # Kết quả, phần giải thích, phiên bản
        processing_time_ms=round((time.perf_counter() - started) * 1000, 1), error=summary.error,  # Tổng thời gian và lỗi
    )


def _legacy_factors(bundle: ExplanationBundle) -> list[XAIFactor]:  # Đổi phần giải thích sang khuôn cũ
    factors = []  # factors: danh sách kết quả
    for item in bundle.items:  # Duyệt từng mục giải thích
        if item.contribution is None or abs(item.contribution) > 1:  # Không có mức đóng góp, hoặc vượt ngoài khoảng -1..1
            continue  # thì bỏ qua
        factors.append(XAIFactor(  # Thêm một yếu tố
            name=item.name, weight=abs(item.contribution),  # Tên và độ lớn đóng góp
            direction="negative" if item.contribution < 0 else "positive",  # Số âm là giảm rủi ro, số dương là tăng
        ))
    return factors  # Trả về danh sách


def _aggregate_video_model_predictions(items: list[MediaResult]) -> list[ModelPrediction]:  # Gộp kết quả mỗi mô hình qua mọi khung hình
    grouped: dict[str, list[ModelPrediction]] = {}  # Bảng tra: tên mô hình -> các kết quả
    for item in items:  # Duyệt từng khung hình
        for prediction in item.model_predictions:  # Duyệt kết quả từng mô hình
            grouped.setdefault(prediction.model_name, []).append(prediction)  # Gom vào nhóm theo tên mô hình

    summaries: list[ModelPrediction] = []  # summaries: kết quả gộp
    for model_name, predictions in grouped.items():  # Duyệt từng mô hình
        valid = [item for item in predictions  # Các kết quả hợp lệ
                 if item.status == PipelineStatus.COMPLETED and item.score is not None]  # đã hoàn thành và có điểm
        if len(predictions) == len(items) and len(valid) == len(items):  # Mô hình chạy xong ở mọi khung hình
            scores = [item.score for item in valid if item.score is not None]  # lấy danh sách điểm
            labels = [item.classification for item in valid if item.classification]  # lấy danh sách nhãn
            counts = {label: labels.count(label) for label in set(labels)}  # đếm số lần mỗi nhãn xuất hiện
            winners = [label for label, count in counts.items() if count == max(counts.values())] if counts else []  # tìm nhãn được bầu nhiều nhất
            summaries.append(ModelPrediction(  # Tạo kết quả gộp
                model_name=model_name,  # Tên mô hình
                status=PipelineStatus.COMPLETED,  # Trạng thái hoàn thành
                classification=winners[0] if len(winners) == 1 else None,  # Lấy nhãn nhiều phiếu nhất, hòa phiếu thì để trống
                score=round(sum(scores) / len(scores), 1),  # Điểm trung bình
                score_type=valid[0].score_type,  # Loại điểm
                model_version=valid[0].model_version,  # Phiên bản
                processing_time_ms=sum(item.processing_time_ms or 0 for item in valid),  # Tổng thời gian xử lý
            ))
        else:  # Trường hợp còn lại
            summaries.append(ModelPrediction(  # thiếu kết quả ở vài khung hình
                model_name=model_name,  # Tên mô hình
                status=PipelineStatus.PARTIAL,  # Trạng thái chỉ xong một phần
                model_version=predictions[0].model_version,  # Phiên bản
                error="This model did not return a completed score for every analyzed frame.",  # Lý do: không đủ điểm cho mọi khung hình
            ))
    return summaries  # Trả về kết quả gộp
