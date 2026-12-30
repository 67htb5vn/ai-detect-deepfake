"""
Pydantic schemas for the Deepfake module
"""
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator  # pydantic: thư viện kiểm tra dữ liệu theo khuôn định sẵn
from typing import Literal, Optional  # Literal: chỉ nhận vài giá trị cố định; Optional: có thể là None
from schemas.model import ModelPrediction, PipelineStatus, ScoreType  # Các khuôn dùng chung: kết quả mô hình, trạng thái, loại điểm
from schemas.explanations import ExplanationBundle  # Khuôn của phần giải thích


# ── Request ─────────────────────────────────────────────────
class MediaItem(BaseModel):  # Một ảnh/video thu được từ trang web
    id: str = Field(min_length=1, max_length=200)  # id: mã của media, dài 1-200 ký tự
    src: str = Field(min_length=1, max_length=2_100_000)  # src: địa chỉ ảnh hoặc dữ liệu ảnh mã hóa base64
    analysis_data_url: Optional[str] = Field(default=None, min_length=32, max_length=2_100_000)  # analysis_data_url: ảnh do extension chuẩn bị sẵn để phân tích
    type: Literal["image", "video", "video_embed"]  # type: loại media, chỉ nhận ba giá trị này
    width: Optional[int] = None  # width: chiều rộng
    height: Optional[int] = None  # height: chiều cao

    @field_validator("src")  # Kiểm tra riêng trường src
    @classmethod  # Hàm của lớp: nhận cls thay vì self
    def bound_source(cls, value: str) -> str:  # Giới hạn độ dài địa chỉ ảnh
        if not value.startswith("data:") and len(value) > 4096:  # Địa chỉ thường (không phải dữ liệu ảnh) mà dài quá 4096 ký tự
            raise ValueError("Media URL exceeds 4096 characters.")  # thì báo lỗi
        return value  # Hợp lệ thì trả lại giá trị

    @field_validator("analysis_data_url")  # Kiểm tra riêng trường analysis_data_url
    @classmethod  # Hàm của lớp: nhận cls thay vì self
    def validate_analysis_data_url(cls, value: Optional[str]) -> Optional[str]:  # Kiểm tra dữ liệu ảnh gửi kèm
        if value is not None and (not value.startswith("data:image/") or ";base64," not in value):  # Có giá trị nhưng không phải ảnh dạng base64
            raise ValueError("analysis_data_url must be a base64-encoded image data URL.")  # thì báo lỗi
        return value  # Hợp lệ thì trả lại giá trị


class DeepfakeRequest(BaseModel):  # Yêu cầu phân tích deepfake cho ảnh
    url: str          # URL trang web đang xét
    media: list[MediaItem] = Field(default_factory=list, max_length=10)  # media: danh sách tối đa 10 mục
    detector_model: Optional[str] = Field(default=None, min_length=1, max_length=120)  # detector_model: mô hình người dùng chọn (có thể bỏ trống)


class VideoFrameRequest(BaseModel):  # Một khung hình cắt từ video
    timestamp_seconds: float = Field(ge=0)  # timestamp_seconds: thời điểm trong video, từ 0 trở lên
    data_url: str = Field(min_length=32, max_length=2_100_000)  # data_url: ảnh khung hình dạng base64


class VideoAnalysisRequest(BaseModel):  # Yêu cầu phân tích video
    url: str  # url: trang chứa video
    id: str  # id: mã video
    src: str  # src: địa chỉ video
    session_id: str = Field(min_length=16, max_length=64)  # session_id: mã phiên quét
    duration_seconds: float = Field(gt=0)  # duration_seconds: độ dài video, phải lớn hơn 0
    segment_start_seconds: float = Field(ge=0)  # segment_start_seconds: điểm bắt đầu đoạn cần quét
    segment_end_seconds: float = Field(gt=0)  # segment_end_seconds: điểm kết thúc đoạn cần quét
    frames: list[VideoFrameRequest] = Field(min_length=3, max_length=10)  # frames: từ 3 đến 10 khung hình
    client_filter_stats: dict = Field(default_factory=dict)  # client_filter_stats: thống kê bước lọc khung hình ở extension
    detector_model: Optional[str] = Field(default=None, min_length=1, max_length=120)  # detector_model: mô hình người dùng chọn


class ScanSessionRequest(BaseModel):  # Yêu cầu mở phiên quét
    mode: Literal["image", "video"]  # mode: quét ảnh hoặc quét video


# ── Response ────────────────────────────────────────────────
class XAIFactor(BaseModel):  # Một yếu tố giải thích kết quả
    name: str  # name: tên yếu tố
    weight: float     # 0.0 – 1.0
    direction: str    # "positive" (tăng risk) | "negative" (giảm risk)


class XAIResult(BaseModel):  # Danh sách các yếu tố giải thích
    factors: list[XAIFactor]  # factors: các yếu tố


class FaceFinding(BaseModel):  # Kết quả của một khuôn mặt
    """Model result and explanation artifact for one detected face."""  # Mô tả lớp: kết quả và ảnh giải thích cho từng khuôn mặt

    face_index: int = Field(ge=1)  # face_index: khuôn mặt thứ mấy, đếm từ 1
    face_bbox: list[int] = Field(min_length=4, max_length=4)  # face_bbox: khung chữ nhật quanh mặt, gồm 4 số
    deepfake_score: Optional[float] = Field(default=None, ge=0, le=100)  # deepfake_score: điểm nghi giả, 0-100
    classification: Optional[str] = None  # classification: nhãn (giả/thật)
    artifacts: list[str] = Field(default_factory=list)  # artifacts: ảnh giải thích như bản đồ nhiệt Grad-CAM
    grad_cam_available: bool = False  # grad_cam_available: có ảnh Grad-CAM hay không


class FrameFinding(BaseModel):  # Kết quả của một khung hình video
    model_config = ConfigDict(protected_namespaces=())  # Cho phép tên trường bắt đầu bằng "model_"

    timestamp_seconds: float = Field(ge=0)  # timestamp_seconds: thời điểm của khung hình
    status: PipelineStatus  # status: trạng thái xử lý
    score: Optional[float] = Field(default=None, ge=0, le=100)  # score: điểm nghi giả, 0-100
    classification: Optional[str] = None  # classification: nhãn phân loại
    model_version: str = ""  # model_version: phiên bản mô hình
    model_predictions: list[ModelPrediction] = Field(default_factory=list)  # model_predictions: kết quả của từng mô hình
    face_bbox: Optional[list[int]] = None  # face_bbox: khung khuôn mặt chính
    face_count: int = Field(default=0, ge=0)  # face_count: số khuôn mặt tìm thấy
    face_findings: list[FaceFinding] = Field(default_factory=list)  # face_findings: kết quả từng khuôn mặt
    artifacts: list[str] = Field(default_factory=list)  # artifacts: ảnh giải thích
    explanation: ExplanationBundle = Field(default_factory=ExplanationBundle)  # explanation: phần giải thích


class MediaResult(BaseModel):  # Kết quả của một ảnh/video
    model_config = ConfigDict(protected_namespaces=())  # Cho phép tên trường bắt đầu bằng "model_"
    id: str  # id: mã media
    src: str  # src: địa chỉ media
    type: str  # type: loại media
    deepfake_score: Optional[float] = Field(default=None, ge=0, le=100)  # absent until inference is available
    score_type: Optional[ScoreType] = None  # score_type: loại điểm
    classification: Optional[str] = None  # classification: nhãn phân loại
    status: PipelineStatus = PipelineStatus.COMPLETED  # status: trạng thái, mặc định là hoàn thành
    confidence: Optional[float] = Field(default=None, ge=0, le=100)  # Supplied only when the model returns a real confidence value
    model_version: str  # model_version: phiên bản mô hình
    model_predictions: list[ModelPrediction] = Field(default_factory=list)  # model_predictions: kết quả của từng mô hình
    face_bbox: Optional[list[int]] = None  # face_bbox: khung khuôn mặt chính
    face_count: int = Field(default=0, ge=0)  # face_count: số khuôn mặt
    face_findings: list[FaceFinding] = Field(default_factory=list)  # face_findings: kết quả từng khuôn mặt
    client_filter_stats: Optional[dict] = None  # client_filter_stats: thống kê bước lọc ở extension
    grad_cam_available: bool = False  # grad_cam_available: có ảnh Grad-CAM không
    artifacts: list[str] = Field(default_factory=list)  # artifacts: ảnh giải thích
    face_detected: bool = True  # face_detected: có tìm thấy mặt không
    error: Optional[str] = None  # error: thông báo lỗi
    explanation: ExplanationBundle = Field(default_factory=ExplanationBundle)  # explanation: phần giải thích
    frame_findings: list[FrameFinding] = Field(default_factory=list)  # frame_findings: kết quả từng khung hình (với video)
    analyzed_segment_start_seconds: Optional[float] = None  # Điểm bắt đầu đoạn đã quét
    analyzed_segment_end_seconds: Optional[float] = None  # Điểm kết thúc đoạn đã quét
    analyzed_frame_count: Optional[int] = None  # Số khung hình đã phân tích
    processing_time_ms: Optional[float] = None  # Thời gian xử lý (mili giây)


class DeepfakeResponse(BaseModel):  # Phản hồi tổng của API deepfake
    model_config = ConfigDict(protected_namespaces=())  # Cho phép tên trường bắt đầu bằng "model_"
    success: bool  # success: có thành công không
    status: PipelineStatus = PipelineStatus.COMPLETED  # status: trạng thái chung
    classification: Optional[str] = None  # classification: nhãn chung
    confidence: Optional[float] = Field(default=None, ge=0, le=100)  # confidence: độ tin cậy 0-100
    overall_score: Optional[float] = Field(default=None, ge=0, le=100)  # null when a model is unavailable
    score_type: Optional[ScoreType] = None  # score_type: loại điểm
    media_count: int  # media_count: số media đã nhận
    flagged_count: Optional[int] = None  # null when inference is unavailable
    items: list[MediaResult]  # items: kết quả từng media
    xai: XAIResult  # xai: các yếu tố giải thích
    explanation: ExplanationBundle = Field(default_factory=ExplanationBundle)  # explanation: phần giải thích đầy đủ
    model_version: str  # model_version: phiên bản mô hình
    processing_time_ms: Optional[float] = None  # Thời gian xử lý (mili giây)
    error: Optional[str] = None  # error: thông báo lỗi

    @model_validator(mode="after")  # Kiểm tra cả đối tượng sau khi tạo
    def prevent_non_model_top_level_scores(self):  # Chặn việc trả điểm khi mô hình chưa chạy xong
        if self.status != PipelineStatus.COMPLETED and self.overall_score is not None:  # Chưa hoàn thành mà lại có điểm tổng
            raise ValueError("A top-level Deepfake model score requires a COMPLETED model result.")  # thì báo lỗi, tránh hiện điểm không có thật
        return self  # Hợp lệ thì trả lại đối tượng
