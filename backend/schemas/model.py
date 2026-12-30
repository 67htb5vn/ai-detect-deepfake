"""Stable, model-agnostic result contracts shared by pipelines and fusion."""  # Mô tả file: khuôn kết quả chung cho mọi mô hình và phần kết hợp
from enum import StrEnum  # StrEnum: tập giá trị chữ cố định
from typing import Any  # Any: gợi ý kiểu "bất kỳ"

from pydantic import BaseModel, Field  # BaseModel: lớp khuôn dữ liệu; Field: ràng buộc của trường


class PipelineStatus(StrEnum):  # Các trạng thái xử lý có thể có
    COMPLETED = "COMPLETED"  # Hoàn thành
    NO_DATA = "NO_DATA"  # Không có dữ liệu để phân tích
    MODEL_NOT_CONFIGURED = "MODEL_NOT_CONFIGURED"  # Mô hình chưa được cấu hình
    MODEL_ERROR = "MODEL_ERROR"  # Mô hình chạy bị lỗi
    PROCESSING = "PROCESSING"  # Đang xử lý
    PARTIAL = "PARTIAL"  # Chỉ xong một phần
    MOCK = "MOCK"  # Kết quả giả lập
    CANCELLED = "CANCELLED"  # Đã bị hủy


class ScoreType(StrEnum):  # Các loại điểm số
    MODEL_SCORE_UNCALIBRATED = "MODEL_SCORE_UNCALIBRATED"  # Điểm thô của mô hình, chưa phải xác suất
    CALIBRATED_RISK_SCORE = "CALIBRATED_RISK_SCORE"  # Điểm rủi ro đã hiệu chỉnh
    CALIBRATED_PROBABILITY = "CALIBRATED_PROBABILITY"  # Xác suất đã hiệu chỉnh
    MOCK = "MOCK"  # Điểm giả lập
    HEURISTIC_POINTS = "HEURISTIC_POINTS"  # Điểm cộng theo luật


class ModelInfo(BaseModel):  # Thông tin về một mô hình
    configured: bool = False  # configured: đã khai báo chưa
    loaded: bool = False  # loaded: đã nạp vào bộ nhớ chưa
    version: str = "not-configured"  # version: phiên bản
    error: str | None = None  # error: lý do không nạp được
    model_details: list[dict[str, Any]] = Field(default_factory=list)  # model_details: thông tin chi tiết


class ModelPrediction(BaseModel):  # Kết quả của một mô hình khi chạy nhiều mô hình
    """One model's output inside a configured multi-model branch."""  # Mô tả lớp: đầu ra của một mô hình trong nhánh nhiều mô hình

    model_name: str  # model_name: tên mô hình
    status: PipelineStatus  # status: trạng thái
    classification: str | None = None  # classification: nhãn phân loại
    score: float | None = Field(default=None, ge=0, le=100)  # score: điểm 0-100
    score_type: ScoreType | None = None  # score_type: loại điểm
    confidence: float | None = Field(default=None, ge=0, le=100)  # confidence: độ tin cậy 0-100
    model_version: str = ""  # model_version: phiên bản
    processing_time_ms: float | None = None  # Thời gian xử lý (mili giây)
    error: str | None = None  # error: thông báo lỗi


class NormalizedPrediction(BaseModel):  # Kết quả đã đưa về khuôn chung
    status: PipelineStatus  # status: trạng thái
    classification: str | None = None  # classification: nhãn phân loại
    score: float | None = Field(default=None, ge=0, le=100)  # score: điểm 0-100
    score_type: ScoreType | None = None  # score_type: loại điểm
    confidence: float | None = Field(default=None, ge=0, le=100)  # confidence: độ tin cậy 0-100
    processing_time_ms: float | None = None  # Thời gian xử lý (mili giây)
    metadata: dict[str, Any] = Field(default_factory=dict)  # metadata: thông tin kèm theo
    explanation: list[dict[str, Any]] = Field(default_factory=list)  # explanation: các mục giải thích
    explanation_method: str | None = None  # explanation_method: phương pháp giải thích


class FusionBranch(BaseModel):  # Một nhánh (deepfake hoặc phishing) khi kết hợp
    status: PipelineStatus  # status: trạng thái của nhánh
    result: NormalizedPrediction | None = None  # result: kết quả, có thể không có
    error: str | None = None  # error: thông báo lỗi

