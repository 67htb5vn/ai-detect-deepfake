"""Model-independent explanation and fusion explanation contracts."""  # Mô tả file: khuôn dữ liệu giải thích, dùng cho mọi mô hình
from enum import StrEnum  # StrEnum: tập giá trị chữ cố định
from typing import Any  # Any: gợi ý kiểu "bất kỳ"

from pydantic import BaseModel, Field  # BaseModel: lớp khuôn dữ liệu; Field: ràng buộc của trường


class ExplanationStatus(StrEnum):  # Trạng thái của phần giải thích
    AVAILABLE = "AVAILABLE"  # Có đầy đủ giải thích
    PARTIAL = "PARTIAL"  # Chỉ có một phần
    NOT_AVAILABLE = "NOT_AVAILABLE"  # Không có giải thích
    MODEL_NOT_CONFIGURED = "MODEL_NOT_CONFIGURED"  # Chưa cấu hình mô hình
    ERROR = "ERROR"  # Lỗi khi tạo giải thích


class ExplanationItem(BaseModel):  # Một mục giải thích
    id: str  # id: mã mục
    name: str  # name: tên hiển thị
    category: str | None = None  # category: nhóm
    severity: str | None = None  # severity: mức nghiêm trọng
    evidence: list[str] = Field(default_factory=list)  # evidence: danh sách bằng chứng
    source: str  # source: nguồn (mô hình hay luật)
    explanation_type: str  # explanation_type: kiểu giải thích
    feature_value: str | float | int | bool | None = None  # feature_value: giá trị đặc trưng đo được
    contribution: float | None = None  # contribution: mức đóng góp vào điểm
    contribution_scale: str | None = None  # contribution_scale: đơn vị của mức đóng góp (ví dụ logit thô)
    rule_points: int | None = Field(default=None, ge=0, le=100)  # rule_points: điểm luật, 0-100
    recommendation: str | None = None  # recommendation: lời khuyên cho người dùng
    scope: str | None = None  # scope: phạm vi áp dụng
    timestamp_seconds: float | None = Field(default=None, ge=0)  # timestamp_seconds: thời điểm trong video


class ExplanationBundle(BaseModel):  # Gói giải thích hoàn chỉnh
    status: ExplanationStatus = ExplanationStatus.NOT_AVAILABLE  # status: mặc định là chưa có
    method: str | None = None  # method: phương pháp giải thích đã dùng
    items: list[ExplanationItem] = Field(default_factory=list)  # items: các mục giải thích
    message: str | None = None  # message: lời nhắn cho người dùng
    limitations: list[str] = Field(default_factory=list)  # limitations: các hạn chế cần lưu ý
