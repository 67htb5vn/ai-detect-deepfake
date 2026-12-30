"""
Pydantic schemas for the Phishing module
"""
import json  # json: đọc/ghi dữ liệu JSON
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator  # pydantic: thư viện kiểm tra dữ liệu theo khuôn định sẵn
from typing import Optional  # Optional: giá trị có thể là None
from schemas.model import ModelPrediction, PipelineStatus, ScoreType  # Các khuôn dùng chung: kết quả mô hình, trạng thái, loại điểm
from schemas.explanations import ExplanationBundle  # Khuôn của phần giải thích


# ── Request ─────────────────────────────────────────────────
class PhishingRequest(BaseModel):  # Yêu cầu phân tích phishing
    url: str = Field(min_length=1, max_length=4096)  # url: địa chỉ trang, tối đa 4096 ký tự
    # Optional, transient URL used by the supplied model. The pipeline returns
    # only the origin and never stores this value.
    model_url: Optional[str] = Field(default=None, max_length=4096)  # model_url: URL đầy đủ chỉ dùng cho mô hình, không lưu lại
    content: str = Field(default="", max_length=20000)  # content: chữ trên trang, tối đa 20.000 ký tự
    html_snapshot: str = Field(default="", max_length=1_000_000)  # html_snapshot: mã HTML của trang, tối đa 1 triệu ký tự
    dom: dict = Field(default_factory=dict)  # dom: đặc trưng cấu trúc trang (form, liên kết...)

    @field_validator("dom")  # Kiểm tra riêng trường dom
    @classmethod  # Hàm của lớp: nhận cls thay vì self
    def bound_dom_payload(cls, value: dict) -> dict:  # Giới hạn kích thước dữ liệu dom
        if len(json.dumps(value, ensure_ascii=False, default=str).encode("utf-8")) > 60_000:  # Đổi ra JSON, nếu nặng hơn 60.000 byte
            raise ValueError("DOM feature payload exceeds the 60 KB limit.")  # thì báo lỗi
        return value  # Hợp lệ thì trả lại giá trị


# ── Response ────────────────────────────────────────────────
class XAIFactor(BaseModel):  # Một yếu tố giải thích kết quả
    name: str  # name: tên yếu tố
    weight: float  # weight: trọng số
    direction: str  # direction: làm tăng hay giảm rủi ro


class XAIResult(BaseModel):  # Danh sách các yếu tố giải thích
    factors: list[XAIFactor]  # factors: các yếu tố


class PhishingRiskIndicator(BaseModel):  # Một dấu hiệu rủi ro tìm được bằng luật
    id: str  # id: mã luật
    category: str  # category: nhóm dấu hiệu
    title: str  # title: tiêu đề
    description: str  # description: mô tả
    source: str  # source: lấy từ đâu (URL, nội dung, form...)
    severity: str  # severity: mức nghiêm trọng
    points: int = Field(ge=0, le=100)  # points: số điểm cộng, 0-100
    evidence: list[str] = Field(default_factory=list)  # evidence: bằng chứng cụ thể
    recommendation: str  # recommendation: lời khuyên


class HeuristicAssessment(BaseModel):  # Kết quả đánh giá theo luật
    status: str = "HEURISTIC_ONLY"  # status: chỉ là đánh giá theo luật
    score: float = Field(ge=0, le=100)  # score: tổng điểm luật, 0-100
    risk_level: str  # risk_level: mức rủi ro
    is_probability: bool = False  # is_probability: điểm này không phải xác suất
    provisional: bool = True  # provisional: tạm thời, chưa kiểm chứng trên dữ liệu
    method: str  # method: cách tính
    calculation: str = "min(100, sum of rule-indicator group points)"  # calculation: công thức = tổng điểm các nhóm, tối đa 100
    thresholds: dict[str, int]  # thresholds: các ngưỡng phân mức
    disclaimer: str  # disclaimer: lưu ý cho người đọc
    recommendations: list[str] = Field(default_factory=list)  # recommendations: các lời khuyên
    public_url_feed_status: str = "NOT_CONFIGURED"  # Trạng thái danh sách URL lừa đảo công khai
    public_url_feed_updated_at_utc: Optional[str] = None  # Thời điểm danh sách được cập nhật (giờ UTC)
    public_url_feed_match: bool = False  # URL có nằm trong danh sách không
    public_url_feed_entries: int = Field(default=0, ge=0)  # Số URL trong danh sách


class PhishingSignal(BaseModel):  # Một tín hiệu để hiển thị
    id: str  # id: mã tín hiệu
    name: str  # name: tên tín hiệu
    desc: str  # desc: mô tả
    severity: Optional[str] = None  # supplied by the adapter, when available
    score: float                # 0.0 – 1.0


class URLAnalysis(BaseModel):  # Kết quả phân tích URL
    domain: str  # domain: tên miền
    scanned_url: Optional[str] = None  # origin only; path, query, fragment and user-info are removed
    registered_domain: Optional[str] = None  # registered_domain: tên miền gốc đã đăng ký
    subdomains: str = ""  # subdomains: phần tên miền con
    tld: str = ""  # tld: đuôi tên miền (.com, .vn...)
    has_https: bool  # has_https: có dùng HTTPS không
    registered_days: Optional[int] = None  # registered_days: tên miền đã đăng ký bao nhiêu ngày
    redirect_count: Optional[int] = None  # redirect_count: số lần chuyển hướng
    is_ip_address: bool = False  # is_ip_address: có dùng địa chỉ IP không
    suspicious_tld: Optional[bool] = None  # suspicious_tld: đuôi tên miền có đáng ngờ không
    url_length: int = 0  # url_length: độ dài URL
    domain_length: int = 0  # domain_length: độ dài tên miền
    path_length: int = 0  # path_length: độ dài đường dẫn
    path_depth: int = 0  # path_depth: số cấp thư mục trong đường dẫn
    query_parameter_count: int = 0  # query_parameter_count: số tham số sau dấu ?
    dot_count: int = 0  # dot_count: số dấu chấm
    hyphen_count: int = 0  # hyphen_count: số dấu gạch ngang
    special_character_count: int = 0  # special_character_count: số ký tự đặc biệt
    digit_ratio: float = 0.0  # digit_ratio: tỉ lệ chữ số
    has_at_symbol: bool = False  # has_at_symbol: có ký tự @ không
    has_url_credentials: bool = False  # has_url_credentials: URL có chứa tên đăng nhập/mật khẩu không
    subdomain_count: int = 0  # subdomain_count: số tên miền con
    is_shortener: bool = False  # is_shortener: có phải link rút gọn không
    has_unicode_or_punycode: bool = False  # Có ký tự Unicode hoặc punycode không
    contains_punycode: bool = False  # contains_punycode: có dạng xn-- không
    brand_match: dict = Field(default_factory=dict)  # brand_match: kết quả so với tên các thương hiệu
    meta_refresh_count: int = 0  # meta_refresh_count: số thẻ tự chuyển trang
    meta_refresh_target_domains: list[str] = Field(default_factory=list)  # Các tên miền mà trang tự chuyển tới


class PhishingResponse(BaseModel):  # Phản hồi tổng của API phishing
    model_config = ConfigDict(protected_namespaces=())  # Cho phép tên trường bắt đầu bằng "model_"
    success: bool  # success: có thành công không
    status: PipelineStatus = PipelineStatus.COMPLETED  # status: trạng thái
    classification: Optional[str] = None  # classification: nhãn phân loại
    confidence: Optional[float] = Field(default=None, ge=0, le=100)  # confidence: độ tin cậy 0-100
    overall_score: Optional[float] = Field(default=None, ge=0, le=100)        # null when no model result exists
    model_prediction_score: Optional[float] = Field(default=None, ge=0, le=100)  # model_prediction_score: điểm của mô hình
    score_type: Optional[ScoreType] = None  # score_type: loại điểm
    calibrated_risk_score: Optional[float] = Field(default=None, ge=0, le=100)  # calibrated_risk_score: điểm rủi ro đã hiệu chỉnh
    final_risk_assessment: Optional[dict] = None  # final_risk_assessment: đánh giá rủi ro cuối cùng
    url_score: Optional[float] = Field(default=None, ge=0, le=100)  # url_score: điểm riêng của URL
    content_score: Optional[float] = Field(default=None, ge=0, le=100)  # content_score: điểm riêng của nội dung
    behavior_score: Optional[float] = Field(default=None, ge=0, le=100)  # behavior_score: điểm riêng của hành vi trang
    processing_time_ms: Optional[float] = None  # Thời gian xử lý (mili giây)
    content_analysis: dict = Field(default_factory=dict)  # content_analysis: phân tích nội dung chữ
    behavior_analysis: dict = Field(default_factory=dict)  # behavior_analysis: phân tích form, chuyển hướng...
    rule_indicators: list[PhishingRiskIndicator] = Field(default_factory=list)  # rule_indicators: các dấu hiệu theo luật
    heuristic_analysis: Optional[HeuristicAssessment] = None  # heuristic_analysis: đánh giá tổng theo luật
    model_explanation: ExplanationBundle = Field(default_factory=ExplanationBundle)  # model_explanation: giải thích từ mô hình
    model_predictions: list[ModelPrediction] = Field(default_factory=list)  # model_predictions: kết quả từng mô hình
    rule_explanation: ExplanationBundle = Field(default_factory=ExplanationBundle)  # rule_explanation: giải thích từ luật
    signals_count: int  # signals_count: số tín hiệu
    signals: list[PhishingSignal]  # signals: danh sách tín hiệu
    url_analysis: URLAnalysis  # url_analysis: phân tích URL
    xai: XAIResult  # xai: các yếu tố giải thích
    model_version: str  # model_version: phiên bản mô hình
    error: Optional[str] = None  # error: thông báo lỗi

    @model_validator(mode="after")  # Kiểm tra cả đối tượng sau khi tạo
    def prevent_non_model_scores(self):  # Chặn việc trả điểm mô hình khi mô hình chưa chạy xong
        if self.status != PipelineStatus.COMPLETED and any((  # Chưa hoàn thành mà có một trong các giá trị:
            self.overall_score is not None, self.model_prediction_score is not None,  # điểm tổng hoặc điểm mô hình
            self.confidence is not None,  # hoặc độ tin cậy
        )):
            raise ValueError("Phishing model scores require a COMPLETED model result.")  # thì báo lỗi
        return self  # Hợp lệ thì trả lại đối tượng


# ── Fusion ──────────────────────────────────────────────────
class FusionRequest(BaseModel):  # Yêu cầu quét toàn bộ
    url: str = Field(min_length=1, max_length=4096)  # url: địa chỉ trang
    model_url: Optional[str] = Field(default=None, max_length=4096)  # model_url: URL đầy đủ dùng cho mô hình
    media: list[dict] = Field(default_factory=list, max_length=10)  # media: tối đa 10 ảnh
    detector_model: Optional[str] = Field(default=None, min_length=1, max_length=120)  # detector_model: mô hình deepfake được chọn
    content: str = Field(default="", max_length=20000)  # content: chữ trên trang
    html_snapshot: str = Field(default="", max_length=1_000_000)  # html_snapshot: mã HTML của trang
    dom: dict = Field(default_factory=dict)  # dom: đặc trưng cấu trúc trang


class FusionResponse(BaseModel):  # Phản hồi của API quét toàn bộ
    success: bool  # success: có thành công không
    status: PipelineStatus = PipelineStatus.COMPLETED  # status: trạng thái chung
    recommendation: str  # recommendation: lời khuyên cuối cùng
    deepfake: dict = Field(default_factory=dict)  # deepfake: kết quả nhánh deepfake
    phishing: dict = Field(default_factory=dict)  # phishing: kết quả nhánh phishing
    branches: dict = Field(default_factory=dict)  # branches: trạng thái từng nhánh
    media_relation: dict = Field(default_factory=dict)  # media_relation: quan hệ giữa ảnh và trang
    multimodal_fusion: dict = Field(default_factory=dict)  # multimodal_fusion: kết luận kết hợp nhiều nguồn
    processing_time_ms: Optional[float] = None  # Thời gian xử lý (mili giây)
