"""
Backend configuration for the browser extension
Đọc từ file .env hoặc biến môi trường
"""
from typing import Any  # Any: gợi ý kiểu "bất kỳ"

from pydantic import Field, model_validator  # Field: khai báo ràng buộc của trường; model_validator: hàm kiểm tra cả đối tượng
from pydantic_settings import BaseSettings, SettingsConfigDict  # BaseSettings: lớp cấu hình tự đọc từ .env và biến môi trường
from pathlib import Path  # Path: xử lý đường dẫn file/thư mục
from functools import lru_cache  # lru_cache: ghi nhớ kết quả để chỉ tạo cấu hình một lần


class Settings(BaseSettings):  # Lớp chứa toàn bộ cấu hình của backend
    model_config = SettingsConfigDict(  # model_config: quy định cách pydantic đọc cấu hình
        env_file=".env",  # env_file: đọc giá trị từ file .env
        env_file_encoding="utf-8",  # env_file_encoding: file .env dùng bảng mã UTF-8
        case_sensitive=False,  # case_sensitive: không phân biệt chữ hoa/thường ở tên biến
        extra="ignore",  # extra: gặp biến lạ thì bỏ qua, không báo lỗi
        protected_namespaces=(),  # protected_namespaces: cho phép đặt tên trường bắt đầu bằng "model_"
    )

    # ── Chế độ ──────────────────────────────────────────────
    demo_mode: bool = False  # demo_mode: chế độ demo cũ, hiện không còn tác dụng

    # ── Model ───────────────────────────────────────────────
    model_weights_dir: Path = Path("./models/weights")  # model_weights_dir: thư mục chứa trọng số (weights) kiểu cũ
    active_model: str = "dinov2_frequency"  # active_model: mô hình deepfake đang dùng (DINOv2 + nhánh tần số)
    deepfake_default_detector: str | None = None  # deepfake_default_detector: mô hình mặc định khi người dùng không chọn
    deepfake_threshold: float = 0.5  # deepfake_threshold: ngưỡng 0.5, điểm từ ngưỡng trở lên bị coi là giả
    deepfake_model_dir: Path = Path(__file__).resolve().parent.parent / "moduleDeepfake"  # deepfake_model_dir: thư mục moduleDeepfake ở gốc dự án
    phishing_model_dir: Path = Path(__file__).resolve().parent.parent / "modulePhishing"  # phishing_model_dir: thư mục modulePhishing ở gốc dự án
    deepfake_model_version: str = "dinov2-vit-b14-frequency-hidf-gravex-segdeep-seed42"  # deepfake_model_version: tên phiên bản mô hình deepfake để hiển thị
    phishing_model_version: str = "phishing-unconfigured"  # phishing_model_version: phiên bản mô hình phishing (mặc định là chưa khai báo)
    deepfake_adapter: str = "services.model_adapters.dinov2:Dinov2Adapter"  # deepfake_adapter: đường dẫn "module:Lớp" của bộ chuyển đổi mô hình deepfake
    # Optional Deepfake model list. When present, each configured adapter is
    # run and reported separately; a mean score remains explicitly uncalibrated.
    deepfake_models: list[dict[str, Any]] = Field(default_factory=list)  # deepfake_models: danh sách nhiều mô hình deepfake chạy cùng lúc (mặc định rỗng)
    mock_adapters: bool = False  # mock_adapters: True thì trả kết quả giả lập để thử tích hợp
    dinov2_checkpoint_path: Path = (  # dinov2_checkpoint_path: đường dẫn file mô hình DINOv2 đã huấn luyện
        Path(__file__).resolve().parent.parent / "moduleDeepfake" / "weights" / "dinov2_frequency_selected.keras"  # Ghép đường dẫn: gốc dự án/moduleDeepfake/weights/tên file .keras
    )

    # Provisional, transparent Phishing heuristics. These are independent from
    # model scores and must be calibrated against a validation dataset later.
    phishing_risk_medium: int = 20  # Từ 20 điểm luật trở lên: rủi ro trung bình
    phishing_risk_high: int = 40  # Từ 40 điểm trở lên: rủi ro cao
    phishing_risk_critical: int = 70  # Từ 70 điểm trở lên: rủi ro nghiêm trọng
    phishing_url_feed_path: Path | None = None  # phishing_url_feed_path: file danh sách URL lừa đảo công khai (có thể không có)
    phishing_url_feed_max_age_hours: int = 36  # Danh sách URL cũ quá 36 giờ thì coi là hết hạn
    phishing_rule_points: dict[str, int] = {  # phishing_rule_points: số điểm cộng cho từng dấu hiệu lừa đảo
        "public_url_feed_match": 100,  # URL có trong danh sách lừa đảo công khai: cộng tối đa 100 điểm
        "url_long": 2, "url_very_long": 5, "long_domain": 2, "high_digit_ratio": 3,  # URL dài, tên miền dài, tỉ lệ chữ số cao
        "many_hyphens": 2, "special_characters": 2, "many_query_parameters": 2,  # Nhiều dấu gạch ngang, ký tự đặc biệt, nhiều tham số truy vấn
        "ip_address": 8, "at_symbol": 10,  # Dùng địa chỉ IP thay tên miền; có ký tự @ trong URL
        "many_subdomains": 3, "shortener": 2, "http_only": 1, "unicode_domain": 3,  # Nhiều tên miền con, link rút gọn, chỉ HTTP, tên miền có ký tự Unicode
        "typosquatting": 22, "homograph": 28, "brand_in_subdomain": 18, "brand_in_domain_label": 15,  # Giả mạo thương hiệu: gõ sai tên, ký tự trông giống, tên hãng nằm trong tên miền con/nhãn
        "keyword_login": 1, "keyword_verification": 2, "keyword_otp": 3,  # Từ khóa đăng nhập, xác minh, mã OTP
        "keyword_banking_payment": 2, "keyword_urgency": 2, "keyword_prize": 2,  # Từ khóa ngân hàng/thanh toán, hối thúc, trúng thưởng
        "password_form": 2, "external_form": 5, "external_sensitive_form": 12,  # Form có ô mật khẩu; form gửi ra ngoài; form nhạy cảm gửi ra ngoài
        "external_password_form": 20,  # Form mật khẩu gửi sang tên miền khác: dấu hiệu rất mạnh
        "cross_domain_refresh": 5, "brand_form_mismatch": 8,  # Tự chuyển hướng sang miền khác; form không khớp thương hiệu
    }

    # ── Server ──────────────────────────────────────────────
    host: str = "0.0.0.0"  # host: 0.0.0.0 nghĩa là nhận kết nối từ mọi địa chỉ mạng
    port: int = 8000  # port: cổng chạy máy chủ
    allowed_origins: str = "*"  # allowed_origins: nguồn được phép gọi API ("*" = tất cả)

    # ── Giới hạn ────────────────────────────────────────────
    max_media_per_request: int = 10  # Tối đa 10 ảnh/video mỗi yêu cầu
    max_image_size_mb: int = 10  # Ảnh tối đa 10 MB
    request_timeout_seconds: int = 30  # Thời gian chờ tối đa 30 giây

    # ── Backbone sizes (phải khớp với notebook) ─────────────
    backbone_sizes: dict = {  # backbone_sizes: kích thước ảnh đầu vào (pixel) của từng mô hình
        "xception": 299,  # Xception nhận ảnh 299x299
        "xception_frequency_v2": 380,  # Xception + nhánh tần số bản v2 nhận ảnh 380x380
        "xception_frequency_v2_deepfakefusion": 380,  # Bản v2 huấn luyện trên dữ liệu DeepfakeFusion, 380x380
        "dinov2_frequency": 380,  # DINOv2 + nhánh tần số, 380x380
        "resnet50": 224,  # ResNet50, 224x224
        "efficientnet_b4": 380,  # EfficientNet-B4, 380x380
        "mobilenetv3_large": 224,  # MobileNetV3 Large, 224x224
    }

    # ── Crop size gốc của face crops trong notebook ──────────
    crop_size: int = 380  # crop_size: kích thước ảnh khuôn mặt sau khi cắt

    @model_validator(mode="after")  # Chạy hàm này sau khi đã đọc xong mọi trường
    def resolve_module_directories(self):  # Đổi đường dẫn tương đối thành đường dẫn tuyệt đối
        for name in ("deepfake_model_dir", "phishing_model_dir"):  # Lần lượt xử lý thư mục của hai mô hình
            value = getattr(self, name)  # Lấy giá trị hiện tại của trường có tên name
            if value.is_absolute():  # Nếu đã là đường dẫn tuyệt đối
                continue  # thì giữ nguyên, sang trường kế tiếp
            candidates = (Path.cwd() / value, Path(__file__).resolve().parent / value,  # Các vị trí có thể: thư mục đang đứng, thư mục backend
                          Path(__file__).resolve().parent.parent / value)  # và thư mục gốc dự án
            resolved = next((candidate.resolve() for candidate in candidates if candidate.is_dir()), candidates[1].resolve())  # Lấy vị trí đầu tiên tồn tại; không có thì dùng vị trí thứ hai
            setattr(self, name, resolved)  # Ghi đường dẫn đã xử lý trở lại trường
        if not self.dinov2_checkpoint_path.is_absolute():  # Đường dẫn file DINOv2 còn là tương đối thì xử lý tương tự
            candidates = (  # Các vị trí có thể của file checkpoint
                Path.cwd() / self.dinov2_checkpoint_path,  # Tính từ thư mục đang đứng
                self.deepfake_model_dir / self.dinov2_checkpoint_path,  # Tính từ thư mục moduleDeepfake
                Path(__file__).resolve().parent / self.dinov2_checkpoint_path,  # Tính từ thư mục backend
            )
            self.dinov2_checkpoint_path = next(  # Gán lại đường dẫn checkpoint
                (candidate.resolve() for candidate in candidates if candidate.is_file()),  # Chọn file đầu tiên thực sự tồn tại
                candidates[1].resolve(),  # Không có file nào thì dùng vị trí trong moduleDeepfake
            )
        return self  # Trả lại đối tượng cấu hình đã chỉnh

    @model_validator(mode="after")  # Thêm một bước kiểm tra sau khi đọc xong
    def validate_phishing_heuristic_config(self):  # Kiểm tra ngưỡng và điểm luật phishing có hợp lệ không
        thresholds = (self.phishing_risk_medium, self.phishing_risk_high, self.phishing_risk_critical)  # Gom ba ngưỡng: trung bình, cao, nghiêm trọng
        if any(value < 1 or value > 100 for value in thresholds) or tuple(sorted(thresholds)) != thresholds:  # Ngưỡng phải nằm trong 1..100 và tăng dần
            raise ValueError("Phishing risk thresholds must be ordered and within 1..100.")  # Sai thì báo lỗi, không cho máy chủ khởi động
        if any(not isinstance(value, int) or value < 0 or value > 100 for value in self.phishing_rule_points.values()):  # Mỗi điểm luật phải là số nguyên từ 0 đến 100
            raise ValueError("Phishing rule points must be integers within 0..100.")  # Báo lỗi điểm luật không hợp lệ
        if not 1 <= self.phishing_url_feed_max_age_hours <= 168:  # Tuổi danh sách URL phải từ 1 đến 168 giờ (7 ngày)
            raise ValueError("Phishing URL feed age must be between 1 and 168 hours.")  # Báo lỗi thời hạn không hợp lệ
        return self  # Trả lại đối tượng cấu hình

    @property  # Cho phép gọi hàm như một thuộc tính
    def public_phishing_feed_path(self) -> Path:  # Đường dẫn file danh sách URL lừa đảo công khai
        if self.phishing_url_feed_path is None:  # Nếu không khai báo riêng
            return self.phishing_model_dir / "data" / "openphish_community.txt"  # dùng file OpenPhish mặc định trong modulePhishing/data
        if self.phishing_url_feed_path.is_absolute():  # Nếu đã là đường dẫn tuyệt đối
            return self.phishing_url_feed_path  # dùng luôn đường dẫn đó
        return (self.phishing_model_dir / self.phishing_url_feed_path).resolve()  # Còn tương đối thì tính từ thư mục modulePhishing

    @property  # Cho phép gọi hàm như một thuộc tính
    def weights_path(self) -> Path | None:  # Đường dẫn trọng số của mô hình đang dùng, có thể là None
        """Tìm file weights của active model."""  # Mô tả hàm: tìm file trọng số của mô hình đang dùng
        return self.weights_path_for_model(self.active_model)  # Gọi hàm tìm trọng số theo tên mô hình

    def weights_path_for_model(self, model_name: str) -> Path | None:  # Tìm file trọng số theo tên mô hình bất kỳ
        """Find the model-specific weights file in preferred and legacy folders."""  # Mô tả hàm: tìm ở thư mục mới trước, thư mục cũ sau
        candidates = [  # Danh sách các đường dẫn cần thử
            self.deepfake_model_dir / "weights" / f"{model_name}_selected.weights.h5",  # Thư mục mới, bản đã chọn (_selected)
            self.deepfake_model_dir / "weights" / f"{model_name}.weights.h5",  # Thư mục mới, tên thường
            self.model_weights_dir / f"{model_name}_selected.weights.h5",  # Thư mục cũ, bản đã chọn
            self.model_weights_dir / f"{model_name}.weights.h5",  # Thư mục cũ, tên thường
        ]
        for path in candidates:  # Thử lần lượt từng đường dẫn
            if path.is_file():  # Nếu file tồn tại
                return path  # trả về đường dẫn đó
        return None  # Không tìm thấy file nào

    def onnx_model_path_for_model(self, model_name: str) -> Path | None:  # Tìm file mô hình ONNX theo tên mô hình
        """Find the standalone ONNX artifact used for server inference."""  # Mô tả hàm: tìm file ONNX dùng để suy luận trên máy chủ
        candidates = [  # Danh sách các đường dẫn cần thử
            self.deepfake_model_dir / "weights" / f"{model_name}_selected.onnx",  # Thư mục mới, bản đã chọn
            self.deepfake_model_dir / "weights" / f"{model_name}.onnx",  # Thư mục mới, tên thường
            self.model_weights_dir / f"{model_name}_selected.onnx",  # Thư mục cũ, bản đã chọn
            self.model_weights_dir / f"{model_name}.onnx",  # Thư mục cũ, tên thường
        ]
        return next((path for path in candidates if path.is_file()), None)  # Trả về file đầu tiên tồn tại, không có thì None

    @property  # Cho phép gọi hàm như một thuộc tính
    def onnx_model_path(self) -> Path | None:  # Đường dẫn file ONNX của mô hình đang dùng
        return self.onnx_model_path_for_model(self.active_model)  # Gọi hàm tìm ONNX theo tên mô hình đang dùng

    @property  # Cho phép gọi hàm như một thuộc tính
    def deepfake_weights_path(self) -> Path | None:  # Tên gọi khác của weights_path
        return self.weights_path  # Trả về đúng giá trị weights_path

    @property  # Cho phép gọi hàm như một thuộc tính
    def model_input_size(self) -> int:  # Kích thước ảnh đầu vào của mô hình đang dùng
        return self.backbone_sizes.get(self.active_model, 299)  # Tra trong bảng, không có thì mặc định 299

    def model_input_size_for_model(self, model_name: str) -> int:  # Kích thước ảnh đầu vào theo tên mô hình
        return self.backbone_sizes.get(model_name, 299)  # Tra trong bảng, không có thì mặc định 299

    @property  # Cho phép gọi hàm như một thuộc tính
    def cors_origins(self) -> list[str]:  # Danh sách nguồn được phép gọi API (CORS)
        if self.allowed_origins == "*":  # Nếu cấu hình là "*"
            return ["*"]  # cho phép mọi nguồn
        return [o.strip() for o in self.allowed_origins.split(",")]  # Ngược lại tách chuỗi theo dấu phẩy và bỏ khoảng trắng


@lru_cache  # Chỉ tạo cấu hình một lần, các lần sau dùng lại
def get_settings() -> Settings:  # Hàm lấy cấu hình dùng chung cho cả dự án
    return Settings()  # Tạo đối tượng cấu hình
