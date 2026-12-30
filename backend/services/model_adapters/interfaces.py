from typing import Any, Protocol  # Any: kiểu bất kỳ; Protocol: khai báo các hàm mà một lớp phải có

from schemas.model import ModelInfo, NormalizedPrediction  # Khuôn thông tin mô hình và khuôn kết quả chung


class DeepfakeAdapter(Protocol):  # Các hàm bắt buộc của bộ chuyển đổi deepfake
    def load_model(self) -> ModelInfo: ...  # Nạp mô hình
    def get_model_info(self) -> ModelInfo: ...  # Lấy thông tin mô hình
    def validate_model(self) -> ModelInfo: ...  # Kiểm tra mô hình
    def preprocess(self, image: Any) -> Any: ...  # Chuẩn bị ảnh trước khi đưa vào mô hình
    def predict(self, image: Any) -> NormalizedPrediction: ...  # Dự đoán, trả về kết quả chuẩn
    def postprocess(self, raw_output: Any) -> NormalizedPrediction: ...  # Đổi đầu ra thô thành kết quả chuẩn


class PhishingAdapter(Protocol):  # Các hàm bắt buộc của bộ chuyển đổi phishing
    def load_model(self) -> ModelInfo: ...  # Nạp mô hình
    def get_model_info(self) -> ModelInfo: ...  # Lấy thông tin mô hình
    def validate_model(self) -> ModelInfo: ...  # Kiểm tra mô hình
    def preprocess(self, features: dict[str, Any]) -> Any: ...  # Chuẩn bị đặc trưng trước khi đưa vào mô hình
    def predict(self, features: dict[str, Any]) -> NormalizedPrediction: ...  # Dự đoán, trả về kết quả chuẩn
    def postprocess(self, raw_output: Any) -> NormalizedPrediction: ...  # Đổi đầu ra thô thành kết quả chuẩn
