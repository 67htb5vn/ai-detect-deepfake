"""Compatibility entry point for the model-independent phishing pipeline."""  # Mô tả file: cửa vào của phần phishing, giữ tên hàm cũ cho nơi khác gọi
from schemas.phishing import PhishingRequest, PhishingResponse  # Khuôn dữ liệu yêu cầu và phản hồi
from services.pipelines.phishing import analyze_phishing_pipeline  # Hàm chứa toàn bộ các bước phân tích phishing


async def analyze_phishing(request: PhishingRequest) -> PhishingResponse:  # Hàm được router gọi
    return await analyze_phishing_pipeline(request)  # Chuyển thẳng sang quy trình phân tích chính
