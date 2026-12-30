"""
FastAPI backend for the browser extension
Entry point: uvicorn main:app --reload
"""
import logging  # logging: ghi log
import os  # os: biến môi trường và thao tác hệ điều hành
import time  # time: đo thời gian
from contextlib import asynccontextmanager  # asynccontextmanager: viết hàm chạy lúc bật và tắt máy chủ

from fastapi import FastAPI, Request  # FastAPI: khung làm web API; Request: yêu cầu gửi tới
from fastapi.middleware.cors import CORSMiddleware  # CORSMiddleware: cho phép trang/extension khác nguồn gọi API
from fastapi.responses import JSONResponse  # JSONResponse: trả kết quả dạng JSON

# ── Logging ───────────────────────────────────────────────────
logging.basicConfig(  # Cài đặt cách ghi log
    level=logging.INFO,  # level: ghi từ mức INFO trở lên
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",  # format: giờ, mức độ, tên bộ ghi, nội dung
    datefmt="%H:%M:%S",  # datefmt: chỉ hiện giờ:phút:giây
)
logger = logging.getLogger("ai_web_extension")  # Tạo bộ ghi log riêng cho dự án

# ── Config ────────────────────────────────────────────────────
from config import get_settings  # Nhập hàm lấy cấu hình
settings = get_settings()  # Đọc cấu hình một lần, dùng cho cả file


# ── Lifespan (startup / shutdown) ─────────────────────────────
@asynccontextmanager  # Biến hàm dưới thành khối "bật - chạy - tắt"
async def lifespan(app: FastAPI):  # lifespan: việc cần làm khi máy chủ bật và tắt
    logger.info("=" * 55)  # In dòng kẻ ngang vào log
    logger.info("  AI Web Analysis Backend — Starting")  # Báo máy chủ đang khởi động
    logger.info(f"  Mock adapters: {settings.mock_adapters}")  # Ghi trạng thái chế độ giả lập
    if settings.demo_mode:  # Nếu vẫn bật DEMO_MODE kiểu cũ
        logger.warning("  Legacy DEMO_MODE is ignored; set MOCK_ADAPTERS=true only for labeled integration simulations.")  # cảnh báo rằng tùy chọn này không còn tác dụng
    if settings.deepfake_models:  # Nếu cấu hình nhiều mô hình deepfake
        logger.info("  Deepfake models: %s", [item.get("name", "unnamed") for item in settings.deepfake_models])  # ghi tên từng mô hình
    else:  # Trường hợp còn lại
        logger.info(f"  Active model: {settings.active_model}")  # ghi tên mô hình duy nhất đang dùng
    logger.info(f"  Weights dir : {settings.model_weights_dir}")  # Ghi thư mục trọng số

    from services.model_adapters.registry import (  # Nhập ở đây để chỉ nạp mô hình khi máy chủ bật
        get_configured_deepfake_detector_names, get_deepfake_adapter, get_phishing_adapter,  # Hàm lấy tên các mô hình và hai bộ chuyển đổi mô hình
    )
    for name, adapter in (("deepfake", get_deepfake_adapter()), ("phishing", get_phishing_adapter())):  # Lần lượt kiểm tra mô hình deepfake và phishing
        info = adapter.validate_model()  # Nạp và kiểm tra mô hình
        logger.info("  %s adapter: configured=%s loaded=%s version=%s", name, info.configured, info.loaded, info.version)  # Ghi kết quả: đã cấu hình chưa, nạp được chưa, phiên bản nào
        if not info.loaded:  # Nếu nạp không được
            logger.warning("  %s status: MODEL_NOT_CONFIGURED (%s)", name, info.error)  # cảnh báo kèm lý do, máy chủ vẫn chạy tiếp

    logger.info("=" * 55)  # In dòng kẻ ngang
    yield  # yield: máy chủ chạy tại đây, phần sau chỉ chạy khi tắt
    logger.info("[AI Web] Shutting down...")  # Báo máy chủ đang tắt


# ── FastAPI App ───────────────────────────────────────────────
app = FastAPI(  # Tạo ứng dụng FastAPI
    title="AI Web Analysis Backend",  # title: tên hiển thị trên trang tài liệu
    description=(  # description: mô tả API
        "Backend API cho tiện ích trình duyệt phân tích nội dung web.\n\n"  # Câu mô tả chung
        "Phát hiện **Deepfake** (hình ảnh/video bị làm giả) và **Phishing/Scam** (trang web lừa đảo)."  # Hai chức năng chính: Deepfake và Phishing
    ),
    version="1.0.0",  # version: phiên bản API
    lifespan=lifespan,  # lifespan: gắn hàm bật/tắt ở trên
    docs_url="/docs",  # docs_url: trang tài liệu Swagger để thử API
    redoc_url="/redoc",  # redoc_url: trang tài liệu dạng ReDoc
)

# ── CORS Middleware ───────────────────────────────────────────
# Chrome Extension cần được phép gọi từ chrome-extension://
app.add_middleware(  # Thêm lớp xử lý trung gian cho mọi yêu cầu
    CORSMiddleware,  # Loại: CORS
    allow_origins=settings.cors_origins,  # allow_origins: các nguồn được phép
    allow_credentials=True,  # allow_credentials: cho phép gửi cookie/thông tin đăng nhập
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],  # allow_methods: các phương thức HTTP được phép
    allow_headers=["*"],  # allow_headers: chấp nhận mọi header
)


# ── Request timing middleware ─────────────────────────────────
@app.middleware("http")  # Chạy hàm dưới cho mọi yêu cầu HTTP
async def add_process_time(request: Request, call_next):  # Đo thời gian xử lý của mỗi yêu cầu
    t0 = time.time()  # t0: thời điểm bắt đầu
    response = await call_next(request)  # Chuyển yêu cầu đi xử lý và chờ kết quả
    elapsed = round((time.time() - t0) * 1000, 1)  # Tính thời gian đã trôi qua, đổi ra mili giây
    response.headers["X-Process-Time-Ms"] = str(elapsed)  # Gắn thời gian vào header của phản hồi
    return response  # Trả phản hồi về cho bên gọi


# ── Global exception handler ──────────────────────────────────
@app.exception_handler(Exception)  # Bắt mọi lỗi chưa được xử lý ở nơi khác
async def global_exception_handler(request: Request, exc: Exception):  # Hàm xử lý lỗi chung
    logger.error(f"Unhandled exception: {exc}", exc_info=True)  # Ghi lỗi kèm vị trí gây lỗi vào log
    return JSONResponse(  # Trả lỗi dạng JSON
        status_code=500,  # Mã 500: lỗi phía máy chủ
        content={"success": False, "error": str(exc)},  # Nội dung: thất bại và lý do
    )


# ── Health check ──────────────────────────────────────────────
@app.get("/health", tags=["system"])  # Địa chỉ GET /health để kiểm tra máy chủ
async def health():  # Hàm xử lý /health
    """
    Kiểm tra trạng thái backend.
    Extension gọi endpoint này để hiển thị trạng thái kết nối.
    """
    from services.model_adapters.registry import (  # Nhập các hàm lấy thông tin mô hình
        get_configured_deepfake_detector_names, get_deepfake_adapter, get_phishing_adapter,  # Tên mô hình và hai bộ chuyển đổi
    )
    model_path = (  # Chọn đường dẫn file mô hình để báo cáo
        settings.dinov2_checkpoint_path  # DINOv2 thì lấy file checkpoint .keras
        if settings.active_model == "dinov2_frequency"  # khi mô hình đang dùng là dinov2_frequency
        else settings.onnx_model_path  # còn lại lấy file ONNX
    )
    deepfake_info = get_deepfake_adapter().get_model_info()  # Thông tin mô hình deepfake
    phishing_info = get_phishing_adapter().get_model_info()  # Thông tin mô hình phishing
    model_loaded = deepfake_info.loaded  # Mô hình deepfake đã nạp được chưa
    detector_names = get_configured_deepfake_detector_names()  # Danh sách tên mô hình deepfake có thể chọn
    default_detector = settings.deepfake_default_detector  # Mô hình mặc định trong cấu hình
    if default_detector not in detector_names:  # Nếu mô hình mặc định không nằm trong danh sách
        default_detector = settings.active_model if settings.active_model in detector_names else detector_names[0]  # dùng mô hình đang hoạt động, không có thì lấy cái đầu tiên

    return {  # Trả về thông tin trạng thái
        "status": "ok",  # status: máy chủ còn sống
        "version": "1.0.0",  # version: phiên bản API
        "demo_mode": settings.mock_adapters,  # demo_mode: có đang giả lập không
        "legacy_demo_mode_ignored": settings.demo_mode,  # Báo DEMO_MODE cũ có đang bật (và bị bỏ qua) không
        "mock_adapters": settings.mock_adapters,  # mock_adapters: có dùng mô hình giả không
        "model": {  # model: thông tin mô hình deepfake
            "active": "ensemble" if settings.deepfake_models else settings.active_model,  # active: "ensemble" nếu chạy nhiều mô hình, ngược lại là tên mô hình
            "configured_models": detector_names,  # configured_models: các mô hình có thể chọn
            "default_detector": default_detector,  # default_detector: mô hình mặc định
            "loaded": model_loaded,  # loaded: đã nạp được chưa
            "version": deepfake_info.version,  # version: phiên bản mô hình
            "weights_found": model_loaded,  # weights_found: có tìm thấy trọng số không
            "artifact_path": str(model_path) if model_path and not settings.deepfake_models else None,  # artifact_path: đường dẫn file mô hình (chỉ khi dùng một mô hình)
        },
        "modules": {  # modules: thông tin đầy đủ của từng phần
            "deepfake": deepfake_info.model_dump(),  # Đổi thông tin deepfake thành dict
            "phishing": phishing_info.model_dump(),  # Đổi thông tin phishing thành dict
        },
    }


@app.get("/", tags=["system"])  # Địa chỉ gốc GET /
async def root():  # Hàm xử lý trang gốc
    return {  # Trả về lời chào và các đường dẫn hữu ích
        "message": "AI Web Analysis Backend is running",  # message: báo máy chủ đang chạy
        "docs": "/docs",  # docs: đường dẫn trang tài liệu
        "health": "/health",  # health: đường dẫn kiểm tra trạng thái
    }


# ── Routers ───────────────────────────────────────────────────
from routers import deepfake, phishing, fusion  # Nhập ba nhóm API

app.include_router(deepfake.router)  # Gắn nhóm API deepfake vào ứng dụng
app.include_router(phishing.router)  # Gắn nhóm API phishing
app.include_router(fusion.router)  # Gắn nhóm API fusion (quét toàn bộ)


# ── Run trực tiếp ─────────────────────────────────────────────
if __name__ == "__main__":  # Chỉ chạy khi file được gọi trực tiếp
    import uvicorn  # uvicorn: máy chủ chạy ứng dụng FastAPI
    uvicorn.run(  # Khởi động máy chủ
        "main:app",  # "main:app": biến app trong file main.py
        host=settings.host,  # host: địa chỉ lắng nghe
        port=settings.port,  # port: cổng
        reload=True,  # reload: tự khởi động lại khi sửa code
        log_level="info",  # log_level: mức ghi log
    )
