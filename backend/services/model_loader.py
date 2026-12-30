"""
Model loader
Tải Keras model đã train từ notebook (Xception / ResNet50 / EfficientNet-B4)
"""
import logging  # logging: ghi log
from pathlib import Path  # Path: xử lý đường dẫn file/thư mục
from typing import Optional  # Optional: gợi ý kiểu "có thể là None"
import numpy as np  # numpy: tính toán trên mảng số

logger = logging.getLogger(__name__)  # Bộ ghi log của file này

# Global model cache — chỉ load 1 lần
_model = None  # _model: mô hình đang giữ trong bộ nhớ
_model_tag: str = ""  # _model_tag: tên mô hình đang giữ
_model_version: str = "unknown"  # _model_version: phiên bản mô hình đang giữ


def _build_baseline_model(tag: str):  # Dựng kiến trúc mô hình theo tên
    """
    Dựng lại kiến trúc baseline model giống hệt notebook.
    Phải khớp với hàm build_legacy_baseline() trong notebook.
    """
    import keras  # keras: thư viện mạng nơ-ron, nhập tại đây vì nạp chậm
    from config import get_settings  # Hàm lấy cấu hình
    settings = get_settings()  # Đọc cấu hình

    size = settings.backbone_sizes.get(tag, 299)  # Kích thước ảnh đầu vào, mặc định 299

    inputs = keras.Input((size, size, 3), name="rgb_0_255")  # Đầu vào: ảnh màu RGB, giá trị 0-255

    # Augmentation (chỉ dùng khi training, inference mode=False)
    augmentation = keras.Sequential([  # Tăng cường dữ liệu: biến đổi ảnh để mô hình học tốt hơn
        keras.layers.RandomFlip("horizontal"),  # Lật ngang ngẫu nhiên
        keras.layers.RandomRotation(0.025),  # Xoay nhẹ ngẫu nhiên
        keras.layers.RandomZoom(0.06),  # Phóng to/thu nhỏ nhẹ ngẫu nhiên
    ], name="train_augmentation")  # Đặt tên cho khối tăng cường

    features = augmentation(inputs)  # Cho ảnh đi qua khối tăng cường

    if tag == "xception":  # Nếu là Xception
        import keras.applications.xception as preproc_module  # dùng hàm chuẩn hóa ảnh của Xception
        application = keras.applications.Xception  # và kiến trúc Xception
    elif tag == "resnet50":  # Nếu là ResNet50
        import keras.applications.resnet50 as preproc_module  # dùng hàm chuẩn hóa ảnh của ResNet50
        application = keras.applications.ResNet50  # và kiến trúc ResNet50
    elif tag == "efficientnet_b4":  # Nếu là EfficientNet-B4
        import keras.applications.efficientnet as preproc_module  # dùng hàm chuẩn hóa ảnh của EfficientNet
        application = keras.applications.EfficientNetB4  # và kiến trúc EfficientNet-B4
    elif tag == "mobilenetv3_large":  # Nếu là MobileNetV3 Large
        import keras.applications.mobilenet_v3 as preproc_module  # dùng hàm chuẩn hóa ảnh của MobileNetV3
        application = keras.applications.MobileNetV3Large  # và kiến trúc MobileNetV3 Large
    else:  # Trường hợp còn lại
        raise ValueError(f"Unknown model tag: {tag}")  # báo lỗi tên mô hình không hỗ trợ

    features = preproc_module.preprocess_input(features)  # Chuẩn hóa giá trị ảnh theo đúng kiến trúc
    backbone = application(include_top=False, weights=None, input_shape=(size, size, 3))  # Tạo phần thân mạng, bỏ lớp phân loại gốc, chưa nạp trọng số
    backbone.trainable = False  # Đóng băng phần thân, không huấn luyện lại

    features = backbone(features, training=False)  # Trích đặc trưng từ ảnh
    features = keras.layers.GlobalAveragePooling2D()(features)  # Lấy trung bình mỗi bản đồ đặc trưng thành một số
    features = keras.layers.Dropout(0.35)(features)  # Dropout 35%: tắt ngẫu nhiên khi huấn luyện để chống học vẹt
    outputs = keras.layers.Dense(1, activation="sigmoid", dtype="float32")(features)  # Lớp cuối: 1 số từ 0 đến 1, càng gần 1 càng nghi giả

    model = keras.Model(inputs, outputs, name=tag)  # Ghép đầu vào và đầu ra thành mô hình
    return model  # Trả về mô hình


def load_model(weights_path: Path, tag: str):  # Nạp mô hình từ file trọng số
    """
    Load model từ file weights (.weights.h5).
    Trả về keras Model hoặc None nếu thất bại.
    """
    global _model, _model_tag, _model_version  # Cho phép sửa các biến toàn cục

    if _model is not None and _model_tag == tag:  # Nếu mô hình này đã nạp rồi
        logger.info(f"[ModelLoader] Cache hit: {tag}")  # ghi log là dùng lại
        return _model  # trả về mô hình có sẵn

    try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
        logger.info(f"[ModelLoader] Loading {tag} from {weights_path}...")  # Ghi log bắt đầu nạp
        model = _build_baseline_model(tag)  # Dựng kiến trúc trước
        model.load_weights(str(weights_path))  # rồi đổ trọng số đã huấn luyện vào
        _model = model  # Giữ mô hình trong bộ nhớ
        _model_tag = tag  # Ghi nhớ tên mô hình
        _model_version = f"{tag}-FF++C23-v1"  # Ghi nhớ phiên bản (huấn luyện trên FF++ mức nén C23)
        logger.info(f"[ModelLoader] ✓ Model loaded: {_model_version}")  # Ghi log nạp thành công
        return model  # Trả về mô hình
    except Exception as e:  # Bắt mọi lỗi khi nạp
        logger.error(f"[ModelLoader] ✗ Failed to load model: {e}")  # Ghi log lỗi
        return None  # Trả về None để nơi gọi tự xử lý


def get_loaded_model():  # Lấy mô hình đang giữ trong bộ nhớ
    """Trả về model đang được cache (None nếu chưa load)."""  # Mô tả hàm: trả về None nếu chưa nạp
    return _model  # Trả về mô hình


def get_model_version() -> str:  # Lấy phiên bản mô hình
    return _model_version or "unknown"  # Trả về phiên bản, không có thì "unknown"


def predict_batch(model, images: list[np.ndarray]) -> list[float]:  # Dự đoán cho nhiều ảnh cùng lúc
    """
    Chạy inference trên batch ảnh.
    images: list of np.ndarray shape (H, W, 3), giá trị pixel 0-255 uint8.
    Trả về list float score trong [0, 1].
    """
    import numpy as np  # numpy: tính toán trên mảng số

    if not images:  # Không có ảnh nào
        return []  # trả về danh sách rỗng

    from config import get_settings  # Hàm lấy cấu hình
    settings = get_settings()  # Đọc cấu hình
    size = settings.model_input_size  # Kích thước ảnh mà mô hình cần

    # Resize về đúng kích thước model
    import cv2  # cv2: OpenCV, xử lý ảnh
    batch = []  # batch: danh sách ảnh đã xử lý
    for img in images:  # Duyệt từng ảnh
        resized = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)  # Đổi ảnh về đúng kích thước
        batch.append(resized.astype(np.float32))  # Đổi sang số thực 32 bit rồi thêm vào danh sách

    batch_array = np.stack(batch, axis=0)  # (N, H, W, 3)

    preds = model.predict(batch_array, verbose=0)  # (N, 1)
    return [float(p[0]) for p in preds]  # Đổi kết quả thành danh sách số thực
