"""RetinaFace detection and face crops matching the training preprocessing.

The browser performs a small YuNet candidate check first. RetinaFace remains
the server-side detector so the model receives crops produced with the same
30% expanded face box used during training. Frames without a detected face do
not fall back to a center crop and cannot be labelled authentic.
"""
from __future__ import annotations  # Cho phép viết gợi ý kiểu dữ liệu theo cú pháp mới

import os  # os: biến môi trường và thao tác hệ điều hành
from functools import lru_cache  # lru_cache: ghi nhớ kết quả hàm để khỏi tính lại

import cv2  # cv2: OpenCV, xử lý ảnh
import numpy as np  # numpy: tính toán trên mảng số


CROP_MARGIN = 0.30  # Nới khung mặt thêm 30% mỗi phía, giống lúc huấn luyện
DETECTOR_THRESHOLD = 0.85  # Chỉ nhận khuôn mặt có độ tin cậy từ 0.85
MAX_DETECT_SIDE = 640  # Thu nhỏ ảnh về tối đa 640 pixel để tìm mặt nhanh hơn
MAX_FACE_COUNT = 10  # Xử lý tối đa 10 khuôn mặt mỗi ảnh


@lru_cache(maxsize=1)  # Chỉ nạp thư viện một lần
def _retinaface_class():  # Nạp thư viện tìm khuôn mặt RetinaFace
    # Keep face detection on ONNX Runtime too. This avoids mixing RetinaFace's
    # TensorFlow/Keras 2 graph with the classifier's Keras 3 environment.
    os.environ["DEEPFACE_BACKEND_ENGINE"] = "onnx"  # Bắt thư viện chạy bằng ONNX thay vì TensorFlow
    from retinaface import RetinaFace  # Nhập thư viện sau khi đã đặt biến môi trường
    return RetinaFace  # Trả về lớp RetinaFace


def detect_and_crop_face(  # Tìm và cắt một khuôn mặt lớn nhất
    image: np.ndarray,  # image: ảnh dạng mảng số
    crop_size: int = 380,  # crop_size: kích thước ảnh mặt sau khi cắt
    margin: float = CROP_MARGIN,  # margin: tỉ lệ nới khung
    min_confidence: float = DETECTOR_THRESHOLD,  # min_confidence: độ tin cậy tối thiểu
) -> tuple[np.ndarray | None, bool, tuple[int, int, int, int] | None]:  # Trả về: ảnh mặt, có mặt hay không, tọa độ khung
    """Return the largest detected face for callers that need one crop."""  # Mô tả hàm: trả khuôn mặt lớn nhất cho nơi chỉ cần một mặt
    faces = detect_and_crop_faces(image, crop_size, margin, min_confidence)  # Tìm tất cả khuôn mặt
    if not faces:  # Không có mặt nào
        return None, False, None  # trả về không tìm thấy
    crop, bbox = faces[0]  # Lấy mặt đầu tiên (đã sắp xếp lớn nhất trước)
    return crop, True, bbox  # Trả về ảnh mặt và tọa độ


def detect_and_crop_faces(  # Tìm và cắt nhiều khuôn mặt
    image: np.ndarray,  # image: ảnh dạng mảng số
    crop_size: int = 380,  # crop_size: kích thước ảnh mặt sau khi cắt
    margin: float = CROP_MARGIN,  # margin: tỉ lệ nới khung
    min_confidence: float = DETECTOR_THRESHOLD,  # min_confidence: độ tin cậy tối thiểu
    max_faces: int = MAX_FACE_COUNT,  # max_faces: số mặt tối đa
) -> list[tuple[np.ndarray, tuple[int, int, int, int]]]:  # Trả về danh sách (ảnh mặt, tọa độ khung)
    """Return face crops and original-image boxes, largest first.

    ``image`` is RGB uint8. RetinaFace receives BGR as in the frame extraction
    path used by training. Bounding boxes are expanded by the same margin used
    for training crops so every detected face follows the model's preprocessing.
    """
    if image is None or image.ndim != 3 or image.shape[2] != 3:  # Ảnh rỗng hoặc không phải ảnh màu 3 kênh
        raise ValueError("Face detector expects an RGB image with three channels.")  # thì báo lỗi
    height, width = image.shape[:2]  # Lấy chiều cao và chiều rộng
    if height < 2 or width < 2:  # Ảnh quá nhỏ
        return []  # không có mặt để tìm
    if max_faces < 1:  # Số mặt tối đa không hợp lệ
        return []  # trả về danh sách rỗng

    scale = min(1.0, MAX_DETECT_SIDE / max(height, width))  # Tỉ lệ thu nhỏ, không bao giờ phóng to
    if scale < 1.0:  # Nếu cần thu nhỏ
        detect_image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),  # đổi kích thước ảnh theo tỉ lệ
                                  interpolation=cv2.INTER_AREA)  # INTER_AREA: cách nội suy phù hợp khi thu nhỏ
    else:  # Trường hợp còn lại
        detect_image = image  # dùng nguyên ảnh gốc
    detector_input = cv2.cvtColor(detect_image, cv2.COLOR_RGB2BGR)  # Đổi thứ tự màu RGB sang BGR như lúc chuẩn bị dữ liệu huấn luyện
    detections = _retinaface_class().detect_faces(  # Chạy RetinaFace để tìm mặt
        detector_input,  # Ảnh đầu vào
        threshold=float(min_confidence),  # Ngưỡng độ tin cậy
        allow_upscaling=False,  # Không cho thư viện tự phóng to ảnh
    )
    if not isinstance(detections, dict) or not detections:  # Không tìm thấy mặt nào
        return []  # trả về danh sách rỗng

    choices = []  # choices: các khuôn mặt hợp lệ
    for detection in detections.values():  # Duyệt từng khuôn mặt tìm được
        if not isinstance(detection, dict):  # Kết quả sai định dạng
            continue  # thì bỏ qua
        try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
            confidence = float(detection.get("score", 0.0))  # Độ tin cậy của khuôn mặt
            x1, y1, x2, y2 = map(float, detection["facial_area"])  # Tọa độ góc trên trái và góc dưới phải
        except (KeyError, TypeError, ValueError):  # Thiếu hoặc sai dữ liệu
            continue  # thì bỏ qua
        if confidence < min_confidence or x2 <= x1 or y2 <= y1:  # Tin cậy thấp hoặc khung không hợp lệ
            continue  # thì bỏ qua
        choices.append((confidence, (x1, y1, x2, y2)))  # Giữ lại khuôn mặt này
    if not choices:  # Không còn mặt nào hợp lệ
        return []  # trả về danh sách rỗng

    choices.sort(  # Sắp xếp các khuôn mặt
        key=lambda item: max(0, item[1][2] - item[1][0]) * max(0, item[1][3] - item[1][1]),  # theo diện tích = rộng x cao
        reverse=True,  # mặt lớn nhất đứng trước
    )
    faces: list[tuple[np.ndarray, tuple[int, int, int, int]]] = []  # faces: danh sách kết quả
    for _, (x1, y1, x2, y2) in choices[:max_faces]:  # Duyệt tối đa max_faces khuôn mặt
        if scale < 1.0:  # Nếu ảnh đã bị thu nhỏ khi tìm mặt
            x1, y1, x2, y2 = (value / scale for value in (x1, y1, x2, y2))  # quy tọa độ về ảnh gốc
        face_w, face_h = x2 - x1, y2 - y1  # Chiều rộng và chiều cao khuôn mặt
        left = max(0, int(round(x1 - face_w * margin)))  # Mép trái sau khi nới, không vượt ra ngoài ảnh
        top = max(0, int(round(y1 - face_h * margin)))  # Mép trên sau khi nới
        right = min(width, int(round(x2 + face_w * margin)))  # Mép phải sau khi nới
        bottom = min(height, int(round(y2 + face_h * margin)))  # Mép dưới sau khi nới
        if right <= left or bottom <= top:  # Khung bị rỗng
            continue  # thì bỏ qua
        crop = cv2.resize(image[top:bottom, left:right], (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)  # Cắt mặt từ ảnh gốc rồi đổi về kích thước chuẩn
        faces.append((crop, (left, top, right, bottom)))  # Lưu ảnh mặt và tọa độ
    return faces  # Trả về các khuôn mặt


def detect_faces_count(image: np.ndarray) -> int:  # Chỉ đếm số khuôn mặt
    """Count candidate faces for metadata; detector failures are surfaced."""  # Mô tả hàm: đếm mặt để làm thông tin kèm theo
    if image is None or image.ndim != 3 or image.shape[2] != 3:  # Ảnh không hợp lệ
        return 0  # coi như không có mặt
    h, w = image.shape[:2]  # Chiều cao và chiều rộng ảnh
    scale = min(1.0, MAX_DETECT_SIDE / max(h, w))  # Tỉ lệ thu nhỏ
    small = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),  # Thu nhỏ ảnh nếu cần
                       interpolation=cv2.INTER_AREA) if scale < 1.0 else image  # còn không thì dùng ảnh gốc
    detections = _retinaface_class().detect_faces(  # Chạy RetinaFace
        cv2.cvtColor(small, cv2.COLOR_RGB2BGR), threshold=DETECTOR_THRESHOLD, allow_upscaling=False,  # Đổi màu sang BGR, dùng ngưỡng mặc định, không phóng to
    )
    return len(detections) if isinstance(detections, dict) else 0  # Trả về số khuôn mặt tìm thấy
