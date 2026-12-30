"""Regression coverage for independent per-face Deepfake inference."""  # Mô tả file: test chấm điểm riêng từng khuôn mặt
from __future__ import annotations  # Cho phép viết gợi ý kiểu dữ liệu theo cú pháp mới

from pathlib import Path  # Path: xử lý đường dẫn file/thư mục
from types import SimpleNamespace  # SimpleNamespace: đối tượng đơn giản để giả lập cấu hình
import unittest  # unittest: khung kiểm thử có sẵn của Python
from unittest.mock import patch  # patch: thay tạm một đối tượng bằng bản giả khi test

import numpy as np  # numpy: tính toán trên mảng số

from schemas.model import ModelInfo, PipelineStatus, ScoreType  # Các khuôn kết quả
from services.model_adapters.deepfake import DeepfakeAdapter  # Lớp cần test


class SequencedOnnxSession:  # Phiên ONNX giả
    def __init__(self, scores):  # Nhận sẵn các điểm sẽ trả về
        self.scores = iter(scores)  # Lần lượt lấy từng điểm
        self.calls = 0  # Đếm số lần được gọi

    def get_providers(self):  # Giả hàm lấy thiết bị chạy
        return ["CPUExecutionProvider"]  # Trả về CPU

    def run(self, _outputs, _feeds):  # Giả hàm chạy mô hình
        self.calls += 1  # Tăng số lần gọi
        return [np.asarray([[next(self.scores)]], dtype=np.float32)]  # Trả về điểm kế tiếp


class MultiFacePredictionTests(unittest.TestCase):  # Nhóm test nhiều khuôn mặt
    def test_all_detected_faces_are_scored_and_highest_face_controls_image_label(self):  # Test: chấm mọi khuôn mặt, mặt điểm cao nhất quyết định nhãn
        settings = SimpleNamespace(  # Cấu hình giả
            mock_adapters=False,  # Không dùng chế độ giả lập
            deepfake_threshold=0.5,  # Ngưỡng 0.5
            active_model="xception_frequency_v2",  # Tên mô hình
            deepfake_model_version="test-multi-face",  # Tên phiên bản để test
            weights_path_for_model=lambda _name: Path("unused.h5"),  # Đường dẫn trọng số không dùng tới
        )
        adapter = DeepfakeAdapter()  # Tạo đối tượng cần test
        adapter.settings = settings  # Gắn cấu hình giả
        adapter._session = SequencedOnnxSession([0.18, 0.87])  # Gắn mô hình giả, trả 0.18 rồi 0.87
        adapter._onnx_input = "image"  # Tên đầu vào
        adapter._onnx_output = "score"  # Tên đầu ra
        adapter._load_gradcam_model = lambda: None  # Không vẽ Grad-CAM

        faces = [  # Hai khuôn mặt giả
            (np.zeros((380, 380, 3), dtype=np.uint8), (10, 20, 110, 120)),  # Mặt thứ nhất và tọa độ
            (np.ones((380, 380, 3), dtype=np.uint8), (130, 30, 230, 130)),  # Mặt thứ hai và tọa độ
        ]
        with patch.object(adapter, "get_model_info", return_value=ModelInfo(  # Thay tạm hàm lấy thông tin mô hình
            configured=True, loaded=True, version="test-multi-face"  # thành "đã nạp"
        )), patch("services.face_detector.detect_and_crop_faces", return_value=faces):  # và thay hàm tìm khuôn mặt
            result = adapter.predict(np.zeros((300, 300, 3), dtype=np.uint8))  # Chạy dự đoán với ảnh rỗng

        self.assertEqual(result.status, PipelineStatus.COMPLETED, result.model_dump())  # Phải hoàn thành
        self.assertEqual(result.score_type, ScoreType.MODEL_SCORE_UNCALIBRATED)  # Loại điểm là chưa hiệu chỉnh
        self.assertEqual(result.score, 87.0)  # Điểm phải là điểm cao nhất
        self.assertEqual(result.classification, "DEEPFAKE")  # Nhãn phải là DEEPFAKE
        self.assertEqual(adapter._session.calls, 2)  # Mô hình phải được gọi đúng 2 lần
        self.assertEqual(result.metadata["face_count"], 2)  # Phải ghi nhận 2 khuôn mặt
        self.assertEqual(result.metadata["face_bbox"], [130, 30, 230, 130])  # Khung trả về là của mặt có điểm cao nhất
        self.assertEqual([row["face_index"] for row in result.metadata["face_findings"]], [1, 2])  # Số thứ tự khuôn mặt phải là 1 và 2


if __name__ == "__main__":  # Chỉ chạy khi file được gọi trực tiếp
    unittest.main()  # Chạy toàn bộ test trong file
