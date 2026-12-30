"""DINOv2 adapter contract tests that do not require loading the large checkpoint."""  # Mô tả file: test bộ chuyển đổi DINOv2 mà không cần nạp mô hình thật
from __future__ import annotations  # Cho phép viết gợi ý kiểu dữ liệu theo cú pháp mới

from pathlib import Path  # Path: xử lý đường dẫn file/thư mục
from types import ModuleType, SimpleNamespace  # ModuleType: tạo module giả; SimpleNamespace: tạo cấu hình giả
import unittest  # unittest: khung kiểm thử có sẵn của Python
from unittest.mock import patch  # patch: thay tạm một đối tượng bằng bản giả khi test

import numpy as np  # numpy: tính toán trên mảng số

from schemas.model import ModelInfo, PipelineStatus, ScoreType  # Các khuôn kết quả
from services.model_adapters.dinov2 import Dinov2Adapter  # Lớp cần test


class FakeDinoModel:  # Mô hình DINO giả
    def __init__(self, scores):  # Nhận sẵn các điểm sẽ trả về
        self.scores = iter(scores)  # Lần lượt lấy từng điểm
        self.calls = 0  # Đếm số lần được gọi

    def __call__(self, batch, training=False):  # Cho phép gọi đối tượng như một hàm
        self.calls += 1  # Tăng số lần gọi
        return {"fused": np.asarray([[next(self.scores)]], dtype=np.float32)}  # Trả về điểm kế tiếp theo đúng khuôn đầu ra


class DINOv2AdapterTests(unittest.TestCase):  # Nhóm test cho Dinov2Adapter
    def test_missing_checkpoint_is_reported_as_not_configured(self):  # Test: thiếu file mô hình thì báo chưa cấu hình
        adapter = Dinov2Adapter()  # Tạo đối tượng cần test
        adapter.settings = SimpleNamespace(  # Gắn cấu hình giả
            mock_adapters=False,  # Không dùng chế độ giả lập
            deepfake_model_version="dino-fixture",  # Tên phiên bản để test
            dinov2_checkpoint_path=Path("missing_dinov2_fixture.keras"),  # Đường dẫn không tồn tại
        )
        result = adapter.load_model()  # Thử nạp mô hình
        self.assertFalse(result.loaded)  # Phải báo chưa nạp
        self.assertFalse(result.configured)  # Phải báo chưa cấu hình
        self.assertIn("checkpoint is missing", result.error)  # Lỗi phải nói rõ thiếu checkpoint

    def test_dino_model_scores_each_face_and_uses_highest_score(self):  # Test: chấm từng khuôn mặt và lấy điểm cao nhất
        adapter = Dinov2Adapter()  # Tạo đối tượng cần test
        adapter.settings = SimpleNamespace(  # Gắn cấu hình giả
            mock_adapters=False,  # Không dùng chế độ giả lập
            deepfake_threshold=0.5,  # Ngưỡng 0.5
            deepfake_model_version="dino-fixture",  # Tên phiên bản để test
            dinov2_checkpoint_path=Path("unused.keras"),  # Đường dẫn không dùng tới
        )
        adapter._keras_model = FakeDinoModel([0.18, 0.87])  # Mô hình giả trả về 0.18 rồi 0.87
        adapter._dinov2_gradcam_model = None  # Không vẽ Grad-CAM
        faces = [  # Hai khuôn mặt giả
            (np.zeros((380, 380, 3), dtype=np.uint8), (10, 20, 110, 120)),  # Mặt thứ nhất (ảnh đen) và tọa độ
            (np.ones((380, 380, 3), dtype=np.uint8), (130, 30, 230, 130)),  # Mặt thứ hai và tọa độ
        ]
        fake_detector = ModuleType("services.face_detector")  # Module tìm khuôn mặt giả
        fake_detector.detect_and_crop_faces = lambda *_args, **_kwargs: faces  # luôn trả về hai khuôn mặt trên
        with patch.object(adapter, "get_model_info", return_value=ModelInfo(  # Thay tạm hàm lấy thông tin mô hình
            configured=True, loaded=True, version="dino-fixture"  # thành "đã nạp"
        )), patch.dict("sys.modules", {"services.face_detector": fake_detector}):  # và thay module tìm khuôn mặt
            result = adapter.predict(np.zeros((300, 300, 3), dtype=np.uint8))  # Chạy dự đoán với ảnh rỗng

        self.assertEqual(result.status, PipelineStatus.COMPLETED, result.model_dump())  # Phải hoàn thành
        self.assertEqual(result.score_type, ScoreType.MODEL_SCORE_UNCALIBRATED)  # Loại điểm là chưa hiệu chỉnh
        self.assertEqual(result.score, 87.0)  # Điểm phải là điểm cao nhất
        self.assertEqual(result.classification, "DEEPFAKE")  # Nhãn phải là DEEPFAKE
        self.assertEqual(adapter._keras_model.calls, 2)  # Mô hình phải được gọi đúng 2 lần
        self.assertEqual(result.metadata["face_count"], 2)  # Phải ghi nhận 2 khuôn mặt
        self.assertEqual(result.metadata["face_bbox"], [130, 30, 230, 130])  # Khung trả về là của mặt có điểm cao nhất
        self.assertFalse(result.metadata["grad_cam_available"])  # Không có Grad-CAM


if __name__ == "__main__":  # Chỉ chạy khi file được gọi trực tiếp
    unittest.main()  # Chạy toàn bộ test trong file
