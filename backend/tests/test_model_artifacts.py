"""Smoke tests for the actual ONNX and Phishing artifacts shipped with this workspace.

These checks establish that artifacts load and obey their runtime contracts. They
do not measure classification accuracy or validate the model decision threshold.
"""
from __future__ import annotations  # Cho phép viết gợi ý kiểu dữ liệu theo cú pháp mới

import math  # math: các hàm toán học
import sys  # sys: thao tác với trình thông dịch Python (đường dẫn import, module đã nạp)
import unittest  # unittest: khung kiểm thử có sẵn của Python
from pathlib import Path  # Path: xử lý đường dẫn file/thư mục

import numpy as np  # numpy: tính toán trên mảng số

from schemas.model import PipelineStatus, ScoreType  # Trạng thái và loại điểm
from services.model_adapters.phishing import PhishingAdapter  # Bộ chuyển đổi phishing


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]  # Thư mục gốc dự án


class DeepfakeOnnxArtifactTests(unittest.TestCase):  # Nhóm test file ONNX của deepfake
    def test_selected_onnx_loads_and_runs_expected_tensor_contract(self):  # Test: mô hình nạp được và đúng kích thước vào/ra
        import onnxruntime as ort  # onnxruntime: chạy mô hình ONNX

        model_path = REPOSITORY_ROOT / "moduleDeepfake" / "weights" / "xception_frequency_v2_selected.onnx"  # Đường dẫn file mô hình
        self.assertTrue(model_path.is_file(), f"Required local ONNX artifact is missing: {model_path}")  # File phải tồn tại

        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])  # Mở mô hình bằng CPU
        self.assertEqual(session.get_providers()[0], "CPUExecutionProvider")  # Phải đang chạy bằng CPU
        model_input = session.get_inputs()[0]  # Thông tin đầu vào
        self.assertEqual(model_input.shape, [1, 380, 380, 3])  # Đầu vào phải là 1 ảnh 380x380, 3 kênh màu
        model_output = session.get_outputs()[0]  # Thông tin đầu ra
        output = session.run(  # Chạy thử mô hình
            [model_output.name],  # lấy đầu ra
            {model_input.name: np.zeros((1, 380, 380, 3), dtype=np.float32)},  # với ảnh toàn số 0
        )[0]  # Lấy kết quả đầu tiên

        self.assertEqual(output.shape, (1, 1))  # Đầu ra phải là một con số
        self.assertTrue(np.isfinite(output).all())  # Phải là số hợp lệ
        self.assertTrue(np.all((output >= 0.0) & (output <= 1.0)))  # Phải nằm trong khoảng 0-1


class PhishingBundleArtifactTests(unittest.TestCase):  # Nhóm test gói mô hình phishing thật
    def test_packaged_bundle_loads_and_returns_calibrated_scores_on_both_routes(self):  # Test: cả hai đường (có HTML và chỉ URL) đều cho điểm đã hiệu chỉnh
        adapter = PhishingAdapter()  # Tạo bộ chuyển đổi
        info = adapter.load_model()  # Nạp mô hình
        self.assertTrue(info.loaded, info.error)  # Phải nạp được

        html_page = """<!doctype html><html><head><title>Example Domain</title></head>
        <body><h1>Example Domain</h1><p>This domain is for illustrative examples.</p></body></html>"""  # Hết đoạn HTML mẫu
        predictions = [  # Dự đoán hai lần
            adapter.predict({"_runtime_context": {"url": "https://example.org/", "html": html_page}}),  # lần 1: có HTML
            adapter.predict({"_runtime_context": {"url": "https://example.org/", "html": None}}),  # lần 2: chỉ có URL
        ]
        self.assertEqual([item.status for item in predictions], [PipelineStatus.COMPLETED] * 2)  # Cả hai phải hoàn thành
        self.assertEqual([item.score_type for item in predictions], [ScoreType.CALIBRATED_PROBABILITY] * 2)  # Cả hai phải là xác suất đã hiệu chỉnh
        self.assertEqual(predictions[0].metadata["route"], "tfidf_full_vn_6x")  # Có HTML thì dùng mô hình chính
        self.assertEqual(predictions[1].metadata["route"], "url_fallback")  # Không có HTML thì dùng mô hình dự phòng
        for prediction in predictions:  # Kiểm tra từng kết quả
            self.assertIsNotNone(prediction.score)  # Phải có điểm
            self.assertTrue(math.isfinite(prediction.score))  # Điểm phải là số hợp lệ
            self.assertGreaterEqual(prediction.score, 0.0)  # Không nhỏ hơn 0
            self.assertLessEqual(prediction.score, 100.0)  # Không lớn hơn 100


class Dinov2CheckpointArtifactTests(unittest.TestCase):  # Nhóm test mô hình DINOv2 thật
    def test_selected_dinov2_checkpoint_loads_infers_and_generates_gradcam(self):  # Test: nạp, dự đoán và vẽ Grad-CAM
        import os  # os: biến môi trường
        import tempfile  # tempfile: tạo file/thư mục tạm

        os.environ.setdefault("KERAS_HOME", str(Path(tempfile.gettempdir()) / "keras_test_home"))  # Đặt thư mục Keras vào chỗ tạm để không ảnh hưởng máy
        if str(REPOSITORY_ROOT) not in sys.path:  # Python chưa biết thư mục gốc dự án
            sys.path.insert(0, str(REPOSITORY_ROOT))  # thì thêm vào
        from services.model_adapters.dinov2 import Dinov2Adapter  # Lớp cần test

        adapter = Dinov2Adapter()  # Tạo bộ chuyển đổi
        info = adapter.load_model()  # Nạp mô hình
        self.assertTrue(info.loaded, info.error)  # Phải nạp được
        self.assertEqual(info.model_details[0].get("gradcam"), "DCT-8 feature map 12x12")  # Grad-CAM phải lấy từ bản đồ DCT-8 12x12

        sample = np.full((1, 380, 380, 3), 128.0, dtype=np.float32)  # Ảnh mẫu toàn màu xám
        output = adapter._keras_model(sample, training=False)  # Chạy mô hình
        probability = adapter._probability(output)  # Lấy xác suất
        self.assertTrue(math.isfinite(probability))  # Phải là số hợp lệ
        self.assertGreaterEqual(probability, 0.0)  # Không nhỏ hơn 0
        self.assertLessEqual(probability, 1.0)  # Không lớn hơn 1

        overlay = adapter._gradcam(adapter._keras_model, sample)  # Vẽ Grad-CAM
        self.assertIsNotNone(overlay)  # Phải vẽ được
        self.assertTrue(overlay.startswith("data:image/"))  # Phải là ảnh dạng data URL


if __name__ == "__main__":  # Chỉ chạy khi file được gọi trực tiếp
    unittest.main()  # Chạy toàn bộ test trong file
