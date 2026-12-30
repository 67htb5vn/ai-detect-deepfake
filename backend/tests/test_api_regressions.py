"""API-level regression tests using lightweight adapters and local image data."""  # Mô tả file: test các API bằng mô hình giả và ảnh giả
from __future__ import annotations  # Cho phép viết gợi ý kiểu dữ liệu theo cú pháp mới

import unittest  # unittest: khung kiểm thử có sẵn của Python
from unittest.mock import AsyncMock, patch  # AsyncMock: giả hàm bất đồng bộ; patch: thay tạm đối tượng

import numpy as np  # numpy: tính toán trên mảng số
from fastapi import FastAPI  # FastAPI: tạo ứng dụng web để test
from fastapi.testclient import TestClient  # TestClient: gọi API ngay trong bộ nhớ, không cần mở cổng

from routers.deepfake import router as deepfake_router  # Nhóm API deepfake
from routers.fusion import router as fusion_router  # Nhóm API fusion
from routers.phishing import router as phishing_router  # Nhóm API phishing
from schemas.model import ModelInfo, NormalizedPrediction, PipelineStatus, ScoreType  # Các khuôn kết quả


class StaticAdapter:  # Mô hình giả luôn trả về một kết quả
    def __init__(self, prediction: NormalizedPrediction):  # Nhận sẵn kết quả
        self.prediction = prediction  # Lưu lại

    def predict(self, _input):  # Hàm dự đoán giả
        return self.prediction  # Trả về kết quả đã lưu


def make_api_client() -> TestClient:  # Tạo ứng dụng để test
    app = FastAPI()  # Ứng dụng rỗng
    app.include_router(deepfake_router)  # Gắn API deepfake
    app.include_router(phishing_router)  # Gắn API phishing
    app.include_router(fusion_router)  # Gắn API fusion
    return TestClient(app)  # Trả về công cụ gọi API


class DeepfakeApiRegressionTests(unittest.TestCase):  # Nhóm test API deepfake
    def setUp(self):  # Chạy trước mỗi test
        self.client = make_api_client()  # Tạo công cụ gọi API

    def test_completed_prediction_is_returned_with_uncalibrated_score_type(self):  # Test: kết quả tốt được trả về đầy đủ
        prediction = NormalizedPrediction(  # Kết quả giả
            status=PipelineStatus.COMPLETED,  # Trạng thái hoàn thành
            classification="DEEPFAKE",  # Nhãn DEEPFAKE
            score=93.5,  # Điểm 93.5
            score_type=ScoreType.MODEL_SCORE_UNCALIBRATED,  # Loại điểm chưa hiệu chỉnh
            processing_time_ms=4.2,  # Thời gian xử lý
            metadata={  # Thông tin kèm theo
                "model_version": "test-xception-onnx",  # Phiên bản
                "face_detected": True,  # Có khuôn mặt
                "face_bbox": [10, 12, 40, 42],  # Khung khuôn mặt
                "face_count": 2,  # Hai khuôn mặt
                "face_findings": [  # Kết quả từng khuôn mặt
                    {"face_index": 1, "face_bbox": [10, 12, 40, 42], "deepfake_score": 22.0,  # Mặt 1: điểm thấp
                     "classification": "AUTHENTIC"},  # nhãn thật
                    {"face_index": 2, "face_bbox": [50, 20, 90, 60], "deepfake_score": 93.5,  # Mặt 2: điểm cao
                     "classification": "DEEPFAKE"},  # nhãn giả
                ],
            },
        )
        with patch("services.deepfake_service.download_image", new=AsyncMock(  # Thay hàm tải ảnh
            return_value=np.zeros((48, 48, 3), dtype=np.uint8)  # bằng ảnh rỗng, không cần mạng
        )), patch("services.deepfake_service.get_deepfake_adapter", return_value=StaticAdapter(prediction)):  # và thay mô hình bằng bản giả
            response = self.client.post("/api/v1/deepfake/analyze", json={  # Gọi API
                "url": "https://page.example.test/",  # URL trang
                "media": [{"id": "photo-1", "src": "https://cdn.example.test/face.jpg", "type": "image"}],  # Một ảnh
            })

        self.assertEqual(response.status_code, 200)  # Phải trả mã 200
        body = response.json()  # Đọc JSON
        self.assertEqual(body["status"], "COMPLETED")  # Trạng thái phải là hoàn thành
        self.assertEqual(body["classification"], "DEEPFAKE")  # Nhãn phải là DEEPFAKE
        self.assertEqual(body["overall_score"], 93.5)  # Điểm phải đúng
        self.assertEqual(body["score_type"], "MODEL_SCORE_UNCALIBRATED")  # Loại điểm phải đúng
        self.assertTrue(body["items"][0]["face_detected"])  # Phải báo có khuôn mặt
        self.assertEqual(body["items"][0]["face_count"], 2)  # Phải có 2 khuôn mặt
        self.assertEqual(len(body["items"][0]["face_findings"]), 2)  # Phải có kết quả của 2 khuôn mặt
        self.assertEqual(body["items"][0]["face_findings"][1]["deepfake_score"], 93.5)  # Điểm mặt thứ hai phải đúng

    def test_no_face_result_does_not_turn_into_authentic_prediction(self):  # Test: không có mặt thì không được kết luận là ảnh thật
        prediction = NormalizedPrediction(  # Kết quả giả
            status=PipelineStatus.NO_DATA,  # Trạng thái không có dữ liệu
            metadata={"model_version": "test-xception-onnx", "face_detected": False,  # Không có khuôn mặt
                      "no_data_reason": "No face found."},  # Lý do
        )
        with patch("services.deepfake_service.download_image", new=AsyncMock(  # Thay hàm tải ảnh
            return_value=np.zeros((48, 48, 3), dtype=np.uint8)  # bằng ảnh rỗng
        )), patch("services.deepfake_service.get_deepfake_adapter", return_value=StaticAdapter(prediction)):  # và thay mô hình bằng bản giả
            response = self.client.post("/api/v1/deepfake/analyze", json={  # Gọi API
                "url": "https://page.example.test/",  # URL trang
                "media": [{"id": "photo-1", "src": "https://cdn.example.test/no-face.jpg", "type": "image"}],  # Một ảnh không có mặt
            })

        self.assertEqual(response.status_code, 200)  # Phải trả mã 200
        body = response.json()  # Đọc JSON
        self.assertEqual(body["status"], "NO_DATA")  # Trạng thái phải là không có dữ liệu
        self.assertIsNone(body["overall_score"])  # Không được có điểm
        self.assertIsNone(body["classification"])  # Không được có nhãn
        self.assertFalse(body["items"][0]["face_detected"])  # Phải báo không có mặt

    def test_image_endpoint_rejects_video_payload(self):  # Test: API ảnh phải từ chối video
        response = self.client.post("/api/v1/deepfake/analyze", json={  # Gọi API
            "url": "https://page.example.test/",  # URL trang
            "media": [{"id": "video-1", "src": "https://cdn.example.test/clip.mp4", "type": "video"}],  # Gửi một video
        })
        self.assertEqual(response.status_code, 422)  # Phải trả lỗi 422

    def test_request_cannot_exceed_ten_media_items(self):  # Test: không quá 10 ảnh
        response = self.client.post("/api/v1/deepfake/analyze", json={  # Gọi API
            "url": "https://page.example.test/",  # URL trang
            "media": [{"id": f"photo-{i}", "src": f"https://cdn.example.test/{i}.jpg", "type": "image"}  # Tạo nhiều ảnh
                      for i in range(11)],  # 11 ảnh, vượt giới hạn
        })
        self.assertEqual(response.status_code, 422)  # Phải trả lỗi 422


class PhishingApiRegressionTests(unittest.TestCase):  # Nhóm test API phishing
    def setUp(self):  # Chạy trước mỗi test
        self.client = make_api_client()  # Tạo công cụ gọi API

    def test_model_prediction_keeps_calibration_type_and_removes_url_secret(self):  # Test: giữ loại điểm và không lộ bí mật trong URL
        adapter = StaticAdapter(NormalizedPrediction(  # Mô hình giả
            status=PipelineStatus.COMPLETED,  # Trạng thái hoàn thành
            classification="PHISHING",  # Nhãn PHISHING
            score=84.0,  # Điểm 84
            score_type=ScoreType.CALIBRATED_PROBABILITY,  # Loại điểm: xác suất đã hiệu chỉnh
            metadata={"model_version": "test-phishing", "threshold": 0.72,  # Phiên bản và ngưỡng
                      "route": "url_fallback", "probability_scope": "source_cohort"},  # Đường dự phòng và phạm vi xác suất
            explanation=[{"id": "test-signal", "name": "URL pattern",  # Phần giải thích
                          "evidence": ["Test adapter evidence."], "contribution": 0.4}],  # bằng chứng và mức đóng góp
        ))
        with patch("services.pipelines.phishing.get_phishing_adapter", return_value=adapter):  # Thay mô hình bằng bản giả
            response = self.client.post("/api/v1/phishing/analyze", json={  # Gọi API
                "url": "https://login.example.test/path?token=DO_NOT_ECHO",  # URL có chứa token bí mật
                "content": "Please verify your account.",  # Nội dung trang
            })

        self.assertEqual(response.status_code, 200)  # Phải trả mã 200
        body = response.json()  # Đọc JSON
        self.assertEqual(body["status"], "COMPLETED")  # Trạng thái phải là hoàn thành
        self.assertEqual(body["classification"], "PHISHING")  # Nhãn phải là PHISHING
        self.assertEqual(body["overall_score"], 84.0)  # Điểm phải đúng
        self.assertEqual(body["score_type"], "CALIBRATED_PROBABILITY")  # Loại điểm phải đúng
        self.assertEqual(body["url_analysis"]["scanned_url"], "https://login.example.test/")  # URL trả về chỉ còn phần gốc
        self.assertNotIn("DO_NOT_ECHO", response.text)  # Token không được xuất hiện trong phản hồi

    def test_invalid_scheme_is_rejected_before_model_inference(self):  # Test: từ chối URL không phải http/https
        with patch("services.pipelines.phishing.get_phishing_adapter") as get_adapter:  # Theo dõi hàm lấy mô hình
            response = self.client.post("/api/v1/phishing/analyze", json={"url": "javascript:alert(1)"})  # Gửi URL dạng javascript:
        self.assertEqual(response.status_code, 422)  # Phải trả lỗi 422
        get_adapter.assert_not_called()  # Mô hình không được gọi tới


class HealthEndpointRegressionTests(unittest.TestCase):  # Nhóm test API /health
    def test_health_returns_per_module_readiness(self):  # Test: trả về tình trạng từng phần
        from main import health  # Hàm cần test

        app = FastAPI()  # Ứng dụng rỗng
        app.add_api_route("/health", health, methods=["GET"])  # Gắn địa chỉ /health
        ready = StaticAdapter(NormalizedPrediction(status=PipelineStatus.COMPLETED))  # Mô hình giả
        ready.get_model_info = lambda: ModelInfo(configured=True, loaded=True, version="test-model")  # luôn báo đã sẵn sàng
        with patch("services.model_adapters.registry.get_deepfake_adapter", return_value=ready), \
             patch("services.model_adapters.registry.get_phishing_adapter", return_value=ready):  # và thay mô hình phishing bằng bản giả
            response = TestClient(app).get("/health")  # Gọi /health

        self.assertEqual(response.status_code, 200)  # Phải trả mã 200
        body = response.json()  # Đọc JSON
        self.assertEqual(body["status"], "ok")  # Trạng thái phải là ok
        self.assertTrue(body["modules"]["deepfake"]["loaded"])  # Phần deepfake phải sẵn sàng
        self.assertTrue(body["modules"]["phishing"]["loaded"])  # Phần phishing phải sẵn sàng


def _make_png_data_url() -> str:  # Tạo ảnh PNG nhỏ dạng data URL
    import base64  # base64: mã hóa dữ liệu nhị phân thành chữ
    import io  # io: luồng dữ liệu trong bộ nhớ
    from PIL import Image  # PIL: tạo ảnh

    buf = io.BytesIO()  # Vùng nhớ tạm
    Image.new("RGB", (32, 32), color=(128, 128, 128)).save(buf, format="PNG")  # Tạo ảnh xám 32x32 và lưu dạng PNG
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")  # Mã hóa base64 và ghép phần đầu


class VideoAndSessionApiRegressionTests(unittest.TestCase):  # Nhóm test video và phiên quét
    def setUp(self):  # Chạy trước mỗi test
        self.client = make_api_client()  # Tạo công cụ gọi API

    def test_video_session_lifecycle_and_validation_bounds(self):  # Test: vòng đời phiên và các giới hạn
        created = self.client.post("/api/v1/deepfake/session", json={"mode": "video"})  # Mở phiên video
        self.assertEqual(created.status_code, 200)  # Phải trả mã 200
        session_id = created.json()["session_id"]  # Lấy mã phiên
        self.assertGreaterEqual(len(session_id), 16)  # Mã phiên phải đủ dài
        try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
            sample_url = _make_png_data_url()  # Ảnh mẫu
            # Fewer than 3 frames must be rejected (422)
            too_few = self.client.post("/api/v1/deepfake/video/analyze", json={  # Gửi chỉ 2 khung hình
                "url": "https://video.example.test/",  # URL trang
                "id": "vid-1",  # Mã video
                "src": "https://video.example.test/clip.mp4",  # Địa chỉ video
                "session_id": session_id,  # Mã phiên
                "duration_seconds": 30.0,  # Video dài 30 giây
                "segment_start_seconds": 0.0,  # Bắt đầu từ giây 0
                "segment_end_seconds": 30.0,  # đến giây 30
                "frames": [  # Các khung hình
                    {"timestamp_seconds": 1.0, "data_url": sample_url},  # Khung 1
                    {"timestamp_seconds": 2.0, "data_url": sample_url},  # Khung 2
                ],
            })
            self.assertEqual(too_few.status_code, 422)  # Phải trả lỗi 422 vì cần ít nhất 3 khung

            # Segment > 120s must be rejected (422)
            too_long = self.client.post("/api/v1/deepfake/video/analyze", json={  # Gửi đoạn video quá dài
                "url": "https://video.example.test/",  # URL trang
                "id": "vid-1",  # Mã video
                "src": "https://video.example.test/clip.mp4",  # Địa chỉ video
                "session_id": session_id,  # Mã phiên
                "duration_seconds": 300.0,  # Video dài 300 giây
                "segment_start_seconds": 0.0,  # Bắt đầu từ giây 0
                "segment_end_seconds": 150.0,  # đến giây 150, vượt mức 120 giây
                "frames": [  # Các khung hình
                    {"timestamp_seconds": 1.0, "data_url": sample_url},  # Khung 1
                    {"timestamp_seconds": 2.0, "data_url": sample_url},  # Khung 2
                    {"timestamp_seconds": 3.0, "data_url": sample_url},  # Khung 3
                ],
            })
            self.assertEqual(too_long.status_code, 422)  # Phải trả lỗi 422
        finally:  # Luôn chạy dù có lỗi hay không
            deleted = self.client.delete(f"/api/v1/deepfake/session/{session_id}")  # Đóng phiên để không ảnh hưởng test khác
            self.assertEqual(deleted.status_code, 200)  # Phải đóng được

    def test_video_endpoint_returns_frame_findings_and_gradcam(self):  # Test: trả về kết quả từng khung hình và Grad-CAM
        created = self.client.post("/api/v1/deepfake/session", json={"mode": "video"})  # Mở phiên video
        session_id = created.json()["session_id"]  # Lấy mã phiên
        sample_url = _make_png_data_url()  # Ảnh mẫu
        prediction = NormalizedPrediction(  # Kết quả giả
            status=PipelineStatus.COMPLETED,  # Trạng thái hoàn thành
            classification="DEEPFAKE",  # Nhãn DEEPFAKE
            score=84.0,  # Điểm 84
            score_type=ScoreType.MODEL_SCORE_UNCALIBRATED,  # Loại điểm chưa hiệu chỉnh
            processing_time_ms=5.1,  # Thời gian xử lý
            metadata={  # Thông tin kèm theo
                "model_version": "dinov2-test",  # Phiên bản
                "face_detected": True,  # Có khuôn mặt
                "face_bbox": [2, 2, 28, 28],  # Khung khuôn mặt
                "face_count": 1,  # Một khuôn mặt
                "grad_cam_available": True,  # Có Grad-CAM
                "artifacts": ["data:image/png;base64,AAAA"],  # Ảnh Grad-CAM giả
                "face_findings": [  # Kết quả từng khuôn mặt
                    {"face_index": 1, "face_bbox": [2, 2, 28, 28], "deepfake_score": 84.0,  # Mặt 1 và điểm
                     "classification": "DEEPFAKE", "grad_cam_available": True,  # nhãn và Grad-CAM
                     "artifacts": ["data:image/png;base64,AAAA"]},  # ảnh Grad-CAM giả
                ],
            },
        )
        try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
            with patch("services.deepfake_service.get_deepfake_adapter", return_value=StaticAdapter(prediction)):  # Thay mô hình bằng bản giả
                response = self.client.post("/api/v1/deepfake/video/analyze", json={  # Gọi API video
                    "url": "https://video.example.test/",  # URL trang
                    "id": "vid-1",  # Mã video
                    "src": "https://video.example.test/clip.mp4",  # Địa chỉ video
                    "session_id": session_id,  # Mã phiên
                    "duration_seconds": 30.0,  # Video dài 30 giây
                    "segment_start_seconds": 0.0,  # Bắt đầu từ giây 0
                    "segment_end_seconds": 30.0,  # đến giây 30
                    "frames": [  # Các khung hình
                        {"timestamp_seconds": 2.0, "data_url": sample_url},  # Khung ở giây 2
                        {"timestamp_seconds": 10.0, "data_url": sample_url},  # Khung ở giây 10
                        {"timestamp_seconds": 20.0, "data_url": sample_url},  # Khung ở giây 20
                    ],
                })
            self.assertEqual(response.status_code, 200)  # Phải trả mã 200
            body = response.json()  # Đọc JSON
            self.assertEqual(body["status"], "COMPLETED")  # Trạng thái phải là hoàn thành
            self.assertEqual(body["items"][0]["deepfake_score"], 84.0)  # Điểm video là trung bình các khung, bằng 84
            self.assertEqual(len(body["items"][0]["frame_findings"]), 3)  # Phải có 3 khung hình
            self.assertTrue(body["items"][0]["frame_findings"][0]["face_findings"][0]["grad_cam_available"])  # Khung đầu phải có Grad-CAM
        finally:  # Luôn chạy dù có lỗi hay không
            self.client.delete(f"/api/v1/deepfake/session/{session_id}")  # Đóng phiên


class FusionApiRegressionTests(unittest.TestCase):  # Nhóm test API fusion
    def setUp(self):  # Chạy trước mỗi test
        self.client = make_api_client()  # Tạo công cụ gọi API

    def test_fusion_keeps_branch_scores_separate_and_builds_structural_convergence(self):  # Test: điểm hai nhánh giữ riêng, kết luận là hội tụ
        df_pred = NormalizedPrediction(  # Kết quả deepfake giả
            status=PipelineStatus.COMPLETED,  # Trạng thái hoàn thành
            classification="DEEPFAKE",  # Nhãn DEEPFAKE
            score=88.0,  # Điểm 88
            score_type=ScoreType.MODEL_SCORE_UNCALIBRATED,  # Loại điểm chưa hiệu chỉnh
            metadata={  # Thông tin kèm theo
                "model_version": "dinov2-test",  # Phiên bản
                "face_detected": True,  # Có khuôn mặt
                "face_bbox": [4, 4, 24, 24],  # Khung khuôn mặt
                "face_count": 1,  # Một khuôn mặt
            },
        )
        ph_pred = NormalizedPrediction(  # Kết quả phishing giả
            status=PipelineStatus.COMPLETED,  # Trạng thái hoàn thành
            classification="PHISHING",  # Nhãn PHISHING
            score=91.2,  # Điểm 91.2
            score_type=ScoreType.CALIBRATED_PROBABILITY,  # Loại điểm: xác suất đã hiệu chỉnh
            metadata={"model_version": "tfidf_full_vn_6x-source-calibrated", "route": "tfidf_full_vn_6x"},  # Phiên bản và đường đi
        )
        with patch("services.deepfake_service.download_image", new=AsyncMock(  # Thay hàm tải ảnh
            return_value=np.zeros((48, 48, 3), dtype=np.uint8)  # bằng ảnh rỗng
        )), patch("services.deepfake_service.get_deepfake_adapter", return_value=StaticAdapter(df_pred)), \
             patch("services.pipelines.phishing.get_phishing_adapter", return_value=StaticAdapter(ph_pred)):  # và thay mô hình phishing bằng bản giả
            response = self.client.post("/api/v1/fusion/analyze", json={  # Gọi API quét toàn bộ
                "url": "https://verify-bank.example.test/login",  # URL trang giả mạo ngân hàng
                "content": "Xác minh tài khoản ngân hàng ngay",  # Nội dung trang
                "html_snapshot": "<html><body><form action='https://evil.test'><input type='password'></form></body></html>",  # HTML có form gửi mật khẩu ra ngoài
                "media": [{  # Ảnh trên trang
                    "id": "img-1",  # Mã ảnh
                    "src": "https://cdn.example.test/avatar.jpg",  # Địa chỉ ảnh
                    "type": "image",  # Loại
                    "dom_relation": "DIRECT_IMAGE_ACTION",  # Bấm vào ảnh là thực hiện hành động
                    "context_source": "FIGCAPTION",  # Ảnh có chú thích
                    "context_text": "Giám đốc điều hành xác nhận",  # Nội dung chú thích
                    "action_text": "Đăng nhập và xác minh OTP ngay",  # Chữ trên nút: hành động nhạy cảm
                }],
            })
        self.assertEqual(response.status_code, 200)  # Phải trả mã 200
        body = response.json()  # Đọc JSON
        self.assertEqual(body["status"], "COMPLETED")  # Trạng thái phải là hoàn thành
        self.assertEqual(body["deepfake"]["result"]["score"], 88.0)  # Điểm deepfake giữ nguyên
        self.assertEqual(body["phishing"]["result"]["score"], 91.2)  # Điểm phishing giữ nguyên
        self.assertEqual(body["multimodal_fusion"]["decision"], "STRUCTURAL_CONVERGENCE")  # Kết luận: bằng chứng hội tụ
        self.assertFalse(body["multimodal_fusion"]["calibrated"])  # Phải ghi rõ là chưa hiệu chỉnh


if __name__ == "__main__":  # Chỉ chạy khi file được gọi trực tiếp
    unittest.main()  # Chạy toàn bộ test trong file
