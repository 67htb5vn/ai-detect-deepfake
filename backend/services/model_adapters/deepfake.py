"""Deepfake adapter for the selected Xception + DCT model version."""  # Mô tả file: bộ chuyển đổi cho mô hình Xception + DCT
from __future__ import annotations  # Cho phép viết gợi ý kiểu dữ liệu theo cú pháp mới

import base64  # base64: mã hóa dữ liệu nhị phân thành chữ
import io  # io: luồng dữ liệu trong bộ nhớ
import time  # time: đo thời gian
from typing import Any  # Any: gợi ý kiểu "bất kỳ"

import numpy as np  # numpy: tính toán trên mảng số

from config import get_settings  # Hàm lấy cấu hình
from schemas.model import ModelInfo, NormalizedPrediction, PipelineStatus, ScoreType  # Các khuôn kết quả và trạng thái


class DeepfakeAdapter:  # Chạy mô hình deepfake dạng ONNX
    def __init__(self, model_name: str | None = None, model_version: str | None = None) -> None:  # Nhận tên và phiên bản mô hình (có thể bỏ trống)
        self.settings = get_settings()  # Đọc cấu hình
        self.model_name = (model_name or self.settings.active_model).strip()  # Tên mô hình, mặc định là mô hình đang dùng
        self.model_version_override = model_version  # Phiên bản ghi đè, nếu có
        self._session = None  # _session: phiên chạy ONNX, chưa nạp thì là None
        self._onnx_input: str | None = None  # Tên đầu vào của mô hình ONNX
        self._onnx_output: str | None = None  # Tên đầu ra của mô hình ONNX
        self._gradcam_model = None  # Mô hình phụ để vẽ Grad-CAM
        self._gradcam_error: str | None = None  # Lỗi khi nạp Grad-CAM
        self._error: str | None = None  # Lỗi khi nạp mô hình chính

    @property  # Cho phép gọi hàm như một thuộc tính
    def _version(self) -> str:  # Tên phiên bản để hiển thị
        configured = self.settings.deepfake_model_version  # Lấy từ cấu hình
        if not configured or configured == "deepfake-unconfigured":  # Chưa khai báo phiên bản
            configured = (  # thì chọn tên theo mô hình
                "xception-frequency-v2-deepfakefusion-399k-seed42-onnx"  # tên cho bản huấn luyện trên DeepFakeFusion-399K
                if self.model_name == "xception_frequency_v2_deepfakefusion"  # khi đúng mô hình đó
                else "xception-frequency-v2-seed42-onnx"  # còn lại dùng tên bản v2 thường
            )
        return self.model_version_override or configured  # Ưu tiên phiên bản ghi đè

    def _weights_path(self):  # Đường dẫn file trọng số gốc (.h5)
        return self.settings.weights_path_for_model(self.model_name)  # Tra theo tên mô hình

    def _onnx_path(self):  # Đường dẫn file ONNX
        return self.settings.onnx_model_path_for_model(self.model_name)  # Tra theo tên mô hình

    def load_model(self) -> ModelInfo:  # Nạp mô hình ONNX
        if self.settings.mock_adapters:  # Đang ở chế độ giả lập
            return ModelInfo(configured=True, loaded=True, version="deepfake-mock-v1 [MOCK]")  # báo đã sẵn sàng, ghi rõ là MOCK
        onnx_path = self._onnx_path()  # Tìm file ONNX
        weights = self._weights_path()  # Tìm file trọng số gốc
        if not onnx_path or not onnx_path.is_file():  # Không có file ONNX
            self._error = (  # ghi lại lý do
                "ONNX inference artifact is missing; export the selected checkpoint to "  # cần xuất mô hình sang ONNX trước
                f"{self.settings.deepfake_model_dir / 'weights'}."  # chỉ rõ thư mục cần đặt file
            )
            return ModelInfo(configured=bool(weights), error=self._error, version=self._version)  # Báo chưa nạp được
        try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
            import onnxruntime as ort  # onnxruntime: thư viện chạy mô hình ONNX

            self._session = ort.InferenceSession(  # Mở mô hình
                str(onnx_path), providers=["CPUExecutionProvider"]  # Chạy bằng CPU
            )
            inputs = self._session.get_inputs()  # Thông tin đầu vào
            outputs = self._session.get_outputs()  # Thông tin đầu ra
            if len(inputs) != 1 or len(outputs) != 1:  # Mô hình phải có đúng 1 đầu vào và 1 đầu ra
                raise ValueError("Expected one image input and one fused-score output.")  # sai thì báo lỗi
            if list(inputs[0].shape) != [1, 380, 380, 3]:  # Đầu vào phải là 1 ảnh 380x380, 3 kênh màu
                raise ValueError(f"Unexpected ONNX input shape: {inputs[0].shape}")  # sai thì báo lỗi
            self._onnx_input = inputs[0].name  # Ghi nhớ tên đầu vào
            self._onnx_output = outputs[0].name  # Ghi nhớ tên đầu ra
            self._error = None  # Xóa lỗi cũ
        except Exception as error:  # Nạp bị lỗi
            self._session = None  # bỏ phiên đang mở dở
            self._error = f"Xception+DCT ONNX model could not be loaded: {str(error)[:220]}"  # ghi lại lý do, cắt còn 220 ký tự
        if self._session is None:  # Không nạp được
            return ModelInfo(configured=True, error=self._error, version=self._version)  # trả về thông tin kèm lỗi
        return self._model_info()  # Trả về thông tin mô hình

    def _model_info(self) -> ModelInfo:  # Tạo bản thông tin mô hình
        providers = self._session.get_providers() if self._session is not None else []  # Thiết bị đang chạy (CPU/GPU)
        return ModelInfo(  # Trả về thông tin
            configured=True,  # Đã cấu hình
            loaded=True,  # Đã nạp
            version=self._version,  # Phiên bản
            model_details=[{  # Các chi tiết thêm
                "runtime": "ONNX Runtime",  # Thư viện chạy mô hình
                "providers": providers,  # Thiết bị chạy
                "artifact": str(self._onnx_path()),  # Đường dẫn file mô hình
                "input_shape": [1, 380, 380, 3],  # Kích thước đầu vào
                "score_output": self._onnx_output,  # Tên đầu ra
            }],
        )

    def validate_model(self) -> ModelInfo:  # Kiểm tra mô hình
        return self.get_model_info()  # Dùng lại hàm lấy thông tin

    def get_model_info(self) -> ModelInfo:  # Lấy thông tin, chưa nạp thì nạp
        if self.settings.mock_adapters:  # Đang ở chế độ giả lập
            return ModelInfo(configured=True, loaded=True, version="deepfake-mock-v1 [MOCK]")  # báo đã sẵn sàng, ghi rõ là MOCK
        if self._session is not None:  # Đã nạp rồi
            return self._model_info()  # trả về thông tin luôn
        return self.load_model()  # Chưa nạp thì nạp bây giờ

    def _load_gradcam_model(self):  # Nạp mô hình phụ để vẽ Grad-CAM
        if self._gradcam_model is not None:  # Đã nạp rồi
            return self._gradcam_model  # dùng lại
        weights = self._weights_path()  # Tìm file trọng số gốc
        if not weights or not weights.is_file():  # Không có file
            self._gradcam_error = "Source H5 checkpoint is not present; Grad-CAM is unavailable."  # ghi lý do: không vẽ được Grad-CAM
            return None  # Trả về None
        try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
            from moduleDeepfake.frequency_model import build_selected_model  # Hàm dựng mô hình Keras có nhánh Grad-CAM
            self._gradcam_model = build_selected_model(str(weights))  # Dựng mô hình và nạp trọng số
            self._gradcam_error = None  # Xóa lỗi cũ
        except Exception as error:  # Nạp bị lỗi
            self._gradcam_error = str(error)[:220]  # ghi lại lý do
        return self._gradcam_model  # Trả về mô hình (hoặc None)

    @staticmethod  # Hàm tĩnh: không cần dùng self
    def _gradcam(model, model_input: np.ndarray) -> str | None:  # Vẽ bản đồ nhiệt: vùng nào trên mặt ảnh hưởng tới kết quả
        """Make an overlay for the model's fused output and return a PNG data URL."""  # Mô tả hàm: tạo ảnh chồng bản đồ nhiệt dạng data URL
        try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
            import cv2  # cv2: xử lý ảnh
            import tensorflow as tf  # tensorflow: tính đạo hàm
            with tf.GradientTape() as tape:  # Bật ghi lại phép tính để lấy đạo hàm
                activations, probability = model._gradcam_model(model_input, training=False)  # Chạy mô hình, lấy bản đồ đặc trưng và xác suất
                objective = probability[:, 0]  # Đại lượng cần giải thích: xác suất là giả
            gradients = tape.gradient(objective, activations)  # Đạo hàm của xác suất theo từng điểm đặc trưng
            if gradients is None:  # Không tính được đạo hàm
                return None  # thì không vẽ
            weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)  # Trọng số mỗi kênh = trung bình đạo hàm của kênh đó
            heatmap = tf.nn.relu(tf.reduce_sum(activations * weights, axis=-1))[0]  # Cộng các kênh theo trọng số, chỉ giữ phần dương
            maximum = tf.reduce_max(heatmap)  # Giá trị lớn nhất
            heatmap = tf.where(maximum > 0, heatmap / maximum, heatmap).numpy()  # Chia cho giá trị lớn nhất để về khoảng 0-1
            heatmap = cv2.resize(heatmap.astype(np.float32), (380, 380), interpolation=cv2.INTER_LINEAR)  # Phóng bản đồ về đúng kích thước ảnh mặt
            color = cv2.applyColorMap(np.uint8(np.clip(heatmap, 0, 1) * 255), cv2.COLORMAP_JET)  # Tô màu: đỏ là ảnh hưởng nhiều, xanh là ít
            rgb = np.uint8(np.clip(model_input[0], 0, 255))  # Lấy ảnh mặt gốc
            overlay = cv2.addWeighted(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 0.58, color, 0.42, 0)  # Chồng 58% ảnh gốc với 42% bản đồ nhiệt
            ok, encoded = cv2.imencode(".jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, 78])  # Nén ảnh dạng JPEG chất lượng 78
            if not ok:  # Nén không được
                return None  # thì trả về None
            return "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")  # Mã hóa base64 để gửi kèm kết quả
        except Exception:  # Bất kỳ lỗi nào khi vẽ
            return None  # đều bỏ qua, vì Grad-CAM chỉ là phần phụ

    def predict(self, image: Any) -> NormalizedPrediction:  # Dự đoán một ảnh
        started = time.perf_counter()  # Bắt đầu đo thời gian
        info = self.get_model_info()  # Lấy thông tin, nạp mô hình nếu cần
        if not info.loaded:  # Mô hình chưa sẵn sàng
            state = PipelineStatus.MODEL_ERROR if info.configured and info.error else PipelineStatus.MODEL_NOT_CONFIGURED  # phân biệt lỗi mô hình và chưa cấu hình
            return NormalizedPrediction(status=state, metadata={"model": info.model_dump(), "model_version": info.version})  # trả về trạng thái kèm thông tin
        if self.settings.mock_adapters:  # Đang ở chế độ giả lập
            return NormalizedPrediction(status=PipelineStatus.MOCK, classification="MOCK", score=50.0,  # trả về điểm giả 50
                                        score_type=ScoreType.MOCK,  # loại điểm: giả lập
                                        metadata={"model_version": info.version, "mock": True})  # ghi rõ là mock
        try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
            import cv2  # cv2: xử lý ảnh
            from services.face_detector import detect_and_crop_faces  # Hàm tìm và cắt khuôn mặt
            faces = detect_and_crop_faces(image, crop_size=380)  # Tìm các khuôn mặt, cắt về 380x380
            if not faces:  # Không có khuôn mặt
                return NormalizedPrediction(  # trả về, không kết luận thật hay giả
                    status=PipelineStatus.NO_DATA,  # Trạng thái: không có dữ liệu
                    metadata={"model_version": info.version, "face_detected": False,  # Ghi rõ không tìm thấy mặt
                              "no_data_reason": "RetinaFace did not find a usable face."},  # và lý do
                    processing_time_ms=round((time.perf_counter() - started) * 1000, 1),  # Thời gian xử lý
                )
            threshold = float(self.settings.deepfake_threshold) * 100.0  # Ngưỡng đổi sang thang 0-100
            gradcam_model = self._load_gradcam_model()  # Nạp mô hình phụ Grad-CAM
            face_rows = []  # face_rows: kết quả từng khuôn mặt
            raw_face_scores = []  # raw_face_scores: điểm chưa làm tròn
            onnx_inference_ms = 0.0  # Tổng thời gian chạy ONNX
            gradcam_ms = 0.0  # Tổng thời gian vẽ Grad-CAM
            for index, (face, bbox) in enumerate(faces, start=1):  # Duyệt từng khuôn mặt, đếm từ 1
                batch = np.expand_dims(face.astype(np.float32), axis=0)  # Thêm một chiều để thành lô gồm 1 ảnh
                inference_started = time.perf_counter()  # Bắt đầu đo thời gian dự đoán
                outputs = self._session.run(  # Chạy mô hình ONNX
                    [self._onnx_output], {self._onnx_input: batch}  # Đưa ảnh vào và lấy đầu ra
                )[0]  # Lấy kết quả của đầu ra đầu tiên
                onnx_inference_ms += (time.perf_counter() - inference_started) * 1000  # Cộng dồn thời gian dự đoán
                face_score = float(np.asarray(outputs).reshape(-1)[0]) * 100.0  # Đổi xác suất 0-1 sang điểm 0-100
                raw_face_scores.append(face_score)  # Lưu điểm
                gradcam_started = time.perf_counter()  # Bắt đầu đo thời gian vẽ
                overlay = self._gradcam(gradcam_model, batch) if gradcam_model is not None else None  # Vẽ Grad-CAM nếu có mô hình phụ
                gradcam_ms += (time.perf_counter() - gradcam_started) * 1000  # Cộng dồn thời gian vẽ
                face_rows.append({  # Lưu kết quả khuôn mặt này
                    "face_index": index,  # Số thứ tự khuôn mặt
                    "face_bbox": list(bbox),  # Tọa độ khung
                    "deepfake_score": round(face_score, 1),  # Điểm làm tròn 1 chữ số
                    "classification": "DEEPFAKE" if face_score >= threshold else "AUTHENTIC",  # Từ ngưỡng trở lên là DEEPFAKE
                    "artifacts": [overlay] if overlay else [],  # Ảnh Grad-CAM nếu có
                    "grad_cam_available": bool(overlay),  # Có vẽ được Grad-CAM không
                })

            # One manipulated face is sufficient to flag the image. Keep all
            # per-face scores so the user can see which face drove the result.
            representative = face_rows[int(np.argmax(raw_face_scores))]  # Khuôn mặt đại diện là mặt có điểm cao nhất
            score = representative["deepfake_score"]  # Điểm của ảnh = điểm khuôn mặt đại diện
            overlay = representative["artifacts"][0] if representative["artifacts"] else None  # Ảnh Grad-CAM của khuôn mặt đại diện
            onnx_inference_ms = round(onnx_inference_ms, 2)  # Làm tròn thời gian dự đoán
            gradcam_ms = round(gradcam_ms, 2)  # Làm tròn thời gian vẽ
            evidence = [{  # Phần giải thích
                "name": "Grad-CAM trên crop khuôn mặt",  # Tên mục giải thích
                "evidence": [f"Đã chấm {len(face_rows)} khuôn mặt riêng. Điểm ảnh là điểm cao nhất trong các khuôn mặt; bản đồ nhiệt chỉ cho biết vùng ảnh hưởng tương đối, không phải bằng chứng nhân quả."],  # Nội dung: cách tính điểm và giới hạn của bản đồ nhiệt
                "method": "Grad-CAM",  # Phương pháp
                "contribution_scale": "visualization_only",  # Chỉ để minh họa, không phải mức đóng góp vào điểm
            }]
            return NormalizedPrediction(  # Trả về kết quả
                status=PipelineStatus.COMPLETED,  # Trạng thái hoàn thành
                classification="DEEPFAKE" if score >= threshold else "AUTHENTIC",  # Nhãn theo ngưỡng
                score=round(score, 1), score_type=ScoreType.MODEL_SCORE_UNCALIBRATED,  # Điểm và loại điểm (chưa hiệu chỉnh)
                processing_time_ms=round((time.perf_counter() - started) * 1000, 1),  # Thời gian xử lý
                metadata={  # Thông tin kèm theo
                    "model_version": info.version,  # Phiên bản mô hình
                    "inference_runtime": "ONNX Runtime",  # Thư viện chạy mô hình
                    "onnx_providers": self._session.get_providers(),  # Thiết bị chạy
                    "onnx_inference_ms": onnx_inference_ms,  # Thời gian dự đoán
                    "grad_cam_ms": gradcam_ms,  # Thời gian vẽ Grad-CAM
                    "grad_cam_status": "AVAILABLE" if overlay else "UNAVAILABLE",  # Trạng thái Grad-CAM
                    "grad_cam_error": self._gradcam_error if not overlay else None,  # Lỗi Grad-CAM nếu có
                    "face_detected": True,  # Đã tìm thấy khuôn mặt
                    "face_bbox": representative["face_bbox"],  # Tọa độ khuôn mặt đại diện
                    "face_count": len(face_rows),  # Số khuôn mặt
                    "face_findings": face_rows,  # Kết quả từng khuôn mặt
                    "artifacts": [overlay] if overlay else [],  # Ảnh Grad-CAM
                    "grad_cam_available": bool(overlay),  # Có Grad-CAM không
                    "threshold": self.settings.deepfake_threshold,  # Ngưỡng đang dùng
                    "threshold_status": "PROVISIONAL_UNCALIBRATED",  # Ngưỡng tạm thời, chưa hiệu chỉnh
                },
                explanation=evidence if overlay else [],  # Phần giải thích, chỉ khi có Grad-CAM
                explanation_method="Grad-CAM on the fused Xception+DCT output" if overlay else None,  # Tên phương pháp giải thích
            )
        except Exception as error:  # Gặp lỗi khi dự đoán
            return NormalizedPrediction(  # trả về kết quả báo lỗi
                status=PipelineStatus.MODEL_ERROR,  # Trạng thái: lỗi mô hình
                processing_time_ms=round((time.perf_counter() - started) * 1000, 1),  # Thời gian xử lý
                metadata={"model_version": info.version},  # Phiên bản mô hình
                explanation=[{"code": "INFERENCE_ERROR", "message": str(error)[:240]}],  # Mã lỗi và lời nhắn, cắt còn 240 ký tự
            )
