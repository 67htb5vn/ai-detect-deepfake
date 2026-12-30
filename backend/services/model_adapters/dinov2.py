"""Runtime adapter for the selected DINOv2 ViT-B/14 + block-DCT checkpoint."""  # Mô tả file: bộ chuyển đổi cho mô hình chính DINOv2 ViT-B/14 + DCT
from __future__ import annotations  # Cho phép viết gợi ý kiểu dữ liệu theo cú pháp mới

import time  # time: đo thời gian
from pathlib import Path  # Path: xử lý đường dẫn file/thư mục
from typing import Any  # Any: gợi ý kiểu "bất kỳ"

import numpy as np  # numpy: tính toán trên mảng số

from schemas.model import ModelInfo, NormalizedPrediction, PipelineStatus, ScoreType  # Các khuôn kết quả và trạng thái
from services.model_adapters.deepfake import DeepfakeAdapter  # Lớp cha: dùng lại hàm vẽ Grad-CAM và phiên bản


class Dinov2Adapter(DeepfakeAdapter):  # Kế thừa từ bộ chuyển đổi deepfake
    """Run the saved Kaggle Keras graph on RetinaFace crops and expose frequency-map Grad-CAM."""  # Mô tả lớp: chạy mô hình Keras trên ảnh mặt và vẽ Grad-CAM

    def __init__(self, model_version: str | None = None) -> None:  # Nhận phiên bản mô hình (có thể bỏ trống)
        super().__init__(model_name="dinov2_frequency", model_version=model_version)  # Khởi tạo lớp cha với tên mô hình cố định
        self._keras_model = None  # Mô hình Keras, chưa nạp thì là None
        self._dinov2_gradcam_model = None  # Mô hình phụ để vẽ Grad-CAM
        self._dinov2_load_error: str | None = None  # Lỗi khi nạp mô hình
        self._dinov2_provenance: dict[str, Any] = {}  # Nguồn gốc mô hình: mã băm, lần huấn luyện, kết quả kiểm định

    def _checkpoint_path(self) -> Path:  # Đường dẫn file mô hình
        return Path(self.settings.dinov2_checkpoint_path).expanduser().resolve()  # Đổi thành đường dẫn tuyệt đối

    def _threshold_details(self) -> dict[str, Any]:  # Thông tin về ngưỡng đang dùng
        threshold = float(self.settings.deepfake_threshold)  # Ngưỡng trong cấu hình
        selected = self._dinov2_provenance.get("binary_threshold_youden_validation_rows")  # Ngưỡng tối ưu tìm được trên tập kiểm định
        if selected is not None and np.isclose(threshold, float(selected), rtol=0.0, atol=1e-9):  # Nếu hai ngưỡng trùng nhau
            source = "Youden J on validation rows (checkpoint metadata)"  # nguồn: chỉ số Youden J trên tập kiểm định
            status = "SELECTED_ON_VALIDATION"  # trạng thái: chọn từ tập kiểm định
        else:  # Trường hợp còn lại
            source = "DEEPFAKE_THRESHOLD runtime configuration"  # nguồn: do cấu hình đặt
            status = "CONFIGURATION_OVERRIDE"  # trạng thái: đã bị cấu hình ghi đè
        return {"threshold": threshold, "threshold_source": source, "threshold_status": status}  # Trả về ngưỡng, nguồn và trạng thái

    def load_model(self) -> ModelInfo:  # Nạp mô hình
        if self.settings.mock_adapters:  # Đang ở chế độ giả lập
            return ModelInfo(configured=True, loaded=True, version=f"{self._version} [MOCK]")  # báo đã sẵn sàng, ghi rõ là MOCK
        checkpoint = self._checkpoint_path()  # Tìm file mô hình
        if not checkpoint.is_file():  # Không có file
            self._dinov2_load_error = f"DINOv2 Keras checkpoint is missing: {checkpoint}"  # ghi lại lý do
            return ModelInfo(configured=False, loaded=False, version=self._version, error=self._dinov2_load_error)  # báo chưa cấu hình
        try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
            from moduleDeepfake.dinov2_model import load_dinov2_checkpoint  # Hàm nạp checkpoint DINOv2

            model, gradcam_model, provenance, gradcam_error = load_dinov2_checkpoint(checkpoint)  # Nạp mô hình, mô hình phụ, nguồn gốc và lỗi Grad-CAM nếu có
            self._keras_model = model  # Giữ mô hình chính
            self._dinov2_gradcam_model = gradcam_model  # Giữ mô hình phụ
            # The legacy Grad-CAM helper accepts the full model and reads this
            # attribute to obtain the activation/output pair.
            self._keras_model._gradcam_model = gradcam_model  # Gắn mô hình phụ vào mô hình chính để hàm vẽ dùng được
            self._dinov2_provenance = provenance  # Giữ thông tin nguồn gốc
            self._dinov2_load_error = None  # Xóa lỗi cũ
            detail = {  # detail: thông tin chi tiết
                "runtime": "TensorFlow/Keras + KerasHub",  # Thư viện chạy mô hình
                "architecture": "DINOv2 ViT-B/14 + block-DCT(8,16)",  # Kiến trúc: DINOv2 + DCT khối 8 và 16
                "artifact": str(checkpoint),  # Đường dẫn file mô hình
                "input_shape": [None, 380, 380, 3],  # Kích thước đầu vào
                "output_name": "fused",  # Tên đầu ra: điểm đã hợp nhất hai nhánh
                "checkpoint_sha256": provenance.get("verified_sha256") or provenance.get("checkpoint_sha256"),  # Mã băm SHA-256 của file mô hình
                "selected_run": provenance.get("selected_run"),  # Lần huấn luyện được chọn
                "validation_roc_auc": provenance.get("validation_roc_auc"),  # Chỉ số ROC-AUC trên tập kiểm định
                **self._threshold_details(),  # Thêm thông tin ngưỡng
                "gradcam": "DCT-8 feature map 12x12" if gradcam_model is not None else "unavailable",  # Grad-CAM lấy từ bản đồ DCT-8 cỡ 12x12
                "gradcam_error": gradcam_error,  # Lỗi Grad-CAM nếu có
            }
            return ModelInfo(configured=True, loaded=True, version=self._version, model_details=[detail])  # Báo đã nạp thành công
        except Exception as error:  # Nạp bị lỗi
            self._keras_model = None  # bỏ mô hình chính
            self._dinov2_gradcam_model = None  # bỏ mô hình phụ
            self._dinov2_load_error = f"DINOv2 checkpoint could not be loaded: {str(error)[:220]}"  # ghi lại lý do
            return ModelInfo(configured=True, loaded=False, version=self._version, error=self._dinov2_load_error)  # báo không nạp được

    def get_model_info(self) -> ModelInfo:  # Lấy thông tin, chưa nạp thì nạp
        if self.settings.mock_adapters:  # Đang ở chế độ giả lập
            return ModelInfo(configured=True, loaded=True, version=f"{self._version} [MOCK]")  # báo đã sẵn sàng, ghi rõ là MOCK
        if self._keras_model is not None:  # Đã nạp rồi
            checkpoint = self._checkpoint_path()  # Đường dẫn file mô hình
            detail = {  # detail: thông tin chi tiết
                "runtime": "TensorFlow/Keras + KerasHub",  # Thư viện chạy mô hình
                "architecture": "DINOv2 ViT-B/14 + block-DCT(8,16)",  # Kiến trúc
                "artifact": str(checkpoint),  # Đường dẫn file
                "input_shape": [None, 380, 380, 3],  # Kích thước đầu vào
                "output_name": "fused",  # Tên đầu ra
                "checkpoint_sha256": self._dinov2_provenance.get("verified_sha256")  # Mã băm đã kiểm tra
                                    or self._dinov2_provenance.get("checkpoint_sha256"),  # không có thì lấy mã băm khai báo
                "selected_run": self._dinov2_provenance.get("selected_run"),  # Lần huấn luyện được chọn
                "validation_roc_auc": self._dinov2_provenance.get("validation_roc_auc"),  # Chỉ số ROC-AUC trên tập kiểm định
                **self._threshold_details(),  # Thêm thông tin ngưỡng
                "gradcam": "DCT-8 feature map 12x12" if self._dinov2_gradcam_model is not None else "unavailable",  # Trạng thái Grad-CAM
            }
            return ModelInfo(configured=True, loaded=True, version=self._version, model_details=[detail])  # Trả về thông tin
        return self.load_model()  # Chưa nạp thì nạp bây giờ

    def validate_model(self) -> ModelInfo:  # Kiểm tra mô hình
        return self.get_model_info()  # Dùng lại hàm lấy thông tin

    @staticmethod  # Hàm tĩnh: không cần dùng self
    def _probability(output: Any) -> float:  # Lấy xác suất từ đầu ra của mô hình
        if not isinstance(output, dict) or "fused" not in output:  # Đầu ra phải có mục "fused"
            raise ValueError("DINOv2 model did not return the required 'fused' output.")  # không có thì báo lỗi
        value = output["fused"]  # Lấy giá trị đã hợp nhất hai nhánh
        if hasattr(value, "numpy"):  # Nếu là tensor
            value = value.numpy()  # đổi sang mảng numpy
        probability = float(np.asarray(value, dtype=np.float32).reshape(-1)[0])  # Lấy số đầu tiên
        if not np.isfinite(probability) or not 0.0 <= probability <= 1.0:  # Phải là số hợp lệ trong khoảng 0-1
            raise ValueError("DINOv2 returned a non-finite probability outside [0, 1].")  # sai thì báo lỗi
        return probability  # Trả về xác suất

    def predict(self, image: Any) -> NormalizedPrediction:  # Dự đoán một ảnh
        started = time.perf_counter()  # Bắt đầu đo thời gian
        info = self.get_model_info()  # Lấy thông tin, nạp mô hình nếu cần
        if not info.loaded:  # Mô hình chưa sẵn sàng
            status = PipelineStatus.MODEL_ERROR if info.configured and info.error else PipelineStatus.MODEL_NOT_CONFIGURED  # phân biệt lỗi mô hình và chưa cấu hình
            return NormalizedPrediction(  # trả về kết quả rỗng
                status=status,  # Trạng thái
                metadata={"model": info.model_dump(), "model_version": info.version},  # Thông tin mô hình
            )
        if self.settings.mock_adapters:  # Đang ở chế độ giả lập
            return NormalizedPrediction(  # trả về kết quả giả
                status=PipelineStatus.MOCK, classification="MOCK", score=50.0,  # điểm giả 50
                score_type=ScoreType.MOCK, metadata={"model_version": info.version, "mock": True},  # ghi rõ là mock
            )

        try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
            from services.face_detector import detect_and_crop_faces  # Hàm tìm và cắt khuôn mặt

            faces = detect_and_crop_faces(image, crop_size=380)  # Tìm các khuôn mặt, cắt về 380x380
            if not faces:  # Không có khuôn mặt
                return NormalizedPrediction(  # trả về, không kết luận thật hay giả
                    status=PipelineStatus.NO_DATA,  # Trạng thái: không có dữ liệu
                    metadata={"model_version": info.version, "face_detected": False,  # Ghi rõ không tìm thấy mặt
                              "no_data_reason": "Không phát hiện được khuôn mặt rõ nét để phân tích."},  # và lý do
                    processing_time_ms=round((time.perf_counter() - started) * 1000, 1),  # Thời gian xử lý
                )

            threshold_info = self._threshold_details()  # Thông tin ngưỡng
            threshold_pct = threshold_info["threshold"] * 100.0  # Ngưỡng đổi sang thang 0-100
            face_rows: list[dict[str, Any]] = []  # face_rows: kết quả từng khuôn mặt
            scores: list[float] = []  # scores: điểm từng khuôn mặt
            inference_ms = 0.0  # Tổng thời gian dự đoán
            gradcam_ms = 0.0  # Tổng thời gian vẽ Grad-CAM
            for index, (face, bbox) in enumerate(faces, start=1):  # Duyệt từng khuôn mặt, đếm từ 1
                batch = np.expand_dims(face.astype(np.float32), axis=0)  # Thêm một chiều để thành lô gồm 1 ảnh
                inference_started = time.perf_counter()  # Bắt đầu đo thời gian
                output = self._keras_model(batch, training=False)  # Chạy mô hình ở chế độ dự đoán
                probability = self._probability(output)  # Lấy xác suất là giả
                inference_ms += (time.perf_counter() - inference_started) * 1000.0  # Cộng dồn thời gian dự đoán
                score = probability * 100.0  # Đổi sang điểm 0-100
                scores.append(score)  # Lưu điểm

                gradcam_started = time.perf_counter()  # Bắt đầu đo thời gian vẽ
                overlay = self._gradcam(self._keras_model, batch) if self._dinov2_gradcam_model is not None else None  # Vẽ Grad-CAM nếu có mô hình phụ
                gradcam_ms += (time.perf_counter() - gradcam_started) * 1000.0  # Cộng dồn thời gian vẽ
                face_rows.append({  # Lưu kết quả khuôn mặt này
                    "face_index": index,  # Số thứ tự khuôn mặt
                    "face_bbox": list(bbox),  # Tọa độ khung
                    "deepfake_score": round(score, 1),  # Điểm làm tròn 1 chữ số
                    "classification": "DEEPFAKE" if score >= threshold_pct else "AUTHENTIC",  # Từ ngưỡng trở lên là DEEPFAKE
                    "artifacts": [overlay] if overlay else [],  # Ảnh Grad-CAM nếu có
                    "grad_cam_available": bool(overlay),  # Có vẽ được Grad-CAM không
                })

            representative = face_rows[int(np.argmax(scores))]  # Khuôn mặt đại diện là mặt có điểm cao nhất
            score = representative["deepfake_score"]  # Điểm của ảnh = điểm khuôn mặt đại diện
            is_flagged = score >= threshold_pct  # Có vượt ngưỡng không
            face_summary = (  # Câu tóm tắt về khuôn mặt
                f"Đã phát hiện và chấm điểm 1 khuôn mặt (điểm phân tích {score:.1f}/100)."  # Câu dùng khi chỉ có một mặt
                if len(face_rows) == 1 else  # kiểm tra số khuôn mặt
                f"Đã chấm {len(face_rows)} khuôn mặt riêng; khuôn mặt số {representative['face_index']} "  # Câu dùng khi có nhiều mặt
                f"có điểm cao nhất ({score:.1f}/100) và quyết định nhãn của ảnh."  # nêu mặt nào quyết định kết quả
            )
            verdict = (  # Câu so sánh điểm với ngưỡng
                f"Điểm DINOv2 vượt ngưỡng ứng dụng hiện tại ({threshold_pct:.1f}/100)."  # Câu dùng khi vượt ngưỡng
                if is_flagged else  # kiểm tra có vượt ngưỡng không
                f"Điểm DINOv2 nằm dưới ngưỡng ứng dụng hiện tại ({threshold_pct:.1f}/100)."  # Câu dùng khi dưới ngưỡng
            )
            overlay = representative["artifacts"][0] if representative["artifacts"] else None  # Ảnh Grad-CAM của khuôn mặt đại diện
            evidence = [face_summary, verdict]  # evidence: các câu giải thích
            if overlay:  # Nếu có Grad-CAM
                evidence.append("Grad-CAM trên feature map DCT-8 đánh dấu vùng ảnh hưởng tương đối của nhánh tần số đến đầu ra hợp nhất.")  # thêm câu giải thích bản đồ nhiệt
            return NormalizedPrediction(  # Trả về kết quả
                status=PipelineStatus.COMPLETED,  # Trạng thái hoàn thành
                classification="DEEPFAKE" if is_flagged else "AUTHENTIC",  # Nhãn theo ngưỡng
                score=round(score, 1),  # Điểm
                score_type=ScoreType.MODEL_SCORE_UNCALIBRATED,  # Loại điểm: chưa hiệu chỉnh
                processing_time_ms=round((time.perf_counter() - started) * 1000, 1),  # Thời gian xử lý
                metadata={  # Thông tin kèm theo
                    "model_version": info.version,  # Phiên bản mô hình
                    "inference_runtime": "TensorFlow/Keras + KerasHub",  # Thư viện chạy mô hình
                    "inference_ms": round(inference_ms, 2),  # Thời gian dự đoán
                    "grad_cam_ms": round(gradcam_ms, 2),  # Thời gian vẽ Grad-CAM
                    "grad_cam_status": "AVAILABLE" if overlay else "UNAVAILABLE",  # Trạng thái Grad-CAM
                    "face_detected": True,  # Đã tìm thấy khuôn mặt
                    "face_bbox": representative["face_bbox"],  # Tọa độ khuôn mặt đại diện
                    "face_count": len(face_rows),  # Số khuôn mặt
                    "face_findings": face_rows,  # Kết quả từng khuôn mặt
                    "artifacts": [overlay] if overlay else [],  # Ảnh Grad-CAM
                    "grad_cam_available": bool(overlay),  # Có Grad-CAM không
                    **threshold_info,  # Thông tin ngưỡng
                    "checkpoint_sha256": self._dinov2_provenance.get("verified_sha256")  # Mã băm đã kiểm tra
                                         or self._dinov2_provenance.get("checkpoint_sha256"),  # không có thì lấy mã băm khai báo
                },
                explanation=[{  # Phần giải thích
                    "name": "DINOv2 + block-DCT" + (" + Grad-CAM" if overlay else ""),  # Tên mục giải thích
                    "evidence": evidence,  # Các câu giải thích
                    "severity": "high" if is_flagged else "low",  # Mức nghiêm trọng
                    "method": "Grad-CAM trên feature map DCT-8 của model DINOv2 + block-DCT(8,16)" if overlay  # Phương pháp khi có Grad-CAM
                              else "DINOv2 ViT-B/14 + block-DCT(8,16)",  # Phương pháp khi không có Grad-CAM
                    "contribution_scale": "visualization_only" if overlay else None,  # Bản đồ nhiệt chỉ để minh họa
                }],
                explanation_method="Grad-CAM trên feature map DCT-8; score từ đầu ra fused của checkpoint DINOv2 + DCT.",  # Tên phương pháp giải thích
            )
        except Exception as error:  # Gặp lỗi khi dự đoán
            return NormalizedPrediction(  # trả về kết quả báo lỗi
                status=PipelineStatus.MODEL_ERROR,  # Trạng thái: lỗi mô hình
                processing_time_ms=round((time.perf_counter() - started) * 1000, 1),  # Thời gian xử lý
                metadata={"model_version": info.version},  # Phiên bản mô hình
                explanation=[{"code": "INFERENCE_ERROR", "message": str(error)[:240]}],  # Mã lỗi và lời nhắn
            )
