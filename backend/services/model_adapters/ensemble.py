"""Run several compatible model adapters inside one modality branch.

Scores from multiple models are averaged only when every configured model
returns a compatible completed score. The resulting score remains explicitly
uncalibrated; cross-branch fusion still requires a separately validated
strategy.
"""
from __future__ import annotations  # Cho phép viết gợi ý kiểu dữ liệu theo cú pháp mới

from collections import Counter  # Counter: đếm số lần xuất hiện
from statistics import mean  # mean: tính trung bình cộng
from time import perf_counter  # perf_counter: đồng hồ đo thời gian chính xác cao
from typing import Any  # Any: gợi ý kiểu "bất kỳ"

from schemas.model import ModelInfo, ModelPrediction, NormalizedPrediction, PipelineStatus, ScoreType  # Các khuôn kết quả và trạng thái


class ModelEnsembleAdapter:  # Chạy nhiều mô hình rồi gộp kết quả
    def __init__(self, branch: str, members: list[tuple[str, Any]]) -> None:  # Nhận tên nhánh và danh sách (tên, mô hình)
        if not members:  # Không có mô hình nào
            raise ValueError("A model ensemble needs at least one configured adapter.")  # báo lỗi
        names = [name for name, _ in members]  # Lấy tên các mô hình
        if len(set(names)) != len(names):  # Có tên bị trùng
            raise ValueError(f"{branch} model names must be unique.")  # báo lỗi
        self.branch = branch  # Lưu tên nhánh
        self.members = members  # Lưu danh sách mô hình

    @property  # Cho phép gọi hàm như một thuộc tính
    def version(self) -> str:  # Phiên bản của nhóm mô hình
        return "ensemble[" + ", ".join(name for name, _ in self.members) + "]"  # Ghép tên các mô hình, ví dụ ensemble[a, b]

    def _member_info(self, name: str, adapter: Any) -> ModelInfo:  # Lấy thông tin một mô hình
        try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
            info = adapter.get_model_info()  # Hỏi mô hình
            if isinstance(info, ModelInfo):  # Đúng khuôn
                return info  # trả về luôn
            return ModelInfo.model_validate(info)  # Khác khuôn thì chuyển đổi
        except Exception as error:  # Mô hình gặp lỗi
            return ModelInfo(configured=True, loaded=False, version=name, error=str(error)[:240])  # trả về thông tin kèm lỗi

    def load_model(self) -> ModelInfo:  # Nạp tất cả mô hình
        details: list[dict[str, Any]] = []  # details: thông tin từng mô hình
        for name, adapter in self.members:  # Duyệt từng mô hình
            try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
                info = adapter.load_model()  # Nạp mô hình
                if not isinstance(info, ModelInfo):  # Kết quả khác khuôn
                    info = ModelInfo.model_validate(info)  # thì chuyển đổi
            except Exception as error:  # Nạp bị lỗi
                info = ModelInfo(configured=True, loaded=False, version=name, error=str(error)[:240])  # ghi lỗi nhưng vẫn nạp tiếp mô hình khác
            details.append({"model_name": name, **info.model_dump(mode="json")})  # Lưu thông tin
        loaded = bool(details) and all(item["loaded"] for item in details)  # Chỉ coi là đã nạp khi mọi mô hình đều nạp được
        configured = any(item["configured"] for item in details)  # Có ít nhất một mô hình được cấu hình
        errors = [f"{item['model_name']}: {item['error']}" for item in details if item.get("error")]  # Gom các lỗi kèm tên mô hình
        return ModelInfo(  # Trả về thông tin chung
            configured=configured,  # Đã cấu hình chưa
            loaded=loaded,  # Đã nạp chưa
            version=self.version,  # Phiên bản
            error="; ".join(errors) or None,  # Các lỗi nối bằng dấu chấm phẩy
            model_details=details,  # Chi tiết từng mô hình
        )

    def validate_model(self) -> ModelInfo:  # Kiểm tra mô hình
        return self.load_model()  # Dùng lại hàm nạp

    def get_model_info(self) -> ModelInfo:  # Lấy thông tin chung mà không nạp lại
        details = [{"model_name": name, **self._member_info(name, adapter).model_dump(mode="json")}  # Lấy thông tin từng mô hình
                   for name, adapter in self.members]  # duyệt mọi mô hình
        loaded = bool(details) and all(item["loaded"] for item in details)  # Mọi mô hình đã nạp chưa
        configured = any(item["configured"] for item in details)  # Có mô hình nào được cấu hình không
        errors = [f"{item['model_name']}: {item['error']}" for item in details if item.get("error")]  # Gom các lỗi
        return ModelInfo(configured=configured, loaded=loaded, version=self.version,  # Trả về thông tin chung
                         error="; ".join(errors) or None, model_details=details)  # kèm lỗi và chi tiết

    @staticmethod  # Hàm tĩnh: không cần dùng self
    def _error_for(result: NormalizedPrediction) -> str | None:  # Tìm lời nhắn lỗi trong một kết quả
        metadata = result.metadata if isinstance(result.metadata, dict) else {}  # Lấy phần thông tin kèm theo
        model = metadata.get("model")  # Lấy thông tin mô hình
        if isinstance(model, dict) and model.get("error"):  # Nếu có lỗi trong đó
            return str(model["error"])[:240]  # trả về lỗi, cắt còn 240 ký tự
        for item in result.explanation:  # Tìm trong phần giải thích
            if isinstance(item, dict) and item.get("message"):  # Mục có lời nhắn
                return str(item["message"])[:240]  # trả về lời nhắn đó
        if result.status not in (PipelineStatus.COMPLETED, PipelineStatus.MOCK):  # Không có lời nhắn nhưng trạng thái không tốt
            return result.status.value  # trả về tên trạng thái
        return None  # Không có lỗi

    def predict(self, model_input: Any) -> NormalizedPrediction:  # Chạy mọi mô hình trên cùng một đầu vào
        started = perf_counter()  # Bắt đầu đo thời gian
        predictions: list[tuple[str, NormalizedPrediction]] = []  # predictions: kết quả từng mô hình
        for name, adapter in self.members:  # Duyệt từng mô hình
            try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
                result = adapter.predict(model_input)  # Dự đoán
                if not isinstance(result, NormalizedPrediction):  # Kết quả khác khuôn
                    result = NormalizedPrediction.model_validate(result)  # thì chuyển đổi
            except Exception as error:  # Một mô hình lỗi
                result = NormalizedPrediction(  # tạo kết quả báo lỗi, các mô hình khác vẫn chạy
                    status=PipelineStatus.MODEL_ERROR,  # Trạng thái: lỗi mô hình
                    metadata={"model_version": name},  # Phiên bản
                    explanation=[{"code": "MODEL_ADAPTER_ERROR", "message": str(error)[:240]}],  # Mã lỗi và lời nhắn
                )
            predictions.append((name, result))  # Lưu kết quả

        output_rows = []  # output_rows: bảng kết quả để hiển thị
        explanations: list[dict[str, Any]] = []  # explanations: gom phần giải thích
        for name, prediction in predictions:  # Duyệt từng kết quả
            metadata = prediction.metadata if isinstance(prediction.metadata, dict) else {}  # Lấy phần thông tin kèm theo
            row = ModelPrediction(  # Tạo một dòng kết quả
                model_name=name,  # Tên mô hình
                status=prediction.status,  # Trạng thái
                classification=prediction.classification,  # Nhãn
                score=prediction.score,  # Điểm
                score_type=prediction.score_type,  # Loại điểm
                confidence=prediction.confidence,  # Độ tin cậy
                model_version=str(metadata.get("model_version") or name),  # Phiên bản
                processing_time_ms=prediction.processing_time_ms,  # Thời gian xử lý
                error=self._error_for(prediction),  # Lỗi nếu có
            )
            output_rows.append(row.model_dump(mode="json"))  # Thêm vào bảng
            for item in prediction.explanation:  # Duyệt phần giải thích
                if isinstance(item, dict):  # Chỉ nhận mục đúng định dạng
                    explanations.append({**item, "model_name": name})  # ghi thêm tên mô hình vào mục

        completed = [(name, item) for name, item in predictions  # Các mô hình đã xong
                     if item.status == PipelineStatus.COMPLETED and item.score is not None]  # và có điểm
        all_mock = all(item.status == PipelineStatus.MOCK for _, item in predictions)  # Tất cả đều là giả lập
        common_types = {item.score_type or ScoreType.MODEL_SCORE_UNCALIBRATED for _, item in completed}  # Các loại điểm đang có
        all_compatible = len(completed) == len(predictions) and len(common_types) == 1  # Chỉ gộp khi mọi mô hình đều xong và cùng loại điểm
        metadata = {  # Thông tin kèm theo
            "model_version": self.version,  # Phiên bản
            "model_predictions": output_rows,  # Kết quả từng mô hình
            "ensemble": {  # Thông tin cách gộp
                "method": "arithmetic_mean",  # Phương pháp: trung bình cộng
                "validation_status": "UNVALIDATED",  # Cách gộp này chưa được kiểm chứng
                "model_count": len(self.members),  # Số mô hình
                "score_available": all_compatible,  # Có điểm gộp hay không
            },
        }
        if self.branch == "deepfake":  # Riêng nhánh deepfake có thêm thông tin khuôn mặt
            member_metadata = [item.metadata for _, item in predictions if isinstance(item.metadata, dict)]  # Lấy thông tin của từng mô hình
            detected = [metadata.get("face_detected") for metadata in member_metadata  # Mô hình có tìm thấy mặt không
                        if "face_detected" in metadata]  # chỉ lấy mô hình có báo
            if detected:  # Có ít nhất một mô hình báo
                metadata["face_detected"] = any(bool(value) for value in detected)  # chỉ cần một mô hình thấy mặt là được
            face_metadata = next((item for item in member_metadata if item.get("face_findings")), None)  # Lấy mô hình đầu tiên có kết quả khuôn mặt
            if face_metadata:  # Nếu có
                metadata["face_findings"] = face_metadata["face_findings"]  # dùng kết quả từng khuôn mặt
                metadata["face_count"] = face_metadata.get("face_count", len(face_metadata["face_findings"]))  # số khuôn mặt
                metadata["face_bbox"] = face_metadata.get("face_bbox")  # khung khuôn mặt
                metadata["artifacts"] = face_metadata.get("artifacts", [])  # ảnh giải thích
                metadata["grad_cam_available"] = face_metadata.get("grad_cam_available", False)  # có Grad-CAM không

        if all_mock:  # Tất cả đều là giả lập
            return NormalizedPrediction(  # trả về kết quả giả lập
                status=PipelineStatus.MOCK, score_type=ScoreType.MOCK,  # Trạng thái và loại điểm giả lập
                metadata={**metadata, "mock": True}, explanation=explanations,  # Ghi rõ là mock
                processing_time_ms=round((perf_counter() - started) * 1000, 1),  # Thời gian xử lý
            )

        if all_compatible:  # Đủ điều kiện gộp điểm
            scores = [item.score for _, item in completed if item.score is not None]  # Lấy các điểm
            labels = [item.classification for _, item in completed if item.classification]  # Lấy các nhãn
            votes = Counter(labels)  # Đếm phiếu cho từng nhãn
            classification = None  # Mặc định chưa có nhãn
            if votes:  # Nếu có phiếu
                top_count = max(votes.values())  # số phiếu cao nhất
                winners = [label for label, count in votes.items() if count == top_count]  # các nhãn đạt số phiếu đó
                classification = winners[0] if len(winners) == 1 else None  # chỉ chọn khi có một nhãn thắng, hòa thì để trống
            return NormalizedPrediction(  # Trả về kết quả gộp
                status=PipelineStatus.COMPLETED,  # Trạng thái hoàn thành
                classification=classification,  # Nhãn được bầu
                score=round(mean(scores), 1),  # Điểm trung bình
                score_type=ScoreType.MODEL_SCORE_UNCALIBRATED,  # Điểm chưa hiệu chỉnh
                metadata=metadata,  # Thông tin kèm theo
                explanation=explanations,  # Phần giải thích
                processing_time_ms=round((perf_counter() - started) * 1000, 1),  # Thời gian xử lý
            )

        statuses = {item.status for _, item in predictions}  # Không gộp được thì xét trạng thái các mô hình
        if any(item.status == PipelineStatus.COMPLETED for _, item in predictions):  # Có ít nhất một mô hình xong
            status = PipelineStatus.PARTIAL  # trạng thái: xong một phần
        elif statuses == {PipelineStatus.MODEL_NOT_CONFIGURED}:  # Tất cả chưa cấu hình
            status = PipelineStatus.MODEL_NOT_CONFIGURED  # trạng thái: chưa cấu hình
        elif statuses == {PipelineStatus.NO_DATA}:  # Tất cả không có dữ liệu
            status = PipelineStatus.NO_DATA  # trạng thái: không có dữ liệu
        elif statuses == {PipelineStatus.CANCELLED}:  # Tất cả bị hủy
            status = PipelineStatus.CANCELLED  # trạng thái: bị hủy
        elif PipelineStatus.PROCESSING in statuses:  # Có mô hình đang chạy
            status = PipelineStatus.PROCESSING  # trạng thái: đang xử lý
        elif PipelineStatus.MOCK in statuses and not any(s == PipelineStatus.MODEL_ERROR for s in statuses):  # Có giả lập và không có lỗi
            status = PipelineStatus.MOCK  # trạng thái: giả lập
        else:  # Trường hợp còn lại
            status = PipelineStatus.MODEL_ERROR  # trạng thái: lỗi mô hình
        return NormalizedPrediction(  # Trả về kết quả không có điểm
            status=status,  # Trạng thái
            metadata=metadata,  # Thông tin kèm theo
            explanation=explanations,  # Phần giải thích
            processing_time_ms=round((perf_counter() - started) * 1000, 1),  # Thời gian xử lý
        )
