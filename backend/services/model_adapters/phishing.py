"""Adapter for the supplied calibrated TF-IDF URL + page model."""  # Mô tả file: bộ chuyển đổi cho mô hình phishing TF-IDF đã hiệu chỉnh
from __future__ import annotations  # Cho phép viết gợi ý kiểu dữ liệu theo cú pháp mới

import hashlib  # hashlib: tính mã băm như SHA-256
import importlib.util  # importlib.util: nạp module Python từ đường dẫn file
import json  # json: đọc/ghi dữ liệu JSON
import math  # math: các hàm toán học
import sys  # sys: thao tác với trình thông dịch Python (đường dẫn import, module đã nạp)
import time  # time: đo thời gian
from pathlib import Path  # Path: xử lý đường dẫn file/thư mục

import numpy as np  # numpy: tính toán trên mảng số

from config import get_settings  # Hàm lấy cấu hình
from schemas.model import ModelInfo, NormalizedPrediction, PipelineStatus, ScoreType  # Các khuôn kết quả và trạng thái

PRIMARY_MODEL = "tfidf_full_vn_6x"  # Mô hình chính: dùng cả URL và nội dung trang
FALLBACK_MODEL = "tfidf_url"  # Mô hình dự phòng: chỉ dùng URL


class PhishingAdapter:  # Chạy mô hình phishing
    def __init__(self) -> None:  # Hàm khởi tạo đối tượng
        self.settings = get_settings()  # Đọc cấu hình
        self.bundle_dir = Path(self.settings.phishing_model_dir) / "bundle"  # Thư mục chứa gói mô hình
        self._models: dict[str, object] = {}  # _models: các mô hình đã nạp
        self._runtime: dict = {}  # _runtime: cấu hình chạy đi kèm gói mô hình
        self._parser = None  # _parser: module tách đặc trưng từ URL và HTML
        self._error: str | None = None  # _error: lỗi khi nạp

    @staticmethod  # Hàm tĩnh: không cần dùng self
    def _sha256(path: Path) -> str:  # Tính mã băm SHA-256 của file
        digest = hashlib.sha256()  # Tạo bộ tính mã băm
        with path.open("rb") as stream:  # Mở file dạng nhị phân
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):  # Đọc từng khối 1 MB để tiết kiệm bộ nhớ
                digest.update(chunk)  # đưa vào bộ tính
        return digest.hexdigest()  # Trả về mã băm dạng chữ

    def _load_classical_class(self):  # Nạp các module Python đi kèm gói mô hình
        """Load the bundle's own modules under their original pickle names."""  # Mô tả hàm: giữ đúng tên module gốc để joblib nạp được
        bundle = self.bundle_dir.resolve()  # Đường dẫn thư mục gói
        common_path = bundle / "common.py"  # File common.py
        classical_path = bundle / "classical.py"  # File classical.py
        for name, path in (("common", common_path), ("classical", classical_path)):  # Lần lượt nạp hai module
            existing = sys.modules.get(name)  # Xem module này đã nạp chưa
            if existing is not None and Path(getattr(existing, "__file__", "")).resolve() == path:  # Đã nạp đúng file này
                continue  # thì bỏ qua
            if existing is not None:  # Có module khác trùng tên
                del sys.modules[name]  # thì gỡ ra
            spec = importlib.util.spec_from_file_location(name, path)  # Chuẩn bị nạp module từ đường dẫn file
            if spec is None or spec.loader is None:  # Không chuẩn bị được
                raise RuntimeError(f"Cannot import the supplied phishing module: {path.name}")  # báo lỗi
            module = importlib.util.module_from_spec(spec)  # Tạo module rỗng
            sys.modules[name] = module  # Đăng ký vào danh sách module của Python
            spec.loader.exec_module(module)  # Chạy file để điền nội dung module
        parser_spec = importlib.util.spec_from_file_location("phishing_supplied_dataset_extract", bundle / "dataset_extract.py")  # Chuẩn bị nạp module tách đặc trưng
        if parser_spec is None or parser_spec.loader is None:  # Không chuẩn bị được
            raise RuntimeError("Cannot import the supplied phishing HTML parser.")  # báo lỗi
        parser = importlib.util.module_from_spec(parser_spec)  # Tạo module rỗng
        parser_spec.loader.exec_module(parser)  # Chạy file để điền nội dung
        self._parser = parser  # Giữ lại để dùng

    def _load_verified_joblib(self, manifest: dict, spec: dict, label: str):  # Kiểm tra rồi mới nạp file mô hình
        """Verify bundle path containment and SHA-256 before deserializing joblib."""  # Mô tả hàm: joblib có thể chạy mã lạ nên phải kiểm tra mã băm trước
        if spec.get("kind") != "classical":  # Loại mô hình không đúng
            raise RuntimeError(f"Unexpected {label} model kind: {spec.get('kind')!r}")  # báo lỗi
        relative = Path(spec["path"])  # Đường dẫn trong gói
        path = (self.bundle_dir / relative).resolve()  # Đổi thành đường dẫn tuyệt đối
        if not path.is_relative_to(self.bundle_dir.resolve()):  # Đường dẫn thoát ra ngoài thư mục gói
            raise RuntimeError("Invalid model path in the phishing runtime metadata.")  # báo lỗi
        expected = manifest["files"].get(relative.as_posix())  # Mã băm đúng ghi trong manifest
        if not expected or self._sha256(path) != expected:  # Thiếu mã băm hoặc mã băm không khớp
            raise RuntimeError(f"Phishing model checksum mismatch: {relative.as_posix()}")  # báo lỗi, không nạp
        import joblib  # joblib: nạp mô hình scikit-learn
        return joblib.load(path)  # Nạp mô hình

    def load_model(self) -> ModelInfo:  # Nạp cả hai mô hình phishing
        if self.settings.mock_adapters:  # Đang ở chế độ giả lập
            return ModelInfo(configured=True, loaded=True, version="phishing-mock-v1 [MOCK]")  # báo đã sẵn sàng, ghi rõ là MOCK
        try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
            manifest = json.loads((self.bundle_dir / "manifest.json").read_text(encoding="utf-8"))  # Đọc danh sách mã băm
            self._runtime = json.loads((self.bundle_dir / "runtime.json").read_text(encoding="utf-8"))  # Đọc cấu hình chạy
            primary_spec = self._runtime["winner"]  # Khai báo mô hình chính
            fallback_spec = self._runtime["fallback"]  # Khai báo mô hình dự phòng
            if (  # Kiểm tra có đúng mô hình mong đợi không
                self._runtime.get("winner_name") != PRIMARY_MODEL  # tên mô hình chính
                or Path(primary_spec["path"]).stem != PRIMARY_MODEL  # tên file mô hình chính
                or Path(fallback_spec["path"]).stem != FALLBACK_MODEL  # tên file mô hình dự phòng
            ):
                raise RuntimeError(f"Expected {PRIMARY_MODEL} and {FALLBACK_MODEL} in the phishing bundle.")  # sai thì báo lỗi
            self._load_classical_class()  # Nạp các module Python đi kèm
            self._models = {  # Nạp hai mô hình sau khi kiểm tra mã băm
                "winner": self._load_verified_joblib(manifest, primary_spec, PRIMARY_MODEL),  # winner: mô hình chính
                "fallback": self._load_verified_joblib(manifest, fallback_spec, FALLBACK_MODEL),  # fallback: mô hình dự phòng
            }
            self._error = None  # Xóa lỗi cũ
        except Exception as error:  # Nạp bị lỗi
            self._models.clear()  # bỏ các mô hình nạp dở
            self._error = f"Phishing model load failed: {str(error)[:220]}"  # ghi lại lý do
        if not self._models:  # Không có mô hình nào
            return ModelInfo(configured=(self.bundle_dir / "runtime.json").is_file(),  # báo chưa nạp được
                             error=self._error, version=self._version())  # kèm lỗi và phiên bản
        return ModelInfo(configured=True, loaded=True, version=self._version())  # Báo đã nạp thành công

    def _version(self) -> str:  # Tên phiên bản để hiển thị
        if self.settings.phishing_model_version != "phishing-unconfigured":  # Có khai báo trong cấu hình
            return self.settings.phishing_model_version  # thì dùng tên đó
        return f"{PRIMARY_MODEL}-source-calibrated"  # Còn không thì ghép từ tên mô hình

    def validate_model(self) -> ModelInfo:  # Kiểm tra mô hình
        return self.get_model_info()  # Dùng lại hàm lấy thông tin

    def get_model_info(self) -> ModelInfo:  # Lấy thông tin, chưa nạp thì nạp
        if self.settings.mock_adapters:  # Đang ở chế độ giả lập
            return ModelInfo(configured=True, loaded=True, version="phishing-mock-v1 [MOCK]")  # báo đã sẵn sàng, ghi rõ là MOCK
        if "winner" in self._models and "fallback" in self._models:  # Cả hai mô hình đã nạp
            return ModelInfo(configured=True, loaded=True, version=self._version())  # trả về thông tin luôn
        return self.load_model()  # Chưa nạp thì nạp bây giờ

    def _record(self, url: str, html: str | None) -> tuple[dict, str, dict]:  # Tạo bản ghi đặc trưng và chọn mô hình phù hợp
        self._parser.parse_url(url)  # Kiểm tra URL có hợp lệ không
        if not html or not html.strip():  # Không có HTML
            record = {  # tạo bản ghi chỉ có URL
                "url": url, "text": "", "priority_text": "", "numeric": {},  # các phần nội dung để trống
                "url_numeric": self._parser.url_features(url), "dom_available": False,  # chỉ tính đặc trưng của URL
            }
            return record, "fallback", self._runtime["fallback_calibration"]  # Dùng mô hình dự phòng
        try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
            record = self._parser.extract_expanded(url, html, self._runtime["data_config"])  # Tách đặc trưng từ URL và HTML
        except ValueError as error:  # Bắt lỗi dữ liệu
            if "HTML" not in str(error):  # Lỗi không phải do HTML
                raise  # thì ném lại
            record = {  # HTML không dùng được thì tạo bản ghi chỉ có URL
                "url": url, "text": "", "priority_text": "", "numeric": {},  # các phần nội dung để trống
                "url_numeric": self._parser.url_features(url), "dom_available": False,  # chỉ tính đặc trưng của URL
            }
            return record, "fallback", self._runtime["fallback_calibration"]  # Dùng mô hình dự phòng
        return record, "winner", self._runtime["winner_calibration"]  # HTML tốt thì dùng mô hình chính

    @staticmethod  # Hàm tĩnh: không cần dùng self
    def _feature_name(feature: str) -> str:  # Đổi tên đặc trưng sang dạng dễ đọc
        kind, _, value = feature.partition(":")  # Tách loại và giá trị, ví dụ "url:login"
        labels = {"url": "URL", "word": "Văn bản trang", "char": "Mẫu ký tự", "dom": "Cấu trúc DOM"}  # Tên tiếng Việt của từng loại
        value = " ".join(value.split())[:80]  # Gom khoảng trắng, cắt còn 80 ký tự
        return f"{labels.get(kind, 'Đặc trưng')} · {value or feature[:80]}"  # Ghép loại và giá trị

    def _predict_single(self, model: object, calibration: dict, model_name: str, record: dict) -> tuple[float, float, str, list[dict], str]:  # Chạy một mô hình cho một trang
        """Run one classical TF-IDF model, Platt calibration, and raw-logit contributions."""  # Mô tả hàm: tính điểm, hiệu chỉnh Platt và mức đóng góp
        logit = float(np.asarray(model.logits([record]), dtype=np.float64).reshape(-1)[0])  # Điểm thô (logit) của mô hình
        calibrator = calibration["calibrator"]  # Hệ số hiệu chỉnh đã học trước
        z = float(calibrator["a"]) * logit + float(calibrator["b"])  # Hiệu chỉnh Platt: z = a * logit + b
        probability = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z))))  # Hàm sigmoid đổi z thành xác suất, chặn trong -60..60 để không tràn số
        threshold = float(calibration["threshold"])  # Ngưỡng phân loại
        classification = "PHISHING" if probability >= threshold else "LEGITIMATE"  # Từ ngưỡng trở lên là PHISHING
        contributions = model.contributions([record], top=8)  # 8 đặc trưng đóng góp nhiều nhất
        method = contributions.get("method", "exact linear raw-logit contributions")  # Tên phương pháp giải thích
        explanations = []  # explanations: các mục giải thích
        for index, item in enumerate(contributions.get("features", [])):  # Duyệt từng đặc trưng
            value = float(item.get("contribution", 0.0))  # Mức đóng góp
            feature_name = self._feature_name(str(item.get("feature", "")))  # Tên dễ đọc
            explanations.append({  # Thêm một mục giải thích
                "id": f"phishing_linear_{model_name}_{index}",  # Mã mục
                "name": feature_name,  # Tên đặc trưng
                "model_name": model_name,  # Tên mô hình
                "evidence": [f"Đặc trưng này đóng góp {value:+.3f} vào logit thô của mô hình {model_name}."],  # Câu giải thích kèm con số
                "contribution": value,  # Mức đóng góp
                "contribution_scale": "raw_logit",  # Đơn vị: logit thô, không phải phần trăm
                "method": method,  # Phương pháp
            })
        return probability, threshold, classification, explanations, method  # Trả về xác suất, ngưỡng, nhãn và phần giải thích

    def predict(self, features: dict) -> NormalizedPrediction:  # Dự đoán cho một trang web
        started = time.perf_counter()  # Bắt đầu đo thời gian
        info = self.get_model_info()  # Lấy thông tin, nạp mô hình nếu cần
        if not info.loaded:  # Mô hình chưa sẵn sàng
            return NormalizedPrediction(status=PipelineStatus.MODEL_NOT_CONFIGURED,  # trả về trạng thái chưa cấu hình
                                        metadata={"model": info.model_dump(), "model_version": info.version})  # kèm thông tin mô hình
        if self.settings.mock_adapters:  # Đang ở chế độ giả lập
            return NormalizedPrediction(status=PipelineStatus.MOCK, classification="MOCK", score=50.0,  # trả về điểm giả 50
                                        score_type=ScoreType.MOCK,  # loại điểm: giả lập
                                        metadata={"model_version": info.version, "mock": True})  # ghi rõ là mock
        try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
            context = features.get("_runtime_context", {})  # Lấy URL và HTML dùng riêng cho mô hình
            url, html = str(context.get("url") or features.get("safe_url") or ""), context.get("html")  # Tách URL và HTML
            record, route, calibration = self._record(url, html)  # Tạo bản ghi đặc trưng và chọn mô hình
            record["y"] = 0  # Mô hình cần trường nhãn, đặt tạm bằng 0

            is_fallback = route == "fallback"  # Có đang dùng mô hình dự phòng không
            model_name = FALLBACK_MODEL if is_fallback else PRIMARY_MODEL  # Tên mô hình đang dùng
            probability, threshold, classification, explanations, method = self._predict_single(  # Chạy mô hình
                self._models[route], calibration, model_name, record  # đưa vào mô hình, hệ số hiệu chỉnh và bản ghi
            )
            return NormalizedPrediction(  # Trả về kết quả
                status=PipelineStatus.COMPLETED,  # Trạng thái hoàn thành
                classification=classification,  # Nhãn
                score=round(probability * 100.0, 2),  # Điểm = xác suất x 100
                score_type=ScoreType.CALIBRATED_PROBABILITY,  # Loại điểm: xác suất đã hiệu chỉnh
                processing_time_ms=round((time.perf_counter() - started) * 1000, 1),  # Thời gian xử lý
                explanation=explanations,  # Phần giải thích
                explanation_method=method,  # Phương pháp giải thích
                metadata={  # Thông tin kèm theo
                    "model_version": info.version,  # Phiên bản
                    "model_kind": model_name,  # Mô hình đã dùng
                    "threshold": threshold,  # Ngưỡng
                    "route": "url_fallback" if is_fallback else model_name,  # Đi theo đường nào: chính hay dự phòng
                    "html_status": "missing_or_unusable_html" if is_fallback else "html_available",  # HTML có dùng được không
                    "probability_scope": "calibrated_to_source_cohort_not_real_traffic_prevalence",  # Lưu ý: xác suất tính theo tập dữ liệu nguồn, không phải tỉ lệ ngoài đời
                    "dataset_id": self._runtime.get("dataset_id"),  # Mã tập dữ liệu
                },
            )
        except Exception as error:  # Gặp lỗi khi dự đoán
            return NormalizedPrediction(status=PipelineStatus.MODEL_ERROR,  # trả về trạng thái lỗi mô hình
                                        processing_time_ms=round((time.perf_counter() - started) * 1000, 1),  # Thời gian xử lý
                                        metadata={"model_version": info.version},  # Phiên bản
                                        explanation=[{"code": "INFERENCE_ERROR", "message": str(error)[:240]}])  # Mã lỗi và lời nhắn
