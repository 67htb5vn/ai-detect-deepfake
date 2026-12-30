"""Focused tests for model-independent Phishing extraction and status handling."""  # Mô tả file: test tách đặc trưng phishing và xử lý trạng thái
import asyncio  # asyncio: lập trình bất đồng bộ
import socket  # socket: dùng để chặn kết nối mạng khi test
import unittest  # unittest: khung kiểm thử có sẵn của Python
from types import SimpleNamespace  # SimpleNamespace: đối tượng đơn giản để giả lập cấu hình
from unittest.mock import patch  # patch: thay tạm một đối tượng bằng bản giả khi test

from fastapi import FastAPI  # FastAPI: tạo ứng dụng web để test
from fastapi.testclient import TestClient  # TestClient: gọi API ngay trong bộ nhớ

from config import get_settings  # Hàm lấy cấu hình
from schemas.model import FusionBranch, NormalizedPrediction, PipelineStatus  # Các khuôn kết quả
from schemas.phishing import PhishingRequest  # Khuôn yêu cầu phishing
from services.fusion_engine import FusionEngine  # Bộ kết hợp hai nhánh
from services.pipelines.phishing import analyze_phishing_pipeline, prepare_phishing_input  # Quy trình phishing và hàm kiểm tra đầu vào
from services.pipelines.phishing_features import extract_phishing_features  # Hàm tách đặc trưng
from services.pipelines.phishing_heuristics import score_phishing_rules  # Hàm chấm điểm theo luật
from routers.phishing import router as phishing_router  # Nhóm API phishing


def extract(url: str, content: str = "", dom: dict | None = None) -> dict:  # Hàm viết tắt: từ URL ra đặc trưng
    request = PhishingRequest(url=url, content=content, dom=dom or {})  # Tạo yêu cầu
    return extract_phishing_features(prepare_phishing_input(request))  # Kiểm tra rồi tách đặc trưng


class MissingModelAdapter:  # Mô hình giả: chưa cấu hình
    def predict(self, features):  # Hàm dự đoán giả
        return NormalizedPrediction(status=PipelineStatus.MODEL_NOT_CONFIGURED)  # Luôn báo chưa cấu hình


class BrokenModelAdapter:  # Mô hình giả: bị hỏng
    def predict(self, features):  # Hàm dự đoán giả
        raise RuntimeError("adapter unavailable")  # Luôn ném lỗi


class CompletedModelAdapter:  # Mô hình giả: chạy tốt
    def predict(self, features):  # Hàm dự đoán giả
        return NormalizedPrediction(status=PipelineStatus.COMPLETED, classification="PHISHING", score=86.0)  # Luôn trả PHISHING, 86 điểm


class MockModelAdapter:  # Mô hình giả: chế độ giả lập
    def predict(self, features):  # Hàm dự đoán giả
        return NormalizedPrediction(status=PipelineStatus.MOCK, classification="MOCK", score=50.0)  # Luôn trả MOCK, 50 điểm


class PhishingFeatureTests(unittest.TestCase):  # Nhóm test tách đặc trưng
    def test_regular_url_features(self):  # Test: URL bình thường
        features = extract("https://www.example.com/catalog/item")  # Tách đặc trưng
        self.assertEqual(features["url_features"]["registered_domain"], "example.com")  # Tên miền gốc phải đúng
        self.assertEqual(features["url_features"]["subdomain_count"], 1)  # Có 1 tên miền con (www)
        self.assertTrue(features["url_features"]["has_https"])  # Có HTTPS
        self.assertEqual(features["url_features"]["path_depth"], 2)  # Đường dẫn có 2 cấp

    def test_ip_long_and_many_subdomains(self):  # Test: IP, URL dài, nhiều tên miền con
        ip_features = extract("http://192.0.2.4/login")  # URL dùng IP
        self.assertTrue(ip_features["url_features"]["is_ip_address"])  # Phải nhận ra là IP
        long_features = extract("https://example.com/" + "x" * 220)  # URL rất dài
        self.assertGreaterEqual(long_features["url_features"]["url_length"], 180)  # Phải đo được từ 180 ký tự
        nested = extract("https://one.two.three.four.example.com/")  # URL nhiều tên miền con
        self.assertGreaterEqual(nested["url_features"]["subdomain_count"], 4)  # Phải đếm được từ 4

    def test_shortener_and_brand_lookalikes(self):  # Test: link rút gọn và giả mạo thương hiệu
        short = extract("https://bit.ly/abc")  # Link bit.ly
        self.assertTrue(short["url_features"]["is_shortener"])  # Phải nhận ra là link rút gọn
        typo = extract("https://paypa1.com/")  # paypa1: số 1 thay chữ l
        self.assertEqual(typo["url_features"]["brand_match"]["match_type"], "typosquatting")  # Phải nhận ra là gõ sai tên hãng
        compound = extract("https://paypal-login.com/")  # Tên hãng kèm chữ khác
        self.assertEqual(compound["url_features"]["brand_match"]["match_type"], "brand_in_domain_label")  # Phải nhận ra tên hãng nằm trong tên miền
        unicode_host = extract("https://раypal.com/")  # first two characters are Cyrillic
        self.assertEqual(unicode_host["url_features"]["brand_match"]["match_type"], "homograph")  # Phải nhận ra ký tự giống nhau

    def test_domain_length_and_query_shape_rules(self):  # Test: tên miền dài và nhiều tham số
        long_domain = extract("https://" + "a" * 45 + ".example.com/")  # Tên miền rất dài
        many_queries = extract("https://example.com/?" + "&".join(f"k{i}=v" for i in range(8)))  # URL có 8 tham số
        long_indicators, _ = score_phishing_rules(long_domain, get_settings())  # Chấm điểm URL thứ nhất
        query_indicators, _ = score_phishing_rules(many_queries, get_settings())  # Chấm điểm URL thứ hai
        self.assertIn("Hostname length", long_indicators[0].evidence[0])  # Phải có bằng chứng về độ dài tên miền
        self.assertTrue(any("query parameters" in item for item in query_indicators[0].evidence))  # Phải có bằng chứng về số tham số

    def test_content_categories_and_ordinary_keyword(self):  # Test: từ khóa lừa đảo và từ khóa bình thường
        lure = extract(  # Trang có nội dung lừa đảo
            "https://accounts.example.net/",  # URL
            "Urgent: verify your account. Enter OTP now and claim your prize with a bank payment.",  # Nội dung có đủ các nhóm từ khóa
        )
        categories = lure["content_features"]["keyword_categories"]  # Các nhóm từ khóa tìm được
        self.assertTrue(categories["account_verification"]["matches"])  # Phải thấy nhóm xác minh tài khoản
        self.assertTrue(categories["otp"]["matches"])  # Phải thấy nhóm OTP
        self.assertTrue(categories["banking_payment"]["matches"])  # Phải thấy nhóm ngân hàng
        self.assertTrue(categories["prize_reward"]["matches"])  # Phải thấy nhóm trúng thưởng
        normal = extract("https://example.org/", "Bank offices publish ordinary opening hours.")  # Trang bình thường có chữ "bank"
        indicators, assessment = score_phishing_rules(normal, get_settings())  # Chấm điểm
        self.assertEqual(len(indicators), 1)  # Chỉ có 1 dấu hiệu
        self.assertEqual(assessment.risk_level, "LOW")  # Rủi ro phải ở mức thấp

    def test_rule_points_and_risk_thresholds_are_configurable(self):  # Test: điểm luật và ngưỡng chỉnh được
        features = extract("http://192.0.2.1/")  # URL dùng IP
        settings = SimpleNamespace(  # Cấu hình giả
            phishing_risk_medium=3, phishing_risk_high=5, phishing_risk_critical=7,  # các ngưỡng thấp
            phishing_rule_points={"ip_address": 7},  # đổi điểm của luật IP
        )
        indicators, assessment = score_phishing_rules(features, settings)  # Chấm điểm
        self.assertEqual(assessment.score, sum(item.points for item in indicators))  # Tổng điểm bằng tổng các dấu hiệu
        self.assertEqual(assessment.risk_level, "CRITICAL")  # Phải ở mức nghiêm trọng
        self.assertEqual(assessment.thresholds["critical"], 7)  # Phải dùng ngưỡng đã chỉnh

    def test_forms_metadata_never_contains_entered_values(self):  # Test: thông tin form không chứa dữ liệu bí mật
        features = extract("https://portal.example/", dom={  # Trang có form
            "forms": [{"action": "https://collect.example/post?token=FORM_SECRET", "has_password": True,  # form gửi ra ngoài, URL có bí mật
                       "has_email": True, "has_sensitive_field": True, "inputs": 3}],  # có email và ô nhạy cảm
        })
        serialized = repr(features)  # Đổi toàn bộ đặc trưng thành chữ
        self.assertNotIn("FORM_SECRET", serialized)  # Bí mật không được xuất hiện
        self.assertEqual(features["behavior_features"]["external_form_count"], 1)  # Phải đếm được 1 form gửi ra ngoài
        self.assertEqual(features["content_features"]["forms"][0]["action_origin"], "https://collect.example/")  # Chỉ giữ phần gốc của địa chỉ đích

    def test_url_query_and_user_info_are_removed_from_adapter_input(self):  # Test: bỏ tham số và thông tin đăng nhập trong URL
        prepared = prepare_phishing_input(PhishingRequest(  # Chuẩn bị đầu vào
            url="https://user:URL_SECRET@example.com/private/path?token=QUERY_SECRET&next=x",  # URL có mật khẩu và token
        ))
        features = extract_phishing_features(prepared)  # Tách đặc trưng
        serialized = repr(features) + repr(prepared)  # Đổi mọi dữ liệu thành chữ
        self.assertNotIn("URL_SECRET", serialized)  # Mật khẩu không được xuất hiện
        self.assertNotIn("QUERY_SECRET", serialized)  # Token không được xuất hiện
        self.assertEqual(features["url"], "https://example.com/")  # URL chỉ còn phần gốc
        self.assertEqual(features["url_features"]["query_parameter_count"], 2)  # Vẫn đếm được 2 tham số
        self.assertTrue(features["url_features"]["has_url_credentials"])  # Vẫn ghi nhận URL có thông tin đăng nhập

    def test_empty_and_bounded_inputs(self):  # Test: đầu vào rỗng và quá lớn
        features = extract("https://example.com/")  # Trang không có nội dung
        self.assertEqual(features["content_features"]["text_length"], 0)  # Độ dài chữ phải bằng 0
        with self.assertRaises(ValueError):  # Phải báo lỗi
            prepare_phishing_input(PhishingRequest(url="javascript:alert(1)"))  # khi URL dạng javascript:
        with self.assertRaises(ValueError):  # Phải báo lỗi
            PhishingRequest(url="https://example.com", content="x" * 20_001)  # khi nội dung quá 20.000 ký tự


class PhishingPipelineTests(unittest.IsolatedAsyncioTestCase):  # Nhóm test toàn bộ quy trình
    async def test_missing_model_keeps_scores_null_and_exposes_heuristic(self):  # Test: thiếu mô hình thì điểm để trống nhưng vẫn có đánh giá theo luật
        with patch("services.pipelines.phishing.get_phishing_adapter", return_value=MissingModelAdapter()):  # Dùng mô hình giả "chưa cấu hình"
            result = await analyze_phishing_pipeline(PhishingRequest(  # Chạy phân tích
                url="https://example.com/", content="Please verify your account and enter OTP."  # nội dung có từ khóa đáng ngờ
            ))
        self.assertEqual(result.status, PipelineStatus.MODEL_NOT_CONFIGURED)  # Trạng thái phải là chưa cấu hình
        self.assertIsNone(result.classification)  # Không có nhãn
        self.assertIsNone(result.overall_score)  # Không có điểm mô hình
        self.assertIsNotNone(result.heuristic_analysis)  # Vẫn phải có đánh giá theo luật
        self.assertFalse(result.heuristic_analysis.is_probability)  # Phải ghi rõ không phải xác suất
        self.assertGreater(result.heuristic_analysis.score, 0)  # Điểm luật phải lớn hơn 0

    async def test_adapter_error_preserves_heuristic_but_no_model_score(self):  # Test: mô hình lỗi vẫn giữ đánh giá theo luật
        with patch("services.pipelines.phishing.get_phishing_adapter", return_value=BrokenModelAdapter()):  # Dùng mô hình giả "bị hỏng"
            result = await analyze_phishing_pipeline(PhishingRequest(url="https://example.com/"))  # Chạy phân tích
        self.assertEqual(result.status, PipelineStatus.MODEL_ERROR)  # Trạng thái phải là lỗi mô hình
        self.assertIsNone(result.overall_score)  # Không có điểm mô hình
        self.assertIsNone(result.url_score)  # Không có điểm URL
        self.assertEqual(result.signals, [])  # Không có tín hiệu
        self.assertEqual(result.xai.factors, [])  # Không có yếu tố giải thích
        self.assertIsNotNone(result.heuristic_analysis)  # Vẫn phải có đánh giá theo luật
        self.assertIn("adapter unavailable", result.error)  # Lời nhắn lỗi phải được giữ

    async def test_model_and_heuristic_scores_stay_separate(self):  # Test: điểm mô hình và điểm luật tách riêng
        with patch("services.pipelines.phishing.get_phishing_adapter", return_value=CompletedModelAdapter()):  # Dùng mô hình giả "chạy tốt"
            result = await analyze_phishing_pipeline(PhishingRequest(  # Chạy phân tích
                url="https://example.com/", content="Please verify your account and enter OTP."  # nội dung có từ khóa đáng ngờ
            ))
        self.assertEqual(result.status, PipelineStatus.COMPLETED)  # Trạng thái phải là hoàn thành
        self.assertEqual(result.overall_score, 86.0)  # backward-compatible model score alias
        self.assertEqual(result.model_prediction_score, 86.0)  # Điểm mô hình phải là 86
        self.assertIsNone(result.calibrated_risk_score)  # Không tạo điểm rủi ro chung
        self.assertIsNone(result.final_risk_assessment)  # Không tạo đánh giá cuối cùng
        self.assertNotEqual(result.heuristic_analysis.score, result.model_prediction_score)  # Hai điểm phải khác nhau

    async def test_explicit_mock_does_not_appear_as_a_model_score(self):  # Test: kết quả giả lập không được tính là điểm mô hình
        with patch("services.pipelines.phishing.get_phishing_adapter", return_value=MockModelAdapter()):  # Dùng mô hình giả lập
            result = await analyze_phishing_pipeline(PhishingRequest(url="https://example.com/"))  # Chạy phân tích
        self.assertEqual(result.status, PipelineStatus.MOCK)  # Trạng thái phải là giả lập
        self.assertEqual(result.classification, "MOCK")  # Nhãn phải là MOCK
        self.assertIsNone(result.overall_score)  # Không có điểm chung
        self.assertIsNone(result.model_prediction_score)  # Không có điểm mô hình
        self.assertIsNotNone(result.heuristic_analysis)  # Vẫn phải có đánh giá theo luật

    async def test_fusion_ignores_heuristic_only_branch(self):  # Test: fusion không dùng nhánh chỉ có điểm luật
        phishing = FusionBranch(  # Nhánh phishing giả
            status=PipelineStatus.MODEL_NOT_CONFIGURED,  # chưa cấu hình mô hình
            result=NormalizedPrediction(status=PipelineStatus.MODEL_NOT_CONFIGURED, score=None,  # không có điểm mô hình
                                        metadata={"heuristic_score": 99}),  # chỉ có điểm luật 99
        )
        deepfake = FusionBranch(status=PipelineStatus.MODEL_NOT_CONFIGURED,  # Nhánh deepfake giả
                                 result=NormalizedPrediction(status=PipelineStatus.MODEL_NOT_CONFIGURED))  # cũng chưa cấu hình
        fused = FusionEngine().combine(deepfake, phishing)  # Kết hợp
        self.assertEqual(fused.status, PipelineStatus.MODEL_NOT_CONFIGURED)  # Trạng thái chung phải là chưa cấu hình
        self.assertEqual(fused.deepfake["status"], "MODEL_NOT_CONFIGURED")  # Nhánh deepfake giữ trạng thái
        self.assertEqual(fused.phishing["status"], "MODEL_NOT_CONFIGURED")  # Nhánh phishing giữ trạng thái
        self.assertNotIn("combined_score", fused.model_dump())  # Không được có điểm trộn


class PhishingApiIntegrationTests(unittest.TestCase):  # Nhóm test API
    def setUp(self):  # Chạy trước mỗi test
        app = FastAPI()  # Ứng dụng rỗng
        app.include_router(phishing_router)  # Gắn API phishing
        self.client = TestClient(app)  # Tạo công cụ gọi API

    def test_endpoint_returns_features_without_model_verdict_or_url_secrets(self):  # Test: trả về đặc trưng nhưng không có kết luận hay bí mật
        with patch("services.pipelines.phishing.get_phishing_adapter", return_value=MissingModelAdapter()), \
             patch.object(socket, "create_connection", side_effect=AssertionError("backend must not fetch URLs")):  # chặn kết nối mạng: backend không được tự mở URL
            response = self.client.post("/api/v1/phishing/analyze", json={  # Gọi API
                "url": "https://example.com/path?token=API_SECRET",  # URL có chứa bí mật
                "content": "Sign in to verify your account.",  # Nội dung trang
            })
        self.assertEqual(response.status_code, 200)  # Phải trả mã 200
        payload = response.json()  # Đọc JSON
        self.assertEqual(payload["status"], "MODEL_NOT_CONFIGURED")  # Trạng thái phải là chưa cấu hình
        self.assertIsNone(payload["overall_score"])  # Không có điểm chung
        self.assertIsNone(payload["model_prediction_score"])  # Không có điểm mô hình
        self.assertIsNone(payload["calibrated_risk_score"])  # Không có điểm hiệu chỉnh
        self.assertIsNone(payload["final_risk_assessment"])  # Không có đánh giá cuối cùng
        self.assertEqual(payload["heuristic_analysis"]["status"], "HEURISTIC_ONLY")  # Phải có đánh giá theo luật
        self.assertNotIn("API_SECRET", response.text)  # Bí mật không được xuất hiện trong phản hồi
        self.assertEqual(payload["url_analysis"]["scanned_url"], "https://example.com/")  # URL chỉ còn phần gốc

    def test_endpoint_rejects_non_http_schemes(self):  # Test: từ chối URL không phải http/https
        response = self.client.post("/api/v1/phishing/analyze", json={"url": "javascript:alert(1)"})  # Gửi URL dạng javascript:
        self.assertEqual(response.status_code, 422)  # Phải trả lỗi 422


class FakeLinearBundleModel:  # Mô hình tuyến tính giả
    """Minimal pickleable stand-in matching the bundle's Classical logit/contribution interface."""  # Mô tả lớp: bản thay thế nhỏ gọn, lưu được bằng joblib

    def __init__(self, logit_value: float, tag: str) -> None:  # Nhận điểm thô và nhãn
        self.logit_value = float(logit_value)  # Lưu điểm thô
        self.tag = tag  # Lưu nhãn

    def logits(self, records):  # Giả hàm tính logit
        return [self.logit_value for _ in records]  # Mọi bản ghi đều có cùng điểm

    def contributions(self, records, top: int = 8):  # Giả hàm tính mức đóng góp
        return {  # Trả về
            "method": "exact linear raw-logit contributions",  # tên phương pháp
            "features": [{"feature": f"word:{self.tag}", "contribution": self.logit_value}],  # một đặc trưng
        }


class PhishingModelRoutingTests(unittest.TestCase):  # Nhóm test chọn mô hình phishing
    def _build_temp_bundle(self, root_dir: str, *, include_primary: bool = True) -> "Path":  # Tạo gói mô hình giả trong thư mục tạm
        import hashlib  # hashlib: tính mã băm như SHA-256
        import json  # json: đọc/ghi dữ liệu JSON
        import shutil  # shutil: sao chép/xóa file và thư mục
        from pathlib import Path  # Path: xử lý đường dẫn file/thư mục
        import joblib  # joblib: lưu mô hình

        repo_bundle = Path(__file__).resolve().parents[2] / "modulePhishing" / "bundle"  # Gói mô hình thật trong dự án
        bundle = Path(root_dir) / "bundle"  # Gói mô hình giả
        models_dir = bundle / "models"  # Thư mục chứa mô hình
        models_dir.mkdir(parents=True, exist_ok=True)  # Tạo thư mục
        for fname in ("common.py", "classical.py", "dataset_extract.py", "preprocess.json"):  # Các file cần chép
            shutil.copy2(repo_bundle / fname, bundle / fname)  # chép từ gói thật sang

        joblib.dump(FakeLinearBundleModel(4.0, "std"), models_dir / "tfidf_full.joblib")  # Lưu mô hình giả: bản thường
        joblib.dump(FakeLinearBundleModel(-3.0, "url"), models_dir / "tfidf_url.joblib")  # Lưu mô hình giả: chỉ URL
        if include_primary:  # Nếu muốn có mô hình chính
            joblib.dump(FakeLinearBundleModel(-4.0, "vn6x"), models_dir / "tfidf_full_vn_6x.joblib")  # thì lưu mô hình chính giả

        unit_cal = {"calibrator": {"a": 1.0, "b": 0.0, "method": "positive-slope Platt"}, "threshold": 0.85}  # Hệ số hiệu chỉnh đơn giản: a=1, b=0, ngưỡng 0.85
        runtime = {  # Cấu hình chạy giả
            "dataset_id": "test-cohort",  # Mã tập dữ liệu
            "data_config": json.loads((repo_bundle / "runtime.json").read_text(encoding="utf-8"))["data_config"],  # Dùng cấu hình dữ liệu thật
            "winner": {"kind": "classical", "path": "models/tfidf_full_vn_6x.joblib"},  # Mô hình chính
            "winner_name": "tfidf_full_vn_6x",  # Tên mô hình chính
            "winner_calibration": unit_cal,  # Hiệu chỉnh mô hình chính
            "fallback": {"kind": "classical", "path": "models/tfidf_url.joblib"},  # Mô hình dự phòng
            "fallback_calibration": unit_cal,  # Hiệu chỉnh mô hình dự phòng
            "classifier_options": {  # Các mô hình có thể chọn
                "tfidf_full": {"kind": "classical", "path": "models/tfidf_full.joblib"},  # bản thường
                "tfidf_full_vn_6x": {"kind": "classical", "path": "models/tfidf_full_vn_6x.joblib"},  # bản chính
            },
            "models": {  # Hệ số hiệu chỉnh từng mô hình
                "tfidf_full": unit_cal,  # bản thường
                "tfidf_full_vn_6x": unit_cal,  # bản chính
                "tfidf_url": unit_cal,  # bản chỉ URL
            },
        }
        (bundle / "runtime.json").write_text(json.dumps(runtime), encoding="utf-8")  # Ghi cấu hình chạy

        files = {}  # files: bảng mã băm
        for p in bundle.rglob("*"):  # Duyệt mọi file trong gói
            if p.is_file():  # Chỉ xét file
                rel = p.relative_to(bundle).as_posix()  # đường dẫn tương đối
                files[rel] = hashlib.sha256(p.read_bytes()).hexdigest()  # tính mã băm
        (bundle / "manifest.json").write_text(json.dumps({"files": files}), encoding="utf-8")  # Ghi file manifest
        return Path(root_dir)  # Trả về thư mục

    def test_selected_models_route_page_and_url_inputs(self):  # Test: có HTML dùng mô hình chính, chỉ URL dùng dự phòng
        import tempfile  # tempfile: tạo file/thư mục tạm
        from schemas.model import ScoreType  # Các loại điểm
        from services.model_adapters.phishing import PhishingAdapter  # Lớp cần test

        with tempfile.TemporaryDirectory() as tmpdir:  # Tạo thư mục tạm, tự xóa khi xong
            model_dir = self._build_temp_bundle(tmpdir)  # Tạo gói mô hình giả
            with patch("services.model_adapters.phishing.get_settings", return_value=SimpleNamespace(  # Thay cấu hình
                phishing_model_dir=model_dir, phishing_model_version="phishing-unconfigured", mock_adapters=False,  # trỏ tới gói giả
            )):
                adapter = PhishingAdapter()  # Tạo bộ chuyển đổi
                with patch.object(adapter, "_load_verified_joblib", wraps=adapter._load_verified_joblib) as load:  # Theo dõi hàm nạp mô hình
                    info = adapter.load_model()  # Nạp
                self.assertTrue(info.loaded, info.error)  # Phải nạp được
                self.assertEqual([call.args[2] for call in load.call_args_list], ["tfidf_full_vn_6x", "tfidf_url"])  # Phải nạp đúng hai mô hình theo thứ tự

                url = "https://example.org/"  # URL mẫu
                html = "<html><body><h1>Hello</h1><p>Example page.</p></body></html>"  # HTML mẫu
                page_pred = adapter.predict({"_runtime_context": {"url": url, "html": html}})  # Dự đoán có HTML
                self.assertEqual(page_pred.status, PipelineStatus.COMPLETED)  # Phải hoàn thành
                self.assertEqual(page_pred.classification, "LEGITIMATE")  # Nhãn phải là LEGITIMATE vì điểm âm
                self.assertEqual(page_pred.score_type, ScoreType.CALIBRATED_PROBABILITY)  # Loại điểm: xác suất đã hiệu chỉnh
                self.assertEqual(page_pred.metadata["route"], "tfidf_full_vn_6x")  # Phải đi đường mô hình chính
                self.assertEqual(page_pred.metadata["model_kind"], "tfidf_full_vn_6x")  # Phải dùng mô hình chính

                for fallback_html in (None, " ", "x" * 1_000_001):  # Ba trường hợp HTML không dùng được: không có, rỗng, quá dài
                    with self.subTest(html_length=len(fallback_html or "")):  # Tách riêng để biết trường hợp nào sai
                        url_pred = adapter.predict({"_runtime_context": {"url": url, "html": fallback_html}})  # Dự đoán
                        self.assertEqual(url_pred.status, PipelineStatus.COMPLETED)  # Phải hoàn thành
                        self.assertEqual(url_pred.metadata["route"], "url_fallback")  # Phải đi đường dự phòng
                        self.assertEqual(url_pred.metadata["model_kind"], "tfidf_url")  # Phải dùng mô hình chỉ URL
                        self.assertEqual(url_pred.score_type, ScoreType.CALIBRATED_PROBABILITY)  # Loại điểm: xác suất đã hiệu chỉnh

    def test_missing_primary_artifact_does_not_load_alternate_model(self):  # Test: thiếu mô hình chính thì không tự lấy mô hình khác thay
        import tempfile  # tempfile: tạo file/thư mục tạm
        from services.model_adapters.phishing import PhishingAdapter  # Lớp cần test

        with tempfile.TemporaryDirectory() as tmpdir:  # Tạo thư mục tạm, tự xóa khi xong
            model_dir = self._build_temp_bundle(tmpdir, include_primary=False)  # Tạo gói giả nhưng thiếu mô hình chính
            with patch("services.model_adapters.phishing.get_settings", return_value=SimpleNamespace(  # Thay cấu hình
                phishing_model_dir=model_dir, phishing_model_version="phishing-unconfigured", mock_adapters=False,  # trỏ tới gói giả
            )):
                adapter = PhishingAdapter()  # Tạo bộ chuyển đổi
                info = adapter.load_model()  # Thử nạp
                self.assertFalse(info.loaded)  # Phải nạp thất bại
                self.assertIn("tfidf_full_vn_6x.joblib", info.error)  # Lỗi phải nêu tên file bị thiếu


if __name__ == "__main__":  # Chỉ chạy khi file được gọi trực tiếp
    unittest.main()  # Chạy toàn bộ test trong file
