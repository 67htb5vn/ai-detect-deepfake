"""XAI normalization and branch-status orchestration tests."""  # Mô tả file: test phần giải thích và phần gộp trạng thái hai nhánh
import unittest  # unittest: khung kiểm thử có sẵn của Python
from unittest.mock import AsyncMock, patch  # AsyncMock: giả hàm bất đồng bộ; patch: thay tạm đối tượng

from schemas.model import FusionBranch, NormalizedPrediction, PipelineStatus, ScoreType  # Các khuôn kết quả
from services.explanation_aggregation import normalize_model_explanation, rule_indicators_to_explanation  # Hàm chuẩn hóa phần giải thích
from services.fusion_engine import FusionEngine  # Bộ kết hợp hai nhánh
from services.pipelines.phishing import _model_explanations  # Hàm đổi giải thích sang tín hiệu kiểu cũ
from services.pipelines.phishing_heuristics import score_phishing_rules  # Hàm chấm điểm theo luật
from services.pipelines.phishing_features import extract_phishing_features  # Hàm tách đặc trưng
from services.pipelines.phishing import prepare_phishing_input  # Hàm kiểm tra đầu vào
from schemas.phishing import PhishingRequest  # Khuôn yêu cầu phishing


def branch(status, score=None, score_type=None, response=None):  # Hàm tạo nhanh một nhánh để test
    result = None  # Mặc định không có kết quả
    if status in (PipelineStatus.COMPLETED, PipelineStatus.MOCK):  # Chỉ hai trạng thái này mới có kết quả
        result = NormalizedPrediction(  # tạo kết quả
            status=status, score=score, score_type=score_type,  # trạng thái, điểm, loại điểm
            metadata={"response": response or {}},  # phản hồi gốc
        )
    return FusionBranch(status=status, result=result)  # Trả về nhánh


class ExplanationNormalizationTests(unittest.TestCase):  # Nhóm test chuẩn hóa phần giải thích
    def test_model_missing_and_empty_explanations_are_explicit(self):  # Test: thiếu mô hình và thiếu giải thích phải báo rõ
        missing = normalize_model_explanation([], PipelineStatus.MODEL_NOT_CONFIGURED, "TEST")  # Trường hợp mô hình chưa cấu hình
        empty = normalize_model_explanation([], PipelineStatus.COMPLETED, "TEST")  # Trường hợp mô hình xong nhưng không có giải thích
        self.assertEqual(missing.status, "MODEL_NOT_CONFIGURED")  # Phải báo chưa cấu hình
        self.assertEqual(empty.status, "NOT_AVAILABLE")  # Phải báo không có giải thích
        self.assertEqual(empty.items, [])  # Danh sách mục phải rỗng

    def test_only_safe_adapter_supplied_evidence_is_normalized(self):  # Test: chỉ giữ bằng chứng an toàn
        bundle = normalize_model_explanation([  # Đưa vào ba mục
            {"name": "face texture", "evidence": ["Texture attribution: https://example.test/private?q=secret"]},  # Mục 1: có URL chứa bí mật
            {"name": "private field", "evidence": ["Contact user@example.test"]},  # Mục 2: có email
            {"name": "contribution without evidence", "contribution": 0.9},  # Mục 3: không có bằng chứng
        ], PipelineStatus.COMPLETED, "DEEPFAKE_MODEL")  # Trạng thái mô hình: hoàn thành
        self.assertEqual(bundle.status, "PARTIAL")  # Phải là "một phần" vì có mục bị loại
        self.assertEqual(len(bundle.items), 1)  # Chỉ còn một mục
        self.assertIn("https://example.test/", bundle.items[0].evidence[0])  # URL chỉ còn phần gốc
        self.assertNotIn("private", bundle.items[0].evidence[0])  # Phần riêng tư phải bị bỏ
        self.assertIsNone(bundle.items[0].contribution)  # Không tự bịa mức đóng góp

    def test_phishing_rule_explanations_stay_separate_from_model_xai(self):  # Test: giải thích của luật tách riêng với của mô hình
        features = extract_phishing_features(prepare_phishing_input(  # Tách đặc trưng từ một URL
            PhishingRequest(url="http://192.0.2.4/verify")  # URL dùng địa chỉ IP
        ))
        indicators, _ = score_phishing_rules(features, type("S", (), {  # Chấm điểm với cấu hình giả
            "phishing_risk_medium": 20, "phishing_risk_high": 40, "phishing_risk_critical": 70,  # các ngưỡng
            "phishing_rule_points": {"ip_address": 15, "keyword_verification": 7},  # điểm của hai luật
        })())
        rule_bundle = rule_indicators_to_explanation(indicators)  # Đổi sang phần giải thích của luật
        model_bundle = normalize_model_explanation([], PipelineStatus.MODEL_NOT_CONFIGURED, "PHISHING_MODEL")  # Phần giải thích của mô hình khi chưa cấu hình
        self.assertEqual(rule_bundle.status, "AVAILABLE")  # Phần luật phải có
        self.assertTrue(all(item.explanation_type == "heuristic_rule" for item in rule_bundle.items))  # Mọi mục phải là kiểu luật
        self.assertEqual(model_bundle.status, "MODEL_NOT_CONFIGURED")  # Phần mô hình phải báo chưa cấu hình

    def test_phishing_does_not_invent_default_contributions(self):  # Test: không tự bịa mức đóng góp
        from services.explanation_aggregation import ExplanationBundle, ExplanationItem, ExplanationStatus  # Nhập các khuôn giải thích
        bundle = ExplanationBundle(status=ExplanationStatus.AVAILABLE, items=[  # Tạo gói giải thích
            ExplanationItem(id="x", name="feature", source="PHISHING_MODEL",  # một mục không có mức đóng góp
                            explanation_type="feature", evidence=["adapter evidence"]),  # chỉ có bằng chứng
        ])
        signals, factors = _model_explanations(bundle)  # Đổi sang kiểu cũ
        self.assertEqual(signals, [])  # Không được tạo tín hiệu
        self.assertEqual(factors, [])  # Không được tạo yếu tố


class DeepfakeXaiPipelineTests(unittest.IsolatedAsyncioTestCase):  # Nhóm test bất đồng bộ cho video
    async def test_mock_video_frames_keep_timestamps_without_exposing_mock_scores(self):  # Test: giữ thời điểm khung hình nhưng không lộ điểm giả lập
        import numpy as np  # numpy: tạo ảnh giả
        from schemas.deepfake import VideoAnalysisRequest, VideoFrameRequest  # Khuôn yêu cầu video
        from services.deepfake_service import analyze_video_frames  # Hàm cần test

        class MockAdapter:  # Mô hình giả
            def predict(self, image):  # Hàm dự đoán giả
                return NormalizedPrediction(  # Trả về kết quả giả lập
                    status=PipelineStatus.MOCK, classification="MOCK", score=91,  # trạng thái MOCK, điểm 91
                    score_type=ScoreType.MOCK, metadata={"mock": True},  # loại điểm giả lập
                )

        request = VideoAnalysisRequest(  # Tạo yêu cầu video
            url="https://video.example/", id="video-1", src="https://video.example/media",  # URL, mã và địa chỉ video
            session_id="a" * 16, duration_seconds=10, segment_start_seconds=1,  # mã phiên, độ dài, điểm bắt đầu
            segment_end_seconds=9,  # điểm kết thúc
            frames=[VideoFrameRequest(timestamp_seconds=value, data_url="data:image/png;base64," + "A" * 40)  # Các khung hình giả
                    for value in (1.5, 4.0, 8.5)],  # ở ba thời điểm
        )
        with patch("services.deepfake_service.download_image", new=AsyncMock(return_value=np.zeros((4, 4, 3)))), \
             patch("services.deepfake_service.get_deepfake_adapter", return_value=MockAdapter()):  # và thay hàm lấy mô hình bằng bản giả
            result = await analyze_video_frames(request)  # Chạy phân tích
        self.assertEqual(result.status, PipelineStatus.MOCK)  # Trạng thái phải là giả lập
        self.assertIsNone(result.overall_score)  # Không được có điểm chung
        self.assertEqual(result.items[0].frame_findings[1].timestamp_seconds, 4.0)  # Thời điểm khung hình thứ hai phải đúng
        self.assertTrue(all(frame.score is None for frame in result.items[0].frame_findings))  # Mọi khung hình đều không có điểm
        self.assertEqual(result.explanation.status, "NOT_AVAILABLE")  # Không có phần giải thích


class FusionEngineTests(unittest.TestCase):  # Nhóm test gộp trạng thái
    def setUp(self):  # Chạy trước mỗi test
        self.deepfake = branch(PipelineStatus.COMPLETED, 84, ScoreType.MODEL_SCORE_UNCALIBRATED)  # Nhánh deepfake hoàn thành, 84 điểm
        self.phishing = branch(PipelineStatus.COMPLETED, 15, ScoreType.MODEL_SCORE_UNCALIBRATED)  # Nhánh phishing hoàn thành, 15 điểm

    def test_completed_branches_remain_separate(self):  # Test: hai nhánh xong vẫn giữ riêng
        result = FusionEngine().combine(self.deepfake, self.phishing)  # Kết hợp
        self.assertEqual(result.status, PipelineStatus.COMPLETED)  # Trạng thái chung phải là hoàn thành
        self.assertEqual(result.branches, {"deepfake": "COMPLETED", "phishing": "COMPLETED"})  # Phải lưu trạng thái từng nhánh
        self.assertEqual(result.deepfake["result"]["score"], 84)  # Điểm deepfake giữ nguyên
        self.assertEqual(result.phishing["result"]["score"], 15)  # Điểm phishing giữ nguyên
        self.assertNotIn("combined_score", result.model_dump())  # Không được có điểm trộn
        self.assertNotIn("risk_level", result.model_dump())  # Không được có mức rủi ro trộn

    def test_missing_branch_is_partial_and_stays_missing(self):  # Test: thiếu một nhánh thì chỉ xong một phần
        missing = branch(PipelineStatus.MODEL_NOT_CONFIGURED)  # Nhánh chưa cấu hình
        result = FusionEngine().combine(self.deepfake, missing)  # Kết hợp
        self.assertEqual(result.status, PipelineStatus.PARTIAL)  # Trạng thái chung phải là một phần
        self.assertEqual(result.deepfake["status"], "COMPLETED")  # Nhánh deepfake vẫn hoàn thành
        self.assertEqual(result.phishing["status"], "MODEL_NOT_CONFIGURED")  # Nhánh phishing vẫn báo chưa cấu hình
        self.assertIsNone(result.phishing["result"])  # Không được bịa kết quả
        self.assertNotIn("combined_score", result.model_dump())  # Không được có điểm trộn

    def test_operational_statuses_are_preserved(self):  # Test: các tổ hợp trạng thái
        cases = [  # Bảng: trạng thái hai nhánh và kết quả mong đợi
            ((PipelineStatus.NO_DATA, PipelineStatus.NO_DATA), PipelineStatus.NO_DATA),  # Cả hai không có dữ liệu
            ((PipelineStatus.MODEL_NOT_CONFIGURED, PipelineStatus.MODEL_NOT_CONFIGURED),  # Cả hai chưa cấu hình
             PipelineStatus.MODEL_NOT_CONFIGURED),  # kết quả: chưa cấu hình
            ((PipelineStatus.MODEL_ERROR, PipelineStatus.NO_DATA), PipelineStatus.MODEL_ERROR),  # Lỗi mô hình được ưu tiên
            ((PipelineStatus.PROCESSING, PipelineStatus.MODEL_NOT_CONFIGURED), PipelineStatus.PROCESSING),  # Đang xử lý được ưu tiên
            ((PipelineStatus.CANCELLED, PipelineStatus.MODEL_NOT_CONFIGURED), PipelineStatus.CANCELLED),  # Bị hủy được ưu tiên hơn chưa cấu hình
            ((PipelineStatus.MOCK, PipelineStatus.MODEL_NOT_CONFIGURED), PipelineStatus.MOCK),  # Giả lập được ưu tiên hơn chưa cấu hình
        ]
        for statuses, expected in cases:  # Duyệt từng trường hợp
            with self.subTest(statuses=statuses):  # Tách riêng để biết trường hợp nào sai
                result = FusionEngine().combine(branch(statuses[0]), branch(statuses[1]))  # Kết hợp
                self.assertEqual(result.status, expected)  # So với kết quả mong đợi
                self.assertNotIn("combined_score", result.model_dump())  # Không được có điểm trộn


class MediaRelationGuardTests(unittest.TestCase):  # Nhóm test quan hệ ảnh-trang
    def test_generic_placeholder_alt_does_not_escalate_to_strong_structural_convergence(self):  # Test: alt chung chung không được nâng lên mức mạnh
        import asyncio  # asyncio: chạy hàm bất đồng bộ
        from services.media_relation import fuse_multimodal_evidence, inspect_media_relations  # Hai hàm cần test

        phishing = {"classification": "PHISHING", "status": "COMPLETED", "heuristic_analysis": {}}  # Kết quả phishing giả
        deepfake = {"items": [{"id": "img_0", "status": "COMPLETED", "classification": "DEEPFAKE", "deepfake_score": 92.0}]}  # Kết quả deepfake giả
        generic_media = [{  # Ảnh có alt chung chung
            "id": "img_0", "dom_relation": "SAME_SEMANTIC_CONTAINER",  # chung khối nội dung với nút
            "context_source": "ALT", "context_text": "image",  # alt chỉ là "image"
            "action_text": "Đăng nhập ngay", "dom_container_type": "figure",  # nút "Đăng nhập ngay"
        }]
        rel_generic = asyncio.run(inspect_media_relations(generic_media, deepfake))  # Xác định quan hệ
        fused_generic = fuse_multimodal_evidence(phishing, deepfake, rel_generic)  # Kết hợp bằng chứng
        self.assertEqual(fused_generic["media_evidence"][0]["relation_strength"], "MODERATE")  # Quan hệ chỉ ở mức vừa
        self.assertEqual(fused_generic["decision"], "REVIEW_RELATIONAL_SUPPORT")  # Kết luận: cần xem xét

        meaningful_media = [{**generic_media[0], "context_text": "Ảnh đại diện xác thực tài khoản"}]  # Ảnh có alt mang ý nghĩa
        rel_meaningful = asyncio.run(inspect_media_relations(meaningful_media, deepfake))  # Xác định quan hệ
        fused_meaningful = fuse_multimodal_evidence(phishing, deepfake, rel_meaningful)  # Kết hợp bằng chứng
        self.assertEqual(fused_meaningful["media_evidence"][0]["relation_strength"], "STRONG")  # Quan hệ phải ở mức mạnh
        self.assertEqual(fused_meaningful["decision"], "STRUCTURAL_CONVERGENCE")  # Kết luận: bằng chứng hội tụ


if __name__ == "__main__":  # Chỉ chạy khi file được gọi trực tiếp
    unittest.main()  # Chạy toàn bộ test trong file
