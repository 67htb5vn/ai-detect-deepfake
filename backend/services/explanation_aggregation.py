"""Normalize only adapter-supplied XAI and evidence-backed rule explanations."""  # Mô tả file: chuẩn hóa phần giải thích, chỉ giữ mục có bằng chứng thật
from __future__ import annotations  # Cho phép viết gợi ý kiểu dữ liệu theo cú pháp mới

import math  # math: các hàm toán học
import re  # re: biểu thức chính quy (tìm mẫu trong chuỗi)
from typing import Any  # Any: gợi ý kiểu "bất kỳ"
from urllib.parse import urlsplit  # urlsplit: tách URL thành từng phần

from schemas.explanations import ExplanationBundle, ExplanationItem, ExplanationStatus  # Các khuôn dữ liệu giải thích
from schemas.model import PipelineStatus  # Các trạng thái xử lý

_MAX_TEXT = 300  # Cắt chữ dài quá 300 ký tự
_EMAIL_OR_LONG_SECRET = re.compile(r"(?:[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|(?<!\d)\d{7,}(?!\d)|(?:token|password|otp|secret)\s*[:=]\s*\S+)", re.I)  # Mẫu tìm thông tin riêng tư: email, dãy từ 7 chữ số, token, mật khẩu, OTP
_URL = re.compile(r"https?://[^\s<>\"']+", re.I)  # Mẫu tìm URL


def _safe_text(value: Any) -> str | None:  # Làm sạch chữ trước khi trả cho người dùng
    if not isinstance(value, str):  # Không phải chuỗi
        return None  # thì bỏ
    text = " ".join(value.split())[:_MAX_TEXT]  # Gom khoảng trắng và cắt độ dài
    if not text or _EMAIL_OR_LONG_SECRET.search(text):  # Rỗng hoặc chứa thông tin riêng tư
        return None  # thì bỏ
    def origin_only(match: re.Match) -> str:  # Hàm con: chỉ giữ phần gốc của URL
        try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
            parts = urlsplit(match.group(0))  # Tách URL
            return f"{parts.scheme}://{parts.netloc}/" if parts.netloc else "[URL omitted]"  # Giữ lại giao thức và tên miền, bỏ phần còn lại
        except ValueError:  # URL sai định dạng
            return "[URL omitted]"  # thì thay bằng chữ báo đã lược bỏ
    text = _URL.sub(origin_only, text)  # Thay mọi URL trong chữ bằng bản rút gọn
    return text  # Trả về chữ đã làm sạch


def _safe_feature_value(value: Any) -> str | float | int | bool | None:  # Làm sạch giá trị đặc trưng
    if isinstance(value, bool):  # Kiểu đúng/sai
        return value  # giữ nguyên
    if isinstance(value, int):  # Số nguyên
        return value if abs(value) <= 1_000_000 else None  # giữ nếu không quá lớn
    if isinstance(value, float):  # Số thực
        return value if math.isfinite(value) else None  # giữ nếu là số hữu hạn (không phải vô cực/NaN)
    return _safe_text(value)  # Còn lại xử lý như chữ


def _finite_number(value: Any) -> float | None:  # Đổi sang số thực hợp lệ, không được thì None
    try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
        number = float(value)  # Thử đổi sang số thực
        return number if math.isfinite(number) else None  # Chỉ nhận số hữu hạn
    except (TypeError, ValueError, OverflowError):  # Không đổi được
        return None  # trả về None


def normalize_model_explanation(  # Chuẩn hóa phần giải thích của mô hình
    entries: Any,  # entries: các mục giải thích thô
    pipeline_status: PipelineStatus,  # pipeline_status: trạng thái chạy mô hình
    source: str,  # source: nguồn giải thích
    method: str | None = None,  # method: phương pháp giải thích
    scope: str | None = None,  # scope: phạm vi áp dụng (ví dụ mã ảnh)
) -> ExplanationBundle:  # Trả về gói giải thích
    if pipeline_status == PipelineStatus.MODEL_NOT_CONFIGURED:  # Mô hình chưa cấu hình
        return ExplanationBundle(status=ExplanationStatus.MODEL_NOT_CONFIGURED,  # trả về trạng thái tương ứng
                                 message="Model explanation is unavailable because the model is not configured.")  # kèm lời giải thích lý do
    if pipeline_status == PipelineStatus.MODEL_ERROR:  # Mô hình chạy lỗi
        return ExplanationBundle(status=ExplanationStatus.ERROR,  # trả về trạng thái lỗi
                                 message="Model explanation is unavailable because inference failed.")  # kèm lời giải thích lý do
    if pipeline_status != PipelineStatus.COMPLETED:  # Mô hình chưa hoàn thành
        return ExplanationBundle(status=ExplanationStatus.NOT_AVAILABLE,  # trả về trạng thái không có giải thích
                                 message="No completed model prediction is available for explanation.")  # kèm lời giải thích lý do
    if not isinstance(entries, list) or not entries:  # Mô hình không trả mục giải thích nào
        return ExplanationBundle(status=ExplanationStatus.NOT_AVAILABLE,  # trả về trạng thái không có giải thích
                                 message="The model returned no explanation evidence.")  # kèm lời giải thích lý do

    explanations: list[ExplanationItem] = []  # explanations: các mục hợp lệ
    invalid_count = 0  # invalid_count: số mục bị loại
    resolved_method = _safe_text(method)  # Làm sạch tên phương pháp
    for index, item in enumerate(entries):  # Duyệt từng mục kèm số thứ tự
        if not isinstance(item, dict):  # Mục sai định dạng
            invalid_count += 1  # tăng số mục bị loại
            continue  # Bỏ qua, sang vòng lặp kế tiếp
        name = _safe_text(item.get("name") or item.get("title"))  # Lấy tên hoặc tiêu đề
        raw_evidence = item.get("evidence")  # Lấy bằng chứng thô
        if isinstance(raw_evidence, str):  # Bằng chứng là một chuỗi
            evidence_values = [raw_evidence]  # thì đưa vào danh sách một phần tử
        elif isinstance(raw_evidence, list):  # Bằng chứng đã là danh sách
            evidence_values = raw_evidence  # thì dùng luôn
        else:  # Trường hợp còn lại
            evidence_values = []  # không có thì để rỗng
        # A model explanation may itself be an evidence statement. No evidence
        # is inferred from score/classification alone.
        if not evidence_values:  # Nếu không có bằng chứng
            evidence_values = [item.get("message") or item.get("description")]  # thử lấy từ lời nhắn hoặc mô tả
        evidence = [text for raw in evidence_values if (text := _safe_text(raw))]  # Làm sạch từng bằng chứng, bỏ mục không hợp lệ
        if not name or not evidence:  # Thiếu tên hoặc bằng chứng
            invalid_count += 1  # tăng số mục bị loại
            continue  # Bỏ qua, sang vòng lặp kế tiếp

        contribution = _finite_number(item.get("contribution", item.get("weight")))  # Mức đóng góp vào điểm
        direction = item.get("direction")  # Hướng tác động: tăng hay giảm rủi ro
        if contribution is not None and direction == "negative":  # Hướng giảm
            contribution = -abs(contribution)  # thì mức đóng góp mang dấu âm
        elif contribution is not None and direction == "positive":  # Hướng tăng
            contribution = abs(contribution)  # thì mức đóng góp mang dấu dương
        feature_value = _safe_feature_value(item.get("feature_value", item.get("value")))  # Giá trị của đặc trưng
        item_method = _safe_text(item.get("method"))  # Phương pháp ghi trong mục này
        resolved_method = resolved_method or item_method  # Dùng phương pháp chung, không có thì lấy của mục
        timestamp = _finite_number(item.get("timestamp_seconds"))  # Thời điểm trong video, nếu có
        rule_points = item.get("rule_points")  # Điểm luật, nếu có
        if not isinstance(rule_points, int) or isinstance(rule_points, bool) or not 0 <= rule_points <= 100:  # Điểm luật không phải số nguyên 0-100
            rule_points = None  # thì bỏ
        explanations.append(ExplanationItem(  # Tạo mục giải thích đã chuẩn hóa
            id=_safe_text(str(item.get("id") or item.get("code") or "")) or f"{source.lower()}_{index}",  # Mã mục, không có thì tự đặt theo nguồn và số thứ tự
            name=name,  # Tên
            category=_safe_text(item.get("category")),  # Nhóm
            severity=item.get("severity") if item.get("severity") in ("critical", "high", "medium", "low", "info") else None,  # Mức nghiêm trọng, chỉ nhận các giá trị đã biết
            evidence=evidence[:8], source=source,  # Tối đa 8 bằng chứng, kèm nguồn
            explanation_type=_safe_text(item.get("explanation_type") or item.get("type")) or "model_explanation",  # Kiểu giải thích
            feature_value=feature_value,  # Giá trị đặc trưng
            contribution=contribution,  # Mức đóng góp
            contribution_scale=_safe_text(item.get("contribution_scale")),  # Đơn vị của mức đóng góp
            rule_points=rule_points,  # Điểm luật
            recommendation=_safe_text(item.get("recommendation")),  # Lời khuyên
            scope=_safe_text(scope),  # Phạm vi áp dụng
            timestamp_seconds=timestamp if timestamp is not None and timestamp >= 0 else None,  # Thời điểm, chỉ nhận số không âm
        ))
    if not explanations:  # Không còn mục nào hợp lệ
        return ExplanationBundle(status=ExplanationStatus.NOT_AVAILABLE,  # trả về trạng thái không có giải thích
                                 message="The model returned no usable evidence-backed explanations.")  # kèm lời giải thích lý do
    return ExplanationBundle(  # Trả về gói giải thích
        status=ExplanationStatus.PARTIAL if invalid_count else ExplanationStatus.AVAILABLE,  # Có mục bị loại thì là "một phần", ngược lại là "đầy đủ"
        method=resolved_method, items=explanations,  # Phương pháp và các mục
        message="Some adapter explanation entries were omitted because they lacked safe, usable evidence." if invalid_count else None,  # Báo cho người dùng biết nếu có mục bị loại
    )


def rule_indicators_to_explanation(indicators: list[Any]) -> ExplanationBundle:  # Đổi dấu hiệu theo luật thành gói giải thích
    items = [ExplanationItem(  # Tạo một mục cho mỗi dấu hiệu
        id=item.id, name=item.title, category=item.category, severity=item.severity,  # Mã, tên, nhóm, mức nghiêm trọng
        evidence=list(item.evidence), source=f"PHISHING_RULE:{item.source}",  # Bằng chứng và nguồn (ghi rõ là từ luật)
        explanation_type="heuristic_rule", rule_points=item.points,  # Kiểu là luật, kèm điểm luật
        recommendation=item.recommendation,  # Lời khuyên
    ) for item in indicators]  # Làm vậy cho mọi dấu hiệu
    return ExplanationBundle(  # Trả về gói giải thích
        status=ExplanationStatus.AVAILABLE if items else ExplanationStatus.NOT_AVAILABLE,  # Trạng thái tùy theo có dấu hiệu hay không
        method="Transparent provisional rule indicators" if items else None,  # Phương pháp: luật minh bạch, tạm thời
        items=items,  # Các mục
        message=None if items else "No configured heuristic rule matched the observed metadata.",  # Không có dấu hiệu thì báo không luật nào khớp
        limitations=["Rule indicators are heuristic evidence, not a model prediction or probability."],  # Nhắc rằng điểm luật không phải xác suất
    )


def aggregate_explanations(bundles: list[ExplanationBundle]) -> ExplanationBundle:  # Gộp nhiều gói giải thích thành một
    items = [item for bundle in bundles for item in bundle.items]  # Gom tất cả các mục
    available = [bundle for bundle in bundles if bundle.items]  # Các gói có nội dung
    failures = [bundle for bundle in bundles if bundle.status in (ExplanationStatus.ERROR, ExplanationStatus.MODEL_NOT_CONFIGURED)]  # Các gói bị lỗi hoặc chưa cấu hình
    if items and (failures or len(available) < len(bundles)):  # Có mục nhưng có gói lỗi hoặc gói rỗng
        status = ExplanationStatus.PARTIAL  # trạng thái là một phần
    elif items:  # Mọi gói đều có mục
        status = ExplanationStatus.AVAILABLE  # trạng thái là đầy đủ
    elif failures and all(bundle.status == ExplanationStatus.MODEL_NOT_CONFIGURED for bundle in failures):  # Không có mục và mọi lỗi đều do chưa cấu hình
        status = ExplanationStatus.MODEL_NOT_CONFIGURED  # trạng thái là chưa cấu hình
    elif failures and any(bundle.status == ExplanationStatus.ERROR for bundle in failures):  # Có gói bị lỗi
        status = ExplanationStatus.ERROR  # trạng thái là lỗi
    else:  # Trường hợp còn lại
        status = ExplanationStatus.NOT_AVAILABLE  # trạng thái là không có giải thích
    methods = list(dict.fromkeys(bundle.method for bundle in available if bundle.method))  # Các phương pháp đã dùng, bỏ trùng nhưng giữ thứ tự
    limitations = list(dict.fromkeys(limit for bundle in bundles for limit in bundle.limitations))  # Các hạn chế, bỏ trùng nhưng giữ thứ tự
    return ExplanationBundle(  # Trả về gói đã gộp
        status=status, method="; ".join(methods) if methods else None,  # Trạng thái và tên các phương pháp nối bằng dấu chấm phẩy
        items=items[:100], limitations=limitations,  # Tối đa 100 mục, kèm hạn chế
        message="Some branch explanations are unavailable." if status == ExplanationStatus.PARTIAL else None,  # Nhắc nếu có nhánh thiếu giải thích
    )
