"""Browser payload validation and model-neutral phishing feature extraction."""  # Mô tả file: kiểm tra dữ liệu từ extension và chạy toàn bộ phần phishing
from __future__ import annotations  # Cho phép viết gợi ý kiểu dữ liệu theo cú pháp mới

import ipaddress  # ipaddress: xử lý địa chỉ IP
import re  # re: biểu thức chính quy (tìm mẫu trong chuỗi)
import time  # time: đo thời gian
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit  # Các hàm tách, ghép và mã hóa URL

from schemas.model import NormalizedPrediction, PipelineStatus  # Khuôn kết quả và trạng thái
from schemas.model import ScoreType  # Các loại điểm
from schemas.explanations import ExplanationBundle, ExplanationStatus  # Khuôn phần giải thích
from schemas.phishing import (  # Nhập các khuôn dữ liệu phishing
    PhishingRequest, PhishingResponse, PhishingSignal, URLAnalysis,  # Khuôn yêu cầu, phản hồi, tín hiệu, phân tích URL
    XAIResult, XAIFactor,  # Khuôn yếu tố giải thích
)
from services.model_adapters.registry import get_phishing_adapter  # Lấy bộ chuyển đổi mô hình phishing
from services.pipelines.phishing_features import extract_phishing_features  # Hàm tách đặc trưng
from services.pipelines.phishing_heuristics import score_phishing_rules  # Hàm chấm điểm theo luật
from services.explanation_aggregation import normalize_model_explanation, rule_indicators_to_explanation  # Hàm chuẩn hóa phần giải thích

MAX_URL_LENGTH = 4096  # URL tối đa 4096 ký tự
MAX_PAGE_TEXT = 20_000  # Chữ trên trang tối đa 20.000 ký tự
MAX_FORMS = 100  # Xét tối đa 100 form
MAX_LINKS = 500  # Xét tối đa 500 liên kết


def _clamp_int(value, maximum: int, default: int = 0) -> int:  # Đổi sang số nguyên và giữ trong khoảng 0..maximum
    try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
        parsed = int(value)  # Thử đổi sang số nguyên
    except (TypeError, ValueError, OverflowError):  # Không đổi được
        parsed = default  # thì dùng giá trị mặc định
    return max(0, min(maximum, parsed))  # Chặn dưới bằng 0, chặn trên bằng maximum


def _idna_host(host: str) -> str:  # Kiểm tra và chuẩn hóa tên miền
    try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
        ip = ipaddress.ip_address(host)  # Thử hiểu như địa chỉ IP
        return ip.compressed.lower()  # Là IP thì trả về dạng rút gọn
    except ValueError:  # Không phải IP thì xử lý như tên miền
        try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
            ascii_host = host.encode("idna").decode("ascii").lower().rstrip(".")  # Đổi tên miền có dấu sang dạng ASCII
        except UnicodeError as error:  # Không đổi được
            raise ValueError("URL domain is invalid.") from error  # báo lỗi tên miền sai
        labels = ascii_host.split(".")  # Tách theo dấu chấm
        if (not ascii_host or len(ascii_host) > 253 or  # Tên miền rỗng hoặc dài quá 253 ký tự
                any(not label or len(label) > 63 or label.startswith("-") or label.endswith("-") or  # hoặc có phần rỗng, quá 63 ký tự, bắt đầu/kết thúc bằng gạch ngang
                    not re.fullmatch(r"[a-z0-9-]+", label) for label in labels)):  # hoặc chứa ký tự lạ
            raise ValueError("URL domain is invalid.")  # báo lỗi tên miền sai
        if len(labels) == 4 and all(label.isdigit() for label in labels):  # Bốn phần đều là số nhưng không phải IP hợp lệ
            raise ValueError("IPv4 address is invalid.")  # báo lỗi IP sai
        return ascii_host  # Trả về tên miền đã chuẩn hóa


def _origin(parts, host: str) -> str:  # Lấy phần gốc của URL: giao thức + tên miền + cổng
    try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
        port = parts.port  # Lấy số cổng
    except ValueError as error:  # Cổng không hợp lệ
        raise ValueError("URL port is invalid.") from error  # báo lỗi
    is_ipv6 = ":" in host  # Có dấu hai chấm nghĩa là IPv6
    authority_host = f"[{host}]" if is_ipv6 else host  # IPv6 phải đặt trong ngoặc vuông
    default_port = (parts.scheme.lower() == "http" and port == 80) or (parts.scheme.lower() == "https" and port == 443)  # Có phải cổng mặc định không
    authority = authority_host + (f":{port}" if port and not default_port else "")  # Chỉ ghi cổng khi khác mặc định
    return urlunsplit((parts.scheme.lower(), authority, "/", "", ""))  # Ghép lại, bỏ đường dẫn và tham số


def _safe_target(raw: str, base_origin: str) -> tuple[str, str]:  # Rút gọn địa chỉ đích của form/liên kết
    """Return a credential-free origin and ASCII host; never retain action paths/query values."""  # Mô tả hàm: chỉ giữ phần gốc, không giữ đường dẫn hay tham số
    try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
        parts = urlsplit(urljoin(base_origin, str(raw)[:MAX_URL_LENGTH]))  # Ghép với trang gốc rồi tách URL
        raw_host = parts.hostname or ""  # Tên miền thô
        host = _idna_host(raw_host) if raw_host else ""  # Chuẩn hóa tên miền
        if parts.scheme.lower() not in ("http", "https") or not host:  # Không phải http/https hoặc thiếu tên miền
            return "", ""  # trả về rỗng
        return _origin(parts, host), host  # Trả về phần gốc và tên miền
    except (ValueError, UnicodeError):  # URL sai định dạng
        return "", ""  # trả về rỗng


def _provided_metric(metrics: dict, name: str, fallback: int, maximum: int) -> int:  # Lấy số đo do extension gửi, không có thì dùng số tự tính
    return _clamp_int(metrics.get(name, fallback), maximum, fallback)  # Giữ số đo trong khoảng cho phép


def _model_url(request: PhishingRequest, raw_url: str, expected_host: str) -> str:  # Chuẩn bị URL đầy đủ cho mô hình
    """Keep model-relevant URL structure while removing credentials and secrets."""  # Mô tả hàm: giữ cấu trúc URL nhưng xóa thông tin bí mật
    candidate = str(request.model_url or raw_url).strip()  # Ưu tiên model_url, không có thì dùng URL gốc
    parts = urlsplit(candidate if "://" in candidate else f"https://{candidate}")  # Thiếu giao thức thì thêm https://
    host = _idna_host(parts.hostname or "")  # Chuẩn hóa tên miền
    if parts.scheme.lower() not in ("http", "https") or host != expected_host:  # Sai giao thức hoặc khác tên miền đang quét
        raise ValueError("model_url must use HTTP(S) and match the scanned page host.")  # báo lỗi
    try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
        port = parts.port  # Lấy số cổng
    except ValueError as error:  # Cổng không hợp lệ
        raise ValueError("model_url port is invalid.") from error  # báo lỗi
    authority_host = f"[{host}]" if ":" in host else host  # IPv6 phải đặt trong ngoặc vuông
    default_port = (parts.scheme.lower() == "http" and port == 80) or (parts.scheme.lower() == "https" and port == 443)  # Có phải cổng mặc định không
    authority = authority_host + (f":{port}" if port and not default_port else "")  # Ghép tên miền và cổng
    sensitive = re.compile(r"(?:token|session|auth|pass|email|phone|otp|secret|api.?key|access.?key|user.?id|verification|code)", re.I)  # Mẫu tìm tên tham số nhạy cảm: token, mật khẩu, email, OTP...
    query = [(key, "[redacted]" if sensitive.search(key) else value)  # Giá trị của tham số nhạy cảm bị thay bằng [redacted]
             for key, value in parse_qsl(parts.query, keep_blank_values=True, max_num_fields=256)]  # duyệt mọi tham số trong URL
    return urlunsplit((parts.scheme.lower(), authority, parts.path or "/", urlencode(query, doseq=True), ""))  # Ghép lại URL đã làm sạch


def prepare_phishing_input(request: PhishingRequest) -> dict:  # Kiểm tra và rút gọn dữ liệu từ trình duyệt
    """Validate and reduce browser input; query/path/user-info values never reach adapters."""  # Mô tả hàm: đường dẫn và tham số gốc không đưa vào nhóm đặc trưng
    raw_url = request.url.strip()  # Bỏ khoảng trắng hai đầu
    if not raw_url or len(raw_url) > MAX_URL_LENGTH:  # URL rỗng hoặc quá dài
        raise ValueError(f"URL must contain 1 to {MAX_URL_LENGTH} characters.")  # báo lỗi
    if any(ord(char) < 32 for char in raw_url):  # Có ký tự điều khiển
        raise ValueError("URL contains control characters.")  # báo lỗi
    parts = urlsplit(raw_url if "://" in raw_url else f"https://{raw_url}")  # Thiếu giao thức thì thêm https://
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:  # Không phải http/https hoặc thiếu tên miền
        raise ValueError("URL must be a valid HTTP or HTTPS address.")  # báo lỗi
    try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
        original_host = parts.hostname  # Giữ tên miền gốc (có thể có dấu)
        host = _idna_host(original_host)  # Chuẩn hóa tên miền
        parts.port  # validation only; malformed ports raise ValueError
    except (UnicodeError, ValueError) as error:  # Tên miền hoặc cổng sai
        raise ValueError("URL domain or port is invalid.") from error  # báo lỗi
    safe_url = _origin(parts, host)  # safe_url: chỉ gồm phần gốc của URL
    dom = request.dom if isinstance(request.dom, dict) else {}  # Lấy đặc trưng DOM
    page_metrics = dom.get("page_url_metrics", {})  # Số đo URL do extension tính
    page_metrics = page_metrics if isinstance(page_metrics, dict) else {}  # Sai kiểu thì thay bằng rỗng

    # Query keys and values are deliberately discarded. Only their count is kept.
    raw_query_count = len([part for part in parts.query.split("&") if part])  # Đếm số tham số trong URL
    query_count = _provided_metric(page_metrics, "query_parameter_count", raw_query_count, 256)  # Ưu tiên số do extension gửi
    raw_path = parts.path or "/"  # Đường dẫn, rỗng thì là "/"
    path_depth = len([segment for segment in raw_path.split("/") if segment])  # Số cấp thư mục
    path_length = len(parts.path)  # Độ dài đường dẫn
    url_length = len(raw_url)  # Độ dài URL
    special_count = sum(not (char.isalnum() or char in ".-:/?&=#%") for char in raw_url)  # Đếm ký tự lạ trong URL
    try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
        ipaddress.ip_address(host)  # Thử hiểu tên miền như địa chỉ IP
        is_ip_address = True  # Đúng là IP
    except ValueError:  # Không phải IP
        is_ip_address = False  # ghi nhận là không

    title = re.sub(r"\s+", " ", str(dom.get("title", ""))).strip()[:500]  # Tiêu đề trang, tối đa 500 ký tự
    content = re.sub(r"\s+", " ", str(request.content or "")).strip()[:MAX_PAGE_TEXT]  # Nội dung chữ, tối đa 20.000 ký tự
    visible_text = re.sub(r"\s+", " ", str(dom.get("page_text", ""))).strip()[:MAX_PAGE_TEXT]  # Chữ nhìn thấy trên trang
    forms = dom.get("forms", [])  # Danh sách form
    links = dom.get("links", [])  # Danh sách liên kết
    normalized_forms = []  # normalized_forms: form đã rút gọn
    for form in forms[:MAX_FORMS] if isinstance(forms, list) else []:  # Duyệt tối đa 100 form
        if not isinstance(form, dict):  # Sai định dạng
            continue  # thì bỏ qua
        action, action_host = _safe_target(str(form.get("action", "")), safe_url)  # Lấy nơi form gửi dữ liệu tới
        normalized_forms.append({  # Lưu thông tin form
            "action_origin": action,  # Phần gốc của địa chỉ đích
            "action_host": action_host,  # Tên miền đích
            "same_origin": bool(action_host and action_host == host),  # Có gửi về đúng trang đang xem không
            "has_password": bool(form.get("has_password")),  # Có ô mật khẩu không
            "has_email": bool(form.get("has_email")),  # Có ô email không
            "has_payment_field": bool(form.get("has_payment_field")),  # Có ô thanh toán không
            "has_sensitive_field": bool(form.get("has_sensitive_field")),  # Có ô nhạy cảm không
            "has_hidden": bool(form.get("has_hidden")),  # Có ô ẩn không
            "input_count": _clamp_int(form.get("inputs", 0), 100),  # Số ô nhập, tối đa 100
        })
    normalized_links = []  # normalized_links: liên kết đã rút gọn
    for link in links[:MAX_LINKS] if isinstance(links, list) else []:  # Duyệt tối đa 500 liên kết
        if not isinstance(link, dict):  # Sai định dạng
            continue  # thì bỏ qua
        _, link_host = _safe_target(str(link.get("href", "")), safe_url)  # Lấy tên miền của liên kết
        query_keys = link.get("query_keys", [])  # Tên các tham số
        normalized_links.append({  # Lưu thông tin liên kết
            "host": link_host,  # Tên miền
            "path_length": _clamp_int(link.get("path_length", 0), 4096),  # Độ dài đường dẫn
            "path_depth": _clamp_int(link.get("path_depth", 0), 128),  # Số cấp thư mục
            "query_key_count": _clamp_int(link.get("query_parameter_count", len(query_keys) if isinstance(query_keys, list) else 0), 20),  # Số tham số
            "text": str(link.get("text", ""))[:120],  # Chữ của liên kết, tối đa 120 ký tự
            "rel": str(link.get("rel", ""))[:80],  # Thuộc tính rel
            "target": str(link.get("target", ""))[:40],  # Thuộc tính target
            "same_origin": bool(link_host and link_host == host),  # Có cùng trang không
        })

    refresh_targets = []  # refresh_targets: nơi trang tự chuyển tới
    for target in dom.get("meta_refresh_targets", [])[:10] if isinstance(dom.get("meta_refresh_targets", []), list) else []:  # Duyệt tối đa 10 địa chỉ
        _, target_host = _safe_target(str(target), safe_url)  # Lấy tên miền đích
        if target_host:  # Nếu hợp lệ
            refresh_targets.append(target_host)  # thì lưu lại

    features = {  # features: các số đo của URL
        "url_length": _provided_metric(page_metrics, "url_length", url_length, MAX_URL_LENGTH),  # Độ dài URL
        "original_url_length": _provided_metric(page_metrics, "url_length", url_length, MAX_URL_LENGTH),  # Độ dài URL gốc
        "domain_length": len(host),  # Độ dài tên miền
        "path_length": _provided_metric(page_metrics, "path_length", path_length, MAX_URL_LENGTH),  # Độ dài đường dẫn
        "path_depth": _provided_metric(page_metrics, "path_depth", path_depth, 128),  # Số cấp thư mục
        "query_parameter_count": query_count,  # Số tham số
        "special_character_count": _provided_metric(page_metrics, "special_character_count", special_count, MAX_URL_LENGTH),  # Số ký tự đặc biệt
        "is_ip_address": is_ip_address,  # Có phải địa chỉ IP không
        "has_at_symbol": "@" in parts.netloc,  # Có ký tự @ không
        "has_url_credentials": parts.username is not None or parts.password is not None,  # Có chứa tên đăng nhập/mật khẩu không
    }
    external_forms = sum(1 for form in normalized_forms if form["action_host"] and form["action_host"] != host)  # Đếm form gửi dữ liệu ra tên miền khác
    external_links = _clamp_int(dom.get("external_links", sum(1 for link in normalized_links if link["host"] and link["host"] != host)), MAX_LINKS)  # Đếm liên kết trỏ ra tên miền khác
    page_query_metric = page_metrics.get("query_parameter_count")  # Số tham số do extension đo
    if page_query_metric is not None:  # Nếu có
        features["query_parameter_count"] = _clamp_int(page_query_metric, 256)  # thì dùng số đó

    model_url = _model_url(request, raw_url, host)  # Chuẩn bị URL đầy đủ cho mô hình
    return {  # Trả về dữ liệu đã chuẩn bị
        "url": safe_url,  # URL phần gốc
        "safe_url": safe_url,  # URL an toàn để hiển thị
        "model_url": model_url,  # URL dùng cho mô hình
        "domain": host,  # Tên miền dạng ASCII
        "unicode_domain": original_host,  # Tên miền gốc, có thể có dấu
        "scheme": parts.scheme.lower(),  # Giao thức
        "has_https": parts.scheme.lower() == "https",  # Có dùng HTTPS không
        "url_features": features,  # Số đo URL
        "content_features": {  # Nhóm đặc trưng nội dung
            "title": title,  # Tiêu đề
            "visible_text": visible_text,  # Chữ nhìn thấy
            "content_text": content,  # Nội dung chữ
            "text_length": len(visible_text or content),  # Độ dài chữ
            "forms": normalized_forms,  # Danh sách form
            "links": normalized_links,  # Danh sách liên kết
            "form_count": len(normalized_forms),  # Số form
            "password_form_count": sum(form["has_password"] for form in normalized_forms),  # Số form có ô mật khẩu
            "external_link_count": external_links,  # Số liên kết ra ngoài
            "script_count": _clamp_int(dom.get("scripts_count", 0), 10_000),  # Số đoạn mã script
            "iframe_count": _clamp_int(dom.get("iframes_count", 0), 1_000),  # Số khung nhúng iframe
            "has_favicon": bool(dom.get("has_favicon", False)),  # Có biểu tượng trang (favicon) không
        },
        "behavior_features": {  # Nhóm đặc trưng hành vi
            # Actual navigation/redirect observations are not currently supplied.
            "redirect_count": None,  # Số lần chuyển hướng: chưa đo được
            "popup_count": None,  # Số cửa sổ bật lên: chưa đo được
            "external_form_count": min(MAX_FORMS, external_forms),  # Số form gửi ra ngoài
            "new_window_link_count": min(MAX_LINKS, sum(1 for link in normalized_links if link["target"].casefold() == "_blank")),  # Số liên kết mở cửa sổ mới
            "meta_refresh_count": _clamp_int(dom.get("meta_refresh_count", 0), 50),  # Số thẻ tự chuyển trang
            "meta_refresh_target_domains": sorted(set(refresh_targets))[:10],  # Các tên miền mà trang tự chuyển tới
        },
    }


def _model_explanations(bundle: ExplanationBundle) -> tuple[list[PhishingSignal], list[XAIFactor]]:  # Đổi phần giải thích của mô hình sang tín hiệu kiểu cũ
    """Expose only adapter-supplied contribution values as legacy signal strengths."""  # Mô tả hàm: chỉ dùng mức đóng góp do mô hình cung cấp
    signals: list[PhishingSignal] = []  # signals: danh sách tín hiệu
    factors: list[XAIFactor] = []  # factors: danh sách yếu tố
    for item in bundle.items:  # Duyệt từng mục giải thích
        contribution = item.contribution  # Mức đóng góp
        if contribution is None or abs(contribution) > 1:  # Không có hoặc nằm ngoài khoảng -1..1
            continue  # thì bỏ qua
        direction = "negative" if contribution < 0 else "positive"  # Số âm là giảm rủi ro, số dương là tăng
        severity = item.severity if item.severity in ("critical", "high", "medium", "low") else None  # Mức nghiêm trọng, chỉ nhận giá trị đã biết
        signals.append(PhishingSignal(  # Thêm một tín hiệu
            id=item.id, name=item.name, desc=" ".join(item.evidence)[:500],  # Mã, tên và mô tả
            severity=severity, score=abs(contribution),  # Mức nghiêm trọng và độ mạnh
        ))
        factors.append(XAIFactor(name=item.name, weight=abs(contribution), direction=direction))  # Thêm một yếu tố
    return signals, factors  # Trả về hai danh sách


async def analyze_phishing_pipeline(request: PhishingRequest) -> PhishingResponse:  # Toàn bộ quy trình phân tích phishing
    started = time.perf_counter()  # Bắt đầu đo thời gian
    prepared = prepare_phishing_input(request)  # Bước 1: kiểm tra và rút gọn dữ liệu
    features = extract_phishing_features(prepared)  # Bước 2: tách đặc trưng
    from config import get_settings  # Hàm lấy cấu hình
    settings = get_settings()  # Đọc cấu hình
    rule_indicators, heuristic = score_phishing_rules(features, settings)  # Bước 3: chấm điểm theo luật

    try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
        adapter = get_phishing_adapter()  # Bước 4: lấy mô hình
        # Private inference context is consumed by the configured adapter and
        # is not copied into the API response or the heuristic feature groups.
        features["_runtime_context"] = {  # Dữ liệu riêng cho mô hình, không trả ra ngoài
            "url": prepared["model_url"],  # URL đã làm sạch
            "html": request.html_snapshot or None,  # HTML của trang
        }
        prediction = adapter.predict(features)  # Chạy mô hình
    except Exception as error:  # Mô hình gặp lỗi
        prediction = NormalizedPrediction(  # tạo kết quả báo lỗi, phần luật vẫn dùng được
            status=PipelineStatus.MODEL_ERROR,  # Trạng thái: lỗi mô hình
            metadata={"model": {"error": str(error)[:240]}},  # Lời nhắn lỗi
            explanation=[{"code": "ADAPTER_ERROR", "message": str(error)[:240]}],  # Mã lỗi
        )
    status = prediction.status  # Trạng thái của mô hình
    has_model_result = status == PipelineStatus.COMPLETED  # Mô hình có kết quả thật không
    model_score = prediction.score if has_model_result else None  # Điểm, chỉ khi có kết quả thật
    classification = prediction.classification if status in (PipelineStatus.COMPLETED, PipelineStatus.MOCK) else None  # Nhãn, chỉ khi hoàn thành hoặc giả lập
    model_explanation = normalize_model_explanation(  # Bước 5: chuẩn hóa phần giải thích của mô hình
        prediction.explanation, status, "PHISHING_MODEL", prediction.explanation_method,  # Đưa vào giải thích thô, trạng thái và nguồn
    )
    rule_explanation = rule_indicators_to_explanation(rule_indicators)  # Đổi dấu hiệu theo luật thành phần giải thích
    signals, factors = _model_explanations(model_explanation)  # Đổi sang tín hiệu kiểu cũ
    url = features["url_features"]  # Nhóm đặc trưng URL
    content = features["content_features"]  # Nhóm đặc trưng nội dung
    behavior = features["behavior_features"]  # Nhóm đặc trưng hành vi
    metadata = prediction.metadata if isinstance(prediction.metadata, dict) else {}  # Thông tin kèm theo của mô hình
    model_meta = metadata.get("model", {}) if isinstance(metadata.get("model", {}), dict) else {}  # Thông tin mô hình
    model_version = metadata.get("model_version", model_meta.get("version", ""))  # Phiên bản mô hình
    error = None  # Mặc định không có lỗi
    if status == PipelineStatus.MODEL_NOT_CONFIGURED:  # Mô hình chưa cấu hình
        error = model_meta.get("error") or "Phishing model is not configured."  # lấy lý do
    elif status == PipelineStatus.MODEL_ERROR:  # Mô hình chạy lỗi
        error = model_meta.get("error") or "Phishing inference failed."  # lấy lý do
    if status == PipelineStatus.PARTIAL:  # Chỉ xong một phần
        model_rows = metadata.get("model_predictions", [])  # lấy kết quả từng mô hình
        if isinstance(model_rows, list):  # Nếu đúng là danh sách
            completed_count = sum(1 for item in model_rows if isinstance(item, dict)  # đếm số mô hình đã xong
                                  and item.get("status") == PipelineStatus.COMPLETED.value  # có trạng thái hoàn thành
                                  and item.get("score") is not None)  # và có điểm
            error = f"{completed_count}/{len(model_rows)} configured models returned results; no ensemble score is available."  # báo bao nhiêu mô hình đã trả kết quả

    return PhishingResponse(  # Bước 6: tạo phản hồi
        success=status in (PipelineStatus.COMPLETED, PipelineStatus.MOCK),  # Thành công khi hoàn thành hoặc giả lập
        status=status,  # Trạng thái
        classification=classification,  # Nhãn
        confidence=prediction.confidence if has_model_result else None,  # Độ tin cậy
        overall_score=model_score,  # Điểm chung = điểm mô hình
        model_prediction_score=model_score,  # Điểm mô hình
        score_type=(prediction.score_type or ScoreType.MODEL_SCORE_UNCALIBRATED) if has_model_result else ScoreType.MOCK if status == PipelineStatus.MOCK else None,  # Loại điểm
        calibrated_risk_score=None,  # Chưa có điểm rủi ro hiệu chỉnh chung
        final_risk_assessment=None,  # Chưa có đánh giá cuối cùng
        url_score=metadata.get("url_score") if has_model_result else None,  # Điểm URL nếu mô hình cung cấp
        content_score=metadata.get("content_score") if has_model_result else None,  # Điểm nội dung nếu mô hình cung cấp
        behavior_score=metadata.get("behavior_score") if has_model_result else None,  # Điểm hành vi nếu mô hình cung cấp
        signals_count=len(signals),  # Số tín hiệu
        signals=signals,  # Danh sách tín hiệu
        url_analysis=URLAnalysis(  # Phân tích URL
            domain=features["domain"], scanned_url=features["url"],  # Tên miền và URL đã quét
            registered_domain=url["registered_domain"], subdomains=url["subdomains"], tld=url["tld"],  # Tên miền gốc, tên miền con, đuôi
            has_https=url["has_https"], is_ip_address=url["is_ip_address"],  # Có HTTPS không, có phải IP không
            suspicious_tld=metadata.get("url_analysis", {}).get("suspicious_tld") if isinstance(metadata.get("url_analysis", {}), dict) else None,  # Đuôi tên miền có đáng ngờ không
            registered_days=metadata.get("registered_days"), redirect_count=behavior["redirect_count"],  # Tuổi tên miền, số lần chuyển hướng
            url_length=url["url_length"], domain_length=url["domain_length"],  # Độ dài URL và tên miền
            path_length=url["path_length"], path_depth=url["path_depth"],  # Độ dài và độ sâu đường dẫn
            query_parameter_count=url["query_parameter_count"], dot_count=url["dot_count"],  # Số tham số và số dấu chấm
            hyphen_count=url["hyphen_count"], special_character_count=url["special_character_count"],  # Số gạch ngang và ký tự đặc biệt
            digit_ratio=url["digit_ratio"], has_at_symbol=url["has_at_symbol"],  # Tỉ lệ chữ số, có ký tự @ không
            has_url_credentials=url["has_url_credentials"], subdomain_count=url["subdomain_count"],  # Có thông tin đăng nhập không, số tên miền con
            is_shortener=url["is_shortener"], has_unicode_or_punycode=url["has_unicode_or_punycode"],  # Có phải link rút gọn không, có ký tự Unicode không
            contains_punycode=url["contains_punycode"], brand_match=url["brand_match"],  # Có punycode không, so khớp thương hiệu
            meta_refresh_count=behavior["meta_refresh_count"],  # Số thẻ tự chuyển trang
            meta_refresh_target_domains=behavior["meta_refresh_target_domains"],  # Các tên miền tự chuyển tới
        ),
        content_analysis={  # Phân tích nội dung
            "title": content["title"], "text_length": content["text_length"],  # Tiêu đề và độ dài chữ
            "form_count": content["form_count"], "password_form_count": content["password_form_count"],  # Số form và số form mật khẩu
            "external_link_count": content["external_link_count"], "script_count": content["script_count"],  # Số liên kết ngoài và số script
            "iframe_count": content["iframe_count"], "has_favicon": content["has_favicon"],  # Số iframe và có favicon không
            "keyword_categories": content["keyword_categories"],  # Từ khóa theo từng nhóm
            "brand_mentions": content["brand_mentions"], "external_link_domains": behavior["external_link_domains"],  # Thương hiệu được nhắc tới và tên miền ngoài
        },
        behavior_analysis=behavior,  # Phân tích hành vi
        rule_indicators=rule_indicators,  # Dấu hiệu theo luật
        heuristic_analysis=heuristic,  # Đánh giá theo luật
        model_explanation=model_explanation,  # Giải thích của mô hình
        model_predictions=metadata.get("model_predictions", []) if isinstance(metadata.get("model_predictions", []), list) else [],  # Kết quả từng mô hình
        rule_explanation=rule_explanation,  # Giải thích của luật
        xai=XAIResult(factors=factors),  # Yếu tố giải thích
        model_version=model_version,  # Phiên bản mô hình
        processing_time_ms=round((time.perf_counter() - started) * 1000, 1),  # Tổng thời gian xử lý
        error=error,  # Lỗi nếu có
    )
