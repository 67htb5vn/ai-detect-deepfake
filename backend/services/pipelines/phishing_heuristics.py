"""Transparent provisional rule indicators, separate from model scores."""  # Mô tả file: chấm điểm theo luật, tách riêng với điểm mô hình
from __future__ import annotations  # Cho phép viết gợi ý kiểu dữ liệu theo cú pháp mới

from schemas.phishing import HeuristicAssessment, PhishingRiskIndicator  # Khuôn đánh giá theo luật và khuôn dấu hiệu
from services.pipelines.phishing_features import BRAND_DOMAINS  # Bảng thương hiệu và tên miền chính thức


DEFAULT_RULE_POINTS = {  # Điểm mặc định của từng luật
    "public_url_feed_match": 100,  # URL có trong danh sách công khai
    "url_long": 2, "url_very_long": 5, "long_domain": 2, "high_digit_ratio": 3,  # URL dài, rất dài, tên miền dài, nhiều chữ số
    "many_hyphens": 2, "special_characters": 2, "many_query_parameters": 2,  # Nhiều gạch ngang, ký tự lạ, nhiều tham số
    "ip_address": 8, "at_symbol": 10,  # Dùng IP, có ký tự @
    "many_subdomains": 3, "shortener": 2, "http_only": 1,  # Nhiều tên miền con, link rút gọn, chỉ HTTP
    "unicode_domain": 3, "typosquatting": 22, "homograph": 28,  # Tên miền Unicode, gõ sai tên hãng, ký tự giống nhau
    "brand_in_subdomain": 18, "brand_in_domain_label": 15,  # Tên hãng trong tên miền con, trong tên miền
    "keyword_login": 1, "keyword_verification": 2,  # Từ khóa đăng nhập, xác minh
    "keyword_otp": 3, "keyword_banking_payment": 2, "keyword_urgency": 2,  # Từ khóa OTP, ngân hàng, hối thúc
    "keyword_prize": 2, "password_form": 2, "external_form": 5,  # Từ khóa trúng thưởng, form mật khẩu, form gửi ra ngoài
    "external_sensitive_form": 12,  # Form nhạy cảm gửi ra ngoài
    "external_password_form": 20, "cross_domain_refresh": 5,  # Form mật khẩu gửi ra ngoài, tự chuyển sang miền khác
    "brand_form_mismatch": 8,  # Nhắc tên hãng nhưng không phải trang của hãng
}

_DISCLAIMER = (  # Câu lưu ý kèm theo kết quả
    "Heuristic-only, provisional rule score. It is not an AI model prediction, "  # Đây chỉ là điểm theo luật, không phải dự đoán của AI
    "not a calibrated probability, and a low score does not establish that a site is safe."  # Điểm thấp không có nghĩa là trang an toàn
)


def _indicator(code: str, category: str, title: str, description: str, source: str,  # Hàm tạo nhanh một dấu hiệu
               evidence: list[str], points: int, recommendation: str, severity: str) -> PhishingRiskIndicator:  # Nhận bằng chứng, điểm, lời khuyên và mức nghiêm trọng
    return PhishingRiskIndicator(  # Tạo dấu hiệu
        id=code, category=category, title=title, description=description,  # Mã, nhóm, tiêu đề, mô tả
        source=source, evidence=evidence[:8], points=points,  # Nguồn, tối đa 8 bằng chứng, điểm
        recommendation=recommendation, severity=severity,  # Lời khuyên và mức nghiêm trọng
    )


def score_phishing_rules(features: dict, settings) -> tuple[list[PhishingRiskIndicator], HeuristicAssessment]:  # Chấm điểm toàn bộ luật
    points = {**DEFAULT_RULE_POINTS, **getattr(settings, "phishing_rule_points", {})}  # Điểm trong cấu hình ghi đè điểm mặc định
    url = features["url_features"]  # Nhóm đặc trưng URL
    content = features["content_features"]  # Nhóm đặc trưng nội dung
    behavior = features["behavior_features"]  # Nhóm đặc trưng hành vi
    indicators: list[PhishingRiskIndicator] = []  # indicators: các dấu hiệu tìm được
    public_feed = features.get("public_url_feed", {})  # Kết quả tra danh sách công khai
    feed_status = str(public_feed.get("status", "NOT_CONFIGURED"))  # Trạng thái danh sách
    feed_updated_at = public_feed.get("updated_at_utc")  # Thời điểm danh sách được cập nhật

    if public_feed.get("match"):  # Luật 1: URL có trong danh sách lừa đảo công khai
        indicators.append(_indicator(  # Thêm dấu hiệu
            "PUBLIC_FEED_EXACT_URL", "known_phishing_url", "URL khớp feed phishing công khai",  # Mã, nhóm và tiêu đề
            "URL khớp chính xác theo hostname, đường dẫn và truy vấn với một mục trong OpenPhish Community Feed còn hạn.",  # Mô tả
            "OPENPHISH_COMMUNITY", [  # Nguồn và bằng chứng
                "Đối chiếu chính xác hostname/đường dẫn/tham số; bỏ qua scheme và fragment, không khớp gần đúng theo tên miền.",  # Giải thích cách so khớp
                f"Feed cập nhật lúc {feed_updated_at or 'không rõ'} UTC.",  # Thời điểm cập nhật
            ], points["public_url_feed_match"],  # Điểm của luật
            "Không nhập mật khẩu, OTP hoặc thông tin thanh toán. Mở trang chính thức bằng dấu trang hoặc địa chỉ đã biết.",  # Lời khuyên
            "critical",  # Mức nghiêm trọng cao nhất
        ))

    url_evidence: list[str] = []  # Luật 2: cấu trúc URL; url_evidence: các bằng chứng
    url_points = 0  # url_points: tổng điểm nhóm URL
    if url["url_length"] >= 180:  # URL từ 180 ký tự
        url_points += points["url_very_long"]  # cộng điểm "rất dài"
        url_evidence.append(f"URL length is {url['url_length']} characters (180+ rule threshold).")  # ghi bằng chứng
    elif url["url_length"] >= 100:  # URL từ 100 ký tự
        url_points += points["url_long"]  # cộng điểm "dài"
        url_evidence.append(f"URL length is {url['url_length']} characters (100+ rule threshold).")  # ghi bằng chứng
    if url["domain_length"] >= 50:  # Tên miền từ 50 ký tự
        url_points += points["long_domain"]  # cộng điểm
        url_evidence.append(f"Hostname length is {url['domain_length']} characters (50+ rule threshold).")  # ghi bằng chứng
    if url["domain_length"] >= 12 and url["digit_ratio"] >= 0.35:  # Tên miền có từ 35% chữ số
        url_points += points["high_digit_ratio"]  # cộng điểm
        url_evidence.append(f"Hostname digit ratio is {url['digit_ratio']:.1%} (35%+ rule threshold).")  # ghi bằng chứng
    if url["hyphen_count"] >= 4:  # Có từ 4 dấu gạch ngang
        url_points += points["many_hyphens"]  # cộng điểm
        url_evidence.append(f"URL contains {url['hyphen_count']} hyphens (4+ rule threshold).")  # ghi bằng chứng
    if url["special_character_count"] >= 3:  # Có từ 3 ký tự lạ
        url_points += points["special_characters"]  # cộng điểm
        url_evidence.append(f"URL contains {url['special_character_count']} unusual characters (3+ rule threshold).")  # ghi bằng chứng
    if url["query_parameter_count"] >= 8:  # Có từ 8 tham số
        url_points += points["many_query_parameters"]  # cộng điểm
        url_evidence.append(f"URL shape contains {url['query_parameter_count']} query parameters (8+ rule threshold).")  # ghi bằng chứng
    if url["is_ip_address"]:  # Dùng địa chỉ IP
        url_points += points["ip_address"]  # cộng điểm
        url_evidence.append("The hostname is an IP address rather than a registered domain.")  # ghi bằng chứng
    if url["has_at_symbol"] or url["has_url_credentials"]:  # Có ký tự @ hoặc thông tin đăng nhập
        url_points += points["at_symbol"]  # cộng điểm
        url_evidence.append("The URL authority contained an @ marker or user-info field.")  # ghi bằng chứng
    if url["subdomain_count"] >= 3:  # Có từ 3 tên miền con
        url_points += points["many_subdomains"]  # cộng điểm
        url_evidence.append(f"Hostname contains {url['subdomain_count']} subdomains.")  # ghi bằng chứng
    if url["is_shortener"]:  # Là link rút gọn
        url_points += points["shortener"]  # cộng điểm
        url_evidence.append("The registered domain matches a known URL-shortener reference.")  # ghi bằng chứng
    if not url["has_https"]:  # Không dùng HTTPS
        url_points += points["http_only"]  # cộng điểm
        url_evidence.append("The submitted page uses HTTP rather than HTTPS.")  # ghi bằng chứng
    if url["has_unicode_or_punycode"]:  # Có ký tự Unicode/punycode
        url_points += points["unicode_domain"]  # cộng điểm
        url_evidence.append("The hostname contains Unicode or punycode labels.")  # ghi bằng chứng
    url_points = min(15, url_points)  # Nhóm URL tối đa 15 điểm vì đây là dấu hiệu yếu
    if url_evidence:  # Có ít nhất một bằng chứng
        indicators.append(_indicator(  # thêm dấu hiệu
            "URL_STRUCTURE", "url_structure", "URL structure needs review",  # Mã, nhóm và tiêu đề
            "One or more URL structure rules matched. These characteristics can also occur on legitimate sites.",  # Mô tả: trang hợp pháp cũng có thể như vậy
            "URL", url_evidence, url_points,  # Nguồn, bằng chứng, điểm
            "Check the hostname carefully and open the organization’s known official site directly.",  # Lời khuyên
            "high" if url_points >= 18 else "low",  # Mức nghiêm trọng
        ))

    brand = url["brand_match"]  # Luật 3: giả mạo thương hiệu
    match_type = brand.get("match_type")  # Kiểu giả mạo
    if match_type:  # Nếu có
        brand_name = brand.get("brand") or "a referenced brand"  # tên thương hiệu
        rule_key = {"typosquatting": "typosquatting", "homograph": "homograph",  # Chọn tên luật theo kiểu giả mạo
                    "brand_in_subdomain": "brand_in_subdomain",  # kiểu tên hãng trong tên miền con
                    "brand_in_domain_label": "brand_in_domain_label"}[match_type]  # kiểu tên hãng trong tên miền
        descriptions = {  # Mô tả từng kiểu giả mạo
            "typosquatting": "The registrable domain is a close edit-distance match to a local brand-domain reference.",  # Gõ sai: gần giống tên miền của hãng
            "homograph": "The hostname contains a Unicode confusable or punycode form matching a referenced brand label.",  # Ký tự giống nhau: dùng chữ Unicode để giả
            "brand_in_subdomain": "A referenced brand label appears in a subdomain while the registrable domain differs.",  # Tên hãng chỉ nằm ở tên miền con
            "brand_in_domain_label": "The registrable domain contains a referenced brand label plus additional characters.",  # Tên miền có tên hãng kèm ký tự thừa
        }
        indicators.append(_indicator(  # Thêm dấu hiệu
            "BRAND_" + match_type.upper(), "brand_impersonation", "Possible brand-domain impersonation",  # Mã, nhóm và tiêu đề
            descriptions[match_type], "URL", [f"Reference label: {brand_name}.", f"Match type: {match_type}."],  # Mô tả, nguồn, bằng chứng
            points[rule_key], "Navigate using the brand’s verified domain or a saved bookmark; do not enter credentials here.", "high",  # Điểm, lời khuyên và mức nghiêm trọng
        ))

    categories = content["keyword_categories"]  # Luật 4: từ khóa trên trang
    content_evidence = []  # content_evidence: các bằng chứng
    content_points = 0  # content_points: tổng điểm nhóm nội dung
    keyword_rules = (  # Bảng luật từ khóa: nhóm, tên luật, mô tả, điểm dự phòng
        ("login", "keyword_login", "Login wording", 5),  # Đăng nhập
        ("account_verification", "keyword_verification", "Account verification wording", 7),  # Xác minh tài khoản
        ("otp", "keyword_otp", "OTP or verification-code wording", 12),  # Mã OTP
        ("banking_payment", "keyword_banking_payment", "Banking or payment wording", 6),  # Ngân hàng, thanh toán
        ("urgency_threat", "keyword_urgency", "Urgency or account-threat wording", 7),  # Hối thúc, đe dọa
        ("prize_reward", "keyword_prize", "Prize or reward wording", 8),  # Trúng thưởng
    )
    for category, rule_key, label, default_points in keyword_rules:  # Duyệt từng nhóm từ khóa
        matches = categories.get(category, {}).get("matches", [])  # Các từ khớp của nhóm
        if matches:  # Nếu có
            content_points += points.get(rule_key, default_points)  # cộng điểm
            content_evidence.append(f"{label}: {', '.join(matches[:4])}.")  # ghi bằng chứng
    content_points = min(12, content_points)  # Nhóm nội dung tối đa 12 điểm vì từ khóa là dấu hiệu yếu
    if content_evidence:  # Có ít nhất một bằng chứng
        indicators.append(_indicator(  # thêm dấu hiệu
            "CONTENT_LURE", "content_lure", "Potentially sensitive request wording",  # Mã, nhóm và tiêu đề
            "Matched visible-text terms can occur in legitimate instructions; this rule only records their presence.",  # Mô tả: từ khóa cũng có ở trang hợp pháp
            "CONTENT", content_evidence, content_points,  # Nguồn, bằng chứng, điểm
            "Verify requests through a known official channel, especially before sharing an OTP or payment details.",  # Lời khuyên
            "high" if content_points >= 18 else "low",  # Mức nghiêm trọng
        ))

    password_forms = int(behavior.get("password_form_count", 0))  # Luật 5: form; số form có ô mật khẩu
    external_forms = int(behavior.get("external_form_count", 0))  # Số form gửi ra ngoài
    external_password_forms = int(behavior.get("external_password_form_count", 0))  # Số form mật khẩu gửi ra ngoài
    external_sensitive_forms = int(behavior.get("external_sensitive_form_count", 0))  # Số form nhạy cảm gửi ra ngoài
    form_points = 0  # form_points: điểm nhóm form
    form_evidence = []  # form_evidence: các bằng chứng
    if external_password_forms:  # Form mật khẩu gửi ra ngoài: nặng nhất
        form_points = points["external_password_form"]  # lấy điểm luật này
        form_evidence.append(f"{external_password_forms} password form(s) have a cross-domain action.")  # ghi bằng chứng
    elif external_sensitive_forms:  # Form nhạy cảm gửi ra ngoài
        form_points = points["external_sensitive_form"]  # lấy điểm luật này
        form_evidence.append(f"{external_sensitive_forms} form(s) with email, telephone or payment-type fields have a cross-domain action.")  # ghi bằng chứng
    elif external_forms:  # Form thường gửi ra ngoài
        form_points = points["external_form"]  # lấy điểm luật này
        form_evidence.append(f"{external_forms} form action(s) point to a different hostname.")  # ghi bằng chứng
    elif password_forms:  # Chỉ có form mật khẩu
        form_points = points["password_form"]  # lấy điểm luật này
        form_evidence.append(f"{password_forms} password form(s) observed; the form action was not shown to be cross-domain.")  # ghi bằng chứng
    if form_evidence:  # Có bằng chứng
        indicators.append(_indicator(  # thêm dấu hiệu
            "FORM_COLLECTION", "credential_collection", "Credential form metadata",  # Mã, nhóm và tiêu đề
            "The browser supplied form-type and action-host metadata only; no entered values were read.",  # Mô tả: không đọc dữ liệu người dùng nhập
            "BEHAVIOR", form_evidence, form_points,  # Nguồn, bằng chứng, điểm
            "Only enter credentials on the organization’s verified domain.", "high" if form_points >= 20 else "low",  # Lời khuyên và mức nghiêm trọng
        ))

    refresh_count = int(behavior.get("meta_refresh_count", 0))  # Luật 6: trang tự chuyển hướng; số thẻ tự chuyển trang
    refresh_targets = behavior.get("meta_refresh_target_domains", [])  # Các tên miền đích
    if refresh_count and any(target != features["url_features"]["registered_domain"] for target in refresh_targets):  # Có thẻ và có đích khác tên miền của trang
        indicators.append(_indicator(  # thêm dấu hiệu
            "CROSS_DOMAIN_REFRESH", "redirect_behavior", "Cross-domain meta refresh observed",  # Mã, nhóm và tiêu đề
            "The page declared a meta-refresh destination on a different registrable domain. No redirect was followed by the backend.",  # Mô tả: máy chủ không truy cập trang đích
            "BEHAVIOR", [f"Observed meta-refresh count: {refresh_count}.", f"Destination domains: {', '.join(refresh_targets[:4])}."],  # Nguồn và bằng chứng
            points["cross_domain_refresh"], "Inspect the destination domain before continuing.", "high",  # Điểm, lời khuyên và mức nghiêm trọng
        ))

    brand_mentions = set(behavior.get("brand_mentions", []))  # Luật 7: nhắc tên hãng trên trang không phải của hãng
    if brand_mentions and (password_forms or external_forms):  # Có nhắc tên hãng và có form thu thập dữ liệu
        mention = sorted(brand_mentions)[0]  # lấy một tên hãng
        canonical = BRAND_DOMAINS.get(mention)  # tên miền chính thức của hãng
        current = features["url_features"]["registered_domain"]  # tên miền của trang hiện tại
        if canonical and current != canonical:  # Hai tên miền khác nhau
            indicators.append(_indicator(  # thêm dấu hiệu
                "BRAND_FORM_MISMATCH", "brand_content_mismatch", "Brand mention on a different domain",  # Mã, nhóm và tiêu đề
                "Visible text mentions a referenced brand while form metadata indicates a credential or data-collection form.",  # Mô tả
                "CONTENT+BEHAVIOR", [f"Brand reference: {mention}.", f"Page registrable domain: {current}."],  # Nguồn và bằng chứng
                points["brand_form_mismatch"], "Confirm the page through the brand’s official website before submitting information.", "high",  # Điểm, lời khuyên và mức nghiêm trọng
            ))

    total = min(100, sum(item.points for item in indicators))  # Tổng điểm, tối đa 100
    medium = int(getattr(settings, "phishing_risk_medium", 20))  # Ngưỡng trung bình
    high = int(getattr(settings, "phishing_risk_high", 40))  # Ngưỡng cao
    critical = int(getattr(settings, "phishing_risk_critical", 70))  # Ngưỡng nghiêm trọng
    risk_level = "CRITICAL" if total >= critical else "HIGH" if total >= high else "MEDIUM" if total >= medium else "LOW"  # Xếp mức rủi ro theo ngưỡng
    recommendations = list(dict.fromkeys(item.recommendation for item in indicators))  # Gom lời khuyên, bỏ trùng
    if not recommendations:  # Không có dấu hiệu nào
        recommendations = ["No configured rule matched the available metadata. This is not a safety verdict; continue using normal caution."]  # vẫn nhắc người dùng cẩn thận
    assessment = HeuristicAssessment(  # Tạo bản đánh giá
        status="HEURISTIC_ONLY", score=total, risk_level=risk_level, is_probability=False,  # Trạng thái, điểm, mức rủi ro, không phải xác suất
        provisional=True,  # Tạm thời, chưa kiểm chứng
        method="Rule groups with reduced weight for weak signals and exact matching against a fresh local public URL feed",  # Mô tả phương pháp
        calculation="min(100, sum of indicator groups; URL structure is capped at 15, text keywords at 12, and an exact feed match receives 100)",  # Mô tả cách tính và các mức trần
        thresholds={"medium": medium, "high": high, "critical": critical},  # Các ngưỡng
        disclaimer=_DISCLAIMER, recommendations=recommendations,  # Câu lưu ý và lời khuyên
        public_url_feed_status=feed_status,  # Trạng thái danh sách công khai
        public_url_feed_updated_at_utc=feed_updated_at,  # Thời điểm danh sách cập nhật
        public_url_feed_match=bool(public_feed.get("match")),  # URL có trong danh sách không
        public_url_feed_entries=int(public_feed.get("entry_count", 0) or 0),  # Số URL trong danh sách
    )
    return indicators, assessment  # Trả về các dấu hiệu và bản đánh giá
