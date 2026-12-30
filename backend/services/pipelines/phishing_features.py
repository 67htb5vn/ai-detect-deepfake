"""Model-independent phishing feature extraction.

This module never opens a submitted URL. URL-derived fields are reduced to
metadata before they are passed to a model adapter or returned to the client.
"""
from __future__ import annotations  # Cho phép viết gợi ý kiểu dữ liệu theo cú pháp mới

import json  # json: đọc/ghi dữ liệu JSON
import unicodedata  # unicodedata: chuẩn hóa ký tự Unicode
from difflib import SequenceMatcher  # SequenceMatcher: đo độ giống nhau của hai chuỗi
from pathlib import Path  # Path: xử lý đường dẫn file/thư mục
from urllib.parse import urlsplit  # urlsplit: tách URL thành từng phần

import tldextract  # tldextract: tách tên miền gốc và đuôi tên miền

from config import get_settings  # Hàm lấy cấu hình
from services.pipelines.public_phishing_feed import lookup_public_url  # Hàm tra danh sách URL lừa đảo công khai


_EXTRACT = tldextract.TLDExtract(suffix_list_urls=())  # bundled PSL only; no network refresh
_SHORTENERS = {  # Các dịch vụ rút gọn link phổ biến
    "bit.ly", "t.co", "tinyurl.com", "goo.gl", "ow.ly", "is.gd", "buff.ly",  # bit.ly, t.co, tinyurl...
    "rebrand.ly", "cutt.ly", "shorturl.at", "tiny.cc", "lnkd.in", "rb.gy",  # rebrand.ly, cutt.ly...
}
_CONFUSABLES = str.maketrans({  # Bảng đổi ký tự trông giống chữ Latin về chữ Latin
    # A deliberately small, documented skeleton map. This is a heuristic, not
    # a complete Unicode confusables database.
    "а": "a", "ɑ": "a", "α": "a", "с": "c", "ϲ": "c", "е": "e",  # Các chữ trông giống a, c, e
    "ε": "e", "ё": "e", "і": "i", "ι": "i", "ӏ": "l", "ⅼ": "l",  # Các chữ trông giống e, i, l
    "о": "o", "ο": "o", "р": "p", "ρ": "p", "ѕ": "s", "т": "t",  # Các chữ trông giống o, p, s, t
    "τ": "t", "х": "x", "χ": "x", "у": "y", "ν": "v", "ԁ": "d",  # Các chữ trông giống t, x, y, v, d
    "ԛ": "q", "ԝ": "w", "м": "m", "κ": "k", "Ь": "b", "ь": "b",  # Các chữ trông giống q, w, m, k, b
})
_BRAND_REFERENCE_PATH = Path(__file__).resolve().parents[3] / "modulePhishing" / "brand_domains.json"  # File danh sách thương hiệu và tên miền chính thức


def _registered_parts(host: str) -> tuple[str, str, str]:  # Tách tên miền thành: tên, đuôi, tên miền gốc
    extracted = _EXTRACT(host)  # Dùng tldextract để tách
    registered = (getattr(extracted, "top_domain_under_public_suffix", None)  # Lấy tên miền gốc (theo tên thuộc tính của bản thư viện mới)
                  or getattr(extracted, "registered_domain", None) or host)  # không có thì dùng tên thuộc tính của bản cũ, cuối cùng là chính tên miền
    return extracted.domain.casefold(), extracted.suffix.casefold(), registered.casefold()  # Trả về cả ba phần dạng chữ thường


def _load_brand_reference() -> dict[str, str]:  # Đọc danh sách thương hiệu
    try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
        if _BRAND_REFERENCE_PATH.stat().st_size > 20_000:  # File quá lớn
            return {}  # thì bỏ qua để an toàn
        with _BRAND_REFERENCE_PATH.open("r", encoding="utf-8") as file:  # Mở file
            raw = json.load(file)  # Đọc JSON
        if not isinstance(raw, dict):  # Sai định dạng
            return {}  # trả về rỗng
        return {  # Tạo bảng: thương hiệu -> tên miền chính thức
            str(brand).casefold(): str(domain).casefold()  # Đổi hết sang chữ thường
            for brand, domain in raw.items()  # Duyệt từng dòng
            if isinstance(brand, str) and not brand.startswith("_") and isinstance(domain, str)  # Bỏ khóa bắt đầu bằng "_" (dành cho ghi chú)
        }
    except (OSError, ValueError, TypeError):  # Không đọc được file
        return {}  # trả về rỗng


BRAND_DOMAINS = _load_brand_reference()  # Bảng thương hiệu dùng chung
_BRAND_LABELS = {  # Nhãn dùng để so sánh của từng thương hiệu
    brand: (brand if len(brand) >= 3 else _registered_parts(domain)[0])  # Tên quá ngắn thì lấy nhãn từ tên miền chính thức
    for brand, domain in BRAND_DOMAINS.items()  # Duyệt mọi thương hiệu
} if BRAND_DOMAINS else {}  # Không có danh sách thì để rỗng


def _skeleton(label: str) -> str:  # Đưa chữ về "khung xương" để phát hiện ký tự giả
    return unicodedata.normalize("NFKC", label).casefold().translate(_CONFUSABLES)  # Chuẩn hóa Unicode, viết thường, đổi ký tự giống nhau


def _decode_idna_label(label: str) -> str:  # Giải mã nhãn dạng xn-- về chữ gốc
    if label.casefold().startswith("xn--"):  # Nếu là dạng mã hóa punycode
        try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
            return label.encode("ascii").decode("idna")  # thì giải mã
        except UnicodeError:  # Giải mã lỗi
            return label  # thì giữ nguyên
    return label  # Nhãn thường thì giữ nguyên


def _brand_match(host: str, unicode_host: str, registered_domain: str) -> dict:  # So tên miền với các thương hiệu để tìm giả mạo
    extracted_host_labels = [label for label in host.split(".") if label]  # Các phần của tên miền
    unicode_labels = [_decode_idna_label(label) for label in unicode_host.rstrip(".").split(".") if label]  # Các phần sau khi giải mã Unicode
    registrable_label, _, _ = _registered_parts(registered_domain)  # Tên chính của tên miền gốc
    unicode_registrable_label = _decode_idna_label(registrable_label)  # Tên chính sau khi giải mã
    candidate = {  # Kết quả mặc định: không khớp
        "brand": None,  # Thương hiệu
        "match_type": None,  # Kiểu giả mạo
        "similarity": None,  # Độ giống nhau
        "reference_available": bool(BRAND_DOMAINS),  # Có danh sách thương hiệu để so không
    }
    for brand, canonical_domain in BRAND_DOMAINS.items():  # Duyệt từng thương hiệu
        brand_label = _BRAND_LABELS.get(brand, brand)  # Nhãn của thương hiệu
        canonical_host = canonical_domain.removeprefix("www.")  # Tên miền chính thức, bỏ "www."
        # A known brand embedded in a subdomain while the registrable domain
        # belongs to another owner is useful evidence, but not proof.
        if registered_domain != canonical_host and any(  # Không phải trang chính thức và
            label == brand_label or label == canonical_host for label in extracted_host_labels[:-2]  # có tên thương hiệu nằm trong tên miền con
        ):
            return {**candidate, "brand": brand, "match_type": "brand_in_subdomain", "similarity": 1.0}  # kết luận: tên hãng trong tên miền con

        if registered_domain == canonical_host:  # Đúng là trang chính thức
            continue  # thì bỏ qua thương hiệu này
        if len(brand_label) >= 5 and brand_label in registrable_label and registrable_label != brand_label:  # Tên miền chứa tên hãng kèm ký tự thừa
            return {**candidate, "brand": brand, "match_type": "brand_in_domain_label", "similarity": round(SequenceMatcher(None, registrable_label, brand_label).ratio(), 3)}  # kết luận: tên hãng nằm trong tên miền
        if any(_skeleton(label) == _skeleton(brand_label) and label.casefold() != brand_label  # Trông giống hệt tên hãng nhưng dùng ký tự khác
               for label in unicode_labels):  # xét từng phần của tên miền
            return {**candidate, "brand": brand, "match_type": "homograph", "similarity": 1.0}  # kết luận: giả bằng ký tự giống nhau
        if _skeleton(unicode_registrable_label) == _skeleton(brand_label) and unicode_registrable_label.casefold() != brand_label:  # Xét tương tự với tên miền gốc đã giải mã
            return {**candidate, "brand": brand, "match_type": "homograph", "similarity": 1.0}  # kết luận: giả bằng ký tự giống nhau

        # Report only close, plausible typo candidates. Very short labels and
        # generic substring matches are intentionally excluded.
        if len(brand_label) >= 5 and len(registrable_label) >= 5:  # Chỉ xét tên đủ dài để tránh nhầm
            similarity = SequenceMatcher(None, registrable_label, brand_label).ratio()  # Tính độ giống nhau
            max_distance = 1 if len(brand_label) < 8 else 2  # Cho phép sai 1 ký tự với tên ngắn, 2 với tên dài
            if similarity >= 0.78 and _edit_distance_at_most(registrable_label, brand_label, max_distance):  # Đủ giống và sai rất ít ký tự
                return {**candidate, "brand": brand, "match_type": "typosquatting", "similarity": round(similarity, 3)}  # kết luận: gõ sai chính tả tên hãng
    return candidate  # Không giống thương hiệu nào


def _edit_distance_at_most(left: str, right: str, limit: int) -> bool:  # Hai chuỗi có khác nhau không quá limit ký tự không
    if abs(len(left) - len(right)) > limit:  # Độ dài chênh lệch quá nhiều
        return False  # thì chắc chắn vượt giới hạn
    previous = list(range(len(right) + 1))  # Dòng đầu của bảng quy hoạch động
    for row, char_left in enumerate(left, 1):  # Duyệt từng ký tự chuỗi thứ nhất
        current = [row]  # Bắt đầu dòng mới
        for column, char_right in enumerate(right, 1):  # Duyệt từng ký tự chuỗi thứ hai
            current.append(min(  # Chọn cách sửa ít bước nhất
                current[column - 1] + 1,  # chèn một ký tự
                previous[column] + 1,  # xóa một ký tự
                previous[column - 1] + (char_left != char_right),  # thay một ký tự (giống nhau thì không tốn)
            ))
        if min(current) > limit:  # Cả dòng đều vượt giới hạn
            return False  # dừng sớm
        previous = current  # Chuyển sang dòng kế tiếp
    return previous[-1] <= limit  # So số bước sửa cuối cùng với giới hạn


def extract_phishing_features(prepared: dict) -> dict:  # Tách toàn bộ đặc trưng phishing
    """Return stable URL/content/behavior feature groups without raw URL secrets."""  # Mô tả hàm: trả về nhóm URL, nội dung, hành vi, không chứa bí mật
    url = urlsplit(prepared["url"])  # Tách URL
    host = prepared["domain"]  # Tên miền
    unicode_host = prepared.get("unicode_domain", host)  # Tên miền gốc có dấu
    _, suffix, registered_domain = _registered_parts(host)  # Lấy đuôi và tên miền gốc
    path = url.path or "/"  # Đường dẫn
    raw_url_length = int(prepared["url_features"].get("original_url_length", len(prepared["url"])))  # Độ dài URL gốc
    path_length = int(prepared["url_features"].get("path_length", len(path)))  # Độ dài đường dẫn
    path_depth = int(prepared["url_features"].get("path_depth", len([part for part in path.split("/") if part])))  # Số cấp thư mục
    query_count = int(prepared["url_features"].get("query_parameter_count", 0))  # Số tham số
    host_is_ip = prepared["url_features"].get("is_ip_address", False)  # Có phải địa chỉ IP không
    ascii_labels = host.split(".")  # Các phần của tên miền
    digit_count = sum(char.isdigit() for char in host)  # Đếm chữ số trong tên miền
    unusual_char_count = sum(not (char.isalnum() or char in ".-") for char in prepared.get("unicode_domain", host))  # Đếm ký tự lạ trong tên miền
    unicode_or_punycode = any(ord(char) > 127 for char in unicode_host) or any(  # Có ký tự ngoài bảng ASCII
        label.startswith("xn--") for label in ascii_labels  # hoặc có phần dạng xn--
    )
    brand = _brand_match(host, unicode_host, registered_domain)  # Kiểm tra giả mạo thương hiệu
    url_features = {  # url_features: nhóm đặc trưng URL
        "url_length": max(0, min(4096, raw_url_length)),  # Độ dài URL, tối đa 4096
        "domain_length": len(host),  # Độ dài tên miền
        "registered_domain": registered_domain,  # Tên miền gốc
        "subdomain_count": max(0, len(host.split(".")) - len(registered_domain.split("."))),  # Số tên miền con
        "subdomains": host[:-(len(registered_domain) + 1)] if host.endswith("." + registered_domain) else "",  # Phần tên miền con
        "tld": suffix,  # Đuôi tên miền
        "path_length": max(0, min(4096, path_length)),  # Độ dài đường dẫn
        "path_depth": max(0, min(128, path_depth)),  # Số cấp thư mục
        "query_parameter_count": max(0, min(256, query_count)),  # Số tham số
        "dot_count": host.count(".") + path.count("."),  # Số dấu chấm
        "hyphen_count": host.count("-") + path.count("-"),  # Số gạch ngang
        "special_character_count": max(0, min(4096, unusual_char_count + prepared["url_features"].get("special_character_count", 0))),  # Số ký tự đặc biệt
        "digit_ratio": round(digit_count / max(1, len(host)), 4),  # Tỉ lệ chữ số trong tên miền
        "is_ip_address": host_is_ip,  # Có phải IP không
        "has_https": prepared["has_https"],  # Có HTTPS không
        "has_at_symbol": prepared["url_features"].get("has_at_symbol", False),  # Có ký tự @ không
        "has_url_credentials": prepared["url_features"].get("has_url_credentials", False),  # Có thông tin đăng nhập trong URL không
        "is_shortener": registered_domain in _SHORTENERS,  # Có phải link rút gọn không
        "has_unicode_or_punycode": unicode_or_punycode,  # Có ký tự Unicode/punycode không
        "contains_punycode": any(label.startswith("xn--") for label in ascii_labels),  # Có punycode không
        "brand_match": brand,  # Kết quả so khớp thương hiệu
    }
    public_url_feed = lookup_public_url(  # Tra URL trong danh sách lừa đảo công khai
        prepared.get("model_url") or prepared.get("url", ""),  # URL cần tra
        get_settings(),  # Cấu hình
    )

    content = prepared["content_features"]  # Nhóm nội dung
    title = content["title"]  # Tiêu đề
    visible_text = content["visible_text"] or content["content_text"]  # Chữ nhìn thấy, không có thì dùng nội dung gửi kèm
    text = f"{title} {visible_text}".casefold()  # Ghép tiêu đề và chữ, đổi sang chữ thường
    keyword_terms = {  # Bảng từ khóa theo từng nhóm
        "login": ("login", "log in", "sign in", "account login", "password", "passcode", "mật khẩu", "mat khau", "đăng nhập", "dang nhap"),  # Nhóm đăng nhập
        "account_verification": ("verify your account", "verify account", "verify your identity", "confirm your account", "confirm identity", "xác minh tài khoản", "xac minh tai khoan", "xác minh danh tính", "xác thực tài khoản"),  # Nhóm xác minh tài khoản
        "otp": ("otp", "one-time password", "one time password", "verification code", "mã otp", "ma otp", "mã xác minh", "ma xac minh"),  # Nhóm mã OTP
        "banking_payment": ("bank", "banking", "payment", "transaction", "credit card", "debit card", "ngân hàng", "ngan hang", "thanh toán", "thanh toan", "giao dịch", "giao dich"),  # Nhóm ngân hàng, thanh toán
        "urgency_threat": ("urgent", "immediately", "act now", "account suspended", "will be locked", "limited time", "khẩn cấp", "khan cap", "ngay lập tức", "ngay lap tuc", "bị khóa", "bi khoa"),  # Nhóm hối thúc, đe dọa
        "prize_reward": ("you won", "claim your prize", "prize", "reward", "giveaway", "nhận thưởng", "nhan thuong", "trúng thưởng", "trung thuong", "quà tặng", "qua tang"),  # Nhóm trúng thưởng, quà tặng
    }
    keyword_matches = {  # Tìm từ khóa xuất hiện trên trang
        category: sorted({term for term in terms if term in text})  # các từ khớp của mỗi nhóm
        for category, terms in keyword_terms.items()  # duyệt mọi nhóm
    }

    link_hosts = sorted({link["host"] for link in content["links"] if link.get("host")})[:30]  # Các tên miền được liên kết tới, tối đa 30
    mentioned_brands = [brand_name for brand_name in BRAND_DOMAINS if brand_name in text]  # Các thương hiệu được nhắc tên
    page_registered_domain = registered_domain  # Tên miền gốc của trang
    external_hosts = [link_host for link_host in link_hosts if _registered_parts(link_host)[2] != page_registered_domain]  # Các tên miền bên ngoài
    behavior = prepared["behavior_features"]  # Nhóm hành vi
    external_form_count = min(100, sum(  # Đếm form gửi sang tên miền khác
        1 for form in content["forms"]  # duyệt từng form
        if form.get("action_host") and _registered_parts(form["action_host"])[2] != page_registered_domain  # có đích và đích khác tên miền gốc
    ))
    external_password_form_count = min(100, sum(  # Đếm form mật khẩu gửi sang tên miền khác
        1 for form in content["forms"]  # duyệt từng form
        if form.get("has_password") and form.get("action_host")  # có ô mật khẩu và có đích
        and _registered_parts(form["action_host"])[2] != page_registered_domain  # và đích khác tên miền gốc
    ))
    external_sensitive_form_count = min(100, sum(  # Đếm form nhạy cảm gửi sang tên miền khác
        1 for form in content["forms"]  # duyệt từng form
        if form.get("has_sensitive_field") and form.get("action_host")  # có ô nhạy cảm và có đích
        and _registered_parts(form["action_host"])[2] != page_registered_domain  # và đích khác tên miền gốc
    ))
    refresh_domains = sorted({  # Các tên miền mà trang tự chuyển tới
        _registered_parts(target)[2] for target in behavior.get("meta_refresh_target_domains", []) if target  # lấy tên miền gốc của từng đích
    })[:10]  # Tối đa 10
    behavior_features = {  # behavior_features: nhóm đặc trưng hành vi
        **behavior,  # Giữ các giá trị đã có
        "external_link_count": content["external_link_count"],  # Số liên kết ra ngoài
        "external_link_domains": external_hosts[:10],  # Các tên miền ngoài, tối đa 10
        "external_form_count": external_form_count,  # Số form gửi ra ngoài
        "external_password_form_count": external_password_form_count,  # Số form mật khẩu gửi ra ngoài
        "external_sensitive_form_count": external_sensitive_form_count,  # Số form nhạy cảm gửi ra ngoài
        "password_form_count": content["password_form_count"],  # Số form có ô mật khẩu
        "sensitive_field_form_count": sum(bool(form.get("has_sensitive_field")) for form in content["forms"]),  # Số form có ô nhạy cảm
        "meta_refresh_count": min(50, int(behavior.get("meta_refresh_count", 0))),  # Số thẻ tự chuyển trang
        "meta_refresh_target_domains": refresh_domains,  # Các tên miền tự chuyển tới
        "brand_mentions": mentioned_brands[:10],  # Các thương hiệu được nhắc
    }
    return {  # Trả về mọi nhóm đặc trưng
        "feature_schema_version": "phishing_features_v1",  # Phiên bản của bộ đặc trưng
        "url": prepared["safe_url"],  # URL an toàn
        "domain": host,  # Tên miền
        "url_features": url_features,  # Nhóm URL
        "public_url_feed": public_url_feed,  # Kết quả tra danh sách công khai
        "content_features": {  # Nhóm nội dung
            "title": title,  # Tiêu đề
            "text_length": content["text_length"],  # Độ dài chữ
            "form_count": content["form_count"],  # Số form
            "password_form_count": content["password_form_count"],  # Số form mật khẩu
            "external_link_count": content["external_link_count"],  # Số liên kết ngoài
            "script_count": content["script_count"],  # Số script
            "iframe_count": content["iframe_count"],  # Số iframe
            "has_favicon": content["has_favicon"],  # Có favicon không
            "keyword_categories": {key: {"count": len(value), "matches": value} for key, value in keyword_matches.items()},  # Số từ khóa và từ khớp của từng nhóm
            "brand_mentions": mentioned_brands[:10],  # Thương hiệu được nhắc
            "forms": content["forms"],  # Danh sách form
            "links": content["links"],  # Danh sách liên kết
            # Text is transient adapter input only; omitted from API output and
            # never saved by this pipeline.
            "visible_text": visible_text,  # Chữ trên trang, chỉ dùng tạm, không lưu
        },
        "behavior_features": behavior_features,  # Nhóm hành vi
    }
