"""Local exact-match lookup for a fresh OpenPhish Community URL snapshot.

This module only parses the submitted URL and local feed. It never contacts the
submitted site, follows redirects, or sends candidate URLs to the feed source.
"""
from __future__ import annotations  # Cho phép viết gợi ý kiểu dữ liệu theo cú pháp mới

import json  # json: đọc/ghi dữ liệu JSON
from datetime import datetime, timezone  # datetime, timezone: ngày giờ và múi giờ
from functools import lru_cache  # lru_cache: ghi nhớ kết quả hàm để khỏi tính lại
from pathlib import Path  # Path: xử lý đường dẫn file/thư mục
from urllib.parse import urlsplit  # urlsplit: tách URL thành từng phần


FEED_SOURCE = "OpenPhish Community Feed"  # Tên nguồn dữ liệu: OpenPhish
MAX_FEED_BYTES = 20 * 1024 * 1024  # File tối đa 20 MB
MAX_FEED_URLS = 250_000  # Tối đa 250.000 URL


def canonical_feed_key(value: str) -> str | None:  # Đưa URL về dạng chuẩn để so sánh
    """Return an exact host/path/query key; scheme and fragment are excluded."""  # Mô tả hàm: giữ tên miền, đường dẫn, tham số; bỏ giao thức và phần sau dấu #
    try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
        candidate = str(value or "").strip()  # Bỏ khoảng trắng hai đầu
        parts = urlsplit(candidate)  # Tách URL
        if parts.scheme.lower() not in {"http", "https"} or not parts.hostname:  # Không phải http/https hoặc thiếu tên miền
            return None  # thì bỏ
        if parts.username is not None or parts.password is not None:  # URL có chứa tên đăng nhập/mật khẩu
            return None  # thì bỏ
        host = parts.hostname.encode("idna").decode("ascii").lower().rstrip(".")  # Đổi tên miền có dấu sang dạng ASCII, viết thường
        if not host:  # Tên miền rỗng
            return None  # thì bỏ
        port = parts.port  # Lấy số cổng
        if (parts.scheme.lower() == "http" and port == 80) or (parts.scheme.lower() == "https" and port == 443):  # Cổng mặc định (80 cho http, 443 cho https)
            port = None  # thì không cần ghi
        authority = f"[{host}]" if ":" in host else host  # Địa chỉ IPv6 phải đặt trong ngoặc vuông
        if port is not None:  # Có cổng riêng
            authority = f"{authority}:{port}"  # thì ghép thêm cổng
        path = parts.path or "/"  # Đường dẫn rỗng thì coi là "/"
        return f"{authority}{path}" + (f"?{parts.query}" if parts.query else "")  # Ghép tên miền, đường dẫn và tham số
    except (UnicodeError, ValueError):  # URL sai định dạng
        return None  # thì bỏ


@lru_cache(maxsize=8)  # Ghi nhớ 8 kết quả đọc file gần nhất
def _read_feed(path_text: str, mtime_ns: int, size: int) -> tuple[frozenset[str], int, bool]:  # Đọc file danh sách; tham số thời gian sửa giúp đọc lại khi file đổi
    if size <= 0 or size > MAX_FEED_BYTES:  # File rỗng hoặc quá lớn
        return frozenset(), 0, False  # trả về danh sách rỗng, không hợp lệ
    try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
        lines = Path(path_text).read_text(encoding="utf-8-sig").splitlines()  # Đọc file thành các dòng
    except (OSError, UnicodeError):  # Không đọc được
        return frozenset(), 0, False  # trả về danh sách rỗng, không hợp lệ
    keys: set[str] = set()  # keys: tập URL đã chuẩn hóa, không trùng
    for line in lines:  # Duyệt từng dòng
        value = line.strip()  # Bỏ khoảng trắng hai đầu
        if not value or value.startswith("#"):  # Dòng trống hoặc dòng ghi chú
            continue  # thì bỏ qua
        key = canonical_feed_key(value)  # Đưa URL về dạng chuẩn
        if key:  # URL hợp lệ
            keys.add(key)  # thì thêm vào tập
            if len(keys) >= MAX_FEED_URLS:  # Đủ số lượng tối đa
                break  # thì dừng
    return frozenset(keys), len(keys), bool(keys)  # Trả về tập URL, số lượng, có hợp lệ không


def _feed_timestamp(path: Path, modified_at: float) -> datetime:  # Lấy thời điểm danh sách được tải về
    metadata_path = path.with_suffix(path.suffix + ".meta.json")  # File thông tin đi kèm: tên file + .meta.json
    try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))  # Đọc file thông tin
        timestamp = str(metadata.get("fetched_at_utc", "")).replace("Z", "+00:00")  # Lấy thời điểm tải, đổi chữ Z thành múi giờ chuẩn
        value = datetime.fromisoformat(timestamp)  # Đổi chuỗi thành ngày giờ
        if value.tzinfo is None:  # Thiếu múi giờ
            value = value.replace(tzinfo=timezone.utc)  # thì coi là giờ UTC
        return value.astimezone(timezone.utc)  # Trả về theo giờ UTC
    except (OSError, ValueError, TypeError, json.JSONDecodeError):  # Không đọc được file thông tin
        return datetime.fromtimestamp(modified_at, tz=timezone.utc)  # thì dùng thời điểm sửa file


def lookup_public_url(value: str, settings) -> dict:  # Tra một URL trong danh sách lừa đảo công khai
    """Check one sanitized URL against a fresh local snapshot without fuzzy matching."""  # Mô tả hàm: chỉ khớp chính xác, không đoán gần đúng
    path = Path(settings.public_phishing_feed_path)  # Đường dẫn file danh sách
    result = {  # Kết quả mặc định
        "source": FEED_SOURCE,  # Nguồn
        "status": "NOT_CONFIGURED",  # Chưa cấu hình
        "updated_at_utc": None,  # Chưa có thời điểm cập nhật
        "entry_count": 0,  # Chưa có URL nào
        "match": False,  # Không khớp
        "match_type": None,  # Chưa có kiểu khớp
    }
    try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
        stat = path.stat()  # Lấy dung lượng và thời điểm sửa file
    except OSError:  # Không có file
        return result  # trả về kết quả mặc định
    if stat.st_size <= 0 or stat.st_size > MAX_FEED_BYTES:  # File rỗng hoặc quá lớn
        return {**result, "status": "INVALID"}  # trả về trạng thái không hợp lệ

    updated_at = _feed_timestamp(path, stat.st_mtime)  # Thời điểm danh sách được cập nhật
    age_hours = (datetime.now(timezone.utc) - updated_at).total_seconds() / 3600  # Danh sách đã cũ bao nhiêu giờ
    updated_text = updated_at.isoformat(timespec="seconds").replace("+00:00", "Z")  # Đổi thời điểm sang chữ
    if age_hours < -1:  # Thời điểm nằm ở tương lai hơn 1 giờ
        return {**result, "status": "INVALID", "updated_at_utc": updated_text}  # là dữ liệu sai
    if age_hours > int(settings.phishing_url_feed_max_age_hours):  # Cũ hơn thời hạn cho phép
        return {**result, "status": "STALE", "updated_at_utc": updated_text}  # báo hết hạn, không dùng để kết luận

    entries, count, valid = _read_feed(str(path.resolve()), stat.st_mtime_ns, stat.st_size)  # Đọc danh sách
    if not valid:  # Danh sách không hợp lệ
        return {**result, "status": "INVALID", "updated_at_utc": updated_text}  # trả về trạng thái không hợp lệ
    key = canonical_feed_key(value)  # Đưa URL cần tra về dạng chuẩn
    return {  # Trả về kết quả
        **result,  # Giữ các giá trị mặc định
        "status": "READY",  # Trạng thái sẵn sàng
        "updated_at_utc": updated_text,  # Thời điểm cập nhật
        "entry_count": count,  # Số URL trong danh sách
        "match": bool(key and key in entries),  # URL có trong danh sách không
        "match_type": "EXACT_HOST_PATH_QUERY" if key and key in entries else None,  # Kiểu khớp: đúng tên miền, đường dẫn và tham số
    }
