"""Download the OpenPhish Community text feed to the local ignored data folder."""  # Mô tả file: tải danh sách URL lừa đảo OpenPhish về máy
from __future__ import annotations  # Cho phép viết gợi ý kiểu dữ liệu theo cú pháp mới

import hashlib  # hashlib: tính mã băm như SHA-256
import json  # json: đọc/ghi dữ liệu JSON
import sys  # sys: thao tác với trình thông dịch Python (đường dẫn import, module đã nạp)
from datetime import datetime, timezone  # datetime, timezone: ngày giờ và múi giờ
from pathlib import Path  # Path: xử lý đường dẫn file/thư mục
from urllib.request import Request, urlopen  # Request, urlopen: gửi yêu cầu HTTP


PROJECT_ROOT = Path(__file__).resolve().parents[2]  # Thư mục gốc dự án
BACKEND_ROOT = PROJECT_ROOT / "backend"  # Thư mục backend
sys.path.insert(0, str(BACKEND_ROOT))  # Cho Python tìm module trong backend
from services.pipelines.public_phishing_feed import canonical_feed_key  # noqa: E402


FEED_URL = "https://raw.githubusercontent.com/openphish/public_feed/refs/heads/main/feed.txt"  # Địa chỉ tải danh sách
USER_AGENT = "AI-Multimodal-Security-Extension-Academic-Research/1.0"  # Tên chương trình khai báo khi tải
MAX_BYTES = 20 * 1024 * 1024  # Tối đa 20 MB
MIN_VALID_URLS = 50  # Phải có ít nhất 50 URL hợp lệ
OUTPUT_PATH = PROJECT_ROOT / "modulePhishing" / "data" / "openphish_community.txt"  # Nơi lưu danh sách
METADATA_PATH = OUTPUT_PATH.with_suffix(OUTPUT_PATH.suffix + ".meta.json")  # File thông tin đi kèm


def main() -> int:  # Hàm chính, trả về mã kết thúc
    request = Request(FEED_URL, headers={"User-Agent": USER_AGENT, "Accept": "text/plain"})  # Tạo yêu cầu tải
    try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
        with urlopen(request, timeout=30) as response:  # Gửi yêu cầu, chờ tối đa 30 giây
            if response.status != 200:  # Máy chủ trả về lỗi
                raise RuntimeError(f"Feed source returned HTTP {response.status}.")  # thì báo lỗi
            payload = response.read(MAX_BYTES + 1)  # Đọc dư 1 byte để phát hiện file quá lớn
    except Exception as error:  # Tải bị lỗi
        raise SystemExit(f"Could not download OpenPhish Community Feed: {error}") from error  # dừng chương trình và báo lý do

    if not payload or len(payload) > MAX_BYTES:  # Rỗng hoặc quá lớn
        raise SystemExit("Feed is empty or exceeds the 20 MiB size limit; existing snapshot was left unchanged.")  # dừng, giữ nguyên danh sách cũ
    try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
        text = payload.decode("utf-8-sig")  # Đổi sang chữ
    except UnicodeDecodeError as error:  # Sai bảng mã
        raise SystemExit("Feed is not valid UTF-8; existing snapshot was left unchanged.") from error  # dừng, giữ nguyên danh sách cũ
    valid_urls = {  # Tập các URL hợp lệ, không trùng
        key for line in text.splitlines()  # duyệt từng dòng
        if (key := canonical_feed_key(line.strip()))  # chỉ giữ dòng chuẩn hóa được
    }
    if len(valid_urls) < MIN_VALID_URLS:  # Quá ít URL hợp lệ
        raise SystemExit(  # dừng chương trình
            f"Feed contained only {len(valid_urls)} valid unique URLs; existing snapshot was left unchanged."  # giữ nguyên danh sách cũ
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)  # Tạo thư mục nếu chưa có
    temporary_path = OUTPUT_PATH.with_suffix(OUTPUT_PATH.suffix + ".tmp")  # File tạm
    temporary_path.write_bytes(payload)  # Ghi vào file tạm trước
    temporary_path.replace(OUTPUT_PATH)  # rồi mới thay file chính, tránh hỏng giữa chừng
    fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")  # Thời điểm tải (giờ UTC)
    metadata = {  # Thông tin đi kèm
        "source": "OpenPhish Community Feed",  # Tên nguồn
        "source_url": FEED_URL,  # Địa chỉ nguồn
        "fetched_at_utc": fetched_at,  # Thời điểm tải
        "record_count": len(valid_urls),  # Số URL
        "sha256": hashlib.sha256(payload).hexdigest(),  # Mã băm của file
    }
    temporary_metadata = METADATA_PATH.with_suffix(METADATA_PATH.suffix + ".tmp")  # File thông tin tạm
    temporary_metadata.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")  # Ghi thông tin vào file tạm
    temporary_metadata.replace(METADATA_PATH)  # Thay file thông tin chính
    print(f"Saved {len(valid_urls):,} valid unique URLs to {OUTPUT_PATH}")  # Báo số URL đã lưu
    print(f"Snapshot time: {fetched_at}")  # Báo thời điểm tải
    print("The feed stays local and is excluded from Git; do not redistribute it.")  # Nhắc không chia sẻ lại danh sách
    return 0  # Kết thúc thành công


if __name__ == "__main__":  # Chỉ chạy khi file được gọi trực tiếp
    raise SystemExit(main())  # Chạy hàm chính và trả mã kết thúc
