"""Collect metadata for ScamWeb's phishing-page candidate set.

This does not fetch live sites, MHTML, or image bytes. The exported URLs are
defanged, and row indices point to the pinned Hugging Face samples split.
"""
from __future__ import annotations  # Cho phép viết gợi ý kiểu dữ liệu theo cú pháp mới

import csv  # csv: đọc/ghi file CSV
import json  # json: đọc/ghi dữ liệu JSON
import time  # time: đo thời gian
import urllib.error  # urllib.error: các lỗi khi tải
import urllib.parse  # urllib.parse: ghép và mã hóa URL
import urllib.request  # urllib.request: tải dữ liệu qua HTTP
from pathlib import Path  # Path: xử lý đường dẫn file/thư mục


DATASET = "kirco567/ScamWeb-Dataset"  # Tên bộ dữ liệu trên Hugging Face
CONFIG = "samples"  # Cấu hình của bộ dữ liệu
SPLIT = "full"  # Phần dữ liệu cần lấy
BASE = "https://datasets-server.huggingface.co/rows"  # Địa chỉ API đọc từng dòng dữ liệu
HUB_API = f"https://huggingface.co/api/datasets/{DATASET}"  # Địa chỉ API đọc thông tin bộ dữ liệu
OUT = Path(__file__).resolve().parents[1] / "data" / "scamweb_phishing_candidates.csv"  # File CSV kết quả
REPORT = Path(__file__).resolve().parents[1] / "reports" / "paired_deepfake_phishing_fusion_v1" / "scamweb_candidate_collection.json"  # File báo cáo
PAGE_SIZE = 20  # Mỗi lần lấy 20 dòng
THROTTLE_SECONDS = 0.25  # Nghỉ 0.25 giây giữa các lần để không gây quá tải


def get_json(url: str, retries: int = 5) -> dict:  # Tải JSON, tự thử lại khi lỗi
    request = urllib.request.Request(url, headers={"User-Agent": "RHF-research-data-audit/1.0"})  # Tạo yêu cầu
    for attempt in range(retries):  # Thử tối đa retries lần
        try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
            with urllib.request.urlopen(request, timeout=60) as response:  # Gửi yêu cầu, chờ tối đa 60 giây
                return json.load(response)  # Đọc JSON và trả về
        except urllib.error.HTTPError as error:  # Máy chủ trả mã lỗi
            if error.code not in {429, 500, 502, 503, 504} or attempt == retries - 1:  # Lỗi không nên thử lại, hoặc đã hết lượt
                detail = error.read().decode("utf-8", "replace")[:500]  # lấy nội dung lỗi
                raise RuntimeError(f"Dataset API returned HTTP {error.code}: {detail}") from error  # báo lỗi
            retry_after = error.headers.get("Retry-After")  # Máy chủ yêu cầu chờ bao lâu
            delay = float(retry_after) if retry_after and retry_after.isdigit() else min(2 ** attempt, 30)  # Không yêu cầu thì chờ 1, 2, 4... giây, tối đa 30
            time.sleep(delay)  # Chờ rồi thử lại
        except Exception:  # Lỗi khác như mất mạng
            if attempt == retries - 1:  # Đã hết lượt
                raise  # thì ném lại lỗi
            time.sleep(min(2 ** attempt, 12))  # Chờ rồi thử lại
    raise RuntimeError("Dataset API retry limit reached.")  # Hết lượt vẫn không được


def rows_at(offset: int, length: int) -> list[dict]:  # Lấy một số dòng dữ liệu từ vị trí offset
    params = urllib.parse.urlencode({  # Tham số của yêu cầu
        "dataset": DATASET, "config": CONFIG, "split": SPLIT,  # Bộ dữ liệu, cấu hình, phần dữ liệu
        "offset": offset, "length": length,  # Vị trí bắt đầu và số dòng
    })
    try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
        data = get_json(f"{BASE}?{params}")  # Gửi yêu cầu
    except RuntimeError as error:  # Bắt lỗi
        if "HTTP 422" in str(error) and length > 1:  # Lỗi 422 do lấy quá nhiều dòng một lúc
            left = length // 2  # chia đôi số dòng
            return rows_at(offset, left) + rows_at(offset + left, length - left)  # lấy từng nửa rồi ghép lại
        raise  # Lỗi khác thì ném lại
    return [item["row"] for item in data.get("rows", [])]  # Trả về danh sách dòng


def defang_url(value: str) -> str:  # Làm URL không bấm được để tránh mở nhầm trang lừa đảo
    value = str(value or "")  # Đổi sang chữ
    value = value.replace("https://", "hxxps://").replace("http://", "hxxp://")  # Đổi http thành hxxp
    scheme, sep, rest = value.partition("://")  # Tách giao thức
    if sep:  # Nếu có giao thức
        host, slash, tail = rest.partition("/")  # tách tên miền và phần sau
        host = host.replace(".", "[.]")  # Đổi dấu chấm thành [.]
        return f"{scheme}://{host}{slash}{tail}"  # Ghép lại
    return value  # Trả về URL


def candidate_from(row_index: int, row: dict, revision: str) -> dict | None:  # Đổi một dòng dữ liệu thành ứng viên, không phù hợp thì None
    if str(row.get("category", "")).casefold() != "scam":  # Không phải trang lừa đảo
        return None  # thì bỏ
    if str(row.get("scam_type", "")).strip().casefold() != "phishing":  # Không phải loại phishing
        return None  # thì bỏ
    image = row.get("image") or {}  # Thông tin ảnh chụp màn hình
    annotation = row.get("annotations_json") or ""  # Phần chú thích bằng chứng
    return {  # Tạo ứng viên
        "sample_id": row.get("sample_id", ""),  # Mã mẫu
        "source_id": row.get("source_id", ""),  # Mã nguồn
        "row_index": row_index,  # Vị trí dòng trong bộ dữ liệu
        "dataset_revision": revision,  # Phiên bản bộ dữ liệu
        "page_type": "credential/payment phishing candidate",  # Loại trang
        "scam_type": row.get("scam_type", ""),  # Loại lừa đảo
        "language": row.get("language", ""),  # Ngôn ngữ
        "title": row.get("title", ""),  # Tiêu đề
        "source_url_defanged": defang_url(row.get("url", "")),  # URL đã làm mất tác dụng
        "description": row.get("description", ""),  # Mô tả
        "evidence_annotations_json": annotation if isinstance(annotation, str) else json.dumps(annotation, ensure_ascii=False),  # Bằng chứng dạng JSON
        "screenshot_available": bool(row.get("image_available")),  # Có ảnh chụp màn hình không
        "screenshot_width": image.get("width", "") if isinstance(image, dict) else "",  # Chiều rộng ảnh
        "screenshot_height": image.get("height", "") if isinstance(image, dict) else "",  # Chiều cao ảnh
        "media_deepfake_label": "",  # Nhãn deepfake: để trống, chờ người gán
        "claim_link_label": "",  # Nhãn liên hệ ảnh-nội dung: để trống
        "action_link_label": "",  # Nhãn liên hệ ảnh-hành động: để trống
        "sensitive_action_label": "",  # Nhãn hành động nhạy cảm: để trống
        "paired_status": "NEEDS_MEDIA_AND_RELATION_ANNOTATION",  # Trạng thái: còn cần gán nhãn
        "license": "CC BY 4.0 for contributor-held annotations; third-party page content retains original rights",  # Giấy phép dữ liệu
    }


def main() -> None:  # Hàm chính
    info = get_json(HUB_API)  # Lấy thông tin bộ dữ liệu
    revision = str(info.get("sha", ""))  # Phiên bản hiện tại
    if not revision:  # Không có phiên bản
        raise RuntimeError("Could not pin the current dataset revision.")  # báo lỗi
    meta = rows_at(0, 1)  # Thử đọc dòng đầu tiên
    if not meta:  # Không đọc được
        raise RuntimeError("Could not read the dataset's first row.")  # báo lỗi
    total = 5658  # Frozen benchmark size in the dataset card; checked again at the tail.
    last = rows_at(total - 1, 1)  # Đọc thử dòng cuối để kiểm tra số dòng
    if not last:  # Không có dòng cuối
        raise RuntimeError("The pinned benchmark row count changed; review the dataset card before continuing.")  # nghĩa là bộ dữ liệu đã thay đổi, báo lỗi

    first_scam = rows_at(2242, 1)[0]  # Dòng được cho là trang lừa đảo đầu tiên
    preceding_row = rows_at(2241, 1)[0]  # Dòng ngay trước đó
    start_offset = 2242 if first_scam.get("category") == "scam" and preceding_row.get("category") == "benign" else 0  # Đúng ranh giới thì bắt đầu từ đó, sai thì quét từ đầu
    offsets = list(range(start_offset, total, PAGE_SIZE))  # Các vị trí cần lấy
    candidates: list[dict] = []  # candidates: danh sách ứng viên
    completed = 0  # Số lần đã lấy
    for offset in offsets:  # Duyệt từng vị trí
        rows = rows_at(offset, min(PAGE_SIZE, total - offset))  # Lấy một trang dữ liệu
        for within, row in enumerate(rows):  # Duyệt từng dòng
            record = candidate_from(offset + within, row, revision)  # Đổi thành ứng viên
            if record:  # Nếu phù hợp
                candidates.append(record)  # thì lưu lại
        completed += 1  # Tăng số lần đã lấy
        if completed % 25 == 0 or completed == len(offsets):  # Cứ 25 lần hoặc lần cuối
            print(f"Fetched {completed}/{len(offsets)} metadata pages; candidates={len(candidates)}", flush=True)  # in tiến độ
        time.sleep(THROTTLE_SECONDS)  # Nghỉ một chút

    final_info = get_json(HUB_API)  # Kiểm tra lại phiên bản sau khi lấy xong
    if final_info.get("sha") != revision:  # Bộ dữ liệu đổi giữa chừng
        raise RuntimeError("ScamWeb changed during collection; discard this CSV and rerun against a stable revision.")  # báo lỗi, phải chạy lại

    candidates.sort(key=lambda item: item["row_index"])  # Sắp xếp theo vị trí dòng
    OUT.parent.mkdir(parents=True, exist_ok=True)  # Tạo thư mục kết quả
    REPORT.parent.mkdir(parents=True, exist_ok=True)  # Tạo thư mục báo cáo
    if candidates:  # Có ứng viên
        with OUT.open("w", newline="", encoding="utf-8-sig") as handle:  # mở file CSV để ghi
            writer = csv.DictWriter(handle, fieldnames=list(candidates[0]))  # tạo bộ ghi với tên cột
            writer.writeheader()  # ghi dòng tiêu đề
            writer.writerows(candidates)  # ghi các ứng viên
    report = {  # Nội dung báo cáo
        "dataset": DATASET,  # Tên bộ dữ liệu
        "dataset_revision": revision,  # Phiên bản
        "split": SPLIT,  # Phần dữ liệu
        "rows_scanned": total,  # Số dòng đã quét
        "phishing_candidates": len(candidates),  # Số ứng viên
        "screenshots_available": sum(bool(row["screenshot_available"]) for row in candidates),  # Số ứng viên có ảnh chụp
        "candidate_csv": str(OUT),  # File CSV
        "collection_scope": "metadata and screenshot availability only; no live URLs, MHTML, or image bytes fetched",  # Phạm vi: chỉ lấy thông tin mô tả, không mở trang thật
        "license_note": "Use screenshots locally for research only after reviewing third-party content rights; do not redistribute them by default.",  # Lưu ý về bản quyền
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")  # Ghi báo cáo
    print(json.dumps(report, ensure_ascii=False, indent=2))  # In báo cáo


if __name__ == "__main__":  # Chỉ chạy khi file được gọi trực tiếp
    main()  # Gọi hàm chính
