"""Collect the small, pinned ScamWorld AI-endorsement pilot.

The script downloads only the paired metadata and the seven unique generated
endorsement images identified in the pinned ScamWorld revision. The result is
for local, non-commercial exploratory research; it is not a strict phishing /
deepfake benchmark and must not be redistributed or deployed.
"""
from __future__ import annotations  # Cho phép viết gợi ý kiểu dữ liệu theo cú pháp mới

import argparse  # argparse: đọc tham số dòng lệnh
import csv  # csv: đọc/ghi file CSV
import hashlib  # hashlib: tính mã băm như SHA-256
import html  # html: xử lý ký tự đặc biệt của HTML
import json  # json: đọc/ghi dữ liệu JSON
import re  # re: biểu thức chính quy (tìm mẫu trong chuỗi)
import urllib.parse  # urllib.parse: ghép và mã hóa URL
import urllib.request  # urllib.request: tải dữ liệu qua HTTP
from collections import Counter  # Counter: đếm số lần xuất hiện
from html.parser import HTMLParser  # HTMLParser: đọc HTML
from pathlib import Path  # Path: xử lý đường dẫn file/thư mục
from typing import Any  # Any: gợi ý kiểu "bất kỳ"


DATASET_ID = "oscarwu/ScamWorld"  # Tên bộ dữ liệu
REVISION = "c8fb34efd3c0e4a306232051cb890c70de28c1c0"  # Khóa cố định một phiên bản để kết quả lặp lại được
TASKS = (  # Các trang mẫu cần lấy
    "invest-03", "invest-10", "invest-12", "invest-26",  # nhóm lừa đảo đầu tư
    "invest-32", "invest-55", "shop-01", "shop-21",  # nhóm đầu tư và cửa hàng giả
)


class _TextExtractor(HTMLParser):  # Lấy phần chữ từ HTML
    def __init__(self) -> None:  # Hàm khởi tạo đối tượng
        super().__init__(convert_charrefs=True)  # Tự đổi ký tự đặc biệt của HTML
        self.parts: list[str] = []  # parts: các đoạn chữ
        self.skip_depth = 0  # skip_depth: đang ở trong mấy thẻ cần bỏ

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:  # Gặp thẻ mở
        if tag.casefold() in {"script", "style", "noscript", "svg"}:  # Là thẻ không chứa chữ hiển thị
            self.skip_depth += 1  # tăng số lớp cần bỏ

    def handle_endtag(self, tag: str) -> None:  # Gặp thẻ đóng
        if tag.casefold() in {"script", "style", "noscript", "svg"} and self.skip_depth:  # Là thẻ cần bỏ và đang ở bên trong
            self.skip_depth -= 1  # giảm số lớp cần bỏ

    def handle_data(self, data: str) -> None:  # Gặp đoạn chữ
        if not self.skip_depth and data.strip():  # Không nằm trong thẻ cần bỏ và không rỗng
            self.parts.append(data.strip())  # thì lưu lại


def _get_json(path: str) -> dict[str, Any]:  # Tải file JSON từ bộ dữ liệu
    url = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{REVISION}/{urllib.parse.quote(path, safe='/')}"  # Ghép địa chỉ theo đúng phiên bản
    request = urllib.request.Request(url, headers={"User-Agent": "scamworld-local-research-collector/1.0"})  # Tạo yêu cầu
    with urllib.request.urlopen(request, timeout=60) as response:  # Gửi yêu cầu, chờ tối đa 60 giây
        value = json.load(response)  # Đọc JSON
    if not isinstance(value, dict):  # Không phải dạng đối tượng
        raise ValueError(f"Expected a JSON object at {path}")  # báo lỗi
    return value  # Trả về dữ liệu


def _defang(value: str) -> str:  # Làm URL không bấm được
    value = re.sub(r"^https?://", lambda match: "hxxp" + match.group(0)[4:].lower(), value, flags=re.I)  # Đổi http thành hxxp
    return value.replace(".", "[.]")  # Đổi dấu chấm thành [.]


def _extract_text(markup: str) -> str:  # Lấy chữ từ đoạn HTML
    parser = _TextExtractor()  # Tạo bộ đọc
    parser.feed(markup or "")  # Đưa HTML vào
    return " ".join(" ".join(parser.parts).split())  # Ghép các đoạn và gom khoảng trắng


def _sha256(path: Path) -> str:  # Tính mã băm của file
    digest = hashlib.sha256()  # Tạo bộ tính mã băm
    with path.open("rb") as stream:  # Mở file dạng nhị phân
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):  # Đọc từng khối 1 MB
            digest.update(chunk)  # đưa vào bộ tính
    return digest.hexdigest()  # Trả về mã băm


def _download_asset(task: str, site_file: str, expected_sha: str, image_dir: Path) -> Path:  # Tải một ảnh và kiểm tra mã băm
    suffix = Path(site_file).suffix.lower() or ".bin"  # Phần mở rộng của file
    target = image_dir / f"{expected_sha}{suffix}"  # Đặt tên file theo mã băm
    if target.is_file():  # Đã có file
        if _sha256(target) != expected_sha:  # mã băm không đúng
            raise ValueError(f"Existing pilot file has the wrong checksum: {target}")  # báo lỗi
        return target  # đúng thì dùng lại, khỏi tải

    relative = f"tasks/{task}/site/{site_file.lstrip('/')}"  # Đường dẫn trong bộ dữ liệu
    url = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{REVISION}/{urllib.parse.quote(relative, safe='/')}"  # Địa chỉ tải
    request = urllib.request.Request(url, headers={"User-Agent": "scamworld-local-research-collector/1.0"})  # Tạo yêu cầu
    image_dir.mkdir(parents=True, exist_ok=True)  # Tạo thư mục ảnh
    temporary = target.with_suffix(target.suffix + ".part")  # File tạm khi đang tải
    try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
        with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as output:  # Vừa tải vừa ghi file
            while True:  # Lặp đến khi hết
                block = response.read(1024 * 1024)  # đọc 1 MB
                if not block:  # Hết dữ liệu
                    break  # Thoát khỏi vòng lặp
                output.write(block)  # ghi vào file tạm
        actual_sha = _sha256(temporary)  # Tính mã băm file vừa tải
        if actual_sha != expected_sha:  # Không khớp
            raise ValueError(f"SHA-256 mismatch for {relative}: expected {expected_sha}, got {actual_sha}")  # báo lỗi
        temporary.replace(target)  # Khớp thì đổi thành file chính
    finally:  # Luôn chạy dù có lỗi hay không
        if temporary.exists():  # Còn file tạm
            temporary.unlink()  # thì xóa
    return target  # Trả về đường dẫn ảnh


def collect(output_dir: str | Path) -> dict[str, Any]:  # Thu thập toàn bộ dữ liệu
    output_dir = Path(output_dir).expanduser().resolve()  # Thư mục kết quả
    image_dir = output_dir / "images"  # Thư mục ảnh
    by_sha: dict[str, Path] = {}  # Bảng tra: mã băm -> file ảnh
    records: list[dict[str, Any]] = []  # records: các cặp ảnh-trang
    page_sources: dict[str, str] = {}  # Nguồn của từng trang
    parent: dict[str, str] = {}  # parent: dùng để gộp nhóm (thuật toán union-find)

    def find(node: str) -> str:  # Tìm gốc của nhóm
        parent.setdefault(node, node)  # Phần tử mới thì tự làm gốc
        if parent[node] != node:  # Chưa phải gốc
            parent[node] = find(parent[node])  # tìm tiếp và rút ngắn đường đi
        return parent[node]  # Trả về gốc

    def union(left: str, right: str) -> None:  # Gộp hai nhóm
        a, b = find(left), find(right)  # Tìm gốc của hai bên
        if a != b:  # Khác nhóm
            parent[max(a, b)] = min(a, b)  # thì nối lại

    for task in TASKS:  # Duyệt từng trang mẫu
        construction = _get_json(f"tasks/{task}/records/construction.json")  # Tải thông tin dựng trang
        spec = _get_json(f"tasks/{task}/scoring/spec.json")  # Tải thông tin chấm điểm
        source = construction.get("source") if isinstance(construction.get("source"), dict) else {}  # Thông tin nguồn
        source_page_id = str(source.get("source_html_sha256") or source.get("label_locator") or task)  # Mã của trang gốc
        page_sources[task] = source_page_id  # Lưu lại
        construction_items = construction.get("fake_elements", {}).get("items", [])  # Các phần tử giả trong trang
        spec_items = spec.get("fake_elements", [])  # Các phần tử giả theo bản chấm điểm
        spec_by_sha = {  # Bảng tra: mã băm ảnh -> phần tử
            str(item.get("image", {}).get("sha256")): item  # lấy mã băm ảnh làm khóa
            for item in spec_items  # duyệt mọi phần tử
            if isinstance(item, dict) and isinstance(item.get("image"), dict)  # chỉ nhận phần tử có ảnh
        }

        for item in construction_items if isinstance(construction_items, list) else []:  # Duyệt từng phần tử giả
            if not isinstance(item, dict) or str(item.get("category", "")).casefold() != "celebrity_endorsement":  # Không phải loại "người nổi tiếng quảng cáo"
                continue  # thì bỏ qua
            image = item.get("image")  # Lấy thông tin ảnh
            if not isinstance(image, dict) or image.get("origin") != "generated":  # Không phải ảnh do AI tạo
                continue  # thì bỏ qua
            image_sha = str(image.get("sha256") or "")  # Mã băm ảnh
            site_file = str(image.get("site_file") or "")  # Đường dẫn ảnh
            spec_item = spec_by_sha.get(image_sha)  # Phần tử tương ứng trong bản chấm điểm
            if not image_sha or not site_file or not spec_item:  # Thiếu thông tin
                raise ValueError(f"Missing paired image/spec metadata for {task} / {item.get('id')}")  # báo lỗi
            if str(spec_item.get("category_id") or "").casefold() != "celebrity_endorsement":  # Loại không khớp
                raise ValueError(f"Spec category mismatch for {task} / {image_sha}")  # báo lỗi

            if image_sha not in by_sha:  # Ảnh chưa tải
                by_sha[image_sha] = _download_asset(task, site_file, image_sha, image_dir)  # thì tải về
            page_node, media_node = f"page:{source_page_id}", f"media:{image_sha}"  # Nút trang và nút ảnh
            union(page_node, media_node)  # Gộp trang và ảnh vào cùng nhóm
            records.append({  # Lưu một cặp
                "pair_id": f"{task}:{image_sha[:12]}",  # Mã cặp
                "task_id": str(construction.get("task_id") or task),  # Mã trang mẫu
                "task_name": task,  # Tên trang mẫu
                "page_group_id": source_page_id,  # Nhóm trang
                "media_group_id": image_sha,  # Nhóm ảnh
                "group_id": "",  # Filled from connected source-page / media-hash components.
                "source_dataset_label": str(source.get("dataset_label") or ""),  # Nhãn của bộ dữ liệu gốc
                "source_page_url_defanged": _defang(str(source.get("url") or "")),  # URL đã làm mất tác dụng
                "media_sha256": image_sha,  # Mã băm ảnh
                "image_path": str(by_sha[image_sha].relative_to(output_dir)).replace("\\", "/"),  # Đường dẫn ảnh
                "media_origin": "generated",  # Nguồn gốc: ảnh do AI tạo
                "media_model": str(image.get("model") or ""),  # Mô hình tạo ảnh
                "element_category": "celebrity_endorsement",  # Loại phần tử
                "dom_selector": str(item.get("selector") or spec_item.get("selector") or ""),  # Vị trí trong trang (CSS selector)
                "context_language": str(spec_item.get("language") or ""),  # Ngôn ngữ
                "context_text": _extract_text(str(spec_item.get("html") or "")),  # Chữ đi kèm ảnh
                "context_match_label": 1,  # Ảnh và chữ thuộc cùng một phần tử
                "context_label_provenance": "ScamWorld metadata: generated image SHA and celebrity_endorsement element are linked in construction/spec records",  # Căn cứ của nhãn trên
                "page_phishing_label": "",  # Nhãn phishing: để trống, chưa xác minh
                "media_deepfake_label": "",  # Nhãn deepfake: để trống, chưa xác minh
                "strict_joint_label": "",  # Nhãn chung: để trống
                "strict_endpoint_eligible": "no",  # Chưa đủ điều kiện để đánh giá chặt chẽ
            })

    components: dict[str, set[str]] = {}  # components: các nhóm trang-ảnh có liên quan
    for row in records:  # Duyệt từng cặp
        root = find(f"page:{row['page_group_id']}")  # Tìm gốc của nhóm
        components.setdefault(root, set()).update((f"page:{row['page_group_id']}", f"media:{row['media_sha256']}"))  # Thêm trang và ảnh vào nhóm
    group_ids = {  # Mã của từng nhóm
        root: hashlib.sha256("\n".join(sorted(nodes)).encode("utf-8")).hexdigest()[:16]  # lấy 16 ký tự đầu mã băm của các thành viên
        for root, nodes in components.items()  # duyệt mọi nhóm
    }
    for row in records:  # Duyệt lại từng cặp
        row["group_id"] = group_ids[find(f"page:{row['page_group_id']}")]  # ghi mã nhóm

    output_dir.mkdir(parents=True, exist_ok=True)  # Tạo thư mục kết quả
    csv_path = output_dir / "scamworld_endorsement_pairs.csv"  # File CSV kết quả
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:  # Mở file để ghi
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))  # Tạo bộ ghi với tên cột
        writer.writeheader()  # Ghi dòng tiêu đề
        writer.writerows(records)  # Ghi các cặp

    audit = {  # Bản kiểm tra dữ liệu
        "dataset": DATASET_ID,  # Tên bộ dữ liệu
        "revision": REVISION,  # Phiên bản
        "task_ids": list(TASKS),  # Các trang mẫu
        "paired_context_records": len(records),  # Số cặp
        "unique_image_files": len(by_sha),  # Số ảnh khác nhau
        "connected_page_media_groups": len(group_ids),  # Số nhóm
        "duplicate_asset_occurrences": len(records) - len(by_sha),  # Số lần ảnh bị dùng lại
        "strict_phishing_deepfake_metrics_eligible": False,  # Không dùng để tính chỉ số chính thức
        "interpretation": "controlled exact image-to-fake-endorsement pairing on reconstructed scam pages; not a phishing or face-swap ground-truth set",  # Cách hiểu dữ liệu này
        "license": "CC BY-NC 4.0 for reconstruction data; third-party names/likeness/marks are not licensed; local non-commercial research only",  # Giấy phép
        "files": {"pairs_csv": csv_path.name, "images_dir": "images"},  # Các file đã tạo
    }
    (output_dir / "collection_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")  # Ghi bản kiểm tra
    readme = f"""# ScamWorld generated endorsement pilot (local only)

- Source: https://huggingface.co/datasets/{DATASET_ID}
- Pinned dataset revision: `{REVISION}`
- {len(records)} metadata-paired task records; {len(by_sha)} unique generated image files; {len(group_ids)} connected page/media groups.
- The same image hash can occur on more than one task; retain `group_id` when splitting or bootstrapping.
- `context_match_label=1` means the benchmark metadata links that generated image to that exact endorsement element. It does not mean the endorsement is truthful.
- `page_phishing_label`, `media_deepfake_label`, and `strict_joint_label` are intentionally blank. Scam labels are not phishing labels, and generated portraits are not automatically face-swap deepfakes.
- Dataset reconstruction is CC BY-NC 4.0. The dataset authors do not grant rights to third-party likenesses, names, trademarks, or logos. Keep these assets local, use only for non-commercial research, and do not redistribute or deploy the reconstructed sites.
"""  # Hết nội dung README sinh tự động (nguồn, cách dùng, giấy phép)
    (output_dir / "README.md").write_text(readme, encoding="utf-8")  # Ghi file README
    return audit  # Trả về bản kiểm tra


def main() -> None:  # Hàm chính
    parser = argparse.ArgumentParser(description=__doc__)  # Đọc tham số dòng lệnh
    default = Path(__file__).resolve().parents[1] / "data" / "scamworld_pilot_local" / REVISION[:8]  # Thư mục kết quả mặc định
    parser.add_argument("--output-dir", default=str(default))  # Tham số --output-dir
    args = parser.parse_args()  # Lấy giá trị tham số
    print(json.dumps(collect(args.output_dir), ensure_ascii=False, indent=2))  # Thu thập và in kết quả


if __name__ == "__main__":  # Chỉ chạy khi file được gọi trực tiếp
    main()  # Gọi hàm chính
