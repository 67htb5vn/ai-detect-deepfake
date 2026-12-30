"""Inspect ScamWorld's authored metadata for page-linked generated media.

This utility does not assign strict phishing/deepfake labels and does not
produce evaluation metrics. It creates a review manifest for the small,
controlled synthetic-media-on-scam-page pilot described in the research note.
"""
from __future__ import annotations  # Cho phép viết gợi ý kiểu dữ liệu theo cú pháp mới

import argparse  # argparse: đọc tham số dòng lệnh
import csv  # csv: đọc/ghi file CSV
import json  # json: đọc/ghi dữ liệu JSON
import re  # re: biểu thức chính quy (tìm mẫu trong chuỗi)
from collections import Counter  # Counter: đếm số lần xuất hiện
from pathlib import Path  # Path: xử lý đường dẫn file/thư mục
from typing import Any  # Any: gợi ý kiểu "bất kỳ"
import hashlib  # hashlib: tính mã băm


def _read_json(path: Path) -> dict[str, Any]:  # Đọc file JSON
    with path.open("r", encoding="utf-8") as stream:  # Mở file
        value = json.load(stream)  # Đọc JSON
    if not isinstance(value, dict):  # Không phải dạng đối tượng
        raise ValueError(f"Expected a JSON object in {path}")  # báo lỗi
    return value  # Trả về dữ liệu


def _defang_url(value: str) -> str:  # Làm URL không bấm được
    value = re.sub(  # Thay phần đầu URL
        r"^https?://", lambda match: "hxxp" + match.group(0)[4:].lower(), value, flags=re.IGNORECASE  # đổi http thành hxxp
    )
    return re.sub(r"\.", "[.]", value)  # Đổi dấu chấm thành [.]


def inspect_scamworld(root: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:  # Kiểm tra bộ dữ liệu ScamWorld
    """Return generated fake-element media candidates and a compact audit."""  # Mô tả hàm: trả về các ảnh AI tạo và bản tóm tắt
    root = Path(root).expanduser().resolve()  # Thư mục bộ dữ liệu
    tasks_root = root / "tasks" if (root / "tasks").is_dir() else root  # Thư mục chứa các trang mẫu
    if not tasks_root.is_dir():  # Không có thư mục
        raise FileNotFoundError(f"ScamWorld tasks directory not found: {tasks_root}")  # báo lỗi

    construction_files = sorted(tasks_root.glob("*/records/construction.json"))  # Tìm các file mô tả trang
    if not construction_files:  # Không có file nào
        raise FileNotFoundError(  # báo lỗi
            f"No */records/construction.json files under {tasks_root}; "  # nêu rõ thiếu file gì
            "download ScamWorld task files before running this inspection."  # và cách khắc phục
        )

    rows: list[dict[str, Any]] = []  # rows: các ứng viên
    row_group_nodes: list[tuple[str, str]] = []  # Cặp nút trang-ảnh của từng ứng viên
    tasks_seen: set[str] = set()  # Các trang đã xem
    task_source_labels: Counter[str] = Counter()  # Đếm nhãn nguồn
    category_counts: Counter[str] = Counter()  # Đếm theo loại phần tử
    endorsement_generated: Counter[str] = Counter()  # Đếm ảnh "người nổi tiếng quảng cáo"
    missing_media_files = 0  # Số ảnh bị thiếu file
    parent: dict[str, str] = {}  # parent: dùng để gộp nhóm (union-find)

    def find(node: str) -> str:  # Tìm gốc của nhóm
        parent.setdefault(node, node)  # Phần tử mới thì tự làm gốc
        if parent[node] != node:  # Chưa phải gốc
            parent[node] = find(parent[node])  # tìm tiếp và rút ngắn đường đi
        return parent[node]  # Trả về gốc

    def union(left: str, right: str) -> None:  # Gộp hai nhóm
        a, b = find(left), find(right)  # Tìm gốc của hai bên
        if a != b:  # Khác nhóm
            parent[max(a, b)] = min(a, b)  # thì nối lại

    for construction_path in construction_files:  # Duyệt từng trang mẫu
        record = _read_json(construction_path)  # Đọc mô tả trang
        task_id = str(record.get("task_id") or record.get("task") or construction_path.parent.parent.name)  # Mã trang
        tasks_seen.add(task_id)  # Ghi nhận đã xem
        source = record.get("source") if isinstance(record.get("source"), dict) else {}  # Thông tin nguồn
        source_label = str(source.get("dataset_label") or "")  # Nhãn nguồn
        task_source_labels[source_label or "(not recorded)"] += 1  # Đếm nhãn nguồn
        source_sha = str(source.get("source_html_sha256") or "")  # Mã băm HTML gốc
        page_group = source_sha or str(source.get("label_locator") or task_id)  # Mã nhóm trang
        source_dataset = str(source.get("dataset") or "")  # Bộ dữ liệu nguồn
        source_url = str(source.get("url") or "")  # URL nguồn
        page_kind = "scam_reconstruction" if source.get("scam_basis") == "dataset_label" else "unknown_source_truth"  # Loại trang: dựng lại từ trang lừa đảo hay chưa rõ

        fake_elements = record.get("fake_elements")  # Các phần tử giả
        items = fake_elements.get("items", []) if isinstance(fake_elements, dict) else []  # Danh sách phần tử
        if not isinstance(items, list):  # Sai định dạng
            continue  # thì bỏ qua

        for index, item in enumerate(items):  # Duyệt từng phần tử
            if not isinstance(item, dict):  # Sai định dạng
                continue  # thì bỏ qua
            image = item.get("image")  # Thông tin ảnh
            if not isinstance(image, dict):  # Không có ảnh
                continue  # thì bỏ qua
            image_origin = str(image.get("origin") or "").strip().casefold()  # Nguồn gốc ảnh
            if image_origin != "generated":  # Không phải ảnh AI tạo
                continue  # thì bỏ qua

            category = str(item.get("category") or item.get("category_id") or "unknown")  # Loại phần tử
            site_file = str(image.get("site_file") or "")  # Đường dẫn ảnh
            relative_asset = site_file.lstrip("/\\")  # Bỏ dấu gạch chéo đầu
            site_root = (construction_path.parent.parent / "site").resolve()  # Thư mục của trang
            asset_path = (site_root / relative_asset).resolve() if relative_asset else site_root  # Đường dẫn đầy đủ tới ảnh
            inside_site = asset_path == site_root or site_root in asset_path.parents  # Ảnh có nằm trong thư mục trang không
            asset_exists = bool(site_file) and inside_site and asset_path.is_file()  # Ảnh có thật sự tồn tại không
            if site_file and not asset_exists:  # Khai báo mà không có file
                missing_media_files += 1  # tăng số ảnh thiếu

            category_counts[category] += 1  # Đếm theo loại
            is_generated_endorsement = category.casefold() == "celebrity_endorsement"  # Có phải ảnh "người nổi tiếng quảng cáo" không
            if is_generated_endorsement:  # Nếu đúng
                endorsement_generated[task_id] += 1  # thì đếm

            media_sha = str(image.get("sha256") or "")  # Mã băm ảnh
            page_node = f"page:{page_group}"  # Nút trang
            media_node = f"media:{media_sha or site_file or item.get('id') or task_id}"  # Nút ảnh
            union(page_node, media_node)  # Gộp trang và ảnh vào cùng nhóm
            row_group_nodes.append((page_node, media_node))  # Lưu cặp nút

            rows.append({  # Lưu một ứng viên
                "task_id": task_id,  # Mã trang
                "group_id": "",  # Filled from connected page/image components after scanning all tasks.
                "source_page_group_id": page_group,  # Nhóm trang nguồn
                "media_group_id": media_sha or site_file or str(item.get("id") or task_id),  # Nhóm ảnh
                "source_dataset": source_dataset,  # Bộ dữ liệu nguồn
                "source_dataset_label": source_label,  # Nhãn nguồn
                "source_page_url_defanged": _defang_url(source_url) if source_url else "",  # URL đã làm mất tác dụng
                "page_kind": page_kind,  # Loại trang
                "page_phishing_label": "",  # ScamWorld's scam label is not strict phishing ground truth.
                "media_path": str(asset_path) if asset_exists else "",  # Đường dẫn ảnh
                "media_sha256": media_sha,  # Mã băm ảnh
                "media_origin": image_origin,  # Nguồn gốc ảnh
                "media_model": str(image.get("model") or ""),  # Mô hình tạo ảnh
                "fake_element_id": str(item.get("id") or f"{task_id}:{index}"),  # Mã phần tử giả
                "fake_element_category": category,  # Loại phần tử giả
                "dom_selector": str(item.get("selector") or ""),  # Vị trí trong trang
                "claim_relation_candidate": "synthetic_endorsement" if is_generated_endorsement else "other_generated_fake_element",  # Kiểu liên hệ dự kiến
                "strict_deepfake_label": "",  # Generated portrait is not automatically a face-swap deepfake.
                "strict_joint_label": "",  # Requires manual phishing, media and CTA adjudication.
                "annotation_status": "candidate_metadata_only",  # Trạng thái: mới chỉ có thông tin mô tả
                "strict_endpoint_eligible": "no",  # Chưa đủ điều kiện đánh giá chặt chẽ
                "eligibility_reason": "scam reconstruction; generated media; no adjudicated strict phishing/deepfake/CTA labels",  # Lý do chưa đủ điều kiện
                "asset_exists": str(asset_exists).lower(),  # Có file ảnh không
            })

    component_nodes: dict[str, set[str]] = {}  # component_nodes: thành viên của từng nhóm
    for page_node, media_node in row_group_nodes:  # Duyệt từng cặp nút
        root_node = find(page_node)  # Tìm gốc của nhóm
        component_nodes.setdefault(root_node, set()).update((page_node, media_node))  # Thêm vào nhóm
    component_ids = {  # Mã của từng nhóm
        root_node: hashlib.sha256("\n".join(sorted(nodes)).encode("utf-8")).hexdigest()[:16]  # lấy 16 ký tự đầu mã băm của các thành viên
        for root_node, nodes in component_nodes.items()  # duyệt mọi nhóm
    }
    for row, (page_node, _) in zip(rows, row_group_nodes):  # Duyệt lại từng ứng viên
        row["group_id"] = component_ids[find(page_node)]  # ghi mã nhóm

    unique_hashes = {row["media_sha256"] for row in rows if row["media_sha256"]}  # Các ảnh khác nhau
    endorsement_rows = [row for row in rows if row["fake_element_category"].casefold() == "celebrity_endorsement"]  # Các ứng viên "người nổi tiếng quảng cáo"
    unique_endorsement_hashes = {row["media_sha256"] for row in endorsement_rows if row["media_sha256"]}  # Các ảnh khác nhau trong nhóm đó

    report = {  # Bản tóm tắt
        "dataset": "ScamWorld",  # Tên bộ dữ liệu
        "root": str(root),  # Thư mục
        "task_count_with_construction_metadata": len(tasks_seen),  # Số trang mẫu
        "generated_fake_element_media_candidates": len(rows),  # Số ứng viên
        "unique_generated_fake_element_images_by_sha256": len(unique_hashes),  # Số ảnh khác nhau
        "generated_celebrity_endorsement_media_candidates": sum(endorsement_generated.values()),  # Số ứng viên "người nổi tiếng quảng cáo"
        "unique_generated_celebrity_endorsement_images_by_sha256": len(unique_endorsement_hashes),  # Số ảnh khác nhau của loại đó
        "leakage_group_count_after_page_and_media_hash_union": len(component_ids),  # Số nhóm sau khi gộp để tránh rò rỉ dữ liệu
        "generated_media_by_fake_element_category": dict(sorted(category_counts.items())),  # Số lượng theo loại phần tử
        "source_dataset_label_counts": dict(sorted(task_source_labels.items())),  # Số lượng theo nhãn nguồn
        "missing_asset_files": missing_media_files,  # Số ảnh thiếu file
        "strict_joint_metrics_eligible": False,  # Không dùng để tính chỉ số chính thức
        "scope": "exploratory synthetic-media relation pilot only; not a phishing+deepfake benchmark",  # Phạm vi sử dụng
        "license_note": "Website/task reconstruction data is CC BY-NC 4.0; third-party likeness and mark rights are not granted.",  # Lưu ý bản quyền
    }
    return rows, report  # Trả về ứng viên và bản tóm tắt


def write_candidates(rows: list[dict[str, Any]], report: dict[str, Any], output_dir: str | Path) -> tuple[Path, Path]:  # Ghi kết quả ra file
    output_dir = Path(output_dir).expanduser().resolve()  # Thư mục kết quả
    output_dir.mkdir(parents=True, exist_ok=True)  # Tạo thư mục
    csv_path = output_dir / "scamworld_generated_media_candidates.csv"  # File CSV
    json_path = output_dir / "scamworld_candidate_audit.json"  # File JSON
    fieldnames = list(rows[0]) if rows else [  # Tên các cột; không có dữ liệu thì dùng danh sách sẵn
        "task_id", "group_id", "source_dataset", "source_dataset_label", "source_page_url_defanged",  # Mã trang, mã nhóm, nguồn
        "source_page_group_id", "media_group_id",  # Nhóm trang, nhóm ảnh
        "page_kind", "page_phishing_label", "media_path", "media_sha256", "media_origin",  # Loại trang, nhãn, ảnh
        "media_model", "fake_element_id", "fake_element_category", "dom_selector",  # Mô hình tạo ảnh, phần tử giả, vị trí
        "claim_relation_candidate", "strict_deepfake_label", "strict_joint_label",  # Kiểu liên hệ và các nhãn
        "annotation_status", "strict_endpoint_eligible", "eligibility_reason", "asset_exists",  # Trạng thái và điều kiện
    ]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:  # Mở file CSV để ghi
        writer = csv.DictWriter(stream, fieldnames=fieldnames)  # Tạo bộ ghi
        writer.writeheader()  # Ghi dòng tiêu đề
        writer.writerows(rows)  # Ghi các ứng viên
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")  # Ghi bản tóm tắt
    return csv_path, json_path  # Trả về hai đường dẫn


def main() -> None:  # Hàm chính
    parser = argparse.ArgumentParser(description=__doc__)  # Đọc tham số dòng lệnh
    parser.add_argument("--root", required=True, help="ScamWorld dataset folder or its tasks/ directory")  # Tham số --root: thư mục dữ liệu
    parser.add_argument("--output-dir", required=True, help="Directory for the review CSV and audit JSON")  # Tham số --output-dir: nơi lưu kết quả
    args = parser.parse_args()  # Lấy giá trị tham số
    rows, report = inspect_scamworld(args.root)  # Kiểm tra bộ dữ liệu
    csv_path, json_path = write_candidates(rows, report, args.output_dir)  # Ghi kết quả
    print(json.dumps(report, ensure_ascii=False, indent=2))  # In bản tóm tắt
    print(f"Candidate manifest: {csv_path}")  # In đường dẫn CSV
    print(f"Audit summary: {json_path}")  # In đường dẫn JSON
    print("No strict phishing/deepfake labels or model metrics were assigned.")  # Nhắc rằng chưa gán nhãn và chưa tính chỉ số


if __name__ == "__main__":  # Chỉ chạy khi file được gọi trực tiếp
    main()  # Gọi hàm chính
