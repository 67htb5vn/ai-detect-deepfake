"""Run the trained phishing model on a URL and optional local HTML."""  # Mô tả file: chạy mô hình từ dòng lệnh với URL và file HTML (nếu có)
import argparse  # Đọc tham số dòng lệnh
import json  # json: đọc/ghi dữ liệu JSON
from pathlib import Path  # Path: xử lý đường dẫn file/thư mục

from phishing_runtime import PhishingRuntime  # Bộ chạy mô hình


def load_runtime():  # Nạp bộ chạy
    return PhishingRuntime(Path(__file__).resolve().parent)  # từ thư mục chứa file này


def main():  # Hàm chính
    parser = argparse.ArgumentParser(description=__doc__)  # Tạo bộ đọc tham số
    actions = parser.add_mutually_exclusive_group(required=True)  # Phải chọn đúng một trong hai việc
    actions.add_argument("--url")  # --url: phân tích một URL
    actions.add_argument("--self-test", action="store_true")  # --self-test: tự kiểm tra
    parser.add_argument("--html-file", type=Path)  # --html-file: file HTML trên máy
    parser.add_argument("--embedding", action="store_true")  # --embedding: lấy thêm vector đại diện
    args = parser.parse_args()  # Đọc tham số
    if args.self_test and args.html_file:  # Tự kiểm tra mà lại đưa file HTML
        parser.error("--html-file requires --url")  # báo lỗi
    runtime = load_runtime()  # Nạp bộ chạy
    if args.self_test:  # Chế độ tự kiểm tra
        path = Path(__file__).with_name("reports") / "smoke_test.json"  # File chứa kết quả mẫu
        fixture = json.loads(path.read_text(encoding="utf-8"))  # Đọc file
        url, html = fixture["url"], fixture["html"]  # Lấy URL và HTML mẫu
        result = dict(  # Chạy các trường hợp
            with_html=runtime.analyze(url, html), url_only=runtime.analyze(url),  # có HTML và chỉ có URL
            combined=runtime.analyze(url, html, include_embedding=True),  # có HTML kèm vector
            combined_url_only=runtime.analyze(url, include_embedding=True),  # chỉ URL kèm vector
        )
        for case, actual in result.items():  # Duyệt từng kết quả
            expected = fixture["expected"][case]  # Kết quả mong đợi
            if (actual["route"] != expected["route"]  # So sánh mô hình đã dùng
                    or actual["threshold"] != expected["threshold"]  # ngưỡng
                    or abs(actual["phishing_probability"] - expected["phishing_probability"]) > 1e-6):  # và xác suất
                raise RuntimeError(f"Self-test did not match recorded result: {case}")  # khác thì báo lỗi
            if "embedding" in expected:  # Có vector mong đợi
                import numpy as np  # numpy: so sánh mảng số
                if (actual["embedding_sha256"] != expected["embedding_sha256"]  # So sánh mã băm
                        or not np.allclose(actual["embedding"], expected["embedding"], atol=1e-5)):  # và giá trị vector
                    raise RuntimeError(f"Embedding self-test did not match: {case}")  # khác thì báo lỗi
    else:  # Chế độ phân tích
        html = args.html_file.read_text(encoding="utf-8") if args.html_file else None  # Đọc file HTML nếu có
        result = runtime.analyze(args.url, html, include_embedding=args.embedding)  # Phân tích
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))  # In kết quả dạng JSON


if __name__ == "__main__":  # Chỉ chạy khi file được gọi trực tiếp
    main()  # Gọi hàm chính
