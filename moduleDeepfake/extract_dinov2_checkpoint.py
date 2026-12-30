"""Extract only the selected DINOv2 + block-DCT checkpoint from a Kaggle output ZIP."""  # Mô tả file: lấy riêng mô hình DINOv2 được chọn ra khỏi file zip kết quả Kaggle
from __future__ import annotations  # Cho phép viết gợi ý kiểu dữ liệu theo cú pháp mới

import argparse  # argparse: đọc tham số dòng lệnh
import csv  # csv: đọc/ghi file CSV
import hashlib  # hashlib: tính mã băm như SHA-256
import io  # io: luồng dữ liệu trong bộ nhớ
import json  # json: đọc/ghi dữ liệu JSON
import zipfile  # zipfile: đọc/ghi file zip
from pathlib import Path  # Path: xử lý đường dẫn file/thư mục


ROOT = Path(__file__).resolve().parents[1]  # Thư mục gốc dự án
OUTPUT_ROOT = "deepfake_hidf_200k_segdeep"  # Thư mục kết quả trong file zip
SELECTED_MODELS = f"{OUTPUT_ROOT}/results/selected_models.csv"  # File ghi mô hình nào được chọn


def _sha256_file(path: Path) -> str:  # Tính mã băm SHA-256 của file
    digest = hashlib.sha256()  # Tạo bộ tính mã băm
    with path.open("rb") as stream:  # Mở file dạng nhị phân
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):  # Đọc từng khối 1 MB
            digest.update(chunk)  # đưa vào bộ tính
    return digest.hexdigest()  # Trả về mã băm


def extract(archive: Path, destination: Path, overwrite: bool = False) -> dict:  # Trích mô hình ra khỏi file zip
    archive = archive.expanduser().resolve()  # Đường dẫn file zip
    destination = destination.expanduser().resolve()  # Nơi lưu mô hình
    weights_dir = (ROOT / "moduleDeepfake" / "weights").resolve()  # Thư mục được phép ghi
    if not destination.is_relative_to(weights_dir):  # Nơi lưu nằm ngoài thư mục đó
        raise ValueError(f"Destination must stay inside {weights_dir}")  # báo lỗi
    if destination.exists() and not overwrite:  # File đã có mà không cho ghi đè
        raise FileExistsError(f"Checkpoint already exists: {destination}; pass --overwrite to replace it.")  # báo lỗi
    if not archive.is_file():  # Không có file zip
        raise FileNotFoundError(f"Kaggle output ZIP not found: {archive}")  # báo lỗi

    with zipfile.ZipFile(archive) as source:  # Mở file zip
        selected = list(csv.DictReader(io.StringIO(source.read(SELECTED_MODELS).decode("utf-8"))))  # Đọc bảng mô hình được chọn
        row = next((item for item in selected if item.get("backbone") == "dinov2"  # Tìm dòng DINOv2
                    and item.get("variant") == "frequency"), None)  # bản có nhánh tần số
        if not row:  # Không tìm thấy
            raise ValueError("selected_models.csv has no selected dinov2/frequency checkpoint.")  # báo lỗi

        run_id = row["selected_run"]  # Mã lần huấn luyện
        checkpoint_name = Path(row["checkpoint"]).name  # Tên file checkpoint
        checkpoint_member = f"{OUTPUT_ROOT}/models/{run_id}/{checkpoint_name}"  # Đường dẫn checkpoint trong zip
        state_member = f"{OUTPUT_ROOT}/models/{run_id}/state.json"  # Đường dẫn file trạng thái huấn luyện
        state = json.loads(source.read(state_member).decode("utf-8"))  # Đọc trạng thái huấn luyện
        expected_sha = str(state.get("best", {}).get("sha256", "")).lower()  # Mã băm đúng của checkpoint
        if len(expected_sha) != 64:  # Mã băm phải dài 64 ký tự
            raise ValueError("Selected run has no valid SHA-256 for its best checkpoint.")  # sai thì báo lỗi

        info = source.getinfo(checkpoint_member)  # Thông tin file trong zip
        destination.parent.mkdir(parents=True, exist_ok=True)  # Tạo thư mục nếu chưa có
        temporary = destination.with_name(destination.name + ".partial")  # File tạm
        digest = hashlib.sha256()  # Tạo bộ tính mã băm
        try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
            with source.open(checkpoint_member) as source_stream, temporary.open("wb") as target_stream:  # Mở file trong zip và file tạm
                while chunk := source_stream.read(1024 * 1024):  # Đọc từng khối 1 MB
                    digest.update(chunk)  # đưa vào bộ tính mã băm
                    target_stream.write(chunk)  # ghi ra file tạm
            actual_sha = digest.hexdigest()  # Mã băm thực tế
            if temporary.stat().st_size != info.file_size or actual_sha != expected_sha:  # Sai dung lượng hoặc sai mã băm
                raise ValueError(  # báo lỗi
                    f"Checkpoint verification failed (size={temporary.stat().st_size}, sha256={actual_sha})."  # nêu dung lượng và mã băm
                )
            temporary.replace(destination)  # Đúng thì đổi thành file chính
        except Exception:  # Gặp lỗi
            temporary.unlink(missing_ok=True)  # xóa file tạm
            raise  # Ném lại lỗi vừa bắt được

    provenance = {  # Thông tin nguồn gốc
        "model": "DINOv2 ViT-B/14 + multi-scale block-DCT(8,16)",  # Tên kiến trúc
        "checkpoint_file": destination.name,  # Tên file
        "checkpoint_sha256": actual_sha,  # Mã băm
        "source_archive": archive.name,  # File zip nguồn
        "source_member": checkpoint_member,  # Đường dẫn trong zip
        "selected_run": run_id,  # Mã lần huấn luyện
        "best_epoch": state.get("best_epoch"),  # Vòng huấn luyện tốt nhất
        "validation_roc_auc": float(row["validation_roc_auc"]),  # ROC-AUC trên tập kiểm định
        "training_seed": state.get("signature_payload", {}).get("seed"),  # Hạt giống ngẫu nhiên
        "input_shape": [None, 380, 380, 3],  # Kích thước đầu vào
        "outputs": ["fused", "frequency"],  # Các đầu ra
        "runtime": {  # Phiên bản thư viện
            "tensorflow": state.get("signature_payload", {}).get("tensorflow"),  # TensorFlow
            "keras": state.get("signature_payload", {}).get("keras"),  # Keras
            "keras_hub": "0.26.0",  # KerasHub
        },
    }
    destination.with_suffix(".json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")  # Ghi thông tin ra file .json
    return provenance  # Trả về thông tin


def main() -> None:  # Hàm chính
    parser = argparse.ArgumentParser(description=__doc__)  # Đọc tham số dòng lệnh
    parser.add_argument("--archive", type=Path, required=True, help="Kaggle notebook output ZIP")  # Tham số --archive: file zip của Kaggle
    parser.add_argument(  # Tham số nơi lưu
        "--output", type=Path,  # tên và kiểu
        default=ROOT / "moduleDeepfake" / "weights" / "dinov2_frequency_selected.keras",  # giá trị mặc định
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing local checkpoint")  # Tham số --overwrite: cho ghi đè
    args = parser.parse_args()  # Lấy giá trị tham số
    print(json.dumps(extract(args.archive, args.output, args.overwrite), indent=2))  # Trích mô hình và in thông tin


if __name__ == "__main__":  # Chỉ chạy khi file được gọi trực tiếp
    main()  # Gọi hàm chính
