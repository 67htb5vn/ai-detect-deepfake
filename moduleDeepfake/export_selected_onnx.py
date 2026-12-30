"""Export the selected Keras checkpoint as a standalone ONNX inference model.

Run from the repository root after installing ``backend/requirements.txt`` and
``moduleDeepfake/requirements-export.txt``. The exporter compares the Keras
and ONNX outputs before replacing the runtime artifact.
"""
from __future__ import annotations  # Cho phép viết gợi ý kiểu dữ liệu theo cú pháp mới

import argparse  # argparse: đọc tham số dòng lệnh
import hashlib  # hashlib: tính mã băm như SHA-256
import json  # json: đọc/ghi dữ liệu JSON
import sys  # sys: thao tác với trình thông dịch Python (đường dẫn import, module đã nạp)
import time  # time: đo thời gian
from pathlib import Path  # Path: xử lý đường dẫn file/thư mục

import numpy as np  # numpy: tính toán trên mảng số


ROOT = Path(__file__).resolve().parents[1]  # Thư mục gốc dự án
if str(ROOT) not in sys.path:  # Python chưa biết thư mục này
    sys.path.insert(0, str(ROOT))  # thì thêm vào


def sha256(path: Path) -> str:  # Tính mã băm SHA-256 của file
    digest = hashlib.sha256()  # Tạo bộ tính mã băm
    with path.open("rb") as file:  # Mở file dạng nhị phân
        for chunk in iter(lambda: file.read(1024 * 1024), b""):  # Đọc từng khối 1 MB
            digest.update(chunk)  # đưa vào bộ tính
    return digest.hexdigest()  # Trả về mã băm


def rewrite_tf2onnx_ops(model, onnx):  # Thay các phép tính mà ONNX Runtime không hỗ trợ
    """Replace TF ops that ONNX Runtime represents with standard primitives."""  # Mô tả hàm: đổi phép của TensorFlow sang phép ONNX chuẩn
    from onnx import helper  # helper: tạo nút trong đồ thị ONNX
    from onnx import numpy_helper  # numpy_helper: đổi mảng numpy sang ONNX

    replacements = []  # Danh sách phép đã thay
    rewritten = []  # Danh sách nút sau khi thay
    one_name = "deepfake_export_one_float32"  # Tên hằng số 1
    model.graph.initializer.append(  # Thêm hằng số vào mô hình
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name=one_name)  # giá trị 1.0
    )
    for index, node in enumerate(model.graph.node):  # Duyệt từng nút của đồ thị
        if node.domain in ("", "ai.onnx") and node.op_type == "Erfc":  # Gặp phép Erfc
            source, target = node.input[0], node.output[0]  # Lấy tên đầu vào và đầu ra
            erf_value = f"deepfake_export_erf_{index}"  # Tên kết quả trung gian
            rewritten.extend([  # Thay bằng hai nút
                helper.make_node("Erf", [source], [erf_value], name=f"{node.name}_erf"),  # tính Erf
                helper.make_node("Sub", [one_name, erf_value], [target], name=f"{node.name}_erfc"),  # rồi lấy 1 - Erf
            ])
            replacements.append("Erfc -> 1 - Erf")  # Ghi nhận đã thay
        elif node.domain in ("", "ai.onnx") and node.op_type == "Log1p":  # Gặp phép Log1p
            source, target = node.input[0], node.output[0]  # Lấy tên đầu vào và đầu ra
            shifted = f"deepfake_export_log1p_input_{index}"  # Tên kết quả trung gian
            rewritten.extend([  # Thay bằng hai nút
                helper.make_node("Add", [one_name, source], [shifted], name=f"{node.name}_add_one"),  # tính 1 + x
                helper.make_node("Log", [shifted], [target], name=f"{node.name}_log"),  # rồi lấy log
            ])
            replacements.append("Log1p -> Log(1 + x)")  # Ghi nhận đã thay
        else:  # Trường hợp còn lại
            rewritten.append(node)  # nút khác giữ nguyên
    model.graph.ClearField("node")  # Xóa danh sách nút cũ
    model.graph.node.extend(rewritten)  # Đưa danh sách nút mới vào
    return replacements  # Trả về các phép đã thay


def freeze_dct_inputs(model, onnx):  # Đưa hằng số DCT vào trong mô hình
    """Turn captured DCT constants into ONNX initializers, not request inputs."""  # Mô tả hàm: để người dùng không phải truyền hằng số khi chạy
    from onnx import numpy_helper  # numpy_helper: đổi mảng numpy sang ONNX

    def dct_basis(size: int) -> np.ndarray:  # Tính ma trận cơ sở DCT
        positions = np.arange(size, dtype=np.float32)  # Vị trí pixel trong khối
        frequencies = positions[:, None]  # Chỉ số tần số, xếp thành cột
        basis = np.sqrt(2.0 / size) * np.cos(  # Công thức DCT
            np.pi * (2.0 * positions + 1.0) * frequencies / (2.0 * size)  # phần bên trong hàm cos
        )
        basis[0] /= np.sqrt(2.0)  # Dòng tần số 0 chia thêm căn 2
        return basis.astype(np.float32)  # Trả về dạng số thực 32 bit

    def frequency_bands(size: int) -> np.ndarray:  # Tính ma trận gom ba dải tần
        vertical, horizontal = np.meshgrid(  # Tạo bảng tần số dọc và ngang
            np.arange(size), np.arange(size), indexing="ij"  # cho mọi vị trí trong khối
        )
        radius = ((vertical + horizontal) / (2.0 * (size - 1))).reshape(-1)  # Độ cao tần số, chuẩn hóa về 0-1
        masks = [  # Ba dải tần
            (radius > 0) & (radius <= 0.25),  # dải thấp
            (radius > 0.25) & (radius <= 0.5),  # dải trung
            radius > 0.5,  # dải cao
        ]
        return np.stack([mask / mask.sum() for mask in masks], axis=1).astype(np.float32)  # Lấy trung bình trong mỗi dải

    replacements = {}  # Bảng: tên đầu vào -> giá trị hằng số
    for value in model.graph.input:  # Duyệt các đầu vào của mô hình
        name = value.name  # Tên đầu vào
        if "dct8_coefficients" in name:  # Là ma trận DCT khối 8
            replacements[name] = dct_basis(8)  # tính sẵn giá trị
        elif "dct16_coefficients" in name:  # Là ma trận DCT khối 16
            replacements[name] = dct_basis(16)  # tính sẵn giá trị
        elif "dct8_bands" in name:  # Là ma trận dải tần khối 8
            replacements[name] = frequency_bands(8)  # tính sẵn giá trị
        elif "dct16_bands" in name:  # Là ma trận dải tần khối 16
            replacements[name] = frequency_bands(16)  # tính sẵn giá trị

    if not replacements:  # Không có gì cần đưa vào
        return []  # trả về rỗng
    for name, value in replacements.items():  # Duyệt từng hằng số
        model.graph.initializer.append(numpy_helper.from_array(value, name=name))  # thêm vào mô hình
    kept_inputs = [item for item in model.graph.input if item.name not in replacements]  # Chỉ giữ đầu vào thật sự (ảnh)
    model.graph.ClearField("input")  # Xóa danh sách đầu vào cũ
    model.graph.input.extend(kept_inputs)  # Đưa danh sách mới vào
    return sorted(replacements)  # Trả về tên các hằng số đã đưa vào


def main() -> None:  # Hàm chính
    parser = argparse.ArgumentParser(description=__doc__)  # Đọc tham số dòng lệnh
    parser.add_argument(  # Tham số trọng số
        "--weights",  # tên tham số
        type=Path,  # kiểu đường dẫn
        default=ROOT / "moduleDeepfake" / "weights" / "xception_frequency_v2_selected.weights.h5",  # file mặc định
    )
    parser.add_argument(  # Tham số file kết quả
        "--output",  # tên tham số
        type=Path,  # kiểu đường dẫn
        default=ROOT / "moduleDeepfake" / "weights" / "xception_frequency_v2_selected.onnx",  # file mặc định
    )
    args = parser.parse_args()  # Lấy giá trị tham số
    weights = args.weights.resolve()  # Đường dẫn trọng số
    output = args.output.resolve()  # Đường dẫn kết quả
    if not weights.is_file():  # Không có file trọng số
        raise FileNotFoundError(f"Selected checkpoint not found: {weights}")  # báo lỗi

    import keras  # keras: xây dựng mạng nơ-ron
    import onnx  # onnx: đọc/ghi mô hình ONNX
    import onnxruntime as ort  # onnxruntime: chạy mô hình ONNX
    import tensorflow as tf  # tensorflow: khung học sâu

    from moduleDeepfake.frequency_model import build_selected_model  # Hàm dựng mô hình

    started = time.perf_counter()  # Bắt đầu đo thời gian
    training_graph = build_selected_model(str(weights))  # Dựng mô hình và nạp trọng số
    serving_graph = keras.Model(  # Mô hình rút gọn dùng khi chạy thật
        inputs=training_graph.inputs,  # cùng đầu vào
        outputs=training_graph.get_layer("fused").output,  # chỉ giữ đầu ra đã hợp nhất
        name="xception_frequency_v2_serving",  # tên mô hình
    )
    sample = np.random.default_rng(42).uniform(  # Tạo một ảnh ngẫu nhiên để thử
        0, 255, size=(1, 380, 380, 3)  # giá trị 0-255, kích thước 380x380
    ).astype(np.float32)  # kiểu số thực 32 bit
    keras_score = np.asarray(serving_graph(sample, training=False), dtype=np.float32)  # Điểm theo Keras

    output.parent.mkdir(parents=True, exist_ok=True)  # Tạo thư mục nếu chưa có
    candidate = output.with_name(f"{output.stem}.candidate.onnx")  # File ONNX tạm
    input_name = serving_graph.inputs[0].name.split(":", 1)[0]  # Tên đầu vào
    serving_graph.export(  # Xuất sang ONNX
        str(candidate),  # vào file tạm
        format="onnx",  # định dạng ONNX
        verbose=False,  # không in chi tiết
        input_signature=[  # Khai báo đầu vào
            tf.TensorSpec((1, 380, 380, 3), tf.float32, name=input_name)  # 1 ảnh 380x380, 3 kênh màu
        ],
    )
    onnx_model = onnx.load(str(candidate))  # Mở file vừa xuất
    op_rewrites = rewrite_tf2onnx_ops(onnx_model, onnx)  # Thay các phép không hỗ trợ
    frozen_constants = freeze_dct_inputs(onnx_model, onnx)  # Đưa hằng số vào mô hình
    onnx.save(onnx_model, str(candidate))  # Lưu lại
    onnx.checker.check_model(str(candidate), full_check=True)  # Kiểm tra mô hình hợp lệ
    session = ort.InferenceSession(  # Mở thử bằng ONNX Runtime
        str(candidate), providers=["CPUExecutionProvider"]  # chạy bằng CPU
    )
    onnx_input = session.get_inputs()[0].name  # Tên đầu vào
    onnx_output = session.get_outputs()[0].name  # Tên đầu ra
    onnx_score = np.asarray(  # Điểm theo ONNX
        session.run([onnx_output], {onnx_input: sample})[0], dtype=np.float32  # chạy với cùng ảnh thử
    )
    max_abs_diff = float(np.max(np.abs(keras_score - onnx_score)))  # Chênh lệch lớn nhất giữa hai bên
    if not np.allclose(keras_score, onnx_score, atol=1e-4, rtol=1e-4):  # Hai kết quả lệch quá 0.0001
        candidate.unlink(missing_ok=True)  # xóa file tạm
        raise RuntimeError(  # báo lỗi, không thay file chính
            "ONNX parity check failed: "  # nêu lý do
            f"Keras={keras_score.reshape(-1).tolist()}, "  # điểm Keras
            f"ONNX={onnx_score.reshape(-1).tolist()}, max_abs_diff={max_abs_diff}"  # điểm ONNX và độ lệch
        )

    candidate.replace(output)  # Đạt yêu cầu thì thay file chính
    metadata = {  # Thông tin đi kèm
        "format": "ONNX",  # Định dạng
        "runtime": "ONNX Runtime",  # Thư viện chạy
        "provider_checked": "CPUExecutionProvider",  # Thiết bị đã kiểm tra
        "source_weights": str(weights.relative_to(ROOT)),  # File trọng số gốc
        "source_weights_sha256": sha256(weights),  # Mã băm trọng số gốc
        "onnx_model": str(output.relative_to(ROOT)),  # File ONNX
        "onnx_model_sha256": sha256(output),  # Mã băm file ONNX
        "input_name": onnx_input,  # Tên đầu vào
        "input_shape": [1, 380, 380, 3],  # Kích thước đầu vào
        "output_name": onnx_output,  # Tên đầu ra
        "onnx_op_rewrites": op_rewrites,  # Các phép đã thay
        "frozen_dct_constants": frozen_constants,  # Các hằng số đã đưa vào
        "parity_probe": {  # Kết quả so sánh Keras và ONNX
            "seed": 42,  # Hạt giống ngẫu nhiên
            "kind": "uniform RGB tensor, not an evaluation image",  # Ảnh ngẫu nhiên, không phải ảnh đánh giá
            "keras_score": float(keras_score.reshape(-1)[0]),  # Điểm Keras
            "onnx_score": float(onnx_score.reshape(-1)[0]),  # Điểm ONNX
            "max_abs_diff": max_abs_diff,  # Độ lệch
            "tolerance": {"atol": 1e-4, "rtol": 1e-4},  # Mức lệch cho phép
        },
        "export_seconds": round(time.perf_counter() - started, 3),  # Thời gian xuất
    }
    output.with_suffix(".json").write_text(  # Ghi thông tin ra file .json
        json.dumps(metadata, indent=2), encoding="utf-8"  # nội dung JSON
    )
    print(json.dumps(metadata, indent=2))  # In thông tin


if __name__ == "__main__":  # Chỉ chạy khi file được gọi trực tiếp
    main()  # Gọi hàm chính
