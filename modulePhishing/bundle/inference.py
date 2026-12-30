"""Inference shared by validation, holdout and the exported runtime."""  # Mô tả file: phần dự đoán dùng chung khi kiểm định, kiểm thử và chạy thật

from pathlib import Path  # Path: xử lý đường dẫn file/thư mục
import json  # json: đọc/ghi dữ liệu JSON
import joblib  # joblib: lưu/nạp mô hình scikit-learn
import numpy as np  # numpy: tính toán trên mảng số
import torch  # torch: PyTorch, học sâu
from common import (  # Các hàm tiện ích
    view_text,  # lấy chữ của trang
    encode_text,  # đổi chữ thành mã số
    encode_url,  # đổi URL thành mã số
    numeric_matrix,  # ma trận đặc trưng số
    availability,  # cho biết phần dữ liệu nào có
    sigmoid,  # đổi logit sang xác suất
    apply_calibration,  # hiệu chỉnh xác suất
)
from models import transformers_api, load_detector  # Nạp thư viện transformers và nạp mô hình
from dom_graph import graph_arrays  # Đổi cây DOM thành mảng số
from train_engine import collect  # Chạy mô hình theo lô


def arrays_from_rows(rows, tokenizer, preprocess, settings):  # Đổi các trang thành mảng số cho mạng nơ-ron
    tokens, attention = [], []  # tokens: mã từ; attention: vị trí có chữ thật
    for offset in range(0, len(rows), 256):  # Xử lý từng lô 256 trang
        ids, mask = encode_text(  # Đổi chữ thành mã số
            [view_text(r) for r in rows[offset : offset + 256]],  # lấy chữ của từng trang trong lô
            tokenizer,  # bộ tách từ
            settings["text_length"],  # độ dài tối đa
        )
        tokens.append(ids)  # Lưu mã từ
        attention.append(mask)  # Lưu mặt nạ
    numbers = numeric_matrix(rows, preprocess)  # Đặc trưng số
    return dict(  # Trả về các mảng
        url=np.asarray(  # URL
            [encode_url(r["url"], settings["url_length"]) for r in rows], dtype="int64"  # đổi từng URL thành mã số
        ),
        input_ids=np.concatenate(tokens),  # Ghép mã từ của các lô
        attention_mask=np.concatenate(attention),  # Ghép mặt nạ của các lô
        dom=numbers[:, preprocess["dom_indices"]],  # Chỉ lấy các cột đặc trưng DOM
        availability=availability(rows),  # Phần dữ liệu nào có
        labels=np.asarray([r.get("y", 0) for r in rows], dtype="float32"),  # Nhãn, không có thì là 0
        **graph_arrays(rows, settings),  # Các mảng của cây DOM
    )


def predict_spec(spec, root, rows, arrays, device, batch_size):  # Dự đoán theo mô tả mô hình
    root = Path(root)  # Thư mục gói mô hình
    if spec["kind"] == "classical":  # Mô hình truyền thống
        return np.asarray(  # trả về mảng điểm
            joblib.load(root / spec["path"]).logits(rows), dtype="float64"  # nạp mô hình rồi tính điểm thô
        )
    if spec["kind"] == "neural":  # Mạng nơ-ron
        model, _ = load_detector(root / spec["path"], device)  # nạp mô hình
        result = collect(model, arrays, device, batch_size)  # chạy theo lô
        del model  # xóa mô hình cho nhẹ bộ nhớ
        if torch.cuda.is_available():  # Có GPU
            torch.cuda.empty_cache()  # thì giải phóng bộ nhớ GPU
        return result  # trả về điểm
    if spec["kind"] == "late":  # Kết hợp muộn: trung bình nhiều mô hình
        scores = [  # Điểm của từng mô hình
            sigmoid(predict_spec(part, root, rows, arrays, device, batch_size))  # tính và đổi sang xác suất
            for part in spec["components"]  # duyệt từng mô hình
        ]
        masks = arrays["availability"]  # Phần dữ liệu nào có
        p = (np.stack(scores, -1) * masks).sum(-1) / masks.sum(-1).clip(1)  # Trung bình chỉ trên các phần có dữ liệu
        p = p.clip(1e-7, 1 - 1e-7)  # Chặn để không chia cho 0
        return np.log(p / (1 - p))  # Đổi về logit
    raise ValueError(spec["kind"])  # Loại lạ thì báo lỗi
