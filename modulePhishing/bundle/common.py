"""Shared preprocessing, metrics and the dataset contract."""  # Mô tả file: tiền xử lý dùng chung, các chỉ số đánh giá và quy ước dữ liệu

from pathlib import Path  # Path: xử lý đường dẫn file/thư mục
import csv  # csv: đọc/ghi file CSV
import gzip  # gzip: đọc file nén .gz
import hashlib  # hashlib: tính mã băm như SHA-256
import json  # json: đọc/ghi dữ liệu JSON
import math  # math: các hàm toán học
import random  # random: sinh số ngẫu nhiên
import re  # re: biểu thức chính quy (tìm mẫu trong chuỗi)
import string  # string: các hằng số về ký tự
import time  # time: đo thời gian
import numpy as np  # numpy: tính toán trên mảng số
import pandas as pd  # pandas: xử lý dữ liệu dạng bảng
from sklearn.metrics import (  # Các hàm tính chỉ số của scikit-learn
    accuracy_score,  # accuracy: tỉ lệ đoán đúng
    average_precision_score,  # average precision: diện tích dưới đường precision-recall
    brier_score_loss,  # Brier: sai số của xác suất
    confusion_matrix,  # ma trận nhầm lẫn
    f1_score,  # F1: trung hòa precision và recall
    log_loss,  # log loss: phạt nặng khi tự tin mà sai
    precision_recall_curve,  # đường precision-recall
    precision_score,  # precision: báo lừa đảo thì đúng bao nhiêu
    recall_score,  # recall: bắt được bao nhiêu trang lừa đảo
    roc_auc_score,  # diện tích dưới đường ROC
    roc_curve,  # đường ROC
    auc,  # tính diện tích dưới đường cong
)

URL_VOCAB = {b: b + 2 for b in range(256)}  # Bảng đổi byte của URL sang mã số; 0 để đệm, 1 là không biết
SPLITS = ("train", "validation", "calibration")  # Tên các tập dữ liệu: huấn luyện, kiểm định, hiệu chỉnh


def sha(path):  # Tính mã băm SHA-256 của file
    digest = hashlib.sha256()  # Tạo bộ tính mã băm
    with open(path, "rb") as handle:  # Mở file dạng nhị phân
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):  # Đọc từng khối 4 MB
            digest.update(chunk)  # đưa vào bộ tính
    return digest.hexdigest()  # Trả về mã băm


def canonical(value):  # Đổi dữ liệu thành JSON có dạng cố định
    return json.dumps(  # Trả về chuỗi JSON
        value,  # dữ liệu cần đổi
        sort_keys=True,  # xếp khóa theo thứ tự
        ensure_ascii=False,  # giữ nguyên chữ có dấu
        allow_nan=False,  # không cho giá trị NaN
        separators=(",", ":"),  # không có khoảng trắng thừa
    )


def atomic_json(path, value):  # Ghi JSON an toàn: không để lại file ghi dở
    path = Path(path)  # Đổi sang kiểu đường dẫn
    temp = path.with_suffix(path.suffix + ".partial")  # File tạm
    temp.write_text(canonical(value) + "\n", encoding="utf-8")  # Ghi vào file tạm trước
    temp.replace(path)  # Ghi xong mới đổi thành file chính


def read_jsonl(path):  # Đọc file .jsonl.gz: mỗi dòng là một JSON
    with gzip.open(path, "rt", encoding="utf-8") as handle:  # Mở file nén dạng chữ
        return [json.loads(line) for line in handle if line.strip()]  # Đọc từng dòng, bỏ dòng trống


def find_source(expected, explicit=None):  # Tìm thư mục dữ liệu nguồn
    if explicit:  # Người dùng có chỉ định
        candidates = [Path(explicit)]  # thì dùng thư mục đó
    else:  # Không chỉ định
        inputs = Path("/kaggle/input")  # thì tìm trong thư mục dữ liệu của Kaggle
        candidates = (  # Danh sách thư mục có thể dùng
            sorted({p.parent for p in inputs.rglob("READY.json")})  # các thư mục có file READY.json
            if inputs.exists()  # nếu thư mục Kaggle tồn tại
            else []  # không thì rỗng
        )
    matches = []  # Các thư mục đúng yêu cầu
    for folder in candidates:  # Duyệt từng thư mục
        path = folder / "READY.json"  # File đánh dấu dữ liệu đã sẵn sàng
        if path.is_file():  # Có file này
            ready = json.loads(path.read_text())  # đọc nội dung
            if ready.get("completed") and ready.get("dataset_id") == expected:  # Đã hoàn tất và đúng mã bộ dữ liệu
                matches.append(folder.resolve())  # thêm vào danh sách
    if not matches:  # Không tìm thấy
        raise RuntimeError(  # báo lỗi
            "Add Input: Output dataset chính đã chạy hoàn tất (phishing_main_dataset_v3)."  # nhắc thêm bộ dữ liệu vào notebook
        )
    return matches[0]  # Lấy thư mục đầu tiên


def verified_path(root, relative, ready):  # Kiểm tra file dữ liệu trước khi dùng
    path = (Path(root) / relative).resolve()  # Đường dẫn đầy đủ
    if not path.is_relative_to(Path(root).resolve()):  # Nằm ngoài thư mục dữ liệu
        raise ValueError("Invalid relative data path")  # báo lỗi
    expected = ready["files"].get(relative)  # Mã băm đúng của file
    if not expected or not path.is_file() or sha(path) != expected:  # Không khai báo, không có file hoặc sai mã băm
        raise RuntimeError("Dataset integrity mismatch: " + relative)  # báo lỗi
    return path  # Trả về đường dẫn


def validate_rows(rows, split, config):  # Kiểm tra các dòng dữ liệu của một tập
    if not rows or set(int(r["y"]) for r in rows) != {0, 1}:  # Phải có cả hai nhãn 0 và 1
        raise ValueError("Missing class: " + split)  # thiếu thì báo lỗi
    ids = [r["row_id"] for r in rows]  # Danh sách mã dòng
    if len(set(ids)) != len(ids):  # Có mã bị trùng
        raise ValueError("Duplicate row IDs: " + split)  # báo lỗi
    for row in rows:  # Duyệt từng dòng
        if row["split"] != split:  # Sai tên tập
            raise ValueError("Wrong stored split")  # báo lỗi
        date = str(row["date"])  # Ngày thu thập
        valid = (  # Kiểm tra ngày có đúng khoảng không
            date <= config["train_end"]  # trước ngày kết thúc huấn luyện
            if split == "train"  # nếu là tập huấn luyện
            else (  # ngược lại
                date >= config["holdout_start"]  # sau ngày bắt đầu kiểm thử
                if split == "holdout"  # nếu là tập kiểm thử
                else config["validation_start"] <= date <= config["validation_end"]  # còn lại phải nằm trong khoảng kiểm định
            )
        )
        if not valid:  # Sai khoảng thời gian
            raise ValueError("Temporal cohort mismatch")  # báo lỗi
        if not str(row["url"]).strip():  # URL trống
            raise ValueError("URL is required")  # báo lỗi


def check_disjoint(collections):  # Kiểm tra các tập không trùng dữ liệu với nhau
    fields = (  # Các trường cần so
        "row_id",  # mã dòng
        "group",  # nhóm
        "url_key",  # URL đã chuẩn hóa
        "domain_group",  # tên miền gốc
        "html_hash",  # mã băm HTML
        "text_hash",  # mã băm nội dung chữ
        "short_text_dom_hash",  # mã băm chữ ngắn kèm DOM
    )
    for field in fields:  # Duyệt từng trường
        seen = {}  # Giá trị đã gặp -> thuộc tập nào
        for split, rows in collections.items():  # Duyệt từng tập
            for row in rows:  # Duyệt từng dòng
                value = row.get(field)  # Lấy giá trị
                if value:  # Có giá trị
                    if value in seen and seen[value] != split:  # đã gặp ở tập khác
                        raise ValueError("Split overlap: " + field)  # báo lỗi vì dữ liệu bị rò rỉ
                    seen[value] = split  # ghi nhớ giá trị thuộc tập này


def view_text(record, limit=6000):  # Lấy phần chữ của trang đưa vào mô hình
    text = str(record.get("text") or "")  # Toàn bộ chữ trên trang
    priority = str(record.get("priority_text") or "")[:1500]  # Chữ quan trọng (tiêu đề, form), tối đa 1500 ký tự
    budget = limit - len(priority) - (1 if priority else 0)  # Số ký tự còn lại cho phần chữ thường
    if len(text) > budget:  # Chữ dài quá
        head = budget * 3 // 4  # dành 3/4 cho phần đầu
        text = text[:head] + text[-(budget - head) :]  # giữ phần đầu và phần cuối
    return (priority + "\n" + text).strip() if priority else text  # Đặt chữ quan trọng lên trước


def encode_url(url, length):  # Đổi URL thành dãy số có độ dài cố định
    text = str(url).encode("utf-8", errors="replace")  # Đổi URL thành byte
    if len(text) > length:  # URL dài quá
        head = length * 3 // 4  # dành 3/4 cho phần đầu
        text = text[:head] + text[-(length - head) :]  # giữ phần đầu và phần cuối
    ids = [URL_VOCAB.get(c, 1) for c in text]  # Đổi từng byte sang mã số
    return ids + [0] * (length - len(ids))  # Đệm số 0 cho đủ độ dài


def encode_text(texts, tokenizer, length):  # Đổi chữ thành dãy mã từ
    raw = tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]  # Tách chữ thành từ con
    result, masks = [], []  # Kết quả và mặt nạ
    capacity = length - tokenizer.num_special_tokens_to_add(pair=False)  # Số chỗ còn lại sau khi trừ ký hiệu đặc biệt
    for tokens in raw:  # Duyệt từng văn bản
        if len(tokens) > capacity:  # Dài quá
            head = capacity * 3 // 4  # dành 3/4 cho phần đầu
            tokens = tokens[:head] + tokens[-(capacity - head) :]  # giữ phần đầu và phần cuối
        ids = tokenizer.build_inputs_with_special_tokens(tokens)  # Thêm ký hiệu đặc biệt của mô hình
        masks.append([1] * len(ids) + [0] * (length - len(ids)))  # Mặt nạ: 1 là chữ thật, 0 là phần đệm
        result.append(ids + [tokenizer.pad_token_id] * (length - len(ids)))  # Đệm cho đủ độ dài
    return np.asarray(result, dtype=np.int64), np.asarray(masks, dtype=np.int64)  # Trả về dạng mảng numpy


def numeric_values(record, keys):  # Lấy đặc trưng số của một trang theo đúng thứ tự
    source = {("url:" + k): v for k, v in record.get("url_numeric", {}).items()}  # Đặc trưng URL, thêm tiền tố "url:"
    source.update({("dom:" + k): v for k, v in record.get("numeric", {}).items()})  # Đặc trưng DOM, thêm tiền tố "dom:"
    values = np.asarray([source.get(k, 0.0) for k in keys], dtype=np.float32)  # Xếp theo thứ tự keys, thiếu thì là 0
    if not np.isfinite(values).all():  # Có giá trị vô cực hoặc NaN
        raise ValueError("Non-finite numerical input")  # báo lỗi
    return values  # Trả về mảng giá trị



def fit_preprocess(rows):  # Học cách chuẩn hóa từ tập huấn luyện
    keys = sorted(  # keys: tên các đặc trưng, xếp theo thứ tự
        {
            p + k  # tiền tố + tên đặc trưng
            for row in rows  # duyệt từng dòng dữ liệu
            for p, name in [("url:", "url_numeric"), ("dom:", "numeric")]  # cho cả URL và DOM
            for k in row.get(name, {})  # duyệt từng đặc trưng
        }
    )
    x = np.stack([numeric_values(r, keys) for r in rows])  # Ghép thành ma trận
    mean, scale = x.mean(0), x.std(0)  # Tính trung bình và độ lệch chuẩn từng cột
    scale[scale < 1e-6] = 1.0  # Cột không đổi thì chia cho 1 để tránh chia cho 0
    return dict(  # Trả về thông tin chuẩn hóa
        keys=keys,  # tên đặc trưng
        mean=mean.tolist(),  # trung bình
        scale=scale.tolist(),  # độ lệch chuẩn
        dom_indices=[i for i, k in enumerate(keys) if k.startswith("dom:")],  # vị trí các đặc trưng DOM
    )


def numeric_matrix(rows, preprocess):  # Tạo ma trận đặc trưng số đã chuẩn hóa
    x = np.stack([numeric_values(r, preprocess["keys"]) for r in rows])  # Ghép đặc trưng các dòng
    return np.clip(  # Giới hạn giá trị trong khoảng -10 đến 10
        (x - np.asarray(preprocess["mean"])) / np.asarray(preprocess["scale"]), -10, 10  # (giá trị - trung bình) / độ lệch chuẩn
    ).astype("float32")  # đổi sang số thực 32 bit


def availability(rows):  # Cho biết mỗi trang có phần dữ liệu nào
    return np.asarray(  # Trả về mảng 0/1
        [
            [
                1.0,  # URL: luôn có
                float(bool(view_text(r).strip())),  # có chữ hay không
                float(bool(r.get("dom_available", False))),  # có DOM hay không
            ]
            for r in rows  # duyệt từng dòng
        ],
        dtype="float32",  # kiểu số thực 32 bit
    )


def sigmoid(x):  # Hàm sigmoid: đổi điểm thô sang 0-1
    from scipy.special import expit  # expit: hàm sigmoid của scipy

    return expit(np.asarray(x, dtype=np.float64))  # Trả về kết quả


def fpr_threshold(y, probabilities, cap):  # Chọn ngưỡng để báo nhầm không quá mức cho phép
    negative = np.sort(np.asarray(probabilities)[np.asarray(y) == 0])[::-1]  # Điểm của các trang hợp pháp, xếp giảm dần
    if not len(negative):  # Không có trang hợp pháp
        raise ValueError("Threshold requires benign observations")  # báo lỗi
    allowed = min(int(math.floor(cap * len(negative))), len(negative) - 1)  # Số lần báo nhầm được phép
    return float(np.nextafter(negative[allowed], np.inf))  # Ngưỡng nằm ngay trên điểm đó


def f1_threshold(y, probabilities):  # Chọn ngưỡng cho F1 cao nhất
    p, r, thresholds = precision_recall_curve(y, probabilities)  # Tính precision, recall ở mọi ngưỡng
    scores = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)  # Tính F1 từng ngưỡng
    return float(thresholds[np.flatnonzero(scores == scores.max())[-1]])  # Lấy ngưỡng có F1 cao nhất


def metrics(y, probability, threshold):  # Tính tất cả chỉ số đánh giá
    y, probability = np.asarray(y, dtype=int), np.asarray(probability, dtype=float)  # Đổi sang mảng numpy
    prediction = probability >= threshold  # Điểm từ ngưỡng trở lên là lừa đảo
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()  # tn, fp, fn, tp: đếm đúng/sai từng loại
    precision, recall, _ = precision_recall_curve(y, probability)  # Đường precision-recall
    fpr, tpr, _ = roc_curve(y, probability)  # Đường ROC
    fnr = 1 - tpr  # Tỉ lệ bỏ sót
    index = int(np.argmin(np.abs(fpr - fnr)))  # Điểm mà báo nhầm gần bằng bỏ sót
    return dict(  # Trả về các chỉ số
        ap=float(average_precision_score(y, probability)),  # average precision
        roc_auc=float(roc_auc_score(y, probability)),  # ROC-AUC
        pr_auc_trapezoid=float(auc(recall, precision)),  # diện tích dưới đường PR theo hình thang
        accuracy=float(accuracy_score(y, prediction)),  # tỉ lệ đoán đúng
        precision=float(precision_score(y, prediction, zero_division=0)),  # precision
        recall=float(recall_score(y, prediction, zero_division=0)),  # recall
        f1=float(f1_score(y, prediction, zero_division=0)),  # F1
        fpr=float(fp / max(1, fp + tn)),  # tỉ lệ báo nhầm
        eer_nearest=float((fpr[index] + fnr[index]) / 2),  # EER: mức lỗi khi hai loại lỗi bằng nhau
        brier=float(brier_score_loss(y, probability)),  # điểm Brier
        log_loss=float(  # log loss
            log_loss(y, np.clip(probability, 1e-8, 1 - 1e-8), labels=[0, 1])  # chặn xác suất để không lấy log của 0
        ),
        tn=int(tn),  # hợp pháp, đoán đúng
        fp=int(fp),  # hợp pháp nhưng báo lừa đảo
        fn=int(fn),  # lừa đảo nhưng bỏ sót
        tp=int(tp),  # lừa đảo, đoán đúng
        threshold=float(threshold),  # ngưỡng đã dùng
    )


def platt_fit(logits, y):  # Học hiệu chỉnh Platt: xác suất = sigmoid(a*z + b)
    from scipy.optimize import minimize  # minimize: hàm tìm giá trị nhỏ nhất

    z, y = np.asarray(logits, dtype=np.float64), np.asarray(y, dtype=np.float64)  # z: điểm thô; y: nhãn đúng

    def objective(ab):  # Hàm cần làm nhỏ nhất
        a, b = ab  # Hai tham số a và b
        p = sigmoid(a * z + b)  # Xác suất sau hiệu chỉnh
        loss = np.mean(np.logaddexp(0, a * z + b) - y * (a * z + b))  # Mức sai (log loss)
        gradient = np.array([np.mean((p - y) * z), np.mean(p - y)])  # Đạo hàm theo a và b
        return loss, gradient  # Trả về mức sai và đạo hàm

    result = minimize(  # Tìm a và b tốt nhất
        objective,  # hàm cần làm nhỏ
        np.array([1.0, 0.0]),  # bắt đầu với a=1, b=0
        jac=True,  # hàm trả về cả đạo hàm
        method="L-BFGS-B",  # thuật toán tối ưu
        bounds=[(0.001, 100.0), (-50.0, 50.0)],  # a luôn dương để giữ thứ tự điểm
    )
    if not result.success or not np.isfinite(result.x).all():  # Không tìm được
        raise RuntimeError("Platt calibration failed: " + result.message)  # báo lỗi
    return dict(  # Trả về kết quả hiệu chỉnh
        a=float(result.x[0]),  # hệ số a
        b=float(result.x[1]),  # hệ số b
        prior=float(y.mean()),  # tỉ lệ lừa đảo trong dữ liệu hiệu chỉnh
        method="positive-slope Platt",  # tên phương pháp
    )


def apply_calibration(logits, calibration):  # Áp dụng hiệu chỉnh lên điểm thô
    return sigmoid(calibration["a"] * np.asarray(logits) + calibration["b"])  # Trả về xác suất


def calibration_partition(rows, minimum_per_class=30):  # Chia tập hiệu chỉnh làm hai phần
    part = np.asarray(  # part: True là phần thứ nhất
        [
            int(  # đổi sang số nguyên
                hashlib.sha256(("calibration-2026:" + r["group"]).encode()).hexdigest()[  # băm tên nhóm để chia ổn định
                    :8  # lấy 8 ký tự đầu
                ],
                16,  # đọc theo hệ 16
            )
            % 100  # đưa về 0-99
            < 60  # dưới 60 thì vào phần thứ nhất (khoảng 60%)
            for r in rows  # duyệt từng dòng
        ]
    )
    y = np.asarray([r["y"] for r in rows])  # Nhãn của các dòng
    for mask in (part, ~part):  # Kiểm tra cả hai phần
        if min(int(((y == v) & mask).sum()) for v in (0, 1)) < minimum_per_class:  # Có nhãn nào quá ít mẫu
            raise ValueError("Calibration partition too small")  # báo lỗi
    return part  # Trả về cách chia


def seed_everything(seed):  # Cố định số ngẫu nhiên để chạy lại ra cùng kết quả
    import torch  # torch: thư viện học sâu

    random.seed(seed)  # cho Python
    np.random.seed(seed)  # cho numpy
    torch.manual_seed(seed)  # cho PyTorch
    if torch.cuda.is_available():  # Có GPU
        torch.cuda.manual_seed_all(seed)  # cố định cho mọi GPU
    torch.backends.cudnn.benchmark = False  # Tắt tự dò thuật toán nhanh nhất
    torch.backends.cudnn.deterministic = True  # Bắt buộc tính theo cách lặp lại được
