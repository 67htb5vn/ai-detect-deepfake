"""Report data for the fixed test set and calibration threshold audit."""  # Mô tả file: tạo số liệu báo cáo cho tập kiểm thử và kiểm tra ngưỡng
import hashlib  # Thư viện tính mã băm

import numpy as np  # numpy: tính toán trên mảng số
import pandas as pd  # pandas: xử lý dữ liệu dạng bảng
from sklearn.calibration import calibration_curve  # Đường hiệu chỉnh: so xác suất dự đoán với thực tế
from sklearn.metrics import precision_recall_curve, roc_curve  # Đường precision-recall và ROC

from common import apply_calibration, calibration_partition  # Các hàm tiện ích


def group_bootstrap(frame, anchor, cap, repeats, seed):  # Ước lượng khoảng tin cậy bằng cách lấy mẫu lại theo nhóm
    """Paired percentile intervals, resampling groups within each source."""  # Mô tả hàm: lấy mẫu lại các nhóm trong từng nguồn
    y = frame["label"].to_numpy()  # Nhãn
    names = [name for name in frame if name.startswith("score_")]  # Các cột điểm của mô hình
    prepared = []  # Dữ liệu đã chuẩn bị
    for name in names:  # Duyệt từng mô hình
        scores = frame[name].to_numpy()  # Điểm
        order = np.argsort(-scores, kind="stable")  # Xếp điểm giảm dần
        boundaries = np.r_[np.flatnonzero(np.diff(scores[order])), len(order) - 1]  # Vị trí điểm thay đổi giá trị
        prepared.append((order, boundaries, y[order]))  # Lưu lại
    clusters, group_ids = np.unique(  # Tìm các nhóm không trùng
        (frame["source"] + ":" + frame["group"]).to_numpy(dtype=str), return_inverse=True)  # tên nhóm gồm nguồn và nhóm
    strata = [np.flatnonzero(np.char.startswith(clusters, source + ":"))  # Các nhóm của từng nguồn
              for source in frame["source"].unique()]  # duyệt từng nguồn
    rng = np.random.default_rng(seed)  # Bộ sinh số ngẫu nhiên
    values = np.empty((repeats, len(names)))  # Bảng kết quả từng lần
    kept = 0  # Số lần hợp lệ
    for _ in range(repeats):  # Lặp nhiều lần
        sampled = np.concatenate([rng.choice(ids, len(ids), replace=True) for ids in strata])  # Chọn ngẫu nhiên các nhóm, có lặp lại
        weight = np.bincount(sampled, minlength=len(clusters))[group_ids]  # Số lần mỗi dòng được chọn
        positives = weight[y == 1].sum()  # Số trang lừa đảo
        negatives = weight[y == 0].sum()  # Số trang hợp pháp
        if not positives or not negatives:  # Thiếu một loại
            continue  # bỏ qua lần này
        for j, (order, boundaries, positive) in enumerate(prepared):  # Duyệt từng mô hình
            w = weight[order]  # Trọng số theo thứ tự điểm
            tp = np.cumsum(w * positive)[boundaries]  # Cộng dồn số bắt đúng
            fp = np.cumsum(w * (1 - positive))[boundaries]  # Cộng dồn số báo nhầm
            values[kept, j] = tp[fp <= cap * negatives].max(initial=0) / positives  # Tỉ lệ bắt được khi giới hạn báo nhầm
        kept += 1  # Tăng số lần hợp lệ
    if kept == 0:  # Không có lần nào hợp lệ
        raise ValueError("No valid two-class bootstrap replicates")  # báo lỗi
    anchor_idx = names.index("score_" + anchor)  # Vị trí mô hình làm mốc
    output = []  # Kết quả
    for j, name in enumerate(names):  # Duyệt từng mô hình
        interval = np.quantile(values[:kept, j], [.025, .975])  # Khoảng tin cậy 95%
        delta = values[:kept, j] - values[:kept, anchor_idx]  # Chênh lệch so với mốc
        low, high = np.quantile(delta, [.025, .975])  # Khoảng tin cậy của chênh lệch
        output.append(dict(model=name.removeprefix("score_"), reference=anchor,  # Lưu tên mô hình và mốc
                           ci_low=interval[0], ci_high=interval[1],  # khoảng tin cậy
                           delta_ci_low=low, delta_ci_high=high, valid_draws=kept))  # khoảng chênh lệch và số lần hợp lệ
    return pd.DataFrame(output)  # Trả về bảng kết quả


def threshold_counts(rows, cap):  # Đếm số mẫu dùng để chọn ngưỡng
    label = np.asarray([r["y"] for r in rows])  # Nhãn
    source = np.asarray([r["source"] for r in rows])  # Nguồn
    fit = calibration_partition(rows)  # Chia hai phần
    output = []  # Kết quả
    for name in (*sorted(set(source)), "pooled"):  # Duyệt từng nguồn rồi tới tất cả
        scope = source == name if name != "pooled" else np.ones(len(rows), dtype=bool)  # Chọn các dòng thuộc nguồn đó
        chosen = int((scope & ~fit & (label == 0)).sum())  # Số trang hợp pháp dùng chọn ngưỡng
        output.append(dict(source=name, benign_fit=int((scope & fit & (label == 0)).sum()),  # Số trang hợp pháp dùng hiệu chỉnh
                           benign_threshold=chosen, positive_threshold=int((scope & ~fit & (label == 1)).sum()),  # số trang ở phần chọn ngưỡng
                           global_fp_allowance=int(cap * chosen) if name == "pooled" else None,  # số lần báo nhầm được phép
                           fpr_step=1 / chosen if chosen else None))  # mỗi lần báo nhầm làm tỉ lệ tăng bao nhiêu
    return pd.DataFrame(output)  # Trả về bảng kết quả


def describe_cohort(parts, reports):  # Mô tả bộ dữ liệu
    rows = pd.DataFrame([  # Tạo bảng từ các dòng
        dict(split=split, source=row["source"], label=row["y"],  # tập, nguồn, nhãn
             url_chars=len(row["url"]), text_chars=row.get("text_chars", len(row.get("text") or "")),  # độ dài URL và chữ
             text_truncated=bool(row.get("text_truncated")), has_dom=bool(row.get("dom_available")))  # chữ có bị cắt, có DOM không
        for split, items in parts.items() for row in items  # duyệt từng tập và từng dòng
    ])
    (rows.groupby(["split", "source", "label"]).agg(  # Gom theo tập, nguồn, nhãn
        n=("label", "size"), median_url_chars=("url_chars", "median"),  # số mẫu và độ dài URL trung vị
        median_text_chars=("text_chars", "median"), text_truncation_rate=("text_truncated", "mean"),  # độ dài chữ trung vị, tỉ lệ bị cắt
        dom_coverage=("has_dom", "mean")).reset_index().to_csv(reports / "cohort_eda.csv", index=False))  # tỉ lệ có DOM; ghi ra file CSV


def write_diagnostics(rows, probabilities, locked, winner, comparison, reports, cap, repeats, seed):  # Ghi toàn bộ báo cáo chi tiết
    y = np.asarray([row["y"] for row in rows])  # Nhãn
    frame = pd.DataFrame(dict(label=y, source=[r["source"] for r in rows],  # Bảng gồm nhãn, nguồn
                              group=[str(r["group"]) for r in rows]))  # và nhóm
    for name in comparison:  # Duyệt các mô hình cần so
        frame["score_" + name] = probabilities[name]  # thêm cột điểm
    group_bootstrap(frame, "tfidf_full", cap, repeats, seed).to_csv(  # Tính khoảng tin cậy
        reports / "test_tpr_bootstrap.csv", index=False)  # ghi ra file CSV

    curves = []  # Dữ liệu các đường cong
    names = list(dict.fromkeys([winner, "tfidf_full", "stacking_oof"]))  # Các mô hình cần vẽ, bỏ trùng
    for name in names:  # Duyệt từng mô hình
        p = probabilities[name]  # Xác suất
        fpr, tpr, _ = roc_curve(y, p)  # Đường ROC
        precision, recall, _ = precision_recall_curve(y, p)  # Đường precision-recall
        observed, estimated = calibration_curve(y, p, n_bins=10, strategy="quantile")  # Đường hiệu chỉnh, chia 10 nhóm
        for kind, x, value in (("ROC", fpr, tpr), ("PR", recall, precision),  # Duyệt ba loại đường: ROC và PR
                               ("Reliability", estimated, observed)):  # và độ tin cậy
            curves.extend(dict(model=name, curve=kind, x=a, y=b) for a, b in zip(x, value))  # lưu từng điểm của đường
    pd.DataFrame(curves).to_csv(reports / "test_curves.csv", index=False)  # Ghi ra file CSV

    p = probabilities[winner]  # Xác suất của mô hình chính
    threshold = locked[winner]["threshold"]  # Ngưỡng của mô hình chính
    wrong = np.flatnonzero((p >= threshold) != y)  # Các dòng đoán sai
    errors = []  # Danh sách lỗi
    for label in (0, 1):  # Duyệt hai nhãn
        choices = sorted((i for i in wrong if y[i] == label),  # Các lỗi thuộc nhãn đó
                         key=lambda i: abs(p[i] - threshold), reverse=True)  # xếp lỗi nặng nhất lên trước
        for i in choices[:8]:  # Lấy 8 lỗi đầu
            row = rows[i]  # Dòng dữ liệu
            errors.append(dict(case="FN" if label else "FP", source=row["source"],  # FN: bỏ sót; FP: báo nhầm
                               sample_id=hashlib.sha256(row["row_id"].encode()).hexdigest()[:16],  # mã mẫu đã băm để không lộ URL
                               score=p[i], threshold=threshold, url_chars=len(row["url"]),  # điểm, ngưỡng và độ dài URL
                               text_chars=row.get("text_chars", len(row.get("text") or "")),  # độ dài chữ
                               text_truncated=bool(row.get("text_truncated")),  # chữ có bị cắt không
                               has_dom=bool(row.get("dom_available"))))  # có DOM không
    pd.DataFrame(errors, columns=["case", "source", "sample_id", "score", "threshold",  # Tạo bảng với các cột cố định
                                  "url_chars", "text_chars", "text_truncated", "has_dom"]).to_csv(  # các cột còn lại
        reports / "test_error_examples.csv", index=False)  # ghi ra file CSV
