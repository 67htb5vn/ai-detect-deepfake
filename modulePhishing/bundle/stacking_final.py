import numpy as np  # numpy: tính toán trên mảng số
import pandas as pd  # pandas: xử lý dữ liệu dạng bảng
from sklearn.feature_extraction import DictVectorizer  # DictVectorizer: đổi dict thành vector
from sklearn.feature_extraction.text import TfidfVectorizer  # TfidfVectorizer: đổi chữ thành vector TF-IDF
from sklearn.linear_model import LogisticRegression  # Hồi quy logistic
from sklearn.model_selection import StratifiedGroupKFold  # Chia dữ liệu theo nhóm, giữ tỉ lệ nhãn
from sklearn.pipeline import make_pipeline  # Nối các bước xử lý
from sklearn.preprocessing import MaxAbsScaler  # Chia mỗi cột cho giá trị lớn nhất

SOURCES = ("phreshphish", "compphish", "phishvn")  # Ba nguồn dữ liệu
BRANCHES = ("url", "text", "dom")  # Ba nhánh


def x(row, branch):  # Lấy dữ liệu của một nhánh
    if branch == "text":  # Nhánh chữ
        return (row.get("priority_text") or row.get("text") or "")[:2000]  # lấy tối đa 2000 ký tự
    features = row["url_numeric"] if branch == "url" else row["numeric"]  # Nhánh URL hoặc DOM
    excluded = {"lang", "language", "text_length", "text_chars", "has_text"}  # Bỏ các đặc trưng dễ làm lộ nguồn dữ liệu
    return {k: v for k, v in features.items()  # Giữ lại các đặc trưng
            if k not in excluded and isinstance(v, (int, float)) and np.isfinite(v)}  # không bị loại và là số hợp lệ


def fit_branch(rows, branch, seed):  # Huấn luyện mô hình cho một nhánh
    transform = (TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2,  # Chữ: cụm 3 đến 5 ký tự
                                  max_features=40000, sublinear_tf=True)  # tối đa 40000 đặc trưng
                 if branch == "text" else DictVectorizer())  # URL và DOM: dùng DictVectorizer
    model = make_pipeline(transform, MaxAbsScaler(), LogisticRegression(  # Nối: đổi đặc trưng, chia tỉ lệ, hồi quy logistic
        C=1.0, max_iter=1000, random_state=seed))  # mức phạt, số vòng lặp, hạt giống ngẫu nhiên
    model.fit([x(r, branch) for r in rows], [r["y"] for r in rows],  # Huấn luyện
              logisticregression__sample_weight=weights(rows))  # có trọng số từng mẫu
    return model  # Trả về mô hình


def branch_scores(models, rows):  # Tính điểm của cả ba nhánh
    return np.column_stack([models[b].decision_function([x(r, b) for r in rows])  # Mỗi nhánh một cột
                            for b in BRANCHES])  # theo thứ tự cố định


def groups(rows):  # Xác định nhóm của từng dòng
    return np.array([r["group"] if r["source"] == "phreshphish" else r["domain_group"]  # phreshphish dùng group, còn lại dùng tên miền
                     for r in rows])  # duyệt từng dòng


def grouped_folds(rows, seed):  # Chia 5 phần, cùng nhóm luôn ở cùng một phần
    y = np.array([r["y"] for r in rows])  # Nhãn
    return StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(y, y, groups(rows))  # Trả về cách chia


def require_classes(rows, context):  # Kiểm tra có đủ hai nhãn
    if {r["y"] for r in rows} != {0, 1}:  # Thiếu nhãn
        raise ValueError("Both labels required: " + context)  # báo lỗi


def weights(rows):  # Tính trọng số để cân bằng nguồn và nhãn
    counts = pd.Series([(r["source"], r["y"]) for r in rows]).value_counts()  # Đếm số mẫu theo nguồn và nhãn
    w = np.array([1 / counts[(r["source"], r["y"])] for r in rows])  # Nhóm càng ít mẫu thì trọng số càng lớn
    return w / w.mean()  # Chia để trung bình bằng 1
