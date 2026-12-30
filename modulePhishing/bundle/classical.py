"""Strong, independently fitted classical baselines."""  # Mô tả file: các mô hình học máy truyền thống (TF-IDF + hồi quy logistic, LightGBM)

from pathlib import Path  # Path: xử lý đường dẫn file/thư mục
import joblib  # joblib: lưu/nạp mô hình scikit-learn
import numpy as np  # numpy: tính toán trên mảng số
from scipy.sparse import hstack, csr_matrix  # Ma trận thưa: tiết kiệm bộ nhớ khi phần lớn giá trị là 0
from sklearn.feature_extraction.text import TfidfVectorizer  # TfidfVectorizer: đổi chữ thành vector TF-IDF
from sklearn.linear_model import LogisticRegression  # LogisticRegression: hồi quy logistic
from lightgbm import LGBMClassifier, early_stopping  # LightGBM và cơ chế dừng sớm
from common import view_text, numeric_matrix  # Lấy chữ của trang và ma trận đặc trưng số


class Classical:  # Mô hình truyền thống, chọn loại qua tham số kind
    def __init__(self, kind, preprocess, settings):  # Nhận loại mô hình, thông tin tiền xử lý và cấu hình
        self.kind, self.preprocess, self.settings = kind, preprocess, settings  # Lưu lại
        self.url_vectorizer = None  # Bộ TF-IDF cho URL
        self.word_vectorizer = None  # Bộ TF-IDF theo từ
        self.char_vectorizer = None  # Bộ TF-IDF theo cụm ký tự

    def matrix(self, rows, fit=False):  # Đổi các trang thành ma trận đặc trưng; fit=True là lúc huấn luyện
        if self.kind == "lightgbm_numeric":  # LightGBM chỉ dùng đặc trưng số
            return numeric_matrix(rows, self.preprocess)  # trả về ma trận số
        parts = []  # parts: các phần đặc trưng sẽ ghép lại
        if self.kind in ("tfidf_url", "tfidf_full"):  # Loại mô hình có dùng URL
            if fit:  # Lúc huấn luyện thì tạo bộ TF-IDF mới
                self.url_vectorizer = TfidfVectorizer(  # cho URL
                    analyzer="char",  # tách theo ký tự
                    ngram_range=(2, 5),  # cụm từ 2 đến 5 ký tự
                    max_features=self.settings["tfidf_url_features"],  # số đặc trưng tối đa
                    min_df=2,  # bỏ cụm chỉ xuất hiện 1 lần
                    sublinear_tf=True,  # dùng log số lần xuất hiện để giảm lấn át
                    dtype=np.float32,  # số thực 32 bit
                )
            method = (  # Chọn hàm phù hợp
                self.url_vectorizer.fit_transform  # vừa học vừa đổi
                if fit  # khi huấn luyện
                else self.url_vectorizer.transform  # chỉ đổi khi dự đoán
            )
            parts.append(method([str(r["url"]) for r in rows]))  # Đổi URL thành vector
        if self.kind in ("tfidf_text", "tfidf_full"):  # Loại mô hình có dùng chữ trên trang
            texts = [view_text(r) for r in rows]  # Lấy chữ của từng trang
            if fit:  # Lúc huấn luyện thì tạo bộ TF-IDF mới
                self.word_vectorizer = TfidfVectorizer(  # theo từ
                    ngram_range=(1, 2),  # từ đơn và cặp từ
                    max_features=self.settings["tfidf_text_features"],  # số đặc trưng tối đa
                    min_df=2,  # bỏ từ chỉ xuất hiện 1 lần
                    sublinear_tf=True,  # dùng log số lần xuất hiện
                    dtype=np.float32,  # số thực 32 bit
                )
                self.char_vectorizer = TfidfVectorizer(  # theo cụm ký tự
                    analyzer="char",  # tách theo ký tự
                    ngram_range=(3, 5),  # cụm từ 3 đến 5 ký tự
                    max_features=self.settings["tfidf_text_features"],  # số đặc trưng tối đa
                    min_df=2,  # bỏ cụm chỉ xuất hiện 1 lần
                    sublinear_tf=True,  # dùng log số lần xuất hiện
                    dtype=np.float32,  # số thực 32 bit
                )
            for vectorizer in (self.word_vectorizer, self.char_vectorizer):  # Lần lượt dùng hai bộ
                parts.append(  # thêm vào danh sách
                    (vectorizer.fit_transform if fit else vectorizer.transform)(texts)  # đổi chữ thành vector
                )
        if self.kind == "tfidf_full":  # Mô hình đầy đủ có thêm đặc trưng số
            parts.append(csr_matrix(numeric_matrix(rows, self.preprocess) * 0.25))  # nhân 0.25 để không lấn át phần chữ
        return hstack(parts, format="csr")  # Ghép các phần theo chiều ngang

    def fit(self, training, validation, sample_weight=None):  # Huấn luyện từ dữ liệu gốc
        x = self.matrix(training, True)  # Tạo ma trận đặc trưng
        return self.fit_matrix(x, training, validation, sample_weight)  # Huấn luyện trên ma trận

    def fit_matrix(self, x, training, validation, sample_weight=None):  # Huấn luyện khi đã có ma trận
        y = np.asarray([r["y"] for r in training])  # Nhãn: 1 là lừa đảo, 0 là hợp pháp
        if self.kind == "lightgbm_numeric":  # Loại LightGBM
            v = self.matrix(validation)  # Ma trận tập kiểm định
            self.estimator = LGBMClassifier(  # Tạo mô hình LightGBM
                n_estimators=1500,  # tối đa 1500 cây
                learning_rate=0.03,  # tốc độ học
                num_leaves=31,  # số lá mỗi cây
                min_child_samples=40,  # mỗi lá có ít nhất 40 mẫu
                colsample_bytree=0.9,  # mỗi cây dùng 90% đặc trưng
                reg_lambda=2.0,  # phạt để tránh học vẹt
                n_jobs=4,  # dùng 4 luồng
                random_state=42,  # hạt giống ngẫu nhiên
                verbosity=-1,  # không in chi tiết
                deterministic=True,  # kết quả lặp lại được
                force_col_wise=True,  # cách tính theo cột
                metric="average_precision",  # tiêu chí: average precision
            )
            self.estimator.fit(  # Huấn luyện
                x,  # đặc trưng
                y,  # nhãn
                eval_set=[(v, [r["y"] for r in validation])],  # tập kiểm định để theo dõi
                eval_metric="average_precision",  # tiêu chí theo dõi
                callbacks=[early_stopping(80, first_metric_only=True, verbose=False)],  # dừng nếu 80 vòng không tốt hơn
            )
        else:  # Trường hợp còn lại
            self.estimator = LogisticRegression(  # Các loại còn lại dùng hồi quy logistic
                C=1.0 if self.kind == "tfidf_url" else 4.0,  # C: mức độ phạt, khác nhau theo loại
                solver="liblinear",  # thuật toán tối ưu
                max_iter=1500,  # số vòng lặp tối đa
                random_state=42,  # hạt giống ngẫu nhiên
            )
            self.estimator.fit(x, y, sample_weight=sample_weight)  # Huấn luyện, có thể kèm trọng số từng mẫu
        return self  # Trả về chính đối tượng

    def logits(self, rows):  # Tính điểm thô (logit)
        x = self.matrix(rows)  # Tạo ma trận đặc trưng
        if self.kind == "lightgbm_numeric":  # Loại LightGBM
            return self.estimator.booster_.predict(x, raw_score=True)  # lấy điểm thô của các cây
        return self.estimator.decision_function(x)  # Hồi quy logistic: tổng trọng số x đặc trưng + hệ số tự do

    def contributions(self, rows, top=12):  # Tìm đặc trưng ảnh hưởng nhiều nhất tới kết quả
        x = self.matrix(rows)  # Tạo ma trận đặc trưng
        if self.kind == "lightgbm_numeric":  # Loại LightGBM
            values = self.estimator.booster_.predict(x, pred_contrib=True)[0]  # dùng TreeSHAP để tính mức đóng góp
            names = self.preprocess["keys"]  # tên các đặc trưng
            bias = float(values[-1])  # giá trị cuối là mức nền
            values = values[:-1]  # bỏ mức nền ra khỏi danh sách
        else:  # Trường hợp còn lại
            names = []  # names: tên các đặc trưng
            for label, vectorizer in [  # Duyệt ba bộ TF-IDF
                ("url", self.url_vectorizer),  # URL
                ("word", self.word_vectorizer),  # từ
                ("char", self.char_vectorizer),  # cụm ký tự
            ]:
                if vectorizer is not None:  # Bộ nào có dùng
                    names.extend(  # thêm tên đặc trưng
                        label + ":" + n for n in vectorizer.get_feature_names_out()  # kèm tiền tố cho biết loại
                    )
            if self.kind == "tfidf_full":  # Mô hình đầy đủ
                names.extend(self.preprocess["keys"])  # thêm tên đặc trưng số
            values = np.asarray(x.multiply(self.estimator.coef_).toarray()[0])  # Mức đóng góp = giá trị đặc trưng x trọng số
            bias = float(self.estimator.intercept_[0])  # Mức nền là hệ số tự do
        indices = np.argsort(np.abs(values))[::-1][:top]  # Lấy các đặc trưng có độ lớn cao nhất
        return dict(  # Trả về kết quả
            method=(  # Tên phương pháp
                "TreeSHAP raw-logit contributions"  # TreeSHAP
                if self.kind == "lightgbm_numeric"  # khi là LightGBM
                else "exact linear raw-logit contributions"  # đóng góp tuyến tính chính xác
            ),
            bias=bias,  # Mức nền
            total_logit=float(bias + values.sum()),  # Tổng điểm thô
            features=[  # Danh sách đặc trưng
                dict(feature=str(names[i]), contribution=float(values[i]))  # tên và mức đóng góp
                for i in indices  # của các đặc trưng đã chọn
            ],
        )
