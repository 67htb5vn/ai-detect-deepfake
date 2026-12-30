"""Matched three-source comparisons and leave-one-source-out evaluation."""  # Mô tả file: so sánh trên ba nguồn dữ liệu và thử bỏ từng nguồn
from copy import copy  # copy: sao chép đối tượng
import gzip  # gzip: đọc file nén .gz
import hashlib  # hashlib: tính mã băm như SHA-256
import io  # io: đọc dữ liệu dạng luồng
import json  # json: đọc/ghi dữ liệu JSON
import shutil  # shutil: chép file
import zipfile  # zipfile: đọc file .zip
from pathlib import Path  # Path: xử lý đường dẫn file/thư mục

import joblib  # joblib: lưu/nạp mô hình scikit-learn
import numpy as np  # numpy: tính toán trên mảng số
import pandas as pd  # pandas: xử lý dữ liệu dạng bảng
from sklearn.linear_model import LogisticRegression  # Hồi quy logistic
from sklearn.metrics import average_precision_score, roc_curve  # Chỉ số average precision và đường ROC

from classical import Classical  # Các mô hình truyền thống
from common import (apply_calibration, atomic_json, calibration_partition,  # Các hàm tiện ích dùng chung
                    fit_preprocess, fpr_threshold, metrics, numeric_matrix, platt_fit, sha, verified_path)  # chuẩn hóa, chọn ngưỡng, chỉ số, hiệu chỉnh, mã băm
from report_diagnostics import threshold_counts, write_diagnostics  # Các hàm tạo báo cáo
from stacking_final import (BRANCHES, SOURCES, branch_scores, fit_branch,  # Các hàm của mô hình xếp chồng
                            grouped_folds, require_classes, weights)  # chia nhóm, kiểm tra nhãn, tính trọng số


class Stacking:  # Mô hình xếp chồng: gộp điểm của ba nhánh URL, chữ, DOM
    kind = "stacking_oof"  # Tên loại mô hình

    def fit(self, rows, seed):  # Huấn luyện
        oof = np.full((len(rows), len(BRANCHES)), np.nan)  # Bảng điểm OOF: điểm trên phần mô hình chưa học
        for fit, held in grouped_folds(rows, seed):  # Duyệt 5 cách chia
            inner = [rows[i] for i in fit]  # Dữ liệu dùng để học
            require_classes(inner, "stacking inner train")  # Phải có đủ hai nhãn
            branches = {b: fit_branch(inner, b, seed) for b in BRANCHES}  # Huấn luyện ba nhánh
            oof[held] = branch_scores(branches, [rows[i] for i in held])  # Chấm điểm phần giữ lại
        if not np.isfinite(oof).all():  # Còn ô chưa có điểm
            raise ValueError("Incomplete OOF scores")  # báo lỗi
        self.meta = LogisticRegression(random_state=seed).fit(  # Mô hình gộp: học từ điểm OOF
            oof, [row["y"] for row in rows], sample_weight=weights(rows))  # điểm, nhãn và trọng số
        self.branches = {b: fit_branch(rows, b, seed) for b in BRANCHES}  # Huấn luyện lại ba nhánh trên toàn bộ dữ liệu
        return self  # Trả về chính đối tượng

    def logits(self, rows):  # Tính điểm thô
        return self.meta.decision_function(branch_scores(self.branches, rows))  # Chấm ba nhánh rồi gộp lại


def labels(rows):  # Lấy nhãn của các dòng
    return np.asarray([row["y"] for row in rows])  # Trả về mảng nhãn


def operating_tpr(y, score, cap):  # Tỉ lệ bắt được lừa đảo khi giới hạn báo nhầm
    fpr, tpr, _ = roc_curve(y, score, drop_intermediate=False)  # Tính đường ROC
    return float(tpr[fpr <= cap].max())  # Lấy mức cao nhất trong giới hạn báo nhầm


def lock_threshold(raw, rows, cap):  # Khóa hiệu chỉnh và ngưỡng trước khi kiểm thử
    y = labels(rows)  # Nhãn
    fit = calibration_partition(rows)  # Chia hai phần
    if set(y[fit]) != {0, 1} or set(y[~fit]) != {0, 1}:  # Phần nào thiếu nhãn
        raise ValueError("Both labels needed in the two calibration partitions")  # báo lỗi
    calibrator = platt_fit(raw[fit], y[fit])  # Phần 1: học hiệu chỉnh
    probabilities = apply_calibration(raw[~fit], calibrator)  # Phần 2: tính xác suất
    return dict(calibrator=calibrator, threshold=fpr_threshold(y[~fit], probabilities, cap))  # và chọn ngưỡng theo giới hạn báo nhầm


def evaluate(name, rows, raw, locked, cap):  # Đánh giá mô hình trên từng nguồn
    sources = np.asarray([row["source"] for row in rows])  # Nguồn của từng dòng
    y = labels(rows)  # Nhãn
    probabilities = apply_calibration(raw, locked["calibrator"])  # Xác suất đã hiệu chỉnh
    for source in (*sorted(set(sources)), "pooled"):  # Duyệt từng nguồn rồi tới tất cả
        mask = np.ones(len(rows), dtype=bool) if source == "pooled" else sources == source  # Chọn các dòng thuộc nguồn đó
        yield dict(model=name, source=source, n=int(mask.sum()), positives=int(y[mask].sum()),  # Trả về tên, nguồn, số mẫu, số lừa đảo
                   tpr_at_fpr_1=operating_tpr(y[mask], probabilities[mask], cap),  # tỉ lệ bắt được khi giới hạn báo nhầm
                   **metrics(y[mask], probabilities[mask], locked["threshold"]))  # và các chỉ số khác


def attach_graphs(parts, root, ready, manifest, mapping, archive, vn, config, settings, benchmark_keys):  # Gắn đồ thị DOM vào mọi dòng dữ liệu
    from final_cohorts import comp_input_sha, compphish_rows, source_labeled_vn  # Các hàm đọc từng nguồn dữ liệu
    from collections import Counter  # Counter: đếm số lần
    from dom_graph import build_graph  # Hàm tạo đồ thị DOM

    for key, path in (("mapping", mapping), ("archive", archive), ("vn", vn)):  # Duyệt ba file đầu vào
        if comp_input_sha(path) != manifest["input_hashes"][key]:  # Mã băm không khớp
            raise ValueError(f"Input checksum mismatch: {key}")  # báo lỗi
    wanted = {(r["source"], r["row_id"]): r for rows in parts.values() for r in rows}  # Các dòng cần gắn đồ thị

    benchmark_pages = {}  # Các trang dùng để đo tốc độ

    def attach(source, key, raw):  # Gắn đồ thị cho một dòng
        row = wanted.get((source, key))  # Tìm dòng tương ứng
        if row is None:  # Không cần dòng này
            return  # bỏ qua
        html = raw.get("html")  # HTML gốc
        if (isinstance(html, str) and raw["url"].strip() == row["url"].strip()  # Có HTML và URL khớp
                and hashlib.sha256(html.encode()).hexdigest() == row["html_hash"]):  # mã băm HTML cũng khớp
            row["_graph"] = build_graph(row["url"], html, settings)  # tạo đồ thị
            if (source, key) in benchmark_keys:  # là trang dùng để đo tốc độ
                benchmark_pages[source, key] = (row["url"], html)  # giữ lại URL và HTML
            del wanted[(source, key)]  # đánh dấu đã xong

    def consume_phresh(stream):  # Đọc nguồn phreshphish
        for line in stream:  # Duyệt từng dòng
            raw = json.loads(line)  # Đọc JSON
            attach("phreshphish", raw["row_id"], raw)  # Gắn đồ thị

    for split in ("train", "validation", "calibration"):  # Duyệt ba tập
        path = verified_path(root, f"development/{split}_raw_html.jsonl.gz", ready)  # Đường dẫn đã kiểm tra
        with gzip.open(path, "rt", encoding="utf-8") as stream:  # Mở file nén
            consume_phresh(stream)  # đọc từng dòng
    with zipfile.ZipFile(verified_path(root, "holdout_sealed.zip", ready)) as zf:  # Mở file zip của tập kiểm thử
        with zf.open("holdout_raw_html.jsonl.gz") as file, gzip.GzipFile(fileobj=file) as gz:  # mở file nén bên trong
            consume_phresh(io.TextIOWrapper(gz, encoding="utf-8"))  # đọc từng dòng
    comp = dict(mapping=mapping, html_zip=archive if archive.is_file() else None, root=archive)  # Thông tin nguồn compphish
    for source, stream in (("compphish", compphish_rows(comp, config["max_html_chars"])),  # Duyệt hai nguồn còn lại: compphish
                           ("phishvn", source_labeled_vn(vn, Counter()))):  # và phishvn
        for raw in stream:  # Duyệt từng trang
            attach(source, source + ":" + str(raw["source_id"]), raw)  # Gắn đồ thị
    if wanted:  # Còn dòng chưa có HTML
        raise ValueError(f"Missing verified raw HTML for {len(wanted)} cohort rows")  # báo lỗi
    return [benchmark_pages[key] for key in benchmark_keys]  # Trả về các trang đo tốc độ


def prepare_models(parts, preprocess, settings, config, manifest, root, ready,  # Huấn luyện, chọn và khóa các mô hình
                   mapping, archive, vn, bundle, output):  # các đường dẫn dữ liệu và kết quả
    import torch  # torch: thư viện học sâu
    from huggingface_hub import snapshot_download  # Tải mô hình từ Hugging Face
    from inference import arrays_from_rows, predict_spec  # Đổi dữ liệu và dự đoán
    from models import transformers_api  # Nạp thư viện transformers
    from train_engine import fit_one  # Huấn luyện một mạng nơ-ron

    cap = settings["target_fpr"]  # Giới hạn báo nhầm
    seed = settings["selection_seed"]  # Hạt giống ngẫu nhiên
    specs, locked, validation, results = {}, {}, [], []  # Thông tin mô hình, ngưỡng, kết quả kiểm định và kiểm thử
    scores = {}  # Hàm tính điểm của từng mô hình
    validation_scores = {}  # Điểm trên tập kiểm định
    training, dev = parts["train"], parts["validation"]  # Tập huấn luyện và tập kiểm định

    snapshot = snapshot_download(settings["model_id"], revision=settings["model_revision"],  # Tải mô hình chữ, đúng phiên bản đã khóa
                                 allow_patterns=["config.json", "model.safetensors",  # chỉ tải các file cần thiết
                                                 "tokenizer*", "vocab.txt", "special_tokens_map.json"])  # bộ tách từ và từ vựng
    tokenizer = transformers_api()[2].from_pretrained(snapshot, local_files_only=True)  # Nạp bộ tách từ

    def register(name, kind, path, raw):  # Ghi nhận một mô hình đã huấn luyện
        specs[name] = dict(kind=kind, path=path)  # Lưu loại và đường dẫn
        y = labels(dev)  # Nhãn tập kiểm định
        validation_logits = raw("validation")  # Điểm trên tập kiểm định
        validation_scores[name] = validation_logits  # Lưu lại
        validation.append(dict(model=name, ap=average_precision_score(y, validation_logits),  # Tính average precision
                               tpr_at_fpr_1=operating_tpr(y, validation_logits, cap)))  # và tỉ lệ bắt được khi giới hạn báo nhầm
        scores[name] = raw  # Lưu hàm tính điểm

    for name in ("tfidf_url", "tfidf_text", "lightgbm_numeric", "stacking_oof", "tfidf_full"):  # Duyệt các mô hình truyền thống
        print("Train:", name, flush=True)  # In tên mô hình
        if name == "tfidf_full":  # Mô hình TF-IDF đầy đủ
            base_tfidf = Classical(name, preprocess, settings)  # tạo mô hình
            tfidf_matrix = base_tfidf.matrix(training, fit=True)  # tạo ma trận đặc trưng
            model = base_tfidf.fit_matrix(tfidf_matrix, training, dev)  # huấn luyện
        elif name == "stacking_oof":  # Mô hình xếp chồng
            model = Stacking().fit(training, seed)  # huấn luyện
        else:  # Các mô hình khác
            model = Classical(name, preprocess, settings).fit(training, dev)  # huấn luyện
        path = f"models/{name}.joblib"  # Đường dẫn lưu
        joblib.dump(model, bundle / path)  # Lưu mô hình
        if name == "lightgbm_numeric":  # LightGBM
            importance = model.estimator.booster_.feature_importance(importance_type="gain")  # mức quan trọng của đặc trưng
            pd.DataFrame(dict(feature=preprocess["keys"], gain=importance)).sort_values(  # xếp theo mức quan trọng
                "gain", ascending=False).to_csv(bundle / "reports" / "lightgbm_gain.csv", index=False)  # ghi ra file CSV
        register(name, "classical", path,  # Ghi nhận mô hình
                 lambda split, fitted=model: np.concatenate([  # hàm tính điểm
                     fitted.logits(parts[split][i:i + 512])  # chấm từng lô 512 trang
                     for i in range(0, len(parts[split]), 512)]))  # cho đến hết tập

    for weight in (3, 6):  # Thử tăng trọng số trang lừa đảo tiếng Việt
        name = f"tfidf_full_vn_{weight}x"  # Tên mô hình
        weights = [weight if r["source"] == "phishvn" and r["y"] else 1 for r in training]  # Trọng số từng mẫu
        model = copy(base_tfidf).fit_matrix(tfidf_matrix, training, dev, sample_weight=weights)  # Huấn luyện lại với trọng số mới
        path = f"models/{name}.joblib"  # Đường dẫn lưu
        joblib.dump(model, bundle / path)  # Lưu mô hình
        register(name, "classical", path, lambda split, fitted=model: np.concatenate([  # Ghi nhận mô hình
            fitted.logits(parts[split][i:i + 512]) for i in range(0, len(parts[split]), 512)]))  # chấm từng lô 512 trang

    del tfidf_matrix  # Xóa ma trận cho nhẹ bộ nhớ
    rng = np.random.default_rng(seed)  # Bộ sinh số ngẫu nhiên
    benchmark_keys = []  # Các trang dùng để đo tốc độ
    for source in SOURCES:  # Duyệt từng nguồn
        ids = sorted(r["row_id"] for r in dev if r["source"] == source)  # Các trang của nguồn đó
        benchmark_keys.extend((source, key) for key in rng.choice(ids, min(len(ids), 12), replace=False))  # Chọn ngẫu nhiên tối đa 12 trang
    benchmark_pages = attach_graphs(parts, root, ready, manifest, mapping, archive, vn,  # Gắn đồ thị DOM
                                    config, settings, benchmark_keys)  # theo cấu hình
    tokenizer.model_max_length = 10**9  # Bỏ giới hạn độ dài, dự án tự cắt
    tokenizer.save_pretrained(bundle / "tokenizer")  # Lưu bộ tách từ vào gói
    arrays = {}  # Mảng số của từng tập
    for split, rows in parts.items():  # Duyệt từng tập
        arrays[split] = arrays_from_rows(rows, tokenizer, preprocess, settings)  # đổi sang mảng số
        for row in rows:  # duyệt từng dòng
            del row["_graph"]  # xóa đồ thị cho nhẹ bộ nhớ
    variants = ("url", "text", "dom_stats", "dom", "url_text", "url_dom", "text_dom",  # Các biến thể mạng nơ-ron
                "concat", "gated", "cross_attention_stats", "cross_attention")  # gồm các cách kết hợp khác nhau
    code = Path(__file__).parent  # Thư mục mã nguồn
    contract = dict(cohort_sha256=manifest["sha256"], settings=settings,  # Điều kiện của lần chạy: dữ liệu và cấu hình
                    code={p.name: sha(p) for p in sorted(code.glob("*.py"))})  # mã băm của từng file code
    for name in variants:  # Duyệt từng biến thể
        directory = output / "checkpoints" / name  # Thư mục lưu checkpoint
        fit_one(settings, name, seed, arrays["train"], arrays["validation"],  # Huấn luyện
                snapshot, directory, dict(contract, variant=name))  # kèm điều kiện của lần chạy
        path = f"models/{name}.pt"  # Đường dẫn trong gói
        (bundle / path).symlink_to((directory / "best.pt").resolve())  # Tạo liên kết tới checkpoint tốt nhất
        spec = dict(kind="neural", path=path)  # Thông tin mô hình
        register(name, "neural", path,  # Ghi nhận mô hình
                 lambda split, specification=spec: predict_spec(  # hàm tính điểm
                     specification, bundle, parts[split], arrays[split],  # trên từng tập
                     torch.device("cuda:0"), settings["batch_size"]))  # chạy bằng GPU
    eligible = {"tfidf_full", "stacking_oof", "concat", "gated",  # Các mô hình được phép chọn làm chính
                "cross_attention_stats", "cross_attention"}  # hai bản chú ý chéo
    ranking = sorted(validation, key=lambda r: (-r["tpr_at_fpr_1"], -r["ap"], r["model"]))  # Xếp hạng theo kết quả kiểm định
    winner = next(row["model"] for row in ranking if row["model"] in eligible)  # Chọn mô hình đứng đầu được phép chọn
    for row in ranking:  # Duyệt bảng xếp hạng
        row["eligible"] = row["model"] in eligible  # đánh dấu được phép chọn
        row["selected"] = row["model"] == winner  # đánh dấu đã chọn
    reports = bundle / "reports"  # Thư mục báo cáo
    pd.DataFrame(ranking).to_csv(reports / "validation_metrics.csv", index=False)  # Ghi bảng xếp hạng
    atomic_json(reports / "validation_selection.json", dict(winner=winner, ranking=ranking))  # Ghi mô hình được chọn
    vn_validation = np.array([r["source"] == "phishvn" for r in dev])  # Các dòng thuộc nguồn tiếng Việt
    vn_labels = labels(dev)[vn_validation]  # Nhãn của các dòng đó
    vn_ranking = []  # Bảng xếp hạng riêng cho tiếng Việt
    for name in ("tfidf_full", "tfidf_full_vn_3x", "tfidf_full_vn_6x",  # Duyệt các mô hình cần so
                 "cross_attention_stats", "stacking_oof"):  # hai mô hình còn lại
        logits = validation_scores[name][vn_validation]  # Điểm trên trang tiếng Việt
        vn_ranking.append(dict(model=name, positives=int(vn_labels.sum()),  # Tên mô hình và số trang lừa đảo
                               tpr_at_fpr_1=operating_tpr(vn_labels, logits, cap),  # tỉ lệ bắt được khi giới hạn báo nhầm
                               ap=average_precision_score(vn_labels, logits)))  # average precision
    vn_ranking.sort(key=lambda row: (-row["tpr_at_fpr_1"], -row["ap"], row["model"]))  # Xếp hạng
    vn_pick = vn_ranking[0]["model"]  # Mô hình tốt nhất cho tiếng Việt
    pd.DataFrame(vn_ranking).to_csv(reports / "phishvn_validation.csv", index=False)  # Ghi bảng xếp hạng
    calibration_scores = {}  # Điểm trên tập hiệu chỉnh
    for name, raw in scores.items():  # Duyệt từng mô hình
        calibration_scores[name] = raw("calibration")  # chấm tập hiệu chỉnh
        locked[name] = lock_threshold(calibration_scores[name], parts["calibration"], cap)  # khóa hiệu chỉnh và ngưỡng
    cal_vn = np.array([r["source"] == "phishvn" for r in parts["calibration"]])  # Các dòng tiếng Việt trong tập hiệu chỉnh
    local_locks = {}  # Ngưỡng riêng cho tiếng Việt
    for name in dict.fromkeys(("cross_attention_stats", vn_pick)):  # Duyệt hai mô hình
        cal_scores = apply_calibration(calibration_scores[name][cal_vn], locked[name]["calibrator"])  # tính xác suất
        local_locks[name] = dict(locked[name], threshold=fpr_threshold(  # chọn ngưỡng riêng
            labels(parts["calibration"])[cal_vn], cal_scores, cap))  # theo giới hạn báo nhầm
    atomic_json(reports / "thresholds_before_test.json",  # Ghi các ngưỡng trước khi mở tập kiểm thử
                dict(pooled=locked, phishvn_priority=local_locks, phishvn_pick=vn_pick,  # ngưỡng chung và ngưỡng tiếng Việt
                     local_benign=int((labels(parts["calibration"])[cal_vn] == 0).sum())))  # số trang hợp pháp tiếng Việt
    threshold_counts(parts["calibration"], cap).to_csv(reports / "threshold_counts.csv", index=False)  # Ghi số mẫu dùng để chọn ngưỡng
    probabilities = {}  # Xác suất của từng mô hình
    vn_results = []  # Kết quả riêng cho tiếng Việt
    for name, raw in scores.items():  # Duyệt từng mô hình
        logits = raw("test")  # chấm tập kiểm thử
        results.extend(evaluate(name, parts["test"], logits, locked[name], cap))  # tính các chỉ số
        probabilities[name] = apply_calibration(logits, locked[name]["calibrator"])  # lưu xác suất
        if name in local_locks:  # có ngưỡng riêng cho tiếng Việt
            vn_results.extend(dict(row, policy=policy) for policy, lock in (  # đánh giá theo hai cách đặt ngưỡng
                ("pooled", locked[name]), ("phishvn_priority", local_locks[name]))  # ngưỡng chung và ngưỡng tiếng Việt
                for row in evaluate(name, parts["test"], logits, lock, cap))  # cho từng nguồn
    pd.DataFrame(vn_results).to_csv(reports / "phishvn_policies.csv", index=False)  # Ghi kết quả
    agreement = []  # Mức đồng ý giữa hai mô hình
    for label in (0, 1):  # Duyệt hai nhãn
        for source in (*SOURCES, "pooled"):  # duyệt từng nguồn
            mask = np.array([r["y"] == label and (source == "pooled" or r["source"] == source)  # chọn các dòng phù hợp
                             for r in parts["test"]])  # trong tập kiểm thử
            a, b = (probabilities[name][mask] >= locked[name]["threshold"]  # mỗi mô hình có cảnh báo không
                    for name in ("tfidf_full", "cross_attention_stats"))  # TF-IDF và chú ý chéo
            agreement.append(dict(source=source, label=label, both=int((a & b).sum()),  # đếm số lần cả hai cùng cảnh báo
                                  tfidf_only=int((a & ~b).sum()), cross_only=int((~a & b).sum()),  # chỉ một trong hai cảnh báo
                                  neither=int((~a & ~b).sum())))  # không mô hình nào cảnh báo
    pd.DataFrame(agreement).to_csv(reports / "paired_alerts.csv", index=False)  # Ghi kết quả
    write_diagnostics(parts["test"], probabilities, locked, winner, sorted(eligible),  # Ghi các báo cáo chi tiết
                      reports, cap, settings["bootstrap_repeats"], seed)  # số lần lấy mẫu lại và hạt giống
    comparator = next(row["model"] for row in ranking  # Mô hình để so sánh khi bỏ từng nguồn
                      if row["model"] in eligible - {"stacking_oof"})  # không tính mô hình xếp chồng
    run_loso(parts, settings, reports, comparator, arrays, snapshot, output, contract)  # Thử bỏ từng nguồn dữ liệu
    keep = {winner, "tfidf_url", "cross_attention", "cross_attention_stats", "tfidf_full", vn_pick}  # Các mô hình cần giữ lại
    for name, spec in specs.items():  # Duyệt từng mô hình
        file = bundle / spec["path"]  # Đường dẫn file
        if name not in keep:  # Không cần giữ
            file.unlink()  # xóa file
        elif file.is_symlink():  # Là liên kết
            checkpoint = file.resolve(strict=True)  # tìm file thật
            file.unlink()  # xóa liên kết
            shutil.copyfile(checkpoint, file)  # chép file thật vào gói
    return winner, {name: specs[name] for name in sorted(keep)}, locked, results, vn_pick, benchmark_pages  # Trả về toàn bộ kết quả


def run_loso(parts, settings, reports, comparator, arrays, snapshot, output, contract):  # LOSO: bỏ một nguồn khi học, rồi kiểm thử trên nguồn đó
    import torch  # torch: thư viện học sâu
    from inference import predict_spec  # Hàm dự đoán
    from train_engine import fit_one  # Hàm huấn luyện

    records = []  # Danh sách kết quả
    cap, seed = settings["target_fpr"], settings["selection_seed"]  # Giới hạn báo nhầm và hạt giống
    for held in SOURCES:  # Duyệt từng nguồn bị bỏ ra
        indexes = {  # Vị trí các dòng cần dùng
            split: np.flatnonzero([row["source"] == held if split == "test"  # kiểm thử: chỉ nguồn bị bỏ ra
                                  else row["source"] != held for row in rows])  # các tập khác: những nguồn còn lại
            for split, rows in parts.items()  # cho từng tập
        }
        subset = {split: [parts[split][i] for i in ids] for split, ids in indexes.items()}  # Lấy các dòng đó
        training, dev = subset["train"], subset["validation"]  # Tập huấn luyện và kiểm định
        calibration, test = subset["calibration"], subset["test"]  # Tập hiệu chỉnh và kiểm thử
        stacking = Stacking().fit(training, seed)  # Huấn luyện mô hình xếp chồng
        preprocess = fit_preprocess(training)  # Học lại cách chuẩn hóa
        if comparator == "tfidf_full":  # Mô hình so sánh là TF-IDF
            model = Classical(comparator, preprocess, settings).fit(training, dev)  # huấn luyện
            baseline_cal, baseline_test = model.logits(calibration), model.logits(test)  # chấm tập hiệu chỉnh và kiểm thử
        else:  # Mô hình so sánh là mạng nơ-ron
            fold_arrays = {}  # Mảng số cho lần này
            for split, ids in indexes.items():  # Duyệt từng tập
                fold_arrays[split] = {key: values[ids] for key, values in arrays[split].items()  # lấy các dòng cần dùng
                                      if key != "dom"}  # trừ đặc trưng DOM
                fold_arrays[split]["dom"] = (  # Đặc trưng DOM được chuẩn hóa lại
                    numeric_matrix(subset[split], preprocess)[:, preprocess["dom_indices"]])  # theo dữ liệu huấn luyện lần này
            directory = output / "checkpoints" / "loso" / held / comparator  # Thư mục lưu checkpoint
            fit_one(settings, comparator, seed, fold_arrays["train"], fold_arrays["validation"],  # Huấn luyện
                    snapshot, directory, dict(contract, held_source=held, variant=comparator))  # kèm điều kiện của lần chạy
            spec = dict(kind="neural", path="best.pt")  # Thông tin mô hình
            device = torch.device("cuda:0")  # Dùng GPU
            baseline_cal, baseline_test = [  # Chấm hai tập
                predict_spec(spec, directory, subset[split], fold_arrays[split],  # chạy dự đoán
                             device, settings["batch_size"])  # theo kích thước lô
                for split in ("calibration", "test")  # hiệu chỉnh và kiểm thử
            ]
        for name, cal_raw, test_raw in (  # Duyệt hai mô hình
            (comparator, baseline_cal, baseline_test),  # mô hình so sánh
            ("stacking_oof", stacking.logits(calibration), stacking.logits(test)),  # mô hình xếp chồng
        ):
            locked = lock_threshold(cal_raw, calibration, cap)  # Khóa hiệu chỉnh và ngưỡng
            records.append(next(evaluate(name, test, test_raw, locked, cap)))  # Lưu kết quả đánh giá
    atomic_json(reports / "loso_protocol.json", dict(  # Ghi cách thực hiện
        comparator=comparator, comparator_selection="pooled validation; exploratory LOSO",  # mô hình so sánh và cách chọn
        held_sources=list(SOURCES), seed=seed))  # các nguồn và hạt giống
    pd.DataFrame(records).to_csv(reports / "loso_metrics.csv", index=False)  # Ghi kết quả
