"""Offline page inference. Never fetches or executes supplied URLs/HTML."""  # Mô tả file: phân tích trang không cần mạng; không mở URL, không chạy HTML

from pathlib import Path  # Path: xử lý đường dẫn file/thư mục
import json  # json: đọc/ghi dữ liệu JSON
import time  # time: đo thời gian
import joblib  # joblib: nạp mô hình scikit-learn
import numpy as np  # numpy: tính toán trên mảng số
import torch  # torch: thư viện học sâu
from common import (  # Các hàm tiện ích
    sha,  # tính mã băm
    numeric_values,  # lấy đặc trưng số
    view_text,  # lấy chữ của trang
    apply_calibration,  # hiệu chỉnh xác suất
    sigmoid,  # đổi điểm thô sang xác suất
    availability,  # phần dữ liệu nào có
)
from dom_graph import build_graph, GRAPH_KEYS  # Tạo đồ thị DOM
from inference import arrays_from_rows  # Đổi dữ liệu thành mảng số
from models import transformers_api, load_detector, forward_batch  # Nạp và chạy mạng nơ-ron



class PhishingRuntime:  # Bộ chạy mô hình phát hiện lừa đảo
    def __init__(self, directory, device=None, classifier=None):  # Nhận thư mục gói mô hình, thiết bị và mô hình muốn dùng
        self.root = Path(directory).resolve()  # Đường dẫn đầy đủ của gói
        manifest = json.loads((self.root / "manifest.json").read_text())  # Đọc danh sách file và mã băm
        for name, expected in manifest["files"].items():  # Duyệt từng file
            path = (self.root / name).resolve()  # Đường dẫn file
            if not path.is_relative_to(self.root) or sha(path) != expected:  # Nằm ngoài gói hoặc sai mã băm
                raise ValueError("Bundle integrity mismatch: " + name)  # báo lỗi
        self.metadata = json.loads((self.root / "runtime.json").read_text())  # Đọc thông tin chạy
        if classifier is not None:  # Có chọn mô hình cụ thể
            options = self.metadata.get("classifier_options", {})  # các mô hình được phép chọn
            if classifier not in options:  # Không có trong danh sách
                raise ValueError(f"Unknown classifier profile: {classifier}")  # báo lỗi
            self.metadata["winner"] = options[classifier]  # Dùng mô hình đó làm mô hình chính
            self.metadata["winner_calibration"] = self.metadata["models"][classifier]  # kèm hiệu chỉnh của nó
            self.metadata["winner_name"] = classifier  # kèm tên của nó
        self.settings = self.metadata["settings"]  # Cấu hình mô hình
        self.preprocess = json.loads((self.root / "preprocess.json").read_text())  # Đọc thông tin chuẩn hóa
        self.device = torch.device(  # Chọn thiết bị
            device or ("cuda:0" if torch.cuda.is_available() else "cpu")  # có GPU thì dùng GPU, không thì CPU
        )
        self.loaded = {}  # Các mô hình đã nạp
        self.tokenizer = None  # Bộ tách từ, nạp khi cần
        import importlib.util  # Công cụ nạp module từ file

        spec = importlib.util.spec_from_file_location(  # Khai báo module đọc trang
            "exported_dataset_parser", self.root / "dataset_extract.py"  # lấy đúng file trong gói
        )
        self.parser = importlib.util.module_from_spec(spec)  # Tạo module
        spec.loader.exec_module(self.parser)  # Chạy module để dùng được các hàm

    def _tokenizer(self):  # Lấy bộ tách từ
        if self.tokenizer is None:  # Chưa nạp
            _, _, AutoTokenizer = transformers_api()  # lấy lớp AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(  # nạp bộ tách từ
                str(self.root / "tokenizer"), local_files_only=True  # từ thư mục trong gói, không tải mạng
            )
            self.tokenizer.model_max_length = 10**9  # Bỏ giới hạn độ dài, dự án tự cắt
        return self.tokenizer  # Trả về bộ tách từ

    def _load(self, spec):  # Nạp mô hình, mỗi mô hình chỉ nạp một lần
        key = spec["path"]  # Đường dẫn làm khóa
        if key not in self.loaded:  # Chưa nạp
            if spec["kind"] == "classical":  # Mô hình truyền thống
                self.loaded[key] = joblib.load(self.root / key)  # nạp bằng joblib
            else:  # Mạng nơ-ron
                self.loaded[key] = load_detector(self.root / key, self.device)[0]  # nạp bằng PyTorch
        return self.loaded[key]  # Trả về mô hình

    def _raw(self, records, spec, arrays=None):  # Tính điểm thô
        if spec["kind"] == "classical":  # Mô hình truyền thống
            return np.asarray(self._load(spec).logits(records), dtype=float)  # gọi trực tiếp
        if arrays is None:  # Chưa có mảng số
            arrays = arrays_from_rows(  # tạo từ dữ liệu trang
                records, self._tokenizer(), self.preprocess, self.settings  # kèm bộ tách từ và cấu hình
            )
        if spec["kind"] == "late":  # Kết hợp muộn nhiều mô hình
            p = np.stack(  # Xác suất của từng mô hình
                [
                    sigmoid(self._raw(records, part, arrays))  # chạy từng mô hình thành phần
                    for part in spec["components"]  # theo danh sách
                ],
                -1,  # ghép theo cột
            )
            mask = arrays["availability"]  # Phần nào có dữ liệu
            mean = (p * mask).sum(-1) / mask.sum(-1).clip(1)  # Trung bình các phần có dữ liệu
            mean = mean.clip(1e-7, 1 - 1e-7)  # Chặn để không chia cho 0
            return np.log(mean / (1 - mean))  # Đổi về điểm thô
        model = self._load(spec)  # Nạp mạng nơ-ron
        model.eval()  # Chuyển sang chế độ dự đoán
        batch = {k: torch.as_tensor(v, device=self.device) for k, v in arrays.items()}  # Đưa dữ liệu vào thiết bị
        with torch.inference_mode():  # Không tính đạo hàm
            return forward_batch(model, batch)["logits"].float().cpu().numpy()  # Chạy và trả về điểm thô

    def predict_records(self, records, fallback=False):  # Dự đoán xác suất lừa đảo
        name = "fallback" if fallback else "winner"  # Chọn mô hình chính hay mô hình chỉ dùng URL
        spec = self.metadata[name]  # Thông tin mô hình
        logits = self._raw(records, spec)  # Điểm thô
        return apply_calibration(  # Đổi thành xác suất đã hiệu chỉnh
            logits, self.metadata[name + "_calibration"]["calibrator"]  # theo tham số của mô hình đó
        )

    def _record(self, url, html):  # Đổi URL và HTML thành dữ liệu cho mô hình
        self.parser.parse_url(url)  # Kiểm tra URL hợp lệ
        if html is None or not str(html).strip():  # Không có HTML
            return (  # trả về dữ liệu chỉ có URL
                dict(  # dữ liệu trang
                    url=str(url),  # URL
                    text="",  # không có chữ
                    priority_text="",  # không có chữ quan trọng
                    numeric={},  # không có đặc trưng DOM
                    url_numeric=self.parser.url_features(url),  # đặc trưng URL
                    dom_available=False,  # không có DOM
                ),
                True,  # dùng mô hình dự phòng
                "missing_html",  # lý do: thiếu HTML
            )
        try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
            record = self.parser.extract_expanded(  # Đọc trang
                url, str(html), self.metadata["data_config"]  # theo giới hạn trong cấu hình
            )
            record["_graph"] = build_graph(url, html, self.settings)  # Tạo đồ thị DOM
            return record, False, "html_available"  # Dùng được mô hình chính
        except ValueError as error:  # Gặp lỗi
            if "HTML" not in str(error):  # không phải lỗi về HTML
                raise  # báo lỗi tiếp
            return (  # Lỗi HTML thì chỉ dùng URL
                dict(  # dữ liệu trang
                    url=str(url),  # URL
                    text="",  # không có chữ
                    priority_text="",  # không có chữ quan trọng
                    numeric={},  # không có đặc trưng DOM
                    url_numeric=self.parser.url_features(url),  # đặc trưng URL
                    dom_available=False,  # không có DOM
                ),
                True,  # dùng mô hình dự phòng
                "html_unusable",  # lý do: HTML không dùng được
            )

    def analyze(self, url, html=None, include_embedding=False):  # Phân tích một trang
        record, fallback, status = self._record(url, html)  # Chuẩn bị dữ liệu
        name = "fallback" if fallback else "winner"  # Chọn mô hình
        p = float(self.predict_records([record], fallback)[0])  # Tính xác suất
        threshold = self.metadata[name + "_calibration"]["threshold"]  # Ngưỡng của mô hình đó
        answer = dict(  # Kết quả trả về
            phishing_probability=p,  # xác suất lừa đảo
            threshold=threshold,  # ngưỡng
            prediction="phishing" if p >= threshold else "benign",  # từ ngưỡng trở lên là lừa đảo
            route="url_fallback" if fallback else self.metadata["winner_name"],  # mô hình đã dùng
            html_status=status,  # trạng thái HTML
            modality_availability=availability([record])[0].tolist(),  # phần nào có dữ liệu
            dom_graph_truncated=bool(  # DOM có bị cắt bớt không
                record.get("_graph", {}).get("graph_truncated", False)  # lấy từ đồ thị
            ),
            probability_scope="calibrated to curated source cohort; not deployment phishing prevalence",  # ghi rõ phạm vi của xác suất
            dataset_id=self.metadata["dataset_id"],  # mã bộ dữ liệu huấn luyện
        )
        if include_embedding:  # Có yêu cầu vector đại diện
            spec = self.metadata["representation"]  # Mô hình tạo vector
            arrays = arrays_from_rows(  # Đổi dữ liệu thành mảng số
                [record], self._tokenizer(), self.preprocess, self.settings  # kèm bộ tách từ và cấu hình
            )
            model = self._load(spec)  # Nạp mô hình
            batch = {  # Đưa dữ liệu vào thiết bị
                k: torch.as_tensor(v, device=self.device) for k, v in arrays.items()  # từng mảng một
            }
            with torch.inference_mode():  # Không tính đạo hàm
                answer["embedding"] = (  # Lưu vector đại diện
                    forward_batch(model, batch)["embedding"]  # chạy mô hình
                    .float()  # đổi sang số thực 32 bit
                    .cpu()  # chuyển về CPU
                    .numpy()[0]  # đổi sang numpy
                    .tolist()  # đổi sang danh sách
                )
            answer["embedding_model"] = self.metadata["representation_name"]  # Tên mô hình tạo vector
            answer["embedding_sha256"] = self.metadata["embedding_sha256"]  # Mã băm của mô hình đó
            answer["embedding_scope"] = (  # Ghi rõ phạm vi của vector
                "separate learned phishing representation; may differ from selected classifier"  # có thể khác mô hình phân loại
            )
        return answer  # Trả về kết quả

    def explain(self, url, html, steps=16):  # Giải thích vì sao ra kết quả
        record, fallback, _ = self._record(url, html)  # Chuẩn bị dữ liệu
        spec = self.metadata["fallback" if fallback else "winner"]  # Chọn mô hình
        if spec["kind"] == "classical":  # Mô hình truyền thống
            return self._load(spec).contributions([record])  # trả về các đặc trưng ảnh hưởng nhiều nhất
        if spec["kind"] == "late":  # Kết hợp muộn
            original = float(self.predict_records([record])[0])  # Xác suất ban đầu
            without = dict(record, text="", priority_text="")  # Bỏ phần chữ
            return dict(  # So sánh khi có chữ và không có chữ
                method="conditional text-removal sensitivity",  # tên phương pháp
                original_probability=original,  # xác suất ban đầu
                without_text_probability=float(self.predict_records([without])[0]),  # xác suất khi bỏ chữ
                scope="Feature intervention, not proof of a malicious phrase",  # ghi rõ phạm vi
            )
        model = self._load(spec)  # Nạp mạng nơ-ron
        if model.text_encoder is None:  # Mô hình không đọc chữ
            return dict(  # trả về thông báo
                method="text attribution unavailable",  # không giải thích theo chữ được
                reason="Selected model has no text branch",  # lý do
            )
        if steps < 2 or steps > 128:  # Số bước không hợp lệ
            raise ValueError("Use 2–128 integration steps")  # báo lỗi
        tokenizer = self._tokenizer()  # Lấy bộ tách từ
        arrays = arrays_from_rows([record], tokenizer, self.preprocess, self.settings)  # Đổi dữ liệu thành mảng số
        batch = {k: torch.as_tensor(v, device=self.device) for k, v in arrays.items()}  # Đưa dữ liệu vào thiết bị
        model.eval()  # Chế độ dự đoán
        for parameter in model.parameters():  # Duyệt các tham số
            parameter.requires_grad_(False)  # không cần học
        layer = model.text_encoder.get_input_embeddings()  # Lớp đổi từ thành vector
        ids = batch["input_ids"].long()  # Mã từ
        actual = layer(ids).detach()  # Vector của các từ thật
        base_ids = torch.full_like(ids, tokenizer.pad_token_id)  # Dãy toàn ký hiệu đệm
        special = (  # Vị trí các ký hiệu đặc biệt
            torch.tensor(  # dạng tensor
                tokenizer.get_special_tokens_mask(  # hỏi bộ tách từ
                    ids[0].tolist(), already_has_special_tokens=True  # dãy đã có ký hiệu đặc biệt
                ),
                device=self.device,  # cùng thiết bị
            )
            .bool()  # đổi sang đúng/sai
            .unsqueeze(0)  # thêm chiều lô
        )
        base_ids = torch.where(special, ids, base_ids)  # Giữ ký hiệu đặc biệt, còn lại thay bằng đệm
        baseline = layer(base_ids).detach()  # Vector của mốc so sánh
        delta = actual - baseline  # Khoảng cách từ mốc tới chữ thật
        total = torch.zeros_like(actual)  # Tổng đạo hàm
        endpoints = []  # Điểm ở hai đầu
        for i in range(steps + 1):  # Đi từng bước từ mốc tới chữ thật
            value = (baseline + (i / steps) * delta).detach().requires_grad_(True)  # Vector ở bước này
            arguments = {  # Các đầu vào khác giữ nguyên
                k: batch[k]  # lấy theo tên
                for k in [  # danh sách tên
                    "url",  # URL
                    "input_ids",  # mã từ
                    "attention_mask",  # mặt nạ chữ
                    "dom",  # DOM dạng số
                    "availability",  # cờ có dữ liệu
                    *GRAPH_KEYS,  # các mảng đồ thị
                ]
            }
            with torch.enable_grad():  # Bật tính đạo hàm
                logit = model(**arguments, inputs_embeds=value)["logits"].sum()  # Điểm thô ở bước này
                gradient = torch.autograd.grad(logit, value)[0]  # Đạo hàm theo vector từ
            total += gradient * (0.5 if i in (0, steps) else 1.0)  # Cộng dồn, hai đầu tính một nửa
            if i in (0, steps):  # Là bước đầu hoặc cuối
                endpoints.append(float(logit.detach()))  # lưu điểm
        attribution = (delta * total / steps).sum(-1)[0].detach().cpu().numpy()  # Mức ảnh hưởng của từng từ
        tokens = tokenizer.convert_ids_to_tokens(ids[0].tolist())  # Đổi mã số về chữ
        active = batch["attention_mask"][0].cpu().numpy().astype(bool)  # Vị trí có chữ thật
        content = np.flatnonzero(active & ~special[0].cpu().numpy())  # Vị trí nội dung, bỏ ký hiệu đặc biệt
        deletion = dict(  # Kiểm tra bằng cách xóa từ
            scope="fixed-length PAD embedding intervention; model sensitivity, not ground-truth localization"  # ghi rõ phạm vi
        )
        if len(content):  # Có nội dung
            k = max(1, int(np.ceil(0.1 * len(content))))  # Số từ sẽ xóa: 10%
            top = content[np.argsort(attribution[content])[::-1][:k]]  # Các từ ảnh hưởng nhiều nhất
            rng = np.random.default_rng(2026)  # Bộ sinh số ngẫu nhiên cố định
            effects = []  # Mức giảm điểm
            with torch.inference_mode():  # Không tính đạo hàm
                for indices in [top] + [  # Xóa nhóm từ quan trọng
                    rng.choice(content, k, replace=False) for _ in range(5)  # rồi 5 nhóm từ ngẫu nhiên để so
                ]:
                    altered = actual.clone()  # Chép vector từ
                    altered[:, indices] = baseline[:, indices]  # Thay bằng mốc
                    value = float(  # Điểm sau khi xóa
                        model(**arguments, inputs_embeds=altered)["logits"][0]  # chạy lại mô hình
                    )
                    effects.append(endpoints[-1] - value)  # Lưu mức giảm
                kept = baseline.clone()  # Bắt đầu từ mốc
                kept[:, top] = actual[:, top]  # Chỉ giữ các từ quan trọng
                kept_logit = float(model(**arguments, inputs_embeds=kept)["logits"][0])  # Điểm khi chỉ còn các từ đó
            deletion.update(  # Lưu kết quả kiểm tra
                k=k,  # số từ đã xóa
                comprehensiveness_logit_drop=effects[0],  # mức giảm khi xóa từ quan trọng
                sufficiency_logit_drop=endpoints[-1] - kept_logit,  # mức giảm khi chỉ giữ từ quan trọng
                top_signed_ig_logit_drop=effects[0],  # mức giảm của nhóm ảnh hưởng nhất
                random_logit_drop_mean=float(np.mean(effects[1:])),  # mức giảm trung bình khi xóa ngẫu nhiên
                random_repeats=5,  # số lần xóa ngẫu nhiên
            )
        return dict(  # Trả về phần giải thích
            method="Integrated Gradients on raw phishing logit",  # tên phương pháp
            steps=steps,  # số bước
            deletion_diagnostic=deletion,  # kết quả kiểm tra xóa từ
            baseline="PAD embeddings at content positions; original special tokens and attention mask",  # mô tả mốc so sánh
            completeness_residual=float(  # sai số còn lại, càng gần 0 càng tốt
                sum(endpoints[-1:]) - sum(endpoints[:1]) - attribution.sum()  # chênh lệch hai đầu trừ tổng ảnh hưởng
            ),
            tokens=[  # danh sách từ
                dict(token=t, attribution=float(a))  # từ và mức ảnh hưởng
                for t, a, keep in zip(tokens, attribution, active)  # duyệt từng từ
                if keep  # chỉ lấy từ thật
            ],
            scope="Attribution to the selected neural text branch, not forensic evidence",  # ghi rõ phạm vi
        )
