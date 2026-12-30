"""Independent URL/Text/DOM models and feature fusion."""  # Mô tả file: các mô hình đọc URL, chữ, DOM và cách kết hợp chúng

import contextlib  # contextlib: tiện ích cho khối with
import numpy as np  # numpy: tính toán trên mảng số
import torch  # torch: thư viện học sâu
from torch import nn  # nn: các lớp mạng nơ-ron
from torch.utils.data import Dataset  # Dataset: lớp dữ liệu của PyTorch
from common import URL_VOCAB  # Bảng mã ký tự URL
from dom_graph import DOMGraphEncoder, GRAPH_KEYS  # Mạng đồ thị đọc DOM

MODES = {  # Mỗi biến thể dùng phần nào: 0 = URL, 1 = chữ, 2 = DOM
    "url": (0,),  # chỉ URL
    "text": (1,),  # chỉ chữ
    "dom": (2,),  # chỉ DOM dạng đồ thị
    "dom_stats": (2,),  # chỉ DOM dạng số thống kê
    "cross_attention_stats": (0, 1, 2),  # chú ý chéo, DOM dạng thống kê
    "url_text": (0, 1),  # URL và chữ
    "url_dom": (0, 2),  # URL và DOM
    "text_dom": (1, 2),  # chữ và DOM
    "concat": (0, 1, 2),  # ghép nối cả ba
    "gated": (0, 1, 2),  # cổng trọng số cả ba
    "cross_attention": (0, 1, 2),  # chú ý chéo cả ba
}


def transformers_api():  # Nạp thư viện transformers
    # This is a text-only application. Ignore unrelated optional audio/vision
    # packages present in Kaggle's shared site-packages (Transformers 4.57.1).
    import transformers.utils.import_utils as optional  # Phần kiểm tra thư viện tùy chọn

    optional._torchvision_available = False  # Báo không có torchvision
    optional._librosa_available = False  # Báo không có librosa
    from transformers import AutoConfig, AutoModel, AutoTokenizer  # Các lớp nạp cấu hình, mô hình và bộ tách từ

    return AutoConfig, AutoModel, AutoTokenizer  # Trả về ba lớp đó


class ArrayDataset(Dataset):  # Bọc các mảng thành bộ dữ liệu của PyTorch
    def __init__(self, arrays):  # Nhận các mảng
        self.arrays = arrays  # Lưu lại

    def __len__(self):  # Số mẫu
        return len(self.arrays["labels"])  # bằng số nhãn

    def __getitem__(self, index):  # Lấy một mẫu
        return {  # Trả về dạng dict
            k: torch.as_tensor(  # tên mảng -> tensor
                v[index].copy() if hasattr(v[index], "copy") else v[index]  # chép ra nếu chép được
            )
            for k, v in self.arrays.items()  # cho từng mảng
        }



class Detector(nn.Module):  # Mô hình phát hiện lừa đảo
    def __init__(self, settings, variant, dom_dim, text_config=None, pretrained=None):  # Nhận cấu hình, biến thể, số đặc trưng DOM, mô hình chữ
        super().__init__()  # Khởi tạo lớp cha
        self.settings, self.variant = settings, variant  # Lưu cấu hình và biến thể
        self.enabled = MODES[variant]  # Các phần được bật
        self.fusion_kind = (  # Cách kết hợp
            "cross_attention" if variant == "cross_attention_stats" else variant  # hai bản chú ý chéo dùng chung một cách
        )
        self.graph_dom = 2 in self.enabled and variant not in (  # Có dùng DOM dạng đồ thị không
            "dom_stats",  # hai biến thể dưới dùng số thống kê
            "cross_attention_stats",  # biến thể này cũng dùng số thống kê
        )
        h = settings["hidden_size"]  # h: số chiều ẩn
        self.text_encoder = None  # Chưa có mô hình chữ
        if 0 in self.enabled:  # Có dùng URL
            self.url_embedding = nn.Embedding(len(URL_VOCAB) + 2, 32, padding_idx=0)  # Đổi ký tự URL thành vector 32 chiều
            self.url_convs = nn.ModuleList(  # Các lớp tích chập
                [nn.Conv1d(32, 64, k, padding=k // 2) for k in (3, 5, 7)]  # nhìn cụm 3, 5 và 7 ký tự
            )
            self.url_projection = nn.Sequential(  # Chiếu về h chiều
                nn.Linear(192, h), nn.LayerNorm(h), nn.GELU()  # tuyến tính, chuẩn hóa, GELU
            )
        if 1 in self.enabled:  # Có dùng chữ
            AutoConfig, AutoModel, _ = transformers_api()  # Nạp các lớp của transformers
            if pretrained is not None:  # Có mô hình huấn luyện sẵn
                self.text_encoder = AutoModel.from_pretrained(  # nạp từ thư mục
                    str(pretrained),  # đường dẫn thư mục
                    local_files_only=True,  # chỉ dùng file trên máy
                    use_safetensors=True,  # dùng định dạng an toàn
                    attn_implementation="sdpa",  # cách tính chú ý nhanh
                )
            else:  # Không có
                raw = dict(text_config)  # lấy cấu hình đã lưu
                kind = raw.pop("model_type")  # loại mô hình
                self.text_encoder = AutoModel.from_config(  # dựng mô hình rỗng
                    AutoConfig.for_model(kind, **raw)  # theo cấu hình đó
                )
            self.text_projection = nn.Sequential(  # Chiếu vector chữ về h chiều
                nn.Linear(self.text_encoder.config.hidden_size, h),  # lớp tuyến tính
                nn.LayerNorm(h),  # chuẩn hóa
                nn.GELU(),  # hàm kích hoạt
            )
        if 2 in self.enabled:  # Có dùng DOM
            self.dom_encoder = nn.Sequential(  # Mạng nhỏ cho DOM dạng thống kê
                nn.Linear(dom_dim, 64),  # đưa về 64 chiều
                nn.GELU(),  # hàm kích hoạt
                nn.Dropout(0.1),  # tắt ngẫu nhiên 10% để chống học vẹt
                nn.Linear(64, h),  # đưa về h chiều
                nn.LayerNorm(h),  # chuẩn hóa
            )
        if self.graph_dom:  # DOM dạng đồ thị
            self.dom_encoder = DOMGraphEncoder(h, settings.get("graph_layers", 3))  # thì thay bằng mạng đồ thị
        if self.fusion_kind in ("gated", "cross_attention"):  # Cách kết hợp có dùng cổng
            self.gate = nn.Sequential(  # Cổng tính trọng số ba phần
                nn.Linear(3 * h + 3, h), nn.GELU(), nn.Linear(h, 3)  # đầu vào gồm ba vector và ba cờ có dữ liệu
            )
        if self.fusion_kind == "cross_attention":  # Cách kết hợp chú ý chéo
            self.attention = nn.MultiheadAttention(h, 4, dropout=0.1, batch_first=True)  # Lớp chú ý 4 đầu
            self.attention_norm = nn.LayerNorm(h)  # Lớp chuẩn hóa sau chú ý
            self.modality_identity = nn.Parameter(torch.zeros(1, 3, h))  # Vector riêng để phân biệt ba phần
            nn.init.normal_(self.modality_identity, std=0.02)  # khởi tạo giá trị nhỏ ngẫu nhiên
        width = (  # Số chiều đầu vào của lớp kết hợp
            (3 * h + 3) if variant in ("concat", "url", "text", "dom", "dom_stats", "url_text", "url_dom", "text_dom", "gated") else h  # chú ý chéo cho ra h chiều, còn lại là 3h + 3
        )
        self.fusion = nn.Sequential(  # Lớp kết hợp
            nn.Linear(width, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.2)  # tuyến tính, chuẩn hóa, GELU, dropout 20%
        )
        self.classifier = nn.Linear(h, 1)  # Lớp cuối cho ra một điểm

    def forward(  # Tính khi chạy
        self,  # chính đối tượng mô hình
        url,  # URL dạng mã số
        input_ids,  # mã từ
        attention_mask,  # vị trí có chữ thật
        dom,  # đặc trưng DOM dạng số
        availability,  # phần nào có dữ liệu
        inputs_embeds=None,  # vector từ cho sẵn, dùng khi giải thích
        graph_tags=None,  # mã thẻ của đồ thị
        graph_nodes=None,  # đặc trưng nút
        graph_parent=None,  # vị trí cha
        graph_mask=None,  # mặt nạ nút
    ):
        h = self.settings["hidden_size"]  # Số chiều ẩn
        parts = [torch.zeros((url.shape[0], h), device=url.device) for _ in range(3)]  # Ba phần, ban đầu bằng 0
        available = availability.clone().float()  # Chép cờ có dữ liệu
        for i in set(range(3)) - set(self.enabled):  # Các phần không bật
            available[:, i] = 0  # đánh dấu là không có
        if self.training and len(self.enabled) > 1:  # Lúc huấn luyện với nhiều phần
            available[:, 1:] *= (  # tắt ngẫu nhiên chữ hoặc DOM
                torch.rand_like(available[:, 1:]) >= self.settings["modality_dropout"]  # theo tỉ lệ trong cấu hình
            ).float()  # để mô hình quen với việc thiếu dữ liệu
        if 0 in self.enabled:  # Có dùng URL
            x = self.url_embedding(url.long()).transpose(1, 2)  # Đổi ký tự thành vector
            mask = (url != 0).unsqueeze(1)  # Vị trí có ký tự thật
            pooled = [  # Lấy giá trị nổi bật nhất
                torch.relu(layer(x)).masked_fill(~mask, -1e4).amax(-1)  # của từng lớp tích chập
                for layer in self.url_convs  # cả ba kích thước
            ]
            parts[0] = self.url_projection(torch.cat(pooled, -1))  # Vector của URL
        if 1 in self.enabled:  # Có dùng chữ
            frozen = (  # Mô hình chữ có bị đóng băng không
                not any(p.requires_grad for p in self.text_encoder.parameters())  # không tham số nào cần học
                and inputs_embeds is None  # và không cần đạo hàm để giải thích
            )
            with torch.no_grad() if frozen else contextlib.nullcontext():  # Đóng băng thì không tính đạo hàm
                arguments = dict(attention_mask=attention_mask.long())  # Tham số cho mô hình chữ
                (
                    arguments.update(inputs_embeds=inputs_embeds)  # chọn loại đầu vào
                    if inputs_embeds is not None  # có vector từ cho sẵn
                    else arguments.update(input_ids=input_ids.long())  # còn không thì dùng mã từ
                )
                x = self.text_encoder(**arguments).last_hidden_state  # Chạy mô hình chữ
            mask = attention_mask.unsqueeze(-1).to(x.dtype)  # Mặt nạ cùng kiểu dữ liệu
            parts[1] = self.text_projection(  # Vector của chữ
                (x * mask).sum(1) / mask.sum(1).clamp_min(1)  # trung bình các từ thật
            )
        if 2 in self.enabled:  # Có dùng DOM
            if self.graph_dom:  # DOM dạng đồ thị
                if graph_tags is None:  # Thiếu dữ liệu đồ thị
                    raise ValueError("DOM GNN graph tensors missing")  # báo lỗi
                parts[2] = self.dom_encoder(  # Vector của DOM
                    graph_tags, graph_nodes, graph_parent, graph_mask  # từ mạng đồ thị
                )
                available[:, 2] *= graph_mask.any(-1).float()  # Đồ thị rỗng thì coi là không có DOM
            else:  # DOM dạng thống kê
                parts[2] = self.dom_encoder(dom.float())  # chạy mạng nhỏ
        z = torch.stack(parts, 1) * available.unsqueeze(-1)  # Ghép ba phần, phần thiếu bằng 0
        if self.fusion_kind in ("gated", "cross_attention"):  # Cách kết hợp có dùng cổng
            scores = self.gate(torch.cat([z.flatten(1), available], -1))  # Điểm của từng phần
            weights = (  # Đổi thành trọng số
                torch.softmax(scores.masked_fill(available == 0, -1e4), -1) * available  # phần thiếu có trọng số 0
            )
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-6)  # Chia lại để tổng bằng 1
            if self.fusion_kind == "cross_attention":  # Chú ý chéo
                tokens = z + self.modality_identity  # Thêm vector phân biệt từng phần
                interactions = []  # Kết quả chú ý
                for i in range(3):  # Duyệt từng phần
                    others = [j for j in range(3) if j != i]  # Hai phần còn lại
                    memory = tokens[:, others].clone()  # Dữ liệu của hai phần đó
                    present = available[:, others].clone()  # Có dữ liệu hay không
                    # Q is one modality, K/V are the other modalities.
                    # With no observed peer, use that modality's own token.
                    no_peer = present.sum(-1) == 0  # Không có phần nào khác
                    memory[no_peer, 0] = tokens[no_peer, i]  # dùng chính phần này
                    present[no_peer, 0] = 1  # đánh dấu là có
                    value, _ = self.attention(  # Tính chú ý
                        tokens[:, i : i + 1],  # câu hỏi: phần đang xét
                        memory,  # khóa: các phần khác
                        memory,  # giá trị: các phần khác
                        key_padding_mask=present == 0,  # bỏ qua phần không có
                        need_weights=False,  # không cần trả về trọng số
                    )
                    interactions.append(value)  # Lưu kết quả
                attended = torch.cat(interactions, dim=1)  # Ghép kết quả ba phần
                feature = (  # Đặc trưng cuối
                    self.attention_norm(tokens + attended) * weights.unsqueeze(-1)  # cộng, chuẩn hóa rồi nhân trọng số
                ).sum(1)  # cộng ba phần lại
            else:  # Chỉ dùng cổng
                feature = torch.cat(  # Đặc trưng cuối
                    [(z * weights.unsqueeze(-1)).flatten(1), available], -1  # ba phần đã nhân trọng số, kèm cờ có dữ liệu
                )
        elif self.variant in ("concat", "url", "text", "dom", "dom_stats", "url_text", "url_dom", "text_dom"):  # Các biến thể ghép nối đơn giản
            feature = torch.cat([z.flatten(1), available], -1)  # ghép ba phần và cờ có dữ liệu
        else:  # Trường hợp còn lại
            feature = z[:, self.enabled[0]]  # lấy phần duy nhất được bật
        embedding = self.fusion(feature)  # Vector đại diện của trang
        return dict(logits=self.classifier(embedding).squeeze(-1), embedding=embedding)  # Trả về điểm thô và vector đại diện


def forward_batch(model, batch):  # Chạy mô hình trên một lô
    return model(  # Gọi mô hình
        **{  # truyền các đầu vào theo tên
            k: batch[k]  # chọn các đầu vào cần thiết
            for k in (  # theo tên
                "url",  # URL
                "input_ids",  # mã từ
                "attention_mask",  # mặt nạ chữ
                "dom",  # DOM dạng số
                "availability",  # cờ có dữ liệu
                *GRAPH_KEYS,  # các mảng đồ thị
            )
            if k in batch  # chỉ lấy phần có trong lô
        }
    )



def load_detector(path, device="cpu"):  # Nạp mô hình đã lưu
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)  # Đọc file, chỉ cho phép dữ liệu trọng số để an toàn
    model = Detector(  # Dựng mô hình
        checkpoint["settings"],  # cấu hình
        checkpoint["variant"],  # biến thể
        checkpoint["dom_dim"],  # số đặc trưng DOM
        checkpoint.get("text_config"),  # cấu hình mô hình chữ
    )
    model.load_state_dict(checkpoint["state"])  # Nạp trọng số
    return model.to(device).eval(), checkpoint  # Chuyển sang thiết bị và chế độ dự đoán
