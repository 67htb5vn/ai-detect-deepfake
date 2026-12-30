"""Bounded static DOM trees and directional mean-message-passing GNN.

Inspired by GraphSAGE mean aggregation (Hamilton et al., NeurIPS 2017).
No page execution, fetched resources, learned node IDs or PyG dependency.
"""

from collections import deque  # deque: hàng đợi hai đầu
from urllib.parse import urlsplit, urljoin  # Hàm tách và ghép URL
import json  # json: đọc/ghi dữ liệu JSON
import math  # math: các hàm toán học
import numpy as np  # numpy: tính toán trên mảng số
from bs4 import BeautifulSoup, Tag  # BeautifulSoup: đọc HTML; Tag: một thẻ HTML
import torch  # torch: thư viện học sâu
from torch import nn  # nn: các lớp mạng nơ-ron

TAGS = (  # Danh sách thẻ HTML mô hình biết
    "[document] html head body title meta link style script noscript main section article "  # thẻ khung trang
    "header footer nav aside div span p a ul ol li table thead tbody tr td th form "  # thẻ bố cục, danh sách, bảng
    "input button label select option textarea iframe img svg canvas video audio "  # thẻ nhập liệu, ảnh, video
    "source h1 h2 h3 h4 br hr strong b em i small fieldset legend"  # thẻ tiêu đề và định dạng chữ
).split()  # tách thành danh sách
TAG_ID = {tag: i + 2 for i, tag in enumerate(TAGS)}  # Tên thẻ -> mã số; 0 để đệm, 1 là thẻ lạ
NODE_FEATURES = [  # Các đặc trưng của mỗi nút
    "depth",  # độ sâu trong cây
    "child_count",  # số thẻ con
    "direct_text_chars",  # số ký tự nằm trực tiếp trong thẻ
    "attribute_count",  # số thuộc tính
    "has_href",  # có href
    "has_src",  # có src
    "has_action",  # có action
    "has_name",  # có name
    "has_id",  # có id
    "has_class",  # có class
    "password",  # là ô mật khẩu
    "hidden",  # bị ẩn
    "external_href",  # href ra ngoài
    "external_src",  # src ra ngoài
    "external_action",  # action gửi ra ngoài
    "is_form_control",  # là ô nhập hoặc nút
]
GRAPH_KEYS = ("graph_tags", "graph_nodes", "graph_parent", "graph_mask")  # Tên các mảng của đồ thị


def build_graph(url, html, settings):  # Đổi HTML thành đồ thị
    limit = settings.get("graph_max_nodes", 256)  # Số nút tối đa, mặc định 256
    if limit < 2:  # Ít hơn 2 nút
        raise ValueError("graph_max_nodes must be at least 2")  # báo lỗi
    tags = np.zeros(limit, dtype="int16")  # Mã thẻ của từng nút
    nodes = np.zeros((limit, len(NODE_FEATURES)), dtype="float16")  # Đặc trưng của từng nút
    parent = np.zeros(limit, dtype="int16")  # Vị trí nút cha
    mask = np.zeros(limit, dtype="uint8")  # Mặt nạ: 1 là nút thật
    soup = BeautifulSoup(str(html or "")[:1000000], "lxml")  # Đọc tối đa 1 triệu ký tự HTML
    # BFS retains an ancestor-closed subtree; limits are fixed before holdout.
    queue = deque([(soup, 0, 0)]) if str(html or "").strip() else deque()  # Hàng đợi: nút, vị trí cha, độ sâu
    host = (urlsplit(str(url)).hostname or "").lower()  # Tên máy chủ của trang

    def external(value):  # Địa chỉ có ra tên miền khác không
        if not value:  # Không có địa chỉ
            return 0.0  # trả về 0
        try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
            parsed = urlsplit(urljoin(str(url), str(value)))  # Ghép và tách URL
            return float(  # Trả về 1.0 nếu ra ngoài
                parsed.scheme in ("http", "https")  # đúng http/https
                and (parsed.hostname or "").lower() != host  # và khác tên máy chủ
            )
        except ValueError:  # URL lỗi
            return 0.0  # trả về 0

    n = 0  # Số nút đã thêm
    while queue and n < limit:  # Còn nút và chưa đủ giới hạn
        node, par, depth = queue.popleft()  # Lấy nút đầu hàng đợi
        tags[n] = TAG_ID.get(node.name, 1)  # Lưu mã thẻ, thẻ lạ là 1
        parent[n] = par  # Lưu vị trí cha
        mask[n] = 1  # Đánh dấu nút thật
        children = [x for x in node.children if isinstance(x, Tag)]  # Các thẻ con
        attrs = node.attrs  # Các thuộc tính
        kind = str(attrs.get("type", "")).lower()  # Loại của ô nhập
        direct_text = sum(len(str(x)) for x in node.children if not isinstance(x, Tag))  # Số ký tự nằm trực tiếp trong thẻ
        nodes[n] = [  # Lưu đặc trưng, đưa về khoảng nhỏ
            min(depth, 64) / 64,  # độ sâu
            math.log1p(len(children)) / 10,  # số thẻ con
            math.log1p(direct_text) / 14,  # số ký tự
            math.log1p(len(attrs)) / 6,  # số thuộc tính
            *[  # thêm lần lượt các giá trị sau
                float(k in attrs)  # có từng thuộc tính không
                for k in ("href", "src", "action", "name", "id", "class")  # sáu thuộc tính cần xem
            ],
            float(kind == "password"),  # là ô mật khẩu
            float(kind == "hidden" or "hidden" in attrs),  # bị ẩn
            *[external(attrs.get(k)) for k in ("href", "src", "action")],  # ba loại địa chỉ có ra ngoài không
            float(node.name in ("input", "button", "select", "textarea")),  # là ô nhập hoặc nút
        ]
        # At most limit queued nodes: bounded traversal state even on huge pages.
        capacity = limit - n - 1 - len(queue)  # Số chỗ còn lại trong hàng đợi
        queue.extend((child, n, depth + 1) for child in children[: max(0, capacity)])  # Thêm thẻ con vào hàng đợi
        n += 1  # Tăng số nút
    total_nodes = 1 + len(soup.find_all(True)) if str(html or "").strip() else 0  # Tổng số nút của trang
    return dict(  # Trả về đồ thị
        graph_tags=tags,  # mã thẻ
        graph_nodes=nodes,  # đặc trưng nút
        graph_parent=parent,  # vị trí cha
        graph_mask=mask,  # mặt nạ
        graph_total_nodes=total_nodes,  # tổng số nút
        graph_retained_nodes=n,  # số nút giữ lại
        graph_truncated=total_nodes > n,  # có bị cắt bớt không
    )


def attach_graphs(rows, lines, settings):  # Gắn đồ thị vào các dòng dữ liệu
    wanted = {r["row_id"]: r for r in rows}  # Bảng: mã dòng -> dòng dữ liệu
    seen = set()  # Các dòng đã gặp
    for line in lines:  # Duyệt file HTML gốc
        raw = json.loads(line)  # Đọc JSON
        key = raw["row_id"]  # Mã dòng
        if key in wanted:  # Là dòng cần dùng
            if key in seen:  # đã gặp rồi
                raise ValueError("Duplicate raw HTML row: " + key)  # báo lỗi trùng
            if raw["url"] != wanted[key]["url"]:  # URL không khớp
                raise ValueError("Raw HTML URL alignment mismatch")  # báo lỗi
            wanted[key]["_graph"] = build_graph(raw["url"], raw.get("html"), settings)  # Tạo đồ thị và gắn vào dòng
            seen.add(key)  # Đánh dấu đã gặp
    if seen != set(wanted):  # Còn dòng thiếu HTML
        raise ValueError(  # báo lỗi
            "Missing raw HTML for DOM graph: " + str(len(set(wanted) - seen))  # nêu số dòng thiếu
        )


def graph_arrays(rows, settings):  # Ghép đồ thị của nhiều trang thành mảng
    graphs = []  # Danh sách đồ thị
    for row in rows:  # Duyệt từng dòng
        if "_graph" in row:  # Đã có đồ thị
            graphs.append(row["_graph"])  # dùng luôn
        elif "html" in row or not row.get("dom_available", False):  # Có HTML hoặc trang không có DOM
            graphs.append(build_graph(row["url"], row.get("html"), settings))  # tạo đồ thị mới
        else:  # Còn lại
            raise ValueError(  # báo lỗi
                "DOM GNN requires aligned raw HTML; processed statistics are insufficient"  # vì cần HTML gốc để tạo đồ thị
            )
    return {key: np.stack([g[key] for g in graphs]) for key in GRAPH_KEYS}  # Ghép từng loại mảng


class DOMGraphEncoder(nn.Module):  # Mạng đồ thị đọc cây DOM
    def __init__(self, width, layers=3):  # width: số chiều; layers: số lớp
        super().__init__()  # Khởi tạo lớp cha
        self.tag = nn.Embedding(len(TAGS) + 2, 24, padding_idx=0)  # Đổi mã thẻ thành vector 24 chiều
        self.project = nn.Linear(24 + len(NODE_FEATURES), width)  # Chiếu mã thẻ và đặc trưng nút về width chiều
        self.layers = nn.ModuleList(nn.Linear(3 * width, width) for _ in range(layers))  # Các lớp truyền tin: nút, cha, con
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(layers))  # Các lớp chuẩn hóa
        self.output = nn.Sequential(  # Lớp đầu ra
            nn.Linear(3 * width, width), nn.LayerNorm(width), nn.GELU()  # từ 3 phần tóm tắt về width chiều
        )

    def forward(self, tags, nodes, parent, mask):  # Tính khi chạy
        # Explicit float32 reductions avoid fp16 scatter sums on high-degree nodes.
        m = mask.unsqueeze(-1).float()  # Mặt nạ dạng số thực
        x = (  # Vector ban đầu của mỗi nút
            torch.nn.functional.gelu(  # hàm kích hoạt GELU
                self.project(torch.cat([self.tag(tags.long()), nodes.float()], -1))  # ghép mã thẻ với đặc trưng rồi chiếu
            )
            * m  # xóa phần đệm
        )
        parents = parent.long().unsqueeze(-1).expand_as(x)  # Vị trí cha, mở rộng theo số chiều
        edge_mask = m.clone()  # Mặt nạ cho các cạnh cha-con
        edge_mask[:, 0] = 0  # synthetic root has no parent edge
        for layer, norm in zip(self.layers, self.norms):  # Duyệt từng lớp
            xf = x.float()  # Dùng số thực 32 bit để không tràn số
            up = xf.gather(1, parents) * edge_mask  # Thông tin từ nút cha
            children = torch.zeros_like(xf).scatter_add(1, parents, xf * edge_mask)  # Cộng thông tin từ các nút con
            counts = torch.zeros_like(m).scatter_add(  # Đếm số nút con
                1, parent.long().unsqueeze(-1), edge_mask  # của mỗi nút
            )
            children = children / counts.clamp_min(1)  # Lấy trung bình các nút con
            x = (  # Cập nhật vector của nút
                torch.nn.functional.gelu(  # hàm kích hoạt GELU
                    norm(layer(torch.cat([xf, up, children], -1)) + xf)  # trộn nút, cha, con và cộng lại giá trị cũ
                )
                * m  # xóa phần đệm
            )
        mean = (x * m).sum(1) / m.sum(1).clamp_min(1)  # Trung bình của tất cả nút
        maximum = x.masked_fill(m == 0, -1e4).amax(1)  # Giá trị lớn nhất của tất cả nút
        maximum = torch.where(m.sum(1) > 0, maximum, torch.zeros_like(maximum))  # Đồ thị rỗng thì là 0
        return self.output(torch.cat([x[:, 0], mean, maximum], -1)) * (m.sum(1) > 0)  # Ghép nút gốc, trung bình, lớn nhất; đồ thị rỗng cho ra 0
