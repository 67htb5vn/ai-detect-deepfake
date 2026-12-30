import hashlib  # Thư viện tính mã băm
import ipaddress  # Thư viện xử lý địa chỉ IP
import math  # math: các hàm toán học
import re  # re: biểu thức chính quy (tìm mẫu trong chuỗi)
from urllib.parse import urlsplit, urlunsplit, urljoin  # Hàm tách và ghép URL
from bs4 import BeautifulSoup  # BeautifulSoup: đọc HTML
import tldextract  # tldextract: tách tên miền gốc

PSL = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True)  # Bộ tách tên miền, dùng danh sách có sẵn, không tải từ mạng


def parse_url(value):  # Tách URL thành các phần
    value = str(value or "").strip()  # Bỏ khoảng trắng hai đầu
    if value.startswith("//"):  # URL bắt đầu bằng //
        value = "https:" + value  # thêm https:
    if not re.match("^[a-zA-Z][a-zA-Z0-9+.-]*://", value):  # Chưa có giao thức
        value = "https://" + value  # thêm https://
    parts = urlsplit(value)  # Tách URL
    if parts.scheme.lower() not in {"http", "https"} or not parts.hostname:  # Không phải http/https hoặc không có tên máy chủ
        raise ValueError("Expected HTTP(S) URL with hostname")  # báo lỗi
    _ = parts.port  # Đọc cổng để kiểm tra hợp lệ (sai sẽ báo lỗi)
    return parts  # Trả về các phần


def host_group(host):  # Lấy tên miền gốc từ tên máy chủ
    host = (host or "").lower().rstrip(".")  # Đổi chữ thường, bỏ dấu chấm cuối
    try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
        ipaddress.ip_address(host)  # Thử đọc như địa chỉ IP
        return host  # là IP thì giữ nguyên
    except ValueError:  # Không phải IP
        ext = PSL(host)  # tách tên miền
        return ".".join((x for x in [ext.domain, ext.suffix] if x)) or host  # ghép tên và đuôi, ví dụ example.com


def canonical_url(value):  # Chuẩn hóa URL để so trùng
    p = parse_url(value)  # Tách URL
    host = p.hostname.lower().rstrip(".")  # Tên máy chủ chữ thường
    if ":" in host:  # Là IPv6
        host = "[" + host + "]"  # đặt trong ngoặc vuông
    port = p.port  # Cổng
    if port and (p.scheme.lower(), port) not in {("http", 80), ("https", 443)}:  # Cổng khác mặc định
        host += ":" + str(port)  # thì giữ lại
    userinfo = p.netloc.rsplit("@", 1)[0] + "@" if "@" in p.netloc else ""  # Phần tài khoản trước dấu @ nếu có
    return urlunsplit((p.scheme.lower(), userinfo + host, p.path or "/", p.query, ""))  # Ghép lại, bỏ phần sau dấu #


def url_features(url):  # Tính đặc trưng từ chuỗi URL
    """Cheap lexical measurements; no DNS lookup or URL request."""  # Mô tả hàm: chỉ đo trên chữ, không tra DNS, không mở trang
    p = parse_url(url)  # Tách URL
    value = str(url)  # URL dạng chuỗi
    try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
        ipaddress.ip_address(p.hostname)  # Thử đọc như địa chỉ IP
        is_ip = 1  # đúng là IP
    except ValueError:  # Không phải IP
        is_ip = 0  # đánh dấu 0
    return {  # Trả về các đặc trưng
        "url_length": len(value),  # độ dài URL
        "host_length": len(p.hostname),  # độ dài tên máy chủ
        "path_length": len(p.path),  # độ dài đường dẫn
        "query_length": len(p.query),  # độ dài phần truy vấn
        "dots": value.count("."),  # số dấu chấm
        "hyphens": value.count("-"),  # số dấu gạch ngang
        "digit_ratio": sum(c.isdigit() for c in value) / max(1, len(value)),  # tỉ lệ chữ số
        "has_userinfo": int("@" in p.netloc),  # có dấu @ trước tên miền
        "host_is_ip": is_ip,  # dùng IP thay tên miền
        "is_https": int(p.scheme.lower() == "https"),  # có HTTPS
    }


def _extract(url, html, max_html_chars, max_text_chars, priority_cap=6000):  # Đọc trang và lấy toàn bộ đặc trưng
    """Parse once. Structural evidence is collected before stripping active tags."""  # Mô tả hàm: đọc HTML một lần, lấy cấu trúc trước khi bỏ các thẻ động
    p = parse_url(url)  # Tách URL
    html = str(html or "")  # HTML dạng chuỗi
    if not html.strip():  # HTML trống
        raise ValueError("HTML missing")  # báo lỗi
    if len(html) > max_html_chars:  # HTML dài quá giới hạn
        raise ValueError("HTML exceeds configured character limit")  # báo lỗi
    soup = BeautifulSoup(html, "lxml")  # Đọc HTML bằng bộ đọc lxml
    nodes = soup.find_all(True)  # Tất cả các thẻ
    forms, inputs, links = (  # Lấy form, ô nhập và liên kết
        soup.find_all("form"),  # các form
        soup.find_all("input"),  # các ô nhập
        soup.find_all("a", href=True),  # các liên kết
    )
    base = urlunsplit((p.scheme, p.netloc, p.path, p.query, ""))  # Địa chỉ gốc để ghép đường dẫn tương đối
    base_tag = soup.find("base", href=True)  # Trang có thẻ base không
    if base_tag:  # Có
        candidate = urljoin(base, base_tag.get("href", ""))  # ghép địa chỉ trong thẻ base
        if urlsplit(candidate).scheme in {"http", "https"}:  # Đúng http/https
            base = candidate  # dùng làm địa chỉ gốc
    domain = host_group(p.hostname)  # Tên miền gốc của trang
    host_cache = {}  # Bộ nhớ tạm: tên máy chủ -> tên miền gốc

    def external(target):  # Liên kết có trỏ sang tên miền khác không
        try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
            other = urlsplit(urljoin(base, str(target)))  # Ghép thành URL đầy đủ
            if other.scheme not in {"http", "https"} or not other.hostname:  # Không phải http/https
                return 0  # coi là không
            if other.hostname not in host_cache:  # Chưa tính tên miền này
                host_cache[other.hostname] = host_group(other.hostname)  # tính và ghi nhớ
            return int(host_cache[other.hostname] != domain)  # 1 nếu khác tên miền của trang
        except ValueError:  # URL lỗi
            return 0  # coi là không

    features = {  # Đặc trưng cấu trúc trang; log1p để thu hẹp số lớn
        "dom_nodes": math.log1p(len(nodes)),  # số thẻ
        "forms": math.log1p(len(forms)),  # số form
        "inputs": math.log1p(len(inputs)),  # số ô nhập
        "password_inputs": math.log1p(  # số ô mật khẩu
            sum(str(x.get("type", "")).lower() == "password" for x in inputs)  # đếm ô có type là password
        ),
        "iframes": math.log1p(len(soup.find_all("iframe"))),  # số khung iframe
        "scripts": math.log1p(len(soup.find_all("script"))),  # số script
        "links": math.log1p(len(links)),  # số liên kết
        "external_link_ratio": sum(external(x.get("href")) for x in links)  # tỉ lệ liên kết ra ngoài
        / max(1, len(links)),  # chia cho tổng số liên kết
        "external_form_ratio": sum(external(x.get("action", "")) for x in forms)  # tỉ lệ form gửi ra ngoài
        / max(1, len(forms)),  # chia cho tổng số form
    }
    sequence, resources = [], set()  # Dãy mô tả thẻ và tập tên tài nguyên
    for tag in nodes:  # Duyệt từng thẻ
        path = [str(tag.name)]  # Bắt đầu từ tên thẻ
        parent = tag.parent  # Thẻ cha
        for _ in range(3):  # Đi lên tối đa 3 cấp
            if parent is None or parent.name == "[document]":  # Hết thẻ cha
                break  # thì dừng
            path.append(str(parent.name))  # Thêm tên thẻ cha
            parent = parent.parent  # Đi lên tiếp
        token = "/".join(reversed(path))  # Ghép thành đường dẫn, ví dụ body/div/form/input
        if tag.name == "input":  # Là ô nhập
            token += ":type=" + str(tag.get("type", "text")).lower()  # thêm loại ô
        if tag.name == "form":  # Là form
            token += ":method=" + str(tag.get("method", "get")).lower()  # thêm cách gửi
        sequence.append(token)  # Lưu lại
        if tag.name in {"script", "link", "img"}:  # Là thẻ tải tài nguyên
            resource = tag.get("src") or (  # lấy địa chỉ trong src
                tag.get("href") if tag.name == "link" else None  # hoặc href nếu là thẻ link
            )
            if resource:  # Có địa chỉ
                try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
                    resource_path = urlsplit(  # Lấy phần đường dẫn
                        urljoin(base, str(resource))  # ghép thành URL đầy đủ
                    ).path.casefold()  # đổi chữ thường
                    name = resource_path.rsplit("/", 1)[-1]  # Tên file ở cuối đường dẫn
                    if name and len(name) <= 160:  # Tên hợp lệ
                        resources.add(name)  # thêm vào tập
                except ValueError:  # URL lỗi
                    pass  # bỏ qua
    dom_tokens = sorted(set(sequence))[:2048]  # Các mô tả thẻ không trùng, tối đa 2048
    resource_tokens = sorted(resources)[:128]  # Các tên tài nguyên, tối đa 128
    signature = "\n".join(sequence) + "\nRESOURCES\n" + "\n".join(resource_tokens)  # Chữ ký cấu trúc của trang
    dom_hash = hashlib.sha256(signature.encode()).hexdigest()  # Mã băm của chữ ký
    informative = (  # Trang có đủ cấu trúc để so sánh không
        len(nodes) >= 20 and len(dom_tokens) >= 8 and len(resource_tokens) >= 2  # ít nhất 20 thẻ, 8 mô tả và 2 tài nguyên
    )

    for tag in soup.find_all(["script", "style", "noscript", "template", "svg"]):  # Các thẻ không phải nội dung người dùng đọc
        tag.decompose()  # thì xóa
    for tag in soup.find_all(["input", "textarea"]):  # Các ô nhập
        tag.attrs.pop("value", None)  # xóa giá trị đã điền để bảo vệ dữ liệu riêng
        if tag.name == "textarea":  # Là ô nhiều dòng
            tag.clear()  # xóa nội dung bên trong
    text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True)).strip()  # Lấy chữ trên trang, gộp khoảng trắng
    text_hash = (  # Mã băm của chữ
        hashlib.sha256(text.casefold().encode()).hexdigest() if len(text) >= 80 else ""  # chỉ tính khi chữ dài từ 80 ký tự
    )
    short_hash = (  # Mã băm cho trang ít chữ
        hashlib.sha256((text.casefold() + "\n" + dom_hash).encode()).hexdigest()  # gồm chữ và cấu trúc
        if 0 < len(text) < 80  # khi chữ dưới 80 ký tự
        else ""  # còn lại để trống
    )
    features["text_length"], features["has_text"] = math.log1p(len(text)), int(  # Thêm độ dài chữ và có chữ hay không
        bool(text)  # 1 nếu có chữ
    )
    pieces = []  # Các đoạn chữ quan trọng
    for tag in soup.find_all(["title", "h1", "h2"]):  # Tiêu đề trang và tiêu đề lớn
        value = re.sub(r"\s+", " ", tag.get_text(" ", strip=True))  # Lấy chữ
        if value:  # Có chữ
            pieces.append(value[:500])  # lưu tối đa 500 ký tự
    for form in soup.find_all("form")[:10]:  # 10 form đầu tiên
        value = re.sub(r"\s+", " ", form.get_text(" ", strip=True))  # Lấy chữ trong form
        if value:  # Có chữ
            pieces.append(value[:1500])  # lưu tối đa 1500 ký tự
        for field in form.find_all(["input", "button"])[:40]:  # 40 ô nhập và nút đầu tiên
            for attribute in ["placeholder", "aria-label"]:  # Chữ gợi ý và nhãn hỗ trợ
                value = str(field.get(attribute) or "").strip()  # Lấy giá trị
                if value:  # Có giá trị
                    pieces.append(value[:200])  # lưu tối đa 200 ký tự
    for tag in soup.find_all(["label", "button"])[:40]:  # 40 nhãn và nút đầu tiên
        value = re.sub(r"\s+", " ", tag.get_text(" ", strip=True))  # Lấy chữ
        if value:  # Có chữ
            pieces.append(value[:300])  # lưu tối đa 300 ký tự
    return {  # Trả về toàn bộ dữ liệu của trang
        "url": str(url).strip(),  # URL
        "url_key": canonical_url(url),  # URL đã chuẩn hóa
        "domain_group": domain,  # tên miền gốc
        "html_hash": hashlib.sha256(html.encode()).hexdigest(),  # mã băm HTML
        "text_hash": text_hash,  # mã băm chữ
        "short_text_dom_hash": short_hash,  # mã băm chữ ngắn kèm DOM
        "text": text[:max_text_chars],  # chữ trên trang, đã cắt
        "text_chars": len(text),  # độ dài chữ ban đầu
        "text_truncated": len(text) > max_text_chars,  # chữ có bị cắt không
        "numeric": features,  # đặc trưng DOM
        "url_numeric": url_features(url),  # đặc trưng URL
        "priority_text": " ".join(dict.fromkeys(pieces))[:priority_cap],  # chữ quan trọng, bỏ trùng
        "dom_available": True,  # có DOM
        "dom_tokens": dom_tokens,  # mô tả các thẻ
        "resource_tokens": resource_tokens,  # tên tài nguyên
        "dom_hash": dom_hash,  # mã băm cấu trúc
        "dom_informative": informative,  # cấu trúc có đủ thông tin không
        "dom_tokens_truncated": len(set(sequence)) > 2048,  # mô tả thẻ có bị cắt không
    }


def extract_page(url, html, max_html_chars=1000000, max_text_chars=6000):  # Đọc một trang với giới hạn mặc định
    """Convenience entry point using the same parser as dataset construction."""  # Mô tả hàm: dùng cùng bộ đọc như lúc tạo dữ liệu huấn luyện
    return _extract(url, html, max_html_chars, max_text_chars)  # Gọi hàm chính


def extract_expanded(url, html, config):  # Đọc một trang với giới hạn trong cấu hình
    return _extract(  # Gọi hàm chính
        url,  # URL
        html,  # HTML
        config["max_html_chars"],  # độ dài HTML tối đa
        config["max_text_chars"],  # độ dài chữ tối đa
        config["max_priority_chars"],  # độ dài chữ quan trọng tối đa
    )
