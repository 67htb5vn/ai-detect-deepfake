"""DOM relation evidence graph and rule-based Deepfake–Phishing fusion."""  # Mô tả file: dựng đồ thị quan hệ giữa ảnh và trang, kết hợp bằng luật
from __future__ import annotations  # Cho phép viết gợi ý kiểu dữ liệu theo cú pháp mới

import re  # re: biểu thức chính quy (tìm mẫu trong chuỗi)

from config import get_settings  # Hàm lấy cấu hình

_SENSITIVE_ACTION = re.compile(  # Mẫu tìm các hành động nhạy cảm trên nút bấm/liên kết
    r"\b(log\s*in|sign\s*in|verify|verification|password|passcode|otp|wallet|"  # Từ khóa tiếng Anh: đăng nhập, xác minh, mật khẩu, OTP, ví
    r"payment|pay|transfer|claim|withdraw|bank|account|login|confirm|unlock)\b|"  # Từ khóa tiếng Anh: thanh toán, chuyển tiền, rút tiền, ngân hàng
    r"đăng nhập|xác minh|mật khẩu|mã otp|mã xác thực|ví điện tử|thanh toán|"  # Từ khóa tiếng Việt: đăng nhập, xác minh, mật khẩu, OTP
    r"chuyển tiền|nhận thưởng|rút tiền|tài khoản|xác nhận|mở khóa",  # Từ khóa tiếng Việt: chuyển tiền, nhận thưởng, tài khoản
    re.IGNORECASE,  # Không phân biệt chữ hoa/thường
)
_ATTACHED_CONTEXT = {"FIGCAPTION", "ALT"}  # Chữ gắn trực tiếp với ảnh: chú thích ảnh và thuộc tính alt
_GENERIC_ALT_TOKENS = {  # Các từ alt chung chung, không có ý nghĩa
    "img", "image", "photo", "picture", "pic", "avatar", "icon",  # Từ tiếng Anh như "image", "photo"
    "logo", "banner", "thumb", "thumbnail", "untitled", "none",  # Từ tiếng Anh như "logo", "banner"
    "ảnh", "hình", "hình ảnh", "biểu tượng",  # Từ tiếng Việt như "ảnh", "hình"
}


def _has_meaningful_context(context_source: str, context_text: str) -> bool:  # Kiểm tra chữ cạnh ảnh có ý nghĩa không
    """Reject empty or generic placeholder alt attributes from escalating strength."""  # Mô tả hàm: loại alt rỗng hoặc chung chung để không nâng mức quan hệ
    cleaned = " ".join(str(context_text or "").split()).strip()  # Gom khoảng trắng thừa
    alnum = re.sub(r"[\W_]+", "", cleaned, flags=re.UNICODE)  # Bỏ mọi ký tự không phải chữ/số
    if len(alnum) < 3:  # Còn dưới 3 ký tự
        return False  # thì coi như không có ý nghĩa
    if context_source == "ALT" and cleaned.casefold() in _GENERIC_ALT_TOKENS:  # Alt là một từ chung chung
        return False  # thì coi như không có ý nghĩa
    return True  # Còn lại là có ý nghĩa


def _relation_strength(dom_relation: str, context_source: str, context_text: str = "") -> str:  # Xếp mức mạnh/yếu của quan hệ ảnh và nút hành động
    """Return an ordinal structural level, never a probability or semantic claim."""  # Mô tả hàm: đây là thứ bậc về cấu trúc, không phải xác suất
    if dom_relation == "DIRECT_IMAGE_ACTION":  # Bấm vào ảnh là thực hiện hành động
        return "STRONG"  # quan hệ mạnh
    if dom_relation == "SAME_SEMANTIC_CONTAINER":  # Ảnh và nút nằm chung một khối nội dung
        if context_source in _ATTACHED_CONTEXT and _has_meaningful_context(context_source, context_text):  # và ảnh có chú thích/alt có ý nghĩa
            return "STRONG"  # quan hệ mạnh
        return "MODERATE"  # không có chú thích rõ thì quan hệ vừa
    if dom_relation == "SAME_PARENT":  # Chỉ chung một thẻ cha
        return "WEAK"  # quan hệ yếu
    return "NONE"  # Không có quan hệ


def _build_evidence_graph(media_id: str, relation: dict, deepfake_flag: bool,  # Dựng đồ thị bằng chứng cho một ảnh
                          page_flag: bool, sensitive_action: bool) -> dict:  # Nhận cờ của trang và cờ hành động nhạy cảm
    """Expose the structural evidence path used by the decision rule."""  # Mô tả hàm: cho thấy đường bằng chứng mà luật đã dùng
    dom_relation = str(relation.get("dom_relation") or "NONE")  # Loại quan hệ trong DOM
    context_source = str(relation.get("context_source") or "NONE")  # Nguồn của phần chữ cạnh ảnh
    nodes = [  # nodes: các nút của đồ thị
        {"id": f"page:{media_id}", "type": "webpage", "phishing_flag": bool(page_flag)},  # Nút trang web, kèm cờ nghi lừa đảo
        {"id": f"image:{media_id}", "type": "image", "deepfake_flag": bool(deepfake_flag)},  # Nút ảnh, kèm cờ nghi deepfake
        {"id": f"context:{media_id}", "type": "near_image_context", "source": context_source},  # Nút chữ cạnh ảnh
        {"id": f"action:{media_id}", "type": "dom_action", "sensitive_flag": bool(sensitive_action)},  # Nút hành động (nút bấm/liên kết), kèm cờ nhạy cảm
    ]
    edges = [{"source": f"page:{media_id}", "target": f"action:{media_id}",  # edges: các cạnh nối; cạnh đầu là trang -> hành động
              "type": "PAGE_CONTAINS_SENSITIVE_ACTION",  # Loại cạnh: trang có chứa hành động nhạy cảm
              "evidence": "CTA_KEYWORD_RULE" if sensitive_action else "NOT_SENSITIVE"}]  # Bằng chứng: khớp từ khóa hay không
    if context_source != "NONE":  # Nếu ảnh có chữ đi kèm
        edges.append({"source": f"image:{media_id}", "target": f"context:{media_id}",  # thêm cạnh ảnh -> chữ
                      "type": "IMAGE_CONTEXT", "evidence": context_source})  # kèm nguồn của phần chữ
    if dom_relation != "NONE":  # Nếu ảnh có liên hệ với hành động
        edges.append({"source": f"image:{media_id}", "target": f"action:{media_id}",  # thêm cạnh ảnh -> hành động
                      "type": "DOM_RELATION", "evidence": dom_relation})  # kèm loại quan hệ
    if dom_relation == "SAME_SEMANTIC_CONTAINER" and context_source != "NONE":  # Nếu chung khối nội dung và có chữ
        edges.append({"source": f"context:{media_id}", "target": f"action:{media_id}",  # thêm cạnh chữ -> hành động
                      "type": "SHARED_SEMANTIC_CONTAINER", "evidence": str(relation.get("dom_container_type") or "unknown")})  # kèm loại khối chứa chung
    return {"nodes": nodes, "edges": edges}  # Trả về đồ thị gồm nút và cạnh


def fuse_multimodal_evidence(phishing_response: dict, deepfake_response: dict,  # Kết hợp kết quả phishing, deepfake và quan hệ ảnh-trang
                             media_relation: dict) -> dict:  # Quan hệ của từng ảnh được tính sẵn từ trước
    """Fuse branch flags with typed DOM evidence; output categorical decisions only."""  # Mô tả hàm: chỉ trả kết luận theo loại, không tạo xác suất
    page_class = str(phishing_response.get("classification") or "").upper()  # Nhãn của trang, viết hoa
    heuristic = phishing_response.get("heuristic_analysis") or {}  # Kết quả đánh giá theo luật
    risk_level = str(heuristic.get("risk_level") or "").upper()  # Mức rủi ro theo luật
    page_flag = (  # page_flag: trang có đáng nghi không, đúng nếu một trong các điều sau
        page_class in {"PHISHING", "MALICIOUS", "SUSPICIOUS", "SCAM", "FRAUD"}  # mô hình phân loại là lừa đảo
        or bool(heuristic.get("public_url_feed_match"))  # hoặc URL có trong danh sách công khai
        or risk_level in {"HIGH", "CRITICAL"}  # hoặc luật xếp mức cao/nghiêm trọng
    )
    threshold = float(get_settings().deepfake_threshold) * 100.0  # Ngưỡng deepfake đổi sang thang 0-100
    media_results = {  # Bảng tra: mã ảnh -> kết quả deepfake
        str(item.get("id")): item for item in deepfake_response.get("items", [])  # Lấy từng ảnh trong kết quả
        if isinstance(item, dict)  # chỉ nhận mục đúng định dạng
    }
    completed_media_count = sum(item.get("status") == "COMPLETED" for item in media_results.values())  # Đếm số ảnh đã phân tích xong
    relations = {str(item.get("media_id")): item for item in media_relation.get("findings", [])}  # Bảng tra: mã ảnh -> quan hệ với trang
    media_evidence = []  # media_evidence: bằng chứng của từng ảnh

    for media_id, result in media_results.items():  # Duyệt từng ảnh
        if result.get("status") != "COMPLETED":  # Ảnh chưa phân tích xong
            continue  # thì bỏ qua
        label = str(result.get("classification") or "").upper()  # Nhãn của ảnh, viết hoa
        score = result.get("deepfake_score")  # Điểm nghi giả
        is_fake = label in {"DEEPFAKE", "FAKE", "MANIPULATED", "AI_GENERATED"}  # Nhãn thuộc nhóm "giả" thì coi là ảnh giả
        if score is not None:  # Nếu có điểm số
            try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
                is_fake = is_fake or float(score) >= threshold  # điểm vượt ngưỡng cũng coi là ảnh giả
            except (TypeError, ValueError):  # Điểm không đổi được ra số
                pass  # thì giữ kết luận theo nhãn

        relation = relations.get(media_id, {})  # Quan hệ của ảnh này với trang
        action = str(relation.get("action_text") or "")  # Chữ trên nút hành động
        dom_link = str(relation.get("dom_relation") or "NONE")  # Loại quan hệ trong DOM
        context_source = str(relation.get("context_source") or "NONE")  # Nguồn phần chữ cạnh ảnh
        relation_strength = _relation_strength(dom_link, context_source, str(relation.get("context_text") or ""))  # Xếp mức quan hệ
        sensitive_action = bool(_SENSITIVE_ACTION.search(action))  # Hành động có chứa từ khóa nhạy cảm không
        graph = _build_evidence_graph(media_id, relation, is_fake, page_flag, sensitive_action)  # Dựng đồ thị bằng chứng

        if is_fake and page_flag and sensitive_action and relation_strength == "STRONG":  # Ảnh giả + trang nghi ngờ + hành động nhạy cảm + quan hệ mạnh
            decision = "STRUCTURAL_CONVERGENCE"  # các bằng chứng cùng hội tụ, mức cao nhất
        elif is_fake and page_flag and sensitive_action and relation_strength in {"MODERATE", "WEAK"}:  # Tương tự nhưng quan hệ chỉ vừa hoặc yếu
            decision = "REVIEW_RELATIONAL_SUPPORT"  # cần người xem xét thêm
        elif is_fake and page_flag:  # Ảnh giả và trang nghi ngờ nhưng không gắn với hành động
            decision = "BRANCH_CONVERGENCE_NO_LINKED_ACTION"  # hai nhánh cùng báo, nhưng chưa thấy liên hệ
        else:  # Trường hợp còn lại
            decision = "NO_JOINT_SUPPORT"  # không có bằng chứng chung

        media_evidence.append({  # Lưu bằng chứng của ảnh này
            "media_id": media_id,  # Mã ảnh
            "deepfake_classification": label or None,  # Nhãn deepfake
            "deepfake_score": score,  # Điểm deepfake
            "deepfake_flag": bool(is_fake),  # Ảnh có bị coi là giả không
            "page_phishing_flag": bool(page_flag),  # Trang có bị nghi lừa đảo không
            "dom_link": dom_link,  # Loại quan hệ DOM
            "dom_container_type": relation.get("dom_container_type"),  # Loại khối chứa chung
            "context_source": context_source,  # Nguồn phần chữ
            "context_text": relation.get("context_text", ""),  # Nội dung phần chữ
            "action_text": action,  # Chữ trên nút hành động
            "sensitive_action_flag": sensitive_action,  # Hành động có nhạy cảm không
            "relation_strength": relation_strength,  # Mức mạnh/vừa/yếu
            "relation_strength_type": "ORDINAL_DOM_EVIDENCE_NOT_CONFIDENCE",  # Ghi rõ đây là thứ bậc, không phải độ tin cậy
            "evidence_graph": graph,  # Đồ thị bằng chứng
            "decision": decision,  # Kết luận cho ảnh này
        })

    decisions = {row["decision"] for row in media_evidence}  # Tập hợp kết luận của mọi ảnh
    if "STRUCTURAL_CONVERGENCE" in decisions:  # Chỉ cần một ảnh ở mức hội tụ
        level = "STRUCTURAL_CONVERGENCE"  # cả trang lấy mức hội tụ
    elif "REVIEW_RELATIONAL_SUPPORT" in decisions:  # Có ảnh cần xem xét
        level = "REVIEW_RELATIONAL_SUPPORT"  # cả trang ở mức cần xem xét
    elif "BRANCH_CONVERGENCE_NO_LINKED_ACTION" in decisions:  # Hai nhánh cùng báo nhưng không liên hệ
        level = "BRANCH_CONVERGENCE"  # cả trang ở mức hai nhánh cùng báo
    elif page_flag or any(row["deepfake_flag"] for row in media_evidence):  # Chỉ một phía có dấu hiệu
        level = "SINGLE_MODALITY_SIGNAL"  # kết luận: tín hiệu từ một nguồn
    else:  # Trường hợp còn lại
        level = "NO_CONVERGING_EVIDENCE"  # kết luận: không có bằng chứng hội tụ

    return {  # Trả về kết quả kết hợp
        "method": "DOM_RELATION_EVIDENCE_GRAPH_RULES_V1",  # Tên phương pháp
        "score_type": "CATEGORICAL_STRUCTURAL_EVIDENCE_NOT_PROBABILITY",  # Loại kết quả: phân loại theo cấu trúc, không phải xác suất
        "calibrated": False,  # Chưa hiệu chỉnh trên dữ liệu
        "decision": level,  # Kết luận chung
        "components": {  # Các thành phần đã dùng để kết luận
            "phishing_classification": page_class or None,  # Nhãn phishing
            "phishing_status": phishing_response.get("status"),  # Trạng thái nhánh phishing
            "phishing_heuristic_risk": risk_level or None,  # Mức rủi ro theo luật
            "public_url_feed_match": bool(heuristic.get("public_url_feed_match")),  # URL có trong danh sách công khai không
            "page_phishing_flag": bool(page_flag),  # Trang có bị nghi ngờ không
            "media_results_count": len(media_results),  # Tổng số ảnh
            "media_completed_count": completed_media_count,  # Số ảnh đã phân tích xong
            "relation_method": media_relation.get("method", "DOM_RELATION_EVIDENCE_GRAPH_RULES_V1"),  # Phương pháp xác định quan hệ
        },
        "media_evidence": media_evidence,  # Bằng chứng của từng ảnh
        "rule": "Kết hợp cờ Deepfake và Phishing với đường bằng chứng DOM có mức mạnh/vừa/yếu. Mức mạnh cần liên kết ảnh–hành động trực tiếp hoặc cùng khối ngữ nghĩa có caption/alt; mức vừa/yếu chỉ trả về xem xét, không khẳng định quan hệ ngữ nghĩa.",  # Diễn giải luật cho người đọc
        "limitation": "Các mức quan hệ phản ánh cấu trúc DOM và nguồn ngữ cảnh, không xác minh nội dung caption, danh tính người trong ảnh hoặc quan hệ nhân quả. Không tạo xác suất fusion.",  # Nêu rõ hạn chế của phương pháp
    }


async def inspect_media_relations(media: list[dict], deepfake_response: dict) -> dict:  # Xác định quan hệ giữa từng ảnh và trang
    """Extract per-image DOM edges; no image-text model is required or loaded."""  # Mô tả hàm: chỉ dựa vào cấu trúc DOM, không cần mô hình ảnh-chữ
    completed = {  # Các ảnh đã phân tích deepfake xong
        str(item.get("id")): item for item in deepfake_response.get("items", [])  # Bảng tra: mã ảnh -> kết quả
        if isinstance(item, dict) and item.get("status") == "COMPLETED"  # chỉ nhận mục có trạng thái hoàn thành
    }
    findings = []  # findings: kết quả cho từng ảnh
    for item in media[:10]:  # Duyệt tối đa 10 ảnh
        identity = str(item.get("id", ""))  # Mã ảnh
        context = str(item.get("context_text") or "").strip()[:240]  # Chữ cạnh ảnh, tối đa 240 ký tự
        action = str(item.get("action_text") or "").strip()[:400]  # Chữ trên nút hành động, tối đa 400 ký tự
        dom_relation = str(item.get("dom_relation") or "").strip().upper()  # Loại quan hệ do extension gửi lên
        if dom_relation not in {"DIRECT_IMAGE_ACTION", "SAME_SEMANTIC_CONTAINER", "SAME_PARENT", "NONE"}:  # Nếu không thuộc các loại đã biết
            dom_relation = "SAME_SEMANTIC_CONTAINER" if item.get("same_action_container") and action else "NONE"  # thì suy ra từ việc có chung khối với nút hay không
        if not action and dom_relation != "DIRECT_IMAGE_ACTION":  # Không có hành động và cũng không phải ảnh bấm được
            dom_relation = "NONE"  # thì coi như không có quan hệ
        context_source = str(item.get("context_source") or "NONE").strip().upper()  # Nguồn phần chữ cạnh ảnh
        if context_source not in {"FIGCAPTION", "ALT", "NEARBY_TEXT", "NONE"}:  # Nguồn không hợp lệ
            context_source = "NONE"  # thì coi như không có
        strength = _relation_strength(dom_relation, context_source, context)  # Xếp mức quan hệ
        edges = []  # edges: các cạnh của đồ thị
        if context:  # Nếu có chữ cạnh ảnh
            edges.append({"source": f"image:{identity}", "target": f"context:{identity}",  # thêm cạnh ảnh -> chữ
                          "type": "IMAGE_CONTEXT", "evidence": context_source})  # kèm nguồn phần chữ
        if dom_relation != "NONE":  # Nếu có quan hệ
            edges.append({"source": f"image:{identity}", "target": f"action:{identity}",  # thêm cạnh ảnh -> hành động
                          "type": "DOM_RELATION", "evidence": dom_relation})  # kèm loại quan hệ
        if dom_relation == "SAME_SEMANTIC_CONTAINER":  # Nếu chung khối nội dung
            edges.append({"source": f"context:{identity}", "target": f"action:{identity}",  # thêm cạnh chữ -> hành động
                          "type": "SHARED_SEMANTIC_CONTAINER",  # loại cạnh: chung khối nội dung
                          "evidence": str(item.get("dom_container_type") or "unknown")})  # kèm loại khối
        findings.append({  # Lưu kết quả của ảnh này
            "media_id": identity,  # Mã ảnh
            "context_text": context,  # Chữ cạnh ảnh
            "context_source": context_source,  # Nguồn phần chữ
            "action_text": action,  # Chữ trên nút hành động
            "dom_relation": dom_relation,  # Loại quan hệ
            "dom_container_type": str(item.get("dom_container_type") or "unknown"),  # Loại khối chứa chung
            "direct_action_link": bool(item.get("direct_action_link")),  # Bấm vào ảnh có thực hiện hành động không
            "relation_strength": strength,  # Mức quan hệ
            "relation_strength_type": "ORDINAL_DOM_EVIDENCE_NOT_CONFIDENCE",  # Ghi rõ đây là thứ bậc, không phải độ tin cậy
            "deepfake_result_available": identity in completed,  # Ảnh này đã có kết quả deepfake chưa
            "evidence_graph": {"nodes": [  # Đồ thị bằng chứng: các nút
                {"id": f"image:{identity}", "type": "image"},  # Nút ảnh
                {"id": f"context:{identity}", "type": "near_image_context", "source": context_source},  # Nút chữ cạnh ảnh
                {"id": f"action:{identity}", "type": "dom_action"},  # Nút hành động
            ], "edges": edges},  # và các cạnh
        })
    return {  # Trả về kết quả
        "method": "DOM_RELATION_EVIDENCE_GRAPH_RULES_V1",  # Tên phương pháp
        "model": None,  # Không dùng mô hình học máy
        "score_type": None,  # Không có điểm số
        "findings": findings,  # Kết quả từng ảnh
        "limitation": "DOM proximity and attached captions are structural cues; they do not establish semantic endorsement.",  # Hạn chế: gần nhau về cấu trúc không có nghĩa là liên quan về nội dung
    }
