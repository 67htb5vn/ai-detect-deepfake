"""In-memory coordinator for bounded, single-flight media scan sessions."""  # Mô tả file: quản lý phiên quét trong bộ nhớ, mỗi lúc chỉ một phiên và một yêu cầu
import asyncio  # asyncio: lập trình bất đồng bộ, ở đây dùng khóa Lock
import time  # time: đo thời gian
from uuid import uuid4  # uuid4: sinh mã ngẫu nhiên không trùng


class ScanSessionError(Exception):  # Loại lỗi riêng cho phiên quét
    def __init__(self, message: str, status_code: int = 409):  # Nhận nội dung lỗi và mã HTTP (mặc định 409 = xung đột)
        super().__init__(message)  # Lưu nội dung lỗi vào lớp cha
        self.status_code = status_code  # Lưu mã HTTP để router dùng


_sessions: dict[str, dict] = {}  # Bảng các phiên: mã phiên -> thông tin phiên
_active_session_id: str | None = None  # Mã phiên đang hoạt động, None là không có
_lock = asyncio.Lock()  # Khóa: tránh hai yêu cầu cùng sửa bảng một lúc
_SESSION_TTL_SECONDS = 30 * 60  # Phiên không hoạt động quá 30 phút thì hết hạn


async def start_session(mode: str) -> str:  # Mở phiên mới, trả về mã phiên
    global _active_session_id  # Cho phép sửa biến toàn cục
    async with _lock:  # Giữ khóa trong suốt khối lệnh
        now = time.monotonic()  # now: thời điểm hiện tại (đồng hồ chỉ tăng, không bị chỉnh giờ)
        for session_id, session in list(_sessions.items()):  # Duyệt bản sao danh sách phiên để có thể xóa khi duyệt
            if not session["in_flight"] and now - session["last_seen"] > _SESSION_TTL_SECONDS:  # Phiên rảnh và đã quá hạn
                session["closed"] = True  # đánh dấu đã đóng
                if _active_session_id == session_id:  # Nếu đó là phiên đang hoạt động
                    _active_session_id = None  # thì bỏ đánh dấu hoạt động
                del _sessions[session_id]  # Xóa phiên khỏi bảng
        if _active_session_id:  # Nếu vẫn còn phiên đang hoạt động
            active = _sessions.get(_active_session_id)  # lấy thông tin phiên đó
            if active and not active["closed"]:  # Nếu phiên đó chưa đóng
                raise ScanSessionError("Một phiên Media Scanner khác đang chạy trên backend. Hãy chờ hoặc hủy phiên đó.")  # báo lỗi: phải chờ hoặc hủy phiên cũ
        session_id = uuid4().hex  # Sinh mã phiên mới dạng chuỗi 32 ký tự
        _sessions[session_id] = {  # Lưu phiên mới vào bảng
            "mode": mode,  # mode: quét ảnh hay video
            "media_ids": set(),  # media_ids: các media đã xử lý trong phiên
            "in_flight": False,  # in_flight: có yêu cầu đang chạy không
            "closed": False,  # closed: đã đóng chưa
            "close_requested": False,  # close_requested: có yêu cầu đóng đang chờ không
            "last_seen": now,  # last_seen: lần dùng gần nhất
        }
        _active_session_id = session_id  # Đánh dấu phiên này đang hoạt động
        return session_id  # Trả về mã phiên


async def claim_request(session_id: str, mode: str, media_ids: list[str], max_items: int) -> None:  # Xin lượt xử lý trong phiên trước khi chạy mô hình
    global _active_session_id  # Cho phép sửa biến toàn cục
    async with _lock:  # Giữ khóa trong suốt khối lệnh
        session = _sessions.get(session_id)  # Tìm phiên theo mã
        if not session or session["closed"] or _active_session_id != session_id:  # Phiên không có, đã đóng, hoặc không phải phiên đang hoạt động
            raise ScanSessionError("Phiên quét không tồn tại hoặc đã kết thúc.", 409)  # thì báo lỗi 409
        if time.monotonic() - session["last_seen"] > _SESSION_TTL_SECONDS:  # Phiên đã quá hạn 30 phút
            session["closed"] = True  # đánh dấu đã đóng
            if _active_session_id == session_id:  # Nếu là phiên đang hoạt động
                _active_session_id = None  # thì bỏ đánh dấu
            del _sessions[session_id]  # Xóa phiên khỏi bảng
            raise ScanSessionError("Phiên quét đã hết hạn.", 409)  # Báo lỗi phiên hết hạn
        if session["mode"] != mode:  # Loại media khác với loại đã khai báo khi mở phiên
            raise ScanSessionError("Không được trộn phiên quét ảnh và video.", 422)  # báo lỗi 422
        if session["in_flight"]:  # Đang có yêu cầu khác chạy
            raise ScanSessionError("Phiên quét đang xử lý một media khác.", 409)  # báo lỗi 409, mỗi lúc chỉ một yêu cầu
        unique_ids = set(media_ids)  # Bỏ các mã trùng
        if len(unique_ids) != len(media_ids):  # Số lượng giảm nghĩa là có mã bị trùng
            raise ScanSessionError("Request chứa media ID trùng lặp.", 422)  # báo lỗi 422
        if mode == "video" and len(unique_ids) != 1:  # Phiên video mà gửi khác 1 video
            raise ScanSessionError("Mỗi phiên video chỉ được xử lý một video.", 422)  # báo lỗi 422
        if mode == "video" and len(session["media_ids"] | unique_ids) > 1:  # Phiên video mà tổng cộng nhiều hơn 1 video
            raise ScanSessionError("Mỗi phiên video chỉ được xử lý một video.", 422)  # báo lỗi 422
        if len(session["media_ids"] | unique_ids) > max_items:  # Tổng số media trong phiên vượt giới hạn
            raise ScanSessionError(f"Phiên này vượt giới hạn {max_items} media.", 422)  # báo lỗi 422
        session["media_ids"].update(unique_ids)  # Ghi nhận các media này vào phiên
        session["in_flight"] = True  # Đánh dấu có yêu cầu đang chạy
        session["last_seen"] = time.monotonic()  # Cập nhật lần dùng gần nhất


async def release_request(session_id: str) -> None:  # Trả lượt sau khi xử lý xong
    global _active_session_id  # Cho phép sửa biến toàn cục
    async with _lock:  # Giữ khóa trong suốt khối lệnh
        session = _sessions.get(session_id)  # Tìm phiên theo mã
        if not session:  # Không có phiên
            return  # thì không cần làm gì
        session["in_flight"] = False  # Đánh dấu phiên đã rảnh
        session["last_seen"] = time.monotonic()  # Cập nhật lần dùng gần nhất
        if session["close_requested"]:  # Nếu trong lúc chạy có yêu cầu đóng phiên
            session["closed"] = True  # thì giờ đóng phiên
            if _active_session_id == session_id:  # Nếu là phiên đang hoạt động
                _active_session_id = None  # thì bỏ đánh dấu


async def finish_session(session_id: str) -> None:  # Đóng phiên quét
    global _active_session_id  # Cho phép sửa biến toàn cục
    async with _lock:  # Giữ khóa trong suốt khối lệnh
        session = _sessions.get(session_id)  # Tìm phiên theo mã
        if not session:  # Không có phiên
            return  # thì không cần làm gì
        session["last_seen"] = time.monotonic()  # Cập nhật lần dùng gần nhất
        if session["in_flight"]:  # Nếu đang có yêu cầu chạy
            session["close_requested"] = True  # hẹn đóng sau khi yêu cầu đó xong
        else:  # Trường hợp còn lại
            session["closed"] = True  # đóng ngay
            if _active_session_id == session_id:  # Nếu là phiên đang hoạt động
                _active_session_id = None  # thì bỏ đánh dấu
