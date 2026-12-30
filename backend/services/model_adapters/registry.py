"""Lazy adapter registry. API and pipelines resolve adapters without knowing model names."""  # Mô tả file: nơi tra cứu mô hình, chỉ nạp khi cần đến
from functools import lru_cache  # lru_cache: ghi nhớ kết quả hàm để khỏi tính lại
from importlib import import_module  # import_module: nhập module theo tên dạng chuỗi
import sys  # sys: thao tác với trình thông dịch Python (đường dẫn import, module đã nạp)
from pathlib import Path  # Path: xử lý đường dẫn file/thư mục


def _load(path: str, options: dict | None = None):  # Tạo bộ chuyển đổi từ chuỗi "module:Lớp"
    from config import get_settings  # Hàm lấy cấu hình
    settings = get_settings()  # Đọc cấu hình
    for model_dir in (settings.deepfake_model_dir, settings.phishing_model_dir):  # Duyệt thư mục của hai mô hình
        parent = str(Path(model_dir).resolve().parent)  # Lấy thư mục cha (gốc dự án)
        if parent not in sys.path:  # Nếu Python chưa biết thư mục này
            sys.path.append(parent)  # thêm vào danh sách tìm module
    module_name, class_name = path.rsplit(":", 1)  # Tách tên module và tên lớp
    adapter_class = getattr(import_module(module_name), class_name)  # Nhập module rồi lấy lớp ra
    return adapter_class(**(options or {}))  # Tạo đối tượng kèm các tùy chọn


def _branch_adapter(branch: str, specifications: list[dict], fallback: str):  # Tạo bộ chuyển đổi cho một nhánh
    if not specifications:  # Không khai báo nhiều mô hình
        return _load(fallback)  # dùng một mô hình mặc định

    from services.model_adapters.ensemble import ModelEnsembleAdapter  # Lớp chạy nhiều mô hình cùng lúc

    members = []  # members: danh sách (tên, mô hình)
    for index, specification in enumerate(specifications, start=1):  # Duyệt từng khai báo, đếm từ 1
        if not isinstance(specification, dict):  # Khai báo không phải dạng đối tượng
            raise ValueError(f"{branch.upper()}_MODELS entries must be JSON objects.")  # báo lỗi cấu hình
        adapter_path = specification.get("adapter")  # Lấy đường dẫn bộ chuyển đổi
        if not isinstance(adapter_path, str) or ":" not in adapter_path:  # Thiếu hoặc sai dạng "module:Lớp"
            raise ValueError(f"{branch.upper()}_MODELS entry {index} needs an adapter='module:Class' value.")  # báo lỗi cấu hình
        name = str(specification.get("name") or f"{branch}_model_{index}").strip()  # Lấy tên mô hình, không có thì tự đặt
        if not name:  # Tên rỗng
            raise ValueError(f"{branch.upper()}_MODELS entry {index} has an empty name.")  # báo lỗi cấu hình
        options = specification.get("options", {})  # Lấy các tùy chọn thêm
        if not isinstance(options, dict):  # Tùy chọn sai kiểu
            raise ValueError(f"{branch.upper()}_MODELS entry {name!r} options must be a JSON object.")  # báo lỗi cấu hình
        members.append((name, _load(adapter_path, options)))  # Nạp mô hình và thêm vào danh sách
    return ModelEnsembleAdapter(branch, members)  # Gói các mô hình lại thành một


@lru_cache(maxsize=1)  # Chỉ tạo một lần
def _get_deepfake_branch_adapter():  # Lấy bộ chuyển đổi chung của nhánh deepfake
    from config import get_settings  # Hàm lấy cấu hình
    settings = get_settings()  # Đọc cấu hình
    return _branch_adapter("deepfake", settings.deepfake_models, settings.deepfake_adapter)  # Tạo từ danh sách nhiều mô hình hoặc mô hình mặc định


@lru_cache(maxsize=16)  # Ghi nhớ tối đa 16 kết quả tra cứu
def get_deepfake_adapter(detector_name: str | None = None):  # Lấy mô hình deepfake theo tên
    """Resolve the configured Deepfake branch or one named detector."""  # Mô tả hàm: trả về cả nhánh hoặc một mô hình cụ thể
    from config import get_settings  # Hàm lấy cấu hình
    settings = get_settings()  # Đọc cấu hình
    branch = _get_deepfake_branch_adapter()  # Lấy bộ chuyển đổi chung
    if detector_name is None:  # Không chỉ định tên
        return branch  # trả về cả nhánh

    if not settings.deepfake_models:  # Chỉ cấu hình một mô hình
        if detector_name == settings.active_model:  # tên yêu cầu đúng là mô hình đang dùng
            return branch  # trả về mô hình đó
        raise ValueError(f"Unknown Deepfake detector: {detector_name}")  # sai tên thì báo lỗi

    for name, adapter in getattr(branch, "members", []):  # Duyệt các mô hình trong nhánh
        if name == detector_name:  # Đúng tên cần tìm
            return adapter  # trả về mô hình đó
    raise ValueError(f"Unknown Deepfake detector: {detector_name}")  # Không tìm thấy thì báo lỗi


def get_configured_deepfake_detector_names() -> list[str]:  # Danh sách tên mô hình deepfake có thể chọn
    from config import get_settings  # Hàm lấy cấu hình
    settings = get_settings()  # Đọc cấu hình
    if not settings.deepfake_models:  # Chỉ có một mô hình
        return [settings.active_model]  # trả về tên mô hình đó
    return [str(item.get("name") or f"deepfake_model_{index}").strip()  # Có nhiều mô hình thì lấy tên từng cái
            for index, item in enumerate(settings.deepfake_models, start=1)  # đếm từ 1 để đặt tên khi thiếu
            if isinstance(item, dict)]  # bỏ qua khai báo sai kiểu


@lru_cache(maxsize=1)  # Chỉ tạo một lần
def get_phishing_adapter():  # Lấy bộ chuyển đổi phishing
    from services.model_adapters.phishing import PhishingAdapter  # Nhập tại đây để chỉ nạp khi cần

    return PhishingAdapter()  # Tạo đối tượng


def reset_adapters() -> None:  # Xóa các mô hình đã ghi nhớ (dùng khi test)
    get_deepfake_adapter.cache_clear()  # Xóa kết quả tra cứu theo tên
    _get_deepfake_branch_adapter.cache_clear()  # Xóa bộ chuyển đổi của nhánh deepfake
    get_phishing_adapter.cache_clear()  # Xóa bộ chuyển đổi phishing
