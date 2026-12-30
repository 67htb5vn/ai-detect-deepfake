"""Keep the Deepfake and Phishing branch outputs separate for DOM-evidence fusion."""  # Mô tả file: giữ kết quả hai nhánh tách riêng, không trộn điểm
from schemas.model import FusionBranch, PipelineStatus  # FusionBranch: kết quả một nhánh; PipelineStatus: các trạng thái
from schemas.phishing import FusionResponse  # FusionResponse: khuôn phản hồi khi quét toàn bộ


class FusionEngine:  # Bộ kết hợp hai nhánh
    """Orchestrate branch status only; relation fusion is handled by media_relation."""  # Mô tả lớp: chỉ gộp trạng thái, phần quan hệ ảnh-trang nằm ở media_relation

    @staticmethod  # Hàm tĩnh: không cần dùng self
    def _operational_status(deepfake: FusionBranch, phishing: FusionBranch) -> PipelineStatus:  # Từ trạng thái hai nhánh suy ra trạng thái chung
        statuses = (deepfake.status, phishing.status)  # Gom trạng thái hai nhánh lại
        if PipelineStatus.PROCESSING in statuses:  # Còn nhánh đang chạy
            return PipelineStatus.PROCESSING  # thì trạng thái chung là đang xử lý
        if all(status == PipelineStatus.COMPLETED for status in statuses):  # Cả hai nhánh đều xong
            return PipelineStatus.COMPLETED  # thì trạng thái chung là hoàn thành
        if any(status in (PipelineStatus.PARTIAL, PipelineStatus.COMPLETED) for status in statuses):  # Có ít nhất một nhánh ra kết quả
            return PipelineStatus.PARTIAL  # thì trạng thái chung là xong một phần
        if all(status == PipelineStatus.NO_DATA for status in statuses):  # Cả hai đều không có dữ liệu
            return PipelineStatus.NO_DATA  # thì trạng thái chung là không có dữ liệu
        if PipelineStatus.CANCELLED in statuses:  # Có nhánh bị hủy
            return PipelineStatus.CANCELLED  # thì trạng thái chung là bị hủy
        if PipelineStatus.MODEL_ERROR in statuses:  # Có nhánh lỗi mô hình
            return PipelineStatus.MODEL_ERROR  # thì trạng thái chung là lỗi mô hình
        if PipelineStatus.MOCK in statuses:  # Có nhánh chạy giả lập
            return PipelineStatus.MOCK  # thì trạng thái chung là giả lập
        if PipelineStatus.MODEL_NOT_CONFIGURED in statuses:  # Có nhánh chưa cấu hình mô hình
            return PipelineStatus.MODEL_NOT_CONFIGURED  # thì trạng thái chung là chưa cấu hình
        if PipelineStatus.NO_DATA in statuses:  # Có nhánh không có dữ liệu
            return PipelineStatus.NO_DATA  # thì trạng thái chung là không có dữ liệu
        return PipelineStatus.MODEL_NOT_CONFIGURED  # Các trường hợp khác coi như chưa cấu hình

    @staticmethod  # Hàm tĩnh: không cần dùng self
    def _recommendation(status: PipelineStatus) -> str:  # Chọn câu khuyến nghị theo trạng thái
        if status == PipelineStatus.COMPLETED:  # Nếu cả hai nhánh đã xong
            return ("Hai nhánh đã hoàn tất. Kết quả Deepfake và Phishing được giữ riêng; "  # báo hai kết quả được giữ riêng
                    "mức liên hệ theo đồ thị DOM nằm trong multimodal_fusion.")  # và chỉ chỗ xem mức liên hệ giữa ảnh và trang
        if status == PipelineStatus.PARTIAL:  # Nếu chỉ xong một phần
            return "Một nhánh chưa có kết quả hợp lệ; hãy xem trạng thái từng nhánh trước khi diễn giải đồ thị DOM."  # nhắc xem trạng thái từng nhánh trước
        if status == PipelineStatus.PROCESSING:  # Nếu đang xử lý
            return "Các nhánh vẫn đang xử lý; chưa có kết quả quét hoàn chỉnh."  # báo chưa có kết quả đầy đủ
        if status == PipelineStatus.NO_DATA:  # Nếu không có dữ liệu
            return "Không có media hoặc dữ liệu trang phù hợp để phân tích."  # báo không có gì để phân tích
        if status == PipelineStatus.CANCELLED:  # Nếu bị hủy
            return "Lượt quét đã bị hủy trước khi hoàn tất."  # báo lượt quét đã bị hủy
        if status == PipelineStatus.MOCK:  # Nếu là kết quả giả lập
            return "Đầu ra MOCK chỉ dùng kiểm tra tích hợp, không phải kết quả phát hiện."  # nhắc đây không phải kết quả phát hiện thật
        if status == PipelineStatus.MODEL_ERROR:  # Nếu có lỗi mô hình
            return "Có lỗi ở một hoặc nhiều nhánh; không thể đưa ra kết luận tổng hợp."  # báo không thể kết luận
        return "Một hoặc nhiều model chưa được cấu hình."  # Còn lại: mô hình chưa được cấu hình

    def combine(self, deepfake: FusionBranch, phishing: FusionBranch) -> FusionResponse:  # Tạo phản hồi chung từ hai nhánh
        status = self._operational_status(deepfake, phishing)  # Tính trạng thái chung
        branches = {"deepfake": deepfake.status.value, "phishing": phishing.status.value}  # Lưu trạng thái riêng của từng nhánh
        return FusionResponse(  # Tạo phản hồi
            success=status in (PipelineStatus.COMPLETED, PipelineStatus.PARTIAL),  # success: đúng khi xong toàn bộ hoặc xong một phần
            status=status,  # Trạng thái chung
            recommendation=self._recommendation(status),  # Câu khuyến nghị
            deepfake=deepfake.model_dump(mode="json"),  # Kết quả nhánh deepfake
            phishing=phishing.model_dump(mode="json"),  # Kết quả nhánh phishing
            branches=branches,  # Trạng thái từng nhánh
        )


fusion_engine = FusionEngine()  # Tạo sẵn một đối tượng dùng chung cho cả dự án
