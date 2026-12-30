"""One model/seed per run, with epoch-boundary resume and best-AP selection."""  # Mô tả file: huấn luyện một mô hình, chạy tiếp được khi bị ngắt, giữ bản tốt nhất

from pathlib import Path  # Path: xử lý đường dẫn file/thư mục
import gc  # gc: dọn bộ nhớ
import json  # json: đọc/ghi dữ liệu JSON
import math  # math: các hàm toán học
import random  # Thư viện số ngẫu nhiên
import time  # time: đo thời gian
import numpy as np  # numpy: tính toán trên mảng số
import torch  # torch: thư viện học sâu
from torch import nn  # nn: các lớp mạng nơ-ron
from torch.utils.data import DataLoader  # DataLoader: chia dữ liệu thành lô
from common import atomic_json, seed_everything, metrics, sigmoid, fpr_threshold, sha  # Các hàm tiện ích dùng chung
from models import Detector, ArrayDataset, forward_batch, load_detector  # Mô hình và các hàm liên quan


def checkpoint_save(path, value):  # Lưu checkpoint an toàn
    path = Path(path)  # Đổi sang kiểu đường dẫn
    temp = path.with_suffix(".partial")  # File tạm
    torch.save(value, temp)  # Ghi vào file tạm trước
    temp.replace(path)  # Ghi xong mới đổi thành file chính


def collect(model, arrays, device, batch_size):  # Tính điểm cho cả một tập
    result = []  # Danh sách kết quả
    loader = DataLoader(  # Chia thành lô
        ArrayDataset(arrays), batch_size=batch_size, shuffle=False, num_workers=0  # giữ thứ tự, không xáo trộn
    )
    model.eval()  # Chế độ dự đoán
    with torch.inference_mode():  # Không tính đạo hàm
        for batch in loader:  # Duyệt từng lô
            batch = {k: v.to(device) for k, v in batch.items()}  # đưa vào thiết bị
            result.append(forward_batch(model, batch)["logits"].float().cpu().numpy())  # chạy và lưu điểm
    return np.concatenate(result).astype("float64")  # Ghép kết quả các lô



def fit_one(  # Huấn luyện một mô hình
    settings, variant, seed, training, validation, snapshot, directory, contract  # cấu hình, dữ liệu, thư mục và điều kiện của lần chạy
):
    directory = Path(directory)  # Đổi sang kiểu đường dẫn
    directory.mkdir(parents=True, exist_ok=True)  # Tạo thư mục nếu chưa có
    best, last = directory / "best.pt", directory / "last.pt"  # File bản tốt nhất và bản gần nhất
    done = directory / "complete.json"  # File đánh dấu đã xong
    if done.exists():  # Đã huấn luyện xong từ trước
        saved = json.loads(done.read_text())  # đọc kết quả cũ
        if (  # Kiểm tra kết quả cũ
            saved["contract"] != contract  # khác điều kiện của lần chạy
            or sha(best) != saved["best_sha256"]  # hoặc checkpoint bị thay đổi
            or sha(directory / "validation_logits.npy") != saved["scores_sha256"]  # hoặc file điểm bị thay đổi
        ):
            raise RuntimeError("Completed model artifact mismatch")  # thì báo lỗi
        print("Đã kiểm tra và dùng lại:", variant, seed, flush=True)  # In thông báo dùng lại
        return saved  # Trả về kết quả cũ
    seed_everything(seed)  # Cố định số ngẫu nhiên
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # Chọn GPU nếu có
    model = Detector(settings, variant, training["dom"].shape[1], pretrained=snapshot)  # Dựng mô hình
    model.to(device)  # Đưa vào thiết bị
    if model.text_encoder is not None and hasattr(  # Có mô hình chữ và hỗ trợ tiết kiệm bộ nhớ
        model.text_encoder, "gradient_checkpointing_enable"  # tên chức năng cần kiểm tra
    ):
        model.text_encoder.gradient_checkpointing_enable()  # bật để giảm bộ nhớ GPU
    text_parameters, head_parameters = [], []  # Tham số của mô hình chữ và phần còn lại
    for name, parameter in model.named_parameters():  # Duyệt từng tham số
        (
            text_parameters if name.startswith("text_encoder.") else head_parameters  # chọn nhóm theo tên
        ).append(parameter)  # thêm vào nhóm đó
    optimizer = torch.optim.AdamW(  # Bộ tối ưu AdamW
        [
            dict(params=head_parameters, lr=settings["head_learning_rate"]),  # phần đầu học nhanh hơn
            dict(params=text_parameters, lr=settings["text_learning_rate"]),  # mô hình chữ học chậm hơn
        ],
        weight_decay=settings["weight_decay"],  # mức phạt trọng số
    )
    loader_length = math.ceil(len(training["labels"]) / settings["batch_size"])  # Số lô mỗi vòng
    total_steps = (  # Tổng số lần cập nhật
        math.ceil(loader_length / settings["gradient_accumulation"])  # gộp nhiều lô cho một lần cập nhật
        * settings["epochs"]  # nhân số vòng
    )

    def schedule(step):  # Lịch thay đổi tốc độ học
        warm = max(1, int(0.1 * total_steps))  # 10% đầu là giai đoạn khởi động
        return min(  # Lấy giá trị nhỏ hơn
            (step + 1) / warm,  # tăng dần lúc khởi động
            max(0.0, (total_steps - step) / max(1, total_steps - warm)),  # rồi giảm dần về 0
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)  # Gắn lịch vào bộ tối ưu
    amp = device.type == "cuda"  # Có GPU thì dùng số thực 16 bit
    scaler = torch.amp.GradScaler("cuda", enabled=amp)  # Bộ điều chỉnh để số 16 bit không bị mất
    start, best_ap, stale, history = 0, -1.0, 0, []  # Vòng bắt đầu, điểm tốt nhất, số vòng không tiến bộ, lịch sử
    if last.exists():  # Có bản đang dở
        state = torch.load(last, map_location="cpu", weights_only=True)  # nạp lại
        if state["contract"] != contract:  # Khác điều kiện của lần chạy
            raise RuntimeError("Resume contract differs")  # báo lỗi
        model.load_state_dict(state["state"])  # Khôi phục trọng số
        optimizer.load_state_dict(state["optimizer"])  # Khôi phục bộ tối ưu
        scheduler.load_state_dict(state["scheduler"])  # Khôi phục lịch tốc độ học
        scaler.load_state_dict(state["scaler"])  # Khôi phục bộ điều chỉnh
        start, best_ap, stale, history = (  # Khôi phục tiến độ
            state["epoch"] + 1,  # vòng tiếp theo
            state["best_ap"],  # điểm tốt nhất
            state["stale"],  # số vòng không tiến bộ
            state["history"],  # lịch sử
        )
        random.setstate(state["python_rng"])  # Khôi phục số ngẫu nhiên của Python
        np.random.set_state(  # Khôi phục số ngẫu nhiên của numpy
            tuple(  # dạng tuple
                [
                    state["numpy_rng"][0],  # tên thuật toán
                    np.asarray(state["numpy_rng"][1], dtype="uint32"),  # trạng thái
                    *state["numpy_rng"][2:],  # các giá trị còn lại
                ]
            )
        )
        torch.set_rng_state(state["torch_rng"])  # Khôi phục số ngẫu nhiên của PyTorch
        if amp and state["cuda_rng"]:  # Có GPU
            torch.cuda.set_rng_state_all(state["cuda_rng"])  # khôi phục cho GPU
    criterion = nn.BCEWithLogitsLoss()  # Hàm mất mát cho bài toán hai lớp
    for epoch in (  # Duyệt từng vòng huấn luyện
        range(start, settings["epochs"]) if stale < settings["patience"] else []  # dừng nếu đã hết kiên nhẫn
    ):
        started = time.monotonic()  # Bắt đầu đo thời gian
        frozen = epoch < settings["freeze_text_epochs"]  # Những vòng đầu đóng băng mô hình chữ
        if model.text_encoder is not None:  # Có mô hình chữ
            for parameter in model.text_encoder.parameters():  # duyệt tham số
                parameter.requires_grad_(not frozen)  # bật hoặc tắt việc học
        model.train()  # Chế độ huấn luyện
        if frozen and model.text_encoder is not None:  # Đang đóng băng
            model.text_encoder.eval()  # giữ mô hình chữ ở chế độ dự đoán
        generator = torch.Generator().manual_seed(seed * 100 + epoch)  # Cố định thứ tự xáo trộn của vòng này
        loader = DataLoader(  # Chia dữ liệu thành lô
            ArrayDataset(training),  # tập huấn luyện
            batch_size=settings["batch_size"],  # kích thước lô
            shuffle=True,  # xáo trộn
            generator=generator,  # bộ sinh số ngẫu nhiên
            num_workers=0,  # đọc dữ liệu ngay trong tiến trình chính
            pin_memory=amp,  # chuyển sang GPU nhanh hơn
        )
        optimizer.zero_grad(set_to_none=True)  # Xóa đạo hàm cũ
        total_loss = 0.0  # Tổng mất mát
        for index, batch in enumerate(loader):  # Duyệt từng lô
            batch = {k: v.to(device, non_blocking=amp) for k, v in batch.items()}  # Đưa vào thiết bị
            window_start = (index // settings["gradient_accumulation"]) * settings[  # Vị trí đầu của nhóm lô
                "gradient_accumulation"  # số lô gộp cho một lần cập nhật
            ]
            window = min(settings["gradient_accumulation"], len(loader) - window_start)  # Số lô thật trong nhóm (nhóm cuối có thể ít hơn)
            with torch.autocast(  # Tính bằng số thực 16 bit
                device_type=device.type, dtype=torch.float16, enabled=amp  # khi có GPU
            ):
                loss = criterion(  # Tính mất mát
                    forward_batch(model, batch)["logits"], batch["labels"].float()  # so điểm với nhãn
                )
            if not torch.isfinite(loss):  # Mất mát là vô cực hoặc NaN
                raise RuntimeError("Non-finite training loss")  # báo lỗi
            total_loss += float(loss.detach()) * len(batch["labels"])  # Cộng dồn mất mát
            scaler.scale(loss / window).backward()  # Tính đạo hàm
            if (index + 1) % settings["gradient_accumulation"] == 0 or index + 1 == len(  # Đủ một nhóm lô hoặc hết dữ liệu
                loader  # lô cuối cùng
            ):
                scaler.unscale_(optimizer)  # Đưa đạo hàm về đúng tỉ lệ
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # Giới hạn đạo hàm để học ổn định
                old_scale = scaler.get_scale()  # Hệ số trước khi cập nhật
                scaler.step(optimizer)  # Cập nhật trọng số
                scaler.update()  # Cập nhật hệ số
                if not amp or scaler.get_scale() >= old_scale:  # Lần cập nhật có hiệu lực
                    scheduler.step()  # chuyển sang bước tốc độ học tiếp theo
                optimizer.zero_grad(set_to_none=True)  # Xóa đạo hàm
            if (index + 1) % 250 == 0:  # Cứ 250 lô
                print(  # in tiến độ
                    variant,  # tên biến thể
                    seed,  # hạt giống
                    "epoch",  # chữ "epoch"
                    epoch + 1,  # số vòng
                    "| batch",  # chữ "batch"
                    index + 1,  # lô hiện tại
                    "/",  # dấu ngăn cách
                    len(loader),  # tổng số lô
                    flush=True,  # in ra ngay
                )
        logits = collect(model, validation, device, settings["batch_size"] * 2)  # Chấm tập kiểm định
        probabilities = sigmoid(logits)  # Đổi sang xác suất
        threshold = fpr_threshold(  # Chọn ngưỡng
            validation["labels"], probabilities, settings["target_fpr"]  # theo giới hạn báo nhầm
        )
        score = metrics(validation["labels"], probabilities, threshold)  # Tính các chỉ số
        row = dict(  # Kết quả của vòng này
            epoch=epoch + 1,  # số vòng
            loss=total_loss / len(training["labels"]),  # mất mát trung bình
            seconds=time.monotonic() - started,  # thời gian
            frozen_text=bool(frozen and model.text_encoder is not None),  # mô hình chữ có bị đóng băng không
            **score  # các chỉ số
        )
        history.append(row)  # Thêm vào lịch sử
        print(variant, seed, json.dumps(row), flush=True)  # In kết quả
        text_config = (  # Cấu hình mô hình chữ
            model.text_encoder.config.to_dict()  # đổi sang dict
            if model.text_encoder is not None  # nếu có mô hình chữ
            else None  # không thì để trống
        )
        payload = dict(  # Nội dung checkpoint
            settings=settings,  # cấu hình
            variant=variant,  # biến thể
            dom_dim=training["dom"].shape[1],  # số đặc trưng DOM
            text_config=text_config,  # cấu hình mô hình chữ
            state={k: v.detach().cpu() for k, v in model.state_dict().items()},  # trọng số
            contract=contract,  # điều kiện của lần chạy
        )
        if score["ap"] > best_ap + 1e-8:  # Tốt hơn bản tốt nhất
            best_ap, stale = score["ap"], 0  # ghi nhận điểm mới
            checkpoint_save(best, payload)  # lưu bản tốt nhất
            np.save(directory / "validation_logits.npy", logits)  # lưu điểm kiểm định
        else:  # Không tốt hơn
            stale += 1  # tăng số vòng không tiến bộ
        rng = np.random.get_state()  # Trạng thái số ngẫu nhiên của numpy
        payload.update(  # Thêm thông tin để chạy tiếp
            epoch=epoch,  # vòng hiện tại
            optimizer=optimizer.state_dict(),  # bộ tối ưu
            scheduler=scheduler.state_dict(),  # lịch tốc độ học
            scaler=scaler.state_dict(),  # bộ điều chỉnh
            best_ap=best_ap,  # điểm tốt nhất
            stale=stale,  # số vòng không tiến bộ
            history=history,  # lịch sử
            python_rng=random.getstate(),  # số ngẫu nhiên của Python
            numpy_rng=[rng[0], rng[1].tolist(), *rng[2:]],  # số ngẫu nhiên của numpy
            torch_rng=torch.get_rng_state(),  # số ngẫu nhiên của PyTorch
            cuda_rng=torch.cuda.get_rng_state_all() if amp else [],  # số ngẫu nhiên của GPU
        )
        checkpoint_save(last, payload)  # Lưu bản gần nhất
        atomic_json(directory / "history.json", history)  # Ghi lịch sử
        del payload  # Xóa cho nhẹ bộ nhớ
        if stale >= settings["patience"]:  # Hết kiên nhẫn
            break  # dừng sớm
    result = dict(  # Kết quả cuối cùng
        contract=contract,  # điều kiện của lần chạy
        variant=variant,  # biến thể
        seed=seed,  # hạt giống
        best_ap=best_ap,  # điểm tốt nhất
        best_sha256=sha(best),  # mã băm checkpoint
        scores_sha256=sha(directory / "validation_logits.npy"),  # mã băm file điểm
    )
    atomic_json(done, result)  # Ghi file đánh dấu đã xong
    last.unlink(missing_ok=True)  # Xóa bản gần nhất
    del model, optimizer, scheduler, scaler  # Xóa các đối tượng lớn
    gc.collect()  # Dọn bộ nhớ
    if amp:  # Có GPU
        torch.cuda.empty_cache()  # giải phóng bộ nhớ GPU
    return result  # Trả về kết quả
