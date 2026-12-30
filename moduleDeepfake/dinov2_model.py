"""Loader for the selected DINOv2 ViT-B/14 + multi-scale block-DCT model.

The graph and custom layers match cell 5 of ``deepfake-final.ipynb``. TensorFlow,
Keras and KerasHub are imported lazily so metadata checks and API unit tests do
not need to initialize the large model runtime.
"""
from __future__ import annotations  # Cho phép viết gợi ý kiểu dữ liệu theo cú pháp mới

import hashlib  # hashlib: tính mã băm như SHA-256
import json  # json: đọc/ghi dữ liệu JSON
from pathlib import Path  # Path: xử lý đường dẫn file/thư mục
from typing import Any  # Any: gợi ý kiểu "bất kỳ"


def _custom_objects() -> dict[str, Any]:  # Khai báo các lớp mạng tự viết để Keras nạp được mô hình đã lưu
    import keras  # keras: xây dựng mạng nơ-ron
    import numpy as np  # numpy: tính toán trên mảng số
    import tensorflow as tf  # tensorflow: khung học sâu

    @keras.saving.register_keras_serializable(package="DeepfakeSelective")  # Đăng ký lớp để lưu/nạp được cùng mô hình
    class DINOV2ImageConverterCompat(keras.layers.Layer):  # Lớp đổi kích thước và chuẩn hóa ảnh, thay cho bản của KerasHub
        """TensorFlow-only equivalent of the checkpoint's image converter.

        KerasHub currently guards this image-only layer behind tensorflow-text,
        although the saved DINOv2 graph only needs resize/scale/offset ops. This
        implementation mirrors the serialized converter config so inference can
        also run in the project's native Windows environment.
        """

        def __init__(self, image_size=None, scale=None, offset=None,  # Nhận kích thước ảnh, hệ số nhân và hệ số cộng
                     interpolation="bilinear", antialias=False,  # Cách nội suy và khử răng cưa
                     crop_to_aspect_ratio=False, pad_to_aspect_ratio=False,  # Tùy chọn giữ tỉ lệ ảnh
                     bounding_box_format="yxyx", **kwargs):  # Dạng khung chữ nhật và các tham số khác
            super().__init__(**kwargs)  # Khởi tạo lớp cha
            self.image_size = tuple(int(value) for value in image_size) if image_size else None  # Kích thước ảnh cần đổi về
            self.scale = tuple(float(value) for value in scale) if isinstance(scale, (list, tuple)) else scale  # Hệ số nhân cho giá trị ảnh
            self.offset = tuple(float(value) for value in offset) if isinstance(offset, (list, tuple)) else offset  # Hệ số cộng cho giá trị ảnh
            self.interpolation = str(interpolation)  # Cách nội suy
            self.antialias = bool(antialias)  # Có khử răng cưa không
            self.crop_to_aspect_ratio = bool(crop_to_aspect_ratio)  # Có cắt để giữ tỉ lệ không
            self.pad_to_aspect_ratio = bool(pad_to_aspect_ratio)  # Có thêm viền để giữ tỉ lệ không
            self.bounding_box_format = bounding_box_format  # Dạng khung chữ nhật
            if self.crop_to_aspect_ratio or self.pad_to_aspect_ratio:  # Hai tùy chọn giữ tỉ lệ không được hỗ trợ
                raise ValueError("This checkpoint uses aspect-ratio-preserving options disabled.")  # bật lên thì báo lỗi

        def call(self, inputs):  # Xử lý ảnh khi chạy
            images = tf.cast(inputs, tf.float32)  # Đổi sang số thực
            if self.image_size is not None:  # Có yêu cầu đổi kích thước
                images = tf.image.resize(  # thì đổi kích thước ảnh
                    images, self.image_size, method=self.interpolation, antialias=self.antialias,  # theo cách nội suy đã chọn
                )
            if self.scale is not None:  # Có hệ số nhân
                images = images * tf.cast(self.scale, images.dtype)  # thì nhân
            if self.offset is not None:  # Có hệ số cộng
                images = images + tf.cast(self.offset, images.dtype)  # thì cộng
            return images  # Trả về ảnh đã chuẩn hóa

        def compute_output_shape(self, input_shape):  # Cho Keras biết kích thước đầu ra
            if self.image_size is None:  # Không đổi kích thước
                return input_shape  # thì giữ nguyên
            return (input_shape[0], self.image_size[0], self.image_size[1], input_shape[-1])  # Số ảnh, cao, rộng, số kênh

        def get_config(self):  # Các tham số cần lưu cùng mô hình
            return {  # Trả về dạng dict
                **super().get_config(),  # Tham số của lớp cha
                "image_size": list(self.image_size) if self.image_size is not None else None,  # Kích thước ảnh
                "scale": list(self.scale) if isinstance(self.scale, tuple) else self.scale,  # Hệ số nhân
                "offset": list(self.offset) if isinstance(self.offset, tuple) else self.offset,  # Hệ số cộng
                "interpolation": self.interpolation,  # Cách nội suy
                "antialias": self.antialias,  # Khử răng cưa
                "crop_to_aspect_ratio": self.crop_to_aspect_ratio,  # Cắt giữ tỉ lệ
                "pad_to_aspect_ratio": self.pad_to_aspect_ratio,  # Thêm viền giữ tỉ lệ
                "bounding_box_format": self.bounding_box_format,  # Dạng khung chữ nhật
            }

    @keras.saving.register_keras_serializable(package="DeepfakeSelective")  # Đăng ký lớp để lưu/nạp được
    class SpatialInput(keras.layers.Layer):  # Lớp chuẩn bị ảnh cho nhánh không gian (nhìn nội dung ảnh)
        def __init__(self, backbone_tag, **kwargs):  # Nhận tên mạng nền
            super().__init__(**kwargs)  # Khởi tạo lớp cha
            self.backbone_tag = str(backbone_tag)  # Lưu tên mạng nền

        def call(self, inputs):  # Xử lý ảnh khi chạy
            size = {"xception": 299, "resnet50": 224, "dinov2": 224}[self.backbone_tag]  # Chọn kích thước theo mạng nền
            pixels = tf.image.resize(tf.cast(inputs, tf.float32), [size, size], method="bilinear", antialias=True)  # Đổi kích thước ảnh
            if self.backbone_tag == "xception":  # Nếu là Xception
                return keras.applications.xception.preprocess_input(pixels)  # chuẩn hóa theo kiểu Xception
            if self.backbone_tag == "resnet50":  # Nếu là ResNet50
                return keras.applications.resnet50.preprocess_input(pixels)  # chuẩn hóa theo kiểu ResNet50
            return pixels  # DINOv2 tự chuẩn hóa ở lớp sau

        def get_config(self):  # Các tham số cần lưu
            return {**super().get_config(), "backbone_tag": self.backbone_tag}  # Thêm tên mạng nền

    @keras.saving.register_keras_serializable(package="DeepfakeSelective")  # Đăng ký lớp để lưu/nạp được
    class BlockDCT(keras.layers.Layer):  # Lớp DCT: đổi ảnh sang miền tần số theo từng khối nhỏ
        def __init__(self, block_size=8, **kwargs):  # block_size: cạnh của khối (8 hoặc 16 pixel)
            super().__init__(**kwargs)  # Khởi tạo lớp cha
            self.block_size = int(block_size)  # Lưu kích thước khối
            positions = np.arange(self.block_size, dtype=np.float32)  # Vị trí pixel trong khối: 0, 1, 2...
            frequencies = positions[:, None]  # Chỉ số tần số, xếp thành cột
            basis = np.sqrt(2.0 / self.block_size) * np.cos(  # Ma trận cơ sở DCT
                np.pi * (2.0 * positions + 1.0) * frequencies / (2.0 * self.block_size)  # theo công thức cos chuẩn
            )
            basis[0] /= np.sqrt(2.0)  # Dòng tần số 0 chia thêm căn 2 để chuẩn hóa
            self.basis = tf.constant(basis, dtype=tf.float32)  # Lưu thành hằng số TensorFlow

        def call(self, inputs):  # Biến đổi khi chạy
            gray = tf.image.rgb_to_grayscale(tf.cast(inputs, tf.float32) / 255.0)  # Đổi ảnh màu sang ảnh xám, giá trị 0-1
            shape = tf.shape(gray)  # Lấy kích thước ảnh
            pad_h = tf.math.floormod(-shape[1], self.block_size)  # Số dòng cần thêm để chia hết cho khối
            pad_w = tf.math.floormod(-shape[2], self.block_size)  # Số cột cần thêm
            gray = tf.pad(gray, [[0, 0], [0, pad_h], [0, pad_w], [0, 0]], mode="REFLECT")  # Thêm viền bằng cách soi gương
            patches = tf.image.extract_patches(  # Cắt ảnh thành các khối
                gray, sizes=[1, self.block_size, self.block_size, 1],  # kích thước mỗi khối
                strides=[1, self.block_size, self.block_size, 1], rates=[1, 1, 1, 1], padding="VALID",  # các khối không chồng lên nhau
            )
            shape = tf.shape(patches)  # Kích thước sau khi cắt
            blocks = tf.reshape(patches, [shape[0], shape[1], shape[2], self.block_size, self.block_size])  # Xếp mỗi khối thành ma trận vuông
            coefficients = tf.matmul(tf.matmul(self.basis, blocks), self.basis, transpose_b=True)  # DCT hai chiều: C x khối x C chuyển vị
            return tf.reshape(coefficients, shape)  # Trải mỗi khối thành một dãy hệ số

        def compute_output_shape(self, input_shape):  # Cho Keras biết kích thước đầu ra
            height = None if input_shape[1] is None else (input_shape[1] + self.block_size - 1) // self.block_size  # Số khối theo chiều cao
            width = None if input_shape[2] is None else (input_shape[2] + self.block_size - 1) // self.block_size  # Số khối theo chiều rộng
            return (input_shape[0], height, width, self.block_size ** 2)  # Mỗi khối cho block_size x block_size hệ số

        def get_config(self):  # Các tham số cần lưu
            return {**super().get_config(), "block_size": self.block_size}  # Thêm kích thước khối

    @keras.saving.register_keras_serializable(package="DeepfakeSelective")  # Đăng ký lớp để lưu/nạp được
    class FrequencyMap(keras.layers.Layer):  # Lớp gom hệ số DCT thành ba dải tần: thấp, trung, cao
        def __init__(self, block_size=8, log_scale=16.0, **kwargs):  # Nhận kích thước khối và hệ số log
            super().__init__(**kwargs)  # Khởi tạo lớp cha
            self.block_size = int(block_size)  # Lưu kích thước khối
            self.log_scale = float(log_scale)  # Lưu hệ số log
            vertical, horizontal = np.meshgrid(  # Tạo bảng tần số dọc và ngang
                np.arange(self.block_size), np.arange(self.block_size), indexing="ij"  # cho mọi vị trí trong khối
            )
            radius = ((vertical + horizontal) / (2.0 * (self.block_size - 1))).reshape(-1)  # Độ cao tần số, chuẩn hóa về 0-1
            masks = [(radius > 0) & (radius <= 0.25), (radius > 0.25) & (radius <= 0.5), radius > 0.5]  # Ba dải: đến 0.25, đến 0.5, trên 0.5
            self.band_matrix = tf.constant(  # Ma trận gom hệ số theo dải
                np.stack([mask / max(mask.sum(), 1) for mask in masks], axis=1), dtype=tf.float32  # lấy trung bình trong mỗi dải
            )

        def call(self, inputs):  # Tính khi chạy
            magnitude = tf.math.log1p(self.log_scale * tf.abs(tf.cast(inputs, tf.float32)))  # Lấy log độ lớn hệ số để thu hẹp khoảng giá trị
            bands = tf.matmul(magnitude, self.band_matrix)  # Năng lượng trung bình của từng dải
            return tf.concat([magnitude[..., 1:], bands], axis=-1)  # Ghép các hệ số (bỏ hệ số trung bình) với ba dải

        def get_config(self):  # Các tham số cần lưu
            return {**super().get_config(), "block_size": self.block_size, "log_scale": self.log_scale}  # Thêm kích thước khối và hệ số log

    @keras.saving.register_keras_serializable(package="DeepfakeSelective")  # Đăng ký lớp để lưu/nạp được
    class BandQuality(keras.layers.Layer):  # Lớp tóm tắt năng lượng các dải tần
        def call(self, inputs):  # Tính khi chạy
            bands = tf.cast(inputs[..., -3:], tf.float32)  # Lấy ba kênh cuối: ba dải tần
            mean, variance = tf.nn.moments(bands, axes=[1, 2])  # Trung bình và phương sai trên toàn ảnh
            return tf.concat([mean, tf.sqrt(variance + 1e-6)], axis=-1)  # Ghép trung bình và độ lệch chuẩn

    @keras.saving.register_keras_serializable(package="DeepfakeSelective")  # Đăng ký lớp để lưu/nạp được
    class ImageQuality(keras.layers.Layer):  # Lớp đo chất lượng ảnh (sáng, nét, cháy sáng)
        def call(self, inputs):  # Tính khi chạy
            pixels = tf.cast(inputs, tf.float32) / 255.0  # Đưa giá trị pixel về 0-1
            gray = tf.image.rgb_to_grayscale(pixels)  # Đổi sang ảnh xám
            edges = tf.image.sobel_edges(gray)  # Tìm cạnh bằng bộ lọc Sobel
            edge_mag = tf.sqrt(tf.reduce_sum(tf.square(edges), axis=-1) + 1e-8)  # Độ mạnh của cạnh
            gray_mean, gray_var = tf.nn.moments(gray, axes=[1, 2, 3])  # Trung bình và phương sai độ sáng
            edge_mean, edge_var = tf.nn.moments(edge_mag, axes=[1, 2, 3])  # Trung bình và phương sai độ mạnh cạnh
            clipped = tf.reduce_mean(tf.cast((pixels < 0.01) | (pixels > 0.99), tf.float32), axis=[1, 2, 3])  # Tỉ lệ pixel quá tối hoặc quá sáng
            return tf.stack([  # Ghép thành 5 con số
                gray_mean, tf.sqrt(gray_var + 1e-6), edge_mean,  # độ sáng, độ tương phản, độ nét trung bình
                tf.sqrt(edge_var + 1e-6), clipped,  # độ biến thiên của cạnh, tỉ lệ cháy sáng
            ], axis=-1)  # ghép theo chiều cuối (chiều đặc trưng)

    @keras.saving.register_keras_serializable(package="DeepfakeSelective")  # Đăng ký lớp để lưu/nạp được
    class ProbabilityToLogit(keras.layers.Layer):  # Lớp đổi xác suất về logit
        def call(self, inputs):  # Tính khi chạy
            probability = tf.clip_by_value(tf.cast(inputs, tf.float32), 1e-6, 1.0 - 1e-6)  # Chặn xác suất để không chia cho 0
            return tf.math.log(probability / (1.0 - probability))  # Công thức logit = log(p / (1 - p))

    return {  # Bảng tên lớp -> lớp, dùng khi nạp mô hình
        "DeepfakeSelective>SpatialInput": SpatialInput,  # Tên đầy đủ kèm tên gói
        "DeepfakeSelective>BlockDCT": BlockDCT,  # Lớp DCT
        "DeepfakeSelective>FrequencyMap": FrequencyMap,  # Lớp gom dải tần
        "DeepfakeSelective>BandQuality": BandQuality,  # Lớp tóm tắt dải tần
        "DeepfakeSelective>ImageQuality": ImageQuality,  # Lớp đo chất lượng ảnh
        "DeepfakeSelective>ProbabilityToLogit": ProbabilityToLogit,  # Lớp đổi sang logit
        "SpatialInput": SpatialInput,  # Tên ngắn của các lớp trên
        "BlockDCT": BlockDCT,  # Lớp DCT
        "FrequencyMap": FrequencyMap,  # Lớp gom dải tần
        "BandQuality": BandQuality,  # Lớp tóm tắt dải tần
        "ImageQuality": ImageQuality,  # Lớp đo chất lượng ảnh
        "ProbabilityToLogit": ProbabilityToLogit,  # Lớp đổi sang logit
        # The saved DINOv2 preset uses this image-only layer. The compatibility
        # implementation avoids KerasHub's unrelated tensorflow-text guard.
        "keras_hub>DINOV2ImageConverter": DINOV2ImageConverterCompat,  # Lớp chuẩn hóa ảnh của DINOv2, dùng bản thay thế
        "DINOV2ImageConverter": DINOV2ImageConverterCompat,  # Tên ngắn của lớp đó
    }


def _sha256(path: Path) -> str:  # Tính mã băm SHA-256 của file
    digest = hashlib.sha256()  # Tạo bộ tính mã băm
    with path.open("rb") as stream:  # Mở file dạng nhị phân
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):  # Đọc từng khối 1 MB
            digest.update(chunk)  # đưa vào bộ tính
    return digest.hexdigest()  # Trả về mã băm


def load_dinov2_checkpoint(path: str | Path):  # Nạp mô hình DINOv2 đã huấn luyện
    """Load the trained model and build Grad-CAM for its frequency feature map."""  # Mô tả hàm: nạp mô hình và dựng phần vẽ Grad-CAM
    checkpoint = Path(path).expanduser().resolve()  # Đường dẫn đầy đủ của file mô hình
    if not checkpoint.is_file():  # Không có file
        raise FileNotFoundError(f"DINOv2 checkpoint not found: {checkpoint}")  # báo lỗi

    provenance_path = checkpoint.with_suffix(".json")  # File .json đi kèm ghi nguồn gốc mô hình
    provenance = {}  # provenance: thông tin nguồn gốc
    if provenance_path.is_file():  # Nếu có file này
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))  # đọc thông tin
        expected = provenance.get("checkpoint_sha256")  # Mã băm đúng của mô hình
        if expected:  # Có khai báo mã băm
            actual = _sha256(checkpoint)  # tính mã băm thực tế
            if actual.casefold() != str(expected).casefold():  # Hai mã khác nhau
                raise ValueError("DINOv2 checkpoint SHA-256 does not match its provenance file.")  # báo lỗi: file có thể bị hỏng hoặc bị thay
            provenance["verified_sha256"] = actual  # Lưu mã băm đã kiểm tra

    # Import KerasHub first so its serialized DINOv2 converter/backbone classes
    # are registered before Keras reconstructs the .keras archive.
    import keras  # keras: xây dựng mạng nơ-ron
    import keras_hub  # noqa: F401

    custom_objects = _custom_objects()  # Lấy các lớp tự viết
    converter_key = "keras_hub>DINOV2ImageConverter"  # Tên lớp chuẩn hóa ảnh của DINOv2
    global_objects = keras.saving.get_custom_objects()  # Bảng lớp đã đăng ký toàn cục
    previous_converter = global_objects.get(converter_key)  # Giữ lại lớp gốc để trả về sau
    # Keras may resolve an already registered KerasHub class ahead of the
    # custom_objects mapping. Temporarily override that registry entry while
    # deserializing; the compatibility layer implements the saved image ops.
    global_objects[converter_key] = custom_objects[converter_key]  # Tạm thay bằng lớp của dự án
    try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
        model = keras.models.load_model(  # Nạp mô hình từ file
            str(checkpoint), custom_objects=custom_objects, compile=False, safe_mode=True,  # không cần phần huấn luyện, bật chế độ an toàn
        )
    finally:  # Luôn chạy dù có lỗi hay không
        if previous_converter is None:  # Trước đó không có lớp gốc
            global_objects.pop(converter_key, None)  # thì xóa lớp tạm
        else:  # Trường hợp còn lại
            global_objects[converter_key] = previous_converter  # ngược lại trả lớp gốc về chỗ cũ
    input_shape = model.input_shape  # Kích thước đầu vào của mô hình
    if tuple(input_shape) != (None, 380, 380, 3):  # Phải là ảnh 380x380, 3 kênh màu
        raise ValueError(f"Unexpected DINOv2 input shape: {input_shape!r}; expected (None, 380, 380, 3).")  # sai thì báo lỗi
    if not isinstance(model.output, dict) or "fused" not in model.output:  # Đầu ra phải có mục "fused"
        raise ValueError("DINOv2 checkpoint must expose the fused output dictionary key.")  # sai thì báo lỗi

    gradcam_model = None  # Mô hình phụ để vẽ Grad-CAM
    gradcam_error = None  # Lỗi khi dựng mô hình phụ
    try:  # Thử chạy khối lệnh bên dưới, có lỗi thì chuyển sang except
        # The serialized DINOv2 nested Functional runs in the full graph but
        # cannot be safely detached as a standalone Keras submodel in this
        # checkpoint. The frequency branch exposes a connected 12x12 map and
        # contributes directly to the same fused output, so use that for Grad-CAM.
        frequency_map = model.get_layer("dct8_context").output  # Bản đồ đặc trưng của nhánh DCT-8
        fused_output = model.get_layer("fused").output  # Đầu ra đã hợp nhất
        gradcam_model = keras.Model(model.inputs, [frequency_map, fused_output], name="dct_frequency_gradcam")  # Mô hình phụ trả về cả hai
    except Exception as error:  # Không dựng được
        gradcam_error = str(error)[:220]  # ghi lại lý do, mô hình chính vẫn dùng được
    return model, gradcam_model, provenance, gradcam_error  # Trả về mô hình, mô hình phụ, nguồn gốc và lỗi
