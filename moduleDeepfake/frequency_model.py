"""Inference-only builder for the selected Xception + block-DCT checkpoint.

The layer math and graph below mirror ``notebooks/frequency_v2_core.py``
(``block-dct-gated-residual-v2.1``).  Keeping this small copy beside the
weights lets the extension backend load the selected .weights.h5 file without
depending on the training notebook being on PYTHONPATH.
"""
from __future__ import annotations  # Cho phép viết gợi ý kiểu dữ liệu theo cú pháp mới

import numpy as np  # numpy: tính toán trên mảng số
import tensorflow as tf  # tensorflow: khung học sâu
import keras  # keras: xây dựng mạng nơ-ron


BACKBONE_SIZE = 299  # Kích thước ảnh cho Xception
CROP_SIZE = 380  # Kích thước ảnh khuôn mặt đầu vào
PROJECTION_DIM = 256  # Số chiều của mỗi nhánh sau khi chiếu


@keras.saving.register_keras_serializable(package="FrequencyV2")  # Đăng ký lớp để lưu/nạp được cùng mô hình
class SpatialInput(keras.layers.Layer):  # Lớp chuẩn bị ảnh cho nhánh không gian
    def call(self, inputs):  # Xử lý ảnh khi chạy
        resized = tf.image.resize(tf.cast(inputs, tf.float32), [BACKBONE_SIZE, BACKBONE_SIZE], method="bilinear")  # Đổi ảnh về 299x299
        return keras.applications.xception.preprocess_input(resized)  # Chuẩn hóa theo kiểu Xception


@keras.saving.register_keras_serializable(package="FrequencyV2")  # Đăng ký lớp để lưu/nạp được
class BlockDCT(keras.layers.Layer):  # Lớp DCT: đổi ảnh sang miền tần số theo từng khối nhỏ
    def __init__(self, block_size=8, **kwargs):  # block_size: cạnh của khối
        super().__init__(**kwargs)  # Khởi tạo lớp cha
        self.block_size = int(block_size)  # Lưu kích thước khối
        positions = np.arange(self.block_size, dtype=np.float32)  # Vị trí pixel trong khối
        frequencies = positions[:, None]  # Chỉ số tần số, xếp thành cột
        basis = np.sqrt(2.0 / self.block_size) * np.cos(  # Ma trận cơ sở DCT
            np.pi * (2.0 * positions + 1.0) * frequencies / (2.0 * self.block_size)  # theo công thức cos chuẩn
        )
        basis[0] /= np.sqrt(2.0)  # Dòng tần số 0 chia thêm căn 2 để chuẩn hóa
        self.basis = tf.constant(basis, dtype=tf.float32)  # Lưu thành hằng số TensorFlow

    def call(self, inputs):  # Biến đổi khi chạy
        luminance = tf.image.rgb_to_grayscale(tf.cast(inputs, tf.float32) / 255.0)  # Đổi ảnh màu sang ảnh xám, giá trị 0-1
        shape = tf.shape(luminance)  # Lấy kích thước ảnh
        pad_height = tf.math.floormod(-shape[1], self.block_size)  # Số dòng cần thêm để chia hết cho khối
        pad_width = tf.math.floormod(-shape[2], self.block_size)  # Số cột cần thêm
        luminance = tf.pad(luminance, [[0, 0], [0, pad_height], [0, pad_width], [0, 0]], mode="REFLECT")  # Thêm viền bằng cách soi gương
        patches = tf.image.extract_patches(  # Cắt ảnh thành các khối
            luminance, sizes=[1, self.block_size, self.block_size, 1],  # kích thước mỗi khối
            strides=[1, self.block_size, self.block_size, 1], rates=[1, 1, 1, 1], padding="VALID",  # các khối không chồng lên nhau
        )
        patch_shape = tf.shape(patches)  # Kích thước sau khi cắt
        blocks = tf.reshape(patches, [patch_shape[0], patch_shape[1], patch_shape[2], self.block_size, self.block_size])  # Xếp mỗi khối thành ma trận vuông
        coefficients = tf.matmul(tf.matmul(self.basis, blocks), self.basis, transpose_b=True)  # DCT hai chiều: C x khối x C chuyển vị
        return tf.reshape(coefficients, patch_shape)  # Trải mỗi khối thành một dãy hệ số

    def compute_output_shape(self, input_shape):  # Cho Keras biết kích thước đầu ra
        height = None if input_shape[1] is None else (input_shape[1] + self.block_size - 1) // self.block_size  # Số khối theo chiều cao
        width = None if input_shape[2] is None else (input_shape[2] + self.block_size - 1) // self.block_size  # Số khối theo chiều rộng
        return (input_shape[0], height, width, self.block_size ** 2)  # Mỗi khối cho block_size x block_size hệ số

    def get_config(self):  # Các tham số cần lưu
        return {**super().get_config(), "block_size": self.block_size}  # Thêm kích thước khối


@keras.saving.register_keras_serializable(package="FrequencyV2")  # Đăng ký lớp để lưu/nạp được
class FrequencyBands(keras.layers.Layer):  # Lớp gom hệ số DCT thành ba dải tần: thấp, trung, cao
    def __init__(self, block_size=8, log_scale=16.0, **kwargs):  # Nhận kích thước khối và hệ số log
        super().__init__(**kwargs)  # Khởi tạo lớp cha
        self.block_size = int(block_size)  # Lưu kích thước khối
        self.log_scale = float(log_scale)  # Lưu hệ số log
        vertical, horizontal = np.meshgrid(np.arange(block_size), np.arange(block_size), indexing="ij")  # Tạo bảng tần số dọc và ngang
        radius = ((vertical + horizontal) / (2.0 * (block_size - 1))).reshape(-1)  # Độ cao tần số, chuẩn hóa về 0-1
        masks = [(radius > 0) & (radius <= 0.25), (radius > 0.25) & (radius <= 0.5), radius > 0.5]  # Ba dải: đến 0.25, đến 0.5, trên 0.5
        self.band_matrix = tf.constant(np.stack([mask / mask.sum() for mask in masks], axis=1), tf.float32)  # Ma trận lấy trung bình trong mỗi dải

    def call(self, inputs):  # Tính khi chạy
        magnitude = tf.math.log1p(self.log_scale * tf.abs(tf.cast(inputs, tf.float32)))  # Lấy log độ lớn hệ số để thu hẹp khoảng giá trị
        band_energy = tf.matmul(magnitude, self.band_matrix)  # Năng lượng trung bình của từng dải
        return tf.concat([magnitude[..., 1:], band_energy], axis=-1)  # Ghép các hệ số (bỏ hệ số trung bình) với ba dải

    def get_config(self):  # Các tham số cần lưu
        return {**super().get_config(), "block_size": self.block_size, "log_scale": self.log_scale}  # Thêm kích thước khối và hệ số log


def _build_baseline():  # Dựng mô hình Xception gốc (chưa có nhánh tần số)
    inputs = keras.Input((BACKBONE_SIZE, BACKBONE_SIZE, 3), name="rgb_0_255")  # Đầu vào ảnh 299x299
    augmentation = keras.Sequential([  # Khối tăng cường dữ liệu
        keras.layers.RandomFlip("horizontal"), keras.layers.RandomRotation(0.025), keras.layers.RandomZoom(0.06),  # lật ngang, xoay nhẹ, phóng nhẹ
    ], name="train_augmentation")  # Tên khối
    features = keras.applications.xception.preprocess_input(augmentation(inputs))  # Tăng cường rồi chuẩn hóa ảnh
    backbone = keras.applications.Xception(include_top=False, weights=None,  # Thân mạng Xception, bỏ lớp phân loại gốc
                                           input_shape=(BACKBONE_SIZE, BACKBONE_SIZE, 3))  # kích thước đầu vào
    backbone.trainable = False  # Đóng băng thân mạng
    features = backbone(features, training=False)  # Trích đặc trưng
    features = keras.layers.GlobalAveragePooling2D()(features)  # Lấy trung bình mỗi bản đồ đặc trưng thành một số
    features = keras.layers.Dropout(0.35)(features)  # Dropout 35% chống học vẹt
    outputs = keras.layers.Dense(1, activation="sigmoid", dtype="float32")(features)  # Lớp cuối: xác suất là giả
    model = keras.Model(inputs, outputs, name="xception")  # Ghép thành mô hình
    model._deepfake_backbone = backbone  # Giữ lại thân mạng để dùng tiếp
    return model  # Trả về mô hình


def build_selected_model(weights_path: str):  # Dựng mô hình hai nhánh và nạp trọng số
    """Build the selected graph and load its complete trained checkpoint."""  # Mô tả hàm: dựng đúng kiến trúc rồi nạp toàn bộ checkpoint
    baseline = _build_baseline()  # Dựng mô hình gốc
    inputs = keras.Input((CROP_SIZE, CROP_SIZE, 3), name="cached_rgb_0_255")  # Đầu vào ảnh mặt 380x380
    backbone = baseline._deepfake_backbone  # Lấy thân mạng Xception
    backbone.trainable = False  # Đóng băng thân mạng
    spatial_map = backbone(SpatialInput(name="spatial_input")(inputs), training=False)  # Nhánh không gian: bản đồ đặc trưng của ảnh
    spatial_vector = keras.layers.GlobalAveragePooling2D(name="spatial_pool")(spatial_map)  # Rút thành một vector
    base_logit_layer = keras.layers.Dense(1, dtype="float32", trainable=False, name="baseline_logit")  # Lớp tính điểm của mô hình gốc, giữ cố định
    base_logit = base_logit_layer(spatial_vector)  # Điểm (logit) của mô hình gốc
    spatial = keras.layers.Dense(PROJECTION_DIM, activation="gelu", name="spatial_projection")(spatial_vector)  # Chiếu vector không gian về 256 chiều
    spatial = keras.layers.LayerNormalization(name="spatial_norm")(spatial)  # Chuẩn hóa
    frequency_vectors = []  # Danh sách vector của nhánh tần số
    for block_size in [8, 16]:  # Hai kích thước khối: 8 và 16
        prefix = f"dct{block_size}"  # Tiền tố đặt tên lớp
        coefficients = BlockDCT(block_size, name=f"{prefix}_coefficients")(inputs)  # Tính hệ số DCT
        features = FrequencyBands(block_size, name=f"{prefix}_bands")(coefficients)  # Gom theo dải tần
        energies = keras.layers.GlobalAveragePooling2D(name=f"{prefix}_statistics")(features)  # Thống kê năng lượng trên toàn ảnh
        features = keras.layers.Conv2D(32, 1, activation="gelu", name=f"{prefix}_mix")(features)  # Trộn các kênh bằng tích chập 1x1
        features = keras.layers.Conv2D(48, 3, strides=2, padding="same", activation="gelu", name=f"{prefix}_local")(features)  # Tích chập 3x3, thu nhỏ một nửa: nét cục bộ
        features = keras.layers.Conv2D(64, 3, strides=2, padding="same", activation="gelu", name=f"{prefix}_context")(features)  # Tích chập 3x3, thu nhỏ tiếp: vùng rộng hơn
        frequency_vectors.extend([keras.layers.GlobalAveragePooling2D(name=f"{prefix}_pool")(features), energies])  # Lưu vector đặc trưng và thống kê
    frequency = keras.layers.Concatenate(name="frequency_features")(frequency_vectors)  # Ghép đặc trưng tần số của cả hai kích thước khối
    frequency = keras.layers.Dense(PROJECTION_DIM, activation="gelu", name="frequency_projection")(frequency)  # Chiếu về 256 chiều
    frequency = keras.layers.LayerNormalization(name="frequency_norm")(frequency)  # Chuẩn hóa
    gate_input = keras.layers.Concatenate(name="gate_input")([spatial, frequency])  # Ghép hai nhánh để tính cổng
    gate = keras.layers.Dense(PROJECTION_DIM, activation="sigmoid", name="frequency_gate")(gate_input)  # Cổng 0-1: quyết định lấy bao nhiêu từ nhánh tần số
    difference = keras.layers.Subtract()([frequency, spatial])  # Phần khác nhau giữa hai nhánh
    mixed = keras.layers.Add(name="gated_features")([spatial, keras.layers.Multiply()([gate, difference])])  # Trộn: không gian + cổng x (tần số - không gian)
    auxiliary = keras.layers.Dense(1, activation="sigmoid", dtype="float32", name="frequency")(frequency)  # Đầu ra phụ chỉ từ nhánh tần số
    mixed = keras.layers.Dropout(0.2, name="residual_dropout")(mixed)  # Dropout 20%
    correction = keras.layers.Dense(1, kernel_initializer="zeros", bias_initializer="zeros",  # Phần điều chỉnh điểm, khởi tạo bằng 0
                                    dtype="float32", name="residual_logit")(mixed)  # để ban đầu mô hình giống hệt bản gốc
    logits = keras.layers.Add(name="fused_logit")([base_logit, correction])  # Điểm cuối = điểm gốc + phần điều chỉnh
    fused = keras.layers.Activation("sigmoid", dtype="float32", name="fused")(logits)  # Đổi sang xác suất 0-1
    model = keras.Model(inputs, {"fused": fused, "frequency": auxiliary}, name="xception_frequency_v2")  # Mô hình có hai đầu ra: hợp nhất và tần số
    base_logit_layer.set_weights(baseline.layers[-1].get_weights())  # Chép trọng số lớp cuối từ mô hình gốc
    model.load_weights(str(weights_path))  # Nạp toàn bộ trọng số đã huấn luyện
    model._gradcam_model = keras.Model(inputs, [spatial_map, fused], name="xception_frequency_v2_gradcam")  # Mô hình phụ để vẽ Grad-CAM từ nhánh không gian
    return model  # Trả về mô hình
