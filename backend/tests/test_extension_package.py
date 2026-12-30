"""Validate the unpacked extension's local files and JavaScript syntax."""  # Mô tả file: kiểm tra các file của extension và cú pháp JavaScript
from __future__ import annotations  # Cho phép viết gợi ý kiểu dữ liệu theo cú pháp mới

import json  # json: đọc/ghi dữ liệu JSON
import shutil  # shutil: sao chép/xóa file và thư mục
import subprocess  # subprocess: chạy chương trình bên ngoài
import unittest  # unittest: khung kiểm thử có sẵn của Python
from html.parser import HTMLParser  # HTMLParser: đọc HTML
from pathlib import Path  # Path: xử lý đường dẫn file/thư mục
from urllib.parse import urlsplit  # urlsplit: tách URL thành từng phần


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]  # Thư mục gốc dự án
EXTENSION_ROOT = REPOSITORY_ROOT / "extension"  # Thư mục extension


class ReferencedAssets(HTMLParser):  # Gom các file mà HTML tham chiếu tới
    def __init__(self):  # Hàm khởi tạo đối tượng
        super().__init__()  # Gọi hàm khởi tạo của lớp cha
        self.paths: list[str] = []  # paths: danh sách đường dẫn

    def handle_starttag(self, tag, attrs):  # Gặp thẻ mở
        attributes = dict(attrs)  # Đổi thuộc tính sang dict
        for name in ("src", "href"):  # Hai thuộc tính chứa đường dẫn
            value = attributes.get(name)  # Lấy giá trị
            if value:  # Nếu có
                self.paths.append(value)  # thì lưu lại


class ExtensionPackageTests(unittest.TestCase):  # Nhóm test gói extension
    def test_manifest_references_existing_extension_files(self):  # Test: mọi file khai báo trong manifest phải tồn tại
        manifest_path = EXTENSION_ROOT / "manifest.json"  # Đường dẫn manifest.json
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))  # Đọc manifest
        self.assertEqual(manifest["manifest_version"], 3)  # Phải là Manifest V3

        referenced = [manifest["action"]["default_popup"], manifest["background"]["service_worker"]]  # File popup và service worker
        referenced.extend(manifest.get("icons", {}).values())  # Thêm các biểu tượng
        for entry in manifest.get("content_scripts", []):  # Duyệt các content script
            referenced.extend(entry.get("js", []))  # Thêm file JS
            referenced.extend(entry.get("css", []))  # Thêm file CSS
        for relative_path in referenced:  # Duyệt từng file
            with self.subTest(path=relative_path):  # Tách riêng để biết file nào thiếu
                self.assertTrue((EXTENSION_ROOT / relative_path).is_file(), relative_path)  # File phải tồn tại

    def test_popup_local_scripts_and_styles_resolve_from_popup_directory(self):  # Test: file mà popup.html dùng phải tồn tại
        popup = EXTENSION_ROOT / "popup" / "popup.html"  # Đường dẫn popup.html
        parser = ReferencedAssets()  # Bộ đọc HTML
        parser.feed(popup.read_text(encoding="utf-8"))  # Đưa HTML vào
        for value in parser.paths:  # Duyệt từng đường dẫn
            parsed = urlsplit(value)  # Tách URL
            if parsed.scheme or value.startswith("#"):  # Link ngoài hoặc link nội bộ trang
                continue  # thì bỏ qua
            target = (popup.parent / parsed.path).resolve()  # Đường dẫn đầy đủ
            with self.subTest(reference=value):  # Tách riêng để biết file nào thiếu
                self.assertTrue(target.is_file(), f"Popup references missing local asset: {target}")  # File phải tồn tại

    def test_client_runtime_assets_exist(self):  # Test: đủ file để tìm khuôn mặt ngay trên trình duyệt
        required = [  # Các file bắt buộc
            "vendor/ort/ort.min.js",  # Thư viện ONNX Runtime
            "vendor/ort/ort-wasm-simd-threaded.wasm",  # Phần WebAssembly của thư viện
            "vendor/face_detection_yunet_2026may.onnx",  # Mô hình tìm khuôn mặt YuNet
        ]
        for relative_path in required:  # Duyệt từng file
            with self.subTest(path=relative_path):  # Tách riêng để biết file nào thiếu
                self.assertTrue((EXTENSION_ROOT / relative_path).is_file(), relative_path)  # File phải tồn tại

    @unittest.skipUnless(shutil.which("node"), "Node.js is not installed; skipped JS parser checks.")  # Bỏ qua nếu máy không có Node.js
    def test_extension_javascript_parses(self):  # Test: các file JS đúng cú pháp
        scripts = [  # Danh sách file
            EXTENSION_ROOT / "background" / "service_worker.js",  # Phần chạy nền
            EXTENSION_ROOT / "content" / "content_script.js",  # Phần chạy trong trang
            EXTENSION_ROOT / "popup" / "popup.js",  # Phần popup
        ]
        for script in scripts:  # Duyệt từng file
            with self.subTest(script=script.name):  # Tách riêng để biết file nào sai
                result = subprocess.run(["node", "--check", str(script)], capture_output=True, text=True)  # Nhờ Node kiểm tra cú pháp
                self.assertEqual(result.returncode, 0, result.stderr)  # Phải không có lỗi

    @unittest.skipUnless(shutil.which("node"), "Node.js is not installed; skipped relation-graph JS behavior checks.")  # Bỏ qua nếu máy không có Node.js
    def test_relation_graph_badge_and_banner_behavior(self):  # Test: huy hiệu và cảnh báo theo kết quả kết hợp (đoạn JS nằm trong chuỗi bên dưới)
        script = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const extRoot = process.argv[1];
const sw = require(path.join(extRoot, 'background', 'service_worker.js'));

assert.equal(sw.getBadgeSpecFromFusionState({
  fusionStatus: 'COMPLETED',
  multimodalDecision: 'STRUCTURAL_CONVERGENCE',
}).text, '?');
assert.equal(sw.getBadgeSpecFromFusionState({
  fusionStatus: 'COMPLETED',
  multimodalDecision: 'REVIEW_RELATIONAL_SUPPORT',
}).text, '?');
assert.equal(sw.getBadgeSpecFromFusionState({
  fusionStatus: 'COMPLETED',
  multimodalDecision: 'NO_CONVERGING_EVIDENCE',
}).text, '✓');
assert.equal(sw.getBadgeSpecFromFusionState({
  fusionStatus: 'PARTIAL',
  multimodalDecision: 'NO_CONVERGING_EVIDENCE',
}), null);
const sentMessages = [];
const popupCode = fs.readFileSync(path.join(extRoot, 'popup', 'popup.js'), 'utf8');
const context = {
  URL,
  console,
  chrome: {
    tabs: {
      sendMessage: async (tabId, payload) => {
        sentMessages.push({ tabId, payload });
      },
    },
  },
  document: {
    addEventListener: () => {},
    querySelector: () => null,
    getElementById: () => null,
  },
  window: { addEventListener: () => {}, location: { search: '' } },
  URLSearchParams,
};
vm.runInNewContext(popupCode, context);

assert.equal(context.getRelationGraphDecision({
  status: 'COMPLETED',
  multimodal_fusion: { decision: 'STRUCTURAL_CONVERGENCE' },
}).bannerLevel, 'warning');
assert.equal(context.getRelationGraphDecision({
  status: 'COMPLETED',
  multimodal_fusion: { decision: 'REVIEW_RELATIONAL_SUPPORT' },
}).shouldWarnPage, false);
assert.equal(context.getRelationGraphDecision({
  status: 'PARTIAL',
  multimodal_fusion: { decision: 'NO_CONVERGING_EVIDENCE' },
}), null);

context.syncPageWarningBanner(
  7,
  'https://example.test/login',
  { status: 'COMPLETED', overall_score: 55, score_type: 'CALIBRATED_PROBABILITY' },
  {
    status: 'COMPLETED',
    multimodal_fusion: { decision: 'STRUCTURAL_CONVERGENCE' },
  },
);
assert.equal(sentMessages.at(-1).payload.action, 'showWarningBanner');
assert.equal(sentMessages.at(-1).payload.payload.level, 'warning');


context.syncPageWarningBanner(
  7,
  'https://example.test/safe',
  { status: 'COMPLETED', overall_score: 10, score_type: 'CALIBRATED_PROBABILITY' },
  {
    status: 'COMPLETED',
    multimodal_fusion: { decision: 'NO_CONVERGING_EVIDENCE' },
  },
);
assert.equal(sentMessages.at(-1).payload.action, 'hideWarningBanner');

assert.equal(sw.getBadgeSpecFromFusionState({
  phishingDecision: 'PHISHING_SIGNAL',
}).text, '?');

const ranked = context.selectImagesForScan([
  { id: 'img_0', type: 'image', src: 'https://a.test/icon.png', width: 52, height: 52, direct_action_link: false },
  { id: 'img_1', type: 'image', src: 'https://a.test/hero.jpg', width: 320, height: 320, direct_action_link: true, context_source: 'FIGCAPTION' },
], 1);
assert.equal(ranked.length, 1);
assert.equal(ranked[0].id, 'img_1');

context.syncPageWarningBanner(
  7,
  'https://vn-scam.example/',
  {
    status: 'COMPLETED',
    classification: 'PHISHING',
    overall_score: 91,
    score_type: 'MODEL_SCORE_UNCALIBRATED',
    model_predictions: [
      { model_name: 'tfidf_full', status: 'COMPLETED', classification: 'LEGITIMATE', score: 35, score_type: 'CALIBRATED_PROBABILITY' },
      { model_name: 'tfidf_full_vn_6x', status: 'COMPLETED', classification: 'PHISHING', score: 91, score_type: 'CALIBRATED_PROBABILITY' },
    ],
  },
  null,
);
assert.equal(sentMessages.at(-1).payload.action, 'showWarningBanner');
assert.equal(sentMessages.at(-1).payload.payload.level, 'danger');
"""
        result = subprocess.run(  # Chạy đoạn JS bằng Node
            ["node", "-e", script, str(EXTENSION_ROOT)],  # đưa vào đoạn mã và thư mục extension
            capture_output=True,  # Giữ lại nội dung in ra
            text=True,  # Lấy kết quả dạng chữ
        )
        self.assertEqual(result.returncode, 0, f"stdout={result.stdout}\nstderr={result.stderr}")  # Phải chạy không lỗi

    def test_content_script_excludes_nav_semantic_container_and_tracks_video_id(self):  # Test: content script bỏ qua thanh điều hướng và có mã video
        src = (EXTENSION_ROOT / "content" / "content_script.js").read_text(encoding="utf-8")  # Đọc mã nguồn
        self.assertIn("aiwebVidId", src)  # Phải có biến mã video
        self.assertIn("!rawSemantic.closest('nav')", src)  # Phải loại khối nằm trong thẻ nav
        self.assertIn("isMeaningfulAltText", src)  # Phải có hàm kiểm tra alt có ý nghĩa

    def test_remote_confirmation_background_scan_and_scanner_contract(self):  # Test: hỏi xác nhận khi gửi dữ liệu ra máy chủ ngoài
        popup_src = (EXTENSION_ROOT / "popup" / "popup.js").read_text(encoding="utf-8")  # Đọc mã popup
        sw_src = (EXTENSION_ROOT / "background" / "service_worker.js").read_text(encoding="utf-8")  # Đọc mã service worker
        self.assertIn("const MAX_VIDEO_SECONDS = 120;", popup_src)  # Phải giới hạn video 120 giây
        self.assertIn("openPersistentMediaScanner", popup_src)  # Phải có hàm mở cửa sổ quét riêng
        self.assertIn("handleBackgroundScan", sw_src)  # Phải có hàm quét nền

        script = r"""
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const assert = require('assert/strict');
const extRoot = process.argv[1];
const popupCode = fs.readFileSync(path.join(extRoot, 'popup', 'popup.js'), 'utf8');
let confirmResult = false;
const context = {
  console, URL, Set, Map, Date, Math, Promise, Array, Object, Number, String, Boolean, JSON,
  setTimeout: () => 0, clearTimeout: () => {},
  chrome: {
    runtime: { sendMessage: async () => ({ ok: true }), onMessage: { addListener: () => {} } },
    storage: { local: { get: async () => ({}), set: async () => {}, remove: async () => {} }, onChanged: { addListener: () => {} } },
    tabs: { query: async () => [], sendMessage: async () => ({}) },
  },
  document: {
    addEventListener: () => {}, querySelectorAll: () => [], querySelector: () => null, getElementById: () => null,
  },
  window: {
    addEventListener: () => {}, location: { search: '' },
    confirm: () => context.__confirmResult,
  },
  URLSearchParams,
};
vm.runInNewContext(popupCode + `
  State.settings.apiEndpoint = 'https://remote.example.test';
  __confirmResult = false;
  if (confirmRemotePageSubmission(false) !== false) throw new Error('Expected false for remote page');
  if (confirmRemoteMediaSubmission('ảnh') !== false) throw new Error('Expected false for remote media');
  __confirmResult = true;
  if (confirmRemotePageSubmission(true) !== true) throw new Error('Expected true when user confirms');
  State.settings.apiEndpoint = 'http://localhost:8000';
  __confirmResult = false;
  if (confirmRemotePageSubmission(false) !== true) throw new Error('Expected true for localhost');
`, context);
"""
        result = subprocess.run(  # Chạy đoạn JS bằng Node
            ["node", "-e", script, str(EXTENSION_ROOT)],  # đưa vào đoạn mã và thư mục extension
            capture_output=True,  # Giữ lại nội dung in ra
            text=True,  # Lấy kết quả dạng chữ
        )
        self.assertEqual(result.returncode, 0, f"stdout={result.stdout}\nstderr={result.stderr}")  # Phải chạy không lỗi


if __name__ == "__main__":  # Chỉ chạy khi file được gọi trực tiếp
    unittest.main()  # Chạy toàn bộ test trong file
