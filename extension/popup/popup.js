/**
 * AI Web — popup.js
 * Controller chính của Extension Popup
 * 
 * Kiến trúc:
 *  - ApiService     : Giao tiếp với Backend FastAPI
 *  - StateManager   : Quản lý state toàn cục
 *  - UIController   : Cập nhật DOM
 *  - DeepfakeModule : Logic hiển thị Deepfake results
 *  - PhishingModule : Logic hiển thị Phishing results
 *  - XAIModule      : Hiển thị giải thích AI
 */

// ============================================================
// CONFIG — Thay đổi API_BASE_URL khi deploy backend
// ============================================================
const CONFIG = {  // Cấu hình chung
  API_BASE_URL: 'http://localhost:8000',  // Địa chỉ backend
  ENDPOINTS: {  // Các đường dẫn API
    health: '/health',  // kiểm tra máy chủ còn chạy không
    deepfake: '/api/v1/deepfake/analyze',  // phân tích ảnh deepfake
    videoDeepfake: '/api/v1/deepfake/video/analyze',  // phân tích video deepfake
    phishing: '/api/v1/phishing/analyze',  // phân tích trang lừa đảo
    fusion: '/api/v1/fusion/analyze',  // phân tích cả hai nhánh rồi kết hợp
  },
  RISK_THRESHOLD: 70,  // Ngưỡng coi là nguy hiểm
};

// ============================================================
// STATE
// ============================================================
const State = {  // Trạng thái chung của popup
  currentUrl: '',  // currentUrl: địa chỉ trang đang mở
  currentTitle: '',  // currentTitle: tiêu đề trang
  scanMode: 'full',  // scanMode: chế độ quét
  isScanning: false,  // isScanning: đang quét hay không
  mediaItems: [],  // mediaItems: ảnh/video tìm thấy trên trang
  currentTabId: null,  // currentTabId: mã tab đang mở
  mediaMode: 'image',  // mediaMode: đang xem ảnh hay video
  mediaFilter: '',  // mediaFilter: chữ lọc ảnh/video
  selectedImages: new Set(),  // selectedImages: các ảnh đã chọn
  imageRegions: new Map(),  // imageRegions: vùng cắt của từng ảnh
  selectedVideo: null,  // selectedVideo: video đã chọn
  mediaResults: new Map(),  // mediaResults: kết quả của từng ảnh/video
  mediaAbortController: null,  // mediaAbortController: dùng để dừng quét ảnh/video
  mediaSessionId: null,  // mediaSessionId: mã phiên quét
  mediaActiveId: null,  // mediaActiveId: mục đang quét
  mediaProgress: '',  // mediaProgress: chữ tiến độ
  mediaNotice: '',  // mediaNotice: thông báo
  mediaStageDetail: '',  // mediaStageDetail: chi tiết bước đang làm
  mediaQueueIds: [],  // mediaQueueIds: hàng đợi các mục cần quét
  mediaStatuses: new Map(),  // mediaStatuses: trạng thái từng mục
  mediaStartedAt: 0,  // mediaStartedAt: thời điểm bắt đầu
  mediaSegment: null,  // mediaSegment: đoạn video cần quét
  deepfakeDetailTab: 'scanner',  // deepfakeDetailTab: thẻ đang mở trong trang chi tiết
  scannerTabMode: false,  // scannerTabMode: có đang mở dạng tab riêng không
  scannerTabId: null,  // scannerTabId: mã tab quét riêng
  mediaTimer: null,  // mediaTimer: bộ đếm thời gian
  mainScanAbortController: null,  // mainScanAbortController: dùng để dừng quét chính
  mainScanCancelled: false,  // mainScanCancelled: người dùng đã dừng quét chưa
  results: null,  // results: kết quả quét
  settings: {  // settings: các cài đặt
    apiEndpoint: CONFIG.API_BASE_URL,  // apiEndpoint: địa chỉ backend
    enableDeepfake: true,  // enableDeepfake: bật nhánh deepfake
    enablePhishing: true,  // enablePhishing: bật nhánh lừa đảo
    autoScan: false,  // autoScan: tự quét khi mở popup
    showXai: true,  // showXai: hiện phần giải thích
    riskThreshold: CONFIG.RISK_THRESHOLD,  // riskThreshold: ngưỡng cảnh báo
    deepfakeDetector: 'dinov2_frequency',  // deepfakeDetector: mô hình deepfake đang dùng
  },
};

if (typeof chrome !== 'undefined' && chrome.runtime?.onMessage) {  // Đang chạy trong tiện ích
  chrome.runtime.onMessage.addListener((message, sender) => {  // Nhận tin nhắn từ trang
    if (message?.action !== 'mediaItemsChanged' || sender.tab?.id !== State.currentTabId || !Array.isArray(message.media)) return;  // Không phải tin đổi ảnh/video của tab này thì bỏ qua
    State.mediaItems = message.media;  // Cập nhật danh sách
    const liveIds = new Set(message.media.map(item => item.id));  // Mã của các mục còn trên trang
    State.selectedImages = new Set([...State.selectedImages].filter(id => liveIds.has(id)));  // Bỏ chọn các ảnh không còn
    State.imageRegions = new Map([...State.imageRegions].filter(([id]) => liveIds.has(id)));  // Bỏ vùng cắt của ảnh không còn
    if (State.selectedVideo && !liveIds.has(State.selectedVideo)) State.selectedVideo = null;  // Bỏ chọn video không còn
    const scanner = document.getElementById('deepfakeDetailContent');  // Phần nội dung trang chi tiết
    if (scanner?.querySelector('.scanner-panel')) renderMediaScanner();  // Đang mở màn hình quét thì vẽ lại
  });
}

const YuNetClientFilter = {  // Bộ lọc khuôn mặt YuNet chạy ngay trên trình duyệt
  sessionPromise: null,  // sessionPromise: mô hình đã nạp
  initializationMs: null,  // initializationMs: thời gian nạp
  threshold: 0.60,  // threshold: điểm tối thiểu để coi là khuôn mặt
  async session() {  // Nạp mô hình, chỉ nạp một lần
    if (!globalThis.ort) throw new Error('ONNX Runtime Web chưa được tải.');  // Chưa có thư viện ONNX thì báo lỗi
    if (!this.sessionPromise) {  // Chưa nạp
      ort.env.wasm.wasmPaths = chrome.runtime.getURL('vendor/ort/');  // thư mục chứa file WebAssembly
      ort.env.wasm.numThreads = 1;  // dùng một luồng
      ort.env.wasm.proxy = false;  // không chạy qua worker
      const started = performance.now();  // bắt đầu đo thời gian
      this.sessionPromise = ort.InferenceSession.create(  // tạo phiên chạy mô hình
        chrome.runtime.getURL('vendor/face_detection_yunet_2026may.onnx'),  // file mô hình YuNet
        { executionProviders: ['wasm'], graphOptimizationLevel: 'all' },  // chạy bằng WebAssembly, bật mọi tối ưu
      ).then(session => {  // nạp xong
        this.initializationMs = performance.now() - started;  // lưu thời gian nạp
        return session;  // trả về phiên chạy
      }).catch(error => {  // nạp lỗi
        this.sessionPromise = null;  // xóa để lần sau thử lại
        throw error;  // báo lỗi ra ngoài
      });
    }
    return this.sessionPromise;  // Trả về mô hình
  },
  async hasFace(imageData) {  // Kiểm tra ảnh có khuôn mặt không
    const session = await this.session();  // Lấy mô hình
    const started = performance.now();  // Bắt đầu đo thời gian
    const srcWidth = imageData.width, srcHeight = imageData.height;  // Kích thước ảnh gốc
    const scale = Math.min(1, 320 / Math.max(srcWidth, srcHeight));  // Tỉ lệ thu nhỏ, cạnh dài tối đa 320
    const width = Math.max(32, Math.ceil(srcWidth * scale / 32) * 32);  // Chiều rộng, làm tròn lên bội số của 32
    const height = Math.max(32, Math.ceil(srcHeight * scale / 32) * 32);  // Chiều cao, làm tròn lên bội số của 32
    const input = new Float32Array(3 * width * height);  // Mảng đầu vào cho 3 kênh màu
    const rgba = imageData.data;  // Dữ liệu pixel của ảnh
    for (let y = 0; y < height; y++) {  // Duyệt từng dòng
      const sourceY = Math.min(srcHeight - 1, Math.floor(y / scale));  // Dòng tương ứng trong ảnh gốc
      for (let x = 0; x < width; x++) {  // Duyệt từng cột
        const sourceX = Math.min(srcWidth - 1, Math.floor(x / scale));  // Cột tương ứng trong ảnh gốc
        const pixel = (sourceY * srcWidth + sourceX) * 4;  // Vị trí pixel trong ảnh gốc
        const offset = y * width + x;  // Vị trí pixel trong mảng đầu vào
        input[offset] = rgba[pixel + 2];  // kênh xanh dương
        input[width * height + offset] = rgba[pixel + 1];  // kênh xanh lá
        input[2 * width * height + offset] = rgba[pixel];  // kênh đỏ
      }
    }
    const outputs = await session.run({ input: new ort.Tensor('float32', input, [1, 3, height, width]) });  // Chạy mô hình
    const proposals = [];  // Các khung mặt tìm được
    for (const stride of [8, 16, 32]) {  // Ba mức lưới: 8, 16 và 32 pixel
      const featureWidth = width / stride;  // Số ô theo chiều ngang
      const cls = outputs[`cls_${stride}`].data;  // Điểm là khuôn mặt
      const obj = outputs[`obj_${stride}`].data;  // Điểm có vật thể
      const boxes = outputs[`bbox_${stride}`].data;  // Vị trí khung
      for (let index = 0; index < cls.length; index++) {  // Duyệt từng ô
        const score = Math.sqrt(Math.max(0, Math.min(1, cls[index])) * Math.max(0, Math.min(1, obj[index])));  // Điểm chung: căn bậc hai của tích hai điểm
        if (score < this.threshold) continue;  // Điểm thấp thì bỏ qua
        const row = Math.floor(index / featureWidth), col = index % featureWidth;  // Dòng và cột của ô
        const centerX = (col + boxes[index * 4]) * stride;  // Tâm khung theo chiều ngang
        const centerY = (row + boxes[index * 4 + 1]) * stride;  // Tâm khung theo chiều dọc
        const boxWidth = Math.exp(Math.max(-10, Math.min(10, boxes[index * 4 + 2]))) * stride;  // Chiều rộng khung
        const boxHeight = Math.exp(Math.max(-10, Math.min(10, boxes[index * 4 + 3]))) * stride;  // Chiều cao khung
        proposals.push({  // Lưu khung, đổi về tọa độ ảnh gốc
          x: (centerX - boxWidth / 2) / scale,  // cạnh trái
          y: (centerY - boxHeight / 2) / scale,  // cạnh trên
          w: boxWidth / scale,  // chiều rộng
          h: boxHeight / scale,  // chiều cao
          score,  // điểm
        });
      }
    }
    proposals.sort((a, b) => b.score - a.score);  // Xếp điểm cao lên trước
    const kept = [];  // Các khung giữ lại
    for (const candidate of proposals.slice(0, 5000)) {  // Duyệt từng khung
      const overlaps = kept.some(other => {  // Có trùng với khung đã giữ không
        const left = Math.max(candidate.x, other.x), top = Math.max(candidate.y, other.y);  // cạnh trái và trên của phần chung
        const right = Math.min(candidate.x + candidate.w, other.x + other.w);  // cạnh phải của phần chung
        const bottom = Math.min(candidate.y + candidate.h, other.y + other.h);  // cạnh dưới của phần chung
        const intersection = Math.max(0, right - left) * Math.max(0, bottom - top);  // diện tích phần chung
        const union = candidate.w * candidate.h + other.w * other.h - intersection;  // diện tích gộp
        return union > 0 && intersection / union > 0.30;  // trùng hơn 30% thì coi là cùng một mặt
      });
      if (!overlaps) kept.push(candidate);  // Không trùng thì giữ lại
      if (kept.length >= 50) break;  // Đủ 50 khung thì dừng
    }
    return { found: kept.length > 0, elapsedMs: performance.now() - started, faceCount: kept.length };  // Trả về có mặt không, thời gian và số mặt
  },
};

function buildSafePagePayload(pageUrl, domFeatures = {}, htmlSnapshot = '') {  // Chuẩn bị dữ liệu trang đã bỏ thông tin riêng tư
  const parsed = new URL(pageUrl);  // Tách URL
  if (!['http:', 'https:'].includes(parsed.protocol) || !parsed.hostname) {  // Không phải trang web thường
    throw new Error('Trang này không cung cấp địa chỉ HTTP hoặc HTTPS để quét.');  // báo lỗi
  }
  const original = String(pageUrl || '');  // URL gốc
  const path = parsed.pathname || '/';  // Đường dẫn
  const queryParameterCount = parsed.search ? parsed.search.slice(1).split('&').filter(Boolean).length : 0;  // Số tham số trong URL
  const metrics = {  // Các số đo của URL
    url_length: Math.min(4096, original.length),  // độ dài URL
    path_length: Math.min(4096, path.length),  // độ dài đường dẫn
    path_depth: Math.min(128, path.split('/').filter(Boolean).length),  // số cấp thư mục
    query_parameter_count: Math.min(256, queryParameterCount),  // số tham số
    special_character_count: Math.min(4096, [...original].filter(ch => !/[\p{L}\p{N}./:?&=#%-]/u.test(ch)).length),  // số ký tự đặc biệt
  };
  const modelUrl = new URL(parsed.href);  // URL dùng cho mô hình
  modelUrl.username = '';  // Xóa tên tài khoản
  modelUrl.password = '';  // Xóa mật khẩu
  modelUrl.hash = '';  // Xóa phần sau dấu #
  for (const key of [...modelUrl.searchParams.keys()]) {  // Duyệt từng tham số
    if (/(token|session|auth|pass|email|phone|otp|secret|api.?key|access.?key|user.?id|verification|code)/i.test(key)) {  // Tên tham số nhạy cảm
      modelUrl.searchParams.set(key, '[redacted]');  // thì che giá trị
    }
  }
  parsed.username = '';  // Xóa tên tài khoản
  parsed.password = '';  // Xóa mật khẩu
  parsed.pathname = '/';  // Xóa đường dẫn
  parsed.search = '';  // Xóa tham số
  parsed.hash = '';  // Xóa phần sau dấu #
  const safeDom = { ...(domFeatures || {}), page_url_metrics: metrics };  // Đặc điểm trang kèm số đo URL
  delete safeDom.page_text;  // Bỏ chữ trên trang vì đã gửi riêng
  return {  // Trả về kết quả
    url: parsed.origin + '/', model_url: modelUrl.href, dom: safeDom,  // url: chỉ tên miền; model_url: URL đã che thông tin
    html_snapshot: String(htmlSnapshot || '').slice(0, 1_000_000)  // html_snapshot: HTML, tối đa 1 triệu ký tự
  };
}

function confirmRemotePageSubmission(includeMedia = false) {  // Hỏi người dùng trước khi gửi trang tới máy chủ từ xa
  let endpoint;  // Địa chỉ máy chủ
  try { endpoint = new URL(State.settings.apiEndpoint); }  // Đọc địa chỉ trong cài đặt
  catch { throw new Error('API Endpoint không hợp lệ.'); }  // Sai thì báo lỗi
  const localHosts = new Set(['localhost', '127.0.0.1', '[::1]']);  // Các địa chỉ trên máy mình
  if (localHosts.has(endpoint.hostname)) return true;  // Máy chủ trên máy mình thì không cần hỏi
  const mediaNotice = includeMedia ? ' và media bạn đã chọn' : '';  // Có gửi ảnh/video thì nói thêm
  return window.confirm(`Tiện ích sẽ gửi địa chỉ trang đã rút gọn, nội dung văn bản trang${mediaNotice} tới máy chủ phân tích từ xa (không gửi cookie hay thông tin bạn nhập vào biểu mẫu). Bạn có đồng ý tiếp tục?`);  // Hiện hộp thoại xác nhận
}

function confirmRemoteMediaSubmission(mediaType) {  // Hỏi người dùng trước khi gửi ảnh/video tới máy chủ từ xa
  let endpoint;  // Địa chỉ máy chủ
  try { endpoint = new URL(State.settings.apiEndpoint); }  // Đọc địa chỉ trong cài đặt
  catch { throw new Error('Địa chỉ máy chủ phân tích không hợp lệ.'); }  // Sai thì báo lỗi
  if (['localhost', '127.0.0.1', '[::1]'].includes(endpoint.hostname)) return true;  // Máy chủ trên máy mình thì không cần hỏi
  return window.confirm(`Tiện ích sẽ gửi ${mediaType} bạn đã chọn cùng tên miền trang tới máy chủ phân tích từ xa (không gửi cookie hay thông tin bạn nhập vào biểu mẫu). Bạn có đồng ý tiếp tục?`);  // Hiện hộp thoại xác nhận
}

function redactPhishingResultForStorage(result) {  // Bỏ thông tin riêng tư trước khi lưu kết quả
  if (!result || typeof result !== 'object') return result;  // Không có dữ liệu thì trả lại nguyên
  const copy = JSON.parse(JSON.stringify(result));  // Chép ra bản mới
  if (copy.content_analysis) delete copy.content_analysis.title;  // Xóa tiêu đề trang
  return copy;  // Trả về bản đã xóa
}

// ============================================================
// API SERVICE — Swap ra model thật ở đây
// ============================================================
const ApiService = {  // Các hàm gọi backend
  async checkHealth(baseUrl) {  // Kiểm tra máy chủ còn chạy không
    const res = await fetch(`${baseUrl}${CONFIG.ENDPOINTS.health}`, {  // Gọi đường dẫn health
      signal: AbortSignal.timeout(3000),  // signal: tự hủy sau 3 giây
    });
    return res.json();  // Trả về phản hồi
  },

  /**
   * Phân tích Deepfake
   * @param {string} pageUrl - URL của trang
   * @param {Array}  mediaItems - [{src, type}] danh sách hình ảnh/video
   * @returns {DeepfakeResult}
   */
  async startMediaSession(mode, signal) {  // Bắt đầu một phiên quét ảnh/video
    const res = await fetch(`${State.settings.apiEndpoint}/api/v1/deepfake/session`, {  // Gọi API tạo phiên
      method: 'POST',  // method: gửi bằng POST
      headers: { 'Content-Type': 'application/json' },  // headers: báo dữ liệu gửi đi là JSON
      body: JSON.stringify({ mode }),  // chế độ quét: ảnh hoặc video
      signal: combineRequestTimeout(signal, 180000),  // signal: hủy khi người dùng dừng hoặc quá 180 giây
    });
    const body = await res.json();  // Đọc phản hồi JSON
    if (!res.ok) {  // Máy chủ báo lỗi
      const error = new Error(body.detail || `Backend error ${res.status}`);  // tạo lỗi kèm nội dung máy chủ trả về
      error.status = res.status;  // kèm mã lỗi HTTP
      throw error;  // báo lỗi ra ngoài
    }
    return body.session_id;  // Trả về mã phiên
  },

  async finishMediaSession(sessionId) {  // Kết thúc phiên quét
    if (!sessionId) return;  // Không có mã phiên thì dừng
    try {  // Thử chạy
      await fetch(`${State.settings.apiEndpoint}/api/v1/deepfake/session/${encodeURIComponent(sessionId)}`, {  // Gọi API xóa phiên
        method: 'DELETE',  // method: gửi bằng DELETE
        signal: AbortSignal.timeout(3000),  // signal: tự hủy sau 3 giây
      });
    } catch { /* Session expires server-side if the connection was lost. */ }  // Lỗi thì bỏ qua, máy chủ tự xóa khi hết hạn
  },

  async analyzeDeepfake(pageUrl, mediaItems, signal, sessionId) {  // Gửi ảnh để phân tích deepfake
    const safePage = buildSafePagePayload(pageUrl);  // Bỏ thông tin riêng tư của trang
    const res = await fetch(`${State.settings.apiEndpoint}${CONFIG.ENDPOINTS.deepfake}`, {  // Gọi API deepfake
      method: 'POST',  // method: gửi bằng POST
      headers: { 'Content-Type': 'application/json', 'X-Scan-Session-ID': sessionId },  // kèm mã phiên quét
      body: JSON.stringify({  // nội dung gửi đi
        url: safePage.url, media: mediaItems,  // địa chỉ trang và danh sách ảnh
        detector_model: State.settings.deepfakeDetector || undefined,  // mô hình muốn dùng
      }),
      signal: combineRequestTimeout(signal, 180000),  // signal: hủy khi người dùng dừng hoặc quá 180 giây
    });
    const payload = await res.json();  // Đọc phản hồi JSON
    if (!res.ok) {  // Máy chủ báo lỗi
      const error = new Error(payload.detail || `Backend error ${res.status}`);  // tạo lỗi kèm nội dung máy chủ trả về
      error.status = res.status;  // kèm mã lỗi HTTP
      throw error;  // báo lỗi ra ngoài
    }
    return payload;  // Trả về payload
  },

  async analyzeVideo(pageUrl, payload, signal) {  // Gửi khung hình video để phân tích
    const safePage = buildSafePagePayload(pageUrl);  // Bỏ thông tin riêng tư của trang
    const res = await fetch(`${State.settings.apiEndpoint}${CONFIG.ENDPOINTS.videoDeepfake}`, {  // Gọi API video
      method: 'POST',  // method: gửi bằng POST
      headers: { 'Content-Type': 'application/json' },  // headers: báo dữ liệu gửi đi là JSON
      body: JSON.stringify({  // nội dung gửi đi
        url: safePage.url, detector_model: State.settings.deepfakeDetector || undefined, ...payload,  // địa chỉ trang, mô hình và khung hình
      }),
      signal: combineRequestTimeout(signal, 180000),  // signal: hủy khi người dùng dừng hoặc quá 180 giây
    });
    const body = await res.json();  // Đọc phản hồi JSON
    if (!res.ok) {  // Máy chủ báo lỗi
      const error = new Error(body.detail || `Backend error ${res.status}`);  // tạo lỗi kèm nội dung máy chủ trả về
      error.status = res.status;  // kèm mã lỗi HTTP
      throw error;  // báo lỗi ra ngoài
    }
    return body;  // Trả về body
  },

  /**
   * Phân tích Phishing/Scam
   * @param {string} pageUrl - URL đầy đủ
   * @param {string} pageContent - Nội dung text của trang (từ content script)
   * @param {object} domFeatures - Đặc trưng DOM (forms, links, etc.)
   * @returns {PhishingResult}
   */
  async analyzePhishing(pageUrl, pageContent, domFeatures, htmlSnapshot = '') {  // Gửi trang để phân tích lừa đảo
    const safePage = buildSafePagePayload(pageUrl, domFeatures, htmlSnapshot);  // Bỏ thông tin riêng tư của trang
    if (!confirmRemotePageSubmission()) throw new Error('Đã hủy gửi dữ liệu trang tới API từ xa.');  // Người dùng không đồng ý thì dừng

    const res = await fetch(`${State.settings.apiEndpoint}${CONFIG.ENDPOINTS.phishing}`, {  // Gọi API lừa đảo
      method: 'POST',  // method: gửi bằng POST
      headers: { 'Content-Type': 'application/json' },  // headers: báo dữ liệu gửi đi là JSON
      body: JSON.stringify({  // nội dung gửi đi
        url: safePage.url, model_url: safePage.model_url,  // địa chỉ trang
        content: pageContent, html_snapshot: safePage.html_snapshot, dom: safePage.dom  // chữ, HTML và đặc điểm trang
      }),
      signal: AbortSignal.timeout(120000),  // signal: tự hủy sau 120 giây
    });
    const body = await res.json();  // Đọc phản hồi JSON
    if (!res.ok) {  // Máy chủ báo lỗi
      const error = new Error(body.detail || `Backend error ${res.status}`);  // tạo lỗi kèm nội dung máy chủ trả về
      error.status = res.status;  // kèm mã lỗi HTTP
      throw error;  // báo lỗi ra ngoài
    }
    return body;  // Trả về body
  },

  async analyzeFusion(pageUrl, mediaItems, pageData) {  // Gửi trang và ảnh để phân tích cả hai nhánh
    const safePage = buildSafePagePayload(pageUrl, pageData.dom || {}, pageData.html_snapshot || '');  // Bỏ thông tin riêng tư của trang
    if (!confirmRemotePageSubmission(true)) throw new Error('Đã hủy gửi dữ liệu trang tới API từ xa.');  // Người dùng không đồng ý thì dừng
    const res = await fetch(`${State.settings.apiEndpoint}${CONFIG.ENDPOINTS.fusion}`, {  // Gọi API kết hợp
      method: 'POST',  // method: gửi bằng POST
      headers: { 'Content-Type': 'application/json' },  // headers: báo dữ liệu gửi đi là JSON
      body: JSON.stringify({  // nội dung gửi đi
        url: safePage.url, model_url: safePage.model_url, media: mediaItems,  // địa chỉ trang và danh sách ảnh
        detector_model: State.settings.deepfakeDetector || undefined,  // mô hình deepfake muốn dùng
        content: pageData.content || '', html_snapshot: safePage.html_snapshot, dom: safePage.dom  // chữ, HTML và đặc điểm trang
      }),
      signal: AbortSignal.timeout(120000),  // signal: tự hủy sau 120 giây
    });
    const body = await res.json();  // Đọc phản hồi JSON
    if (!res.ok) {  // Máy chủ báo lỗi
      const error = new Error(body.detail || `Backend error ${res.status}`);  // tạo lỗi kèm nội dung máy chủ trả về
      error.status = res.status;  // kèm mã lỗi HTTP
      throw error;  // báo lỗi ra ngoài
    }
    return body;  // Trả về body
  },
};

function combineRequestTimeout(signal, timeoutMs = 65000) {  // Gộp nút dừng của người dùng với giới hạn thời gian
  const timeout = AbortSignal.timeout(timeoutMs);  // Tín hiệu hết thời gian
  return signal ? AbortSignal.any([signal, timeout]) : timeout;  // Có nút dừng thì gộp cả hai
}

function isRetryableScanError(error) {  // Lỗi này có nên thử lại không
  if (!error || error.name === 'AbortError') return false;  // Không có lỗi hoặc người dùng tự dừng thì không
  return error.name === 'TimeoutError' || error instanceof TypeError ||  // Hết thời gian hoặc mất mạng thì có
    error.status === 408 || error.status === 429 || (error.status >= 500 && error.status <= 599);  // Máy chủ bận hoặc lỗi 5xx thì có
}

// ============================================================
// RISK HELPERS
// ============================================================
function getRiskThresholds() {  // Tính hai ngưỡng từ cài đặt
  const raw = Number(State.settings.riskThreshold);  // Giá trị trong cài đặt
  const danger = Number.isFinite(raw) ? Math.min(90, Math.max(50, raw)) : CONFIG.RISK_THRESHOLD;  // Ngưỡng nguy hiểm, trong khoảng 50-90
  const warning = Math.min(40, Math.max(20, danger - 20));  // Ngưỡng cảnh báo, thấp hơn 20 điểm, trong khoảng 20-40
  return { danger, warning };  // Trả về hai ngưỡng
}

function isCalibratedScoreType(scoreType) {  // Điểm này đã hiệu chỉnh chưa
  return ['CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(scoreType);  // Thuộc một trong hai loại đã hiệu chỉnh
}

function getScanButtonLabel(mode) {  // Chữ trên nút quét theo chế độ
  return ({  // Tra bảng
    full: 'Kiểm tra trang và media',  // quét cả trang và ảnh
    phishing: 'Kiểm tra trang web',  // chỉ quét trang
    deepfake: 'Chọn ảnh/video',  // chỉ quét ảnh/video
  })[mode] || 'Kiểm tra trang và media';  // Không có thì dùng chữ mặc định
}

function getScoreTypeLabel(scoreType) {  // Tên hiển thị của loại điểm
  return ({  // Tra bảng
    MODEL_SCORE_UNCALIBRATED: 'Điểm mô hình (chưa hiệu chuẩn · thang 0–100)',  // mã trạng thái: chữ hiển thị
    CALIBRATED_RISK_SCORE: 'Điểm rủi ro (đã hiệu chuẩn · thang 0–100)',  // mã trạng thái: chữ hiển thị
    CALIBRATED_PROBABILITY: 'Xác suất rủi ro (đã hiệu chuẩn · thang 0–100)',  // mã trạng thái: chữ hiển thị
  })[scoreType] || '';  // Không có thì để trống
}

function updateRiskScoreTypeMeta(scoreType) {  // Hiện loại điểm dưới vòng tròn
  const el = document.getElementById('riskScoreTypeMeta');  // Lấy phần tử có id "riskScoreTypeMeta"
  if (!el) return;  // Không có el thì dừng
  const label = getScoreTypeLabel(scoreType);  // Lấy tên loại điểm
  if (!label) {  // Không có tên
    el.hidden = true;  // Ẩn el
    el.textContent = '';  // Xóa chữ trong el
    return;  // dừng hàm tại đây
  }
  el.textContent = label;  // Đặt chữ hiển thị cho el
  el.hidden = false;  // Hiện el
}

function getRiskLevel(score) {  // Đổi điểm thành mức rủi ro
  const { danger, warning } = getRiskThresholds();  // Lấy ngưỡng nguy hiểm và ngưỡng cảnh báo
  if (score >= danger) return 'danger';  // Từ ngưỡng nguy hiểm trở lên
  if (score >= warning) return 'warning';  // Từ ngưỡng cảnh báo trở lên
  return 'safe';  // Còn lại là an toàn
}

function localizeUiText(text) {  // Đổi câu tiếng Anh của máy chủ sang tiếng Việt
  const raw = String(text || '').trim();  // Bỏ khoảng trắng hai đầu
  if (!raw) return '';  // Trống thì trả về rỗng
  const exactMap = {  // Bảng dịch các câu cố định
    'Model explanation is unavailable because the model is not configured.': 'Chưa có giải thích vì bộ phân tích chưa sẵn sàng.',  // câu gốc: câu hiển thị cho người dùng
    'Model explanation is unavailable because inference failed.': 'Không tạo được giải thích vì quá trình phân tích gặp lỗi.',  // câu gốc: câu hiển thị cho người dùng
    'No completed model prediction is available for explanation.': 'Chưa có kết quả hoàn chỉnh để hiển thị giải thích.',  // câu gốc: câu hiển thị cho người dùng
    'The model returned no explanation evidence.': 'Hệ thống chưa ghi nhận lý do giải thích cụ thể cho mục này.',  // câu gốc: câu hiển thị cho người dùng
    'The model returned no usable evidence-backed explanations.': 'Chưa có bằng chứng giải thích rõ ràng cho kết quả này.',  // câu gốc: câu hiển thị cho người dùng
    'Some adapter explanation entries were omitted because they lacked safe, usable evidence.': 'Một vài chi tiết giải thích không đủ rõ ràng đã được ẩn bớt.',  // câu gốc: câu hiển thị cho người dùng
    'No configured heuristic rule matched the observed metadata.': 'Không phát hiện dấu hiệu vi phạm nào theo các quy tắc kiểm tra cơ bản.',  // câu gốc: câu hiển thị cho người dùng
    'No configured rule matched the available metadata. This is not a safety verdict; continue using normal caution.': 'Không phát hiện dấu hiệu bất thường nào theo bộ quy tắc. Kết quả này chỉ mang tính tham khảo, hãy luôn cẩn trọng khi thao tác.',  // câu gốc: câu hiển thị cho người dùng
    'Rule indicators are heuristic evidence, not a model prediction or probability.': 'Đây là các dấu hiệu cảnh báo theo quy tắc, mang tính tham khảo thêm.',  // câu gốc: câu hiển thị cho người dùng
    'Some branch explanations are unavailable.': 'Một phần giải thích chi tiết hiện chưa khả dụng.',  // câu gốc: câu hiển thị cho người dùng
    'No image was selected.': 'Không có ảnh nào trên trang để kiểm tra.',  // câu gốc: câu hiển thị cho người dùng
    'No usable face was detected; this input was not classified.': 'Không phát hiện khuôn mặt rõ ràng trong ảnh này nên chưa thể kết luận.',  // câu gốc: câu hiển thị cho người dùng
    'Image could not be validated or decoded.': 'Không đọc được ảnh này (có thể do định dạng không hỗ trợ hoặc trang web chặn tải).',  // câu gốc: câu hiển thị cho người dùng
    'No model explanation is available for this input.': 'Chưa có giải thích cho nội dung này.',  // câu gốc: câu hiển thị cho người dùng
    'No model explanation is available because the image was not decoded.': 'Không có giải thích vì chưa đọc được ảnh.',  // câu gốc: câu hiển thị cho người dùng
    'Deepfake model is not configured.': 'Bộ phân tích ảnh & video chưa sẵn sàng.',  // câu gốc: câu hiển thị cho người dùng
    'Deepfake inference failed.': 'Phân tích ảnh & video gặp sự cố.',  // câu gốc: câu hiển thị cho người dùng
    'DINOv2 + block-DCT + Grad-CAM': 'Phân tích hình ảnh & dấu vết chỉnh sửa',  // câu gốc: câu hiển thị cho người dùng
    'DINOv2 + block-DCT': 'Phân tích hình ảnh & dấu vết chỉnh sửa',  // câu gốc: câu hiển thị cho người dùng
    'Grad-CAM trên feature map DCT-8 đánh dấu vùng ảnh hưởng tương đối của nhánh tần số đến đầu ra hợp nhất.': 'Đã đánh dấu các vùng bất thường trên khuôn mặt/ảnh (xem ảnh phóng to ở mục Chi tiết).',  // câu gốc: câu hiển thị cho người dùng
    'Hai nhánh đã hoàn tất. Kết quả Deepfake và Phishing được giữ riêng; mức liên hệ theo đồ thị DOM nằm trong multimodal_fusion.': 'Đã kiểm tra xong cả ảnh/video và trang web. Xem chi tiết từng mục ở trên hoặc phần đối chiếu bên dưới.',  // câu gốc: câu hiển thị cho người dùng
    'Một nhánh chưa có kết quả hợp lệ; hãy xem trạng thái từng nhánh trước khi diễn giải đồ thị DOM.': 'Một phần kiểm tra chưa có kết quả đầy đủ; hãy xem chi tiết từng mục ở trên.',  // câu gốc: câu hiển thị cho người dùng
    'Không có media hoặc dữ liệu trang phù hợp để phân tích.': 'Không tìm thấy ảnh/video hoặc nội dung trang phù hợp để kiểm tra.',  // câu gốc: câu hiển thị cho người dùng
    'Đầu ra MOCK chỉ dùng kiểm tra tích hợp, không phải kết quả phát hiện.': 'Đây là dữ liệu thử nghiệm, không phải kết quả kiểm tra thật.',  // câu gốc: câu hiển thị cho người dùng
    'Có lỗi ở một hoặc nhiều nhánh; không thể đưa ra kết luận tổng hợp.': 'Quá trình phân tích gặp sự cố nên chưa thể đưa ra kết luận chung.',  // câu gốc: câu hiển thị cho người dùng
    'Một hoặc nhiều model chưa được cấu hình.': 'Một phần bộ phân tích hiện chưa sẵn sàng.',  // câu gốc: câu hiển thị cho người dùng
    'Heuristic-only, provisional rule score. It is not an AI model prediction, not a calibrated probability, and a low score does not establish that a site is safe.': 'Điểm đánh giá sơ bộ theo quy tắc, không phải dự đoán của mô hình AI hay xác suất; điểm thấp không đủ khẳng định trang web an toàn.',  // câu gốc: câu hiển thị cho người dùng
    'URL structure needs review': 'Cấu trúc địa chỉ web cần xem xét',  // câu gốc: câu hiển thị cho người dùng
    'One or more URL structure rules matched. These characteristics can also occur on legitimate sites.': 'Địa chỉ web trùng một số quy tắc cấu trúc đáng chú ý (các đặc điểm này đôi khi cũng xuất hiện trên trang hợp lệ).',  // câu gốc: câu hiển thị cho người dùng
    'Check the hostname carefully and open the organization’s known official site directly.': 'Kiểm tra kỹ tên miền và ưu tiên truy cập trực tiếp trang chính thức của tổ chức.',  // câu gốc: câu hiển thị cho người dùng
    'Possible brand-domain impersonation': 'Nghi vấn giả mạo tên miền thương hiệu',  // câu gốc: câu hiển thị cho người dùng
    'The registrable domain is a close edit-distance match to a local brand-domain reference.': 'Tên miền chính có cấu trúc gần giống tên miền của một thương hiệu.',  // câu gốc: câu hiển thị cho người dùng
    'The hostname contains a Unicode confusable or punycode form matching a referenced brand label.': 'Tên miền chứa ký tự đặc biệt (Unicode/punycode) dễ gây nhầm lẫn với thương hiệu.',  // câu gốc: câu hiển thị cho người dùng
    'A referenced brand label appears in a subdomain while the registrable domain differs.': 'Tên thương hiệu xuất hiện ở tên miền phụ trong khi tên miền chính lại khác.',  // câu gốc: câu hiển thị cho người dùng
    'The registrable domain contains a referenced brand label plus additional characters.': 'Tên miền chính chứa tên thương hiệu kèm các ký tự bổ sung.',  // câu gốc: câu hiển thị cho người dùng
    'Navigate using the brand’s verified domain or a saved bookmark; do not enter credentials here.': 'Hãy truy cập qua tên miền chính thức hoặc dấu trang đã lưu; không nhập mật khẩu tại đây.',  // câu gốc: câu hiển thị cho người dùng
    'Potentially sensitive request wording': 'Ngôn từ có dấu hiệu yêu cầu thông tin nhạy cảm',  // câu gốc: câu hiển thị cho người dùng
    'Matched visible-text terms can occur in legitimate instructions; this rule only records their presence.': 'Các cụm từ này có thể xuất hiện trong hướng dẫn bình thường; quy tắc này chỉ ghi nhận sự hiện diện của chúng.',  // câu gốc: câu hiển thị cho người dùng
    'Verify requests through a known official channel, especially before sharing an OTP or payment details.': 'Xác minh yêu cầu qua kênh chính thức trước khi chia sẻ mã OTP hoặc thông tin thanh toán.',  // câu gốc: câu hiển thị cho người dùng
    'Credential form metadata': 'Biểu mẫu thu thập thông tin đăng nhập',  // câu gốc: câu hiển thị cho người dùng
    'The browser supplied form-type and action-host metadata only; no entered values were read.': 'Trình duyệt chỉ ghi nhận loại biểu mẫu và đích gửi; không đọc bất kỳ dữ liệu nào bạn nhập.',  // câu gốc: câu hiển thị cho người dùng
    'Only enter credentials on the organization’s verified domain.': 'Chỉ nhập thông tin đăng nhập trên đúng tên miền chính thức của tổ chức.',  // câu gốc: câu hiển thị cho người dùng
    "Only enter credentials on the organization's verified domain.": 'Chỉ nhập thông tin đăng nhập trên đúng tên miền chính thức của tổ chức.',  // câu gốc: câu hiển thị cho người dùng
    'Cross-domain meta refresh observed': 'Phát hiện thẻ tự chuyển hướng sang tên miền khác',  // câu gốc: câu hiển thị cho người dùng
    'The page declared a meta-refresh destination on a different registrable domain. No redirect was followed by the backend.': 'Trang khai báo tự chuyển hướng tới một tên miền khác (hệ thống chỉ ghi nhận, không tự truy cập).',  // câu gốc: câu hiển thị cho người dùng
    'Inspect the destination domain before continuing.': 'Kiểm tra kỹ tên miền đích trước khi tiếp tục.',  // câu gốc: câu hiển thị cho người dùng
    'Brand mention on a different domain': 'Nhắc tới thương hiệu trên tên miền khác',  // câu gốc: câu hiển thị cho người dùng
    'Visible text mentions a referenced brand while form metadata indicates a credential or data-collection form.': 'Nội dung trang nhắc đến một thương hiệu trong khi trang có biểu mẫu đăng nhập hoặc thu thập dữ liệu.',  // câu gốc: câu hiển thị cho người dùng
    'Confirm the page through the brand’s official website before submitting information.': 'Xác nhận lại qua trang web chính thức của thương hiệu trước khi gửi thông tin.',  // câu gốc: câu hiển thị cho người dùng
    "Confirm the page through the brand's official website before submitting information.": 'Xác nhận lại qua trang web chính thức của thương hiệu trước khi gửi thông tin.',  // câu gốc: câu hiển thị cho người dùng
    'The registered domain matches a known URL-shortener reference.': 'Tên miền trùng với dịch vụ rút gọn liên kết.',  // câu gốc: câu hiển thị cho người dùng
    'The submitted page uses HTTP rather than HTTPS.': 'Trang web sử dụng giao thức HTTP chưa mã hóa thay vì HTTPS.',  // câu gốc: câu hiển thị cho người dùng
    'The hostname contains Unicode or punycode labels.': 'Tên miền chứa ký tự Unicode hoặc punycode.',  // câu gốc: câu hiển thị cho người dùng
    'The hostname is an IP address rather than a registered domain.': 'Địa chỉ trang dùng trực tiếp số IP thay vì tên miền thông thường.',  // câu gốc: câu hiển thị cho người dùng
    'The URL authority contained an @ marker or user-info field.': 'Địa chỉ URL chứa ký tự @ hoặc thông tin người dùng bất thường.',  // câu gốc: câu hiển thị cho người dùng
  };
  if (exactMap[raw]) return exactMap[raw];  // Có trong bảng thì trả về câu tiếng Việt
  if (/^Some branch explanations are unavailable/i.test(raw)) return 'Một phần giải thích chi tiết hiện chưa khả dụng.';  // Câu về giải thích chưa đủ
  if (/^No configured rule matched/i.test(raw)) return 'Không phát hiện dấu hiệu bất thường nào theo bộ quy tắc. Kết quả này chỉ mang tính tham khảo, hãy luôn cẩn trọng khi thao tác.';  // Câu về không khớp quy tắc nào
  if (/^No usable face was detected/i.test(raw)) return 'Không tìm thấy khuôn mặt rõ ràng trong ảnh để kiểm tra.';  // Câu về không thấy khuôn mặt
  if (/^Cấu trúc DOM\s*·\s*/i.test(raw)) return raw.replace(/^Cấu trúc DOM\s*·\s*/i, 'Bố cục trang web · ');  // Đổi "Cấu trúc DOM" thành "Bố cục trang web"
  if (/^Brand reference:\s*/i.test(raw)) return raw.replace(/^Brand reference:\s*/i, 'Thương hiệu được nhắc tới: ').replace(/\.$/, '');  // Đổi phần đầu câu về thương hiệu
  if (/^Page registrable domain:\s*/i.test(raw)) return raw.replace(/^Page registrable domain:\s*/i, 'Tên miền chính của trang: ').replace(/\.$/, '');  // Đổi phần đầu câu về tên miền
  if (/^Reference label:\s*/i.test(raw)) return raw.replace(/^Reference label:\s*/i, 'Nhãn thương hiệu tham chiếu: ').replace(/\.$/, '');  // Đổi phần đầu câu về nhãn thương hiệu
  if (/^Match type:\s*/i.test(raw)) return raw.replace(/^Match type:\s*/i, 'Kiểu khớp: ').replace(/\.$/, '');  // Đổi phần đầu câu về kiểu khớp
  if (/^Observed meta-refresh count:\s*/i.test(raw)) return raw.replace(/^Observed meta-refresh count:\s*/i, 'Số lần khai báo tự chuyển trang: ').replace(/\.$/, '');  // Đổi phần đầu câu về số lần tự chuyển trang
  if (/^Destination domains:\s*/i.test(raw)) return raw.replace(/^Destination domains:\s*/i, 'Tên miền đích: ').replace(/\.$/, '');  // Đổi phần đầu câu về tên miền đích
  const keywordPrefixMap = [  // Bảng dịch phần đầu các câu về từ khóa
    [/^Login wording:\s*/i, 'Từ khóa đăng nhập: '],  // từ khóa đăng nhập
    [/^Account verification wording:\s*/i, 'Từ khóa xác minh tài khoản: '],  // từ khóa xác minh tài khoản
    [/^OTP or verification-code wording:\s*/i, 'Từ khóa mã OTP / xác thực: '],  // từ khóa mã OTP
    [/^Banking or payment wording:\s*/i, 'Từ khóa ngân hàng / thanh toán: '],  // từ khóa ngân hàng, thanh toán
    [/^Urgency or account-threat wording:\s*/i, 'Từ khóa khẩn cấp / đe dọa: '],  // từ khóa thúc giục, đe dọa
    [/^Prize or reward wording:\s*/i, 'Từ khóa giải thưởng / quà tặng: '],  // từ khóa trúng thưởng
  ];
  for (const [re, replacement] of keywordPrefixMap) {  // Duyệt từng mẫu
    if (re.test(raw)) return raw.replace(re, replacement);  // Khớp thì thay phần đầu câu
  }
  const pwdSameDomainMatch = /^(\d+)\s+password form\(s\)\s+observed;\s+the form action was not shown to be cross-domain\.?/i.exec(raw);  // Câu về form mật khẩu cùng tên miền
  if (pwdSameDomainMatch) return `Phát hiện ${pwdSameDomainMatch[1]} biểu mẫu nhập mật khẩu; đích gửi chưa thấy trỏ ra tên miền ngoài.`;  // Khớp thì trả về câu tiếng Việt
  const extPwdMatch = /^(\d+)\s+password form\(s\)\s+have a cross-domain action\.?/i.exec(raw);  // Câu về form mật khẩu gửi ra ngoài
  if (extPwdMatch) return `Phát hiện ${extPwdMatch[1]} biểu mẫu mật khẩu gửi dữ liệu ra tên miền khác.`;  // Khớp thì trả về câu tiếng Việt
  const extSensMatch = /^(\d+)\s+form\(s\)\s+with email, telephone or payment-type fields have a cross-domain action\.?/i.exec(raw);  // Câu về form nhạy cảm gửi ra ngoài
  if (extSensMatch) return `Phát hiện ${extSensMatch[1]} biểu mẫu email/SĐT/thanh toán gửi dữ liệu ra tên miền khác.`;  // Khớp thì trả về câu tiếng Việt
  const extFormMatch = /^(\d+)\s+form action\(s\)\s+point to a different hostname\.?/i.exec(raw);  // Câu về form gửi sang tên miền khác
  if (extFormMatch) return `Phát hiện ${extFormMatch[1]} biểu mẫu có đích gửi trỏ sang tên miền khác.`;  // Khớp thì trả về câu tiếng Việt
  const urlLenMatch = /^URL length is\s+(\d+)\s+characters\s+\((\d+\+)\s+rule threshold\)\.?/i.exec(raw);  // Câu về độ dài URL
  if (urlLenMatch) return `Độ dài URL là ${urlLenMatch[1]} ký tự (vượt ngưỡng ${urlLenMatch[2]}).`;  // Khớp thì trả về câu tiếng Việt
  const hostLenMatch = /^Hostname length is\s+(\d+)\s+characters\s+\((\d+\+)\s+rule threshold\)\.?/i.exec(raw);  // Câu về độ dài tên miền
  if (hostLenMatch) return `Độ dài tên miền là ${hostLenMatch[1]} ký tự (vượt ngưỡng ${hostLenMatch[2]}).`;  // Khớp thì trả về câu tiếng Việt
  const digitRatioMatch = /^Hostname digit ratio is\s+([\d.]+%)\s+\(([\d.%+]+)\s+rule threshold\)\.?/i.exec(raw);  // Câu về tỉ lệ chữ số
  if (digitRatioMatch) return `Tỷ lệ chữ số trong tên miền là ${digitRatioMatch[1]} (vượt ngưỡng ${digitRatioMatch[2]}).`;  // Khớp thì trả về câu tiếng Việt
  const hyphenMatch = /^URL contains\s+(\d+)\s+hyphens\s+\((\d+\+)\s+rule threshold\)\.?/i.exec(raw);  // Câu về số dấu gạch nối
  if (hyphenMatch) return `URL chứa ${hyphenMatch[1]} dấu gạch nối (vượt ngưỡng ${hyphenMatch[2]}).`;  // Khớp thì trả về câu tiếng Việt
  const specialCharMatch = /^URL contains\s+(\d+)\s+unusual characters\s+\((\d+\+)\s+rule threshold\)\.?/i.exec(raw);  // Câu về số ký tự đặc biệt
  if (specialCharMatch) return `URL chứa ${specialCharMatch[1]} ký tự đặc biệt (vượt ngưỡng ${specialCharMatch[2]}).`;  // Khớp thì trả về câu tiếng Việt
  const queryParamMatch = /^URL shape contains\s+(\d+)\s+query parameters\s+\((\d+\+)\s+rule threshold\)\.?/i.exec(raw);  // Câu về số tham số
  if (queryParamMatch) return `URL chứa ${queryParamMatch[1]} tham số truy vấn (vượt ngưỡng ${queryParamMatch[2]}).`;  // Khớp thì trả về câu tiếng Việt
  const subdomainMatch = /^Hostname contains\s+(\d+)\s+subdomains\.?/i.exec(raw);  // Câu về số tên miền phụ
  if (subdomainMatch) return `Tên miền chứa ${subdomainMatch[1]} tên miền phụ.`;  // Khớp thì trả về câu tiếng Việt
  const logitMatch = /^Đặc trưng này đóng góp\s*([+-]?\d+(?:\.\d+)?)\s*vào logit thô/i.exec(raw);  // Câu về mức đóng góp của đặc trưng
  if (logitMatch) {  // Khớp mẫu
    return Number(logitMatch[1]) >= 0  // Xem đóng góp dương hay âm
      ? 'Dấu hiệu này làm tăng mức độ nghi ngờ trang lừa đảo.'  // dương: tăng nghi ngờ
      : 'Dấu hiệu này giúp trang web trông đáng tin cậy hơn.';  // âm: giảm nghi ngờ
  }
  return raw;  // Không khớp mẫu nào thì giữ nguyên
}

function getClassificationLabel(value) {  // Tên hiển thị của kết quả phân loại
  const key = String(value || '').trim().toUpperCase();  // Đổi thành chữ hoa để tra bảng
  return ({  // Tra bảng
    DEEPFAKE: 'Nghi ngờ giả mạo',  // mã trạng thái: chữ hiển thị
    FAKE: 'Nghi ngờ giả mạo',  // mã trạng thái: chữ hiển thị
    AUTHENTIC: 'Ảnh thật / Bình thường',  // mã trạng thái: chữ hiển thị
    REAL: 'Ảnh thật / Bình thường',  // mã trạng thái: chữ hiển thị
    PHISHING: 'Nghi ngờ lừa đảo',  // mã trạng thái: chữ hiển thị
    LEGITIMATE: 'Bình thường',  // mã trạng thái: chữ hiển thị
    SUSPICIOUS: 'Cần chú ý',  // mã trạng thái: chữ hiển thị
    SAFE: 'An toàn',  // mã trạng thái: chữ hiển thị
    LOW: 'Rủi ro thấp',  // mã trạng thái: chữ hiển thị
    MEDIUM: 'Cần chú ý',  // mã trạng thái: chữ hiển thị
    HIGH: 'Rủi ro cao',  // mã trạng thái: chữ hiển thị
    CRITICAL: 'Rủi ro nghiêm trọng',  // mã trạng thái: chữ hiển thị
  })[key] || value || 'Chưa phân loại';  // Không có thì giữ giá trị gốc
}

function getPipelineStatusLabel(status) {  // Tên hiển thị của trạng thái phân tích
  const key = String(status || '').trim().toUpperCase();  // Đổi thành chữ hoa để tra bảng
  return ({  // Tra bảng
    AVAILABLE: 'Khả dụng',  // mã trạng thái: chữ hiển thị
    COMPLETED: 'Đã hoàn tất', PARTIAL: 'Kết quả chưa đầy đủ', NO_DATA: 'Chưa đủ dữ liệu', MODEL_NOT_CONFIGURED: 'Bộ phân tích chưa sẵn sàng',  // các mã trạng thái: chữ hiển thị
    MODEL_ERROR: 'Đã xảy ra lỗi khi phân tích', PROCESSING: 'Đang kiểm tra', MOCK: 'Kết quả thử nghiệm', CANCELLED: 'Đã dừng', API_UNAVAILABLE: 'Không kết nối được dịch vụ',  // các mã trạng thái: chữ hiển thị
    UNAVAILABLE: 'Hiện chưa khả dụng', UNVALIDATED: 'Kết quả chưa được kiểm chứng', VALIDATED: 'Đã được kiểm chứng', NOT_AVAILABLE: 'Chưa có dữ liệu', UNKNOWN: 'Chưa xác định',  // các mã trạng thái: chữ hiển thị
    COMPLETED_WITH_WARNINGS: 'Hoàn tất nhưng còn lưu ý'  // mã trạng thái: chữ hiển thị
  })[key] || String(status || 'Chưa rõ trạng thái');  // Không có thì giữ giá trị gốc
}

function isVerificationInterstitial(title) {  // Trang có đang ở bước xác minh "bạn là người" không
  return /just a moment|attention required|checking your browser|verify you are human|security check/i.test(String(title || ''));  // Tìm các cụm từ thường gặp trong tiêu đề
}

function getRiskLabel(score) {  // Đổi điểm thành chữ mô tả
  const { danger, warning } = getRiskThresholds();  // Lấy ngưỡng nguy hiểm và ngưỡng cảnh báo
  if (score >= danger) return 'Rủi ro cao';  // Từ ngưỡng nguy hiểm trở lên
  if (score >= warning) return 'Cần chú ý';  // Từ ngưỡng cảnh báo trở lên
  return 'Rủi ro thấp';  // Còn lại là rủi ro thấp
}

function getScoreColor(score) {  // Lớp CSS màu chữ theo điểm
  const { danger, warning } = getRiskThresholds();  // Lấy ngưỡng nguy hiểm và ngưỡng cảnh báo
  if (score >= danger) return 'score-danger';  // đỏ
  if (score >= warning) return 'score-warning';  // vàng
  return 'score-safe';  // xanh
}

function getBarClass(score) {  // Lớp CSS màu thanh theo điểm
  const { danger, warning } = getRiskThresholds();  // Lấy ngưỡng nguy hiểm và ngưỡng cảnh báo
  if (score >= danger) return 'bar-danger';  // đỏ
  if (score >= warning) return 'bar-warning';  // vàng
  return 'bar-safe';  // xanh
}

function getXaiColor(weight, direction) {  // Màu của từng yếu tố giải thích
  if (direction === 'negative') return `rgba(16,185,129,${0.3 + weight * 0.7})`;  // Làm giảm rủi ro: xanh, càng mạnh càng đậm
  if (weight > 0.3) return `rgba(244,63,94,${0.3 + weight * 0.7})`;  // Ảnh hưởng lớn: đỏ
  return `rgba(245,158,11,${0.3 + weight * 0.7})`;  // Còn lại: vàng
}

const RELATION_GRAPH_DECISION_POLICY = {  // Bảng: kết luận của đồ thị DOM -> cách hiển thị
  STRUCTURAL_CONVERGENCE: {  // Có đường liên hệ cấu trúc mạnh
    level: 'warning',  // level: mức cảnh báo
    badge: 'Liên kết rủi ro',  // badge: chữ trên nhãn kết quả
    gaugeText: '!',  // gaugeText: chữ trong vòng tròn
    gaugeMax: 'liên kết trang',  // gaugeMax: chữ nhỏ dưới vòng tròn
    ringPercent: 75,  // ringPercent: phần trăm vòng tròn được tô
    summary: 'Phát hiện ảnh có dấu hiệu giả mạo gắn liền với nút hoặc biểu mẫu nhạy cảm trên trang nghi ngờ lừa đảo.',  // summary: câu tóm tắt
    bannerLevel: 'warning',  // bannerLevel: mức của dải cảnh báo trên trang
    shouldWarnPage: true,  // shouldWarnPage: có hiện cảnh báo trên trang không
  },
  REVIEW_RELATIONAL_SUPPORT: {  // Có liên hệ, cần xem lại
    level: 'warning',  // level: mức cảnh báo
    badge: 'Cần xem xét liên kết',  // badge: chữ trên nhãn kết quả
    gaugeText: '!',  // gaugeText: chữ trong vòng tròn
    gaugeMax: 'liên kết trang',  // gaugeMax: chữ nhỏ dưới vòng tròn
    ringPercent: 55,  // ringPercent: phần trăm vòng tròn được tô
    summary: 'Hai nhánh cùng có tín hiệu và nút/biểu mẫu nhạy cảm xuất hiện gần ảnh, nhưng liên kết trên trang chưa đủ mạnh để kết luận.',  // summary: câu tóm tắt
    bannerLevel: null,  // bannerLevel: mức của dải cảnh báo trên trang
    shouldWarnPage: false,  // shouldWarnPage: có hiện cảnh báo trên trang không
  },
  BRANCH_CONVERGENCE: {  // Hai nhánh cùng có tín hiệu
    level: 'warning',  // level: mức cảnh báo
    badge: 'Hai nhánh cảnh báo',  // badge: chữ trên nhãn kết quả
    gaugeText: '!',  // gaugeText: chữ trong vòng tròn
    gaugeMax: 'liên kết trang',  // gaugeMax: chữ nhỏ dưới vòng tròn
    ringPercent: 60,  // ringPercent: phần trăm vòng tròn được tô
    summary: 'Cả trang web và ảnh/video đều có tín hiệu cảnh báo, nhưng chưa thấy liên kết trực tiếp giữa ảnh và nút/biểu mẫu nhạy cảm.',  // summary: câu tóm tắt
    bannerLevel: null,  // bannerLevel: mức của dải cảnh báo trên trang
    shouldWarnPage: false,  // shouldWarnPage: có hiện cảnh báo trên trang không
  },
  BRANCH_CONVERGENCE_NO_LINKED_ACTION: {  // Hai nhánh có tín hiệu nhưng không thấy nút liên kết
    level: 'warning',  // level: mức cảnh báo
    badge: 'Hai nhánh cảnh báo',  // badge: chữ trên nhãn kết quả
    gaugeText: '!',  // gaugeText: chữ trong vòng tròn
    gaugeMax: 'liên kết trang',  // gaugeMax: chữ nhỏ dưới vòng tròn
    ringPercent: 60,  // ringPercent: phần trăm vòng tròn được tô
    summary: 'Cả trang web và ảnh/video đều có tín hiệu cảnh báo, nhưng chưa thấy liên kết trực tiếp giữa ảnh và nút/biểu mẫu nhạy cảm.',  // summary: câu tóm tắt
    bannerLevel: null,  // bannerLevel: mức của dải cảnh báo trên trang
    shouldWarnPage: false,  // shouldWarnPage: có hiện cảnh báo trên trang không
  },
  SINGLE_MODALITY_SIGNAL: {  // Chỉ một nhánh có tín hiệu
    level: 'warning',  // level: mức cảnh báo
    badge: 'Cảnh báo một nhánh',  // badge: chữ trên nhãn kết quả
    gaugeText: '!',  // gaugeText: chữ trong vòng tròn
    gaugeMax: 'liên kết trang',  // gaugeMax: chữ nhỏ dưới vòng tròn
    ringPercent: 45,  // ringPercent: phần trăm vòng tròn được tô
    summary: 'Một trong hai nhánh ghi nhận tín hiệu; chưa có đủ bằng chứng để kết luận liên kết.',  // summary: câu tóm tắt
    bannerLevel: null,  // bannerLevel: mức của dải cảnh báo trên trang
    shouldWarnPage: false,  // shouldWarnPage: có hiện cảnh báo trên trang không
  },
  NO_CONVERGING_EVIDENCE: {  // Không có bằng chứng cùng hướng
    level: 'safe',  // level: mức an toàn
    badge: 'Chưa thấy liên kết xấu',  // badge: chữ trên nhãn kết quả
    gaugeText: '✓',  // gaugeText: chữ trong vòng tròn
    gaugeMax: 'liên kết trang',  // gaugeMax: chữ nhỏ dưới vòng tròn
    ringPercent: 100,  // ringPercent: phần trăm vòng tròn được tô
    summary: 'Hai nhánh hoàn tất; chưa ghi nhận dấu hiệu liên kết rủi ro giữa ảnh và nút bấm trên trang.',  // summary: câu tóm tắt
    bannerLevel: null,  // bannerLevel: mức của dải cảnh báo trên trang
    shouldWarnPage: false,  // shouldWarnPage: có hiện cảnh báo trên trang không
  },
};

function getRelationGraphDecision(fusionResult = {}) {  // Lấy cách hiển thị theo kết luận của đồ thị
  const decision = String(fusionResult?.multimodal_fusion?.decision || '').trim();  // Kết luận
  if (!decision || !RELATION_GRAPH_DECISION_POLICY[decision]) return null;  // Không có hoặc lạ thì trả về rỗng
  if (decision === 'NO_CONVERGING_EVIDENCE' && fusionResult?.status !== 'COMPLETED') return null;  // Chưa quét xong thì không báo an toàn
  return { decision, ...RELATION_GRAPH_DECISION_POLICY[decision] };  // Trả về kết luận kèm cách hiển thị
}

function hasCalibratedPhishingDanger(phishingResult, threshold) {  // Nhánh lừa đảo có báo nguy hiểm với điểm đã hiệu chỉnh không
  if (!phishingResult || phishingResult.status !== 'COMPLETED') return false;  // Chưa có kết quả thì không
  if (isCalibratedScoreType(phishingResult.score_type)  // Điểm đã hiệu chỉnh
    && Number.isFinite(phishingResult.overall_score)  // là số hợp lệ
    && phishingResult.overall_score >= threshold) {  // và vượt ngưỡng
    return true;  // thì có
  }
  const members = Array.isArray(phishingResult.model_predictions) ? phishingResult.model_predictions : [];  // Kết quả của từng mô hình con
  return members.some(item => (  // Có mô hình nào
    item?.status === 'COMPLETED'  // đã chạy xong
    && isCalibratedScoreType(item?.score_type)  // có điểm đã hiệu chỉnh
    && (String(item?.classification || '').toUpperCase() === 'PHISHING'  // phân loại là lừa đảo
      || (Number.isFinite(Number(item?.score)) && Number(item.score) >= threshold))  // hoặc điểm vượt ngưỡng
  ));
}

function selectImagesForScan(media = [], limit = MAX_SCAN_IMAGES) {  // Chọn các ảnh đáng quét nhất
  const candidates = (media || [])  // Danh sách ảnh có thể quét
    .filter(item => item?.type === 'image' && item.src)  // chỉ lấy ảnh có địa chỉ
    .map((item, index) => {  // chấm điểm từng ảnh
      const w = Number(item.width) || 0;  // chiều rộng
      const h = Number(item.height) || 0;  // chiều cao
      const area = w * h;  // diện tích
      const substantial = w >= 96 && h >= 96 ? 1 : 0;  // ảnh đủ lớn, từ 96 pixel
      const hasContext = (item.context_source && item.context_source !== 'NONE') ? 1 : 0;  // có chữ đi kèm
      const actionLink = item.direct_action_link ? 2 : item.same_action_container ? 1 : 0;  // nằm trong nút được 2 điểm, gần nút được 1 điểm
      const loadedScore = item.loaded !== false ? 1 : 0;  // ảnh đã tải xong
      return { item, index, substantial, actionLink, hasContext, loadedScore, area };  // trả về các điểm
    });
  candidates.sort((a, b) => (  // Xếp thứ tự ưu tiên
    (b.substantial - a.substantial)  // ảnh đủ lớn trước
    || (b.actionLink - a.actionLink)  // rồi tới ảnh gắn với nút
    || (b.hasContext - a.hasContext)  // ảnh có chữ đi kèm
    || (b.loadedScore - a.loadedScore)  // ảnh đã tải
    || (b.area - a.area)  // ảnh có diện tích lớn
    || (a.index - b.index)  // cuối cùng theo thứ tự trên trang
  ));
  return candidates.slice(0, limit).map(({ item }) => item);  // Lấy số ảnh theo giới hạn
}

// ============================================================
// RING ANIMATION (SVG circle)
// ============================================================
let _ringTimeoutId = null;  // Bộ hẹn giờ của vòng tròn điểm
let _ringIntervalId = null;  // Bộ lặp của vòng tròn điểm
function clearRingAnimation() {  // Dừng hiệu ứng vòng tròn
  if (_ringTimeoutId !== null) {  // Đang có bộ hẹn giờ
    clearTimeout(_ringTimeoutId);  // thì hủy
    _ringTimeoutId = null;  // xóa giá trị
  }
  if (_ringIntervalId !== null) {  // Đang có bộ lặp
    clearInterval(_ringIntervalId);  // thì dừng
    _ringIntervalId = null;  // xóa giá trị
  }
}

function animateRing(score, level) {  // Chạy hiệu ứng vòng tròn điểm
  clearRingAnimation();  // Dừng hiệu ứng cũ
  const ring = document.getElementById('ringFill');  // Lấy phần tử có id "ringFill"
  const val = document.getElementById('gaugeValue');  // Lấy phần tử có id "gaugeValue"
  const circle = document.getElementById('riskCircle');  // Lấy phần tử có id "riskCircle"
  const total = 238.76; // 2 * π * r (r=38)

  // Gradient color per level
  const gradMap = { safe: 'url(#ringGradSafe)', warning: 'url(#ringGradWarn)', danger: 'url(#ringGradDanger)' };  // Màu theo mức rủi ro
  ring.setAttribute('stroke', gradMap[level] || 'url(#ringGrad)');  // Đặt màu cho vòng tròn

  const offset = total - (score / 100) * total;  // Phần vòng tròn không tô
  _ringTimeoutId = setTimeout(() => {  // Đợi một chút rồi chạy
    _ringTimeoutId = null;  // xóa bộ hẹn giờ
    ring.style.strokeDashoffset = offset;  // tô vòng tròn
    circle.className = `risk-score-circle ${level}`;  // Gắn lớp CSS theo trạng thái

    let current = 0;  // số đang hiện
    const step = score / 40;  // mỗi bước tăng bao nhiêu
    _ringIntervalId = setInterval(() => {  // tăng số từ từ
      current = Math.min(current + step, score);  // không vượt quá điểm thật
      val.textContent = Math.round(current);  // hiện số đã làm tròn
      if (current >= score) {  // Đã tới điểm thật
        clearInterval(_ringIntervalId);  // dừng lặp
        _ringIntervalId = null;  // xóa giá trị
      }
    }, 25);  // lặp mỗi 25 mili giây
  }, 80);  // đợi 80 mili giây
}

// ============================================================
// UI CONTROLLER
// ============================================================
let _toastTimer = null;  // Bộ hẹn giờ của thông báo nhỏ
function showToast(message, tone = 'info') {  // Hiện thông báo nhỏ rồi tự ẩn
  const banner = document.getElementById('toastBanner');  // Lấy phần tử có id "toastBanner"
  if (!banner || !message) return;  // Không có khung hoặc không có chữ thì dừng
  if (_toastTimer) clearTimeout(_toastTimer);  // Hủy lần hẹn trước
  banner.hidden = false;  // Hiện banner
  banner.textContent = String(message);  // Đặt chữ hiển thị cho banner
  banner.className = `toast-banner ${tone} visible`;  // Gắn lớp CSS theo trạng thái
  _toastTimer = setTimeout(() => {  // Hẹn giờ ẩn
    banner.classList.remove('visible');  // Bỏ lớp CSS "visible"
    setTimeout(() => { banner.hidden = true; }, 220);  // ẩn hẳn sau khi mờ dần
  }, 2400);  // hiện trong 2,4 giây
}

function updateThresholdHint(value) {  // Hiện lời giải thích cho ngưỡng cảnh báo
  const hint = document.getElementById('thresholdHint');  // Lấy phần tử có id "thresholdHint"
  if (!hint) return;  // Không có hint thì dừng
  const num = Number(value) || 70;  // Giá trị ngưỡng, mặc định 70
  if (num < 60) {  // Dưới 60
    hint.textContent = 'Nhạy cao · cảnh báo sớm ngay khi có dấu hiệu nghi ngờ';  // Đặt chữ hiển thị cho hint
  } else if (num <= 75) {  // Từ 60 đến 75
    hint.textContent = 'Cân bằng (khuyên dùng) · hài hòa giữa phát hiện và giảm báo nhầm';  // Đặt chữ hiển thị cho hint
  } else {  // Trên 75
    hint.textContent = 'Nghiêm ngặt · chỉ cảnh báo khi điểm rủi ro rất cao';  // Đặt chữ hiển thị cho hint
  }
}

function setScanProgressVisible(visible) {  // Hiện hoặc ẩn thanh tiến độ
  const track = document.getElementById('scanProgressTrack');  // Lấy phần tử có id "scanProgressTrack"
  if (track) track.hidden = !visible;  // Có thanh thì đổi trạng thái
}

function updateLastScanTime(ts = Date.now()) {  // Hiện giờ quét gần nhất
  const el = document.getElementById('lastScanTime');  // Lấy phần tử có id "lastScanTime"
  if (!el) return;  // Không có el thì dừng
  const date = new Date(ts);  // Đổi sang ngày giờ
  const hh = String(date.getHours()).padStart(2, '0');  // Giờ, hai chữ số
  const mm = String(date.getMinutes()).padStart(2, '0');  // Phút, hai chữ số
  el.textContent = `Đã cập nhật lúc ${hh}:${mm}`;  // Đặt chữ hiển thị cho el
  el.hidden = false;  // Hiện el
}

const UI = {  // Các hàm cập nhật giao diện
  showMainView() {  // Hiện màn hình chính, ẩn các màn hình khác
    document.getElementById('mainView').style.display = 'flex';  // Hiện phần "mainView"
    document.getElementById('deepfakeDetailView').style.display = 'none';  // Ẩn phần "deepfakeDetailView"
    document.getElementById('phishingDetailView').style.display = 'none';  // Ẩn phần "phishingDetailView"
    document.getElementById('settingsView').style.display = 'none';  // Ẩn phần "settingsView"
    const historyView = document.getElementById('historyView');  // Lấy phần tử có id "historyView"
    if (historyView) historyView.style.display = 'none';  // Có thì ẩn màn hình lịch sử
  },

  showView(viewId) {  // Hiện một màn hình, ẩn các màn hình khác
    document.getElementById('mainView').style.display = 'none';  // Ẩn phần "mainView"
    document.getElementById('deepfakeDetailView').style.display = 'none';  // Ẩn phần "deepfakeDetailView"
    document.getElementById('phishingDetailView').style.display = 'none';  // Ẩn phần "phishingDetailView"
    document.getElementById('settingsView').style.display = 'none';  // Ẩn phần "settingsView"
    const historyView = document.getElementById('historyView');  // Lấy phần tử có id "historyView"
    if (historyView) historyView.style.display = 'none';  // Có thì ẩn màn hình lịch sử
    document.getElementById(viewId).style.display = 'flex';  // Hiện màn hình được chọn
  },

  setUrl(url) {  // Hiện tên miền của trang
    const el = document.getElementById('currentUrl');  // Lấy phần tử có id "currentUrl"
    try {  // Thử chạy
      const parsed = new URL(url);  // Tách URL
      el.textContent = parsed.hostname;  // Đặt chữ hiển thị cho el
      el.title = parsed.hostname;  // Chữ hiện khi rê chuột vào el
      const https = document.getElementById('httpsLabel');  // Lấy phần tử có id "httpsLabel"
      if (https) {  // Nếu có https
        const isHttps = parsed.protocol === 'https:';  // Trang có dùng HTTPS không
        https.textContent = isHttps ? 'HTTPS' : 'HTTP';  // Đặt chữ hiển thị cho https
        https.className = `https-label ${isHttps ? 'secure' : 'insecure'}`;  // Gắn lớp CSS theo trạng thái
        https.title = isHttps  // Chữ hiện khi rê chuột
          ? 'HTTPS chỉ thể hiện kết nối được mã hóa, không khẳng định trang web an toàn.'  // khi có HTTPS
          : 'Trang web dùng kết nối HTTP chưa được mã hóa.';  // khi không có HTTPS
      }
    } catch {  // Nếu có lỗi
      el.textContent = 'Trang này không hỗ trợ quét';  // Đặt chữ hiển thị cho el
      el.title = '';  // Chữ hiện khi rê chuột vào el
      const https = document.getElementById('httpsLabel');  // Lấy phần tử có id "httpsLabel"
      if (https) {  // Nếu có https
        https.textContent = 'N/A';  // Đặt chữ hiển thị cho https
        https.className = 'https-label';  // Gắn lớp CSS "https-label"
        https.title = 'Trang đặc biệt của trình duyệt hoặc nội bộ không hỗ trợ quét.';  // Chữ hiện khi rê chuột vào https
      }
    }
  },

  setPageInfo(tab) {  // Hiện thông tin trang
    this.setUrl(tab?.url || '');  // Hiện tên miền
    const title = document.getElementById('siteTitle');  // Lấy phần tử có id "siteTitle"
    if (title) {  // Nếu có title
      title.textContent = String(tab?.title || '').trim() || 'Chưa có tiêu đề trang';  // Hiện tiêu đề trang
      title.title = title.textContent;  // Chữ hiện khi rê chuột vào title
      State.currentTitle = title.textContent;  // Lưu tiêu đề
    }
  },

  setAnalyzing() {  // Đổi giao diện sang trạng thái đang quét
    const badge = document.getElementById('riskBadge');  // Lấy phần tử có id "riskBadge"
    const urlDot = document.getElementById('urlStatusDot');  // Lấy phần tử có id "urlStatusDot"

    badge.textContent = 'Đang kiểm tra';  // Đặt chữ hiển thị cho badge
    badge.title = '';  // Chữ hiện khi rê chuột vào badge
    badge.className = 'risk-badge';  // Gắn lớp CSS "risk-badge"
    document.getElementById('gaugeValue').textContent = '--';  // Đặt chữ cho phần "gaugeValue"
    const gaugeMax = document.getElementById('gaugeMax');  // Lấy phần tử có id "gaugeMax"
    if (gaugeMax) gaugeMax.textContent = '/ 100';  // Có gaugeMax thì đặt chữ
    document.getElementById('riskStatusDot').className = 'status-dot analyzing';  // Đổi lớp CSS của "riskStatusDot"
    document.getElementById('riskStatusText').textContent = 'Đang xem xét trang và nội dung…';  // Đặt chữ cho phần "riskStatusText"
    document.getElementById('riskCard').className = 'risk-card';  // Đổi lớp CSS của "riskCard"
    document.getElementById('riskCircle').className = 'risk-score-circle';  // Đổi lớp CSS của "riskCircle"
    urlDot.className = 'url-status';  // Gắn lớp CSS "url-status"
    setScanProgressVisible(true);  // Hiện thanh tiến độ
    updateRiskScoreTypeMeta('');  // Xóa loại điểm
    const lastScanEl = document.getElementById('lastScanTime');  // Lấy phần tử có id "lastScanTime"
    if (lastScanEl) lastScanEl.hidden = true;  // Có lastScanEl thì ẩn đi

    clearRingAnimation();  // Dừng hiệu ứng vòng tròn
    // Reset sub-scores
    ['deepfake', 'phishing'].forEach(branch => {  // Duyệt hai nhánh
      const valEl = document.getElementById(`${branch}SubVal`);  // Phần hiện điểm
      const barEl = document.getElementById(`${branch}SubBar`);  // Thanh điểm
      const cardEl = document.getElementById(`${branch}Card`);  // Thẻ của nhánh
      if (valEl) { valEl.textContent = '--'; valEl.className = 'sub-score-val'; }  // Xóa điểm cũ
      if (barEl) { barEl.style.width = '0%'; barEl.className = 'progress-fill'; barEl.style.background = ''; }  // Đưa thanh về 0
      if (cardEl) cardEl.className = 'module-card';  // Đưa thẻ về mặc định
    });

    // Reset ring
    const ring = document.getElementById('ringFill');  // Lấy phần tử có id "ringFill"
    if (ring) {  // Nếu có ring
      ring.setAttribute('stroke', 'url(#ringGrad)');  // Đặt màu mặc định
      ring.style.strokeDashoffset = '238.76';  // Đặt kiểu strokeDashoffset cho ring
    }

    ['deepfake', 'phishing'].forEach(m => {  // Duyệt hai nhánh
      document.getElementById(`${m}Status`).innerHTML = '<div class="status-dot analyzing"></div>';  // Hiện chấm đang quét
      document.getElementById(`${m}Body`).innerHTML = '<div class="module-skeleton"><div class="skeleton-line"></div><div class="skeleton-line short"></div></div>';  // Hiện khung chờ
    });

    document.getElementById('xaiPanel').style.display = 'none';  // Ẩn phần "xaiPanel"
  },

  renderOverallResult(deepfakeResult = {}, phishingResult = {}, fusionResult = {}) {  // Hiện kết quả chung sau khi quét
    setScanProgressVisible(false);  // Ẩn thanh tiến độ
    updateLastScanTime();  // Cập nhật giờ quét
    const branchScore = result => result?.status === 'COMPLETED'  // Lấy điểm của một nhánh nếu đã xong
      && ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(result.score_type)  // loại điểm hợp lệ
      && Number.isFinite(result.overall_score) ? result.overall_score : null;  // và là số, không thì để trống
    const df = branchScore(deepfakeResult);  // Điểm deepfake
    const ph = branchScore(phishingResult);  // Điểm lừa đảo
    const combined = fusionResult.fusion_score_available === true  // Điểm kết hợp, chỉ dùng khi máy chủ cho phép
      && fusionResult.assessment_status === 'VALIDATED'  // đánh giá đã kiểm chứng
      && fusionResult.fusion_validation_status === 'VALIDATED'  // phần kết hợp đã kiểm chứng
      && fusionResult.status === 'COMPLETED'  // đã quét xong
      && ['CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(fusionResult.score_type)  // điểm đã hiệu chỉnh
      && Number.isFinite(fusionResult.combined_score)  // và là số
      ? fusionResult.combined_score : null;  // không đủ điều kiện thì để trống
    const assessmentStatus = fusionResult.assessment_status || fusionResult.status || 'MODEL_NOT_CONFIGURED';  // Trạng thái đánh giá
    const statusLabel = ({  // Tên hiển thị của trạng thái
      UNVALIDATED: 'Đánh giá tổng hợp chưa được kiểm định', UNAVAILABLE: 'Đánh giá tổng hợp không khả dụng',  // các mã trạng thái: chữ hiển thị
      VALIDATED: 'Đánh giá tổng hợp đã kiểm định', ERROR: 'Lỗi đánh giá tổng hợp',  // các mã trạng thái: chữ hiển thị
    })[assessmentStatus] || getPipelineStatusLabel(assessmentStatus);  // không có trong bảng thì dùng tên chung
    const riskCard = document.getElementById('riskCard');  // Lấy phần tử có id "riskCard"
    const badge = document.getElementById('riskBadge');  // Lấy phần tử có id "riskBadge"
    const dot = document.getElementById('riskStatusDot');  // Lấy phần tử có id "riskStatusDot"
    const text = document.getElementById('riskStatusText');  // Lấy phần tử có id "riskStatusText"
    const gaugeMax = document.getElementById('gaugeMax') || document.querySelector('.risk-score-max');  // Chữ nhỏ dưới vòng tròn
    const circle = document.getElementById('riskCircle');  // Lấy phần tử có id "riskCircle"
    const ring = document.getElementById('ringFill');  // Lấy phần tử có id "ringFill"
    const relationGraphPolicy = getRelationGraphDecision(fusionResult);  // Cách hiển thị theo đồ thị DOM
    const gradMap = { safe: 'url(#ringGradSafe)', warning: 'url(#ringGradWarn)', danger: 'url(#ringGradDanger)' };  // Màu theo mức rủi ro
    document.getElementById('urlStatusDot').className = 'url-status';  // Đổi lớp CSS của "urlStatusDot"
    const branchScores = [df, ph].filter(v => v !== null);  // Các điểm đã có
    const maxBranchScore = branchScores.length ? Math.max(...branchScores) : null;  // Điểm cao nhất
    const highestBranchLevel = maxBranchScore !== null ? getRiskLevel(maxBranchScore) : null;  // Mức rủi ro cao nhất
    const levelRank = { safe: 1, warning: 2, danger: 3 };  // Thứ tự các mức
    const maxLevel = (a, b) => ((levelRank[a] || 0) >= (levelRank[b] || 0) ? a : b);  // Hàm chọn mức cao hơn
    const actionAdvice = (lvl, policyDecision = '') => {  // Lời khuyên theo mức
      if (lvl === 'danger' || policyDecision === 'STRUCTURAL_CONVERGENCE') {  // Mức đỏ hoặc đồ thị thấy liên hệ mạnh
        return 'Cảnh báo cao: phát hiện dấu hiệu rủi ro rõ rệt. Không nên nhập mật khẩu, mã OTP hay thông tin cá nhân trên trang này.';  // khuyên không nhập thông tin
      }
      if (lvl === 'warning') {  // Mức vàng
        return 'Cần thận trọng: có dấu hiệu bất thường trên trang. Hãy kiểm tra kỹ địa chỉ web trước khi thao tác.';  // khuyên kiểm tra kỹ
      }
      return 'Chưa thấy dấu hiệu rủi ro rõ rệt. Bạn vẫn nên kiểm tra kỹ địa chỉ trang khi đăng nhập hoặc thanh toán.';  // Mức xanh vẫn nhắc kiểm tra địa chỉ
    };

    if (combined !== null) {  // Có điểm kết hợp
      const suppliedLevel = String(fusionResult.risk_level || '').toLowerCase();  // Mức do máy chủ trả về
      const level = ['safe', 'warning', 'danger'].includes(suppliedLevel) ? suppliedLevel : getRiskLevel(combined);  // Hợp lệ thì dùng, không thì tự tính
      const riskLabel = ({ safe: 'Rủi ro thấp', low: 'Rủi ro thấp', warning: 'Cần chú ý', medium: 'Cần chú ý', danger: 'Rủi ro cao', high: 'Rủi ro cao', critical: 'Rủi ro nghiêm trọng' })[suppliedLevel]  // Chữ mô tả mức
        || fusionResult.risk_level || getRiskLabel(combined);  // không có thì tự tạo
      riskCard.className = `risk-card ${level}`;  // Gắn lớp CSS theo trạng thái
      badge.className = `risk-badge ${level}`;  // Gắn lớp CSS theo trạng thái
      badge.textContent = riskLabel;  // Đặt chữ hiển thị cho badge
      badge.title = riskLabel;  // Chữ hiện khi rê chuột vào badge
      document.getElementById('urlStatusDot').className = `url-status ${level}`;  // Đổi lớp CSS của "urlStatusDot"
      dot.className = `status-dot ${level}`;  // Gắn lớp CSS theo trạng thái
      text.textContent = actionAdvice(level);  // Đặt chữ hiển thị cho text
      if (gaugeMax) gaugeMax.textContent = '/ 100';  // Có gaugeMax thì đặt chữ
      animateRing(combined, level);  // Chạy hiệu ứng vòng tròn
      updateRiskScoreTypeMeta(fusionResult.score_type);  // Hiện loại điểm
      if (State.currentUrl) recordScanHistory(State.currentUrl, combined, level, riskLabel);  // Lưu vào lịch sử
    } else if (relationGraphPolicy) {  // Không có điểm kết hợp nhưng có kết luận đồ thị
      const effectiveLevel = highestBranchLevel  // Mức cuối cùng
        ? maxLevel(relationGraphPolicy.level, highestBranchLevel)  // lấy mức cao hơn giữa đồ thị và các nhánh
        : relationGraphPolicy.level;  // không có điểm nhánh thì theo đồ thị
      const effectiveBadge = effectiveLevel === 'danger'  // Chữ trên nhãn
        ? 'Rủi ro cao'  // mức đỏ
        : relationGraphPolicy.decision === 'STRUCTURAL_CONVERGENCE'  // đồ thị thấy liên hệ mạnh
          ? relationGraphPolicy.badge  // thì dùng chữ của đồ thị
          : effectiveLevel === 'warning'  // mức vàng
            ? 'Cần chú ý'  // cần chú ý
            : 'Ít dấu hiệu lạ';  // còn lại
      riskCard.className = `risk-card ${effectiveLevel}`;  // Gắn lớp CSS theo trạng thái
      badge.className = `risk-badge ${effectiveLevel}`;  // Gắn lớp CSS theo trạng thái
      badge.textContent = effectiveBadge;  // Đặt chữ hiển thị cho badge
      badge.title = `${relationGraphPolicy.summary} (${statusLabel})`;  // Chữ hiện khi rê chuột vào badge
      document.getElementById('urlStatusDot').className = `url-status ${effectiveLevel}`;  // Đổi lớp CSS của "urlStatusDot"
      dot.className = `status-dot ${effectiveLevel}`;  // Gắn lớp CSS theo trạng thái
      text.textContent = actionAdvice(effectiveLevel, relationGraphPolicy.decision);  // Đặt chữ hiển thị cho text
      if (maxBranchScore !== null) {  // Có điểm của nhánh
        if (gaugeMax) gaugeMax.textContent = '/ 100';  // Có gaugeMax thì đặt chữ
        animateRing(maxBranchScore, effectiveLevel);  // Chạy hiệu ứng vòng tròn
      } else {  // Ngược lại
        document.getElementById('gaugeValue').textContent = relationGraphPolicy.gaugeText;  // Đặt chữ cho phần "gaugeValue"
        if (gaugeMax) gaugeMax.textContent = relationGraphPolicy.gaugeMax;  // Có gaugeMax thì đặt chữ
        circle.className = `risk-score-circle ${effectiveLevel}`;  // Gắn lớp CSS theo trạng thái
        if (ring) {  // Nếu có ring
          ring.setAttribute('stroke', gradMap[effectiveLevel] || 'url(#ringGrad)');  // Đặt màu theo mức
          ring.style.strokeDashoffset = String(238.76 * (1 - relationGraphPolicy.ringPercent / 100));  // Tô vòng tròn theo phần trăm
        }
      }
    } else {  // Không có cả hai
      const completedCount = branchScores.length;  // Số nhánh đã xong
      if (completedCount > 0 && ['UNVALIDATED', 'PARTIAL', 'UNAVAILABLE'].includes(assessmentStatus)) {  // Có nhánh xong nhưng chưa có đánh giá chung
        const level = highestBranchLevel || 'complete';  // Mức cao nhất của các nhánh
        const levelBadge = level === 'danger' ? 'Rủi ro cao' : level === 'warning' ? 'Cần chú ý' : 'Ít dấu hiệu lạ';  // Chữ trên nhãn
        riskCard.className = `risk-card ${level}`;  // Gắn lớp CSS theo trạng thái
        badge.className = `risk-badge ${level}`;  // Gắn lớp CSS theo trạng thái
        badge.textContent = levelBadge;  // Đặt chữ hiển thị cho badge
        badge.title = statusLabel;  // Chữ hiện khi rê chuột vào badge
        document.getElementById('urlStatusDot').className = `url-status ${level}`;  // Đổi lớp CSS của "urlStatusDot"
        dot.className = `status-dot ${level}`;  // Gắn lớp CSS theo trạng thái
        text.textContent = actionAdvice(level);  // Đặt chữ hiển thị cho text
        if (gaugeMax) gaugeMax.textContent = '/ 100';  // Có gaugeMax thì đặt chữ
        animateRing(maxBranchScore, level);  // Chạy hiệu ứng vòng tròn
        const branchScoreType = (ph !== null && ph === maxBranchScore)  // Loại điểm của nhánh cao nhất
          ? phishingResult?.score_type  // nhánh lừa đảo
          : deepfakeResult?.score_type;  // hoặc nhánh deepfake
        updateRiskScoreTypeMeta(branchScoreType);  // Hiện loại điểm
        if (State.currentUrl) recordScanHistory(State.currentUrl, maxBranchScore, level, levelBadge);  // Lưu vào lịch sử
      } else {  // Chưa có nhánh nào xong
        riskCard.className = 'risk-card';  // Gắn lớp CSS "risk-card"
        badge.className = 'risk-badge';  // Gắn lớp CSS "risk-badge"
        badge.textContent = statusLabel;  // Đặt chữ hiển thị cho badge
        badge.title = statusLabel;  // Chữ hiện khi rê chuột vào badge
        dot.className = `status-dot ${fusionResult.status === 'PROCESSING' ? 'analyzing' : 'idle'}`;  // Gắn lớp CSS theo trạng thái
        text.textContent = localizeUiText(fusionResult.overall_assessment?.summary || fusionResult.recommendation) || (fusionResult.status === 'PROCESSING' ? 'Đang kiểm tra, vui lòng chờ một chút…' : 'Chưa đủ thông tin để đưa ra đánh giá chung.');  // Đặt chữ hiển thị cho text
        document.getElementById('gaugeValue').textContent = '--';  // Đặt chữ cho phần "gaugeValue"
        if (gaugeMax) gaugeMax.textContent = '/ 100';  // Có gaugeMax thì đặt chữ
        circle.className = 'risk-score-circle';  // Gắn lớp CSS "risk-score-circle"
        if (ring) ring.style.strokeDashoffset = '238.76';  // Có ring thì đặt kiểu strokeDashoffset
      }
    }
    for (const [name, score, branchResult] of [['deepfake', df, deepfakeResult], ['phishing', ph, phishingResult]]) {  // Duyệt hai nhánh để hiện điểm riêng
      const value = document.getElementById(`${name}SubVal`);  // Phần hiện điểm
      const bar = document.getElementById(`${name}SubBar`);  // Thanh điểm
      if (score === null) {  // Không có điểm
        const isNoFaceMedia = name === 'deepfake' && branchResult?.status === 'NO_DATA';  // Nhánh ảnh không tìm thấy khuôn mặt
        value.textContent = isNoFaceMedia ? 'Không có mặt' : getPipelineStatusLabel(branchResult?.status || 'NO_DATA');  // Đặt chữ hiển thị cho value
        value.className = 'sub-score-val';  // Gắn lớp CSS "sub-score-val"
        bar.className = 'progress-fill';  // Gắn lớp CSS "progress-fill"
        bar.style.background = '';  // Đặt kiểu background cho bar
        bar.style.width = '0%';  // Đặt kiểu width cho bar
      } else {  // Ngược lại
        const branchLevel = getRiskLevel(score);  // Mức rủi ro của nhánh
        value.textContent = score.toFixed(1);  // Đặt chữ hiển thị cho value
        value.className = `sub-score-val score-${branchLevel}`;  // Gắn lớp CSS theo trạng thái
        bar.style.width = `${score}%`;  // Đặt kiểu width cho bar
        bar.className = `progress-fill fill-${branchLevel}`;  // Gắn lớp CSS theo trạng thái
        bar.style.background = '';  // Đặt kiểu background cho bar
      }
    }
  },

  renderSingleBranchResult(name, result) {  // Hiện kết quả khi chỉ quét một nhánh
    setScanProgressVisible(false);  // Ẩn thanh tiến độ
    updateLastScanTime();  // Cập nhật giờ quét
    const score = result?.status === 'COMPLETED'  // Lấy điểm nếu đã xong
      && ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(result?.score_type)  // loại điểm hợp lệ
      && Number.isFinite(result?.overall_score) ? result.overall_score : null;  // và là số, không thì để trống
    const branchLevel = score !== null ? getRiskLevel(score) : null;  // Mức rủi ro
    if (score !== null && State.currentUrl) {  // Có điểm và có địa chỉ trang
      recordScanHistory(State.currentUrl, score, branchLevel, `${name === 'phishing' ? 'Trang web' : 'Ảnh/video'} · ${getRiskLabel(score)}`);  // lưu vào lịch sử
    }
    const label = score === null  // Chữ trên nhãn
      ? `${getPipelineStatusLabel(result?.status || 'MODEL_NOT_CONFIGURED')}${name === 'phishing' && result?.heuristic_analysis ? ' · kiểm tra dấu hiệu cơ bản' : ''}`  // chưa có điểm: hiện trạng thái
      : `${name === 'phishing' ? 'Trang web' : 'Ảnh & video'} · ${getRiskLabel(score)}`;  // có điểm: hiện mức rủi ro
    const cardState = branchLevel || 'idle';  // Trạng thái của thẻ
    document.getElementById('riskCard').className = `risk-card ${cardState}`;  // Đổi lớp CSS của "riskCard"
    document.getElementById('riskBadge').className = `risk-badge ${cardState}`;  // Đổi lớp CSS của "riskBadge"
    document.getElementById('riskBadge').textContent = label;  // Đặt chữ cho phần "riskBadge"
    document.getElementById('riskStatusDot').className = `status-dot ${cardState}`;  // Đổi lớp CSS của "riskStatusDot"
    const urlDot = document.getElementById('urlStatusDot');  // Lấy phần tử có id "urlStatusDot"
    if (urlDot) urlDot.className = `url-status ${branchLevel || ''}`.trim();  // Đổi màu chấm cạnh địa chỉ
    document.getElementById('riskStatusText').textContent = name === 'phishing' && isVerificationInterstitial(State.currentTitle)  // Chữ mô tả kết quả
      ? 'Trang hiện chỉ hiển thị bước xác minh/bảo vệ. Kết quả có thể không phản ánh trang gốc.'  // trang đang ở bước xác minh
      : name === 'phishing'  // nhánh lừa đảo
        ? 'Đây là kết quả riêng của trang web, chưa có đánh giá chung.'  // nói rõ đây chỉ là kết quả của trang
        : 'Đây là kết quả riêng của ảnh/video, chưa có đánh giá chung.';  // nói rõ đây chỉ là kết quả của ảnh/video
    const gaugeMax = document.getElementById('gaugeMax');  // Lấy phần tử có id "gaugeMax"
    const ring = document.getElementById('ringFill');  // Lấy phần tử có id "ringFill"
    const circle = document.getElementById('riskCircle');  // Lấy phần tử có id "riskCircle"
    if (score !== null) {  // Có điểm
      if (gaugeMax) gaugeMax.textContent = '/ 100';  // Có gaugeMax thì đặt chữ
      animateRing(score, getRiskLevel(score));  // Chạy hiệu ứng vòng tròn
      updateRiskScoreTypeMeta(result?.score_type);  // Hiện loại điểm
    } else {  // Ngược lại
      updateRiskScoreTypeMeta('');  // Xóa loại điểm
      document.getElementById('gaugeValue').textContent = '--';  // Đặt chữ cho phần "gaugeValue"
      if (gaugeMax) gaugeMax.textContent = '/ 100';  // Có gaugeMax thì đặt chữ
      circle.className = 'risk-score-circle';  // Gắn lớp CSS "risk-score-circle"
      if (ring) ring.style.strokeDashoffset = '238.76';  // Có ring thì đặt kiểu strokeDashoffset
    }
    for (const branch of ['deepfake', 'phishing']) {  // Duyệt hai nhánh
      const selected = branch === name;  // Nhánh này có phải nhánh vừa quét không
      const value = document.getElementById(`${branch}SubVal`);  // Phần hiện điểm
      const bar = document.getElementById(`${branch}SubBar`);  // Thanh điểm
      value.textContent = selected && score !== null ? score.toFixed(0) : selected ? getPipelineStatusLabel(result?.status || 'MODEL_NOT_CONFIGURED') : '--';  // Đặt chữ hiển thị cho value
      if (selected && score !== null) {  // Nhánh vừa quét và có điểm
        const branchLevel = getRiskLevel(score);  // Mức rủi ro
        value.className = `sub-score-val score-${branchLevel}`;  // Gắn lớp CSS theo trạng thái
        bar.style.width = `${score}%`;  // Đặt kiểu width cho bar
        bar.className = `progress-fill fill-${branchLevel}`;  // Gắn lớp CSS theo trạng thái
        bar.style.background = '';  // Đặt kiểu background cho bar
      } else {  // Ngược lại
        value.className = 'sub-score-val';  // Gắn lớp CSS "sub-score-val"
        bar.className = 'progress-fill';  // Gắn lớp CSS "progress-fill"
        bar.style.background = '';  // Đặt kiểu background cho bar
        bar.style.width = '0%';  // Đặt kiểu width cho bar
      }
    }
  },

  renderDeepfakeModule(result = {}) {  // Hiện thẻ kết quả deepfake
    const score = result.status === 'COMPLETED'  // Lấy điểm nếu đã xong
      && ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(result.score_type)  // loại điểm hợp lệ
      && Number.isFinite(result.overall_score) ? result.overall_score : null;  // và là số, không thì để trống
    const level = score !== null ? getRiskLevel(score) : result.status === 'COMPLETED' ? 'complete' : 'idle';  // Mức hiển thị của thẻ
    const card = document.getElementById('deepfakeCard');  // Lấy phần tử có id "deepfakeCard"
    card.className = `module-card ${level}`;  // Gắn lớp CSS theo trạng thái
    document.getElementById('deepfakeStatus').innerHTML = `<div class="status-dot ${result.status === 'PROCESSING' ? 'analyzing' : level}"></div>`;  // Đặt nội dung cho phần "deepfakeStatus"
    const hasHeatmap = (result.items || []).flatMap(item => item.artifacts || []).some(value => typeof value === 'string' && value.startsWith('data:image/jpeg;base64,'));  // Có ảnh vùng chú ý (heatmap) không
    const heatmapNote = hasHeatmap ? '<div class="module-extra-note">Có vùng ảnh đáng chú ý trong chi tiết</div>' : '';  // Có thì hiện thêm ghi chú
    const barClass = score !== null ? `mini-bar-fill ${getBarClass(score)}` : 'mini-bar-fill';  // Lớp CSS của thanh điểm
    const barStyle = `width:${score ?? 0}%`;  // Độ dài thanh điểm
    const noDataLabel = result.status === 'NO_DATA'  // Chữ khi không có điểm
      ? 'Không có ảnh khuôn mặt phù hợp'  // không có khuôn mặt
      : getPipelineStatusLabel(result.status || 'NO_DATA');  // hoặc trạng thái chung
    const idleDetail = result.error  // Lời giải thích khi không có điểm
      ? localizeUiText(result.error)  // có lỗi thì hiện lỗi
      : (result.status === 'NO_DATA'  // không có dữ liệu
        ? 'Trang này không có ảnh khuôn mặt phù hợp để kiểm tra (không phải lỗi).'  // nói rõ đây không phải lỗi
        : getPipelineStatusLabel(result.status || 'NO_DATA'));  // còn lại hiện trạng thái
    document.getElementById('deepfakeCount').textContent = score === null  // Đặt chữ cho phần "deepfakeCount"
      ? noDataLabel  // không có điểm: hiện trạng thái
      : `${result.media_count ?? 0} mục · ${result.flagged_count ?? 0} bị gắn cờ${result.status === 'MOCK' ? ' · THỬ NGHIỆM' : ''}`;  // có điểm: hiện số mục và số bị cảnh báo
    document.getElementById('deepfakeBody').innerHTML = score === null  // Đặt nội dung cho thẻ deepfake
      ? `<div class="module-idle-state">${escapeHtml(idleDetail)}</div>`  // không có điểm: hiện lời giải thích
      : `<div class="module-score-display"><span class="module-score-val score-${level}">${score.toFixed(1)}</span><span class="module-score-label">Điểm phân tích / 100 · ${escapeHtml(getClassificationLabel(result.classification))}</span></div><div class="mini-bar"><div class="${barClass}" style="${barStyle}"></div></div>${heatmapNote}`;  // có điểm: hiện điểm và thanh điểm
  },

  renderPhishingModule(result = {}) {  // Hiện thẻ kết quả lừa đảo
    const score = result.status === 'COMPLETED'  // Lấy điểm nếu đã xong
      && ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(result.score_type)  // loại điểm hợp lệ
      && Number.isFinite(result.overall_score) ? result.overall_score : null;  // và là số, không thì để trống
    const heuristic = result.heuristic_analysis;  // Kết quả theo luật
    const level = score !== null ? getRiskLevel(score) : result.status === 'COMPLETED' ? 'complete' : 'idle';  // Mức hiển thị của thẻ
    const barClass = score !== null ? `mini-bar-fill ${getBarClass(score)}` : 'mini-bar-fill';  // Lớp CSS của thanh điểm
    const barStyle = `width:${score ?? 0}%`;  // Độ dài thanh điểm
    document.getElementById('phishingCard').className = `module-card ${level}`;  // Đổi lớp CSS của "phishingCard"
    document.getElementById('phishingStatus').innerHTML = `<div class="status-dot ${result.status === 'PROCESSING' ? 'analyzing' : level}"></div>`;  // Đặt nội dung cho phần "phishingStatus"
    document.getElementById('phishingSignals').textContent = score === null  // Đặt chữ cho phần tín hiệu
      ? `${getPipelineStatusLabel(result.status || 'NO_DATA')}${heuristic ? ` · ${result.rule_indicators?.length || 0} dấu hiệu theo luật` : ''}`  // không có điểm: hiện trạng thái và số dấu hiệu theo luật
      : `${result.signals_count ?? 0} tín hiệu${result.status === 'MOCK' ? ' · THỬ NGHIỆM' : ''}`;  // có điểm: hiện số tín hiệu
    document.getElementById('phishingBody').innerHTML = score === null  // Đặt nội dung cho thẻ lừa đảo
      ? `<div class="module-idle-state">${escapeHtml(result.error || getPipelineStatusLabel(result.status || 'NO_DATA'))}</div>${heuristic && Number.isFinite(Number(heuristic.score)) ? `<div class="module-score-display"><span class="module-score-val">${Number(heuristic.score).toFixed(0)}</span><span class="module-score-label">Mức cảnh báo sơ bộ / 100 · ${escapeHtml(getClassificationLabel(heuristic.risk_level || 'tạm thời'))}</span></div><div class="empty-detail-desc">${escapeHtml(heuristic.disclaimer || 'Điểm thấp không đủ để kết luận trang an toàn.')}</div>` : ''}`  // không có điểm: hiện trạng thái và điểm theo luật
      : `<div class="module-score-display"><span class="module-score-val score-${level}">${score.toFixed(1)}</span><span class="module-score-label">Điểm phân tích / 100 · ${escapeHtml(getClassificationLabel(result.classification))}</span></div><div class="mini-bar"><div class="${barClass}" style="${barStyle}"></div></div>`;  // có điểm: hiện điểm và thanh điểm
  },

  renderXAI(deepfakeResult, phishingResult, fusionResult = {}) {  // Hiện phần giải thích vì sao ra kết quả (XAI)
    const panel = document.getElementById('xaiPanel');  // Lấy phần tử có id "xaiPanel"
    if (!State.settings.showXai) {  // Người dùng đã tắt phần giải thích
      panel.style.display = 'none';  // thì ẩn đi
      return;  // dừng hàm tại đây
    }

    panel.style.display = 'block';  // Hiện phần giải thích
    const container = document.getElementById('xaiFactors');  // Lấy phần tử có id "xaiFactors"
    const renderHighlight = (item, fallbackTag) => {  // Hàm vẽ một yếu tố giải thích
      const badge = formatXaiBadge(item, fallbackTag);  // Nhãn của yếu tố
      const evidenceLines = (item.evidence || []).slice(0, 2)  // Tối đa 2 dòng bằng chứng
        .map(value => `<div class="signal-desc">${escapeHtml(localizeUiText(value))}</div>`).join('');  // mỗi bằng chứng một dòng
      return `<div class="xai-factor"><div class="xai-factor-header"><span class="xai-factor-name">${escapeHtml(localizeUiText(item.name))}</span>${badge}</div>${evidenceLines}</div>`;  // Trả về HTML của yếu tố
    };

    const dfItems = Array.isArray(deepfakeResult?.explanation?.items) ? deepfakeResult.explanation.items : [];  // Giải thích của nhánh deepfake
    const phModelItems = Array.isArray(phishingResult?.model_explanation?.items) ? phishingResult.model_explanation.items : [];  // Giải thích của mô hình lừa đảo
    const phRuleItems = Array.isArray(phishingResult?.rule_explanation?.items) ? phishingResult.rule_explanation.items : [];  // Giải thích của bộ luật

    const sortedModelItems = [...phModelItems].sort((a, b) => Math.abs(Number(b.contribution) || 0) - Math.abs(Number(a.contribution) || 0));  // Xếp theo mức đóng góp, lớn trước
    const sortedRuleItems = [...phRuleItems].sort((a, b) => (Number(b.rule_points) || 0) - (Number(a.rule_points) || 0));  // Xếp theo điểm luật, lớn trước

    const dfFallbackTag = item => {  // Hàm tạo nhãn cho ảnh
      if (!item?.scope) return 'Ảnh & video';  // Không rõ ảnh nào thì dùng nhãn chung
      const scoped = State.mediaItems.find(m => m.id === item.scope) || { id: item.scope };  // Tìm ảnh theo mã
      return getMediaDisplayName(scoped);  // Trả về tên ảnh
    };

    const highlights = [  // Các yếu tố nổi bật, mỗi loại tối đa 2
      ...dfItems.slice(0, 2).map(item => renderHighlight(item, dfFallbackTag(item))),  // từ nhánh deepfake
      ...sortedRuleItems.slice(0, 2).map(item => renderHighlight(item, 'Dấu hiệu trang')),  // từ bộ luật
      ...sortedModelItems.slice(0, 2).map(item => renderHighlight(item, 'Phân tích trang')),  // từ mô hình lừa đảo
    ];

    const totalAvailable = dfItems.length + phModelItems.length + phRuleItems.length;  // Tổng số yếu tố có được
    const fusionNote = localizeUiText(fusionResult?.overall_assessment?.summary || fusionResult?.recommendation);  // Câu tóm tắt chung
    const relation = fusionResult?.media_relation || {};  // Thông tin liên hệ ảnh - trang
    const joint = fusionResult?.multimodal_fusion;  // Kết quả đồ thị DOM
    const decisionNames = {  // Tên hiển thị của từng kết luận
      STRUCTURAL_CONVERGENCE: 'Ảnh nghi giả gắn trực tiếp với nút bấm hoặc biểu mẫu quan trọng',  // mã trạng thái: chữ hiển thị
      REVIEW_RELATIONAL_SUPPORT: 'Ảnh và nút bấm nằm gần nhau, bạn nên kiểm tra kỹ trước khi bấm',  // mã trạng thái: chữ hiển thị
      BRANCH_CONVERGENCE: 'Cả trang web và ảnh đều có dấu hiệu bất thường',  // mã trạng thái: chữ hiển thị
      BRANCH_CONVERGENCE_NO_LINKED_ACTION: 'Cả trang web và ảnh đều có dấu hiệu bất thường',  // mã trạng thái: chữ hiển thị
      NO_JOINT_SUPPORT: 'Chưa đủ dữ liệu để đối chiếu giữa ảnh và trang web',  // mã trạng thái: chữ hiển thị
      SINGLE_MODALITY_SIGNAL: 'Chỉ một phần nội dung trên trang có dấu hiệu cảnh báo',  // mã trạng thái: chữ hiển thị
      NO_CONVERGING_EVIDENCE: 'Chưa thấy dấu hiệu kết hợp bất thường giữa ảnh và nút bấm',  // mã trạng thái: chữ hiển thị
    };
    const domLinkLabels = {  // Tên hiển thị của vị trí ảnh so với nút
      DIRECT_IMAGE_ACTION: 'Ảnh gắn trực tiếp vào nút bấm / liên kết',  // mã trạng thái: chữ hiển thị
      SAME_SEMANTIC_CONTAINER: 'Ảnh nằm cùng khối nội dung với nút / biểu mẫu',  // mã trạng thái: chữ hiển thị
      SAME_PARENT: 'Ảnh nằm gần nút bấm trong cùng khung bố cục',  // mã trạng thái: chữ hiển thị
      NONE: 'Không có liên kết trực tiếp',  // mã trạng thái: chữ hiển thị
    };
    const contextSourceLabels = {  // Tên hiển thị của nguồn chữ đi kèm
      FIGCAPTION: 'Chú thích dưới ảnh',  // mã trạng thái: chữ hiển thị
      ALT: 'Mô tả ảnh',  // mã trạng thái: chữ hiển thị
      NEARBY_TEXT: 'Văn bản ngay cạnh ảnh',  // mã trạng thái: chữ hiển thị
      NONE: 'Không có văn bản đi kèm',  // mã trạng thái: chữ hiển thị
    };
    const strengthLabels = {  // Tên hiển thị của độ mạnh liên kết
      STRONG: { text: 'Liên kết mạnh', cls: 'strong' },  // mạnh
      MODERATE: { text: 'Liên kết trung bình', cls: 'moderate' },  // trung bình
      WEAK: { text: 'Liên kết yếu', cls: 'weak' },  // yếu
      NONE: { text: 'Chưa thấy liên kết', cls: 'none' },  // không có
    };
    const jointCards = (joint?.media_evidence || []).map(item => {  // Tạo thẻ cho từng ảnh
      const score = item.deepfake_score == null ? '' : `${escapeHtml(String(item.deepfake_score))}/100`;  // Điểm deepfake của ảnh
      const strengthKey = String(item.relation_strength || 'NONE').toUpperCase();  // Độ mạnh liên kết
      const strength = strengthLabels[strengthKey] || strengthLabels.NONE;  // lấy tên hiển thị
      const actionLabel = item.action_text ? `“${escapeHtml(String(item.action_text))}”` : (item.sensitive_action_flag ? 'Nút/biểu mẫu quan trọng' : 'Nút bấm bình thường');  // Chữ trên nút liên quan
      const domLinkRaw = String(item.dom_link || 'NONE').toUpperCase();  // Vị trí ảnh so với nút
      const domLinkText = escapeHtml(domLinkLabels[domLinkRaw] || item.dom_link || 'Không rõ');  // lấy tên hiển thị
      const contextRaw = String(item.context_source || 'NONE').toUpperCase();  // Nguồn chữ đi kèm
      const contextText = escapeHtml(contextSourceLabels[contextRaw] || item.context_source || 'Không có');  // lấy tên hiển thị
      const decisionLabel = escapeHtml(String(decisionNames[item.decision] || item.decision || 'chưa phân loại'));  // Kết luận của ảnh này
      const matchedMedia = State.mediaItems.find(m => m.id === item.media_id) || { id: item.media_id };  // Tìm ảnh theo mã
      const mediaTitle = item.media_id ? getMediaDisplayName(matchedMedia) : 'Ảnh';  // Tên ảnh
      return `<div class="dom-flow-card">`  // Khung thẻ
        + `<div class="dom-flow-head">`  // phần đầu
        + `<span class="dom-flow-title">${escapeHtml(mediaTitle)} · ${decisionLabel}</span>`  // tên ảnh và kết luận
        + `<span class="dom-strength-pill ${strength.cls}">${strength.text}</span>`  // độ mạnh liên kết
        + `</div>`  // hết phần đầu
        + `<div class="dom-flow-diagram">`  // sơ đồ: trang - nút - ảnh
        + `<div class="dom-flow-node ${item.page_phishing_flag ? 'flagged' : 'safe'}"><strong>Trang web</strong><small>${item.page_phishing_flag ? 'Nghi ngờ lừa đảo' : 'Bình thường'}</small></div>`  // ô trang web
        + `<span class="dom-flow-arrow">→</span>`  // mũi tên
        + `<div class="dom-flow-node ${item.sensitive_action_flag ? 'flagged' : ''}"><strong>${actionLabel}</strong><small>${item.sensitive_action_flag ? 'Nút/biểu mẫu quan trọng' : 'Nút bấm bình thường'}</small></div>`  // ô nút bấm
        + `<span class="dom-flow-arrow">←</span>`  // mũi tên
        + `<div class="dom-flow-node ${item.deepfake_flag ? 'flagged' : 'safe'}"><strong>Ảnh/Video</strong><small>${item.deepfake_flag ? 'Nghi ngờ giả' : 'Bình thường'}${score ? ` (${score})` : ''}</small></div>`  // ô ảnh/video
        + `</div>`  // hết sơ đồ
        + `<div class="dom-flow-meta">Vị trí trên trang: <strong>${domLinkText}</strong> · Ngữ cảnh: <strong>${contextText}</strong></div>`  // vị trí và ngữ cảnh
        + `</div>`;  // hết thẻ
    });
    const jointRows = jointCards.length > 2  // Có hơn 2 ảnh
      ? `${jointCards.slice(0, 2).join('')}<div class="dom-flow-extra" hidden>${jointCards.slice(2).join('')}</div><button type="button" class="dom-flow-toggle" data-extra-count="${jointCards.length - 2}" aria-expanded="false">Xem thêm ${jointCards.length - 2} ảnh khác</button>`  // hiện 2 ảnh đầu, còn lại ẩn sau nút xem thêm
      : jointCards.join('');  // không thì hiện hết
    const jointPanel = joint?.method  // Khung kết quả đồ thị DOM
      ? `<div class="detail-section multimodal-fusion-card"><div class="detail-section-title">Đối chiếu giữa Ảnh & Nút bấm trên trang</div>`  // tiêu đề
        + `<div class="module-score-label">${escapeHtml(String(decisionNames[joint.decision] || joint.decision))} · nhận định dựa trên bố cục trang web</div>`  // kết luận
        + `<div class="signal-desc">Trang web: ${joint.components?.page_phishing_flag ? 'có dấu hiệu đáng ngờ' : 'chưa thấy dấu hiệu lạ'}`  // tín hiệu của trang web
        + ` · Ảnh/Video: đã kiểm tra ${escapeHtml(String(joint.components?.media_completed_count ?? 0))}/${escapeHtml(String(joint.components?.media_results_count ?? 0))} ảnh</div>`  // số ảnh/video đã kiểm tra
        + (jointRows || '<div class="empty-detail-desc">Chưa có ảnh hoàn tất để đối chiếu vị trí trên trang.</div>')  // các thẻ ảnh, không có thì báo trống
        + `<details class="tech-details"><summary>Lưu ý thêm</summary><div class="signal-desc">${escapeHtml(localizeUiText(String(joint.limitation || relation.limitation || 'Mức liên kết phản ánh vị trí gần nhau giữa ảnh và nút bấm trên trang, chỉ mang tính tham khảo.')))}</div></details></div>`  // phần lưu ý thêm
      : '';  // không có kết quả đồ thị thì để trống
    const statusParts = [];  // Các câu trạng thái
    if (!dfItems.length && deepfakeResult?.explanation?.message) {  // Nhánh deepfake không có giải thích
      statusParts.push(`Ảnh & video: ${localizeUiText(deepfakeResult.explanation.message)}`);  // thêm lý do
    }
    if (!phModelItems.length && phishingResult?.model_explanation?.message) {  // Mô hình lừa đảo không có giải thích
      statusParts.push(`Trang web: ${localizeUiText(phishingResult.model_explanation.message)}`);  // thêm lý do
    }

    const parts = [];  // Các phần sẽ hiện
    if (highlights.length) {  // Có yếu tố nổi bật
      parts.push(highlights.join(''));  // thì thêm vào
    } else if (statusParts.length) {  // Không có nhưng có câu trạng thái
      parts.push(statusParts.map(msg => `<div class="signal-desc">${escapeHtml(msg)}</div>`).join(''));  // thì hiện câu trạng thái
    } else {  // Ngược lại
      parts.push('<div class="empty-detail-desc">Chưa có thông tin giải thích chi tiết cho kết quả này.</div>');  // báo chưa có giải thích
    }
    if (fusionNote) {  // Có câu tóm tắt
      parts.push(`<div class="xai-summary-note">${escapeHtml(fusionNote)}</div>`);  // thì thêm vào
    }
    if (jointPanel) parts.push(jointPanel);  // Có kết quả đồ thị thì thêm vào
    if (totalAvailable > 4) {  // Còn nhiều yếu tố chưa hiện
      parts.push(`<div class="xai-more-hint">Đang hiện ${Math.min(highlights.length, totalAvailable)} dấu hiệu nổi bật nhất (tổng cộng ${totalAvailable}). Bấm “Chi tiết →” ở mỗi thẻ trên để xem thêm.</div>`);  // thì ghi rõ đang hiện bao nhiêu
    }
    container.innerHTML = parts.join('');  // Đặt nội dung cho container
    container.querySelectorAll('.dom-flow-toggle').forEach(toggleBtn => {  // Duyệt các nút xem thêm
      toggleBtn.addEventListener('click', () => {  // Khi bấm vào toggleBtn
        const extra = toggleBtn.previousElementSibling;  // Phần đang ẩn
        if (!extra) return;  // Không có extra thì dừng
        const expanded = !extra.hidden;  // Đang mở hay không
        extra.hidden = expanded;  // Đổi trạng thái
        toggleBtn.setAttribute('aria-expanded', String(!expanded));  // Báo trạng thái cho trình đọc màn hình
        toggleBtn.textContent = expanded  // Đổi chữ trên nút
          ? `Xem thêm ${toggleBtn.dataset.extraCount || ''} ảnh khác`  // khi đã thu gọn
          : 'Thu gọn bớt';  // khi đang mở
      });
    });
  },
};

function formatXaiBadge(item, fallbackTag = '') {  // Tạo nhãn cho một yếu tố giải thích
  if (Number.isFinite(item?.contribution)) {  // Có mức đóng góp
    const val = Number(item.contribution);  // đổi sang số
    return val >= 0  // Dương hay âm
      ? '<span class="xai-tag xai-tag-risk">Tăng nguy cơ</span>'  // dương: tăng nguy cơ
      : '<span class="xai-tag xai-tag-safe">Ủng hộ an toàn</span>';  // âm: nghiêng về an toàn
  }
  if (item?.explanation_type === 'heuristic_rule' || Number.isFinite(item?.rule_points)) {  // Là dấu hiệu theo luật
    const pts = Number.isFinite(item?.rule_points) ? ` (+${item.rule_points}đ)` : '';  // Số điểm của luật
    return `<span class="xai-tag xai-tag-rule">Dấu hiệu cảnh báo${pts}</span>`;  // Trả về nhãn cảnh báo
  }
  if (fallbackTag) {  // Có nhãn dự phòng
    return `<span class="xai-tag xai-tag-info">${escapeHtml(fallbackTag)}</span>`;  // thì dùng nhãn đó
  }
  return '';  // trả về chuỗi rỗng
}

// ============================================================
// CHROME API SAFE HELPERS (Tương thích cả Extension & Preview)
// ============================================================
async function safeGetActiveTab() {  // Lấy tab đang mở, không bị lỗi khi thiếu quyền
  try {  // Thử chạy
    if (typeof chrome !== 'undefined' && chrome.tabs && chrome.tabs.query) {  // Trình duyệt có hỗ trợ
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });  // Tìm tab đang mở
      if (tab && tab.url) return tab;  // Có địa chỉ thì trả về
    }
  } catch (e) {  // Nếu có lỗi
    console.warn('[AI Web] chrome.tabs not available, using fallback:', e);  // ghi cảnh báo
  }
  return { id: null, url: '' };  // Không có thì trả về tab trống
}

async function safeStorageGet(key) {  // Đọc dữ liệu đã lưu
  try {  // Thử chạy
    if (typeof chrome !== 'undefined' && chrome.storage && chrome.storage.local) {  // Có bộ nhớ của tiện ích
      return await chrome.storage.local.get(key);  // đọc từ đó
    }
  } catch (e) { }  // Lỗi thì thử cách khác
  try {  // Thử chạy
    const raw = localStorage.getItem(key);  // Đọc từ localStorage
    return raw ? JSON.parse(raw) : {};  // Có thì đổi từ JSON
  } catch (e) { return {}; }  // Lỗi thì trả về trống
}

async function safeStorageSet(data) {  // Lưu dữ liệu
  try {  // Thử chạy
    if (typeof chrome !== 'undefined' && chrome.storage && chrome.storage.local) {  // Có bộ nhớ của tiện ích
      return await chrome.storage.local.set(data);  // lưu vào đó
    }
  } catch (e) { }  // Lỗi thì thử cách khác
  try {  // Thử chạy
    for (const [k, v] of Object.entries(data)) {  // Duyệt từng mục
      localStorage.setItem(k, JSON.stringify(v));  // lưu vào localStorage dạng JSON
    }
  } catch (e) { }  // Lỗi thì bỏ qua
}

// ============================================================
// DEEPFAKE DETAIL VIEW
// ============================================================
const MAX_SCAN_IMAGES = 10;  // Quét tối đa 10 ảnh một lần
const MAX_FULL_SCAN_IMAGES = 5;  // Quét cả trang thì tối đa 5 ảnh
const MAX_VIDEO_SECONDS = 120;  // Đoạn video dài tối đa 120 giây

function escapeHtml(value) {  // Đổi ký tự đặc biệt để chống chèn mã HTML
  return String(value ?? '').replace(/[&<>"']/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[ch]);  // thay 5 ký tự nguy hiểm
}

function getMediaIndexSuffix(id) {  // Lấy số thứ tự từ mã ảnh
  const match = /_(\d+)$/.exec(String(id || ''));  // Tìm số ở cuối mã
  return match ? ` #${Number(match[1]) + 1}` : '';  // Có thì trả về dạng " #1"
}

function resolveMediaItem(item) {  // Ghép kết quả quét với thông tin ảnh trên trang
  if (!item?.id || !Array.isArray(State.mediaItems)) return item;  // Thiếu thông tin thì giữ nguyên
  const live = State.mediaItems.find(m => m.id === item.id);  // Tìm ảnh theo mã
  return live ? { ...live, ...item, alt: item.alt || live.alt, title: item.title || live.title, thumbnail: item.thumbnail || live.thumbnail, src: (item.src && item.src !== item.id) ? item.src : live.src } : item;  // Có thì ghép thông tin, không thì giữ nguyên
}

function getMediaDisplayName(rawItem) {  // Tạo tên dễ đọc cho ảnh/video
  const item = resolveMediaItem(rawItem);  // Ghép thông tin
  const fallback = item?.type === 'video' || item?.type === 'video_embed' ? 'Video' : 'Ảnh';  // Tên mặc định
  const indexSuffix = getMediaIndexSuffix(item?.id);  // Số thứ tự
  const label = String(item?.alt || item?.title || item?.name || '').trim();  // Tên có sẵn
  if (label && !/^(?:https?:)?\/\//i.test(label) && !/^(?:image|img|photo|video|thumbnail|picture)$/i.test(label)) {  // Tên có nghĩa, không phải link hay chữ chung chung
    return label;  // thì dùng luôn
  }

  let source = String(item?.src || '').trim();  // Địa chỉ ảnh
  if (!source || source === item?.id) return `${fallback}${indexSuffix || ''}`;  // Không có địa chỉ thì dùng tên mặc định
  try {  // Thử chạy
    const url = new URL(source, document.baseURI);  // Ghép thành URL đầy đủ
    if (url.protocol === 'data:') return `${fallback} nhúng${indexSuffix}`;  // Ảnh nhúng trong trang
    if (url.protocol === 'blob:') return `${fallback} đang phát${indexSuffix}`;  // Video đang phát từ bộ nhớ
    const wrappedUrl = url.searchParams.get('url') || url.searchParams.get('src');  // Địa chỉ thật nằm trong tham số
    if (wrappedUrl && /^https?:\/\//i.test(wrappedUrl)) {  // Có địa chỉ thật
      try { source = new URL(wrappedUrl).pathname; } catch { source = wrappedUrl; }  // thì lấy đường dẫn của nó
    } else {  // Ngược lại
      source = url.pathname;  // lấy đường dẫn
    }
    const lastSegment = source.split('/').filter(Boolean).pop();  // Tên file ở cuối đường dẫn
    if (lastSegment) {  // Có tên file
      let decoded = lastSegment;  // giá trị ban đầu
      try { decoded = decodeURIComponent(lastSegment); } catch { /* keep raw */ }  // Đổi ký tự mã hóa về chữ, lỗi thì giữ nguyên
      if (/^[a-f0-9_-]{28,}(?:\.[a-z0-9]+)?$/i.test(decoded)) {  // Tên là chuỗi mã dài
        return `${fallback}${indexSuffix} (${decoded.slice(0, 12)}…)`;  // chỉ hiện 12 ký tự đầu
      }
      return decoded;  // Trả về tên file
    }
    return `${url.hostname}${indexSuffix}` || `${fallback}${indexSuffix}`;  // Không có tên file thì dùng tên miền
  } catch {  // Nếu có lỗi
    const lastSegment = source.split(/[?#]/, 1)[0].split(/[\\/]/).filter(Boolean).pop();  // Tách tên file theo cách đơn giản
    return lastSegment || `${fallback}${indexSuffix}`;  // Không có thì dùng tên mặc định
  }
}

function formatDuration(seconds, forceHours = false) {  // Đổi số giây thành dạng phút:giây
  if (!Number.isFinite(seconds) || seconds < 0) return 'Không rõ thời lượng';  // Giá trị không hợp lệ
  const total = Math.floor(seconds);  // Bỏ phần lẻ
  const hrs = Math.floor(total / 3600);  // Số giờ
  const mins = Math.floor((total % 3600) / 60);  // Số phút
  const secs = total % 60;  // Số giây
  if (hrs > 0 || forceHours) {  // Có giờ hoặc bắt buộc hiện giờ
    return `${String(hrs).padStart(2, '0')}:${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;  // dạng giờ:phút:giây
  }
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;  // Dạng phút:giây
}

function parseDurationInput(raw) {  // Đọc thời gian người dùng nhập
  const text = String(raw || '').trim().replace(/s$/i, '');  // Bỏ khoảng trắng và chữ s
  if (!text) return NaN;  // Trống thì không hợp lệ
  if (/^\d+(?:\.\d+)?$/.test(text)) {  // Chỉ có số
    return Number(text);  // coi là số giây
  }
  const parts = text.split(':');  // Tách theo dấu hai chấm
  if (parts.length < 2 || parts.length > 3 || parts.some(part => !/^\d+$/.test(part))) {  // Không đúng dạng
    return NaN;  // thì không hợp lệ
  }
  if (parts.length === 2) {  // Dạng phút:giây
    const mins = Number(parts[0]);  // Số phút
    const secs = Number(parts[1]);  // Số giây
    if (secs >= 60) return NaN;  // Quá 59 giây thì không hợp lệ
    return mins * 60 + secs;  // Đổi ra giây
  }
  const hrs = Number(parts[0]);  // Số giờ
  const mins = Number(parts[1]);  // Số phút
  const secs = Number(parts[2]);  // Số giây
  if (mins >= 60 || secs >= 60) return NaN;  // Quá 59 thì không hợp lệ
  return hrs * 3600 + mins * 60 + secs;  // Đổi ra giây
}

async function sendPageMessage(tabId, message, pageUrl = State.currentUrl) {  // Gửi tin nhắn tới trang đang mở
  if (!tabId || typeof chrome === 'undefined' || !chrome.tabs?.sendMessage) {  // Không có tab hoặc không hỗ trợ
    throw new Error('Không thể kết nối tới tab hiện tại để lấy dữ liệu trang.');  // báo lỗi
  }
  try {  // Thử chạy
    return await chrome.tabs.sendMessage(tabId, message);  // Gửi và trả về phản hồi
  } catch (firstError) {  // Gửi lần đầu thất bại
    const url = String(pageUrl || '');  // địa chỉ trang
    if (/^(chrome|edge|about|devtools|chrome-extension|view-source):/i.test(url)) {  // Trang hệ thống của trình duyệt
      throw new Error('Chrome chặn extension đọc trang hệ thống. Hãy mở một trang web HTTP/HTTPS rồi thử lại.');  // báo lỗi, không đọc được
    }
    if (url.startsWith('file://')) {  // File trên máy
      throw new Error('Hãy bật “Allow access to file URLs” trong chrome://extensions cho extension này rồi thử lại.');  // nhắc bật quyền đọc file
    }
    if (!chrome.scripting?.executeScript) {  // Không tự chèn mã được
      throw new Error('Content script chưa sẵn sàng. Hãy tải lại trang và extension rồi thử lại.');  // nhắc tải lại trang
    }
    try {  // Thử chạy
      await chrome.scripting.executeScript({ target: { tabId }, files: ['content/content_script.js'] });  // Chèn content script vào trang
      return await chrome.tabs.sendMessage(tabId, message);  // Gửi lại
    } catch (injectError) {  // Vẫn thất bại
      throw new Error(`Không thể đọc nội dung tab. Hãy tải lại trang hoặc kiểm tra quyền truy cập của extension. ${injectError.message || firstError.message || ''}`.trim());  // báo lỗi kèm lý do
    }
  }
}

async function discoverMedia(sourceTab = null) {  // Tìm ảnh và video trên trang
  const tab = sourceTab || (State.scannerTabMode && State.currentTabId && chrome.tabs?.get  // Chọn tab: tab nguồn khi quét ở tab riêng
    ? await chrome.tabs.get(State.currentTabId) : await safeGetActiveTab());  // hoặc tab đang mở
  State.currentUrl = tab.url || State.currentUrl;  // Lưu địa chỉ trang
  State.currentTabId = tab.id || null;  // Lưu mã tab
  const response = await sendPageMessage(tab.id, { action: 'getMediaItems' }, tab.url);  // Hỏi content script danh sách ảnh/video
  const items = Array.isArray(response?.media) ? response.media : [];  // Lấy danh sách
  await Promise.all(items.filter(item => item.type === 'video').map(async item => {  // Với từng video
    try {  // Thử chạy
      const metadata = await sendPageMessage(tab.id, { action: 'getVideoMetadata', id: item.id }, tab.url);  // hỏi thêm thông tin
      if (metadata?.ok) Object.assign(item, metadata);  // có thì ghép vào
    } catch { /* Keep the video listed with unknown duration. */ }  // Lỗi thì vẫn giữ video, thời lượng không rõ
  }));
  return items;  // Trả về items
}

async function collectPageScanInput(tab = null) {  // Lấy dữ liệu trang để quét
  const activeTab = tab || await safeGetActiveTab();  // Tab cần quét
  const payload = await sendPageMessage(activeTab.id, { action: 'getPageScanInput' }, activeTab.url);  // Hỏi content script
  return payload || { url: activeTab.url || State.currentUrl, content: '', dom: {} };  // Không có thì trả về dữ liệu trống
}

async function persistMediaResults() {  // Lưu kết quả ảnh/video
  if (!State.currentTabId) return;  // Không có tab thì dừng
  await safeStorageSet({  // Lưu
    [`media_scan_v2_${State.currentTabId}`]: {  // theo mã tab
      url: State.currentUrl,  // url: địa chỉ trang
      results: Object.fromEntries(State.mediaResults),  // results: kết quả từng mục
      imageRegions: Object.fromEntries(State.imageRegions),  // imageRegions: vùng cắt
      ts: Date.now(),  // ts: thời điểm lưu
    },
  });
}

const MEDIA_SCAN_HANDOFF_PREFIX = 'media_scan_handoff_';  // Phần đầu tên khóa khi chuyển sang tab quét riêng

async function openPersistentMediaScanner(mode, selectedIds, segment = null) {  // Mở tab quét riêng để popup đóng vẫn quét tiếp
  if (typeof chrome === 'undefined' || !chrome.tabs?.create || !chrome.storage?.session) {  // Trình duyệt không hỗ trợ
    throw new Error('Trình duyệt không hỗ trợ lưu phiên quét qua popup.');  // báo lỗi
  }
  if (!State.currentTabId || !State.currentUrl) {  // Không rõ trang nguồn
    throw new Error('Không xác định được trang nguồn của media đã chọn.');  // báo lỗi
  }
  const handoffId = globalThis.crypto?.randomUUID?.() || `${Date.now()}_${Math.random().toString(36).slice(2)}`;  // Mã ngẫu nhiên cho lần chuyển
  const key = `${MEDIA_SCAN_HANDOFF_PREFIX}${handoffId}`;  // Tên khóa lưu
  await chrome.storage.session.set({  // Lưu tạm dữ liệu cần chuyển
    [key]: {  // theo khóa đó
      tabId: State.currentTabId,  // tabId: mã tab nguồn
      url: State.currentUrl,  // url: địa chỉ trang
      mode,  // mode: ảnh hoặc video
      selectedIds,  // selectedIds: các mục đã chọn
      segment,  // segment: đoạn video
      imageRegions: mode === 'image'  // imageRegions: vùng cắt, chỉ có ở chế độ ảnh
        ? Object.fromEntries(selectedIds.filter(id => State.imageRegions.has(id)).map(id => [id, State.imageRegions.get(id)]))  // lấy vùng cắt của các ảnh đã chọn
        : {},  // chế độ video thì để trống
      createdAt: Date.now(),  // createdAt: thời điểm tạo
    }
  });
  const target = chrome.runtime.getURL(`popup/popup.html?mediaScanHandoff=${encodeURIComponent(handoffId)}`);  // Địa chỉ tab mới, kèm mã chuyển
  try {  // Thử chạy
    await chrome.tabs.create({ url: target, active: true });  // Mở tab mới
  } catch (error) {  // Nếu có lỗi
    await chrome.storage.session.remove(key);  // xóa dữ liệu tạm
    throw error;  // báo lỗi ra ngoài
  }
}

async function consumeMediaScanHandoff(handoffId) {  // Nhận dữ liệu từ popup trong tab mới
  if (!handoffId || !chrome?.storage?.session) return null;  // Thiếu thông tin thì trả về rỗng
  const key = `${MEDIA_SCAN_HANDOFF_PREFIX}${handoffId}`;  // Tên khóa
  const stored = await chrome.storage.session.get(key);  // Đọc dữ liệu
  await chrome.storage.session.remove(key);  // Đọc xong thì xóa ngay
  const handoff = stored[key];  // Lấy nội dung
  if (!handoff || Date.now() - Number(handoff.createdAt || 0) > 5 * 60 * 1000) return null;  // Không có hoặc quá 5 phút thì bỏ
  return handoff;  // Trả về handoff
}

async function getCurrentExtensionTab() {  // Lấy tab đang chạy tiện ích
  const current = await chrome.tabs.getCurrent();  // Tab hiện tại
  if (current?.id) return current;  // Có thì trả về
  const [active] = await chrome.tabs.query({ active: true, currentWindow: true });  // Không có thì tìm tab đang mở
  return active || null;  // Trả về tab đó
}

function setMediaMode(mode) {  // Đổi giữa chế độ ảnh và video
  if (State.isScanning) return;  // Đang quét thì không cho đổi
  if (mode === 'video' && State.selectedImages.size) State.selectedImages.clear();  // Sang video thì bỏ chọn ảnh
  if (mode === 'image') State.selectedVideo = null;  // Sang ảnh thì bỏ chọn video
  State.mediaMode = mode;  // Lưu chế độ
  State.mediaFilter = '';  // Xóa chữ lọc
  State.mediaNotice = '';  // Xóa thông báo
  renderMediaScanner();  // Vẽ lại màn hình
}

function isNormalizedImageRegion(region) {  // Kiểm tra vùng cắt ảnh hợp lệ
  if (!region || typeof region !== 'object') return false;  // Không phải đối tượng thì sai
  const values = ['x', 'y', 'width', 'height'].map(key => Number(region[key]));  // Lấy bốn giá trị
  if (!values.every(Number.isFinite)) return false;  // Có giá trị không phải số thì sai
  const [x, y, width, height] = values;  // Tách ra từng biến
  return x >= 0 && y >= 0 && width > 0 && height > 0  // Không âm và có kích thước
    && x + width <= 1.000001 && y + height <= 1.000001;  // không vượt ra ngoài ảnh
}

function toggleImageSelection(id, checked, inputEl = null) {  // Chọn hoặc bỏ chọn một ảnh
  if (State.isScanning) return;  // Đang quét thì không cho đổi
  if (checked && State.selectedImages.size >= MAX_SCAN_IMAGES) {  // Đã đủ 10 ảnh
    if (inputEl) inputEl.checked = false;  // bỏ dấu chọn vừa bấm
    const notice = document.getElementById('mediaLimitMessage');  // tìm chỗ hiện thông báo
    if (notice) {  // Có chỗ thì hiện thông báo
      notice.textContent = 'Bạn chỉ có thể quét tối đa 10 ảnh trong một lần quét. Vui lòng bỏ chọn một ảnh trước khi chọn ảnh khác.';  // chữ thông báo
    } else {  // Ngược lại
      renderMediaScanner('Bạn chỉ có thể quét tối đa 10 ảnh trong một lần quét. Vui lòng bỏ chọn một ảnh trước khi chọn ảnh khác.');  // vẽ lại màn hình kèm thông báo
    }
    return;  // dừng hàm tại đây
  }
  if (checked) {  // Chọn
    State.selectedImages.add(id);  // thêm vào danh sách
    State.selectedVideo = null;  // bỏ chọn video
    State.mediaMode = 'image';  // chuyển sang chế độ ảnh
  } else {  // Ngược lại
    State.selectedImages.delete(id);  // xóa khỏi danh sách
  }
  const container = document.getElementById('deepfakeDetailContent');  // Lấy phần tử có id "deepfakeDetailContent"
  const card = inputEl?.closest('.scanner-media-card') || container?.querySelector(`[data-media-id="${CSS.escape(id)}"]`)?.closest('.scanner-media-card');  // Thẻ của ảnh này
  const toolbarCount = container?.querySelector('.scanner-toolbar strong');  // Chỗ hiện số ảnh đã chọn
  const startBtn = document.getElementById('startMediaScan');  // Lấy phần tử có id "startMediaScan"
  if (card && toolbarCount && startBtn) {  // Đủ phần tử thì chỉ sửa phần thay đổi
    card.classList.toggle('selected', checked);  // Bật/tắt lớp CSS "selected" theo điều kiện
    if (inputEl) inputEl.checked = checked;  // Cập nhật dấu chọn
    toolbarCount.textContent = `Đã chọn ${State.selectedImages.size}/10 ảnh`;  // Đặt chữ hiển thị cho toolbarCount
    startBtn.disabled = !State.selectedImages.size;  // Chưa chọn ảnh nào thì khóa nút quét
    const notice = document.getElementById('mediaLimitMessage');  // Chỗ hiện thông báo
    if (notice && !State.mediaNotice) notice.textContent = '';  // Xóa thông báo cũ
    const failedSelectedCount = State.mediaItems.filter(item => item.type === 'image' && State.selectedImages.has(item.id)  // Đếm ảnh đã chọn bị lỗi
      && (State.mediaStatuses.get(item.id) || mediaResultStatus(State.mediaResults.get(item.id))) === 'failed').length;  // theo trạng thái hoặc kết quả
    let retryBtn = document.getElementById('retryFailedImages');  // Nút quét lại ảnh lỗi
    if (failedSelectedCount > 0) {  // Có ảnh lỗi
      if (!retryBtn) {  // Chưa có nút
        retryBtn = document.createElement('button');  // thì tạo nút
        retryBtn.className = 'scanner-retry';  // Gắn lớp CSS "scanner-retry"
        retryBtn.id = 'retryFailedImages';  // gắn mã
        retryBtn.addEventListener('click', () => scanSelectedImages({ retryFailedOnly: true }));  // bấm thì chỉ quét lại ảnh lỗi
        startBtn.parentElement?.appendChild(retryBtn);  // đặt cạnh nút quét
      }
      retryBtn.textContent = `Quét lại ${failedSelectedCount} ảnh lỗi`;  // Đặt chữ hiển thị cho retryBtn
    } else if (retryBtn) {  // Không còn ảnh lỗi
      retryBtn.remove();  // Xóa retryBtn khỏi trang
    }
    return;  // dừng hàm tại đây
  }
  renderMediaScanner();  // Thiếu phần tử thì vẽ lại toàn bộ
}

function mediaResultStatus(result) {  // Đổi kết quả thành trạng thái hiển thị
  if (!result) return 'queued';  // Chưa có kết quả: đang chờ
  if (result.status === 'MODEL_NOT_CONFIGURED') return 'model_not_configured';  // Mô hình chưa sẵn sàng
  if (result.status === 'MOCK') return 'mock';  // Dữ liệu thử nghiệm
  if (result.status === 'MODEL_ERROR') return 'failed';  // Mô hình lỗi
  if (result.status === 'NO_DATA') return 'inconclusive';  // Không có dữ liệu
  if (result.status === 'CANCELLED') return 'cancelled';  // Đã hủy
  if (result.status === 'PROCESSING') return 'analyzing';  // Đang phân tích
  if (result.status === 'PARTIAL') return 'inconclusive';  // Chưa đầy đủ
  if (result.error && result.deepfake_score == null) return /hủy|cancel/i.test(result.error) ? 'cancelled' : 'failed';  // Có lỗi và không có điểm: đã hủy hoặc thất bại
  if (result.error && Number(result.deepfake_score) === 0) return 'failed';  // Có lỗi và điểm bằng 0: thất bại
  if (result.face_detected === false) return 'inconclusive';  // Không thấy khuôn mặt
  if (result.status === 'COMPLETED' && (typeof result.deepfake_score !== 'number' || !Number.isFinite(result.deepfake_score)  // Xong nhưng điểm không hợp lệ
    || !['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(result.score_type))) return 'inconclusive';  // hoặc loại điểm lạ thì chưa kết luận được
  if (result.error) return 'inconclusive';  // Có lỗi khác thì chưa kết luận được
  return 'completed';  // Còn lại là hoàn thành
}

const MEDIA_STATUS_LABELS = {  // Tên hiển thị của trạng thái ảnh/video
  queued: 'Đang chờ', preparing: 'Đang chuẩn bị', extracting: 'Đang lấy khung hình',  // chờ, chuẩn bị, lấy khung hình
  uploading: 'Đang gửi dữ liệu', analyzing: 'Đang phân tích', completed: 'Hoàn thành',  // gửi, phân tích, hoàn thành
  failed: 'Thất bại', cancelled: 'Đã hủy', skipped: 'Đã bỏ qua', inconclusive: 'Chưa đủ điều kiện kết luận',  // thất bại, hủy, bỏ qua, chưa kết luận
  model_not_configured: 'Bộ phân tích chưa sẵn sàng', mock: 'Dữ liệu thử nghiệm',  // chưa sẵn sàng, thử nghiệm
};

function startMediaElapsedTimer() {  // Bắt đầu đếm thời gian quét
  clearInterval(State.mediaTimer);  // Dừng bộ đếm cũ
  State.mediaStartedAt = Date.now();  // Lưu thời điểm bắt đầu
  State.mediaTimer = setInterval(() => {  // Tạo bộ đếm mới
    const el = document.getElementById('mediaElapsed');  // Chỗ hiện thời gian
    if (el && State.mediaStartedAt) el.textContent = `${((Date.now() - State.mediaStartedAt) / 1000).toFixed(1)} giây`;  // Hiện số giây đã qua
  }, 250);  // cập nhật mỗi 0,25 giây
}

function stopMediaElapsedTimer() {  // Dừng đếm thời gian
  clearInterval(State.mediaTimer);  // Dừng bộ đếm
  State.mediaTimer = null;  // Xóa giá trị
}

function updateImageQueueProgress() {  // Tính và ghi tiến độ quét ảnh
  const ids = State.mediaQueueIds;  // Các ảnh trong hàng đợi
  const completed = ids.filter(id => State.mediaStatuses.get(id) === 'completed').length;  // Số ảnh hoàn thành
  const inconclusive = ids.filter(id => State.mediaStatuses.get(id) === 'inconclusive').length;  // Số ảnh chưa kết luận được
  const failed = ids.filter(id => State.mediaStatuses.get(id) === 'failed').length;  // Số ảnh thất bại
  const cancelled = ids.filter(id => State.mediaStatuses.get(id) === 'cancelled').length;  // Số ảnh đã hủy
  const notConfigured = ids.filter(id => State.mediaStatuses.get(id) === 'model_not_configured').length;  // Số ảnh gặp mô hình chưa sẵn sàng
  const mocked = ids.filter(id => State.mediaStatuses.get(id) === 'mock').length;  // Số ảnh dữ liệu thử nghiệm
  const active = State.mediaActiveId ? 1 : 0;  // Có ảnh đang quét không
  const settled = completed + inconclusive + failed + cancelled + notConfigured + mocked;  // Tổng số ảnh đã xử lý
  const remaining = Math.max(0, ids.length - settled - active);  // Số ảnh còn lại
  const percent = ids.length ? Math.round((settled / ids.length) * 100) : 0;  // Phần trăm đã xong
  const current = State.mediaActiveId ? State.mediaItems.find(item => item.id === State.mediaActiveId) : null;  // Ảnh đang quét
  State.mediaProgress = `Đang quét ảnh: ${settled}/${ids.length} đã xử lý · ${completed} hoàn thành · ${inconclusive} chưa kết luận · ${notConfigured} chưa cấu hình model · ${mocked} giả lập · ${current ? `đang xử lý ${getMediaDisplayName(current)}` : 'không có ảnh đang xử lý'} · còn ${remaining} · lỗi ${failed} · ${percent}%${State.mediaStageDetail ? ` · ${State.mediaStageDetail}` : ''}`;  // Câu mô tả tiến độ
}

let activeImageCrop = null;  // Ảnh đang chọn vùng
let imageCropLoadToken = 0;  // Số thứ tự lần mở, dùng để bỏ kết quả tải cũ

function closeImageRegionDialog() {  // Đóng hộp thoại chọn vùng ảnh
  imageCropLoadToken += 1;  // Tăng số để hủy lần tải đang dở
  const dialog = document.getElementById('imageRegionDialog');  // Lấy phần tử có id "imageRegionDialog"
  const image = document.getElementById('imageRegionSource');  // Lấy phần tử có id "imageRegionSource"
  const crop = activeImageCrop;  // Giữ lại thông tin ảnh
  activeImageCrop = null;  // Không còn ảnh nào đang chọn vùng
  if (crop?.bitmap && typeof crop.bitmap.close === 'function') crop.bitmap.close();  // Giải phóng ảnh trong bộ nhớ
  if (crop?.objectUrl) URL.revokeObjectURL(crop.objectUrl);  // Giải phóng địa chỉ tạm
  if (image) image.removeAttribute('src');  // Bỏ ảnh khỏi hộp thoại
  if (dialog) dialog.hidden = true;  // Có dialog thì ẩn đi
}

function drawImageRegionBox(selection) {  // Vẽ khung chọn lên ảnh
  const box = document.getElementById('imageRegionSelection');  // Lấy phần tử có id "imageRegionSelection"
  const stage = document.getElementById('imageRegionStage');  // Lấy phần tử có id "imageRegionStage"
  if (!box || !stage || !selection) {  // Thiếu phần tử hoặc chưa chọn vùng
    if (box) box.hidden = true;  // ẩn khung
    return;  // dừng hàm tại đây
  }
  const bounds = stage.getBoundingClientRect();  // Kích thước vùng hiện ảnh
  box.style.left = `${selection.x * bounds.width}px`;  // Đặt kiểu left cho box
  box.style.top = `${selection.y * bounds.height}px`;  // Đặt kiểu top cho box
  box.style.width = `${selection.width * bounds.width}px`;  // Đặt kiểu width cho box
  box.style.height = `${selection.height * bounds.height}px`;  // Đặt kiểu height cho box
  box.hidden = false;  // Hiện box
  const image = document.getElementById('imageRegionSource');  // Lấy phần tử có id "imageRegionSource"
  const hint = document.getElementById('imageRegionHint');  // Lấy phần tử có id "imageRegionHint"
  if (hint) {  // Có chỗ hiện gợi ý
    hint.textContent = `Vùng chọn: ${Math.round(selection.width * (image?.naturalWidth || 0))} × ${Math.round(selection.height * (image?.naturalHeight || 0))} px. Kéo lại nếu muốn đổi vùng.`;  // hiện kích thước vùng theo pixel
  }
}

async function openImageRegionSelector(mediaId) {  // Mở hộp thoại chọn vùng ảnh
  if (State.isScanning) return;  // Đang quét thì không cho mở
  const item = State.mediaItems.find(entry => entry.id === mediaId && entry.type === 'image');  // Tìm ảnh theo mã
  if (!item) return;  // Không có item thì dừng
  if (!State.selectedImages.has(item.id) && State.selectedImages.size >= MAX_SCAN_IMAGES) {  // Đã đủ 10 ảnh mà ảnh này chưa chọn
    renderMediaScanner('Đã chọn đủ 10 ảnh. Bỏ chọn một ảnh trước khi chọn vùng cho ảnh khác.');  // Vẽ lại màn hình kèm thông báo
    return;  // dừng hàm tại đây
  }

  closeImageRegionDialog();  // Đóng hộp thoại cũ
  const loadToken = imageCropLoadToken;  // Nhớ số thứ tự lần mở này
  const dialog = document.getElementById('imageRegionDialog');  // Lấy phần tử có id "imageRegionDialog"
  const image = document.getElementById('imageRegionSource');  // Lấy phần tử có id "imageRegionSource"
  const hint = document.getElementById('imageRegionHint');  // Lấy phần tử có id "imageRegionHint"
  const apply = document.getElementById('applyImageRegion');  // Lấy phần tử có id "applyImageRegion"
  document.getElementById('imageRegionTitle').textContent = getMediaDisplayName(item) || 'Chọn vùng cần quét';  // Đặt chữ cho phần "imageRegionTitle"
  hint.textContent = 'Đang tải ảnh…';  // Đặt chữ hiển thị cho hint
  apply.disabled = true;  // Khóa apply, không cho bấm
  dialog.hidden = false;  // Hiện dialog

  try {  // Thử chạy
    const response = await fetch(item.src, { credentials: 'omit', cache: 'no-store' });  // Tải ảnh, không gửi cookie
    if (!response.ok) throw new Error(`Không tải được ảnh (HTTP ${response.status}).`);  // Không tải được thì báo lỗi
    const imageBlob = await response.blob();  // Lấy dữ liệu ảnh
    const bitmap = await createImageBitmap(imageBlob);  // Giải mã ảnh
    const objectUrl = URL.createObjectURL(imageBlob);  // Tạo địa chỉ tạm
    if (loadToken !== imageCropLoadToken) {  // Người dùng đã mở ảnh khác
      bitmap.close();  // giải phóng ảnh
      URL.revokeObjectURL(objectUrl);  // giải phóng địa chỉ tạm
      return;  // dừng hàm tại đây
    }
    image.src = objectUrl;  // Hiện ảnh trong hộp thoại
    await image.decode();  // Đợi ảnh sẵn sàng
    if (loadToken !== imageCropLoadToken) {  // Người dùng đã mở ảnh khác
      bitmap.close();  // giải phóng ảnh
      URL.revokeObjectURL(objectUrl);  // giải phóng địa chỉ tạm
      return;  // dừng hàm tại đây
    }
    const savedRegion = State.imageRegions.get(item.id) || State.mediaResults.get(item.id)?.selected_region;  // Vùng đã chọn lần trước
    activeImageCrop = {  // Lưu ảnh đang chọn vùng
      item, bitmap, objectUrl,  // ảnh, dữ liệu và địa chỉ tạm
      selection: isNormalizedImageRegion(savedRegion) ? savedRegion : null, dragStart: null,  // vùng đã chọn nếu hợp lệ; chưa kéo chuột
    };
    document.getElementById('clearImageRegion').disabled = !activeImageCrop.selection;  // Khóa hoặc mở nút "clearImageRegion"
    hint.textContent = `Kéo chuột trên ảnh để khoanh vùng. Ảnh gốc ${bitmap.width} × ${bitmap.height} px; chỉ vùng khoanh sẽ được gửi để phân tích.`;  // Đặt chữ hiển thị cho hint
    if (activeImageCrop.selection) {  // Đã có vùng chọn
      drawImageRegionBox(activeImageCrop.selection);  // vẽ khung
      apply.disabled = false;  // Mở khóa apply
    } else {  // Ngược lại
      document.getElementById('imageRegionSelection').hidden = true;  // Ẩn "imageRegionSelection"
      apply.disabled = true;  // Khóa apply, không cho bấm
    }
  } catch (error) {  // Nếu có lỗi
    if (loadToken !== imageCropLoadToken) return;  // Người dùng đã mở ảnh khác thì bỏ qua lỗi
    closeImageRegionDialog();  // Đóng hộp thoại chọn vùng
    renderMediaScanner(`Không mở được ảnh để chọn vùng: ${error.message}`);  // Vẽ lại màn hình kèm thông báo
  }
}

function imageRegionPointerPosition(event) {  // Đổi vị trí chuột thành tỉ lệ 0-1 trên ảnh
  const stage = document.getElementById('imageRegionStage');  // Lấy phần tử có id "imageRegionStage"
  const bounds = stage.getBoundingClientRect();  // Kích thước vùng hiện ảnh
  return {  // Trả về kết quả
    x: Math.max(0, Math.min(bounds.width, event.clientX - bounds.left)) / Math.max(1, bounds.width),  // x: vị trí ngang
    y: Math.max(0, Math.min(bounds.height, event.clientY - bounds.top)) / Math.max(1, bounds.height),  // y: vị trí dọc
  };
}

async function createCroppedMediaItem(item, region) {  // Cắt ảnh theo vùng đã chọn
  if (!isNormalizedImageRegion(region)) throw new Error('Vùng ảnh đã chọn không hợp lệ.');  // Vùng không hợp lệ thì báo lỗi
  const response = await fetch(item.src, { credentials: 'omit', cache: 'no-store' });  // Tải ảnh, không gửi cookie
  if (!response.ok) throw new Error(`Không tải được ảnh để cắt vùng (HTTP ${response.status}).`);  // Không tải được thì báo lỗi
  const bitmap = await createImageBitmap(await response.blob());  // Giải mã ảnh
  try {  // Thử chạy
    const left = Math.min(bitmap.width - 1, Math.floor(region.x * bitmap.width));  // Cạnh trái theo pixel
    const top = Math.min(bitmap.height - 1, Math.floor(region.y * bitmap.height));  // Cạnh trên theo pixel
    const cropWidth = Math.max(1, Math.min(bitmap.width - left, Math.round(region.width * bitmap.width)));  // Chiều rộng vùng cắt
    const cropHeight = Math.max(1, Math.min(bitmap.height - top, Math.round(region.height * bitmap.height)));  // Chiều cao vùng cắt
    let scale = Math.min(1, 1600 / Math.max(cropWidth, cropHeight));  // Tỉ lệ thu nhỏ, cạnh dài tối đa 1600
    let dataUrl = '';  // Dữ liệu ảnh sau khi cắt
    for (let attempt = 0; attempt < 10; attempt += 1) {  // Thử tối đa 10 lần cho đủ nhỏ
      const canvas = document.createElement('canvas');  // Tạo thẻ canvas
      canvas.width = Math.max(1, Math.round(cropWidth * scale));  // Chiều rộng khung vẽ
      canvas.height = Math.max(1, Math.round(cropHeight * scale));  // Chiều cao khung vẽ
      const context = canvas.getContext('2d');  // Lấy công cụ vẽ 2D
      if (!context) throw new Error('Không khởi tạo được vùng cắt ảnh.');  // Không tạo được thì báo lỗi
      context.fillStyle = '#fff';  // Màu nền trắng
      context.fillRect(0, 0, canvas.width, canvas.height);  // Tô nền
      context.drawImage(bitmap, left, top, cropWidth, cropHeight, 0, 0, canvas.width, canvas.height);  // Vẽ phần ảnh đã cắt
      dataUrl = canvas.toDataURL('image/jpeg', attempt < 4 ? 0.86 - attempt * 0.08 : 0.58);  // Đổi sang JPEG, giảm chất lượng dần
      if (dataUrl.length <= 1_900_000) {  // Đủ nhỏ
        return { ...item, analysis_data_url: dataUrl, width: canvas.width, height: canvas.height };  // trả về ảnh đã cắt
      }
      if (attempt >= 3) scale *= 0.8;  // Sau 4 lần thì thu nhỏ thêm
    }
    throw new Error('Vùng ảnh vẫn quá lớn sau khi nén. Hãy chọn vùng nhỏ hơn.');  // Vẫn quá lớn thì báo lỗi
  } finally {  // Dù thành công hay lỗi vẫn chạy
    bitmap.close();  // giải phóng ảnh
  }
}

function bindImageRegionControls() {  // Gắn sự kiện cho hộp thoại chọn vùng
  const stage = document.getElementById('imageRegionStage');  // Lấy phần tử có id "imageRegionStage"
  stage?.addEventListener('pointerdown', event => {  // Khi nhấn chuột
    if (!activeImageCrop || event.button !== 0) return;  // Không có ảnh hoặc không phải chuột trái thì dừng
    event.preventDefault();  // Chặn hành vi mặc định
    stage.setPointerCapture(event.pointerId);  // Theo dõi chuột cả khi ra ngoài ảnh
    activeImageCrop.dragStart = imageRegionPointerPosition(event);  // Lưu điểm bắt đầu
    activeImageCrop.selection = null;  // Xóa vùng cũ
    document.getElementById('imageRegionSelection').hidden = true;  // Ẩn "imageRegionSelection"
    document.getElementById('applyImageRegion').disabled = true;  // Khóa nút "applyImageRegion"
    document.getElementById('imageRegionHint').textContent = 'Đang khoanh vùng…';  // Đặt chữ cho phần "imageRegionHint"
  });
  stage?.addEventListener('pointermove', event => {  // Khi di chuột
    if (!activeImageCrop?.dragStart) return;  // Chưa nhấn chuột thì dừng
    const end = imageRegionPointerPosition(event);  // Vị trí hiện tại
    const start = activeImageCrop.dragStart;  // Vị trí bắt đầu
    const selection = {  // Vùng đang kéo
      x: Math.min(start.x, end.x), y: Math.min(start.y, end.y),  // góc trên bên trái
      width: Math.abs(end.x - start.x), height: Math.abs(end.y - start.y),  // chiều rộng và chiều cao
    };
    drawImageRegionBox(selection);  // Vẽ khung
  });
  const finishSelection = event => {  // Khi thả chuột
    if (!activeImageCrop?.dragStart) return;  // Chưa nhấn chuột thì dừng
    const end = imageRegionPointerPosition(event);  // Vị trí kết thúc
    const start = activeImageCrop.dragStart;  // Vị trí bắt đầu
    activeImageCrop.dragStart = null;  // Đánh dấu đã kéo xong
    const selection = {  // Vùng đã chọn
      x: Math.min(start.x, end.x), y: Math.min(start.y, end.y),  // góc trên bên trái
      width: Math.abs(end.x - start.x), height: Math.abs(end.y - start.y),  // chiều rộng và chiều cao
    };
    const bounds = stage.getBoundingClientRect();  // Kích thước vùng hiện ảnh
    if (selection.width * bounds.width < 12 || selection.height * bounds.height < 12) {  // Vùng nhỏ hơn 12 pixel
      activeImageCrop.selection = null;  // bỏ vùng chọn
      drawImageRegionBox(null);  // ẩn khung
      document.getElementById('applyImageRegion').disabled = true;  // Khóa nút "applyImageRegion"
      document.getElementById('imageRegionHint').textContent = 'Vùng quá nhỏ. Kéo để chọn một vùng lớn hơn.';  // Đặt chữ cho phần "imageRegionHint"
      return;  // dừng hàm tại đây
    }
    activeImageCrop.selection = selection;  // Lưu vùng chọn
    drawImageRegionBox(selection);  // Vẽ khung
    document.getElementById('applyImageRegion').disabled = false;  // Mở khóa nút "applyImageRegion"
  };
  stage?.addEventListener('pointerup', finishSelection);  // Thả chuột thì kết thúc
  stage?.addEventListener('pointercancel', finishSelection);  // Bị ngắt cũng kết thúc
  document.getElementById('cancelImageRegion')?.addEventListener('click', closeImageRegionDialog);  // Khi bấm vào "cancelImageRegion"
  document.getElementById('imageRegionDialog')?.addEventListener('click', event => {  // Khi bấm vào "imageRegionDialog"
    if (event.target.id === 'imageRegionDialog') closeImageRegionDialog();  // Bấm ra ngoài khung thì đóng
  });
  document.getElementById('applyImageRegion')?.addEventListener('click', async () => {  // Khi bấm vào "applyImageRegion"
    if (!activeImageCrop?.selection) return;  // Chưa chọn vùng thì dừng
    const { item, selection } = activeImageCrop;  // Lấy ảnh và vùng
    if (!State.selectedImages.has(item.id) && State.selectedImages.size >= MAX_SCAN_IMAGES) {  // Đã đủ 10 ảnh mà ảnh này chưa chọn
      closeImageRegionDialog();  // Đóng hộp thoại chọn vùng
      renderMediaScanner('Đã chọn đủ 10 ảnh. Bỏ chọn một ảnh trước khi thêm ảnh này vào danh sách quét.');  // Vẽ lại màn hình kèm thông báo
      return;  // dừng hàm tại đây
    }
    State.imageRegions.set(item.id, selection);  // Lưu vùng của ảnh
    State.selectedImages.add(item.id);  // Chọn ảnh này
    State.selectedVideo = null;  // Bỏ chọn video
    State.mediaMode = 'image';  // Chuyển sang chế độ ảnh
    State.mediaResults.delete(item.id);  // Xóa kết quả cũ
    State.mediaStatuses.delete(item.id);  // Xóa trạng thái cũ
    await persistMediaResults();  // Lưu kết quả
    closeImageRegionDialog();  // Đóng hộp thoại chọn vùng
    renderMediaScanner('Đã thêm ảnh vào danh sách. Khi quét, chỉ vùng bạn khoanh sẽ được gửi cho model.');  // Vẽ lại màn hình kèm thông báo
    showToast('Đã lưu vùng ảnh đã chọn', 'success');  // Hiện thông báo nhỏ
  });
  document.getElementById('clearImageRegion')?.addEventListener('click', async () => {  // Khi bấm vào "clearImageRegion"
    if (!activeImageCrop) return;  // Không có ảnh thì dừng
    const id = activeImageCrop.item.id;  // Mã ảnh
    State.imageRegions.delete(id);  // Xóa vùng đã lưu
    State.mediaResults.delete(id);  // Xóa kết quả cũ
    State.mediaStatuses.delete(id);  // Xóa trạng thái cũ
    await persistMediaResults();  // Lưu kết quả
    closeImageRegionDialog();  // Đóng hộp thoại chọn vùng
    renderMediaScanner('Đã bỏ vùng chọn; ảnh sẽ được quét toàn bộ nếu đang được chọn.');  // Vẽ lại màn hình kèm thông báo
    showToast('Đã bỏ vùng chọn ảnh', 'info');  // Hiện thông báo nhỏ
  });
}

async function createCroppedMediaItemForScan(item) {  // Chuẩn bị ảnh trước khi gửi
  const region = State.imageRegions.get(item.id);  // Vùng đã chọn
  return region ? createCroppedMediaItem(item, region) : item;  // Có vùng thì cắt, không thì gửi cả ảnh
}

function renderVideoFrameFindings(frameFindings, mediaName) {  // Vẽ kết quả từng khung hình của video
  if (!Array.isArray(frameFindings) || !frameFindings.length) return '';  // Không có khung hình thì trả về rỗng
  return `<div class="scanner-frame-list">${frameFindings.map((frame, idx) => {  // Duyệt từng khung hình
    const hasScore = frame.status === 'COMPLETED' && Number.isFinite(Number(frame.score));  // Khung hình có điểm không
    const frameScore = hasScore  // Chữ kết quả
      ? `${escapeHtml(getClassificationLabel(frame.classification))} · ${Number(frame.score).toFixed(1)}/100`  // có điểm: phân loại và điểm
      : escapeHtml(getPipelineStatusLabel(frame.status || 'NO_DATA'));  // không có điểm: trạng thái
    const frameFaces = Array.isArray(frame.face_findings) && frame.face_findings.length  // Khung hình có nhiều khuôn mặt
      ? frame.face_findings.map(face => {  // duyệt từng mặt
        const fScore = Number.isFinite(face.deepfake_score)  // Điểm của mặt
          ? `${escapeHtml(getClassificationLabel(face.classification))} · ${Number(face.deepfake_score).toFixed(1)}/100`  // phân loại và điểm
          : 'Chưa có điểm';  // không có điểm
        const hm = (face.artifacts || []).find(v => typeof v === 'string' && v.startsWith('data:image/'));  // Ảnh vùng chú ý
        const cap = `${mediaName} · Khung hình ${idx + 1} (${Number(frame.timestamp_seconds).toFixed(2)}s) · Mặt ${Number(face.face_index)} · ${fScore}`;  // Chú thích khi phóng to
        return `<div class="scanner-face-result"><strong>Mặt ${Number(face.face_index)} · ${fScore}</strong><small>Vùng mặt: ${Array.isArray(face.face_bbox) ? face.face_bbox.map(Number).join(', ') : '—'}</small>${hm ? `<img class="gradcam-zoomable" src="${escapeHtml(hm)}" data-zoom-caption="${escapeHtml(cap)}" alt="Vùng chú ý khung hình ${idx + 1}" title="Bấm để phóng to vùng ảnh đáng chú ý" />` : ''}</div>`;  // Trả về HTML của mặt
      }).join('')  // ghép lại
      : (() => {  // Không có danh sách mặt
        const hm = (frame.artifacts || []).find(v => typeof v === 'string' && v.startsWith('data:image/'));  // Ảnh vùng chú ý của khung hình
        if (!hm) return '';  // Không có thì trả về rỗng
        const cap = `${mediaName} · Khung hình ${idx + 1} (${Number(frame.timestamp_seconds).toFixed(2)}s) · ${frameScore}`;  // Chú thích khi phóng to
        return `<img class="gradcam-zoomable" src="${escapeHtml(hm)}" data-zoom-caption="${escapeHtml(cap)}" alt="Vùng chú ý khung hình ${idx + 1}" title="Bấm để phóng to vùng ảnh đáng chú ý" />`;  // Trả về ảnh vùng chú ý
      })();
    const frameXai = (frame.explanation?.items || []).map(entry =>  // Giải thích của khung hình
      `<small class="scanner-xai"><strong>${escapeHtml(localizeUiText(entry.name))}</strong>${(entry.evidence || []).length ? `: ${(entry.evidence || []).map(v => escapeHtml(localizeUiText(v))).join(' | ')}` : ''}</small>`  // tên và bằng chứng
    ).join('');  // ghép lại
    const preds = renderModelPredictions(frame.model_predictions);  // Kết quả từng mô hình
    return `<div class="scanner-frame-card"><div class="scanner-frame-head"><strong>Khung hình ${idx + 1} · ${Number(frame.timestamp_seconds).toFixed(2)}s</strong><span class="scanner-frame-score ${hasScore && String(frame.classification || '').toUpperCase() === 'DEEPFAKE' ? 'flagged' : ''}">${frameScore}</span></div>${frameXai || '<small class="scanner-xai">Chưa có giải thích riêng cho khung hình này.</small>'}${preds}${frameFaces}</div>`;  // Trả về thẻ khung hình
  }).join('')}</div>`;  // Ghép các khung hình
}

function renderMediaScanner(message = '') {  // Vẽ màn hình chọn ảnh/video để quét
  const container = document.getElementById('deepfakeDetailContent');  // Lấy phần tử có id "deepfakeDetailContent"
  const prevContainerScrollTop = container.scrollTop;  // Nhớ vị trí cuộn của khung
  const prevListScrollTop = container.querySelector('.scanner-list')?.scrollTop ?? 0;  // Nhớ vị trí cuộn của danh sách
  const prevPageScrollY = window.scrollY;  // Nhớ vị trí cuộn của trang
  const activeMediaId = document.activeElement?.dataset?.mediaId || null;  // Nhớ ô đang được chọn
  const images = State.mediaItems.filter(item => item.type === 'image');  // Danh sách ảnh
  const videos = State.mediaItems.filter(item => item.type === 'video' || item.type === 'video_embed');  // Danh sách video
  const activeItems = State.mediaMode === 'image' ? images : videos;  // Danh sách đang xem
  const video = videos.find(item => item.id === State.selectedVideo);  // Video đã chọn
  const chosenVideoDuration = video && Number.isFinite(video.duration) ? video.duration : 0;  // Thời lượng video
  const videoStartValue = Number.isFinite(State.mediaSegment?.start) ? State.mediaSegment.start : 0;  // Thời điểm bắt đầu
  const videoEndValue = Number.isFinite(State.mediaSegment?.end) ? State.mediaSegment.end : Math.min(chosenVideoDuration, MAX_VIDEO_SECONDS);  // Thời điểm kết thúc
  const failedSelectedCount = images.filter(item => State.selectedImages.has(item.id) &&  // Số ảnh đã chọn bị lỗi
    (State.mediaStatuses.get(item.id) || mediaResultStatus(State.mediaResults.get(item.id))) === 'failed').length;  // theo trạng thái hoặc kết quả
  const supportedScoreTypes = ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'];  // Các loại điểm hợp lệ
  const itemsMarkup = activeItems.map(item => {  // Tạo thẻ cho từng ảnh/video
    const selected = State.mediaMode === 'image' ? State.selectedImages.has(item.id) : State.selectedVideo === item.id;  // Đã chọn hay chưa
    const result = State.mediaResults.get(item.id);  // Kết quả quét
    const imageRegion = State.imageRegions.get(item.id) || result?.selected_region;  // Vùng ảnh đã chọn
    const itemStatus = State.mediaStatuses.get(item.id) || mediaResultStatus(result) || 'queued';  // Trạng thái
    const mediaName = getMediaDisplayName(item);  // Tên hiển thị
    const thumb = item.thumbnail ? `<img src="${escapeHtml(item.thumbnail)}" alt="" />` : `<span>${item.type === 'image' ? '\u25a7' : '\u25b6'}</span>`;  // Ảnh nhỏ hoặc biểu tượng
    const hasModelScore = result?.status === 'COMPLETED' && supportedScoreTypes.includes(result.score_type)  // Có điểm hợp lệ không
      && typeof result.deepfake_score === 'number' && Number.isFinite(result.deepfake_score);  // điểm phải là số
    const resultSummary = !result ? '' : hasModelScore  // Câu tóm tắt kết quả
      ? `Kết quả: ${getClassificationLabel(result.classification)} · ${result.deepfake_score.toFixed(1)}/100${result.face_count > 0 ? ` · ${result.face_count} khuôn mặt` : ''}${result.confidence == null ? '' : ` · độ tin cậy ${Number(result.confidence).toFixed(1)}%`}`  // có điểm: phân loại, điểm và số khuôn mặt
      : `${MEDIA_STATUS_LABELS[itemStatus] || itemStatus}: ${result.error || 'Chưa có điểm đánh giá.'}`;  // không có điểm: trạng thái và lỗi
    const resultMeta = result ? [  // Thông tin thêm
      result.processing_time_ms != null && Number.isFinite(Number(result.processing_time_ms)) ? `${Number(result.processing_time_ms).toFixed(0)} ms` : '',  // thời gian xử lý
      result.explanation?.status ? `Giải thích: ${getPipelineStatusLabel(result.explanation.status)}` : '',  // trạng thái giải thích
    ].filter(Boolean).join(' · ') : '';  // nối lại
    const status = result ? escapeHtml(resultSummary) :  // Chữ trạng thái: đã có kết quả
      (item.type === 'video_embed' ? 'Video nhúng chưa được hỗ trợ' : item.type === 'image' && item.loaded === false ? 'Ảnh chưa tải xong' : State.mediaActiveId === item.id ? 'Đang phân tích' : State.isScanning && State.selectedImages.has(item.id) ? 'Đang chờ lượt quét' : 'Sẵn sàng');  // chưa có kết quả
    const dimensions = item.type === 'image' ? `${item.width || '?'} x ${item.height || '?'}` : formatDuration(item.duration);  // Kích thước ảnh hoặc thời lượng video
    const searchText = `${item.alt || ''} ${item.src || ''} ${item.id}`.toLowerCase();  // Chữ dùng để lọc
    return `<div class="scanner-media-entry"><label class="scanner-media-card ${selected ? 'selected' : ''}" data-search="${escapeHtml(searchText)}">
      <input type="checkbox" data-media-id="${escapeHtml(item.id)}" ${selected ? 'checked' : ''} ${(State.isScanning || item.type === 'video_embed') ? 'disabled' : ''} />
      <span class="scanner-thumb">${thumb}</span><span class="scanner-media-copy"><strong title="${escapeHtml(mediaName)}">${escapeHtml(mediaName)}</strong><small>${escapeHtml(MEDIA_STATUS_LABELS[itemStatus] || 'Sẵn sàng')} · ${escapeHtml(dimensions)} · ${status}</small>${imageRegion ? '<small class="scanner-region-state">Đang chọn quét vùng ảnh</small>' : ''}${resultMeta ? `<small>${escapeHtml(resultMeta)}</small>` : ''}</span>
    </label>${item.type === 'image' ? `<button type="button" class="scanner-crop-button" data-crop-media-id="${escapeHtml(item.id)}" ${State.isScanning ? 'disabled' : ''}>${imageRegion ? 'Sửa vùng' : 'Chọn vùng'}</button>` : ''}</div>`;  // kèm nút chọn vùng nếu là ảnh
  }).join('');  // ghép lại
  const activeItemMap = new Map(activeItems.map(item => [item.id, item]));  // Bảng: mã -> ảnh/video
  const completedResults = [...State.mediaResults.entries()]  // Các mục đã có kết quả
    .map(([id, result]) => ({ item: activeItemMap.get(id), result }))  // ghép với thông tin ảnh/video
    .filter(entry => entry.item && entry.result);  // bỏ mục không còn trên trang
  const resultPanel = completedResults.length ? `<section class="scanner-results" aria-live="polite">
    <h3>Kết quả quét · ${completedResults.length} ảnh/video</h3>
    ${completedResults.map(({ item, result }) => {  // Duyệt từng kết quả
    const validScore = result.status === 'COMPLETED' && supportedScoreTypes.includes(result.score_type)  // Có điểm hợp lệ không
      && Number.isFinite(result.deepfake_score);  // điểm phải là số
    const scoreView = validScore  // Phần hiện điểm
      ? `<strong class="scanner-result-score score-${getRiskLevel(Number(result.deepfake_score))}">${escapeHtml(getClassificationLabel(result.classification))} · ${Number(result.deepfake_score).toFixed(1)}/100</strong>`  // có điểm: phân loại và điểm
      : `<strong class="scanner-result-state">${escapeHtml(MEDIA_STATUS_LABELS[mediaResultStatus(result)] || result.status || 'Chưa kết luận')}</strong><small>${escapeHtml(result.error || 'Không có điểm phân tích cho mục này.')}</small>`;  // không có điểm: trạng thái
    const mediaName = getMediaDisplayName(item);  // Tên hiển thị
    const hasFrames = Array.isArray(result.frame_findings) && result.frame_findings.length > 0;  // Có kết quả từng khung hình không
    const frameViews = hasFrames ? renderVideoFrameFindings(result.frame_findings, mediaName) : '';  // Kết quả từng khung hình
    const faceViews = hasFrames ? '' : (result.face_findings || []).map(face => {  // Kết quả từng khuôn mặt
      const faceScore = Number.isFinite(face.deepfake_score) ? `${escapeHtml(getClassificationLabel(face.classification))} · ${Number(face.deepfake_score).toFixed(1)}/100` : 'Chưa có điểm';  // điểm của mặt
      const heatmap = (face.artifacts || []).find(value => typeof value === 'string' && value.startsWith('data:image/'));  // ảnh vùng chú ý
      const caption = `${mediaName} · Mặt ${Number(face.face_index)} · ${faceScore}`;  // chú thích khi phóng to
      return `<div class="scanner-face-result"><strong>Mặt ${Number(face.face_index)} · ${faceScore}</strong><small>Vùng mặt: ${Array.isArray(face.face_bbox) ? face.face_bbox.map(Number).join(', ') : '—'}</small>${heatmap ? `<img class="gradcam-zoomable" src="${escapeHtml(heatmap)}" data-zoom-caption="${escapeHtml(caption)}" alt="Vùng ảnh đáng chú ý khuôn mặt ${Number(face.face_index)}" title="Bấm để phóng to vùng ảnh đáng chú ý" />` : ''}</div>`;  // trả về HTML của mặt
    }).join('');  // ghép lại
    const xaiItems = hasFrames ? '' : (result.explanation?.items || []).map(entry => `<small class="scanner-xai">${escapeHtml(localizeUiText(entry.name))}${(entry.evidence || []).length ? `: ${(entry.evidence || []).map(v => escapeHtml(localizeUiText(v))).join(' | ')}` : ''}</small>`).join('');  // Phần giải thích
    const xaiState = result.status === 'MOCK' ? 'Kết quả thử nghiệm, không phải đánh giá thật.'  // Trạng thái giải thích: dữ liệu thử nghiệm
      : result.grad_cam_available ? 'Có vùng ảnh đáng chú ý (bấm ảnh để phóng to).'  // có vùng chú ý
        : 'Không tạo được vùng ảnh chú ý cho mục này.';  // không có vùng chú ý
    const techInfo = validScore  // Thông tin thêm
      ? '<details class="tech-details"><summary>Thông tin thêm</summary><div class="signal-desc">Điểm tham khảo trên thang 0–100.</div></details>'  // giải thích thang điểm
      : '';  // không có điểm thì để trống
    const regionNote = result.selected_region ? '<small>Điểm này được tính trên vùng ảnh bạn đã khoanh.</small>' : '';  // Ghi chú khi chỉ quét một vùng ảnh
    return `<article class="scanner-result-item"><strong title="${escapeHtml(mediaName)}">${escapeHtml(mediaName)}</strong>${scoreView}${regionNote}<small>${xaiState}</small>${frameViews}${faceViews}${xaiItems}${techInfo}</article>`;  // Trả về thẻ kết quả
  }).join('')}
  </section>` : '';  // không có kết quả thì để trống
  const isLongVideo = chosenVideoDuration >= 3600;  // Video dài từ 1 giờ
  const timeFormatLabel = isLongVideo ? 'HH:MM:SS' : 'MM:SS';  // Dạng thời gian cần nhập
  const videoRange = State.mediaMode === 'video' && video && video.type === 'video' ? `
    <div class="scanner-range">
      <label>Bắt đầu (${timeFormatLabel})<input id="videoStart" type="text" inputmode="numeric" placeholder="${isLongVideo ? '00:00:00' : '00:00'}" value="${escapeHtml(formatDuration(videoStartValue, isLongVideo))}" ${State.isScanning || !chosenVideoDuration ? 'disabled' : ''} /></label>
      <label>Kết thúc (${timeFormatLabel})<input id="videoEnd" type="text" inputmode="numeric" placeholder="${isLongVideo ? '00:02:00' : '02:00'}" value="${escapeHtml(formatDuration(videoEndValue, isLongVideo))}" ${State.isScanning || !chosenVideoDuration ? 'disabled' : ''} /></label>
      <div class="scanner-range-presets">
        <button type="button" data-video-preset="30" ${State.isScanning || !chosenVideoDuration ? 'disabled' : ''}>30 giây đầu</button>
        <button type="button" data-video-preset="60" ${State.isScanning || !chosenVideoDuration ? 'disabled' : ''}>1 phút đầu</button>
        <button type="button" data-video-preset="120" ${State.isScanning || !chosenVideoDuration ? 'disabled' : ''}>2 phút đầu</button>
      </div>
      <small id="videoRangeSummary"></small>
    </div>` : '';  // không phải chế độ video thì để trống
  container.innerHTML = `<section class="scanner-panel">
    <p class="scanner-intro">Chọn ảnh hoặc nhấn “Chọn vùng” để khoanh phần cần phân tích. Nếu không khoanh, hệ thống sẽ kiểm tra toàn ảnh. Ảnh và video chỉ được gửi sau khi bạn bắt đầu quét.</p>
    <div class="scanner-tabs"><button data-mode="image" class="${State.mediaMode === 'image' ? 'active' : ''}">Ảnh (${images.length})</button><button data-mode="video" class="${State.mediaMode === 'video' ? 'active' : ''}">Video (${videos.length})</button></div>
    <input class="scanner-filter" id="mediaFilter" type="search" placeholder="Lọc theo tên hoặc URL" value="${escapeHtml(State.mediaFilter)}" ${State.isScanning ? 'disabled' : ''} />
    ${State.mediaMode === 'image' ? `<div class="scanner-toolbar"><strong>Đã chọn ${State.selectedImages.size}/10 ảnh</strong><button id="selectAllImages" ${State.isScanning ? 'disabled' : ''}>Chọn ảnh đủ điều kiện</button><button id="clearImages" ${State.isScanning ? 'disabled' : ''}>Bỏ chọn</button></div>` : `<div class="scanner-toolbar"><strong>Đã chọn ${video ? '1 video' : '0/1 video'} · tối đa 120 giây · tối đa 10 khung hình</strong></div>`}
    ${resultPanel}
    <div class="scanner-list">${itemsMarkup || '<p class="scanner-empty">Không tìm thấy ảnh đủ điều kiện trên trang. Ảnh nền CSS, nội dung canvas và ảnh trong iframe có thể không xuất hiện.</p>'}</div>
    ${videoRange}
    <div class="scanner-notice" id="mediaLimitMessage">${escapeHtml(message || State.mediaNotice || (State.mediaMode === 'video' ? (video && !chosenVideoDuration ? 'Chưa đọc được thời lượng hoặc video chưa sẵn sàng. Hãy tải video trên trang rồi thử lại.' : 'Video nhúng, video DRM và nguồn không cho chụp hình sẽ không thể phân tích.') : ''))}</div>
    <div class="scanner-progress" id="mediaProgress">${State.isScanning ? escapeHtml(State.mediaProgress || 'Đang xử lý') : ''}</div>
    ${State.isScanning ? '<div class="scanner-elapsed" id="mediaElapsed"></div>' : ''}
    <div class="scanner-actions">${State.isScanning ? '<button class="scanner-cancel" id="cancelMediaScan">Hủy quét</button>' : `<button class="scanner-start" id="startMediaScan" ${State.mediaMode === 'image' ? (!State.selectedImages.size ? 'disabled' : '') : (!video || !chosenVideoDuration ? 'disabled' : '')}>${State.mediaMode === 'image' ? 'Quét ảnh đã chọn' : 'Quét video đã chọn'}</button>${State.mediaMode === 'image' && failedSelectedCount ? `<button class="scanner-retry" id="retryFailedImages">Quét lại ${failedSelectedCount} ảnh lỗi</button>` : ''}${State.mediaMode === 'video' && video && (State.mediaStatuses.get(video.id) || mediaResultStatus(State.mediaResults.get(video.id))) === 'failed' ? '<button class="scanner-retry" id="retryVideoScan">Quét lại video</button>' : ''}`}</div>
  </section>`;  // Kết thúc nội dung HTML
  const applyMediaFilter = () => {  // Hàm lọc danh sách
    container.querySelectorAll('.scanner-media-entry').forEach(entry => {  // Duyệt từng thẻ
      const card = entry.querySelector('.scanner-media-card');  // Thẻ ảnh/video
      entry.hidden = State.mediaFilter ? !card?.dataset.search.includes(State.mediaFilter) : false;  // Không khớp chữ lọc thì ẩn
    });
  };
  applyMediaFilter();  // Lọc ngay khi vẽ xong
  container.querySelectorAll('[data-mode]').forEach(button => button.addEventListener('click', () => setMediaMode(button.dataset.mode)));  // Bấm thẻ Ảnh/Video thì đổi chế độ
  document.getElementById('mediaFilter')?.addEventListener('input', event => {  // Khi "mediaFilter" thay đổi
    State.mediaFilter = event.target.value.toLowerCase().trim();  // Lưu chữ lọc
    applyMediaFilter();  // Lọc lại
  });
  container.querySelectorAll('[data-media-id]').forEach(input => input.addEventListener('change', () => {  // Khi chọn hoặc bỏ chọn một mục
    const item = activeItems.find(entry => entry.id === input.dataset.mediaId);  // Tìm mục tương ứng
    if (State.mediaMode === 'image') toggleImageSelection(input.dataset.mediaId, input.checked, input);  // Ảnh: thêm hoặc bỏ khỏi danh sách
    else if (item?.type === 'video') {  // Video
      State.selectedImages.clear();  // Bỏ chọn mọi ảnh
      State.selectedVideo = input.checked ? input.dataset.mediaId : null;  // chỉ chọn được một video
      renderMediaScanner();  // Vẽ lại màn hình quét
    }
  }));
  container.querySelectorAll('[data-crop-media-id]').forEach(button => button.addEventListener('click', event => {  // Khi bấm nút chọn vùng
    event.preventDefault();  // Chặn hành vi mặc định
    event.stopPropagation();  // Không để thẻ cha nhận lệnh bấm
    openImageRegionSelector(button.dataset.cropMediaId);  // Mở hộp thoại chọn vùng
  }));
  document.getElementById('selectAllImages')?.addEventListener('click', () => {  // Khi bấm vào "selectAllImages"
    State.selectedVideo = null;  // Bỏ chọn video
    const query = State.mediaFilter.toLowerCase().trim();  // Chữ lọc
    const matchingImages = images.filter(item => `${item.alt || ''} ${item.src || ''} ${item.id}`.toLowerCase().includes(query));  // Các ảnh khớp chữ lọc
    const remainingSlots = MAX_SCAN_IMAGES - State.selectedImages.size;  // Số chỗ còn lại
    const unselectedMatches = matchingImages.filter(item => !State.selectedImages.has(item.id));  // Các ảnh khớp mà chưa chọn
    unselectedMatches.slice(0, remainingSlots).forEach(item => State.selectedImages.add(item.id));  // Chọn cho tới khi đủ
    const overflow = unselectedMatches.length > remainingSlots || matchingImages.filter(item => State.selectedImages.has(item.id)).length < matchingImages.length;  // Có ảnh nào không chọn được không
    renderMediaScanner(overflow ? `Đã chọn ${State.selectedImages.size}/10 ảnh. Một số ảnh đang lọc chưa được chọn vì giới hạn; ảnh đã chọn trước đó được giữ nguyên.` : '');  // Vẽ lại, kèm thông báo nếu vượt giới hạn
  });
  document.getElementById('clearImages')?.addEventListener('click', () => { State.selectedImages.clear(); renderMediaScanner(); });  // Bấm bỏ chọn tất cả
  document.getElementById('startMediaScan')?.addEventListener('click', () => {  // Khi bấm vào "startMediaScan"
    if (State.mediaMode === 'video') scanSelectedVideo();  // Chế độ video thì quét video
    else scanSelectedImages();  // không thì quét ảnh
  });
  document.getElementById('retryFailedImages')?.addEventListener('click', () => scanSelectedImages({ retryFailedOnly: true }));  // Bấm quét lại ảnh lỗi
  document.getElementById('retryVideoScan')?.addEventListener('click', scanSelectedVideo);  // Bấm quét lại video
  document.getElementById('cancelMediaScan')?.addEventListener('click', () => State.mediaAbortController?.abort());  // Bấm hủy thì dừng quét
  if (State.isScanning) {  // Đang quét
    const elapsed = document.getElementById('mediaElapsed');  // Lấy phần tử có id "mediaElapsed"
    if (elapsed && State.mediaStartedAt) elapsed.textContent = `${((Date.now() - State.mediaStartedAt) / 1000).toFixed(1)} giây`;  // Hiện số giây đã qua
  }
  if (video) {  // Đang chọn video
    const startInput = document.getElementById('videoStart');  // Lấy phần tử có id "videoStart"
    const endInput = document.getElementById('videoEnd');  // Lấy phần tử có id "videoEnd"
    const updateRange = ({ formatInputs = false } = {}) => {  // Hàm kiểm tra đoạn video
      const start = parseDurationInput(startInput?.value);  // Đọc thời điểm bắt đầu
      const end = parseDurationInput(endInput?.value);  // Đọc thời điểm kết thúc
      const valid = Number.isFinite(start) && Number.isFinite(end) && start >= 0 && end <= chosenVideoDuration && end > start && end - start <= MAX_VIDEO_SECONDS;  // Đoạn có hợp lệ không
      if (formatInputs) {  // Cần viết lại cho đúng dạng
        if (startInput && Number.isFinite(start) && start >= 0) startInput.value = formatDuration(Math.min(start, chosenVideoDuration), isLongVideo);  // ô bắt đầu
        if (endInput && Number.isFinite(end) && end >= 0) endInput.value = formatDuration(Math.min(end, chosenVideoDuration), isLongVideo);  // ô kết thúc
      }
      if (valid) State.mediaSegment = { start, end };  // Hợp lệ thì lưu
      const summary = document.getElementById('videoRangeSummary');  // Lấy phần tử có id "videoRangeSummary"
      if (summary) {  // Nếu có summary
        summary.textContent = Number.isFinite(start) && Number.isFinite(end)  // Chữ mô tả đoạn
          ? `Đoạn chọn: ${formatDuration(start, isLongVideo)} – ${formatDuration(end, isLongVideo)} (${Math.max(0, Math.round(end - start))} giây)${valid ? '' : ` · Đoạn phải nằm trong video (tối đa ${formatDuration(MAX_VIDEO_SECONDS, isLongVideo)}).`}`  // đọc được: hiện đoạn đã chọn
          : `Nhập đúng định dạng ${timeFormatLabel} (ví dụ ${isLongVideo ? '01:05:30' : '01:30'}) hoặc số giây.`;  // không đọc được: nhắc cách nhập
      }
      const scanButton = document.getElementById('startMediaScan');  // Lấy phần tử có id "startMediaScan"
      if (scanButton && State.mediaMode === 'video') scanButton.disabled = !valid;  // Đoạn không hợp lệ thì khóa nút quét
    };
    startInput?.addEventListener('input', () => updateRange());  // Khi nhập thời điểm bắt đầu
    endInput?.addEventListener('input', () => updateRange());  // Khi nhập thời điểm kết thúc
    startInput?.addEventListener('blur', () => updateRange({ formatInputs: true }));  // Rời ô bắt đầu thì viết lại cho đúng dạng
    endInput?.addEventListener('blur', () => updateRange({ formatInputs: true }));  // Rời ô kết thúc thì viết lại cho đúng dạng
    container.querySelectorAll('[data-video-preset]').forEach(presetBtn => {  // Duyệt các nút chọn nhanh
      presetBtn.addEventListener('click', () => {  // Khi bấm vào presetBtn
        const span = Number(presetBtn.dataset.videoPreset) || 60;  // Số giây của nút
        const targetEnd = Math.min(chosenVideoDuration, span);  // Không vượt quá thời lượng video
        if (startInput) startInput.value = formatDuration(0, isLongVideo);  // Bắt đầu từ 0
        if (endInput) endInput.value = formatDuration(targetEnd, isLongVideo);  // Đặt thời điểm kết thúc
        updateRange({ formatInputs: true });  // Kiểm tra lại
      });
    });
    updateRange();  // Kiểm tra ngay khi vẽ xong
  }
  const newList = container.querySelector('.scanner-list');  // Danh sách mới
  if (newList && prevListScrollTop) newList.scrollTop = prevListScrollTop;  // Trả lại vị trí cuộn của danh sách
  if (prevContainerScrollTop) container.scrollTop = prevContainerScrollTop;  // Trả lại vị trí cuộn của khung
  if (State.scannerTabMode && prevPageScrollY) window.scrollTo(window.scrollX, prevPageScrollY);  // Trả lại vị trí cuộn của trang
  if (activeMediaId) {  // Trước đó có ô đang được chọn
    const focusedInput = [...container.querySelectorAll('[data-media-id]')].find(el => el.dataset.mediaId === activeMediaId);  // tìm lại ô đó
    focusedInput?.focus({ preventScroll: true });  // chọn lại, không cuộn trang
  }
}

function sameImageRegion(a, b) {  // Hai vùng ảnh có giống nhau không
  if (!a && !b) return true;  // Cả hai đều trống thì giống
  if (!a || !b) return false;  // Một bên trống thì khác
  return a.x === b.x && a.y === b.y && a.width === b.width && a.height === b.height;  // So bốn giá trị
}

async function scanSelectedImages({ retryFailedOnly = false } = {}) {  // Quét các ảnh đã chọn
  if (State.isScanning || State.mediaMode !== 'image' || State.selectedImages.size > MAX_SCAN_IMAGES || !State.selectedImages.size) return;  // Không đủ điều kiện thì dừng
  const queue = State.mediaItems.filter(item => {  // Lọc ra các ảnh cần quét
    if (!State.selectedImages.has(item.id)) return false;  // chưa chọn thì bỏ qua
    const existingResult = State.mediaResults.get(item.id);  // kết quả cũ
    const currentStatus = State.mediaStatuses.get(item.id) || mediaResultStatus(existingResult);  // trạng thái hiện tại
    if (retryFailedOnly) return currentStatus === 'failed';  // chế độ quét lại: chỉ lấy ảnh lỗi
    if (!existingResult || ['failed', 'cancelled', 'queued'].includes(currentStatus)) return true;  // chưa có kết quả hoặc bị lỗi thì quét
    return !sameImageRegion(State.imageRegions.get(item.id) || null, existingResult.selected_region || null);  // vùng chọn đã đổi thì quét lại
  });
  if (!queue.length) {  // Không có ảnh nào cần quét
    renderMediaScanner(retryFailedOnly  // báo cho người dùng
      ? 'Không có ảnh lỗi trong lựa chọn để quét lại.'  // không có ảnh lỗi
      : 'Tất cả ảnh đã chọn đều đã có kết quả. Hãy chọn thêm ảnh mới hoặc khoanh lại vùng để quét tiếp.');  // tất cả đã có kết quả
    return;  // dừng hàm tại đây
  }
  if (!State.scannerTabMode) {  // Đang ở popup
    try {  // Thử chạy
      await openPersistentMediaScanner('image', queue.map(item => item.id));  // chuyển sang tab riêng để quét
    } catch (error) {  // Nếu có lỗi
      renderMediaScanner(`Không thể mở màn hình quét bền vững: ${error.message}`);  // Vẽ lại màn hình kèm thông báo
    }
    return;  // dừng hàm tại đây
  }
  const hasCroppedImages = queue.some(item => State.imageRegions.has(item.id));  // Có ảnh nào đã khoanh vùng không
  const mediaDescription = hasCroppedImages  // Mô tả dữ liệu sẽ gửi
    ? 'các ảnh bạn chọn; với ảnh đã khoanh, chỉ phần trong khung'  // có khoanh vùng
    : 'các ảnh bạn chọn';  // gửi cả ảnh
  if (!confirmRemoteMediaSubmission(mediaDescription)) {  // Người dùng không đồng ý
    renderMediaScanner('Đã hủy gửi ảnh tới API từ xa.');  // Vẽ lại màn hình kèm thông báo
    return;  // dừng hàm tại đây
  }
  State.isScanning = true;  // Đánh dấu đang quét
  State.mediaAbortController = new AbortController();  // Tạo công cụ để dừng quét
  State.mediaSessionId = null;  // Xóa mã phiên quét
  State.mediaNotice = '';  // Xóa thông báo cũ
  State.mediaQueueIds = queue.map(item => item.id);  // Lưu hàng đợi
  State.mediaStageDetail = '';  // Xóa chi tiết bước
  State.mediaActiveId = null;  // Không còn mục nào đang quét
  State.mediaProgress = 'Đang kết nối máy chủ phân tích…';  // Đặt chữ tiến độ
  renderMediaScanner();  // Vẽ lại màn hình quét
  try {  // Thử chạy
    State.mediaSessionId = await ApiService.startMediaSession('image', State.mediaAbortController.signal);  // Tạo phiên quét trên máy chủ
    queue.forEach(item => {  // Duyệt các ảnh trong hàng đợi
      State.mediaStatuses.set(item.id, 'queued');  // Đổi trạng thái thành "queued"
      State.mediaResults.delete(item.id);  // Xóa kết quả cũ
    });
    startMediaElapsedTimer();  // Bắt đầu đếm thời gian
    updateImageQueueProgress();  // Cập nhật tiến độ
    await persistMediaResults();  // Lưu kết quả
    renderMediaScanner();  // Vẽ lại màn hình quét
    for (const item of queue) {  // Quét lần lượt từng ảnh
      if (State.mediaAbortController.signal.aborted) break;  // Người dùng đã dừng
      State.mediaActiveId = item.id;  // Đánh dấu mục đang quét
      State.mediaStatuses.set(item.id, 'preparing');  // Đổi trạng thái thành "preparing"
      updateImageQueueProgress();  // Cập nhật tiến độ
      renderMediaScanner();  // Vẽ lại màn hình quét
      let completedItem = false;  // Ảnh này xong chưa
      for (let attempt = 0; attempt < 2 && !completedItem; attempt += 1) {  // Thử tối đa 2 lần
        try {  // Thử chạy
          State.mediaStatuses.set(item.id, 'analyzing');  // Đổi trạng thái thành "analyzing"
          State.mediaStageDetail = `đang gửi ảnh ${State.mediaQueueIds.indexOf(item.id) + 1}/${queue.length}${attempt ? ' · thử lại lần cuối' : ''}`;  // Ghi chi tiết bước đang làm
          updateImageQueueProgress();  // Cập nhật tiến độ
          renderMediaScanner();  // Vẽ lại màn hình quét
          const selectedRegion = State.imageRegions.get(item.id);  // Vùng đã chọn
          const mediaToAnalyze = await createCroppedMediaItemForScan(item);  // Cắt ảnh nếu cần
          const response = await ApiService.analyzeDeepfake(State.currentUrl, [mediaToAnalyze], State.mediaAbortController.signal, State.mediaSessionId);  // Gửi ảnh tới máy chủ
          const result = response.items?.find(entry => entry.id === item.id) || { id: item.id, src: item.src, type: item.type, error: 'Backend không trả kết quả cho media này.' };  // Lấy kết quả của ảnh, không có thì báo lỗi
          result.src = item.src;  // Lưu địa chỉ ảnh gốc
          if (selectedRegion) result.selected_region = selectedRegion;  // Lưu vùng đã quét
          result.processing_time_ms = response.processing_time_ms ?? result.processing_time_ms;  // Lưu thời gian xử lý
          State.mediaResults.set(item.id, result);  // Lưu kết quả của mục này
          State.mediaStatuses.set(item.id, mediaResultStatus(result));  // Cập nhật trạng thái theo kết quả
          completedItem = true;  // đánh dấu đã xong
          await persistMediaResults();  // Lưu kết quả
        } catch (error) {  // Nếu có lỗi
          if (error.name === 'AbortError') {  // Người dùng đã hủy
            State.mediaStatuses.set(item.id, 'cancelled');  // Đổi trạng thái thành "cancelled"
            State.mediaResults.set(item.id, { id: item.id, src: item.src, type: item.type, error: 'Đã hủy' });  // Lưu kết quả: đã hủy
            await persistMediaResults();  // Lưu kết quả
            completedItem = true;  // đánh dấu đã xong
          } else if (attempt === 0 && isRetryableScanError(error)) {  // Lỗi tạm thời ở lần đầu thì thử lại
            State.mediaStageDetail = `lỗi tạm thời ở ảnh ${State.mediaQueueIds.indexOf(item.id) + 1}/${queue.length} · sẽ thử lại 1 lần`;  // Ghi chi tiết bước đang làm
            updateImageQueueProgress();  // Cập nhật tiến độ
            renderMediaScanner();  // Vẽ lại màn hình quét
            continue;  // bỏ qua, sang mục tiếp theo
          } else {  // Ngược lại
            State.mediaStatuses.set(item.id, 'failed');  // Đổi trạng thái thành "failed"
            State.mediaResults.set(item.id, { id: item.id, src: item.src, type: item.type, error: error.message });  // Lưu kết quả kèm lỗi nếu có
            await persistMediaResults();  // Lưu kết quả
            completedItem = true;  // đánh dấu đã xong
          }
        }
      }
      State.mediaActiveId = null;  // Không còn mục nào đang quét
      State.mediaStageDetail = '';  // Xóa chi tiết bước
      updateImageQueueProgress();  // Cập nhật tiến độ
      renderMediaScanner();  // Vẽ lại màn hình quét
      if (State.mediaAbortController.signal.aborted) break;  // Người dùng đã dừng
    }
    if (State.mediaAbortController.signal.aborted) {  // Đã dừng giữa chừng
      for (const item of queue) {  // duyệt các ảnh còn lại
        if (!['completed', 'failed', 'inconclusive', 'cancelled'].includes(State.mediaStatuses.get(item.id))) {  // ảnh chưa có kết quả
          State.mediaStatuses.set(item.id, 'cancelled');  // Đổi trạng thái thành "cancelled"
          State.mediaResults.set(item.id, { id: item.id, src: item.src, type: item.type, error: 'Đã hủy' });  // Lưu kết quả: đã hủy
        }
      }
      updateImageQueueProgress();  // Cập nhật tiến độ
      await persistMediaResults();  // Lưu kết quả
    }
  } catch (error) {  // Nếu có lỗi
    if (!State.mediaSessionId) {  // Chưa tạo được phiên
      State.mediaNotice = `Không thể bắt đầu phiên quét: ${error.message}`;  // Đặt thông báo
    } else {  // Ngược lại
      for (const item of queue) {  // duyệt các ảnh
        if (!['completed', 'failed', 'inconclusive', 'cancelled'].includes(State.mediaStatuses.get(item.id))) {  // ảnh chưa có kết quả
          State.mediaStatuses.set(item.id, error.name === 'AbortError' ? 'cancelled' : 'failed');  // Cập nhật trạng thái theo kết quả
          State.mediaResults.set(item.id, { id: item.id, src: item.src, type: item.type, error: error.name === 'AbortError' ? 'Đã hủy' : error.message });  // Lưu kết quả kèm lỗi nếu có
        }
      }
      await persistMediaResults();  // Lưu kết quả
    }
  } finally {  // Dù thành công hay lỗi vẫn chạy
    await ApiService.finishMediaSession(State.mediaSessionId);  // Kết thúc phiên quét trên máy chủ
    State.mediaSessionId = null;  // Xóa mã phiên quét
    State.isScanning = false;  // Đánh dấu đã quét xong
    State.mediaActiveId = null;  // Không còn mục nào đang quét
    State.mediaAbortController = null;  // Xóa công cụ dừng quét
    State.mediaStageDetail = '';  // Xóa chi tiết bước
    stopMediaElapsedTimer();  // Dừng đếm thời gian
    renderMediaScanner();  // Vẽ lại màn hình quét
  }
}

function waitForScanOperation(operation, signal, timeoutMs, timeoutMessage) {  // Chờ một việc, có giới hạn thời gian và có thể hủy
  return new Promise((resolve, reject) => {  // Tạo lời hứa, chờ kết quả
    let settled = false;  // Đã kết thúc chưa
    const finish = (error, value) => {  // Hàm kết thúc
      if (settled) return;  // kết thúc rồi thì dừng
      settled = true;  // đánh dấu đã kết thúc
      clearTimeout(timer);  // Hủy bộ hẹn giờ timer
      if (error) reject(error);  // có lỗi thì báo lỗi
      else resolve(value);  // không thì trả kết quả
    };
    const timer = setTimeout(() => finish(new Error(timeoutMessage)), timeoutMs);  // Quá thời gian thì báo lỗi
    if (signal?.aborted) {  // Đã hủy từ trước
      finish(new DOMException('Đã hủy thao tác.', 'AbortError'));  // báo đã hủy
      return;  // dừng hàm tại đây
    }
    signal?.addEventListener('abort', () => finish(new DOMException('Đã hủy thao tác.', 'AbortError')), { once: true });  // Khi người dùng hủy
    Promise.resolve().then(operation).then(value => finish(null, value)).catch(error => finish(error));  // Chạy việc và chờ kết quả
  });
}

async function captureVideoFrameFromPage(tab, video, timestamp, segmentStart, segmentEnd) {  // Lấy một khung hình từ video trên trang
  const frame = await sendPageMessage(tab.id, {  // Nhờ content script chụp
    action: 'captureVideoFrameForAnalysis', id: video.id, timestamp, segmentStart, segmentEnd,  // video, thời điểm và đoạn đã chọn
  }, tab.url);  // địa chỉ trang
  if (!frame?.ok || !frame.data_url) {  // Không chụp được
    throw new Error(frame?.error || 'Không thể đọc frame trực tiếp từ video.');  // báo lỗi
  }
  const bitmap = await createImageBitmap(await (await fetch(frame.data_url)).blob());  // Giải mã ảnh
  try {  // Thử chạy
    const canvas = document.createElement('canvas');  // Tạo thẻ canvas
    canvas.width = bitmap.width;  // Chiều rộng khung vẽ
    canvas.height = bitmap.height;  // Chiều cao khung vẽ
    const context = canvas.getContext('2d', { willReadFrequently: true });  // Lấy công cụ vẽ 2D
    if (!context) throw new Error('Không tạo được bộ đệm lọc frame.');  // Không tạo được thì báo lỗi
    context.drawImage(bitmap, 0, 0);  // Vẽ khung hình
    const filter = await YuNetClientFilter.hasFace(context.getImageData(0, 0, canvas.width, canvas.height));  // Kiểm tra có khuôn mặt không
    if (!filter.found) {  // Không có khuôn mặt
      return { timestamp_seconds: frame.timestampSeconds, client_face_found: false, client_filter_ms: filter.elapsedMs };  // trả về không kèm ảnh
    }
    return {  // Trả về kết quả
      data_url: frame.data_url,  // data_url: dữ liệu ảnh
      timestamp_seconds: frame.timestampSeconds,  // timestamp_seconds: thời điểm
      client_face_found: true,  // client_face_found: có khuôn mặt
      client_filter_ms: filter.elapsedMs,  // client_filter_ms: thời gian lọc
    };
  } finally {  // Dù thành công hay lỗi vẫn chạy
    bitmap.close();  // giải phóng ảnh
  }
}

async function scanSelectedVideo() {  // Quét video đã chọn
  const video = State.mediaItems.find(item => item.id === State.selectedVideo && item.type === 'video');  // Tìm video
  if (State.isScanning || !video || !Number.isFinite(video.duration) || video.duration <= 0) return;  // Không đủ điều kiện thì dừng
  const start = parseDurationInput(document.getElementById('videoStart')?.value);  // Đọc thời điểm bắt đầu
  const end = parseDurationInput(document.getElementById('videoEnd')?.value);  // Đọc thời điểm kết thúc
  if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end <= start || end > video.duration || end - start > MAX_VIDEO_SECONDS) {  // Đoạn không hợp lệ
    renderMediaScanner('Đoạn video phải đúng định dạng MM:SS, nằm trong thời lượng video và không vượt quá 02:00.');  // Vẽ lại màn hình kèm thông báo
    return;  // dừng hàm tại đây
  }
  if (!State.scannerTabMode) {  // Đang ở popup
    try {  // Thử chạy
      await openPersistentMediaScanner('video', [video.id], { start, end });  // chuyển sang tab riêng để quét
    } catch (error) {  // Nếu có lỗi
      renderMediaScanner(`Không thể mở màn hình quét bền vững: ${error.message}`);  // Vẽ lại màn hình kèm thông báo
    }
    return;  // dừng hàm tại đây
  }
  const tab = State.currentTabId && chrome.tabs?.get  // Tab chứa video
    ? await chrome.tabs.get(State.currentTabId) : await safeGetActiveTab();  // lấy theo mã, không có thì lấy tab đang mở
  if (!tab.id || typeof chrome === 'undefined' || !chrome.tabs?.sendMessage) {  // Không gửi được tin cho tab
    renderMediaScanner('Trình duyệt không cho phép chụp frame từ tab hiện tại.');  // Vẽ lại màn hình kèm thông báo
    return;  // dừng hàm tại đây
  }
  if (!confirmRemoteMediaSubmission('các frame khuôn mặt được giữ lại')) {  // Người dùng không đồng ý
    renderMediaScanner('Đã hủy gửi frame tới API từ xa.');  // Vẽ lại màn hình kèm thông báo
    return;  // dừng hàm tại đây
  }
  const frameCount = 10;  // Số khung hình cần lấy
  State.isScanning = true;  // Đánh dấu đang quét
  State.mediaAbortController = new AbortController();  // Tạo công cụ để dừng quét
  State.mediaSessionId = null;  // Xóa mã phiên quét
  State.mediaNotice = '';  // Xóa thông báo cũ
  State.mediaQueueIds = [video.id];  // Lưu hàng đợi
  State.mediaSegment = { start, end };  // Lưu đoạn video
  startMediaElapsedTimer();  // Bắt đầu đếm thời gian
  State.mediaProgress = 'Đang kết nối máy chủ phân tích…';  // Đặt chữ tiến độ
  renderMediaScanner();  // Vẽ lại màn hình quét
  try {  // Thử chạy
    State.mediaSessionId = await ApiService.startMediaSession('video', State.mediaAbortController.signal);  // Tạo phiên quét trên máy chủ
    State.mediaStatuses.set(video.id, 'preparing');  // Đổi trạng thái thành "preparing"
    State.mediaResults.delete(video.id);  // Xóa kết quả cũ
    await persistMediaResults();  // Lưu kết quả
    State.mediaProgress = `Đang chuẩn bị video · đoạn ${formatDuration(start)}–${formatDuration(end)}`;  // Đặt chữ tiến độ
    renderMediaScanner();  // Vẽ lại màn hình quét
    const frames = [];  // Các khung hình giữ lại
    const filterTimes = [];  // Thời gian lọc từng khung
    let rejectedFrames = 0;  // Số khung hình bỏ qua
    for (let index = 0; index < frameCount; index += 1) {  // Lấy lần lượt 10 khung hình
      if (State.mediaAbortController.signal.aborted) break;  // Người dùng đã dừng
      const timestamp = start + (end - start) * ((index + 0.5) / frameCount);  // Thời điểm chia đều trong đoạn
      State.mediaStatuses.set(video.id, 'extracting');  // Đổi trạng thái thành "extracting"
      State.mediaProgress = 'Đang đọc frame ' + (index + 1) + '/' + frameCount + ' trực tiếp từ video · có mặt ' + frames.length + ' · bỏ qua ' + rejectedFrames + ' · đoạn ' + formatDuration(start) + '–' + formatDuration(end);  // Đặt chữ tiến độ
      renderMediaScanner();  // Vẽ lại màn hình quét
      const frame = await waitForScanOperation(  // Lấy khung hình, có giới hạn thời gian
        () => captureVideoFrameFromPage(tab, video, timestamp, start, end),  // chụp và lọc khuôn mặt
        State.mediaAbortController.signal,  // tín hiệu để hủy
        25000,  // tối đa 25 giây
        'Frame ' + (index + 1) + '/10 không phản hồi sau 25 giây. Video có thể bị CORS/DRM chặn hoặc không còn sẵn sàng.',  // lời báo khi quá thời gian
      );
      if (Number.isFinite(frame.client_filter_ms)) filterTimes.push(frame.client_filter_ms);  // Lưu thời gian lọc
      if (frame.client_face_found && frame.data_url) {  // Có khuôn mặt
        const lastTs = frames.length ? frames[frames.length - 1].timestamp_seconds : -Infinity;  // thời điểm của khung trước
        let resolvedTs = Number(frame.timestamp_seconds);  // thời điểm thật của khung này
        if (!Number.isFinite(resolvedTs) || resolvedTs < start || resolvedTs > end || resolvedTs <= lastTs) {  // Thời điểm sai hoặc không tăng
          resolvedTs = (timestamp > lastTs && timestamp <= end) ? timestamp : Math.min(end, Math.max(start, lastTs + 0.001));  // chọn thời điểm hợp lệ gần nhất
        }
        if (resolvedTs > lastTs && resolvedTs >= start && resolvedTs <= end) {  // Thời điểm hợp lệ
          frames.push({ data_url: frame.data_url, timestamp_seconds: Number(resolvedTs.toFixed(4)) });  // giữ khung hình
        }
      } else {  // Không có khuôn mặt
        rejectedFrames += 1;  // tăng số khung bỏ qua
      }
      await new Promise(resolve => setTimeout(resolve, 150));  // Nghỉ 0,15 giây
    }
    if (State.mediaAbortController.signal.aborted) {  // Người dùng đã dừng
      State.mediaStatuses.set(video.id, 'cancelled');  // Đổi trạng thái thành "cancelled"
      State.mediaResults.set(video.id, { id: video.id, src: video.src, type: 'video', error: 'Đã hủy quét.' });  // Lưu kết quả: đã hủy
      await persistMediaResults();  // Lưu kết quả
      return;  // dừng hàm tại đây
    }
    const sortedFilterTimes = [...filterTimes].sort((a, b) => a - b);  // Xếp thời gian lọc tăng dần
    const clientFilterStats = {  // Số liệu lọc khuôn mặt
      model: 'YuNet 2026may · ONNX Runtime Web WASM',  // model: tên mô hình lọc
      runtime_initialization_ms: YuNetClientFilter.initializationMs === null  // runtime_initialization_ms: thời gian nạp
        ? null : Number(YuNetClientFilter.initializationMs.toFixed(2)),  // không có thì để trống
      sampled_frames: filterTimes.length,  // sampled_frames: số khung đã xem
      candidate_frames: frames.length,  // candidate_frames: số khung giữ lại
      rejected_frames: rejectedFrames,  // rejected_frames: số khung bỏ qua
      mean_ms_per_frame: filterTimes.length ? Number((filterTimes.reduce((sum, value) => sum + value, 0) / filterTimes.length).toFixed(2)) : null,  // mean_ms_per_frame: thời gian trung bình
      p95_ms_per_frame: sortedFilterTimes.length ? Number(sortedFilterTimes[Math.min(sortedFilterTimes.length - 1, Math.ceil(sortedFilterTimes.length * 0.95) - 1)].toFixed(2)) : null,  // p95_ms_per_frame: 95% số khung nhanh hơn mức này
    };
    if (frames.length < 3) {  // Ít hơn 3 khung có khuôn mặt
      State.mediaStatuses.set(video.id, 'inconclusive');  // Đổi trạng thái thành "inconclusive"
      State.mediaResults.set(video.id, {  // Lưu kết quả: không đủ dữ liệu
        id: video.id, src: video.src, type: 'video', status: 'NO_DATA',  // mã, địa chỉ, loại và trạng thái
        error: `Chỉ tìm thấy ${frames.length}/10 khung hình có khuôn mặt; cần ít nhất 3 khung hình để phân tích.`,  // lời giải thích
        client_filter_stats: clientFilterStats, face_detected: false  // số liệu lọc
      });
      State.mediaNotice = `Chưa đủ 3 khung hình có khuôn mặt để gửi phân tích (đã bỏ qua ${rejectedFrames} khung hình không có mặt).`;  // Đặt thông báo
      await persistMediaResults();  // Lưu kết quả
      showToast(`Chỉ tìm thấy ${frames.length}/10 khung hình có khuôn mặt`, 'warning');  // Hiện thông báo nhỏ
      return;  // dừng hàm tại đây
    }
    State.mediaStatuses.set(video.id, 'uploading');  // Đổi trạng thái thành "uploading"
    State.mediaProgress = `Đã giữ ${frames.length}/${frameCount} khung hình có khuôn mặt · đang gửi phân tích · đoạn ${formatDuration(start)}–${formatDuration(end)}`;  // Đặt chữ tiến độ
    renderMediaScanner();  // Vẽ lại màn hình quét
    const payload = {  // Dữ liệu gửi đi
      id: video.id,  // id: mã video
      src: video.src,  // src: địa chỉ video
      session_id: State.mediaSessionId,  // session_id: mã phiên
      duration_seconds: video.duration,  // duration_seconds: thời lượng
      segment_start_seconds: start,  // segment_start_seconds: bắt đầu đoạn
      segment_end_seconds: end,  // segment_end_seconds: kết thúc đoạn
      frames,  // frames: các khung hình
      client_filter_stats: clientFilterStats,  // client_filter_stats: số liệu lọc
    };
    let response;  // Phản hồi của máy chủ
    for (let attempt = 0; attempt < 2; attempt += 1) {  // Thử tối đa 2 lần
      try {  // Thử chạy
        response = await ApiService.analyzeVideo(State.currentUrl, payload, State.mediaAbortController.signal);  // Gửi tới máy chủ
        break;  // dừng vòng lặp
      } catch (error) {  // Nếu có lỗi
        if (attempt === 0 && isRetryableScanError(error)) {  // Lỗi tạm thời ở lần đầu thì thử lại
          State.mediaProgress = 'Lỗi mạng tạm thời · đang thử gửi lại 1 lần';  // Đặt chữ tiến độ
          renderMediaScanner();  // Vẽ lại màn hình quét
          continue;  // bỏ qua, sang mục tiếp theo
        }
        throw error;  // báo lỗi ra ngoài
      }
    }
    State.mediaResults.set(video.id, response.items?.[0] || { id: video.id, src: video.src, type: 'video', error: 'Backend không trả kết quả video.' });  // Lưu kết quả video
    State.mediaStatuses.set(video.id, mediaResultStatus(State.mediaResults.get(video.id)));  // Cập nhật trạng thái theo kết quả
    await persistMediaResults();  // Lưu kết quả
    showToast('Đã hoàn tất phân tích video', 'success');  // Hiện thông báo nhỏ
  } catch (error) {  // Nếu có lỗi
    if (!State.mediaSessionId) {  // Chưa tạo được phiên
      State.mediaNotice = `Không thể bắt đầu phiên video: ${error.message}`;  // Đặt thông báo
    } else {  // Ngược lại
      State.mediaStatuses.set(video.id, error.name === 'AbortError' ? 'cancelled' : 'failed');  // Cập nhật trạng thái theo kết quả
      State.mediaResults.set(video.id, { id: video.id, src: video.src, type: 'video', error: error.name === 'AbortError' ? 'Đã hủy quét.' : error.message });  // Lưu kết quả kèm lỗi nếu có
      await persistMediaResults();  // Lưu kết quả
    }
    if (error.name !== 'AbortError') showToast(error.message || 'Quét video thất bại', 'error');  // Không phải do hủy thì hiện lỗi
  } finally {  // Dù thành công hay lỗi vẫn chạy
    try {  // Thử chạy
      await waitForScanOperation(  // Trả video về trạng thái cũ
        () => sendPageMessage(tab.id, { action: 'restoreVideoAfterCapture', id: video.id }, tab.url),  // nhờ content script khôi phục
        null, 5000, 'Không thể khôi phục trạng thái video đúng hạn.',  // tối đa 5 giây
      );
    } catch { }  // Lỗi thì bỏ qua
    await ApiService.finishMediaSession(State.mediaSessionId);  // Kết thúc phiên quét trên máy chủ
    State.mediaSessionId = null;  // Xóa mã phiên quét
    State.isScanning = false;  // Đánh dấu đã quét xong
    State.mediaActiveId = null;  // Không còn mục nào đang quét
    State.mediaProgress = '';  // Xóa chữ tiến độ
    State.mediaAbortController = null;  // Xóa công cụ dừng quét
    State.mediaSegment = null;  // Xóa đoạn video đã chọn
    stopMediaElapsedTimer();  // Dừng đếm thời gian
    renderMediaScanner();  // Vẽ lại màn hình quét
  }
}

async function restoreMediaScanHandoff(handoffId) {  // Tiếp tục phiên quét trong tab riêng
  const handoff = await consumeMediaScanHandoff(handoffId);  // Lấy dữ liệu từ popup
  if (!handoff || !Number.isInteger(handoff.tabId) || !/^https?:\/\//i.test(handoff.url || '')) {  // Không có hoặc không hợp lệ
    throw new Error('Phiên chuyển sang màn hình quét đã hết hạn. Hãy chọn media và bắt đầu lại.');  // báo lỗi
  }
  const sourceTab = await chrome.tabs.get(handoff.tabId);  // Lấy tab nguồn
  if (!sourceTab?.url || sourceTab.url !== handoff.url) {  // Trang nguồn đã đổi
    throw new Error('Trang nguồn đã thay đổi. Hãy mở lại media scanner trên trang cần quét.');  // báo lỗi
  }
  State.scannerTabMode = true;  // Đánh dấu đang ở tab riêng
  const scannerTab = await getCurrentExtensionTab();  // Tab quét hiện tại
  State.scannerTabId = scannerTab?.id || null;  // Lưu mã tab quét
  State.currentTabId = sourceTab.id;  // Lưu mã tab nguồn
  State.currentUrl = sourceTab.url;  // Lưu địa chỉ trang nguồn
  State.mediaMode = handoff.mode === 'video' ? 'video' : 'image';  // Chế độ ảnh hoặc video
  State.mediaSegment = handoff.segment || null;  // Đoạn video đã chọn
  State.mediaItems = await discoverMedia(sourceTab);  // Tìm lại ảnh/video trên trang
  const currentIds = new Set(State.mediaItems.map(item => item.id));  // Mã các mục hiện có
  if (State.mediaMode === 'image') {  // Chế độ ảnh
    State.selectedImages = new Set((handoff.selectedIds || []).filter(id => currentIds.has(id)));  // Khôi phục ảnh đã chọn
    State.imageRegions = new Map(Object.entries(handoff.imageRegions || {})  // Khôi phục vùng ảnh
      .filter(([id, region]) => currentIds.has(id) && isNormalizedImageRegion(region)));  // chỉ giữ vùng hợp lệ
  } else {  // Ngược lại
    State.selectedVideo = currentIds.has(handoff.selectedIds?.[0]) ? handoff.selectedIds[0] : null;  // Khôi phục video đã chọn
  }
  const cacheKey = `media_scan_v2_${State.currentTabId}`;  // Tên khóa lưu kết quả
  const cached = await safeStorageGet(cacheKey);  // Đọc kết quả cũ
  const scan = cached[cacheKey];  // Lấy nội dung
  State.mediaResults = new Map(scan?.url === State.currentUrl  // Cùng trang thì dùng lại kết quả
    ? Object.entries(scan.results || {}).filter(([id, result]) => currentIds.has(id)  // của các mục còn trên trang
      && State.mediaItems.some(item => item.id === id && item.src === result.src)) : []);  // và đúng địa chỉ ảnh
  State.mediaStatuses = new Map([...State.mediaResults].map(([id, result]) => [id, mediaResultStatus(result)]));  // Tính trạng thái từng mục
  UI.setPageInfo(sourceTab);  // Hiện thông tin trang
  UI.showView('deepfakeDetailView');  // Mở màn hình "deepfakeDetailView"
  const missing = handoff.selectedIds?.length - (State.mediaMode === 'image' ? State.selectedImages.size : Number(Boolean(State.selectedVideo)));  // Số mục không còn trên trang
  renderMediaScanner(missing > 0 ? `${missing} mục đã chọn không còn trên trang nguồn; các mục còn lại sẽ tiếp tục.` : '');  // Vẽ màn hình, kèm thông báo nếu thiếu
  return (State.mediaMode === 'image' ? State.selectedImages.size > 0 : Boolean(State.selectedVideo));  // Trả về có mục để quét hay không
}

function renderModelPredictions(predictions) {  // Vẽ kết quả của từng mô hình
  if (!Array.isArray(predictions) || predictions.length === 0) return '';  // Không có thì trả về rỗng
  const rows = predictions.map((model, idx) => {  // Duyệt từng mô hình
    const score = model.status === 'COMPLETED' && Number.isFinite(Number(model.score))  // Điểm của mô hình
      ? `${Number(model.score).toFixed(1)}/100 · ${escapeHtml(getClassificationLabel(model.classification))}`  // có điểm: điểm và phân loại
      : escapeHtml(getPipelineStatusLabel(model.status || 'NO_DATA'));  // không có điểm: trạng thái
    const error = model.error ? `<div class="signal-desc">${escapeHtml(localizeUiText(model.error))}</div>` : '';  // Lỗi nếu có
    return `<div class="signal-desc"><strong>Bộ phân tích ${idx + 1}:</strong> ${score}</div>${error}`;  // Trả về một dòng
  }).join('');  // ghép lại
  const note = predictions.length > 1  // Ghi chú
    ? 'Điểm tổng hợp từ nhiều bộ đánh giá để tăng độ tin cậy.'  // khi có nhiều mô hình
    : 'Điểm đánh giá trên thang 0–100.';  // khi chỉ có một
  return `<div class="model-predictions"><div class="signal-desc"><strong>Chi tiết các bộ phân tích</strong></div>${rows}<div class="signal-desc">${note}</div></div>`;  // Trả về cả khối
}

function renderDeepfakeDetail(result) {  // Vẽ trang chi tiết deepfake
  const container = document.getElementById('deepfakeDetailContent');  // Lấy phần tử có id "deepfakeDetailContent"
  if (!result || !Array.isArray(result.items) || result.items.length === 0) {  // Chưa có kết quả
    const message = result?.error || 'Chọn ảnh hoặc video trên trang để bắt đầu kiểm tra.';  // lời nhắc
    container.innerHTML = `<div class="empty-detail"><div class="empty-detail-title">${escapeHtml(getPipelineStatusLabel(result?.status || 'NO_DATA'))}</div><div class="empty-detail-desc">${escapeHtml(message)}</div><button class="empty-detail-btn" id="emptyScanDfBtn">Chọn ảnh/video</button></div>`;  // hiện màn hình trống kèm nút quét
    const btn = document.getElementById('emptyScanDfBtn');  // Lấy phần tử có id "emptyScanDfBtn"
    if (btn) btn.addEventListener('click', () => setDeepfakeDetailTab('scanner'));  // Bấm nút thì mở màn hình chọn ảnh/video
    return;  // dừng hàm tại đây
  }

  const scoreFor = (status, scoreType, value) => status === 'COMPLETED'  // Lấy điểm nếu hợp lệ
    && ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(scoreType)  // đúng loại điểm
    && Number.isFinite(value) ? value : null;  // và là số, không thì để trống
  const overallScore = scoreFor(result.status, result.score_type, result.overall_score);  // Điểm chung
  const explanation = result.explanation || {};  // Phần giải thích
  const explanationRows = (explanation.items || []).map(entry => `
    <div class="signal-item"><div class="signal-info">
      <div class="xai-factor-header"><span class="signal-name">${escapeHtml(localizeUiText(entry.name))}</span>${formatXaiBadge(entry)}</div>
      ${(entry.evidence || []).map(value => `<div class="signal-desc">${escapeHtml(localizeUiText(value))}</div>`).join('')}
    </div></div>`).join('');  // ghép lại
  const mediaItems = result.items.map(rawItem => {  // Tạo thẻ cho từng ảnh/video
    const item = resolveMediaItem(rawItem);  // Ghép thông tin ảnh
    const score = scoreFor(item.status, item.score_type, item.deepfake_score);  // Điểm của ảnh
    const meterStyle = '';  // Kiểu của thanh điểm
    const meterClass = score !== null ? `confidence-meter-fill ${getBarClass(score)}` : 'confidence-meter-fill';  // Lớp CSS của thanh điểm
    const thumbSrc = item.thumbnail && !String(item.thumbnail).startsWith('img_') ? item.thumbnail : '';  // Địa chỉ ảnh nhỏ
    const icon = thumbSrc  // Chọn hình đại diện
      ? `<img src="${escapeHtml(thumbSrc)}" alt="" />`  // ảnh nhỏ
      : item.type === 'video'  // video
        ? `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="23 7 16 12 23 17 23 7"/><rect x="1" y="5" width="15" height="14" rx="2"/></svg>`  // biểu tượng video
        : `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></svg>`;  // biểu tượng ảnh
    const mediaName = getMediaDisplayName(item);  // Tên hiển thị
    const frames = renderVideoFrameFindings(item.frame_findings, mediaName);  // Kết quả từng khung hình
    const itemExplanations = (Array.isArray(item.frame_findings) && item.frame_findings.length)  // Giải thích của ảnh
      ? ''  // video thì đã có ở từng khung hình
      : (item.explanation?.items || []).map(entry => `<div class="signal-desc"><strong>${escapeHtml(localizeUiText(entry.name))}</strong>${(entry.evidence || []).map(value => ` · ${escapeHtml(localizeUiText(value))}`).join('')}</div>`).join('');  // tên và bằng chứng
    const filterStats = item.client_filter_stats;  // Số liệu lọc khuôn mặt
    const filterStatsView = filterStats ? `<details class="tech-details"><summary>Thông số lọc khuôn mặt trên trình duyệt</summary><div class="signal-desc">Thời gian lọc trung bình: ${filterStats.mean_ms_per_frame != null && Number.isFinite(Number(filterStats.mean_ms_per_frame)) ? `${Number(filterStats.mean_ms_per_frame).toFixed(2)} ms/khung hình` : 'chưa đo'}. Chỉ tính thời gian lọc cục bộ trên máy bạn.</div></details>` : '';  // Khối số liệu lọc
    const heatmap = (item.artifacts || []).find(value => typeof value === 'string' && value.startsWith('data:image/'));  // Ảnh vùng chú ý
    const faceBox = Array.isArray(item.face_bbox) && item.face_bbox.length === 4  // Tọa độ khuôn mặt
      ? `<div class="signal-desc">Vùng mặt được kiểm tra (tọa độ): ${item.face_bbox.map(Number).join(', ')}</div>` : '';  // hiện bốn số tọa độ
    const scoreLabel = score === null ? getPipelineStatusLabel(item.status) : `${Array.isArray(item.model_predictions) && item.model_predictions.length > 1 ? 'trung bình các bộ phân tích ' : ''}${score.toFixed(1)}/100 · ${escapeHtml(getClassificationLabel(item.classification))}`;  // Chữ cạnh điểm
    const heatmapView = (heatmap && !(Array.isArray(item.frame_findings) && item.frame_findings.length))  // Phần hiện ảnh vùng chú ý
      ? `<div class="signal-desc">Vùng ảnh đáng chú ý — vùng màu nóng là nơi hệ thống tập trung nhất (bấm ảnh để phóng to):</div><img class="gradcam-zoomable" src="${escapeHtml(heatmap)}" data-zoom-caption="${escapeHtml(`${mediaName} · ${scoreLabel}`)}" alt="Vùng ảnh đáng chú ý" style="display:block;max-width:220px;border-radius:8px;margin:6px 0 10px" />` : '';  // có ảnh thì hiện, không thì để trống
    const modelPreds = renderModelPredictions(item.model_predictions);  // Kết quả từng mô hình
    const techBlock = (filterStatsView || faceBox || modelPreds)  // Khối chi tiết kỹ thuật
      ? `<details class="tech-details"><summary>Chi tiết vùng mặt & đánh giá thành phần</summary>${faceBox}${modelPreds}${filterStatsView ? filterStatsView.replace(/<\/?details[^>]*>|<summary>.*?<\/summary>/g, '') : ''}</details>`  // có dữ liệu thì hiện
      : '';  // không có thì để trống
    return `<div class="media-item"><div class="media-thumb">${icon}</div><div class="media-info"><div class="media-name" title="${escapeHtml(mediaName)}">${escapeHtml(mediaName)}</div><div class="media-type">${escapeHtml(item.type === 'video' ? 'VIDEO' : 'ẢNH')} · ${scoreLabel}${score === null || item.confidence == null ? '' : ` · độ tin cậy ${Number(item.confidence).toFixed(0)}%`}</div>${score === null ? '' : `<div class="confidence-meter"><div class="${meterClass}" style="width:${score}%;${meterStyle}"></div></div>`}${item.error ? `<div class="signal-desc">${escapeHtml(item.error)}</div>` : ''}${heatmapView}${frames}${itemExplanations}${techBlock}</div><div class="media-score">${score === null ? escapeHtml(getPipelineStatusLabel(item.status)) : score.toFixed(1)}</div></div>`;  // Trả về thẻ ảnh/video
  }).join('');  // ghép lại
  const hasMultiModelOutput = result.items.some(item => Array.isArray(item.model_predictions) && item.model_predictions.length > 1);  // Có dùng nhiều mô hình không
  const summary = overallScore === null  // Phần tóm tắt
    ? `<div class="empty-detail-desc">${escapeHtml(result.error || 'Lượt quét này chưa có điểm đánh giá tổng hợp.')}</div>`  // không có điểm: hiện lý do
    : `<div class="score-dist"><div class="score-dist-item"><div class="score-dist-val ">${overallScore.toFixed(1)}</div><div class="score-dist-label">${hasMultiModelOutput ? 'Điểm tổng hợp / 100' : 'Điểm cao nhất phát hiện được / 100'}</div></div><div class="score-dist-item"><div class="score-dist-val">${result.flagged_count ?? '—'}/${result.media_count}</div><div class="score-dist-label">Mục bị gắn cờ / đã kiểm tra</div></div></div>`;  // có điểm: hiện điểm chung

  container.innerHTML = `
    <div class="detail-section">
      <div class="detail-section-title">Tổng quan ảnh & video · ${escapeHtml(getPipelineStatusLabel(result.status || 'NO_DATA'))}</div>
      ${summary}
      <details class="tech-details"><summary>Thông tin trạng thái</summary><div class="signal-desc">Giải thích: ${escapeHtml(getPipelineStatusLabel(explanation.status || 'NOT_AVAILABLE'))}</div></details>
    </div>
    <div class="detail-section">
      <div class="detail-section-title">Nội dung đã kiểm tra (${result.media_count ?? result.items.length})</div>
      ${mediaItems}
    </div>
    <div class="detail-section">
      <div class="detail-section-title">Giải thích kết quả · ${escapeHtml(getPipelineStatusLabel(explanation.status || 'NOT_AVAILABLE'))}</div>
      ${explanationRows || `<div class="empty-detail-desc">${escapeHtml(localizeUiText(explanation.message) || 'Chưa có thông tin giải thích chi tiết cho kết quả này.')}</div>`}
      ${(explanation.limitations || []).length ? `<details class="tech-details"><summary>Lưu ý khi đọc kết quả</summary>${(explanation.limitations || []).map(value => `<div class="signal-desc">${escapeHtml(localizeUiText(value))}</div>`).join('')}</details>` : ''}
    </div>`;  // Kết thúc nội dung HTML
}

// PHISHING DETAIL VIEW
// ============================================================
function renderPhishingDetail(result) {  // Vẽ trang chi tiết lừa đảo
  const container = document.getElementById('phishingDetailContent');  // Lấy phần tử có id "phishingDetailContent"
  if (!result) {  // Chưa có kết quả
    let previewUrl = 'Chưa có địa chỉ trang hợp lệ';  // Địa chỉ hiện ra
    let isSupportedHttp = false;  // Trang có quét được không
    try {  // Thử chạy
      const parsed = new URL(State.currentUrl);  // Tách URL
      isSupportedHttp = /^https?:$/i.test(parsed.protocol);  // Phải là http hoặc https
      previewUrl = `${parsed.hostname}${parsed.pathname && parsed.pathname !== '/' ? parsed.pathname : ''}`;  // Tên miền và đường dẫn
    } catch {  // Nếu có lỗi
      previewUrl = 'Trang đặc biệt của trình duyệt hoặc nội bộ';  // trang đặc biệt của trình duyệt
    }
    container.innerHTML = `<div class="detail-section">
      <div class="phishing-domain-main">${escapeHtml(previewUrl)}</div>
      <div class="empty-detail-desc" style="margin-top:6px">${isSupportedHttp  // chọn lời nhắc theo loại trang
        ? 'Trang web chưa được kiểm tra. Hệ thống sẽ dùng địa chỉ URL, cấu trúc tên miền, biểu mẫu và từ khóa hiển thị từ snapshot trang để phân tích.'  // quét được
        : 'Trang hiện tại không thuộc HTTP/HTTPS nên không thể quét dấu hiệu lừa đảo.'}</div>
      <div class="phishing-advice-box" style="margin-top:10px">Lưu ý: Kết quả dựa trên URL và snapshot trang do tiện ích thu thập tại thời điểm quét, chỉ mang tính hỗ trợ đánh giá.</div>
      ${isSupportedHttp ? '<button type="button" class="empty-detail-btn" id="emptyScanPhishingBtn" style="margin-top:12px;width:100%">Kiểm tra trang web</button>' : ''}
    </div>`;  // Kết thúc nội dung HTML
    document.getElementById('emptyScanPhishingBtn')?.addEventListener('click', () => {  // Khi bấm vào "emptyScanPhishingBtn"
      UI.showMainView();  // Về màn hình chính
      runPhishingOnly();  // Quét trang lừa đảo
    });
    return;  // dừng hàm tại đây
  }

  const status = result.status || 'MODEL_NOT_CONFIGURED';  // Trạng thái
  const modelScore = status === 'COMPLETED'  // Lấy điểm nếu đã xong
    && ['MODEL_SCORE_UNCALIBRATED', 'CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(result.score_type)  // loại điểm hợp lệ
    && Number.isFinite(result.overall_score) ? result.overall_score : null;  // và là số, không thì để trống
  const heuristic = result.heuristic_analysis;  // Kết quả theo luật
  const url = result.url_analysis || {};  // Phân tích URL
  const content = result.content_analysis || {};  // Phân tích nội dung
  const behavior = result.behavior_analysis || {};  // Phân tích hành vi
  const esc = value => escapeHtml(String(value ?? ''));  // Hàm chống chèn mã HTML
  const levelLabels = {  // Tên hiển thị của mức rủi ro
    LOW: 'Ít dấu hiệu bất thường',  // mã trạng thái: chữ hiển thị
    MEDIUM: 'Có vài dấu hiệu cần chú ý',  // mã trạng thái: chữ hiển thị
    HIGH: 'Nhiều dấu hiệu đáng ngờ',  // mã trạng thái: chữ hiển thị
    CRITICAL: 'Rất nhiều dấu hiệu nguy hiểm',  // mã trạng thái: chữ hiển thị
  };
  const feedStatusLabels = {  // Tên hiển thị của danh sách lừa đảo công khai
    READY: 'Đang hoạt động', NOT_CONFIGURED: 'Chưa có dữ liệu',  // các mã trạng thái: chữ hiển thị
    STALE: 'Đã cũ, tạm ngừng đối chiếu', INVALID: 'Không hợp lệ, tạm ngừng đối chiếu',  // các mã trạng thái: chữ hiển thị
  };
  const brandMatchLabels = {  // Tên hiển thị của mức giống thương hiệu
    EXACT: 'Trùng khớp thương hiệu',  // mã trạng thái: chữ hiển thị
    LOOKALIKE: 'Gần giống thương hiệu (nghi giả mạo)',  // mã trạng thái: chữ hiển thị
    TYPOSQUATTING: 'Tên miền gần giống giả mạo',  // mã trạng thái: chữ hiển thị
    SUBDOMAIN: 'Chèn tên thương hiệu vào tên miền phụ',  // mã trạng thái: chữ hiển thị
    NONE: 'Không phát hiện',  // mã trạng thái: chữ hiển thị
  };
  const scoreColorCls = modelScore !== null ? `score-${getRiskLevel(modelScore)}` : '';  // Lớp CSS màu điểm
  const effectiveLevel = modelScore !== null  // Mức rủi ro cuối cùng
    ? getRiskLevel(modelScore)  // có điểm thì tính theo điểm
    : (heuristic?.risk_level === 'CRITICAL' || heuristic?.public_url_feed_match ? 'danger'  // không có điểm thì theo luật: nguy hiểm
      : heuristic?.risk_level === 'HIGH' ? 'warning' : 'safe');  // cảnh báo hoặc an toàn
  const headlineAdvice = heuristic?.recommendations?.[0]  // Lời khuyên chính
    ? localizeUiText(heuristic.recommendations[0])  // lấy từ bộ luật nếu có
    : effectiveLevel === 'danger'  // mức nguy hiểm
      ? 'Không nên nhập mật khẩu, mã OTP hay thông tin thanh toán trên trang này.'  // không nên nhập thông tin
      : effectiveLevel === 'warning'  // mức cảnh báo
        ? 'Hãy kiểm tra kỹ tên miền và nguồn gốc trang trước khi đăng nhập hoặc cung cấp thông tin.'  // kiểm tra kỹ tên miền
        : 'Chưa phát hiện dấu hiệu lừa đảo rõ rệt. Luôn kiểm tra đúng tên miền trước khi đăng nhập.';  // mức an toàn vẫn nhắc kiểm tra

  const heroSummary = status === 'COMPLETED' && modelScore !== null  // Phần tóm tắt đầu trang
    ? `<div class="score-dist"><div class="score-dist-item"><div class="score-dist-val ${scoreColorCls}">${modelScore.toFixed(1)}</div><div class="score-dist-label">Điểm rủi ro / 100</div></div><div class="score-dist-item"><div class="score-dist-val ${scoreColorCls}">${esc(getClassificationLabel(result.classification))}</div><div class="score-dist-label">Nhận định</div></div></div>`  // có điểm: hiện điểm
    : status === 'MOCK'  // dữ liệu thử nghiệm
      ? `<div class="empty-detail-desc">Đây là dữ liệu giả lập chỉ phục vụ kiểm thử, không phải kết quả phân tích thật.</div>`  // nói rõ không phải kết quả thật
      : status === 'MODEL_ERROR'  // mô hình lỗi
        ? `<div class="empty-detail-desc">${esc(localizeUiText(result.error) || 'Không thể nhận kết quả từ bộ phân tích.')}</div>`  // hiện nội dung lỗi
        : `<div class="empty-detail-desc">${esc(getPipelineStatusLabel(status))}: chưa có kết luận cuối cùng từ bộ đánh giá.</div>`;  // còn lại hiện trạng thái

  const urlDisplay = url.scanned_url || (url.domain ? `${url.has_https ? 'https' : 'http'}://${url.domain}/` : 'Không có địa chỉ');  // Địa chỉ hiện ra
  const mainDomain = url.registered_domain || url.domain || 'Trang web hiện tại';  // Tên miền chính
  const brandMatchKey = String(url.brand_match?.match_type || '').toUpperCase();  // Mức giống thương hiệu
  const brandMatchText = brandMatchLabels[brandMatchKey] || url.brand_match?.match_type || 'Không phát hiện';  // Tên hiển thị
  const isBrandSuspicious = Boolean(brandMatchKey && !['NONE', 'EXACT'].includes(brandMatchKey));  // Có nghi giả mạo thương hiệu không
  const feedHit = heuristic?.public_url_feed_match === true;  // Có trong danh sách lừa đảo công khai không
  const passwordCount = Number(content.password_form_count || 0);  // Số form có ô mật khẩu
  const checklistSection = `
    <div class="detail-section">
      <div class="detail-section-title">Kiểm tra nhanh trang web</div>
      <div class="phishing-checklist">
        <div class="phishing-check-item ${url.has_https ? '' : 'warn'}">
          <span class="phishing-check-label">Kết nối bảo mật</span>
          <span class="phishing-check-val">${url.has_https ? 'Có HTTPS' : 'Chưa có HTTPS'}</span>
        </div>
        <div class="phishing-check-item ${passwordCount > 0 ? 'warn' : ''}">
          <span class="phishing-check-label">Ô nhập mật khẩu</span>
          <span class="phishing-check-val">${passwordCount > 0 ? `Có (${passwordCount} biểu mẫu)` : 'Không phát hiện'}</span>
        </div>
        <div class="phishing-check-item ${feedHit ? 'danger' : ''}">
          <span class="phishing-check-label">Danh sách lừa đảo</span>
          <span class="phishing-check-val">${feedHit ? 'Trùng khớp cảnh báo!' : (heuristic ? (feedStatusLabels[heuristic.public_url_feed_status] || 'Không trùng khớp') : 'Chưa đối chiếu')}</span>
        </div>
        <div class="phishing-check-item ${isBrandSuspicious ? 'danger' : ''}">
          <span class="phishing-check-label">Giả mạo thương hiệu</span>
          <span class="phishing-check-val">${esc(brandMatchText)}</span>
        </div>
      </div>
    </div>`;  // Kết thúc nội dung HTML

  const indicatorRows = (result.rule_indicators || []).map(item => `
    <div class="signal-item">
      <div class="signal-icon ${item.severity === 'high' || item.severity === 'critical' ? 'signal-high' : 'signal-low'}">!</div>
      <div class="signal-info">
        <div class="signal-name">${esc(localizeUiText(item.title))} <span style="color:var(--text-muted)">(+${Number(item.points || 0)} điểm)</span></div>
        <div class="signal-desc">${esc(localizeUiText(item.description))}</div>
        ${(item.evidence || []).map(e => `<div class="signal-desc">Chi tiết: ${esc(localizeUiText(e))}</div>`).join('')}
        ${item.recommendation ? `<div class="signal-desc">Lời khuyên: ${esc(localizeUiText(item.recommendation))}</div>` : ''}
      </div>
    </div>`).join('');  // ghép lại
  const extraRecommendations = (heuristic?.recommendations || []).slice(1).map(item => `<li>${esc(localizeUiText(item))}</li>`).join('');  // Các lời khuyên còn lại
  const keywordLabels = { login: 'Ngôn từ đăng nhập', account_verification: 'Xác minh tài khoản', otp: 'Mã OTP / xác thực', banking_payment: 'Ngân hàng / thanh toán', urgency_threat: 'Khẩn cấp / đe dọa', prize_reward: 'Giải thưởng / quà tặng' };  // Tên hiển thị của nhóm từ khóa
  const matchedKeywords = [];  // Nhóm có từ khóa
  const unmatchedKeywords = [];  // Nhóm không có từ khóa
  for (const [key, item] of Object.entries(content.keyword_categories || {})) {  // Duyệt từng nhóm
    const matches = Array.isArray(item?.matches) ? item.matches : [];  // Các từ tìm thấy
    const label = keywordLabels[key] || key;  // Tên nhóm
    if (matches.length) matchedKeywords.push(`<div class="signal-desc"><strong>${esc(label)}:</strong> ${matches.map(esc).join(', ')}</div>`);  // Có từ thì thêm dòng
    else unmatchedKeywords.push(label);  // không thì ghi tên nhóm
  }
  const urlRows = [  // Các số đo của URL
    ['Độ dài địa chỉ', `${Number(url.url_length || 0)} ký tự`], ['Độ dài tên miền', `${Number(url.domain_length || 0)} ký tự`],  // độ dài URL và tên miền
    ['Tên miền phụ', `${Number(url.subdomain_count || 0)}${url.subdomains ? ` · ${esc(url.subdomains)}` : ''}`],  // số tên miền phụ
    ['Đường dẫn', `${Number(url.path_length || 0)} ký tự · ${Number(url.path_depth || 0)} cấp`],  // độ dài và số cấp đường dẫn
    ['Tham số kèm theo', Number(url.query_parameter_count || 0)], ['Dấu chấm / gạch nối', `${Number(url.dot_count || 0)} / ${Number(url.hyphen_count || 0)}`],  // số tham số, dấu chấm và gạch nối
    ['Tỷ lệ chữ số', `${(Number(url.digit_ratio || 0) * 100).toFixed(1)}%`], ['Tên miền dùng địa chỉ IP', url.is_ip_address ? 'Có' : 'Không'],  // tỉ lệ chữ số, có dùng IP không
    ['Kết nối bảo mật (HTTPS)', url.has_https ? 'Có' : 'Không'], ['Dịch vụ rút gọn đường dẫn', url.is_shortener ? 'Có' : 'Không'],  // HTTPS và rút gọn link
    ['Ký tự lạ giả mạo tên miền', url.has_unicode_or_punycode ? 'Có dấu hiệu' : 'Không phát hiện'],  // ký tự lạ trong tên miền
  ].map(([label, value]) => `<div class="signal-desc"><strong>${esc(label)}:</strong> ${value}</div>`).join('');  // Đổi thành các dòng HTML
  const modelExplanation = result.model_explanation || {};  // Giải thích của mô hình
  const allEvidenceItems = modelExplanation.items || [];  // Tất cả yếu tố
  const renderEvidenceItem = item => `<div class="signal-item"><div class="signal-info"><div class="xai-factor-header"><span class="signal-name">${esc(localizeUiText(item.name))}</span>${formatXaiBadge(item)}</div>${(item.evidence || []).map(evidence => `<div class="signal-desc">${esc(localizeUiText(evidence))}</div>`).join('')}</div></div>`;  // Hàm vẽ một yếu tố
  const primaryEvidence = allEvidenceItems.slice(0, 3).map(renderEvidenceItem).join('');  // Hiện 3 yếu tố đầu
  const extraEvidence = allEvidenceItems.length > 3  // Có hơn 3 yếu tố
    ? `<details class="tech-details"><summary>Xem thêm ${allEvidenceItems.length - 3} yếu tố khác</summary>${allEvidenceItems.slice(3).map(renderEvidenceItem).join('')}</details>`  // thì ẩn phần còn lại sau nút xem thêm
    : '';  // không thì để trống
  const modelXaiSection = `<div class="detail-section"><div class="detail-section-title">Lý do đánh giá · ${esc(getPipelineStatusLabel(modelExplanation.status || 'NOT_AVAILABLE'))}</div>${primaryEvidence ? `${primaryEvidence}${extraEvidence}` : `<div class="empty-detail-desc">${esc(localizeUiText(modelExplanation.message) || 'Chưa có thông tin giải thích chi tiết cho kết quả này.')}</div>`}${(modelExplanation.limitations || []).length ? `<details class="tech-details"><summary>Lưu ý khi đọc giải thích</summary>${(modelExplanation.limitations || []).map(value => `<div class="signal-desc">${esc(localizeUiText(value))}</div>`).join('')}</details>` : ''}</div>`;  // Khối lý do đánh giá
  const redirectState = behavior.redirect_count == null ? 'Chưa ghi nhận' : `${Number(behavior.redirect_count)} lần`;  // Số lần chuyển hướng
  const verificationNotice = isVerificationInterstitial(State.currentTitle)  // Trang đang ở bước xác minh
    ? '<div class="scanner-notice">Trang hiện chỉ hiển thị bước xác minh hoặc bảo vệ. Kết quả có thể không phản ánh nội dung của trang gốc.</div>'  // thì hiện lưu ý
    : '';  // không thì để trống
  const heuristicSummary = heuristic  // Kết quả theo luật
    ? `<details class="tech-details"><summary>Chi tiết kiểm tra sơ bộ (${Number.isFinite(Number(heuristic.score)) ? `${Number(heuristic.score).toFixed(0)}/100 · ` : ''}${esc(levelLabels[heuristic.risk_level] || 'Xem thêm')})</summary><div class="signal-desc">Đối chiếu danh sách trang lừa đảo: <strong>${esc(feedStatusLabels[heuristic.public_url_feed_status] || heuristic.public_url_feed_status || 'chưa xác định')}</strong>${heuristic.public_url_feed_entries ? ` (${Number(heuristic.public_url_feed_entries).toLocaleString('vi-VN')} địa chỉ)` : ''}.</div><div class="signal-desc">${esc(localizeUiText(heuristic.disclaimer) || 'Đây là đánh giá sơ bộ từ các dấu hiệu; hãy cân nhắc cùng thông tin khác.')}</div><div class="signal-desc">Ngưỡng tham khảo: vừa ${Number(heuristic.thresholds?.medium ?? 20)}, cao ${Number(heuristic.thresholds?.high ?? 40)}, rất cao ${Number(heuristic.thresholds?.critical ?? 70)} điểm.</div>${heuristic.public_url_feed_updated_at_utc ? `<div class="signal-desc">Cập nhật danh sách lúc: ${esc(heuristic.public_url_feed_updated_at_utc)}</div>` : ''}</details>`  // có thì hiện chi tiết
    : '';  // không thì để trống

  container.innerHTML = `
    <div class="detail-section">
      <div class="phishing-hero-head">
        <div style="min-width:0">
          <div class="phishing-domain-main">${esc(mainDomain)}</div>
          <div class="phishing-url-sub">${esc(urlDisplay)}</div>
        </div>
        <div class="phishing-hero-actions">
          <button type="button" class="trust-domain-btn" id="phishingTrustBtn" data-domain="${esc(mainDomain)}">Tin cậy</button>
          <button type="button" class="detail-rescan-btn" id="phishingRescanBtn" ${State.isScanning ? 'disabled' : ''}>Quét lại</button>
        </div>
      </div>
      ${heroSummary}
      ${getScoreTypeLabel(result.score_type) ? `<div class="score-type-tag">${esc(getScoreTypeLabel(result.score_type))}</div>` : ''}
      ${Array.isArray(result.model_predictions) && result.model_predictions.length ? `<details class="tech-details"><summary>Chi tiết đánh giá thành phần</summary>${renderModelPredictions(result.model_predictions)}</details>` : ''}
      <div class="phishing-advice-box ${effectiveLevel}">${esc(headlineAdvice)}</div>
    </div>
    ${verificationNotice}
    ${checklistSection}
    <div class="detail-section">
      <div class="detail-section-title">Dấu hiệu cảnh báo phát hiện được (${(result.rule_indicators || []).length})</div>
      ${indicatorRows || '<div class="empty-detail-desc">Không phát hiện dấu hiệu bất thường nào theo bộ quy tắc cơ bản.</div>'}
      ${extraRecommendations ? `<ul style="margin:8px 0 0 16px;font-size:12px;line-height:1.5">${extraRecommendations}</ul>` : ''}
    </div>
    ${modelXaiSection}
    <div class="detail-section">
      <div class="detail-section-title">Biểu mẫu & từ khóa trên trang</div>
      <div class="signal-desc">Biểu mẫu nhập liệu: ${Number(content.form_count || 0)} · có ô mật khẩu: ${passwordCount} · gửi ra ngoài: ${Number(behavior.external_form_count || 0)}</div>
      ${matchedKeywords.length ? matchedKeywords.join('') : '<div class="signal-desc">Không phát hiện nhóm từ khóa nhạy cảm nào trên nội dung hiển thị.</div>'}
      ${heuristicSummary}
      <details class="tech-details">
        <summary>Thông tin chi tiết địa chỉ & cấu trúc trang</summary>
        <div class="signal-desc">Tên miền chính: ${esc(url.registered_domain || 'Chưa rõ')} · Đuôi tên miền: ${esc(url.tld || 'Chưa rõ')}</div>
        ${urlRows}
        <div class="signal-desc">Đối chiếu thương hiệu: ${esc(brandMatchText)} ${url.brand_match?.brand ? `(${esc(url.brand_match.brand)})` : ''}</div>
        <div class="signal-desc">Tiêu đề trang: ${esc(content.title || 'Không có dữ liệu')} · độ dài văn bản: ${Number(content.text_length || 0)} ký tự</div>
        <div class="signal-desc">Liên kết ra ngoài: ${Number(content.external_link_count || 0)} · mở tab mới: ${Number(behavior.new_window_link_count || 0)} · mã xử lý: ${Number(content.script_count || 0)} · khung nhúng: ${Number(content.iframe_count || 0)}</div>
        <div class="signal-desc">Chuyển hướng: ${esc(redirectState)} · tự chuyển trang: ${Number(url.meta_refresh_count || 0)} · cửa sổ bật lên: ${behavior.popup_count == null ? 'Chưa ghi nhận' : Number(behavior.popup_count)}</div>
        ${unmatchedKeywords.length ? `<div class="signal-desc">Nhóm từ khóa bình thường: ${esc(unmatchedKeywords.join(', '))}</div>` : ''}
        <div class="signal-desc">Tên miền ngoài được liên kết: ${esc((content.external_link_domains || []).join(', ') || 'Không ghi nhận')}</div>
      </details>
    </div>
  `;  // Kết thúc nội dung HTML
  document.getElementById('phishingRescanBtn')?.addEventListener('click', () => {  // Khi bấm vào "phishingRescanBtn"
    UI.showMainView();  // Về màn hình chính
    runPhishingOnly();  // Quét lại trang
  });
  const trustBtn = document.getElementById('phishingTrustBtn');  // Lấy phần tử có id "phishingTrustBtn"
  if (trustBtn && mainDomain) {  // Có nút và có tên miền
    getAllowlist().then(list => {  // Đọc danh sách tin cậy
      const trusted = list.includes(mainDomain.toLowerCase());  // Tên miền đã được tin cậy chưa
      trustBtn.classList.toggle('trusted', trusted);  // Bật/tắt lớp CSS "trusted" theo điều kiện
      trustBtn.textContent = trusted ? '✓ Đã tin cậy' : 'Tin cậy';  // Đặt chữ hiển thị cho trustBtn
    });
    trustBtn.addEventListener('click', async () => {  // Khi bấm vào trustBtn
      const nowTrusted = await toggleAllowlistDomain(mainDomain);  // Thêm hoặc bỏ khỏi danh sách
      trustBtn.classList.toggle('trusted', nowTrusted);  // Bật/tắt lớp CSS "trusted" theo điều kiện
      trustBtn.textContent = nowTrusted ? '✓ Đã tin cậy' : 'Tin cậy';  // Đặt chữ hiển thị cho trustBtn
      showToast(nowTrusted ? `Đã thêm ${mainDomain} vào danh sách tin cậy` : `Đã bỏ ${mainDomain} khỏi danh sách tin cậy`, 'success');  // Hiện thông báo nhỏ
      if (State.currentTabId) {  // Có tab
        syncPageWarningBanner(State.currentTabId, State.currentUrl, State.results?.phishing || null, State.results?.fusion || null);  // cập nhật cảnh báo trên trang
      }
    });
  }
}

// ============================================================
// SCAN FLOW
// ============================================================
function branchResponse(fusion, branchName) {  // Lấy kết quả một nhánh từ phản hồi của máy chủ
  const normalized = fusion?.[branchName]?.result;  // Kết quả đã chuẩn hóa
  const response = normalized?.metadata?.response;  // Phản hồi đầy đủ của nhánh
  if (response) return response;  // Có thì trả về
  return {  // Không có thì trả về kết quả lỗi
    success: false, status: fusion?.[branchName]?.status || 'MODEL_ERROR',  // không thành công, kèm trạng thái
    overall_score: null, classification: null, error: fusion?.[branchName]?.error || 'Chưa nhận được phản hồi từ bộ phân tích nhánh.',  // không có điểm, kèm lời báo lỗi
    media_count: 0, flagged_count: null, items: [], signals_count: 0, signals: [],  // không có ảnh và tín hiệu
    url_analysis: {}, xai: { factors: [] }, model_version: '',  // không có phần giải thích
  };
}

function notifyScanCompleteBadge(tabId, fusion = null, phishingResult = null) {  // Báo cho service worker đổi icon
  if (!tabId || typeof chrome === 'undefined' || !chrome.runtime?.sendMessage) return;  // Không gửi được tin thì dừng
  const heuristic = phishingResult?.heuristic_analysis;  // Kết quả theo luật
  const phishingThreat = !fusion && phishingResult && (  // Nhánh lừa đảo có báo không
    String(phishingResult.classification || '').toUpperCase() === 'PHISHING'  // mô hình phân loại là lừa đảo
    || heuristic?.public_url_feed_match === true  // hoặc URL có trong danh sách công khai
    || heuristic?.risk_level === 'CRITICAL'  // hoặc điểm theo luật ở mức rất cao
    || (Array.isArray(phishingResult.model_predictions)  // hoặc có mô hình con
      && phishingResult.model_predictions.some(m => String(m?.classification || '').toUpperCase() === 'PHISHING'))  // phân loại là lừa đảo
  );
  chrome.runtime.sendMessage({  // Gửi tin
    action: 'scanComplete',  // action: đã quét xong
    tabId,  // tabId: mã tab
    fusionStatus: fusion?.status || 'NO_DATA',  // fusionStatus: trạng thái kết hợp
    multimodalDecision: fusion?.multimodal_fusion?.decision || null,  // multimodalDecision: kết luận kết hợp
    phishingDecision: phishingThreat ? 'PHISHING_SIGNAL' : null,  // phishingDecision: tín hiệu lừa đảo
  }).catch(() => { });  // lỗi thì bỏ qua
}

function scoreImageCandidate(item) {  // Chấm điểm một ảnh để biết có đáng quét không
  const width = Number(item?.width) || 0;  // Chiều rộng
  const height = Number(item?.height) || 0;  // Chiều cao
  const area = width * height;  // Diện tích
  const ratio = height > 0 ? width / height : 1;  // Tỉ lệ rộng/cao
  const alt = `${item?.alt || ''} ${item?.src || ''}`.toLowerCase();  // Mô tả và địa chỉ ảnh
  let weight = Math.min(area, 640000);  // Điểm ban đầu theo diện tích
  if (width >= 120 && height >= 120) weight += 120000;  // Ảnh đủ lớn thì cộng điểm
  if (ratio >= 0.45 && ratio <= 2.2) weight += 80000;  // Tỉ lệ bình thường thì cộng điểm
  if (ratio > 4 || ratio < 0.25) weight -= 150000;  // Ảnh quá dài hoặc quá hẹp thì trừ điểm
  if (/\b(logo|icon|favicon|sprite|badge|emoji)\b/i.test(alt)) weight -= 160000;  // Logo, biểu tượng thì trừ điểm
  if (/\.svg(\?|$)/i.test(String(item?.src || ''))) weight -= 250000;  // Ảnh SVG thì trừ điểm
  return weight;  // Trả về điểm
}

async function detectFaceInImageUrl(imageUrl, timeoutMs = 1300) {  // Kiểm tra nhanh ảnh có khuôn mặt không
  if (!imageUrl || /\.svg(\?|$)/i.test(imageUrl)) return 'no_face';  // Không có địa chỉ hoặc là SVG thì coi là không
  return new Promise(resolve => {  // Tạo lời hứa, chờ kết quả
    let settled = false;  // Đã kết thúc chưa
    const done = outcome => {  // Hàm kết thúc
      if (settled) return;  // kết thúc rồi thì dừng
      settled = true;  // đánh dấu đã kết thúc
      clearTimeout(timer);  // Hủy bộ hẹn giờ timer
      resolve(outcome);  // trả kết quả
    };
    const timer = setTimeout(() => done('unknown'), timeoutMs);  // Quá thời gian thì coi là không rõ
    const img = new Image();  // Tạo ảnh
    img.crossOrigin = 'anonymous';  // Tải không kèm thông tin đăng nhập
    img.onload = async () => {  // Khi tải xong
      try {  // Thử chạy
        const w = img.naturalWidth || img.width;  // Chiều rộng
        const h = img.naturalHeight || img.height;  // Chiều cao
        if (!w || !h) { done('unknown'); return; }  // Không có kích thước thì coi là không rõ
        const scale = Math.min(1, 320 / Math.max(w, h));  // Tỉ lệ thu nhỏ, cạnh dài tối đa 320
        const canvas = document.createElement('canvas');  // Tạo thẻ canvas
        canvas.width = Math.max(1, Math.round(w * scale));  // Chiều rộng khung vẽ
        canvas.height = Math.max(1, Math.round(h * scale));  // Chiều cao khung vẽ
        const ctx = canvas.getContext('2d');  // Lấy công cụ vẽ 2D
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);  // Vẽ ảnh
        const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);  // Lấy dữ liệu pixel
        const res = await YuNetClientFilter.hasFace(imageData);  // Chạy bộ lọc khuôn mặt
        done(res.found ? 'face' : 'no_face');  // Trả về có mặt hoặc không
      } catch {  // Nếu có lỗi
        done('unknown');  // coi là không rõ
      }
    };
    img.onerror = () => done('unknown');  // Tải lỗi thì coi là không rõ
    img.src = imageUrl;  // Bắt đầu tải ảnh
  });
}

async function selectSmartScanImages(mediaItems, maxCount = MAX_SCAN_IMAGES) {  // Chọn ảnh nên quét, ưu tiên ảnh có khuôn mặt
  const rankedByDom = selectImagesForScan(mediaItems, (mediaItems || []).length);  // Xếp ảnh theo vị trí trên trang
  const candidates = rankedByDom  // Danh sách ảnh có thể quét
    .filter(item => item.loaded !== false && !/\.svg(\?|$)/i.test(String(item.src || '')));  // bỏ ảnh chưa tải và ảnh SVG
  if (!candidates.length) return [];  // Không có ảnh thì trả về rỗng

  const pool = candidates.slice(0, 15);  // Chỉ xét 15 ảnh đầu
  const faceCandidates = [];  // Ảnh có khuôn mặt
  const unknownCandidates = [];  // Ảnh không rõ
  const noFaceCandidates = [];  // Ảnh không có khuôn mặt
  const budgetDeadline = Date.now() + 4500;  // Tối đa 4,5 giây cho việc lọc

  for (const item of pool) {  // Duyệt từng ảnh
    if (faceCandidates.length >= maxCount || Date.now() > budgetDeadline) {  // Đã đủ ảnh hoặc hết thời gian
      if (faceCandidates.length < maxCount) unknownCandidates.push(item);  // chưa đủ thì đưa vào nhóm không rõ
      continue;  // bỏ qua, sang mục tiếp theo
    }
    const status = await detectFaceInImageUrl(item.src);  // Kiểm tra khuôn mặt
    if (status === 'face') faceCandidates.push(item);  // Có khuôn mặt
    else if (status === 'unknown') unknownCandidates.push(item);  // Không rõ
    else noFaceCandidates.push(item);  // Không có khuôn mặt
  }

  const chosen = [...faceCandidates, ...unknownCandidates];  // Ưu tiên ảnh có mặt, rồi tới ảnh không rõ
  if (!chosen.length) chosen.push(...noFaceCandidates.slice(0, Math.min(3, noFaceCandidates.length)));  // Không có ảnh nào thì lấy tối đa 3 ảnh không có mặt
  return chosen.slice(0, maxCount).map(item => ({ ...item }));  // Trả về số ảnh theo giới hạn
}

async function syncPageWarningBanner(tabId, pageUrl, phishingResult = null, fusionResult = null) {  // Hiện hoặc ẩn dải cảnh báo trên trang
  if (!tabId || typeof chrome === 'undefined' || !chrome.tabs?.sendMessage) return;  // Không gửi được tin thì dừng
  const threshold = Number(State.settings.riskThreshold) || CONFIG.RISK_THRESHOLD;  // Ngưỡng cảnh báo
  let domain = '';  // Tên miền
  try { domain = new URL(pageUrl).hostname; } catch { domain = ''; }  // Lấy từ địa chỉ trang

  if (domain) {  // Có tên miền
    const allowlist = await getAllowlist();  // đọc danh sách tin cậy
    if (allowlist.includes(domain.toLowerCase())) {  // Trang được tin cậy
      chrome.tabs.sendMessage(tabId, { action: 'hideWarningBanner' }).catch(() => { });  // thì ẩn cảnh báo
      return;  // dừng hàm tại đây
    }
  }

  const relationGraphPolicy = getRelationGraphDecision(fusionResult);  // Cách hiển thị theo đồ thị DOM
  const relationGraphIntervention = Boolean(relationGraphPolicy?.shouldWarnPage);  // Đồ thị có yêu cầu cảnh báo không

  const phCalibratedDanger = hasCalibratedPhishingDanger(phishingResult, threshold);  // Mô hình có báo nguy hiểm không

  const heuristic = phishingResult?.heuristic_analysis;  // Kết quả theo luật
  const feedHit = heuristic?.public_url_feed_match === true;  // URL có trong danh sách công khai không
  const heuristicCritical = heuristic && (heuristic.risk_level === 'CRITICAL'  // Điểm theo luật ở mức rất cao
    || (Number.isFinite(Number(heuristic.score)) && Number(heuristic.score) >= threshold));  // hoặc vượt ngưỡng

  if (relationGraphIntervention || phCalibratedDanger || feedHit || heuristicCritical) {  // Có một trong các dấu hiệu trên
    const scoreText = relationGraphIntervention  // Chữ hiện điểm
      ? `${relationGraphPolicy.badge} (đồ thị DOM)`  // theo đồ thị
      : phCalibratedDanger  // theo mô hình
        ? `${Number(phishingResult.overall_score).toFixed(0)}/100`  // điểm trên 100
        : `${Number(heuristic.score).toFixed(0)}/100 (sơ bộ)`;  // theo luật
    const level = (feedHit || phCalibratedDanger || heuristicCritical || relationGraphPolicy?.bannerLevel === 'danger')  // Chọn mức
      ? 'danger' : 'warning';  // đỏ hoặc vàng
    const title = relationGraphIntervention  // Chọn tiêu đề
      ? 'Cảnh báo theo đồ thị bằng chứng DOM'  // theo đồ thị
      : 'Cảnh báo rủi ro trang web';  // cảnh báo chung
    const summary = feedHit  // Chọn nội dung
      ? 'Địa chỉ trang khớp với danh sách trang lừa đảo công khai. Không nên nhập mật khẩu, mã OTP hay thông tin thanh toán.'  // URL có trong danh sách công khai
      : relationGraphIntervention  // theo đồ thị
        ? relationGraphPolicy.summary  // câu tóm tắt của đồ thị
        : 'Phát hiện nhiều dấu hiệu rủi ro cao trên trang này. Hãy kiểm tra kỹ tên miền trước khi đăng nhập hoặc giao dịch.';  // có nhiều dấu hiệu rủi ro
    chrome.tabs.sendMessage(tabId, {  // Gửi tin tới trang
      action: 'showWarningBanner',  // action: hiện cảnh báo
      payload: { level, title, domain, scoreText, summary },  // payload: nội dung cảnh báo
    }).catch(() => { });  // lỗi thì bỏ qua
  } else {  // Ngược lại
    chrome.tabs.sendMessage(tabId, { action: 'hideWarningBanner' }).catch(() => { });  // Ẩn cảnh báo
  }
}

function loadAndRenderMediaScanner() {  // Tìm ảnh/video rồi vẽ màn hình chọn
  State.mediaNotice = '';  // Xóa thông báo cũ
  discoverMedia().then(async items => {  // Tìm ảnh/video trên trang
    State.mediaItems = items;  // Lưu danh sách
    const cacheKey = State.currentTabId ? `media_scan_v2_${State.currentTabId}` : null;  // Tên khóa lưu kết quả
    const cached = cacheKey ? await safeStorageGet(cacheKey) : {};  // Đọc kết quả cũ
    const scan = cacheKey ? cached[cacheKey] : null;  // Lấy nội dung
    const cachedResults = scan?.url === State.currentUrl ? Object.entries(scan.results || {}) : [];  // Cùng trang thì dùng lại kết quả
    State.mediaResults = new Map(cachedResults.filter(([id, result]) => items.some(item => item.id === id && item.src === result.src)));  // Chỉ giữ kết quả của ảnh còn trên trang
    State.imageRegions = new Map(Object.entries(scan?.url === State.currentUrl ? scan.imageRegions || {} : {})  // Khôi phục vùng ảnh
      .filter(([id, region]) => items.some(item => item.id === id) && isNormalizedImageRegion(region)));  // chỉ giữ vùng hợp lệ
    State.selectedImages.clear();  // Bỏ chọn mọi ảnh
    State.selectedVideo = null;  // Bỏ chọn video
    State.mediaMode = 'image';  // Chuyển sang chế độ ảnh
    State.mediaFilter = '';  // Xóa chữ lọc
    renderMediaScanner();  // Vẽ lại màn hình quét
  }).catch(error => {  // Nếu có lỗi
    State.mediaItems = [];  // Không có ảnh/video nào
    renderMediaScanner(`Không thể lấy danh sách media: ${error.message}`);  // Vẽ màn hình kèm lỗi
  });
}

function setDeepfakeDetailTab(tabName) {  // Đổi thẻ trong trang chi tiết deepfake
  State.deepfakeDetailTab = tabName === 'report' ? 'report' : 'scanner';  // Lưu thẻ đang mở: báo cáo hoặc màn hình quét
  const subtabs = document.getElementById('deepfakeSubtabs');  // Lấy phần tử có id "deepfakeSubtabs"
  if (subtabs) {  // Nếu có subtabs
    subtabs.style.display = State.scannerTabMode ? 'none' : 'flex';  // Ở tab quét riêng thì ẩn các thẻ
    subtabs.querySelectorAll('[data-df-tab]').forEach(btn => {  // Duyệt từng thẻ
      btn.classList.toggle('active', btn.dataset.dfTab === State.deepfakeDetailTab);  // tô đậm thẻ đang mở
    });
  }
  if (State.deepfakeDetailTab === 'report') {  // Thẻ báo cáo
    renderDeepfakeDetail(State.results?.deepfake || null);  // Vẽ trang chi tiết deepfake
  } else {  // Thẻ màn hình quét
    loadAndRenderMediaScanner();  // tìm ảnh/video và vẽ màn hình chọn
  }
}

function openDeepfakeDetail({ preferReport = false } = {}) {  // Mở trang chi tiết deepfake
  if (!State.settings.enableDeepfake) {  // Tính năng đang tắt
    const subtabs = document.getElementById('deepfakeSubtabs');  // Lấy phần tử có id "deepfakeSubtabs"
    if (subtabs) subtabs.style.display = 'none';  // Có subtabs thì ẩn đi
    document.getElementById('deepfakeDetailContent').innerHTML = `<div class="empty-detail"><div class="empty-detail-title">Tính năng đang tắt</div><div class="empty-detail-desc">Bạn đã tắt mục “Kiểm tra ảnh & video” trong Cài đặt.</div><button class="empty-detail-btn" id="openSettingsFromDf">Mở Cài đặt</button></div>`;  // Hiện thông báo kèm nút mở cài đặt
    document.getElementById('openSettingsFromDf')?.addEventListener('click', () => UI.showView('settingsView'));  // Khi bấm vào "openSettingsFromDf"
    UI.showView('deepfakeDetailView');  // Mở màn hình "deepfakeDetailView"
    return;  // dừng hàm tại đây
  }
  const hasReport = Boolean(State.results?.deepfake && Array.isArray(State.results.deepfake.items) && State.results.deepfake.items.length > 0);  // Đã có báo cáo hay chưa
  setDeepfakeDetailTab(preferReport && hasReport ? 'report' : 'scanner');  // Chọn thẻ sẽ mở
  UI.showView('deepfakeDetailView');  // Mở màn hình "deepfakeDetailView"
}

function applyStoredScanResult(result) {  // Hiện lại kết quả đã lưu
  if (!result) return;  // Không có result thì dừng
  if (Array.isArray(result.media_meta) && !State.mediaItems.length) {  // Có thông tin ảnh mà danh sách đang trống
    State.mediaItems = result.media_meta;  // thì dùng lại
  }
  State.results = result;  // Lưu kết quả
  State.isScanning = false;  // Đánh dấu đã quét xong
  setScanProgressVisible(false);  // Ẩn thanh tiến độ
  if (result.fusion) {  // Có kết quả kết hợp
    UI.renderOverallResult(result.deepfake, result.phishing, result.fusion);  // Hiện kết quả chung
    UI.renderDeepfakeModule(result.deepfake);  // Hiện thẻ deepfake
    UI.renderPhishingModule(result.phishing);  // Hiện thẻ lừa đảo
    UI.renderXAI(result.deepfake, result.phishing, result.fusion);  // Hiện phần giải thích
    renderDeepfakeDetail(result.deepfake);  // Vẽ trang chi tiết deepfake
    renderPhishingDetail(result.phishing);  // Vẽ trang chi tiết lừa đảo
  } else if (result.phishing) {  // Chỉ có kết quả lừa đảo
    if (result.deepfake) {  // có thêm kết quả deepfake cũ
      UI.renderDeepfakeModule(result.deepfake);  // Hiện thẻ deepfake
      renderDeepfakeDetail(result.deepfake);  // Vẽ trang chi tiết deepfake
    }
    UI.renderPhishingModule(result.phishing);  // Hiện thẻ lừa đảo
    UI.renderSingleBranchResult('phishing', result.phishing);  // Hiện kết quả riêng nhánh phishing
    UI.renderXAI(result.deepfake, result.phishing, {});  // Hiện phần giải thích
    renderPhishingDetail(result.phishing);  // Vẽ trang chi tiết lừa đảo
  } else if (result.deepfake) {  // Chỉ có kết quả deepfake
    UI.renderDeepfakeModule(result.deepfake);  // Hiện thẻ deepfake
    UI.renderSingleBranchResult('deepfake', result.deepfake);  // Hiện kết quả riêng nhánh deepfake
    UI.renderXAI(result.deepfake, null, {});  // Hiện phần giải thích
    renderDeepfakeDetail(result.deepfake);  // Vẽ trang chi tiết deepfake
  }
  if (result.ts) updateLastScanTime(result.ts);  // Hiện giờ quét
  const scanBtn = document.getElementById('scanBtn');  // Lấy phần tử có id "scanBtn"
  if (scanBtn) {  // Nếu có scanBtn
    scanBtn.disabled = false;  // Mở khóa scanBtn
    scanBtn.classList.remove('scanning');  // Bỏ lớp CSS "scanning"
    const span = scanBtn.querySelector('span');  // Phần chữ trên nút
    if (span) span.textContent = 'Phân tích lại';  // Đổi chữ trên nút
  }
}

let pendingBackgroundScan = null;  // Thông tin lần quét nền đang chờ

function isLocalApiEndpoint(apiEndpoint) {  // Máy chủ có nằm trên máy mình không
  try {  // Thử chạy
    const parsed = new URL(apiEndpoint);  // Tách địa chỉ
    return ['localhost', '127.0.0.1', '[::1]'].includes(parsed.hostname);  // Thuộc các địa chỉ máy mình
  } catch {  // Nếu có lỗi
    return false;  // trả về sai
  }
}

async function persistPendingScanState(tabId, pageUrl, mode, stageText) {  // Lưu trạng thái đang quét
  if (!tabId || !/^https?:\/\//i.test(pageUrl || '')) return;  // Không có tab hoặc không phải trang web thì dừng
  try {  // Thử chạy
    const safePage = buildSafePagePayload(pageUrl);  // Bỏ thông tin riêng tư của trang
    await safeStorageSet({  // Lưu
      [`scan_state_${tabId}`]: {  // theo mã tab
        status: 'scanning',  // status: đang quét
        mode,  // mode: chế độ quét
        url: safePage.url,  // url: địa chỉ trang
        url_metrics: safePage.dom.page_url_metrics,  // url_metrics: số đo của URL
        stageText,  // stageText: chữ hiện cho người dùng
        startedAt: Date.now(),  // startedAt: thời điểm bắt đầu
      },
    });
  } catch { /* Ignore invalid URLs */ }  // Địa chỉ sai thì bỏ qua
}

function applyBackgroundScanState(scanState) {  // Cập nhật giao diện theo trạng thái quét nền
  if (!scanState) return;  // Không có trạng thái thì dừng
  const btn = document.getElementById('scanBtn');  // Lấy phần tử có id "scanBtn"
  if (scanState.status === 'scanning') {  // Đang quét
    State.isScanning = true;  // Đánh dấu đang quét
    if (scanState.mode === 'phishing' || scanState.mode === 'full') {  // Biết chế độ quét
      State.scanMode = scanState.mode;  // thì lưu lại
      for (const button of document.querySelectorAll('.scan-mode')) {  // duyệt các nút chế độ
        const selected = button.dataset.mode === scanState.mode && !button.disabled;  // nút này có đang được chọn không
        button.classList.toggle('selected', selected);  // Bật/tắt lớp CSS "selected" theo điều kiện
        button.setAttribute('aria-pressed', String(selected));  // báo trạng thái cho trình đọc màn hình
      }
    }
    if (btn) {  // Nếu có btn
      btn.disabled = true;  // Khóa btn, không cho bấm
      btn.classList.add('scanning');  // Thêm lớp CSS "scanning"
      const span = btn.querySelector('span');  // Phần chữ trên nút
      if (span) span.textContent = scanState.mode === 'phishing' ? 'Đang phân tích website…' : 'Đang kiểm tra trang…';  // Đổi chữ trên nút
    }
    UI.setAnalyzing();  // Đổi giao diện sang đang quét
    const statusText = document.getElementById('riskStatusText');  // Lấy phần tử có id "riskStatusText"
    if (statusText && scanState.stageText) statusText.textContent = scanState.stageText;  // Hiện bước đang làm
    return;  // dừng hàm tại đây
  }
  if (scanState.status === 'error') {  // Quét bị lỗi
    State.isScanning = false;  // Đánh dấu đã quét xong
    setScanProgressVisible(false);  // Ẩn thanh tiến độ
    if (btn) {  // Nếu có btn
      btn.disabled = false;  // Mở khóa btn
      btn.classList.remove('scanning');  // Bỏ lớp CSS "scanning"
      const span = btn.querySelector('span');  // Phần chữ trên nút
      if (span) span.textContent = getScanButtonLabel(State.scanMode);  // Trả lại chữ trên nút
    }
    const failed = { status: 'MODEL_ERROR', overall_score: null, error: scanState.error || 'Quét trang thất bại.', items: [], signals: [], xai: { factors: [] } };  // Tạo kết quả lỗi
    if (scanState.mode === 'phishing') {  // Chế độ quét lừa đảo
      UI.renderPhishingModule(failed);  // Hiện thẻ lừa đảo
      UI.renderSingleBranchResult('phishing', failed);  // Hiện kết quả riêng nhánh phishing
    } else {  // Ngược lại
      UI.renderOverallResult(failed, failed, { status: 'MODEL_ERROR', recommendation: scanState.error });  // Hiện kết quả chung
      UI.renderDeepfakeModule(failed);  // Hiện thẻ deepfake
      UI.renderPhishingModule(failed);  // Hiện thẻ lừa đảo
    }
  }
}

async function runScan() {  // Quét cả trang và ảnh
  if (State.isScanning) return;  // Đang quét thì dừng
  if (!State.settings.enableDeepfake && !State.settings.enablePhishing) {  // Cả hai nhánh đều tắt
    document.getElementById('riskStatusText').textContent = 'Cả hai tính năng kiểm tra đang bị tắt trong Cài đặt.';  // Đặt chữ cho phần "riskStatusText"
    return;  // dừng hàm tại đây
  }
  if (!State.settings.enableDeepfake && State.settings.enablePhishing) {  // Chỉ bật nhánh lừa đảo
    await runPhishingOnly();  // thì chỉ quét trang
    return;  // dừng hàm tại đây
  }
  if (State.settings.enableDeepfake && !State.settings.enablePhishing) {  // Chỉ bật nhánh deepfake
    openDeepfakeDetail({ preferReport: false });  // thì mở màn hình chọn ảnh/video
    return;  // dừng hàm tại đây
  }
  State.isScanning = true;  // Đánh dấu đang quét
  State.mainScanCancelled = false;  // Đánh dấu chưa dừng
  State.mainScanAbortController = new AbortController();  // Tạo công cụ để dừng quét
  const btn = document.getElementById('scanBtn');  // Lấy phần tử có id "scanBtn"
  const cancelBtn = document.getElementById('cancelMainScanBtn');  // Lấy phần tử có id "cancelMainScanBtn"
  if (cancelBtn) cancelBtn.hidden = false;  // Có cancelBtn thì hiện ra
  btn.disabled = true;  // Khóa btn, không cho bấm
  btn.classList.add('scanning');  // Thêm lớp CSS "scanning"
  btn.querySelector('span').textContent = 'Đang kiểm tra…';  // Đổi chữ trên btn
  UI.setAnalyzing();  // Đổi giao diện sang đang quét
  document.getElementById('riskStatusText').textContent = 'Đang chuẩn bị dữ liệu trang…';  // Đặt chữ cho phần "riskStatusText"
  let activeTabId = null;  // Mã tab đang quét
  try {  // Thử chạy
    const tab = await safeGetActiveTab();  // Lấy tab đang mở
    State.currentUrl = tab.url || '';  // Lưu địa chỉ trang
    State.currentTabId = tab.id || null;  // Lưu mã tab
    activeTabId = tab.id || null;  // Nhớ mã tab
    UI.setPageInfo(tab);  // Hiện thông tin trang
    if (!/^https?:\/\//i.test(State.currentUrl)) throw new Error('Trang này không cung cấp địa chỉ HTTP hoặc HTTPS để quét.');  // Không phải trang web thì báo lỗi
    const endpoint = `${State.settings.apiEndpoint}${CONFIG.ENDPOINTS.fusion}`;  // Địa chỉ API kết hợp
    pendingBackgroundScan = {  // Lưu thông tin lần quét
      tabId: tab.id,  // tabId: mã tab
      pageUrl: State.currentUrl,  // pageUrl: địa chỉ trang
      mode: 'full',  // mode: quét đầy đủ
      endpoint,  // endpoint: địa chỉ API
      detector: State.settings.deepfakeDetector || undefined,  // detector: mô hình deepfake
      threshold: State.settings.riskThreshold,  // threshold: ngưỡng cảnh báo
      remoteConfirmed: isLocalApiEndpoint(State.settings.apiEndpoint),  // remoteConfirmed: máy chủ trên máy mình thì coi như đã đồng ý
      pageData: null,  // pageData: dữ liệu trang, chưa có
      images: null,  // images: ảnh, chưa có
      mediaMeta: null,  // mediaMeta: thông tin ảnh, chưa có
      dispatched: false,  // dispatched: chưa gửi đi
    };
    await persistPendingScanState(tab.id, State.currentUrl, 'full', 'Đang chuẩn bị dữ liệu và sàng lọc ảnh…');  // Lưu trạng thái đang quét
    const [media, pageData] = await Promise.all([discoverMedia(), collectPageScanInput(tab)]);  // Lấy ảnh và dữ liệu trang cùng lúc
    State.mediaItems = media;  // Lưu danh sách ảnh/video
    if (pendingBackgroundScan) pendingBackgroundScan.pageData = pageData;  // Lưu dữ liệu trang
    document.getElementById('riskStatusText').textContent = 'Đang sàng lọc ảnh phù hợp trên trang…';  // Đặt chữ cho phần "riskStatusText"
    const images = (await selectSmartScanImages(media, MAX_FULL_SCAN_IMAGES)).map(selected => {  // Chọn tối đa 5 ảnh phù hợp
      const source = media.find(item => item.id === selected.id) || selected || {};  // Tìm thông tin đầy đủ của ảnh
      return {  // Dữ liệu ảnh gửi đi
        id: selected.id,  // id: mã ảnh
        src: selected.src,  // src: địa chỉ
        type: selected.type,  // type: loại
        width: selected.width,  // width: chiều rộng
        height: selected.height,  // height: chiều cao
        context_text: source.context_text || source.alt || '',  // context_text: chữ đi kèm
        context_source: source.context_source || 'NONE',  // context_source: chữ lấy từ đâu
        action_text: source.action_text || '',  // action_text: chữ trên nút
        dom_relation: source.dom_relation || 'NONE',  // dom_relation: mức liên hệ với nút
        dom_container_type: source.dom_container_type || 'none',  // dom_container_type: loại khối chứa ảnh
        direct_action_link: Boolean(source.direct_action_link),  // direct_action_link: ảnh nằm trong nút
        same_action_container: Boolean(source.same_action_container),  // same_action_container: ảnh có liên hệ với nút
      };
    });
    document.getElementById('riskStatusText').textContent = 'Đang gửi dữ liệu tới dịch vụ phân tích…';  // Đặt chữ cho phần "riskStatusText"
    const safePage = buildSafePagePayload(State.currentUrl, pageData.dom || {}, pageData.html_snapshot || '');  // Bỏ thông tin riêng tư của trang
    if (!confirmRemotePageSubmission(true)) throw new Error('Đã hủy gửi dữ liệu trang tới API từ xa.');  // Người dùng không đồng ý thì dừng
    const mediaMeta = media.slice(0, 30).map(({ id, alt, title, type, src, thumbnail }) => ({  // Thông tin ảnh để lưu, tối đa 30
      id, alt, title, type,  // mã, mô tả, tiêu đề và loại
      src: String(src || '').startsWith('data:') ? '' : src,  // ảnh nhúng thì không lưu địa chỉ vì quá dài
      thumbnail: String(thumbnail || '').startsWith('data:') ? '' : thumbnail,  // ảnh nhỏ nhúng cũng không lưu
    }));
    if (pendingBackgroundScan) {  // Còn thông tin lần quét
      pendingBackgroundScan.remoteConfirmed = true;  // người dùng đã đồng ý
      pendingBackgroundScan.images = images;  // lưu ảnh
      pendingBackgroundScan.mediaMeta = mediaMeta;  // lưu thông tin ảnh
    }
    if (typeof chrome !== 'undefined' && chrome.runtime?.sendMessage && tab.id) {  // Có service worker
      if (pendingBackgroundScan) pendingBackgroundScan.dispatched = true;  // đánh dấu đã gửi
      const bgRes = await new Promise((resolve) => {  // Chờ service worker trả lời
        chrome.runtime.sendMessage({  // Gửi yêu cầu quét nền
          action: 'runBackgroundScan',  // action: quét nền
          tabId: tab.id,  // tabId: mã tab
          mode: 'full',  // mode: quét đầy đủ
          endpoint,  // endpoint: địa chỉ API
          payload: {  // payload: dữ liệu gửi máy chủ
            url: safePage.url,  // url: tên miền trang
            model_url: safePage.model_url,  // model_url: URL đã che thông tin
            media: images,  // media: danh sách ảnh
            detector_model: State.settings.deepfakeDetector || undefined,  // detector_model: mô hình deepfake
            content: pageData.content || '',  // content: chữ trên trang
            html_snapshot: safePage.html_snapshot,  // html_snapshot: HTML đã làm sạch
            dom: safePage.dom,  // dom: đặc điểm trang
          },
          storedUrl: safePage.url,  // storedUrl: địa chỉ để lưu
          urlMetrics: safePage.dom.page_url_metrics,  // urlMetrics: số đo của URL
          mediaMeta,  // mediaMeta: thông tin ảnh
          threshold: State.settings.riskThreshold,  // threshold: ngưỡng cảnh báo
        }, (response) => {  // khi có trả lời
          if (chrome.runtime.lastError) {  // gửi tin bị lỗi
            resolve({ ok: false, error: chrome.runtime.lastError.message });  // trả về lỗi
          } else {  // Ngược lại
            resolve(response);  // trả về phản hồi
          }
        });
      });
      if (!bgRes?.ok) throw new Error(bgRes?.error || 'Quét trang thất bại.');  // Quét thất bại thì báo lỗi
      if (State.mainScanCancelled) return;  // Người dùng đã dừng thì thôi
      if (!bgRes.result?.ts || bgRes.result.ts !== State.results?.ts) {  // Kết quả này chưa hiện
        applyStoredScanResult(bgRes.result);  // thì hiện kết quả
        showToast('Đã hoàn tất kiểm tra trang', 'success');  // Hiện thông báo nhỏ
      }
      return;  // dừng hàm tại đây
    }

    const fusion = await ApiService.analyzeFusion(State.currentUrl, images, pageData, State.mainScanAbortController?.signal);  // Không có service worker thì gọi thẳng máy chủ
    if (State.mainScanCancelled) return;  // Người dùng đã dừng thì thôi
    const deepfakeResult = branchResponse(fusion, 'deepfake');  // Kết quả deepfake
    const phishingResult = branchResponse(fusion, 'phishing');  // Kết quả lừa đảo
    State.results = { deepfake: deepfakeResult, phishing: phishingResult, fusion };  // Lưu kết quả
    UI.renderOverallResult(deepfakeResult, phishingResult, fusion);  // Hiện kết quả chung
    UI.renderDeepfakeModule(deepfakeResult);  // Hiện thẻ deepfake
    UI.renderPhishingModule(phishingResult);  // Hiện thẻ lừa đảo
    UI.renderXAI(deepfakeResult, phishingResult, fusion);  // Hiện phần giải thích
    renderDeepfakeDetail(deepfakeResult);  // Vẽ trang chi tiết deepfake
    renderPhishingDetail(phishingResult);  // Vẽ trang chi tiết lừa đảo
    const storedState = JSON.parse(JSON.stringify(State.results));  // Chép kết quả ra bản mới để lưu
    storedState.phishing = redactPhishingResultForStorage(storedState.phishing);  // Bỏ thông tin riêng tư
    const storedBranchResponse = storedState.fusion?.phishing?.result?.metadata?.response;  // Kết quả lừa đảo nằm trong kết quả kết hợp
    if (storedBranchResponse) {  // Có
      storedState.fusion.phishing.result.metadata.response = redactPhishingResultForStorage(storedBranchResponse);  // thì cũng bỏ thông tin riêng tư
    }
    const storedPage = safePage;  // Địa chỉ trang để lưu
    await safeStorageSet({  // Lưu
      [`result_v2_${tab.id}`]: {  // theo mã tab
        ...storedState, media_meta: mediaMeta, url: storedPage.url,  // kết quả, thông tin ảnh và địa chỉ
        url_metrics: storedPage.dom.page_url_metrics, ts: Date.now()  // số đo URL và thời điểm
      },
    });
    notifyScanCompleteBadge(tab.id, fusion, phishingResult);  // Báo đổi icon tiện ích
    syncPageWarningBanner(tab.id, State.currentUrl, phishingResult, fusion);  // Cập nhật cảnh báo trên trang
    showToast('Đã hoàn tất kiểm tra trang', 'success');  // Hiện thông báo nhỏ
  } catch (error) {  // Nếu có lỗi
    if (State.mainScanCancelled || error?.name === 'AbortError') {  // Do người dùng dừng
      const cancelled = { status: 'CANCELLED', overall_score: null, error: 'Đã dừng kiểm tra theo yêu cầu.', items: [], signals: [], xai: { factors: [] } };  // tạo kết quả "đã dừng"
      UI.renderOverallResult(cancelled, cancelled, { status: 'CANCELLED', recommendation: 'Đã dừng kiểm tra.' });  // Hiện kết quả chung
      UI.renderDeepfakeModule(cancelled);  // Hiện thẻ deepfake
      UI.renderPhishingModule(cancelled);  // Hiện thẻ lừa đảo
      showToast('Đã dừng kiểm tra', 'info');  // Hiện thông báo nhỏ
      return;  // dừng hàm tại đây
    }
    console.error('[AI Web] Full scan failed:', error);  // Ghi lỗi ra console
    if (activeTabId && typeof chrome !== 'undefined' && chrome.storage?.local) {  // Có tab và lưu trữ được
      chrome.storage.local.remove(`scan_state_${activeTabId}`).catch(() => {});  // xóa trạng thái đang quét
    }
    setScanProgressVisible(false);  // Ẩn thanh tiến độ
    const failureStatus = error.status === 422 ? 'NO_DATA' : 'MODEL_ERROR';  // Lỗi 422 là thiếu dữ liệu, còn lại là lỗi mô hình
    const failedBranch = { status: failureStatus, overall_score: null, error: error.message, items: [], signals: [], xai: { factors: [] } };  // Tạo kết quả lỗi
    State.results = { deepfake: failedBranch, phishing: failedBranch, fusion: { status: failureStatus, recommendation: error.message } };  // Lưu kết quả lỗi
    UI.renderOverallResult(failedBranch, failedBranch, State.results.fusion);  // Hiện kết quả chung
    UI.renderDeepfakeModule(failedBranch);  // Hiện thẻ deepfake
    UI.renderPhishingModule(failedBranch);  // Hiện thẻ lừa đảo
    notifyScanCompleteBadge(activeTabId, null);  // Báo đổi icon tiện ích
    showToast(error.message || 'Quét trang thất bại', 'error');  // Hiện thông báo nhỏ
  } finally {  // Dù thành công hay lỗi vẫn chạy
    pendingBackgroundScan = null;  // Không còn lần quét nào đang chờ
    State.mainScanAbortController = null;  // Xóa công cụ dừng quét
    if (cancelBtn) cancelBtn.hidden = true;  // Có cancelBtn thì ẩn đi
    setScanProgressVisible(false);  // Ẩn thanh tiến độ
    State.isScanning = false;  // Đánh dấu đã quét xong
    btn.disabled = false;  // Mở khóa btn
    btn.classList.remove('scanning');  // Bỏ lớp CSS "scanning"
    btn.querySelector('span').textContent = State.results ? 'Phân tích lại' : getScanButtonLabel(State.scanMode);  // Đổi chữ trên btn
  }
}

async function runPhishingOnly() {  // Chỉ quét trang lừa đảo
  if (State.isScanning) return;  // Đang quét thì dừng
  if (!State.settings.enablePhishing) {  // Nhánh lừa đảo đang tắt
    document.getElementById('riskStatusText').textContent = 'Tính năng kiểm tra trang web đang bị tắt trong Cài đặt.';  // Đặt chữ cho phần "riskStatusText"
    return;  // dừng hàm tại đây
  }
  State.isScanning = true;  // Đánh dấu đang quét
  State.mainScanCancelled = false;  // Đánh dấu chưa dừng
  State.mainScanAbortController = new AbortController();  // Tạo công cụ để dừng quét
  const button = document.getElementById('scanBtn');  // Lấy phần tử có id "scanBtn"
  const cancelBtn = document.getElementById('cancelMainScanBtn');  // Lấy phần tử có id "cancelMainScanBtn"
  if (cancelBtn) cancelBtn.hidden = false;  // Có cancelBtn thì hiện ra
  if (button) button.disabled = true;  // Có button thì khóa hoặc mở
  if (button) { button.classList.add('scanning'); button.querySelector('span').textContent = 'Đang kiểm tra…'; }  // Đổi nút sang trạng thái đang quét
  document.getElementById('riskBadge').textContent = 'Đang kiểm tra';  // Đặt chữ cho phần "riskBadge"
  document.getElementById('riskStatusDot').className = 'status-dot analyzing';  // Đổi lớp CSS của "riskStatusDot"
  document.getElementById('riskStatusText').textContent = 'Đang chuẩn bị dữ liệu trang…';  // Đặt chữ cho phần "riskStatusText"
  setScanProgressVisible(true);  // Hiện thanh tiến độ
  document.getElementById('phishingStatus').innerHTML = '<div class="status-dot analyzing"></div>';  // Đặt nội dung cho phần "phishingStatus"
  document.getElementById('phishingBody').innerHTML = '<div class="module-skeleton"><div class="skeleton-line"></div><div class="skeleton-line short"></div></div>';  // Đặt nội dung cho phần "phishingBody"
  let activeTabId = null;  // Mã tab đang quét
  try {  // Thử chạy
    const tab = await safeGetActiveTab();  // Lấy tab đang mở
    State.currentUrl = tab.url || '';  // Lưu địa chỉ trang
    State.currentTabId = tab.id || null;  // Lưu mã tab
    activeTabId = tab.id || null;  // Nhớ mã tab
    UI.setPageInfo(tab);  // Hiện thông tin trang
    if (!/^https?:\/\//i.test(State.currentUrl)) throw new Error('Trang này không cung cấp địa chỉ HTTP hoặc HTTPS để quét.');  // Không phải trang web thì báo lỗi
    const endpoint = `${State.settings.apiEndpoint}${CONFIG.ENDPOINTS.phishing}`;  // Địa chỉ API lừa đảo
    pendingBackgroundScan = {  // Lưu thông tin lần quét
      tabId: tab.id,  // tabId: mã tab
      pageUrl: State.currentUrl,  // pageUrl: địa chỉ trang
      mode: 'phishing',  // mode: chỉ quét trang
      endpoint,  // endpoint: địa chỉ API
      threshold: State.settings.riskThreshold,  // threshold: ngưỡng cảnh báo
      remoteConfirmed: isLocalApiEndpoint(State.settings.apiEndpoint),  // remoteConfirmed: máy chủ trên máy mình thì coi như đã đồng ý
      pageData: null,  // pageData: dữ liệu trang, chưa có
      images: null,  // images: không dùng
      mediaMeta: [],  // mediaMeta: không có ảnh
      dispatched: false,  // dispatched: chưa gửi đi
    };
    await persistPendingScanState(tab.id, State.currentUrl, 'phishing', 'Đang phân tích địa chỉ & nội dung trang…');  // Lưu trạng thái đang quét
    const pageData = await collectPageScanInput(tab);  // Lấy dữ liệu trang
    if (pendingBackgroundScan) pendingBackgroundScan.pageData = pageData;  // Lưu dữ liệu trang
    const domOnly = (() => { const dom = { ...(pageData.dom || {}) }; delete dom.page_text; return dom; })();  // Đặc điểm trang, bỏ phần chữ vì gửi riêng
    const safePage = buildSafePagePayload(State.currentUrl, domOnly, pageData.html_snapshot || '');  // Bỏ thông tin riêng tư của trang
    if (!confirmRemotePageSubmission()) throw new Error('Đã hủy gửi dữ liệu trang tới API từ xa.');  // Người dùng không đồng ý thì dừng
    document.getElementById('riskStatusText').textContent = 'Đang gửi dữ liệu tới dịch vụ phân tích…';  // Đặt chữ cho phần "riskStatusText"
    if (pendingBackgroundScan) pendingBackgroundScan.remoteConfirmed = true;  // Đánh dấu người dùng đã đồng ý
    if (typeof chrome !== 'undefined' && chrome.runtime?.sendMessage && tab.id) {  // Có service worker
      if (pendingBackgroundScan) pendingBackgroundScan.dispatched = true;  // đánh dấu đã gửi
      const bgRes = await new Promise((resolve) => {  // Chờ service worker trả lời
        chrome.runtime.sendMessage({  // Gửi yêu cầu quét nền
          action: 'runBackgroundScan',  // action: quét nền
          tabId: tab.id,  // tabId: mã tab
          mode: 'phishing',  // mode: chỉ quét trang
          endpoint,  // endpoint: địa chỉ API
          payload: {  // payload: dữ liệu gửi máy chủ
            url: safePage.url,  // url: tên miền trang
            model_url: safePage.model_url,  // model_url: URL đã che thông tin
            content: pageData.content || '',  // content: chữ trên trang
            html_snapshot: safePage.html_snapshot,  // html_snapshot: HTML đã làm sạch
            dom: safePage.dom,  // dom: đặc điểm trang
          },
          storedUrl: safePage.url,  // storedUrl: địa chỉ để lưu
          urlMetrics: safePage.dom.page_url_metrics,  // urlMetrics: số đo của URL
          mediaMeta: [],  // mediaMeta: không có ảnh
          threshold: State.settings.riskThreshold,  // threshold: ngưỡng cảnh báo
        }, (response) => {  // khi có trả lời
          if (chrome.runtime.lastError) {  // gửi tin bị lỗi
            resolve({ ok: false, error: chrome.runtime.lastError.message });  // trả về lỗi
          } else {  // Ngược lại
            resolve(response);  // trả về phản hồi
          }
        });
      });
      if (!bgRes?.ok) throw new Error(bgRes?.error || 'Quét trang web thất bại.');  // Quét thất bại thì báo lỗi
      if (State.mainScanCancelled) return;  // Người dùng đã dừng thì thôi
      if (!bgRes.result?.ts || bgRes.result.ts !== State.results?.ts) {  // Kết quả này chưa hiện
        applyStoredScanResult(bgRes.result);  // thì hiện kết quả
        showToast('Đã hoàn tất kiểm tra trang web', 'success');  // Hiện thông báo nhỏ
      }
      return;  // dừng hàm tại đây
    }

    const result = await ApiService.analyzePhishing(State.currentUrl, pageData.content || '', domOnly, pageData.html_snapshot || '', State.mainScanAbortController?.signal);  // Không có service worker thì gọi thẳng máy chủ
    if (State.mainScanCancelled) return;  // Người dùng đã dừng thì thôi
    State.results = { ...(State.results || {}), phishing: result, fusion: null };  // Lưu kết quả, giữ kết quả deepfake cũ
    UI.renderPhishingModule(result);  // Hiện thẻ lừa đảo
    UI.renderSingleBranchResult('phishing', result);  // Hiện kết quả riêng nhánh phishing
    UI.renderXAI(State.results.deepfake, result, {});  // Hiện phần giải thích
    renderPhishingDetail(result);  // Vẽ trang chi tiết lừa đảo
    if (tab.id) {  // Có tab
      const storedPage = buildSafePagePayload(State.currentUrl);  // Địa chỉ trang để lưu
      await safeStorageSet({  // Lưu
        [`result_v2_${tab.id}`]: {  // theo mã tab
          deepfake: State.results.deepfake || null,  // deepfake: kết quả cũ nếu có
          phishing: redactPhishingResultForStorage(result),  // phishing: kết quả đã bỏ thông tin riêng tư
          fusion: null,  // fusion: không có
          url: storedPage.url,  // url: địa chỉ trang
          url_metrics: storedPage.dom.page_url_metrics,  // url_metrics: số đo của URL
          ts: Date.now(),  // ts: thời điểm lưu
        },
      });
      notifyScanCompleteBadge(tab.id, null, result);  // Báo đổi icon tiện ích
      syncPageWarningBanner(tab.id, State.currentUrl, result, null);  // Cập nhật cảnh báo trên trang
    }
    showToast('Đã hoàn tất kiểm tra trang web', 'success');  // Hiện thông báo nhỏ
  } catch (error) {  // Nếu có lỗi
    if (State.mainScanCancelled || error?.name === 'AbortError') {  // Do người dùng dừng
      const cancelled = { status: 'CANCELLED', overall_score: null, error: 'Đã dừng kiểm tra theo yêu cầu.', signals: [] };  // tạo kết quả "đã dừng"
      UI.renderPhishingModule(cancelled);  // Hiện thẻ lừa đảo
      UI.renderSingleBranchResult('phishing', cancelled);  // Hiện kết quả riêng nhánh phishing
      showToast('Đã dừng kiểm tra trang web', 'info');  // Hiện thông báo nhỏ
      return;  // dừng hàm tại đây
    }
    if (activeTabId && typeof chrome !== 'undefined' && chrome.storage?.local) {  // Có tab và lưu trữ được
      chrome.storage.local.remove(`scan_state_${activeTabId}`).catch(() => {});  // xóa trạng thái đang quét
    }
    setScanProgressVisible(false);  // Ẩn thanh tiến độ
    const failed = { status: error.status === 422 ? 'NO_DATA' : 'MODEL_ERROR', error: error.message, signals: [], items: [] };  // Tạo kết quả lỗi
    UI.renderPhishingModule(failed);  // Hiện thẻ lừa đảo
    UI.renderSingleBranchResult('phishing', failed);  // Hiện kết quả riêng nhánh phishing
    document.getElementById('phishingDetailContent').innerHTML = `<div class="empty-detail"><div class="empty-detail-title">Quét không thành công</div><div class="empty-detail-desc">${escapeHtml(error.message)}</div></div>`;  // Đặt nội dung cho phần "phishingDetailContent"
    showToast(error.message || 'Quét trang web thất bại', 'error');  // Hiện thông báo nhỏ
  } finally {  // Dù thành công hay lỗi vẫn chạy
    pendingBackgroundScan = null;  // Không còn lần quét nào đang chờ
    State.mainScanAbortController = null;  // Xóa công cụ dừng quét
    if (cancelBtn) cancelBtn.hidden = true;  // Có cancelBtn thì ẩn đi
    setScanProgressVisible(false);  // Ẩn thanh tiến độ
    State.isScanning = false;  // Đánh dấu đã quét xong
    if (button) {  // Nếu có button
      button.disabled = false;  // Mở khóa button
      button.classList.remove('scanning');  // Bỏ lớp CSS "scanning"
      button.querySelector('span').textContent = State.results ? 'Phân tích lại' : getScanButtonLabel(State.scanMode);  // Đổi chữ trên button
    }
  }
}

// ============================================================
// BACKEND HEALTH CHECK
// ============================================================
function syncDeepfakeDetectorOptions(health) {  // Cập nhật danh sách mô hình deepfake theo máy chủ
  const select = document.getElementById('deepfakeDetector');  // Lấy phần tử có id "deepfakeDetector"
  if (!select) return;  // Không có select thì dừng
  const configured = Array.isArray(health?.model?.configured_models)  // Các mô hình máy chủ có
    ? health.model.configured_models.filter(name => typeof name === 'string' && name.trim())  // chỉ lấy tên hợp lệ
    : [];  // không có thì để trống
  if (!configured.length) return;  // Không có mô hình nào thì dừng

  const requested = State.settings.deepfakeDetector || select.value;  // Mô hình người dùng đã chọn
  const fallback = health.model.default_detector || configured[0];  // Mô hình mặc định
  const labels = {  // Tên hiển thị
    dinov2_frequency: 'Bộ phân tích chuẩn (khuyên dùng)',  // DINOv2 kèm nhánh tần số
    xception_frequency_v2: 'Bộ phân tích bổ sung 1',  // Xception kèm nhánh tần số
    resnet18_best_model: 'Bộ phân tích bổ sung 2',  // ResNet18
  };
  select.replaceChildren();  // Xóa hết nội dung trong select
  configured.forEach((name, idx) => {  // Duyệt từng mô hình
    const option = document.createElement('option');  // Tạo thẻ option
    option.value = name;  // Giá trị là tên mô hình
    option.textContent = labels[name] || `Bộ phân tích #${idx + 1}`;  // Đặt chữ hiển thị cho option
    select.appendChild(option);  // Đặt option vào trong select
  });
  select.value = configured.includes(requested) ? requested  // Có mô hình đã chọn thì dùng
    : configured.includes(fallback) ? fallback : configured[0];  // không có thì dùng mặc định
  State.settings.deepfakeDetector = select.value;  // Lưu lại
}

async function checkBackend() {  // Kiểm tra kết nối tới máy chủ
  const dot = document.getElementById('backendDot');  // Lấy phần tử có id "backendDot"
  const status = document.getElementById('backendStatus');  // Lấy phần tử có id "backendStatus"
  const offlineBanner = document.getElementById('backendOfflineBanner');  // Lấy phần tử có id "backendOfflineBanner"

  try {  // Thử chạy
    const health = await ApiService.checkHealth(State.settings.apiEndpoint);  // Hỏi máy chủ
    syncDeepfakeDetectorOptions(health);  // Cập nhật danh sách mô hình
    dot.className = 'model-dot connected';  // Gắn lớp CSS "model-dot connected"
    if (offlineBanner) offlineBanner.hidden = true;  // Có offlineBanner thì ẩn đi
    const modules = health.modules || {};  // Trạng thái từng nhánh
    const describe = item => item?.loaded ? 'Sẵn sàng' : 'Chưa sẵn sàng';  // Hàm tạo chữ trạng thái
    status.textContent = `Đã kết nối · Ảnh/video: ${describe(modules.deepfake)} · Web: ${describe(modules.phishing)}`;  // Đặt chữ hiển thị cho status
    status.title = status.textContent;  // Chữ hiện khi rê chuột vào status
    document.getElementById('deepfakeModelName').textContent = describe(modules.deepfake);  // Đặt chữ cho phần "deepfakeModelName"
    document.getElementById('phishingModelName').textContent = describe(modules.phishing);  // Đặt chữ cho phần "phishingModelName"
    return true;  // trả về đúng
  } catch {  // Nếu có lỗi
    dot.className = 'model-dot';  // Gắn lớp CSS "model-dot"
    if (offlineBanner) offlineBanner.hidden = false;  // Có offlineBanner thì hiện ra
    status.textContent = 'Chưa kết nối dịch vụ';  // Đặt chữ hiển thị cho status
    status.title = 'Kiểm tra địa chỉ máy chủ trong phần Cài đặt.';  // Chữ hiện khi rê chuột vào status
    document.getElementById('deepfakeModelName').textContent = 'Chưa kết nối dịch vụ';  // Đặt chữ cho phần "deepfakeModelName"
    document.getElementById('phishingModelName').textContent = 'Chưa kết nối dịch vụ';  // Đặt chữ cho phần "phishingModelName"
    return false;  // trả về sai
  }
}

// ============================================================
// THEME, HISTORY & ALLOWLIST
// ============================================================
const THEME_STORAGE_KEY = 'trustlens_theme';  // Tên khóa lưu giao diện sáng/tối
const HISTORY_STORAGE_KEY = 'trustlens_history';  // Tên khóa lưu lịch sử
const ALLOWLIST_STORAGE_KEY = 'trustlens_allowlist';  // Tên khóa lưu danh sách tin cậy

function applyTheme(theme) {  // Đổi giao diện sáng hoặc tối
  const normalized = theme === 'dark' ? 'dark' : 'light';  // Chỉ nhận "dark" hoặc "light"
  document.documentElement.dataset.theme = normalized;  // Ghi vào thẻ html để CSS đổi màu
}

async function loadTheme() {  // Đọc giao diện đã lưu
  const stored = await safeStorageGet(THEME_STORAGE_KEY);  // Đọc dữ liệu
  if (stored[THEME_STORAGE_KEY]) {  // Đã lưu
    applyTheme(stored[THEME_STORAGE_KEY]);  // thì dùng lại
    return;  // dừng hàm tại đây
  }
  const prefersDark = typeof window.matchMedia === 'function'  // Máy tính có đang dùng giao diện tối không
    && window.matchMedia('(prefers-color-scheme: dark)').matches;  // hỏi trình duyệt
  applyTheme(prefersDark ? 'dark' : 'light');  // Dùng theo máy tính
}

async function toggleTheme() {  // Đổi qua lại sáng/tối
  const current = document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light';  // Giao diện hiện tại
  const next = current === 'dark' ? 'light' : 'dark';  // Giao diện mới
  applyTheme(next);  // Áp dụng
  await safeStorageSet({ [THEME_STORAGE_KEY]: next });  // Lưu lại
}

async function getAllowlist() {  // Đọc danh sách tên miền tin cậy
  const stored = await safeStorageGet(ALLOWLIST_STORAGE_KEY);  // Đọc dữ liệu
  const list = Array.isArray(stored[ALLOWLIST_STORAGE_KEY]) ? stored[ALLOWLIST_STORAGE_KEY] : [];  // Không có thì để trống
  return list.map(d => String(d || '').toLowerCase().trim()).filter(Boolean);  // Chuẩn hóa chữ thường, bỏ mục trống
}

async function toggleAllowlistDomain(domain) {  // Thêm hoặc bỏ tên miền tin cậy
  const normalized = String(domain || '').toLowerCase().trim();  // Chuẩn hóa chữ thường
  if (!normalized) return false;  // Trống thì trả về sai
  const list = await getAllowlist();  // Đọc danh sách
  const exists = list.includes(normalized);  // Đã có hay chưa
  const next = exists ? list.filter(d => d !== normalized) : [normalized, ...list].slice(0, 50);  // Có thì bỏ, chưa có thì thêm, tối đa 50
  await safeStorageSet({ [ALLOWLIST_STORAGE_KEY]: next });  // Lưu lại
  return !exists;  // Trả về trạng thái mới
}

async function recordScanHistory(url, score, level, label) {  // Lưu một lần quét vào lịch sử
  let domain = '';  // Tên miền
  try { domain = new URL(url).hostname; } catch { return; }  // Lấy từ địa chỉ, sai thì dừng
  if (!domain) return;  // Không có domain thì dừng
  const stored = await safeStorageGet(HISTORY_STORAGE_KEY);  // Đọc lịch sử cũ
  const prev = Array.isArray(stored[HISTORY_STORAGE_KEY]) ? stored[HISTORY_STORAGE_KEY] : [];  // Không có thì để trống
  const now = Date.now();  // Thời điểm hiện tại
  const filtered = prev.filter(item => item.domain !== domain || (now - Number(item.ts || 0)) > 60000);  // Bỏ lần quét cùng tên miền trong 1 phút gần đây
  const entry = {  // Mục mới
    domain,  // domain: tên miền
    url,  // url: địa chỉ trang
    score: Number.isFinite(Number(score)) ? Number(score) : null,  // score: điểm
    level: level || 'safe',  // level: mức rủi ro
    label: label || 'Đã kiểm tra',  // label: chữ mô tả
    ts: now,  // ts: thời điểm
  };
  await safeStorageSet({ [HISTORY_STORAGE_KEY]: [entry, ...filtered].slice(0, 15) });  // Lưu, giữ tối đa 15 mục
}

async function renderHistoryView() {  // Vẽ màn hình lịch sử
  const container = document.getElementById('historyContent');  // Lấy phần tử có id "historyContent"
  if (!container) return;  // Không có container thì dừng
  const [histData, allowlist] = await Promise.all([  // Đọc lịch sử và danh sách tin cậy cùng lúc
    safeStorageGet(HISTORY_STORAGE_KEY),  // lịch sử
    getAllowlist(),  // danh sách tin cậy
  ]);
  const history = Array.isArray(histData[HISTORY_STORAGE_KEY]) ? histData[HISTORY_STORAGE_KEY] : [];  // Không có thì để trống

  const formatTime = ts => {  // Hàm đổi thời điểm thành chữ
    const d = new Date(Number(ts) || Date.now());  // Đổi sang ngày giờ
    const hh = String(d.getHours()).padStart(2, '0');  // Giờ
    const mm = String(d.getMinutes()).padStart(2, '0');  // Phút
    const dd = String(d.getDate()).padStart(2, '0');  // Ngày
    const mo = String(d.getMonth() + 1).padStart(2, '0');  // Tháng
    return `${hh}:${mm} · ${dd}/${mo}`;  // Dạng giờ:phút · ngày/tháng
  };

  const historyMarkup = history.length  // Có lịch sử
    ? history.map(item => {  // tạo từng dòng
        const scoreText = item.score !== null && Number.isFinite(Number(item.score))  // Chữ hiện điểm
          ? `${Number(item.score).toFixed(0)}/100`  // có điểm
          : '—';  // không có điểm
        return `<div class="history-item">
          <div class="history-item-copy">
            <span class="history-item-domain" title="${escapeHtml(item.url || item.domain)}">${escapeHtml(item.domain)}</span>
            <span class="history-item-meta">${escapeHtml(item.label)} · ${formatTime(item.ts)}</span>
          </div>
          <span class="history-score-pill ${escapeHtml(item.level || 'safe')}">${escapeHtml(scoreText)}</span>
        </div>`;  // Kết thúc nội dung HTML
      }).join('')  // ghép lại
    : '<div class="empty-detail-desc">Chưa có lịch sử quét nào gần đây.</div>';  // không có lịch sử thì báo trống

  const allowMarkup = allowlist.length  // Có tên miền tin cậy
    ? allowlist.map(domain => `<div class="history-item">
        <div class="history-item-copy">
          <span class="history-item-domain">${escapeHtml(domain)}</span>
          <span class="history-item-meta">Tắt cảnh báo nổi trên trang</span>
        </div>
        <button type="button" class="history-clear-btn" data-remove-allow="${escapeHtml(domain)}">Bỏ tin cậy</button>
      </div>`).join('')  // ghép lại
    : '<div class="empty-detail-desc">Chưa có tên miền nào trong danh sách tin cậy.</div>';  // không có thì báo trống

  container.innerHTML = `
    <div class="detail-section">
      <div class="history-section-head">
        <div class="detail-section-title" style="margin:0">Lịch sử quét gần đây (${history.length})</div>
        ${history.length ? '<button type="button" class="history-clear-btn" id="clearHistoryBtn">Xóa lịch sử</button>' : ''}
      </div>
      <div class="history-list">${historyMarkup}</div>
    </div>
    <div class="detail-section">
      <div class="history-section-head">
        <div class="detail-section-title" style="margin:0">Tên miền tin cậy (${allowlist.length})</div>
      </div>
      <div class="history-list">${allowMarkup}</div>
    </div>`;  // Kết thúc nội dung HTML

  document.getElementById('clearHistoryBtn')?.addEventListener('click', async () => {  // Khi bấm vào "clearHistoryBtn"
    await safeStorageSet({ [HISTORY_STORAGE_KEY]: [] });  // Xóa lịch sử đã lưu
    showToast('Đã xóa lịch sử quét', 'success');  // Hiện thông báo nhỏ
    renderHistoryView();  // Vẽ lại màn hình
  });

  container.querySelectorAll('[data-remove-allow]').forEach(btn => {  // Duyệt các nút bỏ tin cậy
    btn.addEventListener('click', async () => {  // Khi bấm vào btn
      const domain = btn.dataset.removeAllow;  // Tên miền của nút
      await toggleAllowlistDomain(domain);  // Bỏ khỏi danh sách
      showToast(`Đã bỏ ${domain} khỏi danh sách tin cậy`, 'info');  // Hiện thông báo nhỏ
      renderHistoryView();  // Vẽ lại màn hình
    });
  });
}

// ============================================================
// SETTINGS
// ============================================================
function applyModuleSettings() {  // Bật/tắt nút theo cài đặt
  const dfEnabled = Boolean(State.settings.enableDeepfake);  // Nhánh deepfake có bật không
  const phEnabled = Boolean(State.settings.enablePhishing);  // Nhánh lừa đảo có bật không
  const fullBtn = document.getElementById('fullScanMode');  // Lấy phần tử có id "fullScanMode"
  const phBtn = document.getElementById('phishingScanMode');  // Lấy phần tử có id "phishingScanMode"
  const dfBtn = document.getElementById('deepfakeScanMode');  // Lấy phần tử có id "deepfakeScanMode"
  const scanBtn = document.getElementById('scanBtn');  // Lấy phần tử có id "scanBtn"
  if (fullBtn) fullBtn.disabled = !(dfEnabled && phEnabled);  // Cần cả hai nhánh mới quét đầy đủ
  if (phBtn) phBtn.disabled = !phEnabled;  // Khóa nếu nhánh lừa đảo tắt
  if (dfBtn) dfBtn.disabled = !dfEnabled;  // Khóa nếu nhánh deepfake tắt

  const disabledBanner = document.getElementById('modulesDisabledBanner');  // Lấy phần tử có id "modulesDisabledBanner"
  if (!dfEnabled && !phEnabled) {  // Cả hai đều tắt
    if (disabledBanner) disabledBanner.hidden = false;  // Có disabledBanner thì hiện ra
    if (scanBtn) {  // Nếu có scanBtn
      scanBtn.disabled = true;  // Khóa scanBtn, không cho bấm
      scanBtn.querySelector('span').textContent = 'Đã tắt kiểm tra trong Cài đặt';  // Đổi chữ trên scanBtn
    }
    return;  // dừng hàm tại đây
  }
  if (disabledBanner) disabledBanner.hidden = true;  // Có disabledBanner thì ẩn đi
  if (scanBtn && !State.isScanning) scanBtn.disabled = false;  // Không đang quét thì mở nút
  let targetMode = State.scanMode;  // Chế độ muốn dùng
  if (targetMode === 'full' && !(dfEnabled && phEnabled)) {  // Quét đầy đủ nhưng thiếu một nhánh
    targetMode = phEnabled ? 'phishing' : 'deepfake';  // thì chuyển sang nhánh còn lại
  } else if (targetMode === 'phishing' && !phEnabled) {  // Quét trang nhưng nhánh lừa đảo tắt
    targetMode = dfEnabled ? 'deepfake' : 'phishing';  // thì chuyển sang deepfake
  } else if (targetMode === 'deepfake' && !dfEnabled) {  // Quét ảnh nhưng nhánh deepfake tắt
    targetMode = phEnabled ? 'phishing' : 'deepfake';  // thì chuyển sang lừa đảo
  }
  State.scanMode = targetMode;  // Lưu chế độ
  for (const button of document.querySelectorAll('.scan-mode')) {  // Duyệt các nút chế độ
    const selected = button.dataset.mode === targetMode && !button.disabled;  // Nút này có được chọn không
    button.classList.toggle('selected', selected);  // Bật/tắt lớp CSS "selected" theo điều kiện
    button.setAttribute('aria-pressed', String(selected));  // báo trạng thái cho trình đọc màn hình
  }
  if (scanBtn && !State.isScanning) {  // Không đang quét
    scanBtn.querySelector('span').textContent = getScanButtonLabel(targetMode);  // Đổi chữ trên scanBtn
  }
}

async function loadSettings() {  // Đọc cài đặt đã lưu
  const stored = await safeStorageGet('deepguard_settings');  // Đọc dữ liệu
  if (stored.deepguard_settings) {  // Đã lưu
    Object.assign(State.settings, stored.deepguard_settings);  // thì ghép vào cài đặt hiện tại
  }

  document.getElementById('apiEndpoint').value = State.settings.apiEndpoint;  // Đưa cài đặt vào ô "apiEndpoint"
  document.getElementById('deepfakeDetector').value = State.settings.deepfakeDetector;  // Đưa cài đặt vào ô "deepfakeDetector"
  document.getElementById('toggleDeepfake').checked = State.settings.enableDeepfake;  // Đưa cài đặt vào ô "toggleDeepfake"
  document.getElementById('togglePhishing').checked = State.settings.enablePhishing;  // Đưa cài đặt vào ô "togglePhishing"
  document.getElementById('toggleAutoScan').checked = false;  // Đưa cài đặt vào ô "toggleAutoScan"
  document.getElementById('toggleAutoScan').disabled = true;  // Khóa nút "toggleAutoScan"
  document.getElementById('toggleAutoScan').title = 'Tính năng này hiện chưa khả dụng.';  // Ghi rõ tính năng chưa dùng được
  document.getElementById('toggleXai').checked = State.settings.showXai;  // Đưa cài đặt vào ô "toggleXai"
  document.getElementById('riskThreshold').value = State.settings.riskThreshold;  // Đưa cài đặt vào ô "riskThreshold"
  document.getElementById('thresholdVal').textContent = State.settings.riskThreshold;  // Đặt chữ cho phần "thresholdVal"
  updateThresholdHint(State.settings.riskThreshold);  // Hiện lời giải thích ngưỡng
  applyModuleSettings();  // Bật/tắt nút theo cài đặt
}

async function saveSettings() {  // Lưu cài đặt
  const endpointInput = document.getElementById('apiEndpoint');  // Lấy phần tử có id "apiEndpoint"
  const endpointError = document.getElementById('apiEndpointError');  // Lấy phần tử có id "apiEndpointError"
  const rawEndpoint = endpointInput.value.trim() || CONFIG.API_BASE_URL;  // Địa chỉ người dùng nhập, trống thì dùng mặc định
  let validEndpoint = rawEndpoint;  // Địa chỉ hợp lệ
  try {  // Thử chạy
    const parsed = new URL(rawEndpoint);  // Tách địa chỉ
    if (!['http:', 'https:'].includes(parsed.protocol)) throw new Error('Protocol');  // Phải là http hoặc https
    validEndpoint = rawEndpoint.replace(/\/+$/, '');  // Bỏ dấu / ở cuối
    endpointInput.classList.remove('invalid');  // Bỏ lớp CSS "invalid"
    if (endpointError) {  // Nếu có endpointError
      endpointError.hidden = true;  // Ẩn endpointError
      endpointError.textContent = '';  // Xóa chữ trong endpointError
    }
  } catch {  // Nếu có lỗi
    endpointInput.classList.add('invalid');  // Thêm lớp CSS "invalid"
    if (endpointError) {  // Nếu có endpointError
      endpointError.textContent = 'Địa chỉ dịch vụ không hợp lệ. Cần bắt đầu bằng http:// hoặc https://';  // Đặt chữ hiển thị cho endpointError
      endpointError.hidden = false;  // Hiện endpointError
    }
    endpointInput.focus();  // Đưa con trỏ về ô nhập
    showToast('Vui lòng kiểm tra lại địa chỉ dịch vụ phân tích', 'error');  // Hiện thông báo nhỏ
    return;  // dừng hàm tại đây
  }

  State.settings = {  // Cài đặt mới
    apiEndpoint: validEndpoint,  // apiEndpoint: địa chỉ backend
    enableDeepfake: document.getElementById('toggleDeepfake').checked,  // enableDeepfake: bật nhánh deepfake
    enablePhishing: document.getElementById('togglePhishing').checked,  // enablePhishing: bật nhánh lừa đảo
    autoScan: false,  // autoScan: chưa hỗ trợ nên luôn tắt
    showXai: document.getElementById('toggleXai').checked,  // showXai: hiện phần giải thích
    riskThreshold: parseInt(document.getElementById('riskThreshold').value, 10) || CONFIG.RISK_THRESHOLD,  // riskThreshold: ngưỡng cảnh báo
    deepfakeDetector: document.getElementById('deepfakeDetector').value || State.settings.deepfakeDetector,  // deepfakeDetector: mô hình deepfake
  };
  await safeStorageSet({ deepguard_settings: State.settings });  // Lưu lại
  applyModuleSettings();  // Bật/tắt nút theo cài đặt
  if (State.results) {  // Đang có kết quả thì vẽ lại theo ngưỡng mới
    if (State.results.fusion) {  // Có kết quả kết hợp
      UI.renderOverallResult(State.results.deepfake, State.results.phishing, State.results.fusion);  // Hiện kết quả chung
      UI.renderDeepfakeModule(State.results.deepfake);  // Hiện thẻ deepfake
      UI.renderPhishingModule(State.results.phishing);  // Hiện thẻ lừa đảo
      renderDeepfakeDetail(State.results.deepfake);  // Vẽ trang chi tiết deepfake
      notifyScanCompleteBadge(State.currentTabId, State.results.fusion, State.results.phishing);  // Báo đổi icon tiện ích
      syncPageWarningBanner(State.currentTabId, State.currentUrl, State.results.phishing, State.results.fusion);  // Cập nhật cảnh báo trên trang
    } else if (State.results.phishing) {  // Chỉ có kết quả lừa đảo
      if (State.results.deepfake) {  // có thêm kết quả deepfake
        UI.renderDeepfakeModule(State.results.deepfake);  // Hiện thẻ deepfake
        renderDeepfakeDetail(State.results.deepfake);  // Vẽ trang chi tiết deepfake
      }
      UI.renderPhishingModule(State.results.phishing);  // Hiện thẻ lừa đảo
      UI.renderSingleBranchResult('phishing', State.results.phishing);  // Hiện kết quả riêng nhánh phishing
      notifyScanCompleteBadge(State.currentTabId, null, State.results.phishing);  // Báo đổi icon tiện ích
      syncPageWarningBanner(State.currentTabId, State.currentUrl, State.results.phishing, null);  // Cập nhật cảnh báo trên trang
    } else if (State.results.deepfake) {  // Chỉ có kết quả deepfake
      UI.renderDeepfakeModule(State.results.deepfake);  // Hiện thẻ deepfake
      UI.renderSingleBranchResult('deepfake', State.results.deepfake);  // Hiện kết quả riêng nhánh deepfake
      renderDeepfakeDetail(State.results.deepfake);  // Vẽ trang chi tiết deepfake
    }
    UI.renderXAI(State.results.deepfake, State.results.phishing, State.results.fusion || {});  // Hiện phần giải thích
  }

  const btn = document.getElementById('saveSettingsBtn');  // Lấy phần tử có id "saveSettingsBtn"
  btn.textContent = '✓ Đã lưu!';  // Đặt chữ hiển thị cho btn
  showToast('Đã lưu cài đặt', 'success');  // Hiện thông báo nhỏ
  setTimeout(() => { btn.textContent = 'Lưu cài đặt'; }, 1500);  // Sau 1,5 giây trả lại chữ trên nút
}

// ============================================================
// EVENT LISTENERS
// ============================================================
const MEDIA_SCAN_HANDOFF_ID = new URLSearchParams(window.location.search).get('mediaScanHandoff');  // Mã phiên chuyển trên địa chỉ tab
if (MEDIA_SCAN_HANDOFF_ID) document.documentElement.classList.add('scanner-tab');  // Có mã thì dùng giao diện tab riêng

document.addEventListener('DOMContentLoaded', async () => {  // Chạy khi popup tải xong
  bindImageRegionControls();  // Gắn sự kiện chọn vùng ảnh
  await loadTheme();  // Đọc giao diện sáng/tối
  await loadSettings();  // Đọc cài đặt
  // Health status should not delay opening or interacting with the popup.
  void checkBackend();  // Kiểm tra máy chủ, không cần chờ
  let pendingPersistentScan = false;  // Có phiên quét cần chạy tiếp không

  let hasCachedResult = false;  // Có kết quả đã lưu không
  if (MEDIA_SCAN_HANDOFF_ID) {  // Đang ở tab quét riêng
    try {  // Thử chạy
      pendingPersistentScan = await restoreMediaScanHandoff(MEDIA_SCAN_HANDOFF_ID);  // khôi phục phiên quét
    } catch (error) {  // Nếu có lỗi
      State.scannerTabMode = true;  // đánh dấu đang ở tab riêng
      const scannerTab = await getCurrentExtensionTab();  // tab quét hiện tại
      State.scannerTabId = scannerTab?.id || null;  // lưu mã tab
      State.mediaItems = [];  // không có ảnh/video
      UI.showView('deepfakeDetailView');  // Mở màn hình "deepfakeDetailView"
      renderMediaScanner(error.message);  // hiện lỗi trên màn hình quét
    }
  } else {  // Đang ở popup bình thường
    // Khởi tạo tab hiện tại; scan handoff mở UI riêng trong tab extension.
    try {  // Thử chạy
      const tab = await safeGetActiveTab();  // Lấy tab đang mở
      if (tab?.url) {  // Có địa chỉ
        State.currentUrl = tab.url;  // lưu địa chỉ
        State.currentTabId = tab.id || null;  // lưu mã tab
        UI.setPageInfo(tab);  // Hiện thông tin trang

        // Load cache & trạng thái quét nền nếu có
        const resultKey = `result_v2_${tab.id}`;  // Tên khóa lưu kết quả
        const scanKey = `scan_state_${tab.id}`;  // Tên khóa lưu trạng thái
        const cached = await safeStorageGet([resultKey, scanKey]);  // Đọc cả hai
        const result = cached[resultKey];  // Kết quả đã lưu
        const scanState = cached[scanKey];  // Trạng thái quét đã lưu
        const currentPage = /^https?:\/\//i.test(tab.url) ? buildSafePagePayload(tab.url) : null;  // Thông tin trang hiện tại
        const cacheUrl = currentPage?.url || tab.url;  // Địa chỉ dùng để so
        const sameUrlShape = currentPage && JSON.stringify(result?.url_metrics) === JSON.stringify(currentPage.dom.page_url_metrics);  // Kết quả có đúng trang này không
        const sameScanUrlShape = currentPage && JSON.stringify(scanState?.url_metrics) === JSON.stringify(currentPage.dom.page_url_metrics);  // Trạng thái có đúng trang này không
        if (scanState?.status === 'scanning' && scanState.url === cacheUrl && sameScanUrlShape && (Date.now() - Number(scanState.startedAt || 0)) < 120000) {  // Đang quét và chưa quá 2 phút
          hasCachedResult = true;  // đánh dấu đã có dữ liệu
          applyBackgroundScanState(scanState);  // hiện trạng thái đang quét
        } else if (result && result.url === cacheUrl && sameUrlShape && (Date.now() - result.ts) < 300000) {  // Kết quả chưa quá 5 phút
          hasCachedResult = true;  // đánh dấu đã có dữ liệu
          applyStoredScanResult(result);  // hiện lại kết quả
        } else if (scanState?.status === 'error' && scanState.url === cacheUrl && sameScanUrlShape && (Date.now() - Number(scanState.ts || 0)) < 300000) {  // Lỗi chưa quá 5 phút
          hasCachedResult = true;  // đánh dấu đã có dữ liệu
          applyBackgroundScanState(scanState);  // hiện lỗi
        }
        if (typeof chrome !== 'undefined' && chrome.storage?.onChanged) {  // Theo dõi dữ liệu lưu thay đổi
          chrome.storage.onChanged.addListener((changes, areaName) => {  // khi có thay đổi
            if (areaName !== 'local' || State.currentTabId !== tab.id) return;  // Không phải của tab này thì bỏ qua
            if (changes[resultKey]?.newValue && changes[resultKey].newValue.ts !== State.results?.ts) {  // Có kết quả mới
              applyStoredScanResult(changes[resultKey].newValue);  // thì hiện kết quả
              showToast('Đã hoàn tất kiểm tra trang', 'success');  // Hiện thông báo nhỏ
            } else if (changes[scanKey]?.newValue) {  // Có trạng thái mới
              applyBackgroundScanState(changes[scanKey].newValue);  // thì cập nhật giao diện
            }
          });
        }
      }
    } catch (err) {  // Nếu có lỗi
      console.warn('[AI Web] Tab query error:', err);  // ghi cảnh báo
    }
  }

  if (!hasCachedResult) {  // Không có dữ liệu cũ
    applyModuleSettings();  // bật/tắt nút theo cài đặt
  }

  // Mở Settings, History & Theme Toggle
  document.getElementById('settingsBtn').addEventListener('click', () => UI.showView('settingsView'));  // Khi bấm vào "settingsBtn"
  document.getElementById('themeToggleBtn')?.addEventListener('click', toggleTheme);  // Khi bấm vào "themeToggleBtn"
  document.getElementById('historyBtn')?.addEventListener('click', async () => {  // Khi bấm vào "historyBtn"
    await renderHistoryView();  // Vẽ màn hình lịch sử
    UI.showView('historyView');  // Mở màn hình "historyView"
  });
  document.getElementById('backFromHistory')?.addEventListener('click', () => UI.showMainView());  // Khi bấm vào "backFromHistory"
  document.getElementById('retryBackendBtn')?.addEventListener('click', async () => {  // Khi bấm vào "retryBackendBtn"
    const ok = await checkBackend();  // Kiểm tra lại kết nối
    showToast(ok ? 'Đã kết nối dịch vụ phân tích' : 'Vẫn chưa kết nối được dịch vụ', ok ? 'success' : 'warning');  // Hiện thông báo nhỏ
  });
  document.getElementById('openSettingsFromBannerBtn')?.addEventListener('click', () => UI.showView('settingsView'));  // Khi bấm vào "openSettingsFromBannerBtn"
  document.getElementById('openSettingsDisabledBtn')?.addEventListener('click', () => UI.showView('settingsView'));  // Khi bấm vào "openSettingsDisabledBtn"
  document.getElementById('cancelMainScanBtn')?.addEventListener('click', () => {  // Khi bấm vào "cancelMainScanBtn"
    State.mainScanCancelled = true;  // Đánh dấu đã dừng
    State.mainScanAbortController?.abort();  // Dừng yêu cầu đang chạy
    if (State.currentTabId && typeof chrome !== 'undefined' && chrome.storage?.local) {  // Có tab và lưu trữ được
      chrome.storage.local.remove(`scan_state_${State.currentTabId}`).catch(() => {});  // xóa trạng thái đang quét
    }
  });
  document.getElementById('apiEndpoint')?.addEventListener('input', (e) => {  // Khi "apiEndpoint" thay đổi
    e.target.classList.remove('invalid');  // Bỏ báo lỗi ở ô nhập
    const errEl = document.getElementById('apiEndpointError');  // Lấy phần tử có id "apiEndpointError"
    if (errEl) { errEl.hidden = true; errEl.textContent = ''; }  // Ẩn dòng báo lỗi
  });

  // Mở Deepfake Detail: ưu tiên hiển thị báo cáo nếu vừa quét tổng hợp, hoặc mở scanner chọn media
  document.querySelectorAll('[data-df-tab]').forEach(btn => {  // Duyệt các thẻ trong trang chi tiết
    btn.addEventListener('click', () => {  // Khi bấm vào btn
      if (State.isScanning) return;  // Đang quét thì không cho đổi
      setDeepfakeDetailTab(btn.dataset.dfTab);  // Đổi thẻ
    });
  });

  const modeButtons = [...document.querySelectorAll('.scan-mode')];  // Các nút chế độ quét
  const updateScanMode = mode => {  // Hàm đổi chế độ quét
    if (State.isScanning) return;  // Đang quét thì không cho đổi
    const targetBtn = modeButtons.find(button => button.dataset.mode === mode);  // Nút của chế độ đó
    if (targetBtn?.disabled) return;  // Nút bị khóa thì dừng
    State.scanMode = mode;  // Lưu chế độ
    for (const button of modeButtons) {  // Duyệt từng nút
      const selected = button.dataset.mode === mode;  // Nút này có được chọn không
      button.classList.toggle('selected', selected);  // Bật/tắt lớp CSS "selected" theo điều kiện
      button.setAttribute('aria-pressed', String(selected));  // báo trạng thái cho trình đọc màn hình
    }
    document.getElementById('scanBtn').querySelector('span').textContent = getScanButtonLabel(mode);  // Đổi chữ trên nút quét
  };
  modeButtons.forEach(button => button.addEventListener('click', () => updateScanMode(button.dataset.mode)));  // Bấm nút nào thì đổi sang chế độ đó
  document.getElementById('scanBtn').addEventListener('click', () => {  // Khi bấm vào "scanBtn"
    if (State.scanMode === 'deepfake') openDeepfakeDetail({ preferReport: false });  // Chế độ ảnh/video: mở màn hình chọn
    else if (State.scanMode === 'phishing') runPhishingOnly();  // Chế độ trang: quét lừa đảo
    else runScan();  // Còn lại: quét đầy đủ
  });

  document.getElementById('deepfakeDetailBtn').addEventListener('click', (e) => {  // Khi bấm vào "deepfakeDetailBtn"
    e.stopPropagation();  // Không để thẻ cha nhận lệnh bấm
    openDeepfakeDetail({ preferReport: true });  // Mở trang chi tiết deepfake
  });

  document.getElementById('deepfakeCard').addEventListener('click', (e) => {  // Khi bấm vào "deepfakeCard"
    if (e.target.closest('.module-btn')) return;  // Bấm vào nút bên trong thì bỏ qua
    openDeepfakeDetail({ preferReport: true });  // Mở trang chi tiết deepfake
  });
  document.getElementById('deepfakeCard').addEventListener('keydown', (e) => {  // Khi nhấn phím trên thẻ deepfake
    if (e.key === 'Enter' || e.key === ' ') {  // Phím Enter hoặc dấu cách
      e.preventDefault();  // Chặn hành vi mặc định
      openDeepfakeDetail({ preferReport: true });  // Mở trang chi tiết deepfake
    }
  });

  // Mở Phishing Detail (kể cả khi chưa scan, hiển thị empty state có nút scan)
  const openPhishingDetail = () => {  // Hàm mở trang chi tiết lừa đảo
    if (!State.results) {  // Chưa có kết quả
      renderPhishingDetail(null);  // Vẽ trang chi tiết lừa đảo
    } else {  // Ngược lại
      renderPhishingDetail(State.results.phishing);  // Vẽ trang chi tiết lừa đảo
    }
    UI.showView('phishingDetailView');  // Mở màn hình "phishingDetailView"
  };

  document.getElementById('phishingDetailBtn').addEventListener('click', (e) => {  // Khi bấm vào "phishingDetailBtn"
    e.stopPropagation();  // Không để thẻ cha nhận lệnh bấm
    openPhishingDetail();  // Mở trang chi tiết lừa đảo
  });

  document.getElementById('phishingCard').addEventListener('click', (e) => {  // Khi bấm vào "phishingCard"
    if (e.target.closest('.module-btn')) return;  // Bấm vào nút bên trong thì bỏ qua
    openPhishingDetail();  // Mở trang chi tiết lừa đảo
  });
  document.getElementById('phishingCard').addEventListener('keydown', (e) => {  // Khi nhấn phím trên thẻ lừa đảo
    if (e.key === 'Enter' || e.key === ' ') {  // Phím Enter hoặc dấu cách
      e.preventDefault();  // Chặn hành vi mặc định
      openPhishingDetail();  // Mở trang chi tiết lừa đảo
    }
  });

  document.getElementById('copyUrlBtn')?.addEventListener('click', async () => {  // Khi bấm vào "copyUrlBtn"
    const urlToCopy = State.currentUrl || '';  // Địa chỉ cần chép
    if (!/^https?:\/\//i.test(urlToCopy)) {  // Không phải trang web
      showToast('Không có địa chỉ HTTP/HTTPS để sao chép', 'warning');  // Hiện thông báo nhỏ
      return;  // dừng hàm tại đây
    }
    try {  // Thử chạy
      await navigator.clipboard.writeText(urlToCopy);  // Chép vào bộ nhớ tạm
      const copyBtn = document.getElementById('copyUrlBtn');  // Lấy phần tử có id "copyUrlBtn"
      copyBtn?.classList.add('copied');  // Thêm lớp CSS "copied"
      showToast('Đã sao chép địa chỉ trang', 'success');  // Hiện thông báo nhỏ
      setTimeout(() => copyBtn?.classList.remove('copied'), 1400);  // Sau 1,4 giây trả lại biểu tượng
    } catch {  // Nếu có lỗi
      showToast('Không thể sao chép địa chỉ trang', 'error');  // Hiện thông báo nhỏ
    }
  });

  // Các nút Quay lại
  const backFromDeepfakeBtn = document.getElementById('backFromDeepfake');  // Lấy phần tử có id "backFromDeepfake"
  if (State.scannerTabMode && backFromDeepfakeBtn) {  // Đang ở tab quét riêng
    backFromDeepfakeBtn.lastChild.textContent = ' Về trang nguồn';  // đổi chữ trên nút quay lại
  }
  backFromDeepfakeBtn?.addEventListener('click', () => {  // Khi bấm vào backFromDeepfakeBtn
    if (State.scannerTabMode && State.currentTabId && typeof chrome !== 'undefined' && chrome.tabs?.update) {  // Ở tab quét riêng
      chrome.tabs.update(State.currentTabId, { active: true }).catch(() => {});  // chuyển về trang nguồn
      return;  // dừng hàm tại đây
    }
    UI.showMainView();  // Về màn hình chính
  });
  document.getElementById('backFromPhishing').addEventListener('click', () => UI.showMainView());  // Khi bấm vào "backFromPhishing"
  document.getElementById('backFromSettings').addEventListener('click', () => UI.showMainView());  // Khi bấm vào "backFromSettings"

  // Lưu cài đặt & Slider
  document.getElementById('saveSettingsBtn').addEventListener('click', saveSettings);  // Khi bấm vào "saveSettingsBtn"
  document.getElementById('riskThreshold').addEventListener('input', (e) => {  // Khi "riskThreshold" thay đổi
    document.getElementById('thresholdVal').textContent = e.target.value;  // Đặt chữ cho phần "thresholdVal"
    updateThresholdHint(e.target.value);  // Hiện lời giải thích ngưỡng
  });

  // Kiểm tra kết nối backend
  document.getElementById('testConnBtn').addEventListener('click', async () => {  // Khi bấm vào "testConnBtn"
    const endpoint = document.getElementById('apiEndpoint').value;  // Địa chỉ cần thử
    const resultEl = document.getElementById('connResult');  // Lấy phần tử có id "connResult"
    resultEl.textContent = 'Đang kiểm tra...';  // Đặt chữ hiển thị cho resultEl
    resultEl.className = 'conn-result';  // Gắn lớp CSS "conn-result"
    try {  // Thử chạy
      const health = await ApiService.checkHealth(endpoint);  // Hỏi máy chủ
      syncDeepfakeDetectorOptions(health);  // Cập nhật danh sách mô hình
      resultEl.textContent = '✓ Kết nối thành công';  // Đặt chữ hiển thị cho resultEl
      resultEl.className = 'conn-result success';  // Gắn lớp CSS "conn-result success"
    } catch {  // Nếu có lỗi
      resultEl.textContent = '✗ Không thể kết nối. Hãy kiểm tra máy chủ phân tích đang chạy.';  // Đặt chữ hiển thị cho resultEl
      resultEl.className = 'conn-result error';  // Gắn lớp CSS "conn-result error"
    }
  });

  // Grad-CAM Lightbox Zoom Modal
  const closeHeatmapModal = () => {  // Hàm đóng ảnh phóng to
    const modal = document.getElementById('heatmapModal');  // Lấy phần tử có id "heatmapModal"
    if (modal) modal.style.display = 'none';  // Có modal thì ẩn đi
  };
  document.getElementById('deepfakeDetailContent')?.addEventListener('click', (e) => {  // Khi bấm vào "deepfakeDetailContent"
    const img = e.target.closest('img.gradcam-zoomable');  // Ảnh vùng chú ý vừa bấm
    if (!img) return;  // Không có img thì dừng
    const modal = document.getElementById('heatmapModal');  // Lấy phần tử có id "heatmapModal"
    const modalImg = document.getElementById('heatmapModalImg');  // Lấy phần tử có id "heatmapModalImg"
    const captionEl = document.getElementById('heatmapModalCaption');  // Lấy phần tử có id "heatmapModalCaption"
    if (!modal || !modalImg) return;  // Thiếu phần tử thì dừng
    modalImg.src = img.src;  // Đặt ảnh vào khung phóng to
    if (captionEl) captionEl.textContent = img.dataset.zoomCaption || img.alt || '';  // Có captionEl thì đặt chữ
    modal.style.display = 'flex';  // Đặt kiểu display cho modal
  });
  document.getElementById('closeHeatmapModal')?.addEventListener('click', closeHeatmapModal);  // Khi bấm vào "closeHeatmapModal"
  document.getElementById('heatmapModalBackdrop')?.addEventListener('click', closeHeatmapModal);  // Khi bấm vào "heatmapModalBackdrop"
  const trapDialogFocus = (dialogEl, event) => {  // Giữ phím Tab chỉ chạy trong hộp thoại
    if (event.key !== 'Tab' || !dialogEl) return;  // Không phải phím Tab thì dừng
    const focusables = [...dialogEl.querySelectorAll('button:not(:disabled), [href], input:not(:disabled), select:not(:disabled), [tabindex]:not([tabindex="-1"])')]  // Các phần tử có thể chọn
      .filter(el => el.offsetParent !== null);  // chỉ lấy phần tử đang hiện
    if (!focusables.length) return;  // Không có thì dừng
    const first = focusables[0];  // Phần tử đầu
    const last = focusables[focusables.length - 1];  // Phần tử cuối
    if (event.shiftKey && (document.activeElement === first || !dialogEl.contains(document.activeElement))) {  // Shift+Tab ở phần tử đầu
      event.preventDefault();  // chặn hành vi mặc định
      last.focus();  // nhảy tới phần tử cuối
    } else if (!event.shiftKey && (document.activeElement === last || !dialogEl.contains(document.activeElement))) {  // Tab ở phần tử cuối
      event.preventDefault();  // chặn hành vi mặc định
      first.focus();  // nhảy về phần tử đầu
    }
  };
  document.addEventListener('keydown', (e) => {  // Khi nhấn phím
    const modal = document.getElementById('heatmapModal');  // Lấy phần tử có id "heatmapModal"
    if (modal && modal.style.display === 'flex') {  // Khung phóng to đang mở
      if (e.key === 'Escape') { closeHeatmapModal(); return; }  // Phím Escape thì đóng
      trapDialogFocus(modal, e);  // Giữ phím Tab trong khung
      return;  // dừng hàm tại đây
    }
    const regionDialog = document.getElementById('imageRegionDialog');  // Lấy phần tử có id "imageRegionDialog"
    if (regionDialog && !regionDialog.hidden) {  // Hộp thoại chọn vùng đang mở
      if (e.key === 'Escape') { document.getElementById('cancelImageRegion')?.click(); return; }  // Phím Escape thì hủy
      trapDialogFocus(regionDialog, e);  // Giữ phím Tab trong hộp thoại
      return;  // dừng hàm tại đây
    }
    if (e.key !== 'Escape') return;  // Không phải Escape thì dừng
    if (!State.scannerTabMode) {  // Không ở tab quét riêng
      const detailOpen = ['deepfakeDetailView', 'phishingDetailView', 'settingsView', 'historyView']  // Có màn hình chi tiết nào đang mở không
        .some(id => document.getElementById(id)?.style.display === 'flex');  // kiểm tra từng màn hình
      if (detailOpen) UI.showMainView();  // Có thì về màn hình chính
    }
  });

  if (pendingPersistentScan) {  // Có phiên quét cần chạy tiếp
    window.setTimeout(() => {  // Chạy sau khi giao diện vẽ xong
      if (State.mediaMode === 'video') scanSelectedVideo();  // Chế độ video thì quét video
      else scanSelectedImages();  // không thì quét ảnh
    }, 0);  // chạy ngay lượt sau
  }
});

window.addEventListener('pagehide', () => {  // Khi popup bị đóng
  if (!State.isScanning) return;  // Không đang quét thì dừng
  if (pendingBackgroundScan && !pendingBackgroundScan.dispatched && pendingBackgroundScan.remoteConfirmed  // Có lần quét chưa gửi và người dùng đã đồng ý
    && typeof chrome !== 'undefined' && chrome.runtime?.sendMessage) {  // và gửi được tin
    pendingBackgroundScan.dispatched = true;  // đánh dấu đã gửi
    try {  // Thử chạy
      chrome.runtime.sendMessage({ action: 'continueBackgroundScan', ...pendingBackgroundScan }, () => {  // Gửi lệnh nhờ quét tiếp ở chế độ nền (service worker hiện chưa có đoạn xử lý lệnh này)
        void chrome.runtime?.lastError;  // đọc lỗi để Chrome không báo
      });
    } catch { /* Ignore unload messaging error */ }  // Lỗi thì bỏ qua
  }
  State.mediaAbortController?.abort();  // Dừng quét ảnh/video
  if (State.mediaSessionId) ApiService.finishMediaSession(State.mediaSessionId);  // Kết thúc phiên quét trên máy chủ
  if (State.selectedVideo && State.currentTabId && typeof chrome !== 'undefined') {  // Đang chọn video
    chrome.tabs?.sendMessage?.(State.currentTabId, { action: 'restoreVideoAfterCapture', id: State.selectedVideo }).catch(() => { });  // nhờ trang trả video về trạng thái cũ
  }
});

