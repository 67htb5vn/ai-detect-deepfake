/**
 * TrustLens AI — Service Worker (MV3)
 * Background process: quản lý tab events, badge, messaging
 */

const RELATION_GRAPH_BADGE_MAP = {  // Bảng: kết luận của đồ thị -> dấu hiệu trên icon tiện ích
  STRUCTURAL_CONVERGENCE: {  // Có đường liên hệ cấu trúc mạnh giữa ảnh và nút
    text: '?',  // text: chữ trên icon
    color: '#f59e0b',  // color: màu nền (vàng cam)
    title: 'TrustLens AI · Đồ thị DOM: có đường bằng chứng cấu trúc mạnh',  // title: chữ hiện khi rê chuột
  },
  BRANCH_CONVERGENCE: {  // Hai nhánh cùng có tín hiệu
    text: '?',  // text: chữ trên icon
    color: '#f59e0b',  // color: màu nền
    title: 'TrustLens AI · Hai nhánh cùng có tín hiệu; chưa thấy đường DOM ảnh–CTA',  // title: chữ hiện khi rê chuột
  },
  BRANCH_CONVERGENCE_NO_LINKED_ACTION: {  // Hai nhánh có tín hiệu nhưng không thấy nút liên kết
    text: '?',  // text: chữ trên icon
    color: '#f59e0b',  // color: màu nền
    title: 'TrustLens AI · Hai nhánh cùng có tín hiệu; chưa thấy đường DOM ảnh–CTA',  // title: chữ hiện khi rê chuột
  },
  REVIEW_RELATIONAL_SUPPORT: {  // Có liên hệ ảnh - nút, cần xem lại
    text: '?',  // text: chữ trên icon
    color: '#f59e0b',  // color: màu nền
    title: 'TrustLens AI · Đồ thị DOM: liên hệ ảnh–CTA cần được xem xét',  // title: chữ hiện khi rê chuột
  },
  SINGLE_MODALITY_SIGNAL: {  // Chỉ một nhánh có tín hiệu
    text: '?',  // text: chữ trên icon
    color: '#f59e0b',  // color: màu nền
    title: 'TrustLens AI · Chỉ một nhánh có tín hiệu',  // title: chữ hiện khi rê chuột
  },
};

function getBadgeSpecFromFusionState(state = {}) {  // Chọn dấu hiệu cho icon theo kết quả quét
  const { fusionStatus, multimodalDecision, phishingDecision } = state;  // Lấy các giá trị cần dùng
  const decision = String(multimodalDecision || '').trim();  // Kết luận của phần kết hợp
  if (!decision) {  // Chưa có kết luận kết hợp
    if (phishingDecision === 'PHISHING_SIGNAL') {  // nhưng nhánh lừa đảo có tín hiệu
      return {  // thì trả về dấu cảnh báo
        text: '?',  // chữ trên icon
        color: '#f59e0b',  // màu nền
        title: 'TrustLens AI · Nhánh Phishing ghi nhận tín hiệu rủi ro',  // chữ hiện khi rê chuột
      };
    }
    return null;  // không có gì để báo
  }
  if (decision === 'NO_CONVERGING_EVIDENCE') {  // Không thấy bằng chứng cùng hướng
    if (fusionStatus !== 'COMPLETED') return null;  // Chưa quét xong thì không báo an toàn
    return {  // Quét xong thì trả về dấu tích xanh
      text: '✓',  // chữ trên icon
      color: '#10b981',  // màu xanh lá
      title: 'TrustLens AI · Hai nhánh hoàn tất; đồ thị DOM chưa thấy tín hiệu hội tụ',  // chữ hiện khi rê chuột
    };
  }
  return RELATION_GRAPH_BADGE_MAP[decision] || null;  // Tra bảng, không có thì để trống
}

function applyBadgeSpec(tabId, spec) {  // Vẽ dấu hiệu lên icon của một tab
  if (!tabId || typeof chrome === 'undefined' || !chrome.action) return;  // Không có tab hoặc không chạy trong Chrome thì dừng
  if (!spec) {  // Không có dấu hiệu
    chrome.action.setBadgeText({ tabId, text: '' });  // xóa chữ trên icon
    if (chrome.action.setTitle) chrome.action.setTitle({ tabId, title: 'TrustLens AI' });  // đưa tiêu đề về mặc định
    return;  // dừng hàm tại đây
  }
  chrome.action.setBadgeBackgroundColor({ tabId, color: spec.color });  // Đặt màu nền
  chrome.action.setBadgeText({ tabId, text: spec.text });  // Đặt chữ
  if (chrome.action.setTitle && spec.title) {  // Có tiêu đề
    chrome.action.setTitle({ tabId, title: spec.title });  // thì đặt tiêu đề
  }
}

// ── Tab Events ───────────────────────────────────chuyển tab───────
if (typeof chrome !== 'undefined' && chrome.tabs?.onActivated) {  // Trình duyệt có hỗ trợ sự kiện chuyển tab
  chrome.tabs.onActivated.addListener(({ tabId }) => {  // Khi người dùng chuyển sang tab khác
    chrome.storage.local.get([`scan_state_${tabId}`, `result_v2_${tabId}`], (data) => {  // Đọc trạng thái và kết quả đã lưu của tab
      const scanState = data[`scan_state_${tabId}`];  // Trạng thái quét
      if (scanState?.status === 'scanning' && (Date.now() - Number(scanState.startedAt || 0)) < 120000) {  // Đang quét và chưa quá 2 phút
        applyBadgeSpec(tabId, { text: '...', color: '#256b87', title: 'TrustLens AI · Đang phân tích trang…' });  // hiện dấu ba chấm
        return;  // dừng hàm tại đây
      }
      const result = data[`result_v2_${tabId}`];  // Kết quả đã lưu
      const fusion = result?.fusion;  // Kết quả kết hợp
      const phishing = result?.phishing;  // Kết quả lừa đảo
      const heuristic = phishing?.heuristic_analysis;  // Kết quả chấm điểm theo luật
      const phishingThreat = !fusion?.multimodal_fusion?.decision && phishing && (  // Chưa có kết luận kết hợp mà nhánh lừa đảo báo
        String(phishing.classification || '').toUpperCase() === 'PHISHING'  // mô hình phân loại là lừa đảo
        || heuristic?.public_url_feed_match === true  // hoặc URL có trong danh sách công khai
        || heuristic?.risk_level === 'CRITICAL'  // hoặc điểm theo luật ở mức rất cao
      );
      const spec = getBadgeSpecFromFusionState({  // Chọn dấu hiệu phù hợp
        fusionStatus: fusion?.status,  // trạng thái kết hợp
        multimodalDecision: fusion?.multimodal_fusion?.decision,  // kết luận kết hợp
        phishingDecision: phishingThreat ? 'PHISHING_SIGNAL' : null,  // tín hiệu lừa đảo
      });
      applyBadgeSpec(tabId, spec);  // Vẽ lên icon
    });
  });
}

// ── Tab Events ───────────────────────────────────cập nhật tab: chuyển trang trên chính tab ấy───────
if (typeof chrome !== 'undefined' && chrome.tabs?.onUpdated) {  // Trình duyệt có hỗ trợ sự kiện cập nhật tab
  chrome.tabs.onUpdated.addListener((tabId, changeInfo) => {  // Khi tab tải trang
    if (changeInfo.status === 'loading') {  // Bắt đầu tải trang mới
      applyBadgeSpec(tabId, null);  // xóa dấu hiệu cũ
      // Xoá cache khi navigate sang trang mới
      chrome.storage.local.remove([`result_${tabId}`, `result_v2_${tabId}`, `media_scan_v2_${tabId}`, `scan_state_${tabId}`]);  // xóa kết quả của trang cũ
    }
  });
}

function swBranchResponse(fusion, branchName) {  // Lấy kết quả một nhánh từ phản hồi của máy chủ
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

function swRedactPhishing(result) {  // Bỏ thông tin riêng tư trước khi lưu
  if (!result || typeof result !== 'object') return result;  // Không có dữ liệu thì trả lại nguyên
  const copy = JSON.parse(JSON.stringify(result));  // Chép ra bản mới
  if (copy.content_analysis) delete copy.content_analysis.title;  // Xóa tiêu đề trang
  return copy;  // Trả về bản đã xóa
}

function swSyncWarningBanner(tabId, pageUrl, phishingResult = null, fusionResult = null, threshold = 70) {  // Hiện hoặc ẩn dải cảnh báo trên trang
  if (!tabId || typeof chrome === 'undefined' || !chrome.tabs?.sendMessage) return;  // Không gửi được tin cho tab thì dừng
  const decision = fusionResult?.status === 'COMPLETED' ? String(fusionResult?.multimodal_fusion?.decision || '') : '';  // Kết luận kết hợp, chỉ khi đã quét xong
  const heuristic = phishingResult?.heuristic_analysis;  // Kết quả theo luật
  const calibrated = ['CALIBRATED_RISK_SCORE', 'CALIBRATED_PROBABILITY'].includes(phishingResult?.score_type);  // Điểm đã được hiệu chỉnh chưa
  const phCalibratedDanger = phishingResult?.status === 'COMPLETED' && calibrated  // Mô hình báo nguy hiểm: đã quét xong và có điểm hiệu chỉnh
    && String(phishingResult?.classification || '').toUpperCase() === 'PHISHING'  // phân loại là lừa đảo
    && Number.isFinite(Number(phishingResult?.overall_score))  // điểm là số hợp lệ
    && Number(phishingResult.overall_score) >= Number(threshold || 70);  // điểm vượt ngưỡng cảnh báo
  const feedHit = heuristic?.public_url_feed_match === true;  // URL có trong danh sách lừa đảo công khai
  const heuristicCritical = heuristic?.risk_level === 'CRITICAL';  // Điểm theo luật ở mức rất cao
  if (decision === 'STRUCTURAL_CONVERGENCE' || phCalibratedDanger || feedHit || heuristicCritical) {  // Có một trong các dấu hiệu trên
    const level = (feedHit || phCalibratedDanger || heuristicCritical) ? 'danger' : 'warning';  // Chọn mức đỏ hoặc vàng
    const title = decision === 'STRUCTURAL_CONVERGENCE'  // Chọn tiêu đề
      ? 'Hội tụ cấu trúc (đồ thị DOM)'  // khi đồ thị thấy liên hệ mạnh
      : (feedHit ? 'URL khớp nguồn phishing công khai' : 'Cảnh báo nghi ngờ lừa đảo');  // khi URL có trong danh sách hoặc bị nghi ngờ
    const summary = decision === 'STRUCTURAL_CONVERGENCE'  // Chọn nội dung
      ? 'Đồ thị ghi nhận liên kết cấu trúc mạnh giữa ảnh có dấu hiệu giả mạo và nút/biểu mẫu nhạy cảm trên trang nghi ngờ lừa đảo.'  // khi đồ thị thấy liên hệ mạnh
      : (phishingResult?.recommendation || 'Hãy thận trọng khi nhập thông tin trên trang này.');  // còn lại dùng lời khuyên của nhánh lừa đảo
    chrome.tabs.sendMessage(tabId, { action: 'showWarningBanner', level, title, summary, url: pageUrl }).catch(() => {});  // Gửi lệnh hiện cảnh báo, lỗi thì bỏ qua
  } else {  // Không có dấu hiệu
    chrome.tabs.sendMessage(tabId, { action: 'hideWarningBanner' }).catch(() => {});  // gửi lệnh ẩn cảnh báo
  }
}

async function handleBackgroundScan(msg) {  // Quét ở chế độ nền, popup đóng vẫn chạy tiếp
  const { tabId, mode, endpoint, payload, storedUrl, urlMetrics, mediaMeta, threshold } = msg;  // Lấy các thông tin popup gửi sang
  if (!tabId || !endpoint || !payload) throw new Error('Thiếu thông tin để quét nền.');  // Thiếu thông tin thì báo lỗi
  const scanKey = `scan_state_${tabId}`;  // Tên khóa lưu trạng thái
  const resultKey = `result_v2_${tabId}`;  // Tên khóa lưu kết quả
  await chrome.storage.local.set({  // Lưu trạng thái đang quét
    [scanKey]: {  // theo tab
      status: 'scanning',  // status: đang quét
      mode,  // mode: chế độ quét
      url: storedUrl,  // url: địa chỉ trang
      url_metrics: urlMetrics,  // url_metrics: số đo của URL
      stageText: mode === 'phishing' ? 'Đang phân tích địa chỉ & nội dung trang…' : 'Đang phân tích trang web & ảnh/video…',  // stageText: chữ hiện cho người dùng
      startedAt: Date.now(),  // startedAt: thời điểm bắt đầu
    },
  });
  applyBadgeSpec(tabId, { text: '...', color: '#256b87', title: 'TrustLens AI · Đang phân tích trang…' });  // Hiện dấu ba chấm trên icon

  try {  // Thử chạy
    const controller = new AbortController();  // Bộ điều khiển để hủy yêu cầu
    const timer = setTimeout(() => controller.abort(), 65000);  // Tự hủy sau 65 giây
    let res;  // Phản hồi của máy chủ
    try {  // Thử chạy
      res = await fetch(endpoint, {  // Gửi yêu cầu tới backend
        method: 'POST',  // gửi dữ liệu bằng POST
        headers: { 'Content-Type': 'application/json' },  // dữ liệu dạng JSON
        body: JSON.stringify(payload),  // nội dung gửi đi
        signal: controller.signal,  // tín hiệu để hủy
      });
    } finally {  // Dù thành công hay lỗi vẫn chạy
      clearTimeout(timer);  // Hủy bộ hẹn giờ
    }
    if (!res.ok) {  // Máy chủ báo lỗi
      const err = await res.json().catch(() => ({}));  // đọc nội dung lỗi
      throw new Error(err.detail || `Lỗi HTTP ${res.status}`);  // báo lỗi ra ngoài
    }
    const data = await res.json();  // Đọc kết quả
    const existing = await chrome.storage.local.get(resultKey);  // Đọc kết quả đã lưu trước đó
    const prev = existing[resultKey] || {};  // không có thì để trống
    let nextResult;  // Kết quả sẽ lưu
    let phishingResult;  // Kết quả lừa đảo
    let fusionResult = null;  // Kết quả kết hợp
    if (mode === 'full') {  // Quét đầy đủ
      const deepfakeResult = swBranchResponse(data, 'deepfake');  // lấy kết quả deepfake
      phishingResult = swBranchResponse(data, 'phishing');  // lấy kết quả lừa đảo
      fusionResult = data;  // kết quả kết hợp là toàn bộ phản hồi
      const storedPhishing = swRedactPhishing(phishingResult);  // bỏ thông tin riêng tư
      const storedFusion = JSON.parse(JSON.stringify(fusionResult));  // chép kết quả kết hợp ra bản mới
      if (storedFusion?.phishing?.result?.metadata?.response) {  // bên trong có kết quả lừa đảo đầy đủ
        storedFusion.phishing.result.metadata.response = storedPhishing;  // thì thay bằng bản đã bỏ thông tin riêng tư
      }
      nextResult = {  // Gom kết quả để lưu
        deepfake: deepfakeResult,  // kết quả deepfake
        phishing: storedPhishing,  // kết quả lừa đảo
        fusion: storedFusion,  // kết quả kết hợp
        media_meta: mediaMeta || [],  // thông tin ảnh/video
        url: storedUrl,  // địa chỉ trang
        url_metrics: urlMetrics,  // số đo của URL
        ts: Date.now(),  // thời điểm lưu
      };
    } else {  // Chỉ quét lừa đảo
      phishingResult = data;  // lấy thẳng phản hồi
      nextResult = {  // gom kết quả để lưu
        deepfake: prev.deepfake || null,  // giữ kết quả deepfake cũ
        phishing: swRedactPhishing(phishingResult),  // kết quả lừa đảo mới
        fusion: null,  // không có kết quả kết hợp
        media_meta: prev.media_meta || mediaMeta || [],  // thông tin ảnh/video
        url: storedUrl,  // địa chỉ trang
        url_metrics: urlMetrics,  // số đo của URL
        ts: Date.now(),  // thời điểm lưu
      };
    }
    await chrome.storage.local.set({ [resultKey]: nextResult });  // Lưu kết quả
    await chrome.storage.local.remove(scanKey);  // Xóa trạng thái đang quét

    const heuristic = phishingResult?.heuristic_analysis;  // Kết quả theo luật
    const phishingThreat = !fusionResult && phishingResult && (  // Nhánh lừa đảo có báo không
      String(phishingResult.classification || '').toUpperCase() === 'PHISHING'  // mô hình phân loại là lừa đảo
      || heuristic?.public_url_feed_match === true  // hoặc URL có trong danh sách công khai
      || heuristic?.risk_level === 'CRITICAL'  // hoặc điểm theo luật ở mức rất cao
    );
    applyBadgeSpec(tabId, getBadgeSpecFromFusionState({  // Vẽ dấu hiệu lên icon
      fusionStatus: fusionResult?.status,  // trạng thái kết hợp
      multimodalDecision: fusionResult?.multimodal_fusion?.decision,  // kết luận kết hợp
      phishingDecision: phishingThreat ? 'PHISHING_SIGNAL' : null,  // tín hiệu lừa đảo
    }));
    swSyncWarningBanner(tabId, storedUrl, phishingResult, fusionResult, threshold);  // Hiện hoặc ẩn dải cảnh báo trên trang
    return { ok: true, result: nextResult };  // Báo thành công
  } catch (error) {  // Nếu có lỗi
    const message = error?.name === 'AbortError'  // Chọn lời báo lỗi
      ? 'Hết thời gian chờ (65 giây). Kiểm tra lại kết nối dịch vụ phân tích.'  // khi quá thời gian chờ
      : (error?.message || 'Quét trang thất bại.');  // khi gặp lỗi khác
    await chrome.storage.local.set({  // Lưu trạng thái lỗi
      [scanKey]: {  // theo tab
        status: 'error',  // status: lỗi
        mode,  // mode: chế độ quét
        url: storedUrl,  // url: địa chỉ trang
        url_metrics: urlMetrics,  // url_metrics: số đo của URL
        error: message,  // error: nội dung lỗi
        ts: Date.now(),  // ts: thời điểm lỗi
      },
    });
    applyBadgeSpec(tabId, { text: '!', color: '#c33d4b', title: `TrustLens AI · Lỗi: ${message}` });  // Hiện dấu chấm than đỏ
    return { ok: false, error: message };  // Báo thất bại
  }
}

// ── Message Handler ─────────────────────────────────────
if (typeof chrome !== 'undefined' && chrome.runtime?.onMessage) {  // Đang chạy trong tiện ích
  chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {  // Nhận tin nhắn từ popup
    if (msg.action === 'scanComplete') {  // Popup báo đã quét xong
      applyBadgeSpec(msg.tabId, getBadgeSpecFromFusionState(msg));  // cập nhật icon
      sendResponse({ ok: true });  // trả lời đã nhận
      return false;  // không cần chờ thêm
    }
    if (msg.action === 'runBackgroundScan') {  // Popup yêu cầu quét nền
      handleBackgroundScan(msg)  // bắt đầu quét
        .then(res => sendResponse(res))  // xong thì gửi kết quả về
        .catch(err => sendResponse({ ok: false, error: err?.message || 'Lỗi không xác định.' }));  // lỗi thì gửi thông báo lỗi
      return true;  // giữ kết nối để trả lời sau
    }
    return false;  // Tin nhắn khác thì bỏ qua
  });
}

if (typeof module !== 'undefined' && module.exports) {  // Khi chạy trong Node (để kiểm thử)
  module.exports = { getBadgeSpecFromFusionState };  // cho phép dùng hàm này từ bên ngoài
}
