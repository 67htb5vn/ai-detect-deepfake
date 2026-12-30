/**
 * AI Web — Content Script
 * Thu thập thông tin từ trang web để gửi lên Backend
 * Chạy trong context của trang web (isolated world)
 */

const GENERIC_ALT_LABELS = new Set([  // Các chữ mô tả ảnh quá chung chung, không có ích
  'img', 'image', 'photo', 'picture', 'pic', 'avatar', 'icon',  // tên chung tiếng Anh
  'logo', 'banner', 'thumb', 'thumbnail', 'untitled', 'none',  // tên chung tiếng Anh
  'ảnh', 'hình', 'hình ảnh', 'biểu tượng',  // tên chung tiếng Việt
]);

function isMeaningfulAltText(text) {  // Kiểm tra mô tả ảnh có ý nghĩa không
  const cleaned = String(text || '').replace(/\s+/g, ' ').trim();  // Gộp khoảng trắng thừa
  const compact = cleaned.replace(/[\W_]+/g, '');  // Bỏ ký tự đặc biệt
  if (compact.length < 3) return false;  // Quá ngắn thì coi là không có nghĩa
  return !GENERIC_ALT_LABELS.has(cleaned.toLowerCase());  // Không nằm trong danh sách chung chung là có nghĩa
}

function extractMediaLabel(el) {  // Tìm tên cho ảnh hoặc video
  if (!el) return '';  // Không có phần tử thì trả về rỗng
  const candidates = [  // Các nơi có thể chứa tên
    el.getAttribute?.('alt'),  // mô tả ảnh
    el.getAttribute?.('aria-label'),  // nhãn hỗ trợ
    el.getAttribute?.('title'),  // tiêu đề
    el.dataset?.title,  // dữ liệu data-title
    el.closest?.('figure')?.querySelector?.('figcaption')?.innerText,  // chú thích của khung ảnh
  ];
  for (const raw of candidates) {  // Duyệt từng nơi
    const cleaned = String(raw || '').replace(/\s+/g, ' ').trim();  // Gộp khoảng trắng thừa
    if (cleaned && !/^(?:https?:)?\/\//i.test(cleaned)) return cleaned.slice(0, 120);  // Có chữ và không phải đường link thì dùng, tối đa 120 ký tự
  }
  return '';  // trả về chuỗi rỗng
}

// ── Thu thập Media Items ────────────────────────────────
function collectMediaItems() {  // Thu thập ảnh và video trên trang
  const media = [];  // Danh sách kết quả
  const seenImages = new Set();  // Các ảnh đã gặp

  // Thu thập Images
  document.querySelectorAll('img').forEach((img, i) => {  // Duyệt từng ảnh
    const width = img.naturalWidth || img.width;  // Chiều rộng thật
    const height = img.naturalHeight || img.height;  // Chiều cao thật
    if (width > 48 && height > 48 && (img.currentSrc || img.src)) {  // Bỏ ảnh quá nhỏ và ảnh không có địa chỉ
      let imageUrl = img.currentSrc || img.src;  // Địa chỉ ảnh
      try {  // Thử chạy
        const normalized = new URL(imageUrl, document.baseURI);  // Ghép thành URL đầy đủ
        normalized.hash = '';  // Bỏ phần sau dấu #
        imageUrl = normalized.href;  // Lưu địa chỉ đã chuẩn hóa
      } catch { /* Keep unusual page URL formats as reported by the DOM. */ }  // URL lạ thì giữ nguyên
      if (seenImages.has(imageUrl)) return;  // Ảnh đã gặp thì bỏ qua
      seenImages.add(imageUrl);  // Ghi nhớ ảnh này
      const figure = img.closest('figure');  // Khung ảnh chứa ảnh
      const rawSemantic = img.closest('figure, li, [role="listitem"], form, [role="dialog"]');  // Khối nội dung gần nhất chứa ảnh
      const semanticContainer = rawSemantic && !rawSemantic.closest('nav') ? rawSemantic : null;  // Bỏ qua nếu nằm trong thanh menu
      const container = semanticContainer || img.parentElement;  // Không có khối thì dùng thẻ cha
      const caption = figure?.querySelector('figcaption')?.textContent?.trim() || '';  // Chú thích ảnh
      const rawAlt = (img.alt || '').trim();  // Mô tả ảnh gốc
      const altText = isMeaningfulAltText(rawAlt) ? rawAlt : '';  // Chỉ giữ mô tả có ý nghĩa
      const nearby = container?.querySelector('h1, h2, h3, p')?.textContent?.trim() || '';  // Chữ gần ảnh
      const contextSource = caption ? 'FIGCAPTION' : altText ? 'ALT' : nearby ? 'NEARBY_TEXT' : 'NONE';  // Ghi rõ chữ lấy từ đâu
      const directAction = img.closest('a, button, input[type="submit"], [role="button"]');  // Ảnh có nằm trong link hoặc nút không
      const actionSelector = 'a[href], button, input[type="submit"], [role="button"]';  // Các loại nút và link cần tìm
      const actionCandidates = [  // Các nút liên quan tới ảnh
        ...(directAction ? [directAction] : []),  // nút chứa ảnh
        ...(container ? Array.from(container.querySelectorAll(actionSelector)).slice(0, 6) : []),  // tối đa 6 nút trong cùng khối
      ];
      const actionText = [...new Set(actionCandidates.map(action =>  // Chữ trên các nút, bỏ trùng
        (action.textContent || action.getAttribute('aria-label') || action.value || action.title || '').trim()  // lấy chữ, nhãn hoặc giá trị của nút
      ).filter(Boolean))].join(' | ').slice(0, 400);  // nối lại, tối đa 400 ký tự
      const action = directAction || actionCandidates[0] || null;  // Nút chính
      const domRelation = directAction  // Mức liên hệ giữa ảnh và nút
        ? 'DIRECT_IMAGE_ACTION'  // ảnh nằm trong nút
        : semanticContainer && action && semanticContainer.contains(action)  // cùng một khối nội dung
          ? 'SAME_SEMANTIC_CONTAINER'  // cùng khối
          : container && action && container !== document.body && container.contains(action)  // cùng thẻ cha
            ? 'SAME_PARENT'  // cùng thẻ cha
            : 'NONE';  // không liên hệ
      const containerTag = semanticContainer  // Loại khối chứa ảnh
        ? (semanticContainer.getAttribute('role') || semanticContainer.tagName.toLowerCase())  // tên vai trò hoặc tên thẻ
        : (img.parentElement?.tagName.toLowerCase() || 'none');  // không có khối thì lấy tên thẻ cha
      media.push({  // Lưu ảnh vào danh sách
        id: `img_${i}`,  // id: mã ảnh
        src: imageUrl,  // src: địa chỉ ảnh
        thumbnail: imageUrl,  // thumbnail: ảnh nhỏ
        type: 'image',  // type: loại
        width: img.naturalWidth || width,  // width: chiều rộng
        height: img.naturalHeight || height,  // height: chiều cao
        alt: extractMediaLabel(img),  // alt: tên ảnh
        context_text: (caption || altText || nearby).slice(0, 240),  // context_text: chữ đi kèm, tối đa 240 ký tự
        context_source: contextSource,  // context_source: chữ lấy từ đâu
        action_text: actionText,  // action_text: chữ trên nút
        dom_relation: domRelation,  // dom_relation: mức liên hệ với nút
        dom_container_type: containerTag,  // dom_container_type: loại khối chứa ảnh
        direct_action_link: Boolean(directAction),  // direct_action_link: ảnh có nằm trong nút không
        same_action_container: domRelation !== 'NONE',  // same_action_container: ảnh có liên hệ với nút không
        loaded: img.complete && img.naturalWidth > 0,  // loaded: ảnh đã tải xong chưa
      });
    }
  });

  // Thu thập Videos
  document.querySelectorAll('video').forEach((vid, i) => {  // Duyệt từng video
    const vidId = `vid_${i}`;  // Mã video
    vid.dataset.aiwebVidId = vidId;  // Gắn mã vào thẻ video để tìm lại sau
    const sources = Array.from(vid.querySelectorAll('source')).map(source => source.src).filter(Boolean);  // Các địa chỉ trong thẻ source
    media.push({  // Lưu video vào danh sách
      id: vidId,  // id: mã video
      src: vid.currentSrc || vid.src || sources[0] || '',  // src: địa chỉ video
      thumbnail: vid.poster || '',  // thumbnail: ảnh bìa
      title: extractMediaLabel(vid),  // title: tên video
      type: 'video',  // type: loại
      duration: Number.isFinite(vid.duration) ? vid.duration : null,  // duration: thời lượng
      sources,  // sources: các địa chỉ khác
    });
  });

  // Thu thập iframe videos (YouTube, etc.)
  document.querySelectorAll('iframe').forEach((frame, i) => {  // Duyệt từng khung nhúng
    const src = frame.src || '';  // Địa chỉ khung
    if (src.includes('youtube.com') || src.includes('youtu.be') || src.includes('vimeo.com')) {  // Là YouTube hoặc Vimeo
      media.push({  // Lưu vào danh sách
        id: `iframe_${i}`,  // id: mã khung
        src,  // src: địa chỉ
        title: extractMediaLabel(frame),  // title: tên video
        type: 'video_embed',  // type: video nhúng
      });
    }
  });

  // Keep discovery complete; scan limits are enforced separately at selection
  // and again by the backend.
  return media;  // Trả về danh sách
}

const videoScanSessions = new Map();  // Ghi nhớ trạng thái video trước khi quét

function getVideoById(id) {  // Tìm video theo mã
  if (!id) return null;  // Không có mã thì trả về rỗng
  const videos = Array.from(document.querySelectorAll('video'));  // Tất cả video trên trang
  const tagged = videos.find(video => video.dataset?.aiwebVidId === id);  // Tìm video đã gắn mã
  if (tagged) return tagged;  // Có thì trả về
  const match = /^vid_(\d+)$/.exec(id || '');  // Không có thì lấy số thứ tự từ mã
  return match ? videos[Number(match[1])] || null : null;  // rồi tìm theo thứ tự
}

function waitForSeek(video) {  // Đợi video tua xong
  if (!video.seeking) return Promise.resolve();  // Không đang tua thì xong ngay
  return new Promise((resolve, reject) => {  // Tạo lời hứa, chờ kết quả
    const timeout = setTimeout(() => finish(new Error('Video seek timed out')), 5000);  // Quá 5 giây thì báo lỗi
    const finish = error => {  // Hàm kết thúc
      clearTimeout(timeout);  // hủy bộ hẹn giờ
      video.removeEventListener('seeked', onSeeked);  // bỏ theo dõi sự kiện tua xong
      video.removeEventListener('error', onError);  // bỏ theo dõi sự kiện lỗi
      error ? reject(error) : resolve();  // có lỗi thì báo lỗi, không thì xong
    };
    const onSeeked = () => finish();  // Khi tua xong
    const onError = () => finish(new Error('Video không thể giải mã tại thời điểm này'));  // Khi video lỗi
    video.addEventListener('seeked', onSeeked, { once: true });  // Theo dõi sự kiện tua xong
    video.addEventListener('error', onError, { once: true });  // Theo dõi sự kiện lỗi
  });
}

async function seekVideoForCapture(id, timestamp, segmentStart, segmentEnd) {  // Tua video tới thời điểm cần chụp
  const video = getVideoById(id);  // Tìm video
  if (!video || !Number.isFinite(video.duration)) {  // Không có video hoặc không rõ thời lượng
    throw new Error('Video chưa sẵn sàng hoặc không xác định được thời lượng.');  // báo lỗi
  }
  if (!videoScanSessions.has(id)) {  // Lần đầu quét video này
    const session = { currentTime: video.currentTime, wasPlaying: !video.paused, restoreTimer: null };  // ghi nhớ vị trí và trạng thái phát
    session.restoreTimer = setTimeout(() => restoreVideoAfterCapture(id), 5 * 60 * 1000);  // tự khôi phục sau 5 phút
    videoScanSessions.set(id, session);  // lưu lại
    video.pause();  // tạm dừng video
  }
  video.currentTime = Math.min(Math.max(0, timestamp), Math.max(0, video.duration - 0.05));  // Tua tới thời điểm, không vượt quá cuối video
  await waitForSeek(video);  // Đợi tua xong
  if (video.readyState < 2) {  // Chưa có khung hình
    await new Promise((resolve, reject) => {  // thì đợi video tải
      const timeout = setTimeout(() => finish(new Error('Video chưa tải frame để chụp.')), 5000);  // quá 5 giây thì báo lỗi
      const finish = error => {  // hàm kết thúc
        clearTimeout(timeout);  // hủy bộ hẹn giờ
        video.removeEventListener('loadeddata', onLoaded);  // bỏ theo dõi sự kiện tải
        video.removeEventListener('error', onError);  // bỏ theo dõi sự kiện lỗi
        error ? reject(error) : resolve();  // có lỗi thì báo lỗi, không thì xong
      };
      const onLoaded = () => finish();  // Khi tải xong
      const onError = () => finish(new Error('Video không thể giải mã tại thời điểm này'));  // Khi video lỗi
      video.addEventListener('loadeddata', onLoaded, { once: true });  // Theo dõi sự kiện tải
      video.addEventListener('error', onError, { once: true });  // Theo dõi sự kiện lỗi
    });
  }

  if (video.currentTime < segmentStart || video.currentTime > segmentEnd) {  // Tua sai đoạn đã chọn
    throw new Error('Không thể tua chính xác tới frame nằm trong đoạn đã chọn.');  // báo lỗi
  }
  const rect = video.getBoundingClientRect();  // Vị trí video trên màn hình
  if (!rect.width || !rect.height) throw new Error('Video không hiển thị trong vùng nhìn thấy.');  // Video không hiện ra thì báo lỗi
  return {  // Trả về kết quả
    rect: { x: rect.x, y: rect.y, width: rect.width, height: rect.height },  // vị trí và kích thước video
    viewportWidth: window.innerWidth,  // chiều rộng cửa sổ
    viewportHeight: window.innerHeight,  // chiều cao cửa sổ
    timestampSeconds: video.currentTime,  // thời điểm hiện tại của video
  };
}

async function captureVideoFrameForAnalysis(id, timestamp, segmentStart, segmentEnd) {  // Chụp một khung hình để phân tích
  const position = await seekVideoForCapture(id, timestamp, segmentStart, segmentEnd);  // Tua tới thời điểm cần chụp
  const video = getVideoById(id);  // Tìm video
  if (!video || video.videoWidth < 2 || video.videoHeight < 2) {  // Chưa có khung hình
    throw new Error('Video chưa có frame giải mã được.');  // báo lỗi
  }
  const style = getComputedStyle(video);  // Kiểu hiển thị của video
  const rect = video.getBoundingClientRect();  // Vị trí video
  const visible = style.display !== 'none' && style.visibility !== 'hidden'  // Video có đang hiện không
    && Number(style.opacity || 1) > 0 && rect.width > 1 && rect.height > 1  // không trong suốt và có kích thước
    && rect.right > 0 && rect.bottom > 0  // không nằm hẳn ngoài mép trái/trên
    && rect.left < window.innerWidth && rect.top < window.innerHeight;  // không nằm hẳn ngoài mép phải/dưới
  if (!visible) throw new Error('Video đang ẩn hoặc nằm ngoài vùng nhìn thấy.');  // Đang ẩn thì báo lỗi

  const scale = Math.min(1, 1280 / video.videoWidth, 720 / video.videoHeight);  // Tỉ lệ thu nhỏ, tối đa 1280x720
  const canvas = document.createElement('canvas');  // Tạo khung vẽ
  canvas.width = Math.max(1, Math.round(video.videoWidth * scale));  // Chiều rộng khung vẽ
  canvas.height = Math.max(1, Math.round(video.videoHeight * scale));  // Chiều cao khung vẽ
  const context = canvas.getContext('2d', { willReadFrequently: true });  // Lấy công cụ vẽ 2D
  if (!context) throw new Error('Không tạo được bộ đệm để đọc frame video.');  // Không tạo được thì báo lỗi

  let blob;  // Dữ liệu ảnh
  try {  // Thử chạy
    context.drawImage(video, 0, 0, canvas.width, canvas.height);  // Vẽ khung hình lên
    blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.82));  // Đổi sang JPEG, chất lượng 82%
  } catch (error) {  // Nếu có lỗi
    throw new Error('Trình duyệt chặn đọc frame video (có thể do CORS/DRM): ' + error.message);  // trình duyệt chặn đọc video
  }
  if (!blob) throw new Error('Không mã hóa được frame video (có thể do CORS/DRM).');  // Không đổi được thì báo lỗi
  const dataUrl = await new Promise((resolve, reject) => {  // Đổi ảnh sang chuỗi data URL
    const reader = new FileReader();  // Bộ đọc file
    reader.onload = () => resolve(reader.result);  // Đọc xong thì trả kết quả
    reader.onerror = () => reject(new Error('Không thể đọc frame video đã chụp.'));  // Đọc lỗi thì báo lỗi
    reader.readAsDataURL(blob);  // Bắt đầu đọc
  });
  return {  // Trả về kết quả
    ok: true,  // ok: thành công
    data_url: dataUrl,  // data_url: dữ liệu ảnh
    timestampSeconds: position.timestampSeconds,  // timestampSeconds: thời điểm chụp
    width: canvas.width,  // width: chiều rộng ảnh
    height: canvas.height,  // height: chiều cao ảnh
  };
}

async function restoreVideoAfterCapture(id) {  // Trả video về trạng thái ban đầu
  const session = videoScanSessions.get(id);  // Trạng thái đã ghi nhớ
  const video = getVideoById(id);  // Tìm video
  videoScanSessions.delete(id);  // Xóa trạng thái đã nhớ
  if (session?.restoreTimer) clearTimeout(session.restoreTimer);  // Hủy bộ hẹn giờ
  if (!session || !video) return;  // Thiếu thông tin thì dừng
  try {  // Thử chạy
    video.currentTime = Math.min(session.currentTime, Math.max(0, video.duration - 0.05));  // Tua về vị trí cũ
    await waitForSeek(video);  // Đợi tua xong
    if (session.wasPlaying) await video.play();  // Trước đó đang phát thì phát tiếp
  } catch { /* Preserve the page even if the source stops responding. */ }  // Lỗi thì bỏ qua để không ảnh hưởng trang
}

function readVideoMetadata(id) {  // Đọc thông tin video
  const video = getVideoById(id);  // Tìm video
  if (!video) return null;  // Không có thì trả về rỗng
  return {  // Trả về kết quả
    duration: Number.isFinite(video.duration) ? video.duration : null,  // duration: thời lượng
    thumbnail: video.poster || '',  // thumbnail: ảnh bìa
    title: extractMediaLabel(video),  // title: tên video
    src: video.currentSrc || video.src || Array.from(video.querySelectorAll('source')).map(source => source.src).find(Boolean) || '',  // src: địa chỉ video
    width: video.videoWidth,  // width: chiều rộng
    height: video.videoHeight,  // height: chiều cao
    ready: video.readyState >= 2,  // ready: đã có khung hình chưa
  };
}

// ── Thu thập DOM Features (Phishing signals) ────────────
function collectDomFeatures() {  // Thu thập đặc điểm của trang để tìm dấu hiệu lừa đảo
  const visibleText = (() => {  // Lấy chữ người dùng nhìn thấy
    if (!document.body) return '';  // Không có nội dung thì trả về rỗng
    const safeBody = document.body.cloneNode(true);  // Chép nội dung ra bản khác
    safeBody.querySelectorAll('input, textarea, select, option').forEach(control => control.remove());  // Xóa các ô nhập để không lấy dữ liệu người dùng
    return safeBody.innerText || '';  // Lấy chữ
  })();
  return {  // Trả về kết quả
    // Form analysis
    forms: Array.from(document.querySelectorAll('form')).slice(0, 20).map(f => ({  // forms: tối đa 20 form
      action: (() => { try { const url = new URL(f.action || location.href); url.username = ''; url.password = ''; url.pathname = '/'; url.search = ''; url.hash = ''; return url.href.slice(0, 512); } catch { return ''; } })(),  // action: nơi form gửi tới, đã bỏ thông tin riêng tư
      has_password: !!f.querySelector('input[type="password"]'),  // has_password: có ô mật khẩu
      has_email: !!f.querySelector('input[type="email"], input[autocomplete="email"]'),  // has_email: có ô email
      has_payment_field: !!f.querySelector('input[autocomplete^="cc-"], input[type="month"]'),  // has_payment_field: có ô thẻ thanh toán
      has_sensitive_field: !!f.querySelector('input[type="password"], input[type="email"], input[type="tel"], input[autocomplete^="cc-"]'),  // has_sensitive_field: có ô nhạy cảm
      has_hidden: !!f.querySelector('input[type="hidden"]'),  // has_hidden: có ô ẩn
      inputs: f.querySelectorAll('input').length,  // inputs: số ô nhập
    })),

    // External links
    external_links: Array.from(document.querySelectorAll('a[href]')).filter(a => {  // external_links: số link ra ngoài
      try { return new URL(a.href).hostname !== window.location.hostname; } catch { return false; }  // khác tên miền của trang
    }).length,  // đếm số lượng

    // Page text features
    page_text: visibleText.slice(0, 20000),  // page_text: chữ trên trang, tối đa 20000 ký tự
    links: Array.from(document.querySelectorAll('a[href]')).slice(0, 30).map(a => {  // links: tối đa 30 link đầu
      try {  // Thử chạy
        const url = new URL(a.href);  // Đọc địa chỉ
        const queryParameterCount = url.search ? url.search.slice(1).split('&').filter(Boolean).length : 0;  // Số tham số trong URL
        const pathLength = url.pathname.length;  // Độ dài đường dẫn
        const pathDepth = url.pathname.split('/').filter(Boolean).length;  // Số cấp thư mục
        url.username = '';  // Xóa tên tài khoản
        url.password = '';  // Xóa mật khẩu
        url.pathname = '/';  // Xóa đường dẫn
        url.search = '';  // Xóa tham số
        url.hash = '';  // Xóa phần sau dấu #
        return {  // Trả về kết quả
          href: url.href.slice(0, 512), query_parameter_count: queryParameterCount,  // địa chỉ và số tham số
          path_length: pathLength, path_depth: pathDepth,  // độ dài và số cấp đường dẫn
          text: (a.innerText || a.getAttribute('aria-label') || '').trim().slice(0, 120),  // chữ trên link
          rel: (a.rel || '').slice(0, 80), target: (a.target || '').slice(0, 40)  // thuộc tính rel và target
        };
      } catch { return null; }  // Link lỗi thì bỏ qua
    }).filter(Boolean),  // Bỏ các mục rỗng
    external_form_count: Array.from(document.querySelectorAll('form[action]')).filter(form => {  // external_form_count: số form gửi ra ngoài
      try { return new URL(form.action, location.href).hostname !== location.hostname; } catch { return false; }  // khác tên miền của trang
    }).length,  // đếm số lượng

    // Meta refresh is passive DOM metadata. No destination is followed by the collector.
    meta_refresh_count: Math.min(50, document.querySelectorAll('meta[http-equiv="refresh" i]').length),  // meta_refresh_count: số lệnh tự chuyển trang
    meta_refresh_targets: Array.from(document.querySelectorAll('meta[http-equiv="refresh" i]')).slice(0, 10).map(meta => {  // meta_refresh_targets: nơi sẽ chuyển tới
      const content = (meta.getAttribute('content') || '').slice(0, 1000);  // Nội dung lệnh
      const match = /(?:^|;)\s*url\s*=\s*['"]?([^'";]+)['"]?/i.exec(content);  // Tìm địa chỉ trong lệnh
      try {  // Thử chạy
        const url = new URL(match ? match[1].trim() : location.href, location.href);  // Ghép thành URL đầy đủ
        url.username = '';  // Xóa tên tài khoản
        url.password = '';  // Xóa mật khẩu
        url.pathname = '/';  // Xóa đường dẫn
        url.search = '';  // Xóa tham số
        url.hash = '';  // Xóa phần sau dấu #
        return url.href.slice(0, 512);  // Trả về địa chỉ
      } catch { return ''; }  // Lỗi thì trả về rỗng
    }).filter(Boolean),  // Bỏ các mục rỗng

    // Meta info
    title: document.title,  // title: tiêu đề trang
    has_favicon: !!document.querySelector('link[rel*="icon"]'),  // has_favicon: có biểu tượng trang không
    scripts_count: document.querySelectorAll('script').length,  // scripts_count: số script
    iframes_count: document.querySelectorAll('iframe').length,  // iframes_count: số khung nhúng
    redirect_count: null,  // redirect_count: không đo được
    popup_count: null,  // popup_count: không đo được

    // Suspicious keywords in visible text
    suspicious_keywords: ['login', 'verify', 'confirm', 'account', 'password', 'bank', 'urgent', 'suspended']  // suspicious_keywords: các từ hay gặp ở trang lừa đảo
      .filter(kw => visibleText.toLowerCase().includes(kw)),  // chỉ giữ từ có trên trang
  };
}

function collectSanitizedHtmlSnapshot() {  // Chụp HTML của trang, đã bỏ thông tin riêng tư
  if (!document.documentElement) return '';  // Trang trống thì trả về rỗng
  const copy = document.documentElement.cloneNode(true);  // Chép HTML ra bản khác
  copy.querySelectorAll('script, style, noscript, template').forEach(node => {  // Duyệt các thẻ script và style
    if (node.matches('script[src]')) node.textContent = '';  // Script ngoài: chỉ giữ địa chỉ
    else node.remove();  // còn lại thì xóa
  });
  copy.querySelectorAll('input, textarea, select, option').forEach(node => {  // Duyệt các ô nhập
    node.removeAttribute('value');  // Xóa giá trị đã điền
    node.removeAttribute('checked');  // Xóa trạng thái đánh dấu
    node.removeAttribute('selected');  // Xóa trạng thái đã chọn
    node.removeAttribute('name');  // Xóa tên ô
    if (node.matches('textarea, option')) node.textContent = '';  // Xóa chữ bên trong
  });
  copy.querySelectorAll('*').forEach(node => {  // Duyệt mọi thẻ
    for (const attribute of [...node.attributes]) {  // Duyệt từng thuộc tính
      if (/^on/i.test(attribute.name) || /^data-/i.test(attribute.name)) node.removeAttribute(attribute.name);  // Xóa thuộc tính sự kiện và data-
    }
    for (const attribute of ['href', 'src', 'action', 'poster']) {  // Duyệt các thuộc tính chứa địa chỉ
      const raw = node.getAttribute(attribute);  // Giá trị gốc
      if (!raw) continue;  // Không có thì bỏ qua
      try {  // Thử chạy
        const url = new URL(raw, document.baseURI);  // Ghép thành URL đầy đủ
        if (!['http:', 'https:'].includes(url.protocol)) { node.removeAttribute(attribute); continue; }  // Không phải http/https thì xóa
        url.username = '';  // Xóa tên tài khoản
        url.password = '';  // Xóa mật khẩu
        url.hash = '';  // Xóa phần sau dấu #
        for (const key of [...url.searchParams.keys()]) {  // Duyệt từng tham số
          if (/(token|session|auth|pass|email|phone|otp|secret|api.?key|access.?key|user.?id|verification|code)/i.test(key)) {  // Tên tham số nhạy cảm
            url.searchParams.set(key, '[redacted]');  // thì che giá trị
          }
        }
        node.setAttribute(attribute, url.href.slice(0, 2048));  // Ghi lại địa chỉ đã làm sạch
      } catch { node.removeAttribute(attribute); }  // Địa chỉ lỗi thì xóa
    }
  });
  return copy.outerHTML.slice(0, 1_000_000);  // Trả về HTML, tối đa 1 triệu ký tự
}

let lastPublishedMediaSignature = '';  // Dấu nhận biết danh sách ảnh/video lần trước
let mediaObserverTimer = null;  // Bộ hẹn giờ
function publishChangedMedia() {  // Báo cho popup khi ảnh/video thay đổi
  clearTimeout(mediaObserverTimer);  // Hủy lần hẹn trước
  mediaObserverTimer = setTimeout(() => {  // Đợi trang ổn định rồi mới chạy
    const media = collectMediaItems();  // Thu thập lại
    const signature = JSON.stringify(media.map(({ id, src, type, width, height, duration, context_text, action_text, same_action_container }) => ({ id, src, type, width, height, duration, context_text, action_text, same_action_container })));  // Tạo dấu nhận biết từ các trường chính
    if (signature === lastPublishedMediaSignature) return;  // Không đổi thì dừng
    lastPublishedMediaSignature = signature;  // Ghi nhớ dấu mới
    chrome.runtime.sendMessage({ action: 'mediaItemsChanged', media }).catch(() => { });  // Gửi danh sách mới, lỗi thì bỏ qua
  }, 700);  // đợi 0,7 giây
}

if (document.documentElement && typeof MutationObserver !== 'undefined') {  // Trình duyệt có hỗ trợ theo dõi thay đổi
  const observer = new MutationObserver(publishChangedMedia);  // Tạo bộ theo dõi
  observer.observe(document.documentElement, {  // Theo dõi toàn trang
    childList: true, subtree: true, attributes: true, attributeFilter: ['src', 'poster', 'alt', 'aria-label'],  // thêm/xóa thẻ và đổi địa chỉ ảnh
  });
}

// ── Message Listener ────────────────────────────────────
chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {  // Nhận tin nhắn từ popup hoặc service worker
  if (msg.action === 'getPageScanInput') {  // Yêu cầu lấy dữ liệu trang
    const dom = collectDomFeatures();  // Thu thập đặc điểm trang
    sendResponse({  // Trả lời
      url: location.href,  // url: địa chỉ trang
      domain: location.hostname,  // domain: tên miền
      title: document.title.slice(0, 500),  // title: tiêu đề
      content: dom.page_text,  // content: chữ trên trang
      dom,  // dom: đặc điểm trang
      html_snapshot: collectSanitizedHtmlSnapshot(),  // html_snapshot: HTML đã làm sạch
    });
  }
  if (msg.action === 'getMediaItems') {  // Yêu cầu lấy ảnh và video
    const media = collectMediaItems();  // Thu thập
    lastPublishedMediaSignature = JSON.stringify(media.map(({ id, src, type, width, height, duration, context_text, action_text, same_action_container }) => ({ id, src, type, width, height, duration, context_text, action_text, same_action_container })));  // Ghi nhớ dấu nhận biết
    sendResponse({ media });  // Trả lời
  }
  if (msg.action === 'getVideoMetadata') {  // Yêu cầu lấy thông tin video
    const video = getVideoById(msg.id);  // Tìm video
    if (!video) { sendResponse({ ok: false, error: 'Không tìm thấy video.' }); return; }  // Không có thì báo lỗi
    if (Number.isFinite(video.duration)) { sendResponse({ ok: true, ...readVideoMetadata(msg.id) }); return; }  // Đã biết thời lượng thì trả lời ngay
    let done = false;  // Đã trả lời chưa
    const finish = () => {  // Hàm trả lời
      if (done) return;  // Đã trả lời rồi thì dừng
      done = true;  // Đánh dấu đã trả lời
      clearTimeout(timer);  // Hủy bộ hẹn giờ
      video.removeEventListener('loadedmetadata', finish);  // Bỏ theo dõi sự kiện
      sendResponse({ ok: true, ...readVideoMetadata(msg.id) });  // Trả lời thông tin video
    };
    const timer = setTimeout(finish, 2000);  // Đợi tối đa 2 giây
    video.addEventListener('loadedmetadata', finish, { once: true });  // Hoặc tới khi video có thông tin
    return true;  // giữ kết nối để trả lời sau
  }
  if (msg.action === 'seekVideoForCapture') {  // Yêu cầu tua video
    seekVideoForCapture(msg.id, msg.timestamp, msg.segmentStart, msg.segmentEnd).then(data => sendResponse({ ok: true, ...data }))  // Tua rồi trả lời
      .catch(error => sendResponse({ ok: false, error: error.message }));  // Lỗi thì báo lỗi
    return true;  // giữ kết nối để trả lời sau
  }
  if (msg.action === 'captureVideoFrameForAnalysis') {  // Yêu cầu chụp khung hình
    captureVideoFrameForAnalysis(msg.id, msg.timestamp, msg.segmentStart, msg.segmentEnd)  // Chụp
      .then(data => sendResponse(data))  // xong thì trả lời
      .catch(error => sendResponse({ ok: false, error: error.message }));  // lỗi thì báo lỗi
    return true;  // giữ kết nối để trả lời sau
  }
  if (msg.action === 'restoreVideoAfterCapture') {  // Yêu cầu trả video về trạng thái cũ
    restoreVideoAfterCapture(msg.id).then(() => sendResponse({ ok: true }));  // Khôi phục rồi trả lời
    return true;  // giữ kết nối để trả lời sau
  }
  if (msg.action === 'getDomFeatures') {  // Yêu cầu lấy đặc điểm trang
    sendResponse({ dom: collectDomFeatures() });  // Trả lời
  }
  if (msg.action === 'showWarningBanner') {  // Yêu cầu hiện cảnh báo
    renderFloatingWarningBanner(msg.payload || {});  // Hiện dải cảnh báo
    sendResponse({ ok: true });  // Trả lời đã xong
  }
  if (msg.action === 'hideWarningBanner') {  // Yêu cầu ẩn cảnh báo
    removeFloatingWarningBanner();  // Ẩn dải cảnh báo
    sendResponse({ ok: true });  // Trả lời đã xong
  }
  return true;  // giữ kết nối để trả lời sau
});

const WARNING_BANNER_HOST_ID = 'ai-web-guard-banner-host';  // Mã của dải cảnh báo

function removeFloatingWarningBanner() {  // Xóa dải cảnh báo
  document.getElementById(WARNING_BANNER_HOST_ID)?.remove();  // Tìm theo mã rồi xóa
}

function renderFloatingWarningBanner(payload = {}) {  // Hiện dải cảnh báo nổi trên trang
  removeFloatingWarningBanner();  // Xóa cảnh báo cũ
  const rootTarget = document.documentElement || document.body;  // Nơi gắn cảnh báo
  if (!rootTarget) return;  // Không có thì dừng

  const isDanger = payload.level !== 'warning';  // Mức nguy hiểm hay chỉ cảnh báo
  const palette = isDanger  // Chọn bộ màu
    ? {  // màu đỏ cho nguy hiểm
        bg: '#fff5f5',  // nền
        fg: '#2f1417',  // chữ
        border: '#efb8be',  // viền
        accent: '#c33d4b',  // màu nhấn
        accentHover: '#a8323e',  // màu nhấn khi rê chuột
        titleFg: '#8c232f',  // chữ tiêu đề
        metaFg: '#6e353b',  // chữ thông tin phụ
        summaryFg: '#3f1d21',  // chữ nội dung
        closeBorder: '#e6c0c5',  // viền nút đóng
        closeHover: '#fdebed',  // nút đóng khi rê chuột
      }
    : {  // màu vàng cho cảnh báo
        bg: '#fffbeb',  // nền
        fg: '#451a03',  // chữ
        border: '#fde68a',  // viền
        accent: '#d97706',  // màu nhấn
        accentHover: '#b45309',  // màu nhấn khi rê chuột
        titleFg: '#92400e',  // chữ tiêu đề
        metaFg: '#78350f',  // chữ thông tin phụ
        summaryFg: '#451a03',  // chữ nội dung
        closeBorder: '#fcd34d',  // viền nút đóng
        closeHover: '#fef3c7',  // nút đóng khi rê chuột
      };

  const host = document.createElement('div');  // Khung ngoài của cảnh báo
  host.id = WARNING_BANNER_HOST_ID;  // Gắn mã
  host.style.cssText = 'all:initial;position:fixed;top:16px;right:16px;z-index:2147483647;max-width:360px;width:calc(100vw - 32px);';  // Ghim ở góc trên bên phải, nằm trên mọi thứ

  const shadow = host.attachShadow({ mode: 'closed' });  // Shadow DOM: tách riêng để CSS của trang không ảnh hưởng
  const style = document.createElement('style');  // Thẻ chứa CSS
  style.textContent = `
    .card {
      box-sizing: border-box;
      font-family: Inter, "Segoe UI", system-ui, sans-serif;
      background: ${palette.bg};
      color: ${palette.fg};
      border: 1px solid ${palette.border};
      border-left: 4px solid ${palette.accent};
      border-radius: 12px;
      padding: 12px 14px;
      box-shadow: 0 14px 32px rgba(28, 12, 16, 0.22);
      display: flex;
      flex-direction: column;
      gap: 8px;
      line-height: 1.45;
      animation: trustlensSlideIn 0.22s ease-out;
    }
    @keyframes trustlensSlideIn {
      from { opacity: 0; transform: translateY(-8px); }
      to { opacity: 1; transform: translateY(0); }
    }
    @media (prefers-reduced-motion: reduce) {
      .card { animation: none; }
    }
    .head { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
    .title-wrap { display: flex; align-items: center; gap: 7px; min-width: 0; }
    .badge {
      display: inline-flex; align-items: center; justify-content: center;
      width: 20px; height: 20px; border-radius: 50%; flex-shrink: 0;
      background: ${palette.accent}; color: #fff; font-size: 12px; font-weight: 800;
    }
    .title { font-size: 13px; font-weight: 700; color: ${palette.titleFg}; }
    .close-btn {
      border: 1px solid ${palette.closeBorder}; background: #fff; color: ${palette.metaFg};
      border-radius: 7px; width: 24px; height: 24px; cursor: pointer;
      font-size: 12px; line-height: 1; flex-shrink: 0;
    }
    .close-btn:hover { background: ${palette.closeHover}; }
    .meta { font-size: 11px; color: ${palette.metaFg}; font-weight: 600; word-break: break-word; }
    .summary { font-size: 12px; color: ${palette.summaryFg}; margin: 0; }
    .actions { display: flex; justify-content: flex-end; gap: 8px; flex-wrap: wrap; }
    .trust-btn {
      border: 1px solid ${palette.closeBorder}; background: #fff; color: ${palette.metaFg};
      border-radius: 8px; padding: 6px 10px; font-size: 11px; font-weight: 600;
      cursor: pointer;
    }
    .trust-btn:hover { background: ${palette.closeHover}; }
    .ack-btn {
      border: none; background: ${palette.accent}; color: #fff;
      border-radius: 8px; padding: 6px 12px; font-size: 11px; font-weight: 600;
      cursor: pointer;
    }
    .ack-btn:hover { background: ${palette.accentHover}; }
  `;  // Kết thúc phần CSS

  const card = document.createElement('div');  // Thẻ cảnh báo
  card.className = 'card';  // Gắn lớp CSS "card"
  card.setAttribute('role', 'alert');  // Đặt thuộc tính role = "alert"

  const head = document.createElement('div');  // Phần đầu
  head.className = 'head';  // Gắn lớp CSS "head"

  const titleWrap = document.createElement('div');  // Khối tiêu đề
  titleWrap.className = 'title-wrap';  // Gắn lớp CSS "title-wrap"
  const badge = document.createElement('span');  // Biểu tượng
  badge.className = 'badge';  // Gắn lớp CSS "badge"
  badge.textContent = '!';  // Dấu chấm than
  const title = document.createElement('span');  // Tiêu đề
  title.className = 'title';  // Gắn lớp CSS "title"
  title.textContent = payload.title || 'Cảnh báo rủi ro trang web';  // Chữ tiêu đề
  titleWrap.append(badge, title);  // Đặt badge, title vào trong titleWrap

  const closeBtn = document.createElement('button');  // Nút đóng
  closeBtn.type = 'button';  // Nút thường, không gửi form
  closeBtn.className = 'close-btn';  // Gắn lớp CSS "close-btn"
  closeBtn.setAttribute('aria-label', 'Đóng cảnh báo');  // Nhãn cho trình đọc màn hình
  closeBtn.textContent = '✕';  // Chữ trên nút
  closeBtn.addEventListener('click', removeFloatingWarningBanner);  // Bấm thì đóng cảnh báo
  head.append(titleWrap, closeBtn);  // Đặt titleWrap, closeBtn vào trong head

  const meta = document.createElement('div');  // Dòng thông tin phụ
  meta.className = 'meta';  // Gắn lớp CSS "meta"
  const parts = [];  // Các phần thông tin
  if (payload.domain) parts.push(`Tên miền: ${payload.domain}`);  // Thêm tên miền
  if (payload.scoreText) parts.push(`Điểm rủi ro: ${payload.scoreText}`);  // Thêm điểm rủi ro
  meta.textContent = parts.join(' · ');  // Nối lại thành một dòng

  const summary = document.createElement('p');  // Đoạn nội dung
  summary.className = 'summary';  // Gắn lớp CSS "summary"
  summary.textContent = payload.summary || 'Trang web này có dấu hiệu rủi ro cao. Hãy kiểm tra kỹ trước khi nhập thông tin nhạy cảm.';  // Chữ nội dung

  const actions = document.createElement('div');  // Khối chứa nút
  actions.className = 'actions';  // Gắn lớp CSS "actions"
  const targetDomain = String(payload.domain || '').toLowerCase().trim();  // Tên miền của trang
  if (targetDomain && typeof chrome !== 'undefined' && chrome.storage?.local) {  // Có tên miền và lưu trữ được
    const trustBtn = document.createElement('button');  // Nút bỏ qua trang
    trustBtn.type = 'button';  // Nút thường, không gửi form
    trustBtn.className = 'trust-btn';  // Gắn lớp CSS "trust-btn"
    trustBtn.textContent = 'Bỏ qua trang này';  // Chữ trên nút
    trustBtn.addEventListener('click', () => {  // Khi bấm nút
      try {  // Thử chạy
        chrome.storage.local.get('trustlens_allowlist', (res) => {  // Đọc danh sách tin cậy
          const prev = Array.isArray(res?.trustlens_allowlist) ? res.trustlens_allowlist : [];  // Danh sách cũ
          const next = [targetDomain, ...prev.filter(d => String(d).toLowerCase() !== targetDomain)].slice(0, 50);  // Thêm tên miền này, bỏ trùng, tối đa 50
          chrome.storage.local.set({ trustlens_allowlist: next }, removeFloatingWarningBanner);  // Lưu rồi đóng cảnh báo
        });
      } catch {  // Nếu có lỗi
        removeFloatingWarningBanner();  // vẫn đóng cảnh báo
      }
    });
    actions.appendChild(trustBtn);  // Đặt trustBtn vào trong actions
  }
  const ackBtn = document.createElement('button');  // Nút đã hiểu
  ackBtn.type = 'button';  // Nút thường, không gửi form
  ackBtn.className = 'ack-btn';  // Gắn lớp CSS "ack-btn"
  ackBtn.textContent = 'Đã hiểu';  // Chữ trên nút
  ackBtn.addEventListener('click', removeFloatingWarningBanner);  // Bấm thì đóng cảnh báo
  actions.appendChild(ackBtn);  // Đặt ackBtn vào trong actions

  const onKeyDown = (e) => {  // Khi nhấn phím
    if (e.key === 'Escape') {  // Phím Escape
      removeFloatingWarningBanner();  // đóng cảnh báo
      document.removeEventListener('keydown', onKeyDown);  // bỏ theo dõi phím
    }
  };
  document.addEventListener('keydown', onKeyDown);  // Theo dõi phím

  card.append(head);  // Đặt head vào trong card
  if (parts.length) card.append(meta);  // Có thông tin phụ thì thêm vào
  card.append(summary, actions);  // Thêm nội dung và nút
  shadow.append(style, card);  // Đặt style, card vào trong shadow
  rootTarget.appendChild(host);  // Gắn cảnh báo vào trang
}
