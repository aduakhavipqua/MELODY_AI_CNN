const statusDot = document.getElementById("statusDot");
const statusText = document.getElementById("statusText");
const modeTabs = document.getElementById("modeTabs");
const windowSelect = document.getElementById("windowSelect");
const topKSelect = document.getElementById("topKSelect");
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const recBtn = document.getElementById("recBtn");
const recTimer = document.getElementById("recTimer");
const fileInfo = document.getElementById("fileInfo");
const previewAudio = document.getElementById("previewAudio");
const submitBtn = document.getElementById("submitBtn");

const errorBox = document.getElementById("errorBox");
const modeNoteBox = document.getElementById("modeNoteBox");
const emptyState = document.getElementById("emptyState");
const resultPanel = document.getElementById("resultPanel");
const predGenre = document.getElementById("predGenre");
const predConf = document.getElementById("predConf");
const predMeta = document.getElementById("predMeta");
const barsContainer = document.getElementById("barsContainer");
const songList = document.getElementById("songList");
const playbackNote = document.getElementById("playbackNote");

let selectedMode = "audio";
let selectedFile = null;
let previewUrl = null;
let audioPlaybackAvailable = false;

let mediaRecorder = null;
let mediaStream = null;
let recChunks = [];
let recInterval = null;
let recSeconds = 0;

function showError(msg) {
  errorBox.textContent = msg;
  errorBox.classList.remove("hidden");
}

function clearError() {
  errorBox.textContent = "";
  errorBox.classList.add("hidden");
}

function formatTime(sec) {
  const m = String(Math.floor(sec / 60)).padStart(2, "0");
  const s = String(sec % 60).padStart(2, "0");
  return `${m}:${s}`;
}

function setSelectedFile(file) {
  selectedFile = file;
  if (previewUrl) {
    URL.revokeObjectURL(previewUrl);
  }
  previewUrl = URL.createObjectURL(file);
  previewAudio.src = previewUrl;
  previewAudio.classList.remove("hidden");

  const kb = (file.size / 1024).toFixed(1);
  fileInfo.textContent = `Đã chọn: ${file.name} (${kb} KB)`;
  fileInfo.classList.remove("hidden");
  submitBtn.disabled = false;
  clearError();
}

async function checkHealth() {
  try {
    const res = await fetch("/health");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    audioPlaybackAvailable = Boolean(data.audio_playback_available);
    statusDot.className = "dot ok";
    statusText.textContent = `AudioCNN • ${data.num_songs} bài • ${data.genres.length} thể loại (${data.device})`;
  } catch (err) {
    statusDot.className = "dot err";
    statusText.textContent = "Không kết nối được backend";
  }
}

modeTabs.addEventListener("click", (e) => {
  const btn = e.target.closest(".tab-btn");
  if (!btn) return;
  selectedMode = btn.dataset.mode;
  modeTabs.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
  btn.classList.add("active");
});

dropzone.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  if (fileInput.files && fileInput.files[0]) {
    setSelectedFile(fileInput.files[0]);
  }
});

["dragenter", "dragover"].forEach((evt) => {
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.add("drag");
  });
});
["dragleave", "drop"].forEach((evt) => {
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.remove("drag");
  });
});
dropzone.addEventListener("drop", (e) => {
  const file = e.dataTransfer?.files?.[0];
  if (file) setSelectedFile(file);
});

function encodeWavMono16(audioBuffer) {
  const numChannels = audioBuffer.numberOfChannels;
  const length = audioBuffer.length;
  const sampleRate = audioBuffer.sampleRate;
  const mono = new Float32Array(length);

  for (let c = 0; c < numChannels; c++) {
    const chData = audioBuffer.getChannelData(c);
    for (let i = 0; i < length; i++) {
      mono[i] += chData[i] / numChannels;
    }
  }

  const buffer = new ArrayBuffer(44 + length * 2);
  const view = new DataView(buffer);
  const writeStr = (offset, str) => {
    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, length * 2, true);

  let offset = 44;
  for (let i = 0; i < length; i++, offset += 2) {
    const s = Math.max(-1, Math.min(1, mono[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}

async function blobToWavFile(blob) {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  const ctx = new AudioCtx();
  try {
    const arrBuf = await blob.arrayBuffer();
    const audioBuf = await ctx.decodeAudioData(arrBuf);
    const wavBlob = encodeWavMono16(audioBuf);
    return new File([wavBlob], `mic_record_${Date.now()}.wav`, { type: "audio/wav" });
  } finally {
    await ctx.close();
  }
}

recBtn.addEventListener("click", async () => {
  clearError();
  if (mediaRecorder && mediaRecorder.state === "recording") {
    mediaRecorder.stop();
    return;
  }

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showError("Trình duyệt không hỗ trợ ghi âm micro (cần localhost hoặc HTTPS).");
    return;
  }

  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    recChunks = [];
    recSeconds = 0;
    recTimer.textContent = "00:00";

    mediaRecorder = new MediaRecorder(mediaStream);
    mediaRecorder.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) recChunks.push(e.data);
    };
    mediaRecorder.onstop = async () => {
      clearInterval(recInterval);
      recBtn.textContent = "Bắt đầu ghi âm";
      recBtn.classList.remove("recording");
      mediaStream.getTracks().forEach((t) => t.stop());

      const rawBlob = new Blob(recChunks, { type: mediaRecorder.mimeType || "audio/webm" });
      try {
        const wavFile = await blobToWavFile(rawBlob);
        setSelectedFile(wavFile);
      } catch (err) {
        const fallback = new File([rawBlob], `mic_record_${Date.now()}.webm`, {
          type: rawBlob.type || "audio/webm",
        });
        setSelectedFile(fallback);
      }
    };

    mediaRecorder.start();
    recBtn.textContent = "Dừng ghi âm";
    recBtn.classList.add("recording");
    recInterval = setInterval(() => {
      recSeconds += 1;
      recTimer.textContent = formatTime(recSeconds);
    }, 1000);
  } catch (err) {
    showError(`Không truy cập được micro: ${err.message}`);
  }
});

function renderResults(data) {
  emptyState.classList.add("hidden");
  resultPanel.classList.remove("hidden");

  if (data.mode_note) {
    modeNoteBox.textContent = data.mode_note;
    modeNoteBox.classList.remove("hidden");
  } else {
    modeNoteBox.textContent = "";
    modeNoteBox.classList.add("hidden");
  }

  predGenre.textContent = data.predicted_genre;
  predConf.textContent = `Độ tin cậy: ${(data.confidence * 100).toFixed(1)}%`;
  const winLabel =
    windowSelect.options[windowSelect.selectedIndex]?.text || data.window || "full";
  predMeta.textContent = `${winLabel} • ${data.latency_ms} ms`;

  barsContainer.innerHTML = "";
  (data.top_genres || []).forEach((item) => {
    const pct = Math.max(0, Math.min(100, item.probability * 100));
    const row = document.createElement("div");
    row.className = "bar-row";

    const head = document.createElement("div");
    head.className = "bar-head";
    const gSpan = document.createElement("span");
    gSpan.textContent = item.genre;
    const pSpan = document.createElement("span");
    pSpan.textContent = `${pct.toFixed(1)}%`;
    head.append(gSpan, pSpan);

    const track = document.createElement("div");
    track.className = "bar-track";
    const fill = document.createElement("div");
    fill.className = "bar-fill";
    fill.style.width = `${pct.toFixed(1)}%`;
    track.appendChild(fill);

    row.append(head, track);
    barsContainer.appendChild(row);
  });

  songList.innerHTML = "";
  const results = data.results || [];
  if (results.length === 0) {
    const p = document.createElement("div");
    p.className = "meta-small";
    p.textContent = data.index_ready
      ? "Không có kết quả phù hợp."
      : "Chưa nạp song_index.npz.";
    songList.appendChild(p);
  } else {
    results.forEach((item, idx) => {
      const card = document.createElement("div");
      card.className = "song-item";

      const top = document.createElement("div");
      top.className = "song-top";

      const left = document.createElement("div");
      const titleSpan = document.createElement("span");
      titleSpan.className = "song-title";
      titleSpan.textContent = `#${idx + 1} ${item.title}`;
      const badge = document.createElement("span");
      badge.className = "badge";
      badge.textContent = item.genre;
      left.append(titleSpan, badge);

      const score = document.createElement("div");
      score.className = "score-box";
      score.textContent = `Cosine: ${Number(item.audio_score).toFixed(4)}`;

      top.append(left, score);
      card.appendChild(top);

      if (audioPlaybackAvailable) {
        const audio = document.createElement("audio");
        audio.controls = true;
        audio.preload = "none";
        audio.src = `/audio/${encodeURIComponent(item.song_id)}`;
        card.appendChild(audio);
      }
      songList.appendChild(card);
    });
  }

  playbackNote.textContent = audioPlaybackAvailable
    ? "Lưu ý: điểm Cosine dùng để xếp thứ hạng tương đối về âm sắc/phổ giữa các bài, không phải % trùng khớp tuyệt đối."
    : "Chế độ triển khai cloud: đã ẩn trình phát nhạc mẫu vì kho âm thanh gốc không được đóng gói lên Render.";
}

submitBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  clearError();
  submitBtn.disabled = true;
  submitBtn.textContent = "Đang phân tích...";

  const form = new FormData();
  form.append("file", selectedFile);
  form.append("mode", selectedMode);
  form.append("window", windowSelect.value);
  form.append("top_k", topKSelect.value);

  try {
    const res = await fetch("/predict", { method: "POST", body: form });
    const payload = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(payload.detail || `Lỗi máy chủ (HTTP ${res.status})`);
    }
    renderResults(payload);
  } catch (err) {
    showError(err.message || "Không thể gọi API /predict.");
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Phân tích âm thanh";
  }
});

checkHealth();
