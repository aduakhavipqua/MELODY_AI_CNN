const statusDot = document.getElementById("statusDot");
const statusText = document.getElementById("statusText");
const themeToggle = document.getElementById("themeToggle");
const modeTabs = document.getElementById("modeTabs");
const windowSelect = document.getElementById("windowSelect");
const topKSelect = document.getElementById("topKSelect");
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const recBtn = document.getElementById("recBtn");
const recTimer = document.getElementById("recTimer");
const waveBox = document.getElementById("waveBox");
const waveBadge = document.getElementById("waveBadge");
const waveCanvas = document.getElementById("waveCanvas");
const fileInfo = document.getElementById("fileInfo");
const fileInfoText = document.getElementById("fileInfoText");
const previewAudio = document.getElementById("previewAudio");
const submitBtn = document.getElementById("submitBtn");

const errorBox = document.getElementById("errorBox");
const errorText = document.getElementById("errorText");
const modeNoteBox = document.getElementById("modeNoteBox");
const modeNoteText = document.getElementById("modeNoteText");
const emptyState = document.getElementById("emptyState");
const resultPanel = document.getElementById("resultPanel");
const predGenre = document.getElementById("predGenre");
const predConf = document.getElementById("predConf");
const predMeta = document.getElementById("predMeta");
const barsContainer = document.getElementById("barsContainer");
const songList = document.getElementById("songList");
const playbackNote = document.getElementById("playbackNote");

const ICONS = {
  mic: `<svg class="icon icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="22"/></svg>`,
  stop: `<svg class="icon icon-sm" viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>`,
  sun: `<svg class="icon icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/></svg>`,
  moon: `<svg class="icon icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/></svg>`,
  sparkles: `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l1.9 5.8a2 2 0 0 0 1.3 1.3L21 12l-5.8 1.9a2 2 0 0 0-1.3 1.3L12 21l-1.9-5.8a2 2 0 0 0-1.3-1.3L3 12l5.8-1.9a2 2 0 0 0 1.3-1.3L12 3z"/></svg>`,
  spinner: `<svg class="icon spin" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><path d="M21 12a9 9 0 1 1-6.219-8.56"/></svg>`,
};

const THEME_KEY = "melody_theme";
const waveCtx = waveCanvas.getContext("2d");

let selectedMode = "audio";
let selectedFile = null;
let previewUrl = null;
let previewWaveform = null; // { fps, duration, peaks }
let audioPlaybackAvailable = false;

let mediaRecorder = null;
let mediaStream = null;
let recChunks = [];
let recInterval = null;
let recSeconds = 0;

// Trạng thái bộ vẽ sóng âm
let waveMode = "idle"; // "idle" | "recording" | "playing"
let waveRafId = null;
let waveWidth = 360;
let waveHeight = 64;
let micAudioCtx = null;
let micSource = null;
let micAnalyser = null;
let freqData = null;
let smoothBars = [];

/* ---------------- Giao diện sáng / tối ---------------- */
function getCurrentTheme() {
  return document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
}

function renderThemeButton(theme) {
  const isDark = theme === "dark";
  themeToggle.setAttribute("aria-pressed", String(isDark));
  themeToggle.title = isDark ? "Chuyển sang giao diện sáng" : "Chuyển sang giao diện tối";
  themeToggle.innerHTML = isDark
    ? `${ICONS.sun}<span>Sáng</span>`
    : `${ICONS.moon}<span>Tối</span>`;
}

function applyTheme(theme, persist = true) {
  const next = theme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", next);
  if (persist) {
    try {
      localStorage.setItem(THEME_KEY, next);
    } catch (e) {}
  }
  renderThemeButton(next);
  if (waveMode === "idle" && !waveRafId) {
    drawWaveformFrame(false);
  }
}

themeToggle.addEventListener("click", () => {
  applyTheme(getCurrentTheme() === "dark" ? "light" : "dark", true);
});

/* ---------------- Hiệu ứng sóng âm ---------------- */
function getWavePalette() {
  const cs = getComputedStyle(document.documentElement);
  return {
    idle: cs.getPropertyValue("--wave-idle").trim() || "#cbd5e1",
    a: cs.getPropertyValue("--wave-a").trim() || "#4f46e5",
    b: cs.getPropertyValue("--wave-b").trim() || "#0ea5e9",
    recA: cs.getPropertyValue("--wave-rec-a").trim() || "#e11d48",
    recB: cs.getPropertyValue("--wave-rec-b").trim() || "#fb7185",
  };
}

function drawRoundedBar(ctx, x, y, w, h, r) {
  const radius = Math.min(r, w / 2, h / 2);
  if (typeof ctx.roundRect === "function") {
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, radius);
    ctx.fill();
  } else {
    ctx.fillRect(x, y, w, h);
  }
}

function resizeWaveCanvas() {
  const rect = waveCanvas.getBoundingClientRect();
  const w = Math.max(180, Math.round(rect.width || waveCanvas.parentElement?.clientWidth || 360));
  const h = Math.max(48, Math.round(rect.height || 64));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);

  waveWidth = w;
  waveHeight = h;
  waveCanvas.width = Math.round(w * dpr);
  waveCanvas.height = Math.round(h * dpr);
  waveCtx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const barCount = Math.max(28, Math.min(60, Math.floor(w / 8)));
  if (smoothBars.length !== barCount) {
    smoothBars = new Array(barCount).fill(0);
  }
  drawWaveformFrame(waveMode !== "idle");
}

function setWaveState(mode) {
  waveMode = mode;
  waveBox.classList.remove("recording", "playing");
  if (mode === "recording") {
    waveBox.classList.add("recording");
    waveBadge.textContent = "Đang ghi âm";
  } else if (mode === "playing") {
    waveBox.classList.add("playing");
    waveBadge.textContent = "Đang nghe thử";
  } else {
    waveBadge.textContent = "Sẵn sàng";
  }
}

function extractWaveformPeaks(audioBuffer, fps = 30) {
  const length = audioBuffer.length;
  const sampleRate = audioBuffer.sampleRate;
  const numChannels = audioBuffer.numberOfChannels;
  const duration = audioBuffer.duration || length / sampleRate;
  const totalFrames = Math.max(1, Math.ceil(duration * fps));
  const blockSize = Math.max(1, Math.floor(sampleRate / fps));
  const peaks = new Float32Array(totalFrames);

  const channels = [];
  for (let c = 0; c < numChannels; c++) {
    channels.push(audioBuffer.getChannelData(c));
  }

  let maxPeak = 0;
  for (let f = 0; f < totalFrames; f++) {
    const start = f * blockSize;
    const end = Math.min(length, start + blockSize);
    if (start >= end) break;
    let sumSq = 0;
    let count = 0;
    const step = Math.max(1, Math.floor((end - start) / 128));
    for (let i = start; i < end; i += step) {
      let s = 0;
      for (let c = 0; c < numChannels; c++) s += channels[c][i];
      s /= numChannels;
      sumSq += s * s;
      count += 1;
    }
    const rms = count > 0 ? Math.sqrt(sumSq / count) : 0;
    peaks[f] = rms;
    if (rms > maxPeak) maxPeak = rms;
  }

  // Ngưỡng sàn 0.05 để đoạn im lặng không bị đẩy thành sóng nhiễu
  const scale = Math.max(maxPeak, 0.05);
  for (let f = 0; f < totalFrames; f++) {
    peaks[f] = Math.min(1, Math.pow(peaks[f] / scale, 0.78));
  }
  return { fps, duration, peaks };
}

async function preparePreviewWaveform(file) {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) return;
  let ctx = null;
  try {
    const arrBuf = await file.arrayBuffer();
    ctx = new AudioCtx();
    const audioBuf = await ctx.decodeAudioData(arrBuf);
    if (selectedFile === file) {
      previewWaveform = extractWaveformPeaks(audioBuf);
    }
  } catch (e) {
    // Nếu tệp không giải mã được đỉnh biên độ bằng Web Audio thì trình phát gốc vẫn hoạt động
    if (selectedFile === file) {
      previewWaveform = null;
    }
  } finally {
    if (ctx) {
      ctx.close().catch(() => {});
    }
  }
}

function drawWaveformFrame(isActive) {
  const w = waveWidth;
  const h = waveHeight;
  const centerY = h / 2;
  const palette = getWavePalette();
  const barCount = smoothBars.length || 40;
  const gap = 3;
  const barWidth = Math.max(2.5, (w - gap * (barCount - 1)) / barCount);
  const startX = (w - (barCount * barWidth + (barCount - 1) * gap)) / 2;

  waveCtx.clearRect(0, 0, w, h);

  waveCtx.fillStyle = palette.idle;
  waveCtx.globalAlpha = 0.4;
  waveCtx.fillRect(0, centerY - 0.75, w, 1.5);
  waveCtx.globalAlpha = 1;

  let maxActive = 0;
  if (isActive && waveMode === "recording" && micAnalyser && freqData) {
    micAnalyser.getByteFrequencyData(freqData);
    const usableBins = Math.max(barCount, Math.floor(freqData.length * 0.72));
    for (let i = 0; i < barCount; i++) {
      const binStart = Math.floor((i / barCount) * usableBins);
      const binEnd = Math.max(binStart + 1, Math.floor(((i + 1) / barCount) * usableBins));
      let sum = 0;
      for (let b = binStart; b < binEnd; b++) sum += freqData[b];
      const norm = sum / ((binEnd - binStart) * 255);
      const shaped = Math.pow(norm, 0.8);
      const prev = smoothBars[i] || 0;
      smoothBars[i] = shaped > prev ? prev * 0.25 + shaped * 0.75 : prev * 0.82 + shaped * 0.18;
      if (smoothBars[i] > maxActive) maxActive = smoothBars[i];
    }
  } else if (isActive && waveMode === "playing") {
    if (previewWaveform && previewWaveform.peaks.length > 0) {
      const curFrame = Math.floor(previewAudio.currentTime * previewWaveform.fps);
      const half = Math.floor(barCount / 2);
      for (let i = 0; i < barCount; i++) {
        const idx = curFrame + (i - half);
        const val = idx >= 0 && idx < previewWaveform.peaks.length ? previewWaveform.peaks[idx] : 0;
        const prev = smoothBars[i] || 0;
        smoothBars[i] = val > prev ? prev * 0.25 + val * 0.75 : prev * 0.72 + val * 0.28;
        if (smoothBars[i] > maxActive) maxActive = smoothBars[i];
      }
    } else {
      const t = previewAudio.currentTime || 0;
      for (let i = 0; i < barCount; i++) {
        const val = 0.2 + 0.18 * Math.abs(Math.sin(t * 5 + i * 0.35));
        const prev = smoothBars[i] || 0;
        smoothBars[i] = prev * 0.7 + val * 0.3;
        if (smoothBars[i] > maxActive) maxActive = smoothBars[i];
      }
    }
  } else {
    for (let i = 0; i < barCount; i++) {
      smoothBars[i] = (smoothBars[i] || 0) * 0.8;
      if (smoothBars[i] < 0.01) smoothBars[i] = 0;
      if (smoothBars[i] > maxActive) maxActive = smoothBars[i];
    }
  }

  const grad = waveCtx.createLinearGradient(0, 0, w, 0);
  if (waveMode === "recording") {
    grad.addColorStop(0, palette.recA);
    grad.addColorStop(1, palette.recB);
  } else {
    grad.addColorStop(0, palette.a);
    grad.addColorStop(1, palette.b);
  }

  const maxBarHalf = (h - 10) / 2;
  for (let i = 0; i < barCount; i++) {
    const val = smoothBars[i] || 0;
    const x = startX + i * (barWidth + gap);
    const halfH = Math.max(2, val * maxBarHalf);
    waveCtx.fillStyle = val > 0.025 ? grad : palette.idle;
    waveCtx.globalAlpha = val > 0.025 ? 0.95 : 0.6;
    drawRoundedBar(waveCtx, x, centerY - halfH, barWidth, halfH * 2, barWidth / 2);
  }
  waveCtx.globalAlpha = 1;

  return maxActive;
}

function startWaveLoop() {
  if (waveRafId) cancelAnimationFrame(waveRafId);
  const tick = () => {
    const isActive = waveMode !== "idle";
    const remaining = drawWaveformFrame(isActive);
    if (isActive || remaining > 0.01) {
      waveRafId = requestAnimationFrame(tick);
    } else {
      waveRafId = null;
      drawWaveformFrame(false);
    }
  };
  waveRafId = requestAnimationFrame(tick);
}

function stopMicVisualizer() {
  if (micSource) {
    try { micSource.disconnect(); } catch (e) {}
    micSource = null;
  }
  if (micAudioCtx) {
    micAudioCtx.close().catch(() => {});
    micAudioCtx = null;
  }
  micAnalyser = null;
  freqData = null;
  if (waveMode === "recording") {
    setWaveState("idle");
    startWaveLoop();
  }
}

function startMicVisualizer(stream) {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) return;
  try {
    micAudioCtx = new AudioCtx();
    micSource = micAudioCtx.createMediaStreamSource(stream);
    micAnalyser = micAudioCtx.createAnalyser();
    micAnalyser.fftSize = 256;
    micAnalyser.smoothingTimeConstant = 0.78;
    // Chỉ phân tích hiển thị, không nối ra loa để tránh hú
    micSource.connect(micAnalyser);

    freqData = new Uint8Array(micAnalyser.frequencyBinCount);
    setWaveState("recording");
    startWaveLoop();
  } catch (e) {
    // Vẫn giữ ghi âm bình thường nếu trình duyệt không hỗ trợ AnalyserNode
  }
}

// Không dùng createMediaElementSource nên <audio> luôn phát trực tiếp qua loa gốc
previewAudio.addEventListener("play", () => {
  if (waveMode === "recording") return;
  setWaveState("playing");
  startWaveLoop();
});

function handlePreviewStop() {
  if (waveMode === "playing") {
    setWaveState("idle");
    startWaveLoop();
  }
}
previewAudio.addEventListener("pause", handlePreviewStop);
previewAudio.addEventListener("ended", handlePreviewStop);
previewAudio.addEventListener("error", () => {
  if (!selectedFile) return;
  showError("Trình duyệt không phát được đoạn âm thanh này. Hãy thử ghi lại 2–3 giây hoặc chọn tệp .wav/.mp3.");
});

window.addEventListener("resize", resizeWaveCanvas);

/* ---------------- Nút & logic nghiệp vụ ---------------- */
function setRecButtonState(recording) {
  if (recording) {
    recBtn.classList.add("recording");
    recBtn.innerHTML = `${ICONS.stop}<span>Dừng ghi âm</span>`;
  } else {
    recBtn.classList.remove("recording");
    recBtn.innerHTML = `${ICONS.mic}<span>Bắt đầu ghi âm</span>`;
  }
}

function setSubmitButtonState(loading) {
  if (loading) {
    submitBtn.disabled = true;
    submitBtn.innerHTML = `${ICONS.spinner}<span>Đang phân tích...</span>`;
  } else {
    submitBtn.disabled = !selectedFile;
    submitBtn.innerHTML = `${ICONS.sparkles}<span>Phân tích âm thanh</span>`;
  }
}

function showError(msg) {
  errorText.textContent = msg;
  errorBox.classList.remove("hidden");
}

function clearError() {
  errorText.textContent = "";
  errorBox.classList.add("hidden");
}

function formatTime(sec) {
  const m = String(Math.floor(sec / 60)).padStart(2, "0");
  const s = String(sec % 60).padStart(2, "0");
  return `${m}:${s}`;
}

function setSelectedFile(file, precomputedWaveform = undefined) {
  if (!previewAudio.paused) {
    previewAudio.pause();
  }
  handlePreviewStop();

  selectedFile = file;
  if (previewUrl) {
    URL.revokeObjectURL(previewUrl);
  }
  previewUrl = URL.createObjectURL(file);
  previewAudio.src = previewUrl;
  previewAudio.load();
  previewAudio.classList.remove("hidden");

  if (precomputedWaveform !== undefined) {
    previewWaveform = precomputedWaveform;
  } else {
    previewWaveform = null;
    preparePreviewWaveform(file);
  }

  const kb = (file.size / 1024).toFixed(1);
  fileInfoText.textContent = `Đã chọn: ${file.name} (${kb} KB)`;
  fileInfo.classList.remove("hidden");
  setSubmitButtonState(false);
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

function pickRecorderMimeType() {
  if (typeof MediaRecorder === "undefined" || typeof MediaRecorder.isTypeSupported !== "function") {
    return "";
  }
  const candidates = [
    "audio/webm;codecs=opus",
    "audio/webm",
    "audio/mp4",
    "audio/ogg;codecs=opus",
  ];
  return candidates.find((t) => MediaRecorder.isTypeSupported(t)) || "";
}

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

async function blobToWavWithWaveform(blob) {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  const ctx = new AudioCtx();
  try {
    const arrBuf = await blob.arrayBuffer();
    const audioBuf = await ctx.decodeAudioData(arrBuf);
    if (!audioBuf.length) {
      throw new Error("Bản ghi rỗng");
    }
    const wavBlob = encodeWavMono16(audioBuf);
    const file = new File([wavBlob], `mic_record_${Date.now()}.wav`, { type: "audio/wav" });
    return { file, waveform: extractWaveformPeaks(audioBuf) };
  } finally {
    ctx.close().catch(() => {});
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

  if (!previewAudio.paused) {
    previewAudio.pause();
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    mediaStream = stream;
    recChunks = [];
    recSeconds = 0;
    recTimer.textContent = "00:00";

    const mimeType = pickRecorderMimeType();
    const recorder = mimeType
      ? new MediaRecorder(stream, { mimeType })
      : new MediaRecorder(stream);
    mediaRecorder = recorder;

    recorder.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) recChunks.push(e.data);
    };
    recorder.onstop = async () => {
      clearInterval(recInterval);
      setRecButtonState(false);
      stopMicVisualizer();
      stream.getTracks().forEach((t) => t.stop());
      mediaStream = null;
      mediaRecorder = null;

      const totalBytes = recChunks.reduce((acc, c) => acc + c.size, 0);
      if (totalBytes === 0) {
        showError("Không thu được dữ liệu âm thanh nào (hãy kiểm tra micro và ghi ít nhất 1–2 giây).");
        return;
      }

      const rawType = recorder.mimeType || mimeType || "audio/webm";
      const rawBlob = new Blob(recChunks, { type: rawType });
      try {
        const { file, waveform } = await blobToWavWithWaveform(rawBlob);
        setSelectedFile(file, waveform);
      } catch (err) {
        const ext = rawType.includes("mp4") ? "mp4" : rawType.includes("ogg") ? "ogg" : "webm";
        const fallback = new File([rawBlob], `mic_record_${Date.now()}.${ext}`, {
          type: rawType,
        });
        setSelectedFile(fallback, null);
      }
    };

    // timeslice 200ms để không mất dữ liệu khi bản ghi ngắn
    recorder.start(200);
    setRecButtonState(true);
    startMicVisualizer(stream);
    recInterval = setInterval(() => {
      recSeconds += 1;
      recTimer.textContent = formatTime(recSeconds);
    }, 1000);
  } catch (err) {
    stopMicVisualizer();
    if (mediaStream) {
      mediaStream.getTracks().forEach((t) => t.stop());
      mediaStream = null;
    }
    mediaRecorder = null;
    showError(`Không truy cập được micro: ${err.message}`);
  }
});

function renderResults(data) {
  emptyState.classList.add("hidden");
  resultPanel.classList.remove("hidden");

  if (data.mode_note) {
    modeNoteText.textContent = data.mode_note;
    modeNoteBox.classList.remove("hidden");
  } else {
    modeNoteText.textContent = "";
    modeNoteBox.classList.add("hidden");
  }

  predGenre.textContent = data.predicted_genre;
  predConf.textContent = `Độ tin cậy: ${(data.confidence * 100).toFixed(1)}%`;
  const winLabel =
    windowSelect.options[windowSelect.selectedIndex]?.text || data.window || "full";
  predMeta.textContent = `${winLabel} • ${data.latency_ms} ms`;

  barsContainer.innerHTML = "";
  (data.top_genres || []).forEach((item, idx) => {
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
    fill.className = idx === 0 ? "bar-fill" : idx === 1 ? "bar-fill secondary" : "bar-fill tertiary";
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
      left.className = "song-left";

      const rank = document.createElement("span");
      rank.className = idx === 0 ? "rank-chip top1" : "rank-chip";
      rank.textContent = `#${idx + 1}`;

      const meta = document.createElement("div");
      meta.className = "song-meta";
      const titleSpan = document.createElement("span");
      titleSpan.className = "song-title";
      titleSpan.textContent = item.title;
      const badge = document.createElement("span");
      badge.className = "badge";
      badge.textContent = item.genre;
      meta.append(titleSpan, badge);

      left.append(rank, meta);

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
  setSubmitButtonState(true);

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
    setSubmitButtonState(false);
  }
});

// Khởi tạo trạng thái ban đầu
renderThemeButton(getCurrentTheme());
setRecButtonState(false);
setSubmitButtonState(false);
resizeWaveCanvas();
checkHealth();
