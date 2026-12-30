// script.js — Real-Time MSL Sign Language Website
// Combines MediaPipe HandLandmarker (models/hand_landmarker.task),
// trained LSTM weights (models/msl_gesture.tflite -> msl_weights.bin),
// recognize.py smoothing/word-builder logic, and data/sequences.npz metadata.

const TASKS_VISION_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs";
const TASKS_WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm";

// ── Constants matching hand_utils.py & recognize.py ─────────────────────
const WRIST = 0;
const MIDDLE_MCP = 9;
const NUM_LANDMARKS = 21;
const NUM_HANDS = 2;
const SINGLE_HAND_DIM = NUM_LANDMARKS * 3; // 63
const FEATURE_DIM = SINGLE_HAND_DIM * NUM_HANDS; // 126
const SEQUENCE_LEN = 5;

const CONFIDENCE_THRESHOLD = 0.58;
const LETTER_CONFIDENCE_THRESHOLD = 0.65;
const PROB_SMOOTH_WINDOW = 4;
const LOW_CONF_CLEAR_THRESHOLD = 0.42;
const LOW_CONF_CLEAR_FRAMES = 4;
const BUFFER_RESET_MS = 450;
const IDLE_RESET_MS = 1200;
const LETTER_HOLD_MS = 800;
const DETECT_MAX_WIDTH = 640;

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [0, 9], [9, 10], [10, 11], [11, 12],
  [0, 13], [13, 14], [14, 15], [15, 16],
  [0, 17], [17, 18], [18, 19], [19, 20],
  [5, 9], [9, 13], [13, 17],
];
const HAND_COLORS = ["#22c55e", "#22d3ee"];

// ── Bilingual Sign & UI Dictionaries ────────────────────────────────────
const SIGN_TRANSLATIONS = {
  eat: { en: "Eat", ms: "Makan" },
  hello: { en: "Hello", ms: "Hai / Helo" },
  help: { en: "Help", ms: "Tolong" },
  name: { en: "Name", ms: "Nama" },
  no: { en: "No", ms: "Tidak" },
  sorry: { en: "Sorry", ms: "Maaf" },
  telephone: { en: "Telephone", ms: "Telefon" },
  thank_you: { en: "Thank You", ms: "Terima Kasih" },
};

const UI_TEXT = {
  en: {
    pageTitle: "MSL Sign Language Translator — Real-Time Web AI",
    appTitle: "MSL Sign Language Recognition",
    appSubtitle: "MediaPipe Dual-Hand Tracking + LSTM Neural Network (34 Classes)",
    langSwitchAria: "Switch Language",
    langSwitchText: "Switch to Bahasa Melayu",
    langFlag: "EN",
    cameraLabel: "Live Webcam Feed",
    liveOnline: "LIVE",
    liveOffline: "PAUSED",
    pauseCamera: "Pause Camera",
    resumeCamera: "Resume Camera",
    enableCamera: "Enable Camera",
    skeletonOn: "Hand Skeleton: ON",
    skeletonOff: "Hand Skeleton: OFF",
    focusOn: "Dim Video BG: ON",
    focusOff: "Dim Video BG: OFF",
    subtitleEyebrow: "LIVE SIGN SUBTITLE",
    idleSubtitle: "Show your hand sign to the camera…",
    letterPrefix: "Letter",
    signPrefix: "Sign",
    spelledLabel: "Spelled Word / Text:",
    speak: "🔊 Speak",
    space: "Space",
    clear: "Clear",
    spelledHint: "Hold a fingerspelling letter (A–Z) steady for ~0.8s to add it automatically.",
    pipelineTitle: "Active Web AI Pipeline",
    pipeHandTitle: "Hand Landmark Detector",
    pipeHandDesc: "MediaPipe 21-keypoint dual-hand tracker (models/hand_landmarker.task)",
    pipeModelTitle: "LSTM Sequence Classifier",
    pipeModelDesc: "5-frame × 126-feature temporal model (msl_gesture.tflite weights)",
    pipeDataTitle: "MSL Training Dataset",
    pipeDataDesc: (samples, classes) =>
      `${samples.toLocaleString()} sequences • ${classes} classes (data/sequences.npz)`,
    datasetTitle: "MSL Sign Library & Dataset",
    testRandom: "▶ Test Random Sample",
    searchPlaceholder: "Search sign…",
    searchAria: "Search sign",
    allTab: (n) => `All (${n})`,
    wordsTab: (n) => `Words (${n})`,
    lettersTab: (n) => `A–Z (${n})`,
    datasetMeta: (samples, classes) =>
      `${samples.toLocaleString()} sequences across ${classes} classes (click any card to test)`,
    samplesUnit: "samples",
    oneHand: "1 hand",
    twoHands: "2 hands",
    statusLoading: "Loading AI & Hand Model…",
    statusReady: "AI Ready (Camera + Model Active)",
    statusDatasetOnly: "Model Ready (Camera Paused / Unavailable)",
    statusHandError: "Hand Detector Failed (Sample Mode Only)",
    statusModelError: "Model load failed",
    cameraStarting: "Requesting camera access…",
    cameraDenied: "Camera permission denied or unavailable. You can still test dataset samples on the right.",
    handsChip: (n) => `Hands: ${n}`,
    seqChip: (n) => `Seq: ${n}/${SEQUENCE_LEN}`,
    readyBadge: "READY",
    errBadge: "ERROR",
    loadingBadge: "WAIT",
  },
  ms: {
    pageTitle: "Penterjemah Bahasa Isyarat Malaysia — AI Web Masa Nyata",
    appTitle: "Pengecaman Bahasa Isyarat Malaysia (BIM)",
    appSubtitle: "Penjejakan Dwi-Tangan MediaPipe + Rangkaian Neural LSTM (34 Kelas)",
    langSwitchAria: "Tukar Bahasa",
    langSwitchText: "Tukar ke English",
    langFlag: "BM",
    cameraLabel: "Paparan Kamera Langsung",
    liveOnline: "LANGSUNG",
    liveOffline: "JEDA",
    pauseCamera: "Jeda Kamera",
    resumeCamera: "Sambung Kamera",
    enableCamera: "Aktifkan Kamera",
    skeletonOn: "Rangka Tangan: HIDUP",
    skeletonOff: "Rangka Tangan: MATI",
    focusOn: "Gelapkan Latar Video: HIDUP",
    focusOff: "Gelapkan Latar Video: MATI",
    subtitleEyebrow: "SARIKATA ISYARAT LANGSUNG",
    idleSubtitle: "Tunjukkan isyarat tangan anda ke kamera…",
    letterPrefix: "Huruf",
    signPrefix: "Isyarat",
    spelledLabel: "Perkataan / Teks Dieja:",
    speak: "🔊 Sebut",
    space: "Ruang",
    clear: "Padam",
    spelledHint: "Kekalkan isyarat huruf (A–Z) selama ~0.8 saat untuk ditambah secara automatik.",
    pipelineTitle: "Saluran AI Web Aktif",
    pipeHandTitle: "Pengesan Titik Tangan",
    pipeHandDesc: "Penjejak dwi-tangan 21 titik MediaPipe (models/hand_landmarker.task)",
    pipeModelTitle: "Pengelas Jujukan LSTM",
    pipeModelDesc: "Model temporal 5-bingkai × 126-ciri (pemberat msl_gesture.tflite)",
    pipeDataTitle: "Set Data Latihan MSL",
    pipeDataDesc: (samples, classes) =>
      `${samples.toLocaleString()} jujukan • ${classes} kelas (data/sequences.npz)`,
    datasetTitle: "Pustaka Isyarat & Set Data MSL",
    testRandom: "▶ Uji Sampel Rawak",
    searchPlaceholder: "Cari isyarat…",
    searchAria: "Cari isyarat",
    allTab: (n) => `Semua (${n})`,
    wordsTab: (n) => `Perkataan (${n})`,
    lettersTab: (n) => `A–Z (${n})`,
    datasetMeta: (samples, classes) =>
      `${samples.toLocaleString()} jujukan merangkumi ${classes} kelas (klik kad untuk uji)`,
    samplesUnit: "sampel",
    oneHand: "1 tangan",
    twoHands: "2 tangan",
    statusLoading: "Memuatkan Model AI & Tangan…",
    statusReady: "AI Sedia (Kamera + Model Aktif)",
    statusDatasetOnly: "Model Sedia (Kamera Dijeda / Tiada)",
    statusHandError: "Pengesan Tangan Gagal (Mod Sampel Sahaja)",
    statusModelError: "Gagal memuatkan model",
    cameraStarting: "Meminta kebenaran kamera…",
    cameraDenied: "Kebenaran kamera ditolak atau tiada. Anda masih boleh menguji sampel data di sebelah kanan.",
    handsChip: (n) => `Tangan: ${n}`,
    seqChip: (n) => `Jujukan: ${n}/${SEQUENCE_LEN}`,
    readyBadge: "SEDIA",
    errBadge: "RALAT",
    loadingBadge: "TUNGGU",
  },
};

// ── DOM References ──────────────────────────────────────────────────────
const el = {
  appTitle: document.getElementById("appTitle"),
  appSubtitle: document.getElementById("appSubtitle"),
  modelStatusDot: document.getElementById("modelStatusDot"),
  modelStatusText: document.getElementById("modelStatusText"),
  langSwitchBtn: document.getElementById("langSwitchBtn"),
  langFlag: document.getElementById("langFlag"),
  langSwitchText: document.getElementById("langSwitchText"),
  liveBadge: document.getElementById("liveBadge"),
  cameraLabel: document.getElementById("cameraLabel"),
  chipFps: document.getElementById("chipFps"),
  chipLatency: document.getElementById("chipLatency"),
  chipHands: document.getElementById("chipHands"),
  chipSeq: document.getElementById("chipSeq"),
  cameraViewport: document.getElementById("cameraViewport"),
  cameraVideo: document.getElementById("cameraVideo"),
  overlayCanvas: document.getElementById("overlayCanvas"),
  cameraPlaceholder: document.getElementById("cameraPlaceholder"),
  placeholderText: document.getElementById("placeholderText"),
  retryCameraBtn: document.getElementById("retryCameraBtn"),
  toggleCameraBtn: document.getElementById("toggleCameraBtn"),
  toggleSkeletonBtn: document.getElementById("toggleSkeletonBtn"),
  toggleFocusBtn: document.getElementById("toggleFocusBtn"),
  subtitleEyebrow: document.getElementById("subtitleEyebrow"),
  confidenceText: document.getElementById("confidenceText"),
  confidenceBar: document.getElementById("confidenceBar"),
  subtitleValue: document.getElementById("subtitleValue"),
  subtitleAlt: document.getElementById("subtitleAlt"),
  topPreds: document.getElementById("topPreds"),
  spelledLabel: document.getElementById("spelledLabel"),
  spelledOutput: document.getElementById("spelledOutput"),
  spelledHint: document.getElementById("spelledHint"),
  speakBtn: document.getElementById("speakBtn"),
  spaceBtn: document.getElementById("spaceBtn"),
  backspaceBtn: document.getElementById("backspaceBtn"),
  clearBtn: document.getElementById("clearBtn"),
  pipelineTitle: document.getElementById("pipelineTitle"),
  pipeHandState: document.getElementById("pipeHandState"),
  pipeHandTitle: document.getElementById("pipeHandTitle"),
  pipeHandDesc: document.getElementById("pipeHandDesc"),
  pipeModelState: document.getElementById("pipeModelState"),
  pipeModelTitle: document.getElementById("pipeModelTitle"),
  pipeModelDesc: document.getElementById("pipeModelDesc"),
  pipeDataState: document.getElementById("pipeDataState"),
  pipeDataTitle: document.getElementById("pipeDataTitle"),
  pipeDataDesc: document.getElementById("pipeDataDesc"),
  datasetTitle: document.getElementById("datasetTitle"),
  datasetMeta: document.getElementById("datasetMeta"),
  demoCycleBtn: document.getElementById("demoCycleBtn"),
  tabAll: document.getElementById("tabAll"),
  tabWords: document.getElementById("tabWords"),
  tabLetters: document.getElementById("tabLetters"),
  signSearch: document.getElementById("signSearch"),
  signGrid: document.getElementById("signGrid"),
};

// ── Pure JS LSTM Model Runner ──────────────────────────────────────────
class MslWebModel {
  constructor(meta, weightsBuffer) {
    this.meta = meta;
    this.labels = meta.labels;
    this.weights = {};
    for (const [name, info] of Object.entries(meta.tensors)) {
      this.weights[name] = new Float32Array(
        weightsBuffer,
        info.byteOffset,
        info.length
      );
    }
  }

  static async load() {
    const metaRes = await fetch("./models/msl_model.json");
    if (!metaRes.ok) throw new Error("Failed to load models/msl_model.json");
    const meta = await metaRes.json();

    const binRes = await fetch(`./${meta.weightsFile}`);
    if (!binRes.ok) throw new Error(`Failed to load ${meta.weightsFile}`);
    const buffer = await binRes.arrayBuffer();

    return new MslWebModel(meta, buffer);
  }

  predict(sequenceFrames) {
    const {
      lstm1_kernel, lstm1_recurrent, lstm1_bias,
      bn1_scale, bn1_bias,
      lstm2_kernel, lstm2_recurrent, lstm2_bias,
      dense1_kernel, dense1_bias,
      output_kernel, output_bias,
    } = this.weights;

    // 1. LSTM1 (5 x 126 -> 5 x 128)
    const seq1 = this._runLstm(
      sequenceFrames,
      SEQUENCE_LEN,
      FEATURE_DIM,
      128,
      lstm1_kernel,
      lstm1_recurrent,
      lstm1_bias,
      true
    );

    // 2. Folded BatchNorm1
    for (let t = 0; t < SEQUENCE_LEN; t++) {
      const base = t * 128;
      for (let u = 0; u < 128; u++) {
        seq1[base + u] = seq1[base + u] * bn1_scale[u] + bn1_bias[u];
      }
    }

    // 3. LSTM2 (5 x 128 -> 64)
    const h2 = this._runLstm(
      seq1,
      SEQUENCE_LEN,
      128,
      64,
      lstm2_kernel,
      lstm2_recurrent,
      lstm2_bias,
      false
    );

    // 4. Dense1 + ReLU (64 -> 128)
    const d1 = new Float32Array(128);
    for (let o = 0; o < 128; o++) {
      let sum = dense1_bias[o];
      const row = o * 64;
      for (let i = 0; i < 64; i++) {
        sum += h2[i] * dense1_kernel[row + i];
      }
      d1[o] = sum > 0 ? sum : 0;
    }

    // 5. Output Dense + Softmax (128 -> 34)
    const numClasses = this.labels.length;
    const logits = new Float32Array(numClasses);
    let maxLogit = -Infinity;
    for (let o = 0; o < numClasses; o++) {
      let sum = output_bias[o];
      const row = o * 128;
      for (let i = 0; i < 128; i++) {
        sum += d1[i] * output_kernel[row + i];
      }
      logits[o] = sum;
      if (sum > maxLogit) maxLogit = sum;
    }

    const probs = new Float32Array(numClasses);
    let expSum = 0;
    for (let o = 0; o < numClasses; o++) {
      const e = Math.exp(logits[o] - maxLogit);
      probs[o] = e;
      expSum += e;
    }
    for (let o = 0; o < numClasses; o++) {
      probs[o] /= expSum;
    }
    return probs;
  }

  _runLstm(inputs, steps, inDim, units, kernel, recurrent, bias, returnSequences) {
    const h = new Float32Array(units);
    const c = new Float32Array(units);
    const gateDim = units * 4;
    const gates = new Float32Array(gateDim);
    const seqOut = returnSequences ? new Float32Array(steps * units) : null;

    for (let t = 0; t < steps; t++) {
      const xOffset = t * inDim;
      for (let g = 0; g < gateDim; g++) {
        let sum = bias[g];
        const kRow = g * inDim;
        for (let i = 0; i < inDim; i++) {
          sum += inputs[xOffset + i] * kernel[kRow + i];
        }
        const rRow = g * units;
        for (let j = 0; j < units; j++) {
          sum += h[j] * recurrent[rRow + j];
        }
        gates[g] = sum;
      }

      for (let u = 0; u < units; u++) {
        const iGate = sigmoid(gates[u]);
        const fGate = sigmoid(gates[units + u]);
        const cCand = Math.tanh(gates[units * 2 + u]);
        const oGate = sigmoid(gates[units * 3 + u]);

        const nextC = fGate * c[u] + iGate * cCand;
        const nextH = oGate * Math.tanh(nextC);
        c[u] = nextC;
        h[u] = nextH;

        if (returnSequences) {
          seqOut[t * units + u] = nextH;
        }
      }
    }
    return returnSequences ? seqOut : h;
  }
}

function sigmoid(x) {
  if (x < -60) return 0;
  if (x > 60) return 1;
  return 1 / (1 + Math.exp(-x));
}

// ── Feature Extraction (exact match to hand_utils.py) ───────────────────
function normalizeHand(landmarks) {
  const wrist = landmarks[WRIST];
  const midMcp = landmarks[MIDDLE_MCP];

  const dx = midMcp.x - wrist.x;
  const dy = midMcp.y - wrist.y;
  const dz = (midMcp.z || 0) - (wrist.z || 0);
  const scale = Math.max(Math.hypot(dx, dy, dz), 1e-6);

  const out = new Float32Array(SINGLE_HAND_DIM);
  for (let i = 0; i < NUM_LANDMARKS; i++) {
    const lm = landmarks[i];
    out[i * 3] = (lm.x - wrist.x) / scale;
    out[i * 3 + 1] = (lm.y - wrist.y) / scale;
    out[i * 3 + 2] = ((lm.z || 0) - (wrist.z || 0)) / scale;
  }
  return out;
}

function sortHandsConsistent(hands) {
  if (hands.length <= 1) return hands;
  // Sort left-to-right by wrist X so MediaPipe cannot flip hand slots
  // mid-sequence inside the 5-frame LSTM window.
  return [...hands].sort((a, b) => a[WRIST].x - b[WRIST].x);
}

function buildFeatureVector(hands) {
  const out = new Float32Array(FEATURE_DIM);
  const count = Math.min(hands.length, NUM_HANDS);
  for (let h = 0; h < count; h++) {
    const norm = normalizeHand(hands[h]);
    out.set(norm, h * SINGLE_HAND_DIM);
  }
  return out;
}

function predictSequenceWithOrderCheck(model, seqBuffer, hasTwoHands) {
  const flat = new Float32Array(SEQUENCE_LEN * FEATURE_DIM);
  for (let i = 0; i < SEQUENCE_LEN; i++) {
    flat.set(seqBuffer[i], i * FEATURE_DIM);
  }
  const probs = model.predict(flat);
  if (!hasTwoHands) return probs;

  // Some two-hand signs (e.g. "help") are sensitive to which hand occupies
  // slot 0 vs slot 1. Evaluate the consistently swapped sequence and keep it
  // only when it yields a clearly stronger confident prediction.
  const flatSwapped = new Float32Array(SEQUENCE_LEN * FEATURE_DIM);
  for (let i = 0; i < SEQUENCE_LEN; i++) {
    const frame = seqBuffer[i];
    const base = i * FEATURE_DIM;
    flatSwapped.set(frame.subarray(SINGLE_HAND_DIM, FEATURE_DIM), base);
    flatSwapped.set(frame.subarray(0, SINGLE_HAND_DIM), base + SINGLE_HAND_DIM);
  }
  const probsSwapped = model.predict(flatSwapped);

  let maxOrig = 0;
  let maxSwap = 0;
  for (let i = 0; i < probs.length; i++) {
    if (probs[i] > maxOrig) maxOrig = probs[i];
    if (probsSwapped[i] > maxSwap) maxSwap = probsSwapped[i];
  }
  if (maxSwap >= CONFIDENCE_THRESHOLD && maxSwap > maxOrig + 0.08) {
    return probsSwapped;
  }
  return probs;
}

// ── Application State ───────────────────────────────────────────────────
const state = {
  lang: "en",
  model: null,
  handLandmarker: null,
  dataset: null,
  cameraActive: false,
  cameraStream: null,
  showSkeleton: true,
  dimVideo: false,
  filter: "all",
  searchQuery: "",
  seqBuffer: [],
  probHistory: [],
  lowConfStreak: 0,
  lastHandSeenMs: 0,
  currentLabel: "",
  currentConf: 0,
  topPreds: [],
  spelledText: "",
  lastStableLetter: "",
  letterStartMs: 0,
  letterAdded: false,
  demoUntilMs: 0,
  handState: "loading",
  modelState: "loading",
  dataState: "loading",
  cameraStatusKey: "starting",
  lastHandsCount: 0,
  lastSeqCount: 0,
  lastRenderedHands: [],
  hasSnapshotFrame: false,
  handDelegate: "GPU",
  cpuFallbackTried: false,
  visionAssets: null,
  lastVideoTime: -1,
  lastTimestampMs: 0,
  fpsWindow: [],
};

// Offscreen canvas holding the exact mirrored webcam frame passed to MediaPipe.
// Drawing this same canvas beneath the skeleton guarantees 0-frame lag and exact
// coordinate lock between the hand image and the skeleton overlay.
const mirrorCanvas = document.createElement("canvas");
mirrorCanvas.width = 640;
mirrorCanvas.height = 480;
const mirrorCtx = mirrorCanvas.getContext("2d", { alpha: false, willReadFrequently: false });
const overlayCtx = el.overlayCanvas.getContext("2d", { alpha: false });

// ── Label Formatting & Translations ─────────────────────────────────────
function formatSignDisplay(label, lang) {
  if (!label) return { primary: "", secondary: "" };
  const t = UI_TEXT[lang];
  const otherLang = lang === "en" ? "ms" : "en";

  if (label.length === 1 && /^[A-Za-z]$/.test(label)) {
    const upper = label.toUpperCase();
    return {
      primary: `${t.letterPrefix}: ${upper}`,
      secondary: `${UI_TEXT[otherLang].letterPrefix}: ${upper}`,
      spoken: upper,
    };
  }

  const entry = SIGN_TRANSLATIONS[label];
  if (entry) {
    return {
      primary: `${t.signPrefix}: ${entry[lang].toUpperCase()}`,
      secondary: `${UI_TEXT[otherLang].signPrefix}: ${entry[otherLang]}`,
      spoken: entry[lang],
    };
  }

  const pretty = label.replace(/_/g, " ").toUpperCase();
  return { primary: `${t.signPrefix}: ${pretty}`, secondary: "", spoken: pretty };
}

function getShortSignLabel(label, lang) {
  if (label.length === 1 && /^[A-Za-z]$/.test(label)) return label.toUpperCase();
  return SIGN_TRANSLATIONS[label]?.[lang] || label.replace(/_/g, " ");
}

// ── UI Rendering ────────────────────────────────────────────────────────
function applyLanguage() {
  const t = UI_TEXT[state.lang];
  document.documentElement.lang = state.lang;
  document.title = t.pageTitle;

  el.appTitle.textContent = t.appTitle;
  el.appSubtitle.textContent = t.appSubtitle;
  el.langFlag.textContent = t.langFlag;
  el.langSwitchText.textContent = t.langSwitchText;
  el.langSwitchBtn.setAttribute("aria-label", t.langSwitchAria);
  el.cameraLabel.textContent = t.cameraLabel;
  el.liveBadge.textContent = state.cameraActive ? t.liveOnline : t.liveOffline;
  el.liveBadge.classList.toggle("live", state.cameraActive);

  el.chipHands.textContent = t.handsChip(state.lastHandsCount);
  el.chipSeq.textContent = t.seqChip(state.lastSeqCount);

  if (state.cameraStatusKey === "starting") {
    el.placeholderText.textContent = t.cameraStarting;
  } else if (state.cameraStatusKey === "denied") {
    el.placeholderText.textContent = t.cameraDenied;
  } else if (state.cameraStatusKey === "paused") {
    el.placeholderText.textContent = t.liveOffline;
  }

  el.toggleCameraBtn.textContent = state.cameraActive ? t.pauseCamera : t.resumeCamera;
  el.retryCameraBtn.textContent = t.enableCamera;
  el.toggleSkeletonBtn.textContent = state.showSkeleton ? t.skeletonOn : t.skeletonOff;
  el.toggleFocusBtn.textContent = state.dimVideo ? t.focusOn : t.focusOff;

  el.subtitleEyebrow.textContent = t.subtitleEyebrow;
  el.spelledLabel.textContent = t.spelledLabel;
  el.speakBtn.textContent = t.speak;
  el.spaceBtn.textContent = t.space;
  el.clearBtn.textContent = t.clear;
  el.spelledHint.textContent = t.spelledHint;

  el.pipelineTitle.textContent = t.pipelineTitle;
  el.pipeHandTitle.textContent = t.pipeHandTitle;
  el.pipeHandDesc.textContent = t.pipeHandDesc;
  el.pipeModelTitle.textContent = t.pipeModelTitle;
  el.pipeModelDesc.textContent = t.pipeModelDesc;
  el.pipeDataTitle.textContent = t.pipeDataTitle;
  el.datasetTitle.textContent = t.datasetTitle;
  el.demoCycleBtn.textContent = t.testRandom;
  el.signSearch.placeholder = t.searchPlaceholder;
  el.signSearch.setAttribute("aria-label", t.searchAria);

  if (state.dataset) {
    el.pipeDataDesc.textContent = t.pipeDataDesc(
      state.dataset.totalSamples,
      state.dataset.numClasses
    );
  } else {
    el.pipeDataDesc.textContent = t.pipeDataDesc(9399, 34);
  }

  updatePipelineBadges();
  updateStatusHeader();
  updateSubtitleUI();
  renderDatasetSection();
}

function updatePipelineBadges() {
  const t = UI_TEXT[state.lang];
  const mapBadge = (node, status) => {
    node.className = "pipe-badge";
    if (status === "ok") {
      node.classList.add("ok");
      node.textContent = t.readyBadge;
    } else if (status === "err") {
      node.classList.add("err");
      node.textContent = t.errBadge;
    } else {
      node.textContent = t.loadingBadge;
    }
  };
  mapBadge(el.pipeHandState, state.handState);
  mapBadge(el.pipeModelState, state.modelState);
  mapBadge(el.pipeDataState, state.dataState);
}

function updateStatusHeader() {
  const t = UI_TEXT[state.lang];
  el.modelStatusDot.className = "status-dot";
  if (state.modelState === "loading" || state.handState === "loading") {
    el.modelStatusDot.classList.add("loading");
    el.modelStatusText.textContent = t.statusLoading;
  } else if (state.modelState === "err") {
    el.modelStatusDot.classList.add("error");
    el.modelStatusText.textContent = t.statusModelError;
  } else if (state.handState === "err") {
    el.modelStatusDot.classList.add("error");
    el.modelStatusText.textContent = t.statusHandError;
  } else if (state.modelState === "ok" && state.cameraActive) {
    el.modelStatusDot.classList.add("ready");
    el.modelStatusText.textContent = t.statusReady;
  } else {
    el.modelStatusDot.classList.add("ready");
    el.modelStatusText.textContent = t.statusDatasetOnly;
  }
}

function updateSubtitleUI() {
  const t = UI_TEXT[state.lang];
  const pct = Math.round(state.currentConf * 100);
  el.confidenceText.textContent = `${pct}%`;
  el.confidenceBar.style.width = `${pct}%`;

  if (state.currentLabel) {
    const formatted = formatSignDisplay(state.currentLabel, state.lang);
    el.subtitleValue.textContent = formatted.primary;
    el.subtitleValue.classList.remove("idle");
    el.subtitleAlt.textContent = formatted.secondary;
  } else {
    el.subtitleValue.textContent = t.idleSubtitle;
    el.subtitleValue.classList.add("idle");
    el.subtitleAlt.textContent = "";
  }

  el.spelledOutput.textContent = state.spelledText || "—";

  // Top 3 pills
  el.topPreds.innerHTML = "";
  for (const item of state.topPreds) {
    const pill = document.createElement("span");
    pill.className = "pred-pill";
    const name = getShortSignLabel(item.label, state.lang);
    pill.innerHTML = `<strong>${name}</strong> ${(item.prob * 100).toFixed(0)}%`;
    el.topPreds.appendChild(pill);
  }

  // Highlight active sign card
  document.querySelectorAll(".sign-card").forEach((card) => {
    card.classList.toggle("active-match", card.dataset.label === state.currentLabel);
  });
}

// ── Mini Hand SVG Preview from Dataset Sequences ────────────────────────
function createHandPreviewSvg(sampleSequence) {
  const frame0 = sampleSequence[0];
  const pts = [];
  for (let i = 0; i < NUM_LANDMARKS; i++) {
    pts.push([frame0[i * 3], frame0[i * 3 + 1]]);
  }

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const [x, y] of pts) {
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  const span = Math.max(maxX - minX, maxY - minY, 0.5);
  const mapX = (x) => 12 + ((x - minX) / span) * 76;
  const mapY = (y) => 8 + ((y - minY) / span) * 44;

  const lines = HAND_CONNECTIONS.map(([a, b]) => {
    const [x1, y1] = [mapX(pts[a][0]).toFixed(1), mapY(pts[a][1]).toFixed(1)];
    const [x2, y2] = [mapX(pts[b][0]).toFixed(1), mapY(pts[b][1]).toFixed(1)];
    return `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#22d3ee" stroke-width="1.6" stroke-linecap="round"/>`;
  }).join("");

  const dots = pts
    .map(([x, y]) => `<circle cx="${mapX(x).toFixed(1)}" cy="${mapY(y).toFixed(1)}" r="1.8" fill="#34d399"/>`)
    .join("");

  return `<svg class="sign-preview" viewBox="0 0 100 60" aria-hidden="true">${lines}${dots}</svg>`;
}

function renderDatasetSection() {
  if (!state.dataset) return;
  const t = UI_TEXT[state.lang];
  const classes = state.dataset.classes;

  const wordsCount = classes.filter((c) => c.type === "word").length;
  const lettersCount = classes.filter((c) => c.type === "letter").length;

  el.tabAll.textContent = t.allTab(classes.length);
  el.tabWords.textContent = t.wordsTab(wordsCount);
  el.tabLetters.textContent = t.lettersTab(lettersCount);
  el.datasetMeta.textContent = t.datasetMeta(state.dataset.totalSamples, state.dataset.numClasses);
  el.pipeDataDesc.textContent = t.pipeDataDesc(
    state.dataset.totalSamples,
    state.dataset.numClasses
  );

  const q = state.searchQuery.trim().toLowerCase();
  const filtered = classes.filter((item) => {
    if (state.filter !== "all" && item.type !== state.filter) return false;
    if (!q) return true;
    const en = getShortSignLabel(item.label, "en").toLowerCase();
    const ms = getShortSignLabel(item.label, "ms").toLowerCase();
    return item.label.toLowerCase().includes(q) || en.includes(q) || ms.includes(q);
  });

  el.signGrid.innerHTML = "";
  for (const item of filtered) {
    const card = document.createElement("button");
    card.type = "button";
    card.className = "sign-card";
    card.dataset.label = item.label;
    if (item.label === state.currentLabel) card.classList.add("active-match");

    const title = item.type === "letter" ? item.label : getShortSignLabel(item.label, state.lang);
    const otherLang = state.lang === "en" ? "ms" : "en";
    const sub = item.type === "word"
      ? getShortSignLabel(item.label, otherLang)
      : (item.twoHands ? t.twoHands : t.oneHand);

    card.innerHTML = `
      <div class="sign-card-top">
        <span class="sign-name">${title}</span>
        <span class="sign-count">${item.count} ${t.samplesUnit}</span>
      </div>
      <div class="sign-sub">${sub}</div>
      ${createHandPreviewSvg(item.sampleSequence)}
    `;
    card.addEventListener("click", () => runDatasetSample(item));
    el.signGrid.appendChild(card);
  }
}

// ── Test a Real Sample from data/sequences.npz ──────────────────────────
function runDatasetSample(item) {
  if (!state.model) return;

  const flat = new Float32Array(SEQUENCE_LEN * FEATURE_DIM);
  for (let t = 0; t < SEQUENCE_LEN; t++) {
    flat.set(item.sampleSequence[t], t * FEATURE_DIM);
  }

  const t0 = performance.now();
  const probs = state.model.predict(flat);
  const inferMs = performance.now() - t0;

  applyPredictionProbs(probs, inferMs, true);
  state.demoUntilMs = performance.now() + 2600;
  state.lastSeqCount = SEQUENCE_LEN;
  el.chipSeq.textContent = UI_TEXT[state.lang].seqChip(SEQUENCE_LEN);
  el.chipLatency.textContent = `${inferMs.toFixed(1)} ms`;
}

// ── Prediction Post-Processing & Word Builder ───────────────────────────
function resetPredictionState(clearSubtitle = true) {
  state.seqBuffer = [];
  state.probHistory = [];
  state.lowConfStreak = 0;
  state.lastSeqCount = 0;
  state.lastStableLetter = "";
  state.letterAdded = false;
  el.chipSeq.textContent = UI_TEXT[state.lang].seqChip(0);
  if (clearSubtitle) {
    state.currentLabel = "";
    state.currentConf = 0;
    state.topPreds = [];
    updateSubtitleUI();
  }
}

function applyPredictionProbs(probs, inferMs, forceImmediate = false) {
  let effectiveProbs = probs;

  if (forceImmediate) {
    state.probHistory = [new Float32Array(probs)];
    state.lowConfStreak = 0;
  } else {
    state.probHistory.push(probs);
    if (state.probHistory.length > PROB_SMOOTH_WINDOW) {
      state.probHistory.shift();
    }
    const n = state.probHistory.length;
    const avg = new Float32Array(probs.length);
    for (let k = 0; k < n; k++) {
      const p = state.probHistory[k];
      for (let i = 0; i < avg.length; i++) {
        avg[i] += p[i];
      }
    }
    const invN = 1 / n;
    for (let i = 0; i < avg.length; i++) {
      avg[i] *= invN;
    }
    effectiveProbs = avg;
  }

  const ranked = Array.from(effectiveProbs, (prob, idx) => ({
    label: state.model.labels[idx],
    prob,
  })).sort((a, b) => b.prob - a.prob);

  state.topPreds = ranked.slice(0, 3);
  const best = ranked[0];

  if (forceImmediate) {
    state.currentLabel = best.label;
    state.currentConf = best.prob;
  } else if (best.prob >= CONFIDENCE_THRESHOLD) {
    state.currentLabel = best.label;
    state.currentConf = best.prob;
    state.lowConfStreak = 0;
  } else {
    if (best.prob < LOW_CONF_CLEAR_THRESHOLD) {
      state.lowConfStreak += 1;
    } else {
      state.lowConfStreak = 0;
    }
    if (state.lowConfStreak >= LOW_CONF_CLEAR_FRAMES) {
      state.currentLabel = "";
      state.currentConf = best.prob;
    } else if (state.currentLabel) {
      // Keep displayed confidence honest while transitioning
      const activeEntry = ranked.find((r) => r.label === state.currentLabel);
      state.currentConf = activeEntry ? activeEntry.prob : best.prob;
    } else {
      state.currentConf = best.prob;
    }
  }

  // Automatic fingerspelling word builder (matches recognize.py)
  const now = performance.now();
  const lbl = state.currentLabel;
  if (
    lbl &&
    lbl.length === 1 &&
    /^[A-Za-z]$/.test(lbl) &&
    state.currentConf >= LETTER_CONFIDENCE_THRESHOLD
  ) {
    if (lbl !== state.lastStableLetter) {
      state.lastStableLetter = lbl;
      state.letterStartMs = now;
      state.letterAdded = false;
    } else if (!state.letterAdded && now - state.letterStartMs > LETTER_HOLD_MS) {
      state.spelledText += lbl.toUpperCase();
      state.letterAdded = true;
    }
  } else if (!lbl) {
    state.lastStableLetter = "";
    state.letterAdded = false;
  }

  el.chipLatency.textContent = `${inferMs.toFixed(1)} ms`;
  updateSubtitleUI();
}

// ── Synchronized Frame + Skeleton Drawing ───────────────────────────────
function syncOverlayCanvasSize() {
  const w = Math.max(1, el.cameraViewport.clientWidth);
  const h = Math.max(1, el.cameraViewport.clientHeight);
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const targetW = Math.round(w * dpr);
  const targetH = Math.round(h * dpr);
  if (el.overlayCanvas.width !== targetW || el.overlayCanvas.height !== targetH) {
    el.overlayCanvas.width = targetW;
    el.overlayCanvas.height = targetH;
  }
  overlayCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { w, h };
}

function renderFrameAndSkeleton(frameCanvas, hands) {
  const { w, h } = syncOverlayCanvasSize();

  overlayCtx.fillStyle = "#020617";
  overlayCtx.fillRect(0, 0, w, h);

  if (!frameCanvas) return;

  // Match object-fit: cover mapping between the mirrored snapshot and viewport
  const fw = frameCanvas.width || w;
  const fh = frameCanvas.height || h;
  const frameAspect = fw / fh;
  const viewAspect = w / h;
  let drawW = w;
  let drawH = h;
  let offsetX = 0;
  let offsetY = 0;
  if (frameAspect > viewAspect) {
    drawW = h * frameAspect;
    offsetX = (w - drawW) / 2;
  } else {
    drawH = w / frameAspect;
    offsetY = (h - drawH) / 2;
  }

  // Draw the EXACT frame that MediaPipe inspected so the skeleton is
  // mathematically locked to the hand with 0 ms drift or lag.
  overlayCtx.drawImage(frameCanvas, offsetX, offsetY, drawW, drawH);

  if (state.dimVideo) {
    overlayCtx.fillStyle = "rgba(2, 6, 23, 0.68)";
    overlayCtx.fillRect(0, 0, w, h);
  }

  if (!state.showSkeleton || !hands.length) return;

  hands.forEach((hand, hi) => {
    const color = HAND_COLORS[hi % HAND_COLORS.length];
    overlayCtx.strokeStyle = color;
    overlayCtx.lineWidth = 2.6;
    overlayCtx.lineCap = "round";
    overlayCtx.lineJoin = "round";

    overlayCtx.beginPath();
    for (const [a, b] of HAND_CONNECTIONS) {
      const pa = hand[a];
      const pb = hand[b];
      overlayCtx.moveTo(offsetX + pa.x * drawW, offsetY + pa.y * drawH);
      overlayCtx.lineTo(offsetX + pb.x * drawW, offsetY + pb.y * drawH);
    }
    overlayCtx.stroke();

    overlayCtx.fillStyle = "#ffffff";
    overlayCtx.strokeStyle = color;
    overlayCtx.lineWidth = 1.6;
    for (const lm of hand) {
      overlayCtx.beginPath();
      overlayCtx.arc(offsetX + lm.x * drawW, offsetY + lm.y * drawH, 4.2, 0, Math.PI * 2);
      overlayCtx.fill();
      overlayCtx.stroke();
    }
  });
}

// ── Webcam & Real-Time Processing Loop ──────────────────────────────────
async function startCamera() {
  state.cameraStatusKey = "starting";
  el.cameraPlaceholder.classList.remove("hidden");
  el.placeholderText.textContent = UI_TEXT[state.lang].cameraStarting;
  el.retryCameraBtn.classList.add("hidden");

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false,
    });
    state.cameraStream = stream;
    el.cameraVideo.srcObject = stream;
    await el.cameraVideo.play();
    state.cameraActive = true;
    state.cameraStatusKey = "";
    state.lastVideoTime = -1;
    el.cameraPlaceholder.classList.add("hidden");
    applyLanguage();
    requestAnimationFrame(processVideoLoop);
  } catch (err) {
    console.error("Camera error:", err);
    state.cameraActive = false;
    state.cameraStatusKey = "denied";
    el.placeholderText.textContent = UI_TEXT[state.lang].cameraDenied;
    el.retryCameraBtn.classList.remove("hidden");
    applyLanguage();
  }
}

function stopCamera() {
  if (state.cameraStream) {
    state.cameraStream.getTracks().forEach((track) => track.stop());
    state.cameraStream = null;
  }
  el.cameraVideo.srcObject = null;
  state.cameraActive = false;
  state.cameraStatusKey = "paused";
  state.lastVideoTime = -1;
  state.lastHandsCount = 0;
  state.lastRenderedHands = [];
  state.hasSnapshotFrame = false;
  renderFrameAndSkeleton(null, []);
  el.cameraPlaceholder.classList.remove("hidden");
  el.placeholderText.textContent = UI_TEXT[state.lang].liveOffline;
  applyLanguage();
}

function syncMirrorCanvasSize(video) {
  const vw = video.videoWidth || 640;
  const vh = video.videoHeight || 480;
  const targetW = Math.min(vw, DETECT_MAX_WIDTH);
  const targetH = Math.max(1, Math.round((targetW * vh) / vw));
  if (mirrorCanvas.width !== targetW || mirrorCanvas.height !== targetH) {
    mirrorCanvas.width = targetW;
    mirrorCanvas.height = targetH;
  }
}

async function fallbackToCpuHandLandmarker() {
  if (state.cpuFallbackTried || !state.visionAssets) return;
  state.cpuFallbackTried = true;
  try {
    const { HandLandmarker, vision } = state.visionAssets;
    const modelAssetPath = new URL("./models/hand_landmarker.task", window.location.href).href;
    state.handLandmarker?.close?.();
    state.handLandmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath, delegate: "CPU" },
      runningMode: "VIDEO",
      numHands: NUM_HANDS,
      minHandDetectionConfidence: 0.55,
      minHandPresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
    state.handDelegate = "CPU";
    state.handState = "ok";
    console.warn("HandLandmarker switched to CPU delegate.");
  } catch (err) {
    console.error("HandLandmarker CPU fallback error:", err);
    state.handLandmarker = null;
    state.handState = "err";
  } finally {
    updatePipelineBadges();
    updateStatusHeader();
  }
}

function processVideoLoop() {
  if (!state.cameraActive) return;

  const video = el.cameraVideo;
  const now = performance.now();

  if (video.readyState >= 2 && video.currentTime !== state.lastVideoTime) {
    state.lastVideoTime = video.currentTime;

    syncMirrorCanvasSize(video);

    // Mirror horizontally onto offscreen canvas to match cv2.flip(frame, 1)
    mirrorCtx.save();
    mirrorCtx.translate(mirrorCanvas.width, 0);
    mirrorCtx.scale(-1, 1);
    mirrorCtx.drawImage(video, 0, 0, mirrorCanvas.width, mirrorCanvas.height);
    mirrorCtx.restore();
    state.hasSnapshotFrame = true;

    if (!state.handLandmarker) {
      // Still show live mirrored video while MediaPipe is loading or unavailable
      state.lastRenderedHands = [];
      renderFrameAndSkeleton(mirrorCanvas, []);
      requestAnimationFrame(processVideoLoop);
      return;
    }

    try {
      const d0 = performance.now();
      state.lastTimestampMs = Math.max(state.lastTimestampMs + 1, Math.floor(d0));
      const result = state.handLandmarker.detectForVideo(mirrorCanvas, state.lastTimestampMs);
      const detectMs = performance.now() - d0;

      const rawHands = result?.landmarks || [];
      const hands = sortHandsConsistent(rawHands);
      state.lastRenderedHands = hands;

      // Render the exact snapshot frame + its detected landmarks together
      renderFrameAndSkeleton(mirrorCanvas, hands);

      state.lastHandsCount = hands.length;
      el.chipHands.textContent = UI_TEXT[state.lang].handsChip(hands.length);

      if (hands.length > 0) {
        state.lastHandSeenMs = now;
        const feat = buildFeatureVector(hands);
        state.seqBuffer.push(feat);
        if (state.seqBuffer.length > SEQUENCE_LEN) state.seqBuffer.shift();
        state.lastSeqCount = state.seqBuffer.length;
        el.chipSeq.textContent = UI_TEXT[state.lang].seqChip(state.seqBuffer.length);

        if (state.seqBuffer.length === SEQUENCE_LEN && state.model) {
          const m0 = performance.now();
          const probs = predictSequenceWithOrderCheck(
            state.model,
            state.seqBuffer,
            hands.length >= 2
          );
          const inferMs = performance.now() - m0;
          applyPredictionProbs(probs, detectMs + inferMs, false);
        }
      } else {
        const missingMs = now - state.lastHandSeenMs;
        if (missingMs > BUFFER_RESET_MS && (state.seqBuffer.length > 0 || state.probHistory.length > 0)) {
          // Clear sequence buffer promptly so the next sign never mixes with old frames
          resetPredictionState(false);
        }
        if (now > state.demoUntilMs && missingMs > IDLE_RESET_MS) {
          if (state.currentLabel || state.topPreds.length > 0) {
            resetPredictionState(true);
          }
        }
      }

      // AI FPS tracking
      state.fpsWindow.push(now);
      while (state.fpsWindow.length > 0 && now - state.fpsWindow[0] > 1000) {
        state.fpsWindow.shift();
      }
      el.chipFps.textContent = `AI: ${state.fpsWindow.length} FPS`;
    } catch (err) {
      console.error("Frame detection error:", err);
      renderFrameAndSkeleton(mirrorCanvas, []);
      if (state.handDelegate === "GPU" && !state.cpuFallbackTried) {
        fallbackToCpuHandLandmarker();
      }
    }
  }

  requestAnimationFrame(processVideoLoop);
}

// ── Speech Synthesis (English / Bahasa Melayu) ──────────────────────────
function speakCurrentText() {
  if (!("speechSynthesis" in window)) return;
  const textToSpeak = state.spelledText.trim()
    || (state.currentLabel ? formatSignDisplay(state.currentLabel, state.lang).spoken : "");
  if (!textToSpeak) return;

  window.speechSynthesis.cancel();
  const utter = new SpeechSynthesisUtterance(textToSpeak);
  utter.lang = state.lang === "ms" ? "ms-MY" : "en-US";
  window.speechSynthesis.speak(utter);
}

// ── Initialization ──────────────────────────────────────────────────────
async function initHandLandmarker() {
  const { FilesetResolver, HandLandmarker } = await import(TASKS_VISION_URL);
  const vision = await FilesetResolver.forVisionTasks(TASKS_WASM_URL);
  state.visionAssets = { HandLandmarker, vision };
  const modelAssetPath = new URL("./models/hand_landmarker.task", window.location.href).href;

  try {
    const detector = await HandLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath, delegate: "GPU" },
      runningMode: "VIDEO",
      numHands: NUM_HANDS,
      minHandDetectionConfidence: 0.55,
      minHandPresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
    state.handDelegate = "GPU";
    return detector;
  } catch {
    state.cpuFallbackTried = true;
    const detector = await HandLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath, delegate: "CPU" },
      runningMode: "VIDEO",
      numHands: NUM_HANDS,
      minHandDetectionConfidence: 0.55,
      minHandPresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
    state.handDelegate = "CPU";
    return detector;
  }
}

async function initDataset() {
  const res = await fetch("./data/dataset_info.json");
  if (!res.ok) throw new Error("Failed to load data/dataset_info.json");
  return await res.json();
}

function wireEvents() {
  el.langSwitchBtn.addEventListener("click", () => {
    state.lang = state.lang === "en" ? "ms" : "en";
    applyLanguage();
  });

  el.toggleCameraBtn.addEventListener("click", () => {
    if (state.cameraActive) stopCamera();
    else startCamera();
  });

  el.retryCameraBtn.addEventListener("click", startCamera);

  el.toggleSkeletonBtn.addEventListener("click", () => {
    state.showSkeleton = !state.showSkeleton;
    el.toggleSkeletonBtn.classList.toggle("active", state.showSkeleton);
    if (state.hasSnapshotFrame) {
      renderFrameAndSkeleton(mirrorCanvas, state.lastRenderedHands);
    }
    applyLanguage();
  });

  el.toggleFocusBtn.addEventListener("click", () => {
    state.dimVideo = !state.dimVideo;
    el.toggleFocusBtn.classList.toggle("active", state.dimVideo);
    el.cameraViewport.classList.toggle("dim-video", state.dimVideo);
    if (state.hasSnapshotFrame) {
      renderFrameAndSkeleton(mirrorCanvas, state.lastRenderedHands);
    }
    applyLanguage();
  });

  if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver(() => {
      if (state.hasSnapshotFrame) {
        renderFrameAndSkeleton(mirrorCanvas, state.lastRenderedHands);
      } else {
        renderFrameAndSkeleton(null, []);
      }
    });
    ro.observe(el.cameraViewport);
  }

  el.speakBtn.addEventListener("click", speakCurrentText);

  el.spaceBtn.addEventListener("click", () => {
    state.spelledText += " ";
    updateSubtitleUI();
  });

  el.backspaceBtn.addEventListener("click", () => {
    state.spelledText = state.spelledText.slice(0, -1);
    updateSubtitleUI();
  });

  el.clearBtn.addEventListener("click", () => {
    state.spelledText = "";
    resetPredictionState(true);
  });

  document.querySelectorAll(".filter-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".filter-tab").forEach((t) => t.classList.remove("active"));
      tab.classList.add("active");
      state.filter = tab.dataset.filter;
      renderDatasetSection();
    });
  });

  el.signSearch.addEventListener("input", (e) => {
    state.searchQuery = e.target.value;
    renderDatasetSection();
  });

  el.demoCycleBtn.addEventListener("click", () => {
    if (!state.dataset?.classes?.length) return;
    const pool = state.dataset.classes;
    const picked = pool[Math.floor(Math.random() * pool.length)];
    runDatasetSample(picked);
  });

  window.addEventListener("keydown", (e) => {
    if (document.activeElement === el.signSearch) return;
    if (e.key === "c" || e.key === "C") {
      el.clearBtn.click();
    } else if (e.key === "b" || e.key === "B") {
      el.toggleFocusBtn.click();
    } else if (e.key === " ") {
      e.preventDefault();
      el.spaceBtn.click();
    } else if (e.key === "Backspace") {
      el.backspaceBtn.click();
    }
  });
}

async function bootstrap() {
  wireEvents();
  applyLanguage();

  const modelPromise = MslWebModel.load()
    .then((m) => {
      state.model = m;
      state.modelState = "ok";
    })
    .catch((err) => {
      console.error(err);
      state.modelState = "err";
    })
    .finally(() => {
      updatePipelineBadges();
      updateStatusHeader();
    });

  const dataPromise = initDataset()
    .then((ds) => {
      state.dataset = ds;
      state.dataState = "ok";
      renderDatasetSection();
    })
    .catch((err) => {
      console.error(err);
      state.dataState = "err";
    })
    .finally(updatePipelineBadges);

  const handPromise = initHandLandmarker()
    .then((detector) => {
      state.handLandmarker = detector;
      state.handState = "ok";
    })
    .catch((err) => {
      console.error("HandLandmarker init error:", err);
      state.handState = "err";
    })
    .finally(() => {
      updatePipelineBadges();
      updateStatusHeader();
    });

  const cameraPromise = startCamera();
  await Promise.all([modelPromise, dataPromise, handPromise, cameraPromise]);
}

window.addEventListener("load", bootstrap);
