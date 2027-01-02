// Top-level 7-tab workspace navigation
const navBtns = document.querySelectorAll(".nav-btn");
const mainSections = document.querySelectorAll(".main-section");
navBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    navBtns.forEach((b) => b.classList.remove("active"));
    mainSections.forEach((s) => s.classList.remove("active"));
    btn.classList.add("active");
    const target = btn.dataset.section;
    document.getElementById(`section-${target}`).classList.add("active");

    if (target === "hastanet") loadHastaNetConfig();
    if (target === "placement") loadPlacementConfig();
    if (target === "academic") {
      loadAcademicReferences();
      loadOverleafTemplates();
    }
    if (target === "nlu") runNluAnalysis(words.length ? words : nluInput.value || "hello how are you");
    if (target === "agentic") loadAgentConfig();
    if (target === "mlops") loadMlopsStatus();
    if (target === "cyber") loadCyberStatus();
    if (target === "n8n") {
      loadN8nConfig();
      loadN8nWorkflow();
      loadN8nLogs();
    }
    if (target === "analytics") {
      loadModelInfo();
      loadEmbeddings();
      loadDatasetStats();
    }
  });
});

// Input sub-tabs inside Section 1
const tabs = document.querySelectorAll(".tab");
const panels = document.querySelectorAll(".tab-panel");
tabs.forEach((tab) => {
  tab.addEventListener("click", () => {
    tabs.forEach((t) => t.classList.remove("active"));
    panels.forEach((p) => p.classList.remove("active"));
    tab.classList.add("active");
    document.getElementById(`panel-${tab.dataset.tab}`).classList.add("active");
  });
});

// Core DOM
const videoStage = document.getElementById("video-stage");
const roiBox = document.getElementById("roi-box");
const video = document.getElementById("webcam");
const cameraPlaceholder = document.getElementById("camera-placeholder");
const cameraStatusMsg = document.getElementById("camera-status-msg");
const btnStartCam = document.getElementById("btn-start-cam");
const btnStopCam = document.getElementById("btn-stop-cam");
const btnCapture = document.getElementById("btn-capture");
const btnToggleAutoDemo = document.getElementById("btn-toggle-autodemo");
const touchPadGrid = document.getElementById("touch-pad-grid");
const chkAuto = document.getElementById("chk-auto");
const chkSmooth = document.getElementById("chk-smooth");
const chkAutoCommit = document.getElementById("chk-autocommit");
const chkMirror = document.getElementById("chk-mirror");
const chkCropRoi = document.getElementById("chk-crop-roi");
const chkEnsemble = document.getElementById("chk-ensemble");
const chkMediapipe = document.getElementById("chk-mediapipe");
const handOverlay = document.getElementById("hand-overlay");
const roiLabel = document.getElementById("roi-label");
const chkGradcam = document.getElementById("chk-gradcam");
const chkNeighbors = document.getElementById("chk-neighbors");
const chkTta = document.getElementById("chk-tta");
const chkAutoAgent = document.getElementById("chk-auto-agent");
const rangeThreshold = document.getElementById("range-threshold");
const thresholdVal = document.getElementById("threshold-val");
const canvas = document.getElementById("capture-canvas");

const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const uploadPreviewWrap = document.getElementById("upload-preview-wrap");
const uploadPreview = document.getElementById("upload-preview");
const samplesGrid = document.getElementById("samples-grid");

const serverStatus = document.getElementById("server-status");
const headerClasses = document.getElementById("header-classes");
const bannerSecurity = document.getElementById("banner-security");
const bannerDrift = document.getElementById("banner-drift");

const predLabel = document.getElementById("pred-label");
const predConf = document.getElementById("pred-conf");
const confRingFg = document.getElementById("conf-ring-fg");
const ringPct = document.getElementById("ring-pct");
const dwellFill = document.getElementById("dwell-fill");
const dualPanel = document.getElementById("dual-framework-panel");
const dualTf = document.getElementById("dual-tf");
const dualPt = document.getElementById("dual-pt");
const dualRf = document.getElementById("dual-rf");
const dualEns = document.getElementById("dual-ens");
const feedbackTrueLabel = document.getElementById("feedback-true-label");
const feedbackConsent = document.getElementById("feedback-consent");
const btnWrongSign = document.getElementById("btn-wrong-sign");
const feedbackStatus = document.getElementById("feedback-status");
const statUncertainty = document.getElementById("stat-uncertainty");
const statMargin = document.getElementById("stat-margin");
const statLatency = document.getElementById("stat-latency");
const statDrift = document.getElementById("stat-drift");
const gradcamWrap = document.getElementById("gradcam-wrap");
const gradcamImg = document.getElementById("gradcam-img");
const neighborsWrap = document.getElementById("neighbors-wrap");
const neighborsRow = document.getElementById("neighbors-row");
const probBars = document.getElementById("prob-bars");

const sentenceBox = document.getElementById("sentence-box");
const polishedBox = document.getElementById("polished-box");
const nextSuggestions = document.getElementById("next-suggestions");
const timelineStrip = document.getElementById("timeline-strip");
const btnAddWord = document.getElementById("btn-add-word");
const btnBackspace = document.getElementById("btn-backspace");
const btnClear = document.getElementById("btn-clear");
const btnSpeak = document.getElementById("btn-speak");
const btnQuickAgent = document.getElementById("btn-quick-agent");
const btnQuickN8n = document.getElementById("btn-quick-n8n");
const speechRate = document.getElementById("speech-rate");
const speechRateVal = document.getElementById("speech-rate-val");

// NLU DOM
const nluInput = document.getElementById("nlu-input");
const btnRunNlu = document.getElementById("btn-run-nlu");
const btnSyncNlu = document.getElementById("btn-sync-nlu");
const nluIntentBars = document.getElementById("nlu-intent-bars");
const nluPosGrid = document.getElementById("nlu-pos-grid");
const nluBigrams = document.getElementById("nlu-bigrams");
const nluTopIntent = document.getElementById("nlu-top-intent");
const nluSentiment = document.getElementById("nlu-sentiment");
const nluDiversity = document.getElementById("nlu-diversity");
const nluEntitiesList = document.getElementById("nlu-entities-list");
const nluSuggestedReply = document.getElementById("nlu-suggested-reply");

// Agentic & GenAI DOM
const agentTone = document.getElementById("agent-tone");
const agentLang = document.getElementById("agent-lang");
const agentPrompt = document.getElementById("agent-prompt");
const chkAgentN8n = document.getElementById("chk-agent-n8n");
const btnRunAgent = document.getElementById("btn-run-agent");
const agentProviderBadge = document.getElementById("agent-provider-badge");
const agentTraceList = document.getElementById("agent-trace-list");
const agentIntent = document.getElementById("agent-intent");
const agentPolished = document.getElementById("agent-polished");
const agentTranslation = document.getElementById("agent-translation");
const agentReply = document.getElementById("agent-reply");
const agentAdvice = document.getElementById("agent-advice");
const reverseTextInput = document.getElementById("reverse-text-input");
const btnReverseSign = document.getElementById("btn-reverse-sign");
const reverseSignGrid = document.getElementById("reverse-sign-grid");
const llmProvider = document.getElementById("llm-provider");
const llmModel = document.getElementById("llm-model");
const llmApiKey = document.getElementById("llm-api-key");
const btnSaveLlm = document.getElementById("btn-save-llm");
const llmSaveStatus = document.getElementById("llm-save-status");

// MLOps DOM
const btnRefreshMlops = document.getElementById("btn-refresh-mlops");

// Cyber DOM
const btnVerifyIntegrity = document.getElementById("btn-verify-integrity");
const cyberPromptInput = document.getElementById("cyber-prompt-input");
const btnScanPrompt = document.getElementById("btn-scan-prompt");
const cyberScanResult = document.getElementById("cyber-scan-result");
const fgsmEps = document.getElementById("fgsm-eps");
const fgsmEpsVal = document.getElementById("fgsm-eps-val");
const btnRunFgsm = document.getElementById("btn-run-fgsm");
const fgsmResults = document.getElementById("fgsm-results");

// n8n DOM
const n8nUrl = document.getElementById("n8n-url");
const n8nAutoDispatch = document.getElementById("n8n-auto-dispatch");
const n8nFallbackMock = document.getElementById("n8n-fallback-mock");
const btnSaveN8n = document.getElementById("btn-save-n8n");
const btnTestN8n = document.getElementById("btn-test-n8n");
const btnMockN8n = document.getElementById("btn-mock-n8n");
const n8nConfigStatus = document.getElementById("n8n-config-status");
const n8nLogsList = document.getElementById("n8n-logs-list");
const n8nWorkflowJson = document.getElementById("n8n-workflow-json");
const btnCopyWorkflow = document.getElementById("btn-copy-workflow");
const btnDownloadWorkflow = document.getElementById("btn-download-workflow");

// Analytics & Lab DOM
const btnLoadEmbeddings = document.getElementById("btn-load-embeddings");
const pcaSvg = document.getElementById("pca-svg");
const pcaLegend = document.getElementById("pca-legend");
const btnRunEval = document.getElementById("btn-run-eval");
const evalKpis = document.getElementById("eval-kpis");
const analyticsResults = document.getElementById("analytics-results");
const btnRefreshDataset = document.getElementById("btn-refresh-dataset");
const datasetClassesGrid = document.getElementById("dataset-classes-grid");
const datasetTotal = document.getElementById("dataset-total");
const trainLabelInput = document.getElementById("train-label-input");
const btnSaveCamSample = document.getElementById("btn-save-cam-sample");
const trainFileInput = document.getElementById("train-file-input");
const sampleSaveStatus = document.getElementById("sample-save-status");
const trainFramework = document.getElementById("train-framework");
const trainEpochs = document.getElementById("train-epochs");
const trainEpochsVal = document.getElementById("train-epochs-val");
const btnStartTrain = document.getElementById("btn-start-train");
const btnResetModel = document.getElementById("btn-reset-model");
const trainStatus = document.getElementById("train-status");
const trainChartSvg = document.getElementById("train-chart-svg");

const RING_CIRCUMFERENCE = 2 * Math.PI * 42;
const CLASS_COLORS = ["#34d399", "#60a5fa", "#f59e0b", "#a78bfa", "#f472b6", "#38bdf8", "#f87171"];

let stream = null;
let autoTimer = null;
let inFlight = false;
let lastLabel = "";
let lastConfidence = 1.0;
let lastUncertainty = 0.0;
let lastMargin = 1.0;
let lastQuery2D = null;
let lastImageBlobOrFile = null;
let polishedText = "";
let latestIntent = "Statement";
let cachedWorkflowObj = null;

const words = [];
const scoreBuffer = [];
const recentHistory = [];
let stableLabel = "";
let stableFrames = 0;
let lastCommittedAt = 0;

rangeThreshold.addEventListener("input", () => (thresholdVal.textContent = `${rangeThreshold.value}%`));
speechRate.addEventListener("input", () => (speechRateVal.textContent = `${Number(speechRate.value).toFixed(1)}×`));
trainEpochs.addEventListener("input", () => (trainEpochsVal.textContent = trainEpochs.value));
fgsmEps.addEventListener("input", () => (fgsmEpsVal.textContent = Number(fgsmEps.value).toFixed(2)));

function rebuildClassLists(classes) {
  headerClasses.innerHTML = classes.map((c) => `<span class="pill">${c}</span>`).join("");
  document.getElementById("banner-vocab").textContent = `${classes.length} Signs`;
  probBars.innerHTML = classes
    .map(
      (c) => `
      <div class="bar-row" data-class="${c}">
        <span class="bar-name">${c}</span>
        <div class="bar-track"><div class="bar-fill" style="width: 0%"></div></div>
        <span class="bar-pct">0.0%</span>
      </div>`
    )
    .join("");
  if (typeof bindTouchPad === "function") bindTouchPad(classes);
}

async function checkHealth() {
  try {
    const res = await fetch("/health");
    const data = await res.json();
    if (data.status === "ok") {
      serverStatus.textContent = `Ready · TF + PyTorch + LangGraph`;
      serverStatus.classList.add("ok");
      rebuildClassLists(data.classes);
    }
  } catch {
    serverStatus.textContent = "Server unreachable";
  }
}

function applyTemporalSmoothing(scores) {
  scoreBuffer.push(Object.fromEntries(scores.map((s) => [s.label, s.confidence])));
  if (scoreBuffer.length > 3) scoreBuffer.shift();
  const averaged = scores.map((s) => {
    const avg = scoreBuffer.reduce((acc, item) => acc + (item[s.label] || 0), 0) / scoreBuffer.length;
    return { label: s.label, confidence: avg };
  });
  averaged.sort((a, b) => b.confidence - a.confidence);
  return averaged;
}

function updateConfidenceRing(conf, isAboveGate) {
  ringPct.textContent = `${Math.round(conf * 100)}%`;
  confRingFg.style.strokeDashoffset = RING_CIRCUMFERENCE * (1 - conf);
  confRingFg.style.stroke = isAboveGate ? "#34d399" : "#f59e0b";
}

function pushTimeline(label, conf) {
  recentHistory.unshift({
    label,
    conf,
    time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }),
  });
  if (recentHistory.length > 6) recentHistory.pop();
  timelineStrip.innerHTML = recentHistory
    .map((item) => `<span class="timeline-pill">${item.label} (${Math.round(item.conf * 100)}%) · ${item.time}</span>`)
    .join("");
}

function handleAutoCommit(label, isAboveGate) {
  if (!chkAutoCommit.checked || !isAboveGate) {
    stableFrames = 0;
    stableLabel = "";
    dwellFill.style.width = "0%";
    return;
  }
  if (label === stableLabel) stableFrames += 1;
  else {
    stableLabel = label;
    stableFrames = 1;
  }
  dwellFill.style.width = `${Math.min(100, (stableFrames / 3) * 100)}%`;
  const now = Date.now();
  if (stableFrames >= 3 && now - lastCommittedAt > 1800) {
    if (words[words.length - 1] !== label) {
      words.push(label);
      renderSentence();
      lastCommittedAt = now;
    }
    stableFrames = 0;
    dwellFill.style.width = "0%";
  }
}

function showPrediction(data, fromLive = false) {
  if (data.error) {
    predLabel.textContent = "Error";
    predConf.textContent = data.error;
    return;
  }

  const scores = fromLive && chkSmooth.checked ? applyTemporalSmoothing(data.scores) : data.scores;
  const top = scores[0];
  const gate = Number(rangeThreshold.value) / 100;
  const isAboveGate = top.confidence >= gate;

  lastLabel = top.label;
  lastConfidence = top.confidence;
  lastUncertainty = data.uncertainty;
  lastMargin = data.margin;
  if (data.query_2d) lastQuery2D = data.query_2d;

  updateConfidenceRing(top.confidence, isAboveGate);

  if (isAboveGate) {
    predLabel.textContent = top.label;
    predLabel.classList.remove("uncertain");
    predConf.textContent = `Confidence: ${(top.confidence * 100).toFixed(1)}%`;
    btnAddWord.disabled = false;
    if (!fromLive) pushTimeline(top.label, top.confidence);
  } else {
    predLabel.textContent = `Uncertain (${top.label}?)`;
    predLabel.classList.add("uncertain");
    predConf.textContent = `Below ${rangeThreshold.value}% gate (${(top.confidence * 100).toFixed(1)}%)`;
    btnAddWord.disabled = false;
  }

  handleAutoCommit(top.label, isAboveGate);

  if (data.dual_framework && !data.dual_framework.error) {
    const df = data.dual_framework;
    dualTf.textContent = `${df.tf_label} (${(df.tf_confidence * 100).toFixed(1)}%)`;
    dualPt.textContent = `${df.pt_label} (${(df.pt_confidence * 100).toFixed(1)}%)`;
    if (dualRf) dualRf.textContent = df.rf_label ? `${df.rf_label} (${(df.rf_confidence * 100).toFixed(1)}%)` : "—";
    dualEns.textContent = `${df.ensemble_label} · ${df.agreement ? "AGREE" : "SPLIT"}`;
    dualPanel.hidden = false;
  } else {
    dualPanel.hidden = true;
  }

  updateTrilingualDisplay(top.label);
  if (typeof checkLearnPractice === "function") checkLearnPractice(top.label, top.confidence);

  statUncertainty.textContent = `${(data.uncertainty * 100).toFixed(0)}%`;
  statMargin.textContent = `${(data.margin * 100).toFixed(1)}%`;
  statLatency.textContent = `${data.latency_ms} ms`;

  if (data.drift) {
    statDrift.textContent = data.drift.status;
    bannerDrift.textContent = `${data.drift.status} (${(data.drift.drift_score * 100).toFixed(0)}%)`;
  }

  if (data.security) {
    bannerSecurity.textContent = data.security.anomaly_flag ? "Noise Alert" : "Clean Input";
    bannerSecurity.className = data.security.anomaly_flag ? "warn-text" : "ok-text";
  }

  if (data.gradcam) {
    gradcamImg.src = data.gradcam;
    gradcamWrap.hidden = false;
  } else gradcamWrap.hidden = true;

  if (data.nearest_neighbors && data.nearest_neighbors.length) {
    neighborsRow.innerHTML = data.nearest_neighbors
      .map((n) => `<div class="neighbor-card"><img src="${n.url}" alt="${n.label}" /><span>${n.label} ${(n.similarity * 100).toFixed(0)}%</span></div>`)
      .join("");
    neighborsWrap.hidden = false;
  } else neighborsWrap.hidden = true;

  for (const item of scores) {
    const row = probBars.querySelector(`[data-class="${item.label}"]`);
    if (!row) continue;
    const pct = (item.confidence * 100).toFixed(1);
    row.querySelector(".bar-fill").style.width = `${pct}%`;
    row.querySelector(".bar-pct").textContent = `${pct}%`;
  }

  if (!fromLive && chkAutoAgent.checked) {
    runLangGraphAgent({ tokensOverride: words.length ? words : [top.label] });
  }
}

async function predictDataUrl(dataUrl, fromLive = false) {
  if (inFlight) return;
  inFlight = true;
  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image: dataUrl,
        tta: chkTta.checked,
        gradcam: chkGradcam.checked,
        neighbors: !fromLive && chkNeighbors.checked,
        ensemble: chkEnsemble.checked,
      }),
    });
    showPrediction(await res.json(), fromLive);
  } catch (err) {
    showPrediction({ error: err.message });
  } finally {
    inFlight = false;
  }
}

async function predictFile(file) {
  lastImageBlobOrFile = file;
  const form = new FormData();
  form.append("image", file);
  form.append("tta", String(chkTta.checked));
  form.append("gradcam", String(chkGradcam.checked));
  form.append("neighbors", String(chkNeighbors.checked));
  form.append("ensemble", String(chkEnsemble.checked));
  try {
    const res = await fetch("/predict", { method: "POST", body: form });
    showPrediction(await res.json(), false);
  } catch (err) {
    showPrediction({ error: err.message });
  }
}

function captureCanvasDataUrl() {
  if (!stream || video.readyState < 2) return null;
  const vw = video.videoWidth, vh = video.videoHeight;
  if (!vw || !vh) return null;
  const ctx = canvas.getContext("2d");
  ctx.save();
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (chkMirror.checked) {
    ctx.translate(canvas.width, 0);
    ctx.scale(-1, 1);
  }
  if (chkCropRoi.checked) {
    const side = Math.min(vw, vh) * 0.55;
    const effectiveX = chkMirror.checked ? 1 - roiNormX : roiNormX;
    const sx = Math.max(0, Math.min(vw - side, effectiveX * vw - side / 2));
    const sy = Math.max(0, Math.min(vh - side, roiNormY * vh - side / 2));
    ctx.drawImage(video, sx, sy, side, side, 0, 0, canvas.width, canvas.height);
  } else {
    ctx.drawImage(video, 0, 0, vw, vh, 0, 0, canvas.width, canvas.height);
  }
  ctx.restore();
  return canvas.toDataURL("image/jpeg", 0.92);
}

let roiNormX = 0.5;
let roiNormY = 0.5;
let isDraggingRoi = false;

function moveRoiToClientPoint(clientX, clientY) {
  const rect = videoStage.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  roiNormX = Math.max(0.18, Math.min(0.82, (clientX - rect.left) / rect.width));
  roiNormY = Math.max(0.18, Math.min(0.82, (clientY - rect.top) / rect.height));
  roiBox.style.left = `${(roiNormX * 100).toFixed(1)}%`;
  roiBox.style.top = `${(roiNormY * 100).toFixed(1)}%`;
}

videoStage.addEventListener("pointerdown", (e) => {
  isDraggingRoi = true;
  roiBox.classList.add("dragging");
  videoStage.setPointerCapture(e.pointerId);
  moveRoiToClientPoint(e.clientX, e.clientY);
});

videoStage.addEventListener("pointermove", (e) => {
  if (!isDraggingRoi) return;
  moveRoiToClientPoint(e.clientX, e.clientY);
});

function endRoiDrag() {
  if (!isDraggingRoi) return;
  isDraggingRoi = false;
  roiBox.classList.remove("dragging");
  if (stream) {
    const d = captureCanvasDataUrl();
    if (d) predictDataUrl(d, false);
  }
}
videoStage.addEventListener("pointerup", endRoiDrag);
videoStage.addEventListener("pointercancel", endRoiDrag);

let autoDemoTimer = null;
let autoDemoPaused = false;
let autoDemoSamples = [];
let autoDemoIdx = 0;

function stopAutoDemo() {
  if (autoDemoTimer) {
    clearInterval(autoDemoTimer);
    autoDemoTimer = null;
  }
}

async function runSampleUrlPrediction(url, name) {
  const imgRes = await fetch(url);
  const blob = await imgRes.blob();
  await predictFile(new File([blob], name, { type: blob.type || "image/jpeg" }));
}

function startAutoDemo() {
  stopAutoDemo();
  if (autoDemoPaused || stream || !autoDemoSamples.length) return;
  autoDemoTimer = setInterval(async () => {
    if (stream || autoDemoPaused || !autoDemoSamples.length) return;
    const item = autoDemoSamples[autoDemoIdx % autoDemoSamples.length];
    autoDemoIdx += 1;
    await runSampleUrlPrediction(item.url, item.name);
  }, 4000);
}

btnToggleAutoDemo.addEventListener("click", () => {
  autoDemoPaused = !autoDemoPaused;
  btnToggleAutoDemo.textContent = autoDemoPaused ? "Resume Auto-Run" : "Pause Auto-Run";
  if (autoDemoPaused) {
    stopAutoLoop();
    stopAutoDemo();
  } else if (stream) {
    if (chkAuto.checked) startAutoLoop();
  } else {
    startAutoDemo();
  }
});

async function startCamera(silentFallback = false) {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    video.srcObject = stream;
    stopAutoDemo();
    cameraPlaceholder.style.display = "none";
    btnStartCam.disabled = true;
    btnStopCam.disabled = false;
    btnCapture.disabled = false;
    if (chkAuto.checked && !autoDemoPaused) startAutoLoop();
  } catch (err) {
    if (silentFallback) {
      cameraStatusMsg.textContent = "No camera active — Auto-Run Demo Mode is running live AI automatically";
      startAutoDemo();
    } else {
      cameraStatusMsg.textContent = `Camera error: ${err.message}`;
    }
  }
}

btnStartCam.addEventListener("click", () => startCamera(false));

function stopCamera() {
  stopAutoLoop();
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }
  video.srcObject = null;
  cameraPlaceholder.style.display = "flex";
  btnStartCam.disabled = false;
  btnStopCam.disabled = true;
  btnCapture.disabled = true;
}

function startAutoLoop() {
  stopAutoLoop();
  autoTimer = setInterval(() => {
    if (stream && chkMediapipe && chkMediapipe.checked && mpHands && video.readyState >= 2) {
      mpHands.send({ image: video }).catch(() => {});
    }
    const d = captureCanvasDataUrl();
    if (d) predictDataUrl(d, true);
  }, 650);
}
function stopAutoLoop() {
  if (autoTimer) clearInterval(autoTimer);
  autoTimer = null;
}

btnStopCam.addEventListener("click", stopCamera);
btnCapture.addEventListener("click", () => {
  const d = captureCanvasDataUrl();
  if (d) predictDataUrl(d, false);
});
chkAuto.addEventListener("change", () => (chkAuto.checked && stream ? startAutoLoop() : stopAutoLoop()));
chkMirror.addEventListener("change", () => video.classList.toggle("mirrored", chkMirror.checked));

function handleSelectedFile(file) {
  if (!file) return;
  const reader = new FileReader();
  reader.onload = (e) => {
    uploadPreview.src = e.target.result;
    uploadPreviewWrap.hidden = false;
  };
  reader.readAsDataURL(file);
  predictFile(file);
}
fileInput.addEventListener("change", () => fileInput.files.length && handleSelectedFile(fileInput.files[0]));
dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files.length) handleSelectedFile(e.dataTransfer.files[0]);
});

async function loadSamples() {
  try {
    const res = await fetch("/samples");
    const data = await res.json();
    const list = data.samples || [];
    autoDemoSamples = list;
    samplesGrid.innerHTML = "";
    for (const sample of list) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-card";
      btn.innerHTML = `<img src="${sample.url}" alt="${sample.name}" /><span>${sample.name}</span>`;
      btn.addEventListener("click", async () => {
        await runSampleUrlPrediction(sample.url, sample.name);
      });
      samplesGrid.appendChild(btn);
    }
  } catch {
    samplesGrid.textContent = "Could not load samples.";
  }
}

function bindTouchPad(classes) {
  if (!touchPadGrid) return;
  if (classes && classes.length) {
    touchPadGrid.innerHTML = classes
      .map(
        (c) => `
      <div class="touch-tile" data-sign="${c}">
        <button type="button" class="touch-tile-main" data-sign="${c}">
          <span class="touch-icon">✋</span>
          <strong>${c}</strong>
          <span class="hint">Tap to Analyze</span>
        </button>
        <button type="button" class="touch-tile-add" data-sign="${c}" title="Add to sentence">+</button>
      </div>`
      )
      .join("");
  }
  touchPadGrid.querySelectorAll(".touch-tile-main").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const sign = btn.dataset.sign;
      const match = autoDemoSamples.find((s) => s.group === "dataset" && s.name.startsWith(`${sign} `));
      if (match) await runSampleUrlPrediction(match.url, match.name);
    });
  });
  touchPadGrid.querySelectorAll(".touch-tile-add").forEach((btn) => {
    btn.addEventListener("click", () => {
      words.push(btn.dataset.sign);
      renderSentence();
    });
  });
}

// Touch horizontal swipe across main 7 studio sections
let swipeStartX = 0;
let swipeStartY = 0;
let swipeAllowed = false;
document.addEventListener(
  "touchstart",
  (e) => {
    if (e.touches.length !== 1) return;
    const t = e.target;
    swipeAllowed = !t.closest("#video-stage") && !t.closest('input[type="range"]');
    swipeStartX = e.touches[0].clientX;
    swipeStartY = e.touches[0].clientY;
  },
  { passive: true }
);
document.addEventListener(
  "touchend",
  (e) => {
    if (!swipeAllowed || !e.changedTouches.length) return;
    const dx = e.changedTouches[0].clientX - swipeStartX;
    const dy = e.changedTouches[0].clientY - swipeStartY;
    if (Math.abs(dx) > 80 && Math.abs(dx) > Math.abs(dy) * 1.6) {
      const list = Array.from(navBtns);
      const cur = list.findIndex((b) => b.classList.contains("active"));
      const next = dx < 0 ? Math.min(list.length - 1, cur + 1) : Math.max(0, cur - 1);
      if (next !== cur) list[next].click();
    }
  },
  { passive: true }
);

async function refreshNlpAssist() {
  try {
    const res = await fetch("/nlp/assist", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ tokens: words }),
    });
    const data = await res.json();
    polishedText = data.polished || "";
    polishedBox.textContent = polishedText || "AI Polished English will appear here…";
    nextSuggestions.innerHTML = "";
    if (data.next_suggestions && data.next_suggestions.length) {
      const lbl = document.createElement("span");
      lbl.className = "hint";
      lbl.textContent = "Next sign:";
      nextSuggestions.appendChild(lbl);
      for (const s of data.next_suggestions) {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "suggest-chip";
        chip.textContent = `+ ${s.label}`;
        chip.addEventListener("click", () => {
          words.push(s.label);
          renderSentence();
        });
        nextSuggestions.appendChild(chip);
      }
    }
  } catch {}
}

function renderSentence() {
  sentenceBox.textContent = words.length ? words.join(" ") : "(empty)";
  refreshNlpAssist();
}

btnAddWord.addEventListener("click", () => {
  if (!lastLabel) return;
  words.push(lastLabel);
  renderSentence();
});
btnBackspace.addEventListener("click", () => { words.pop(); renderSentence(); });
btnClear.addEventListener("click", () => { words.length = 0; renderSentence(); });
btnSpeak.addEventListener("click", () => {
  const text = polishedText || (words.length ? words.join(" ") : lastLabel);
  if (!text || !("speechSynthesis" in window)) return;
  window.speechSynthesis.cancel();
  const utter = new SpeechSynthesisUtterance(text);
  utter.rate = Number(speechRate.value);
  window.speechSynthesis.speak(utter);
});

// SECTION 2: NLP & NLU ENGINE
async function runNluAnalysis(textOrTokens) {
  const payload = Array.isArray(textOrTokens) ? { tokens: textOrTokens } : { text: String(textOrTokens || "") };
  const res = await fetch("/nlu/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();

  nluTopIntent.textContent = data.top_intent || "—";
  nluSentiment.textContent = data.sentiment ? `${data.sentiment.label} (${Math.round(data.sentiment.score * 100)}%)` : "—";
  nluDiversity.textContent = data.readability ? `${data.readability.lexical_diversity}` : "—";
  nluSuggestedReply.textContent = data.semantic_match ? data.semantic_match.suggested_reply : "Enter text or sign tokens to analyze.";

  nluIntentBars.innerHTML = (data.intent_scores || [])
    .map(
      (i) => `
      <div class="bar-row">
        <span class="bar-name">${i.intent}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${(i.score * 100).toFixed(1)}%"></div></div>
        <span class="bar-pct">${(i.score * 100).toFixed(1)}%</span>
      </div>`
    )
    .join("");

  nluPosGrid.innerHTML = (data.pos_tags || [])
    .map((p) => `<div class="token-pill"><strong>${p.token}</strong><span>${p.pos}</span></div>`)
    .join("");

  nluBigrams.innerHTML = (data.bigrams || [])
    .map((b) => `<span class="timeline-pill">${b}</span>`)
    .join("");

  nluEntitiesList.innerHTML = (data.entities || []).length
    ? data.entities.map((e) => `<div class="trace-item"><div class="trace-top"><span class="node-tag">${e.slot}</span><span>pos #${e.index}</span></div><div>Token: <strong>${e.text}</strong></div></div>`).join("")
    : '<div class="hint">No named slots extracted.</div>';
}

btnRunNlu.addEventListener("click", () => runNluAnalysis(nluInput.value.trim()));
btnSyncNlu.addEventListener("click", () => {
  const txt = words.length ? words.join(" ") : lastLabel || "hello how are you";
  nluInput.value = txt;
  runNluAnalysis(txt);
});

// SECTION 3: AGENTIC & GENAI
async function runLangGraphAgent({ tokensOverride = null, forceN8n = false } = {}) {
  const tokens = tokensOverride || (words.length ? words : lastLabel ? [lastLabel] : []);
  const res = await fetch("/agent/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      session_id: "studio-session",
      tokens,
      latest_label: lastLabel,
      confidence: lastConfidence,
      uncertainty: lastUncertainty,
      margin: lastMargin,
      threshold: Number(rangeThreshold.value) / 100,
      tone: agentTone.value,
      target_language: agentLang.value,
      auto_trigger_n8n: forceN8n || chkAgentN8n.checked,
      user_prompt: agentPrompt.value.trim(),
    }),
  });
  const data = await res.json();
  if (data.error) return (agentReply.textContent = data.error);

  latestIntent = data.intent || "Statement";
  agentProviderBadge.textContent = data.provider_used || "LangChain Engine";
  agentIntent.textContent = latestIntent;
  agentPolished.textContent = data.polished_text || "—";
  if (data.polished_text) {
    polishedText = data.polished_text;
    polishedBox.textContent = data.polished_text;
  }
  if (data.translation) {
    agentTranslation.textContent = `${agentLang.value}: ${data.translation}`;
    agentTranslation.hidden = false;
  } else agentTranslation.hidden = true;

  agentReply.textContent = data.ai_reply || "—";
  agentAdvice.textContent = data.disambiguation_advice || "";

  document.querySelectorAll("#langgraph-diagram .graph-node").forEach((el) => {
    el.classList.remove("executed", "warning");
    if (el.dataset.node === "START" || el.dataset.node === "END") el.classList.add("executed");
  });
  (data.trace || []).forEach((step) => {
    const nodeEl = document.querySelector(`#langgraph-diagram [data-node="${step.node}"]`);
    if (nodeEl) nodeEl.classList.add(step.status === "warning" ? "warning" : "executed");
  });
  agentTraceList.innerHTML = (data.trace || [])
    .map((t) => `<div class="trace-item"><div class="trace-top"><span class="node-tag">${t.node}</span><span>${t.duration_ms} ms</span></div><div>${t.summary}</div></div>`)
    .join("");
  renderReverseSignPlan(data.reverse_sign_plan || []);
}

function renderReverseSignPlan(plan) {
  reverseSignGrid.innerHTML = plan.length
    ? plan.map((item) => `<div class="reverse-card ${item.supported ? "" : "missing"}">${item.preview_url ? `<img src="${item.preview_url}" alt="${item.word}" />` : '<div style="height:60px;display:grid;place-items:center;">✋</div>'}<strong>${item.word}</strong><span>${item.supported ? "In Model" : "Fingerspell"}</span></div>`).join("")
    : '<span class="hint">No sign words mapped yet.</span>';
}

btnRunAgent.addEventListener("click", () => runLangGraphAgent());
btnQuickAgent.addEventListener("click", () => { runLangGraphAgent(); document.querySelector('[data-section="agentic"]').click(); });
btnReverseSign.addEventListener("click", async () => {
  const text = reverseTextInput.value.trim();
  if (!text) return;
  const res = await fetch("/genai/reverse-sign", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  const data = await res.json();
  if (data.error) return alert(data.error);
  renderReverseSignPlan(data.plan || []);
});

async function loadAgentConfig() {
  const cfg = await (await fetch("/agent/config")).json();
  llmProvider.value = cfg.provider || "auto";
  llmModel.value = cfg.model || "";
  llmSaveStatus.textContent = cfg.has_api_key ? "API key active in memory." : "Running Local Smart Engine.";
}
btnSaveLlm.addEventListener("click", async () => {
  const payload = { provider: llmProvider.value, model: llmModel.value.trim() };
  if (llmApiKey.value.trim()) payload.api_key = llmApiKey.value.trim();
  const cfg = await (await fetch("/agent/config", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) })).json();
  llmApiKey.value = "";
  llmSaveStatus.textContent = `Saved: ${cfg.provider} (${cfg.has_api_key ? "key active" : "local"}).`;
});

// SECTION 4: MLOPS & DRIFT
async function loadMlopsStatus() {
  const data = await (await fetch("/mlops/status")).json();
  document.getElementById("mlops-total-inf").textContent = data.telemetry.total_inferences;
  document.getElementById("mlops-p50").textContent = `${data.telemetry.p50_latency_ms} ms`;
  document.getElementById("mlops-p95").textContent = `${data.telemetry.p95_latency_ms} ms`;
  document.getElementById("mlops-avg-conf").textContent = `${(data.telemetry.avg_confidence * 100).toFixed(1)}%`;

  document.querySelector("#mlops-models-table tbody").innerHTML = (data.models || [])
    .map(
      (m) => `
      <tr>
        <td><strong>${m.name}</strong></td>
        <td>${m.framework}</td>
        <td>
          <select class="select-input stage-sel" data-id="${m.id}" style="padding:4px 6px;">
            <option value="Production" ${m.stage === "Production" ? "selected" : ""}>Production</option>
            <option value="Staging" ${m.stage === "Staging" ? "selected" : ""}>Staging</option>
            <option value="Archived" ${m.stage === "Archived" ? "selected" : ""}>Archived</option>
          </select>
        </td>
        <td>${m.size_mb} MB</td>
        <td><code>${m.sha256_short}</code></td>
      </tr>`
    )
    .join("");

  document.querySelectorAll(".stage-sel").forEach((sel) => {
    sel.addEventListener("change", async () => {
      await fetch("/mlops/promote", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: sel.dataset.id, stage: sel.value }),
      });
    });
  });

  document.getElementById("mlops-experiments-list").innerHTML = (data.experiments || []).length
    ? data.experiments.map((e) => `<div class="trace-item"><div class="trace-top"><span class="node-tag">${e.framework}</span><span>${e.duration_ms} ms</span></div><div>Acc ${(e.accuracy * 100).toFixed(1)}% · Val ${(e.val_accuracy * 100).toFixed(1)}% · ${e.epochs} epochs</div></div>`).join("")
    : '<div class="hint">No retrain experiments logged yet.</div>';

  document.getElementById("mlops-drift-list").innerHTML = (data.drift_history || []).length
    ? data.drift_history.map((d) => `<div class="trace-item"><div class="trace-top"><span class="node-tag">${d.status}</span><span>${d.timestamp}</span></div><div>Drift Score: ${(d.drift_score * 100).toFixed(1)}% · RGB: [${d.mean_rgb.join(", ")}]</div></div>`).join("")
    : '<div class="hint">Analyze an image to compute drift vs baseline.</div>';

  const dist = data.telemetry.class_distribution || {};
  const maxC = Math.max(1, ...Object.values(dist));
  document.getElementById("mlops-dist-bars").innerHTML = Object.entries(dist)
    .map(([k, v]) => `<div class="bar-row"><span class="bar-name">${k}</span><div class="bar-track"><div class="bar-fill" style="width:${(v / maxC) * 100}%"></div></div><span class="bar-pct">${v}</span></div>`)
    .join("");
}
btnRefreshMlops.addEventListener("click", loadMlopsStatus);

// SECTION 5: CYBERSECURITY LAB
async function loadCyberStatus() {
  const data = await (await fetch("/cyber/status")).json();
  document.querySelector("#cyber-integrity-table tbody").innerHTML = (data.integrity.artifacts || [])
    .map((a) => `<tr><td><code>${a.artifact}</code></td><td class="${a.verified ? "ok-text" : "warn-text"}">${a.verified ? "Verified" : a.present ? "Modified" : "Pending"}</td><td><code>${a.sha256}</code></td></tr>`)
    .join("");

  document.getElementById("cyber-audit-log").innerHTML = (data.audit_log || [])
    .map((e) => `<div class="trace-item"><div class="trace-top"><span class="node-tag">[${e.severity}] ${e.category}</span><span>${e.timestamp}</span></div><div>${e.detail}</div></div>`)
    .join("");
}

btnVerifyIntegrity.addEventListener("click", async () => {
  await fetch("/cyber/verify-integrity", { method: "POST" });
  loadCyberStatus();
});

btnScanPrompt.addEventListener("click", async () => {
  const res = await (await fetch("/cyber/scan-prompt", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text: cyberPromptInput.value }),
  })).json();
  cyberScanResult.textContent = res.safe
    ? `CLEAN (Risk ${res.risk_score}) — Safe for LangChain/GenAI.`
    : `BLOCKED (Risk ${res.risk_score}) — Findings: ${res.findings.join(", ")}`;
  loadCyberStatus();
});

document.querySelectorAll(".cyber-preset").forEach((b) => {
  b.addEventListener("click", () => {
    cyberPromptInput.value = b.dataset.payload;
    btnScanPrompt.click();
  });
});

btnRunFgsm.addEventListener("click", async () => {
  btnRunFgsm.disabled = true;
  btnRunFgsm.textContent = "Attacking…";
  try {
    let fileToSend = lastImageBlobOrFile;
    if (!fileToSend) {
      const r = await fetch("/sample_image/test_dataset/6.jpg");
      fileToSend = new File([await r.blob()], "6.jpg", { type: "image/jpeg" });
    }
    const form = new FormData();
    form.append("image", fileToSend);
    form.append("epsilon", fgsmEps.value);
    const res = await (await fetch("/cyber/adversarial-test", { method: "POST", body: form })).json();
    if (res.error) throw new Error(res.error);

    fgsmResults.hidden = false;
    document.getElementById("fgsm-adv-img").src = res.adv_image_url;
    document.getElementById("fgsm-delta-img").src = res.delta_map_url;
    document.getElementById("fgsm-adv-caption").textContent = `Adv (ε=${res.epsilon})`;
    document.getElementById("fgsm-verdict").innerHTML = `
      <div><strong>Clean:</strong> ${res.clean_label} (${(res.clean_confidence * 100).toFixed(1)}%)</div>
      <div><strong>Adversarial:</strong> ${res.adv_label} (${(res.adv_confidence * 100).toFixed(1)}%)</div>
      <div style="margin-top:6px;" class="${res.robust ? "ok-text" : "warn-text"}"><strong>Verdict: ${res.robust ? "ROBUST (Attack Repelled)" : "FOOLED (Prediction Shifted)"}</strong></div>
    `;
    loadCyberStatus();
  } catch (err) {
    alert(`FGSM test failed: ${err.message}`);
  } finally {
    btnRunFgsm.disabled = false;
    btnRunFgsm.textContent = "Run FGSM Attack";
  }
});

// SECTION 6: N8N AUTOMATION
async function loadN8nConfig() {
  const cfg = await (await fetch("/n8n/config")).json();
  n8nUrl.value = cfg.webhook_url;
  n8nAutoDispatch.checked = cfg.auto_dispatch;
  n8nFallbackMock.checked = cfg.fallback_to_mock;
}
async function loadN8nWorkflow() {
  cachedWorkflowObj = await (await fetch("/n8n/workflow")).json();
  n8nWorkflowJson.textContent = JSON.stringify(cachedWorkflowObj, null, 2);
}
async function loadN8nLogs() {
  const data = await (await fetch("/n8n/logs")).json();
  n8nLogsList.innerHTML = (data.logs || []).length
    ? data.logs.map((l) => `<div class="trace-item"><div class="trace-top"><span class="node-tag">${l.mode} · HTTP ${l.status_code}</span><span>${l.latency_ms} ms</span></div><div class="hint">${l.payload.polished_text || ""} → ${JSON.stringify(l.response)}</div></div>`).join("")
    : '<div class="hint">No webhook events dispatched yet.</div>';
}
async function triggerN8n(forceMock = false) {
  const entry = await (await fetch("/n8n/trigger", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      force_mock: forceMock,
      tokens: words.length ? words : lastLabel ? [lastLabel] : ["hello", "world"],
      polished_text: polishedText || "Hello, world!",
      intent: latestIntent,
      tone: agentTone.value,
      confidence: lastConfidence,
    }),
  })).json();
  n8nConfigStatus.textContent = `Dispatched (${entry.mode}) · HTTP ${entry.status_code} in ${entry.latency_ms} ms.`;
  loadN8nLogs();
}

btnSaveN8n.addEventListener("click", async () => {
  await fetch("/n8n/config", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ webhook_url: n8nUrl.value.trim(), auto_dispatch: n8nAutoDispatch.checked, fallback_to_mock: n8nFallbackMock.checked }) });
  n8nConfigStatus.textContent = "n8n configuration saved.";
});
btnTestN8n.addEventListener("click", () => triggerN8n(false));
btnMockN8n.addEventListener("click", () => triggerN8n(true));
btnQuickN8n.addEventListener("click", () => { triggerN8n(false); document.querySelector('[data-section="n8n"]').click(); });
btnCopyWorkflow.addEventListener("click", async () => {
  if (cachedWorkflowObj) await navigator.clipboard.writeText(JSON.stringify(cachedWorkflowObj, null, 2));
  n8nConfigStatus.textContent = "Copied n8n workflow JSON.";
});
btnDownloadWorkflow.addEventListener("click", () => {
  if (!cachedWorkflowObj) return;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(cachedWorkflowObj, null, 2)], { type: "application/json" }));
  a.download = "signsense_n8n_workflow.json";
  a.click();
});

// SECTION 7: XAI, LATENT SPACE & TRAINING LAB
async function loadModelInfo() {
  const info = await (await fetch("/model/info")).json();
  document.getElementById("info-backbone").textContent = info.backbone;
  document.getElementById("info-params").textContent = info.total_params.toLocaleString();
  if (info.pytorch) {
    document.getElementById("info-pt-arch").textContent = info.pytorch.architecture;
    document.getElementById("info-pt-params").textContent = info.pytorch.total_params.toLocaleString();
  }
}

async function loadEmbeddings() {
  const data = await (await fetch("/embeddings")).json();
  if (!data.points || !data.points.length) return;
  const pts = data.points;
  const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
  if (lastQuery2D) { xs.push(lastQuery2D.x); ys.push(lastQuery2D.y); }
  const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
  const w = 640, h = 260, pad = 26;
  const sx = (x) => pad + ((x - minX) / (maxX - minX || 1)) * (w - pad * 2);
  const sy = (y) => h - pad - ((y - minY) / (maxY - minY || 1)) * (h - pad * 2);

  const colorMap = {};
  data.classes.forEach((c, idx) => (colorMap[c] = CLASS_COLORS[idx % CLASS_COLORS.length]));
  let svg = "";
  for (const p of pts) {
    svg += `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="4.5" fill="${colorMap[p.label]}" opacity="0.85"><title>${p.label}: ${p.name}</title></circle>`;
  }
  if (lastQuery2D) {
    const qx = sx(lastQuery2D.x).toFixed(1), qy = sy(lastQuery2D.y).toFixed(1);
    svg += `<circle cx="${qx}" cy="${qy}" r="9" fill="none" stroke="#fff" stroke-width="2.5"/><text x="${qx}" y="${Number(qy) + 4}" text-anchor="middle" fill="#fff" font-size="11">★</text>`;
  }
  pcaSvg.innerHTML = svg;
  pcaLegend.innerHTML = data.classes.map((c) => `<span style="color:${colorMap[c]}">● ${c}</span>`).join("") + (lastQuery2D ? `<span style="color:#fff">★ Latest Query</span>` : "");
}
btnLoadEmbeddings.addEventListener("click", loadEmbeddings);

btnRunEval.addEventListener("click", async () => {
  btnRunEval.disabled = true;
  btnRunEval.textContent = "Evaluating…";
  try {
    const data = await (await fetch("/evaluate")).json();
    evalKpis.hidden = false;
    analyticsResults.hidden = false;
    document.getElementById("eval-accuracy").textContent = `${(data.accuracy * 100).toFixed(2)}%`;
    document.getElementById("eval-samples").textContent = data.total_samples;
    document.getElementById("eval-conf").textContent = `${(data.avg_confidence * 100).toFixed(1)}%`;
    document.getElementById("eval-time").textContent = `${data.elapsed_ms} ms`;

    let html = '<table class="cm-table"><thead><tr><th>Actual \\ Pred</th>' + data.classes.map((c) => `<th>${c}</th>`).join("") + "</tr></thead><tbody>";
    data.confusion_matrix.forEach((row, rIdx) => {
      const tot = row.reduce((a, b) => a + b, 0) || 1;
      html += `<tr><th>${data.classes[rIdx]}</th>` + row.map((v, cIdx) => {
        const ratio = v / tot;
        const bg = rIdx === cIdx ? `rgba(16,185,129,${0.12 + ratio * 0.55})` : v > 0 ? `rgba(239,68,68,${0.15 + ratio * 0.5})` : "transparent";
        return `<td style="background:${bg}">${v}</td>`;
      }).join("") + "</tr>";
    });
    document.getElementById("confusion-matrix-wrap").innerHTML = html + "</tbody></table>";
    document.querySelector("#per-class-table tbody").innerHTML = data.per_class
      .map((m) => `<tr><td><strong>${m.label}</strong></td><td>${(m.precision * 100).toFixed(1)}%</td><td>${(m.recall * 100).toFixed(1)}%</td><td>${(m.f1 * 100).toFixed(1)}%</td><td>${m.support}</td></tr>`)
      .join("");
  } finally {
    btnRunEval.disabled = false;
    btnRunEval.textContent = "Run Evaluation";
  }
});

async function loadDatasetStats() {
  const data = await (await fetch("/dataset/stats")).json();
  datasetTotal.textContent = data.total_images;
  datasetClassesGrid.innerHTML = data.classes
    .map((c) => `<div class="dataset-card">${c.preview_url ? `<img src="${c.preview_url}" alt="${c.label}"/>` : ""}<div class="ds-name">${c.label}</div><div class="ds-count">${c.count} imgs</div></div>`)
    .join("");
}
btnRefreshDataset.addEventListener("click", loadDatasetStats);

btnSaveCamSample.addEventListener("click", async () => {
  const label = trainLabelInput.value.trim();
  const dataUrl = captureCanvasDataUrl();
  if (!label || !dataUrl) return (sampleSaveStatus.textContent = "Enter label & start camera first.");
  const d = await (await fetch("/dataset/add", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ label, image: dataUrl }) })).json();
  sampleSaveStatus.textContent = d.error || `Saved ${d.filename} to '${d.label}' (${d.class_count}).`;
  loadDatasetStats();
});

trainFileInput.addEventListener("change", async () => {
  const label = trainLabelInput.value.trim();
  if (!label || !trainFileInput.files.length) return;
  const form = new FormData();
  form.append("label", label);
  form.append("image", trainFileInput.files[0]);
  const d = await (await fetch("/dataset/add", { method: "POST", body: form })).json();
  sampleSaveStatus.textContent = d.error || `Saved ${d.filename} to '${d.label}' (${d.class_count}).`;
  loadDatasetStats();
  trainFileInput.value = "";
});

btnStartTrain.addEventListener("click", async () => {
  btnStartTrain.disabled = true;
  trainStatus.textContent = `Training ${trainFramework.value} model…`;
  try {
    const data = await (await fetch("/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ epochs: Number(trainEpochs.value), framework: trainFramework.value }),
    })).json();
    if (data.error) throw new Error(data.error);
    trainStatus.textContent = `${data.framework || trainFramework.value}: ${data.num_samples} samples · Train ${(data.final_accuracy * 100).toFixed(1)}% · Val ${(data.final_val_accuracy * 100).toFixed(1)}% (${data.elapsed_ms} ms)`;
    const w = 420, h = 150, pad = 18, n = data.history.accuracy.length;
    const pts = (arr) => arr.map((v, i) => `${(pad + (n === 1 ? 0 : (i / (n - 1)) * (w - pad * 2))).toFixed(1)},${(h - pad - Math.min(1, v) * (h - pad * 2)).toFixed(1)}`).join(" ");
    trainChartSvg.innerHTML = `<polyline fill="none" stroke="#34d399" stroke-width="2.5" points="${pts(data.history.accuracy)}"/><polyline fill="none" stroke="#60a5fa" stroke-width="2.5" points="${pts(data.history.val_accuracy)}"/>`;
    trainChartSvg.hidden = false;
    await checkHealth();
    await loadDatasetStats();
  } catch (err) {
    trainStatus.textContent = `Error: ${err.message}`;
  } finally {
    btnStartTrain.disabled = false;
  }
});

btnResetModel.addEventListener("click", async () => {
  const data = await (await fetch("/model/reset", { method: "POST" })).json();
  trainStatus.textContent = `Original TensorFlow model restored (${data.classes.join(", ")}).`;
  await checkHealth();
});

// =========================================================================
// HASTANET CAMPUS HELP DESK + MEDIAPIPE HAND-FIRST + WRONG-SIGN FEEDBACK LOOP
// =========================================================================
const htabs = document.querySelectorAll(".htab");
const hpanels = document.querySelectorAll(".hpanel");
htabs.forEach((tab) => {
  tab.addEventListener("click", () => {
    htabs.forEach((t) => t.classList.remove("active"));
    hpanels.forEach((p) => p.classList.remove("active"));
    tab.classList.add("active");
    document.getElementById(`hpanel-${tab.dataset.htab}`).classList.add("active");
  });
});

const TRI_LEXICON = {
  hello: { en: "Hello", hi: "नमस्ते", pa: "ਸਤ ਸ੍ਰੀ ਅਕਾਲ" },
  how: { en: "How", hi: "कैसे", pa: "ਕਿਵੇਂ" },
  are: { en: "Are", hi: "हैं", pa: "ਹੋ" },
  you: { en: "You", hi: "आप", pa: "ਤੁਸੀਂ" },
  world: { en: "World", hi: "दुनिया", pa: "ਦੁਨੀਆ" },
};

function updateTrilingualDisplay(label) {
  const tokens = words.length ? words : label ? [label] : [];
  const triEn = document.getElementById("tri-en");
  const triHi = document.getElementById("tri-hi");
  const triPa = document.getElementById("tri-pa");
  if (!triEn || !tokens.length) return;
  triEn.textContent = tokens.map((t) => (TRI_LEXICON[t]?.en || t)).join(" ");
  triHi.textContent = tokens.map((t) => (TRI_LEXICON[t]?.hi || t)).join(" ");
  triPa.textContent = tokens.map((t) => (TRI_LEXICON[t]?.pa || t)).join(" ");
}

function speakTextLang(text, lang) {
  if (!text || !("speechSynthesis" in window)) return;
  window.speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = lang;
  u.rate = Number(speechRate.value);
  window.speechSynthesis.speak(u);
}

document.getElementById("btn-tri-speak-en")?.addEventListener("click", () => speakTextLang(document.getElementById("tri-en").textContent, "en-IN"));
document.getElementById("btn-tri-speak-hi")?.addEventListener("click", () => speakTextLang(document.getElementById("tri-hi").textContent, "hi-IN"));
document.getElementById("btn-tri-speak-pa")?.addEventListener("click", () => speakTextLang(document.getElementById("tri-pa").textContent, "pa-IN"));

let mpHands = null;
let lastLandmarkCall = 0;

function initMediaPipeHands() {
  if (typeof Hands === "undefined") return;
  try {
    mpHands = new Hands({
      locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`,
    });
    mpHands.setOptions({
      maxNumHands: 1,
      modelComplexity: 1,
      minDetectionConfidence: 0.55,
      minTrackingConfidence: 0.5,
    });
    mpHands.onResults((results) => {
      if (!handOverlay || !video.videoWidth) return;
      handOverlay.width = video.videoWidth;
      handOverlay.height = video.videoHeight;
      const ctx = handOverlay.getContext("2d");
      ctx.clearRect(0, 0, handOverlay.width, handOverlay.height);

      const lms = results.multiHandLandmarks && results.multiHandLandmarks[0];
      const mpStatus = document.getElementById("mp-status");
      if (!lms || !lms.length) {
        if (mpStatus) mpStatus.textContent = "Scanning for hand…";
        if (roiLabel) roiLabel.textContent = "Hand-First ROI";
        return;
      }

      if (mpStatus) mpStatus.textContent = "21 Keypoints Locked";
      if (roiLabel) roiLabel.textContent = "Hand Locked ✓";

      // Compute hand center (ignoring face!) and snap ROI box onto the hand
      let sumX = 0, sumY = 0;
      for (const p of lms) {
        sumX += p.x;
        sumY += p.y;
        const dx = (chkMirror.checked ? 1 - p.x : p.x) * handOverlay.width;
        const dy = p.y * handOverlay.height;
        ctx.beginPath();
        ctx.arc(dx, dy, 4, 0, 2 * Math.PI);
        ctx.fillStyle = "#34d399";
        ctx.fill();
      }
      const cx = sumX / lms.length;
      const cy = sumY / lms.length;
      roiNormX = Math.max(0.18, Math.min(0.82, chkMirror.checked ? 1 - cx : cx));
      roiNormY = Math.max(0.18, Math.min(0.82, cy));
      roiBox.style.left = `${(roiNormX * 100).toFixed(1)}%`;
      roiBox.style.top = `${(roiNormY * 100).toFixed(1)}%`;

      const now = Date.now();
      if (now - lastLandmarkCall > 900) {
        lastLandmarkCall = now;
        fetch("/hastanet/landmarks/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ landmarks: lms }),
        })
          .then((r) => r.json())
          .then((d) => {
            const el = document.getElementById("mp-rf-pred");
            if (el && d.label) el.textContent = `${d.label} (${Math.round(d.confidence * 100)}%)`;
          })
          .catch(() => {});
      }
    });
  } catch {
    mpHands = null;
  }
}

async function loadHastaNetConfig() {
  const data = await (await fetch("/hastanet/config")).json();
  const cntEl = document.getElementById("mp-feedback-cnt");
  if (cntEl) cntEl.textContent = data.feedback_count || 0;

  const cardsGrid = document.getElementById("campus-cards-grid");
  if (cardsGrid) {
    cardsGrid.innerHTML = (data.campus_cards || [])
      .map(
        (c) => `
      <button type="button" class="campus-card-btn" data-en="${c.en}" data-hi="${c.hi}" data-pa="${c.pa}">
        <span class="cc-icon">${c.icon}</span>
        <strong>${c.en}</strong>
        <span>${c.hi} · ${c.pa}</span>
      </button>`
      )
      .join("");
    cardsGrid.querySelectorAll(".campus-card-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.getElementById("tap-talk-banner").hidden = false;
        document.getElementById("tap-talk-en").textContent = btn.dataset.en;
        document.getElementById("tap-talk-sub").textContent = `${btn.dataset.hi}  |  ${btn.dataset.pa}`;
        speakTextLang(btn.dataset.en, "en-IN");
      });
    });
  }

  const repliesEl = document.getElementById("staff-replies-list");
  if (repliesEl) {
    repliesEl.innerHTML = (data.staff_replies || [])
      .map((r) => `<button type="button" class="staff-reply-btn" data-en="${r.en}" data-hi="${r.hi}" data-pa="${r.pa}">${r.en}</button>`)
      .join("");
    repliesEl.querySelectorAll(".staff-reply-btn").forEach((btn) => {
      btn.addEventListener("click", () => showStaffReply(btn.dataset.en, `${btn.dataset.hi} | ${btn.dataset.pa}`));
    });
  }
}

async function showStaffReply(enText, subText = "") {
  document.getElementById("staff-display-en").textContent = enText;
  document.getElementById("staff-display-sub").textContent = subText;
  speakTextLang(enText, "en-IN");
  const res = await (await fetch("/genai/reverse-sign", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text: enText }),
  })).json();
  const box = document.getElementById("staff-sign-playback");
  if (box) {
    box.innerHTML = (res.plan || [])
      .map((item) => `<div class="reverse-card ${item.supported ? "" : "missing"}">${item.preview_url ? `<img src="${item.preview_url}" alt="${item.word}" />` : '<div style="height:56px;display:grid;place-items:center;">✋</div>'}<strong>${item.word}</strong><span>${item.supported ? "Sign" : "Text"}</span></div>`)
      .join("");
  }
}

document.getElementById("btn-staff-send")?.addEventListener("click", () => {
  const txt = document.getElementById("staff-custom-input").value.trim();
  if (txt) showStaffReply(txt, "Campus Help Desk Staff Response");
});

const learnSelect = document.getElementById("learn-target-select");
learnSelect?.addEventListener("change", () => {
  const target = learnSelect.value;
  const match = autoDemoSamples.find((s) => s.group === "dataset" && s.name.startsWith(`${target} `));
  if (match) document.getElementById("learn-ref-img").src = match.url;
});

function checkLearnPractice(predLbl, conf) {
  const sel = document.getElementById("learn-target-select");
  const fb = document.getElementById("learn-feedback");
  if (!sel || !fb) return;
  const target = sel.value;
  if (predLbl === target && conf >= 0.7) {
    fb.textContent = `Great job! Detected '${target}' at ${(conf * 100).toFixed(1)}% confidence.`;
    fb.style.color = "#6ee7b7";
  } else {
    fb.textContent = `Target: '${target}'. Currently seeing '${predLbl}' (${(conf * 100).toFixed(1)}%). Keep practising!`;
    fb.style.color = "#fcd34d";
  }
}
document.getElementById("btn-learn-check")?.addEventListener("click", () => checkLearnPractice(lastLabel, lastConfidence));

btnWrongSign?.addEventListener("click", async () => {
  const trueLabel = feedbackTrueLabel.value;
  const consent = feedbackConsent.checked;
  let imagePayload = null;
  if (consent) {
    const camData = captureCanvasDataUrl();
    if (camData) imagePayload = camData;
    else if (lastImageBlobOrFile) {
      imagePayload = await new Promise((resolve) => {
        const rd = new FileReader();
        rd.onload = () => resolve(rd.result);
        rd.readAsDataURL(lastImageBlobOrFile);
      });
    }
  }
  const res = await (await fetch("/hastanet/feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      predicted_label: lastLabel,
      true_label: trueLabel,
      consent,
      image: imagePayload,
    }),
  })).json();
  feedbackStatus.textContent = res.saved_filename
    ? `Saved '${trueLabel}' sample (${res.saved_filename}) for retraining!`
    : `Logged correction '${lastLabel}' → '${trueLabel}'.`;
  loadDatasetStats();
});

// =========================================================================
// TURNITIN PLAGIARISM CHECKER & AI / PLAGIARISM REMOVER
// =========================================================================
const academicTextarea = document.getElementById("academic-textarea");
const academicFileInput = document.getElementById("academic-file-input");

document.getElementById("btn-academic-sample")?.addEventListener("click", () => {
  academicTextarea.value =
    "In today's rapidly evolving landscape, sign language recognition plays a pivotal role and bridges the communication gap between deaf individuals and hearing communities. " +
    "Transfer learning with MobileNetV2 enables lightweight real-time hand gesture classification on edge devices. " +
    "Furthermore, it is worth noting that detecting the hand region first prevents background faces from distracting convolutional classifiers. " +
    "In conclusion, leveraging cutting-edge Gradient-weighted Class Activation Mapping highlights discriminative spatial regions driving neural network predictions.";
});

function renderAcademicReport(data) {
  document.getElementById("turnitin-sim").textContent = `${data.similarity_index}%`;
  document.getElementById("turnitin-ai").textContent = `${data.ai_probability}%`;
  document.getElementById("turnitin-human").textContent = `${data.human_score}%`;
  document.getElementById("turnitin-burst").textContent = `${data.stats.burstiness_std}`;
  document.getElementById("turnitin-band").textContent = `Turnitin Band: ${data.turnitin_band} · ${data.stats.word_count} words across ${data.stats.sentence_count} sentences`;

  const view = document.getElementById("academic-highlighted-view");
  view.innerHTML = (data.sentences || [])
    .map((s) => {
      let cls = "";
      if (s.plagiarism_flag && s.ai_flag) cls = "hl-both";
      else if (s.plagiarism_flag) cls = "hl-plag";
      else if (s.ai_flag) cls = "hl-ai";
      const tip = [
        s.matched_source ? `Match: ${s.matched_source.id} (${s.matched_source.similarity}%)` : "",
        s.ai_markers?.length ? `AI markers: ${s.ai_markers.join(", ")}` : "",
      ].filter(Boolean).join(" | ");
      return `<span class="${cls}" title="${tip}">${s.text}</span> `;
    })
    .join("");

  const srcEl = document.getElementById("academic-sources-list");
  srcEl.innerHTML = (data.matched_sources || []).length
    ? data.matched_sources.map((m) => `<div class="trace-item"><div class="trace-top"><span class="node-tag">${m.id}</span><span>${m.max_sim}% match</span></div><div>${m.title}</div></div>`).join("")
    : '<div class="hint">No matched sources above similarity threshold.</div>';
}

document.getElementById("btn-academic-check")?.addEventListener("click", async () => {
  const text = academicTextarea.value.trim();
  const res = await (await fetch("/academic/check", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  })).json();
  if (res.error) return alert(res.error);
  document.getElementById("academic-delta-box").hidden = true;
  document.getElementById("academic-cleaned-wrap").hidden = true;
  renderAcademicReport(res);
});

document.getElementById("btn-academic-clean")?.addEventListener("click", async () => {
  const text = academicTextarea.value.trim();
  const res = await (await fetch("/academic/remove", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, mode: "academic" }),
  })).json();
  if (res.error) return alert(res.error);

  const deltaBox = document.getElementById("academic-delta-box");
  deltaBox.hidden = false;
  deltaBox.textContent = `${res.engine_used}: Similarity ${res.before.similarity_index}% → ${res.after.similarity_index}% (↓${res.reduction.similarity_drop}%) · AI Score ${res.before.ai_probability}% → ${res.after.ai_probability}% (↓${res.reduction.ai_drop}%)`;

  renderAcademicReport({
    ...res.after,
    human_score: (100 - res.after.ai_probability).toFixed(1),
  });
  document.getElementById("academic-cleaned-wrap").hidden = false;
  document.getElementById("academic-cleaned-text").value = res.cleaned_text;
});

academicFileInput?.addEventListener("change", async () => {
  if (!academicFileInput.files.length) return;
  const form = new FormData();
  form.append("file", academicFileInput.files[0]);
  const res = await (await fetch("/academic/check", { method: "POST", body: form })).json();
  if (res.error) return alert(res.error);
  academicTextarea.value = (res.sentences || []).map((s) => s.text).join(" ");
  renderAcademicReport(res);
  academicFileInput.value = "";
});

async function loadAcademicReferences() {
  const data = await (await fetch("/academic/references")).json();
  document.getElementById("ref-status").textContent = `Reference corpus active: ${(data.references || []).length} journal sources.`;
}

document.getElementById("btn-add-ref")?.addEventListener("click", async () => {
  const title = document.getElementById("ref-title-input").value.trim();
  const text = document.getElementById("ref-text-input").value.trim();
  const res = await (await fetch("/academic/references", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title, text }),
  })).json();
  if (res.error) return (document.getElementById("ref-status").textContent = res.error);
  document.getElementById("ref-title-input").value = "";
  document.getElementById("ref-text-input").value = "";
  loadAcademicReferences();
});

document.getElementById("btn-copy-cleaned")?.addEventListener("click", async () => {
  await navigator.clipboard.writeText(document.getElementById("academic-cleaned-text").value);
});
document.getElementById("btn-download-cleaned")?.addEventListener("click", () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([document.getElementById("academic-cleaned-text").value], { type: "text/plain" }));
  a.download = "humanized_research_paper.txt";
  a.click();
});

// =========================================================================
// CHANDIGARH UNIVERSITY MOHALI PLACEMENT & INCLUSIVE CAREER CELL
// =========================================================================
let placementDrives = [];
let placementQuestions = [];
let latestShortlistData = null;

async function loadPlacementConfig() {
  const data = await (await fetch("/placement/config")).json();
  placementDrives = data.drives || [];
  placementQuestions = data.mock_questions || [];

  const driveSel = document.getElementById("place-drive-select");
  if (driveSel && placementDrives.length) {
    driveSel.innerHTML = placementDrives
      .map((d) => `<option value="${d.id}">${d.company} (${d.package_lpa} · Min ${d.min_cgpa})</option>`)
      .join("");
    document.getElementById("place-jd-text").value = placementDrives[0].jd;
  }

  const qSel = document.getElementById("place-mock-q");
  if (qSel && placementQuestions.length) {
    qSel.innerHTML = placementQuestions
      .map((q) => `<option value="${q.id}">[${q.category}] ${q.question}</option>`)
      .join("");
  }

  const deskEl = document.getElementById("place-desk-cards");
  if (deskEl) {
    deskEl.innerHTML = (data.placement_cards || [])
      .map((c) => `<button type="button" class="campus-card-btn place-desk-btn" data-en="${c.en}" data-hi="${c.hi}" data-pa="${c.pa}"><span class="cc-icon">${c.icon}</span><strong>${c.en}</strong><span>${c.hi} · ${c.pa}</span></button>`)
      .join("");
    deskEl.querySelectorAll(".place-desk-btn").forEach((btn) => {
      btn.addEventListener("click", () => speakTextLang(btn.dataset.en, "en-IN"));
    });
  }
}

document.getElementById("place-drive-select")?.addEventListener("change", (e) => {
  const found = placementDrives.find((d) => d.id === e.target.value);
  if (found) document.getElementById("place-jd-text").value = found.jd;
});

document.getElementById("btn-place-sample")?.addEventListener("click", () => {
  document.getElementById("place-resume-text").value =
    "B.E. CSE student at Chandigarh University, Mohali (CGPA 8.4). Built HastaNet SignSense AI using Python, TensorFlow MobileNetV2, PyTorch SignTinyResCNN, scikit-learn Random Forest, MediaPipe, Flask REST API, LangGraph, LangChain, Docker, Git, and SQL. Achieved 99.9% test accuracy and <170ms inference latency.";
});

function renderPlacementResult(res) {
  if (res.error) return alert(res.error);
  document.getElementById("place-ats").textContent = `${res.ats_score}%`;
  document.getElementById("place-tfidf").textContent = `${res.tfidf_similarity_pct}%`;
  const eligEl = document.getElementById("place-elig");
  eligEl.textContent = res.eligible ? "Eligible ✓" : "Check Criteria";
  eligEl.className = res.eligible ? "ok-text" : "warn-text";
  document.getElementById("place-skill-cnt").textContent = `${res.matched_skills.length}/${res.matched_skills.length + res.missing_skills.length}`;
  document.getElementById("place-suggestions").textContent = [...res.suggestions, ...res.star_bullets.slice(0, 1)].join(" · ");
  document.getElementById("place-skill-chips").innerHTML =
    res.matched_skills.map((s) => `<span class="pill">✓ ${s}</span>`).join("") +
    res.missing_skills.map((s) => `<span class="suggest-chip">+ Gap: ${s}</span>`).join("");
}

document.getElementById("btn-place-analyze")?.addEventListener("click", async () => {
  const drive = placementDrives.find((d) => d.id === document.getElementById("place-drive-select").value);
  const res = await (await fetch("/placement/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      resume_text: document.getElementById("place-resume-text").value,
      jd_text: document.getElementById("place-jd-text").value,
      cgpa: Number(document.getElementById("place-cgpa").value || 7.5),
      backlogs: Number(document.getElementById("place-backlogs").value || 0),
      min_cgpa: drive ? drive.min_cgpa : 6.5,
    }),
  })).json();
  renderPlacementResult(res);
});

document.getElementById("place-resume-file")?.addEventListener("change", async (e) => {
  if (!e.target.files.length) return;
  const drive = placementDrives.find((d) => d.id === document.getElementById("place-drive-select").value);
  const form = new FormData();
  form.append("file", e.target.files[0]);
  form.append("jd_text", document.getElementById("place-jd-text").value);
  form.append("cgpa", document.getElementById("place-cgpa").value);
  form.append("backlogs", document.getElementById("place-backlogs").value);
  form.append("min_cgpa", String(drive ? drive.min_cgpa : 6.5));
  renderPlacementResult(await (await fetch("/placement/analyze", { method: "POST", body: form })).json());
  e.target.value = "";
});

document.getElementById("btn-place-use-sign")?.addEventListener("click", () => {
  document.getElementById("place-mock-ans").value = words.length ? words.join(" ") : (polishedText || "Hello I built HastaNet AI project at Chandigarh University using Python and MediaPipe.");
});

document.getElementById("btn-place-speak-q")?.addEventListener("click", () => {
  const q = placementQuestions.find((item) => item.id === document.getElementById("place-mock-q").value);
  if (q) speakTextLang(q.question, "en-IN");
});

document.getElementById("btn-place-eval-mock")?.addEventListener("click", async () => {
  const res = await (await fetch("/placement/interview", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question_id: document.getElementById("place-mock-q").value,
      answer_text: document.getElementById("place-mock-ans").value,
    }),
  })).json();
  if (res.error) return (document.getElementById("place-mock-result").textContent = res.error);
  document.getElementById("place-mock-result").textContent = `Score: ${res.score}% (${res.verdict}) · Matched: [${res.matched_keywords.join(", ")}] · Tip: ${res.tip}`;
});

document.getElementById("btn-place-shortlist")?.addEventListener("click", async () => {
  const drive = placementDrives.find((d) => d.id === document.getElementById("place-drive-select").value);
  const jd = document.getElementById("place-jd-text").value || (drive ? drive.jd : "");
  const sampleBatch = [
    { uid: "22BCS1042", name: "Amritpal Kaur", cgpa: 8.6, backlogs: 0, resume: document.getElementById("place-resume-text").value || "Python TensorFlow PyTorch scikit-learn Flask LangChain LangGraph Docker Git SQL NLP" },
    { uid: "22BCS1108", name: "Rohan Sharma", cgpa: 7.8, backlogs: 0, resume: "Python Java SQL Git REST API Docker cloud Linux HTML CSS JavaScript" },
    { uid: "22BCS1195", name: "Simranjeet Singh", cgpa: 6.9, backlogs: 1, resume: "Excel Power BI SQL Python Pandas communication" },
  ];
  const res = await (await fetch("/placement/shortlist", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ candidates: sampleBatch, jd_text: jd, min_cgpa: drive ? drive.min_cgpa : 6.5 }),
  })).json();
  latestShortlistData = res;
  document.querySelector("#place-shortlist-table tbody").innerHTML = (res.candidates || [])
    .map((c) => `<tr><td><code>${c.uid}</code></td><td>${c.name}</td><td>${c.cgpa}</td><td>${c.ats_score}%</td><td class="${c.status === "Shortlisted" ? "ok-text" : "warn-text"}">${c.status}</td></tr>`)
    .join("");
});

document.getElementById("btn-place-n8n")?.addEventListener("click", async () => {
  const summary = latestShortlistData
    ? `CU Mohali Placement Shortlist: ${latestShortlistData.shortlisted_count}/${latestShortlistData.total_evaluated} candidates shortlisted.`
    : "CU Mohali Placement Drive Alert dispatched.";
  await fetch("/n8n/trigger", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ polished_text: summary, intent: "Placement Shortlist", confidence: 0.99, tokens: ["placement", "cu_mohali"] }),
  });
  document.getElementById("place-mock-result").textContent = `${summary} Sent to n8n automation!`;
});

// =========================================================================
// OVERLEAF LATEX STUDIO (IEEE, SPRINGER LNCS, SYNOPSIS, FULL REPORT)
// =========================================================================
let overleafDocs = {};
let activeOverleafDoc = "ieee";

function getOverleafMeta(syncDisk = false) {
  return {
    title: document.getElementById("ov-title")?.value.trim(),
    authors: document.getElementById("ov-authors")?.value.trim(),
    email: document.getElementById("ov-email")?.value.trim(),
    uid: document.getElementById("ov-uid")?.value.trim(),
    supervisor: document.getElementById("ov-supervisor")?.value.trim(),
    sync_disk: syncDisk,
  };
}

async function loadOverleafTemplates(syncDisk = false) {
  try {
    const res = await (await fetch("/overleaf/templates", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(getOverleafMeta(syncDisk)),
    })).json();
    overleafDocs = res.docs || {};
    const prev = document.getElementById("ov-latex-preview");
    if (prev) prev.textContent = overleafDocs[activeOverleafDoc] || "";

    const sel = document.getElementById("ov-file-select");
    if (sel) {
      const modularMains = ["main_ieee", "main_springer", "main_synopsis", "main_report", "references", "readme"];
      const sections = res.section_files || [];
      const codes = res.code_files || [];
      sel.innerHTML = [
        `<optgroup label="Standalone Previews">${["ieee", "springer", "synopsis", "report"].map((k) => `<option value="doc:${k}">${k} (standalone single-file)</option>`).join("")}</optgroup>`,
        `<optgroup label="Modular Master Files">${modularMains.map((k) => `<option value="doc:${k}">${k === "references" ? "references.bib" : k === "readme" ? "README_OVERLEAF.md" : k + ".tex"}</option>`).join("")}</optgroup>`,
        `<optgroup label="Separate Section Files (sections/)">${sections.map((s) => `<option value="doc:${s}">${s}</option>`).join("")}</optgroup>`,
        `<optgroup label="Synchronized Full Code (code/)">${codes.map((c) => `<option value="code:${c}">${c}</option>`).join("")}</optgroup>`,
      ].join("");
    }
  } catch {}
}

document.getElementById("ov-file-select")?.addEventListener("change", async (e) => {
  const val = e.target.value || "";
  const prev = document.getElementById("ov-latex-preview");
  if (!prev) return;
  if (val.startsWith("doc:")) {
    const key = val.slice(4);
    prev.textContent = overleafDocs[key] || "";
  } else if (val.startsWith("code:")) {
    const rel = val.slice(5);
    prev.textContent = `Loading ${rel}…`;
    try {
      const data = await (await fetch(`/overleaf/code-file?path=${encodeURIComponent(rel)}`)).json();
      prev.textContent = data.content || data.error || "";
    } catch {
      prev.textContent = "Failed to load synchronized source file.";
    }
  }
});

document.querySelectorAll(".ov-tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".ov-tab").forEach((t) => t.classList.remove("active"));
    tab.classList.add("active");
    activeOverleafDoc = tab.dataset.ov;
    const prev = document.getElementById("ov-latex-preview");
    if (prev) prev.textContent = overleafDocs[activeOverleafDoc] || "";
  });
});

document.getElementById("btn-ov-regenerate")?.addEventListener("click", () => loadOverleafTemplates(true));

document.getElementById("btn-ov-open")?.addEventListener("click", () => {
  const latex = overleafDocs[activeOverleafDoc] || "";
  if (!latex) return;
  document.getElementById("overleaf-snip-field").value = latex;
  document.getElementById("overleaf-snip-name").value = `HastaNet_${activeOverleafDoc}.tex`;
  document.getElementById("overleaf-post-form").submit();
});

async function downloadOverleafZip(docType) {
  const res = await fetch(`/overleaf/download/${docType}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(getOverleafMeta(false)),
  });
  const blob = await res.blob();
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `HastaNet_${docType}_Overleaf.zip`;
  a.click();
}

document.getElementById("btn-ov-zip")?.addEventListener("click", () => downloadOverleafZip(activeOverleafDoc));
document.getElementById("btn-ov-all-zip")?.addEventListener("click", () => downloadOverleafZip("all"));

document.getElementById("btn-ov-turnitin")?.addEventListener("click", () => {
  const raw = overleafDocs[activeOverleafDoc] || "";
  const prose = raw
    .replace(/\\(begin|end)\{[^}]+\}/g, " ")
    .replace(/\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{([^}]*)\})?/g, " $3 ")
    .replace(/[{}%]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  academicTextarea.value = prose;
  document.getElementById("btn-academic-check")?.click();
});

async function autoInitializeApp() {
  await checkHealth();
  await loadSamples();
  const classes = Array.from(headerClasses.querySelectorAll(".pill")).map((el) => el.textContent.trim());
  bindTouchPad(classes);
  refreshNlpAssist();
  initMediaPipeHands();
  loadHastaNetConfig();
  loadPlacementConfig();
  loadAcademicReferences();
  loadOverleafTemplates();

  // Immediately run an initial prediction & pre-populate AI tabs automatically
  if (autoDemoSamples.length) {
    const initial = autoDemoSamples.find((s) => s.name === "6.jpg") || autoDemoSamples[0];
    await runSampleUrlPrediction(initial.url, initial.name);
  }
  runNluAnalysis(["hello", "how", "are", "you"]);
  loadModelInfo();
  loadMlopsStatus();
  loadCyberStatus();
  loadN8nConfig();
  loadN8nWorkflow();
  loadEmbeddings();
  loadDatasetStats();

  // Auto-start live camera, or seamlessly fall back to Auto-Run Demo Cycle
  startCamera(true);
}

autoInitializeApp();
