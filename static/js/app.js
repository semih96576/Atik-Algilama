(() => {
  const state = {
    categories: {},
    streamActive: false,
    streamSessionId: 0,
    connectingUntil: 0,
    voiceEnabled: true,
    lastSpokenEventId: -1,
    spokenEventIds: new Set(),
    polling: false,
    defaultsApplied: false,
    lastHistoryKey: "",
    drawingRoi: false,
    roiDragStart: null,
    roiDragCurrent: null,
    turkishVoice: null,
    audioPlayer: null,
    speechQueue: [],
    isSpeaking: false,
  };

  const el = {
    modelBadge: document.getElementById("modelBadge"),
    cameraStatusDot: document.getElementById("cameraStatusDot"),
    cameraStatusText: document.getElementById("cameraStatusText"),
    streamMeta: document.getElementById("streamMeta"),
    videoStage: document.getElementById("videoStage"),
    videoStream: document.getElementById("videoStream"),
    videoEmpty: document.getElementById("videoEmpty"),
    videoHud: document.getElementById("videoHud"),
    hudFps: document.getElementById("hudFps"),
    hudGround: document.getElementById("hudGround"),
    workflowBanner: document.getElementById("workflowBanner"),
    roiCanvas: document.getElementById("roiCanvas"),
    roiHint: document.getElementById("roiHint"),
    btnResetGround: document.getElementById("btnResetGround"),
    btnRotateCamera: document.getElementById("btnRotateCamera"),
    btnDrawRoi: document.getElementById("btnDrawRoi"),
    btnStartDetection: document.getElementById("btnStartDetection"),
    btnStopDetection: document.getElementById("btnStopDetection"),
    btnRelearn: document.getElementById("btnRelearn"),
    btnFullscreen: document.getElementById("btnFullscreen"),
    btnStopCamera: document.getElementById("btnStopCamera"),
    btnVoiceToggle: document.getElementById("btnVoiceToggle"),
    voiceIcon: document.getElementById("voiceIcon"),
    btnResetStats: document.getElementById("btnResetStats"),
    btnClearHistory: document.getElementById("btnClearHistory"),
    activeCountLabel: document.getElementById("activeCountLabel"),
    liveCategoryContainer: document.getElementById("liveCategoryContainer"),
    totalLoggedCount: document.getElementById("totalLoggedCount"),
    categoryGrid: document.getElementById("categoryGrid"),
    historyList: document.getElementById("historyList"),
    // Dahua Formu
    dahuaForm: document.getElementById("dahuaForm"),
    dahuaIp: document.getElementById("dahuaIp"),
    dahuaPort: document.getElementById("dahuaPort"),
    dahuaUser: document.getElementById("dahuaUser"),
    dahuaPass: document.getElementById("dahuaPass"),
    dahuaSubtype: document.getElementById("dahuaSubtype"),
    dahuaChannel: document.getElementById("dahuaChannel"),
    btnTogglePass: document.getElementById("btnTogglePass"),
    rtspPreviewText: document.getElementById("rtspPreviewText"),
    dahuaFeedback: document.getElementById("dahuaFeedback"),
    btnTestDahua: document.getElementById("btnTestDahua"),
    customRtsp: document.getElementById("customRtsp"),
    btnConnectCustomRtsp: document.getElementById("btnConnectCustomRtsp"),
    // DroidCam Telefon Kamerası
    droidcamForm: document.getElementById("droidcamForm"),
    droidcamIp: document.getElementById("droidcamIp"),
    droidcamPort: document.getElementById("droidcamPort"),
    droidcamQuality: document.getElementById("droidcamQuality"),
    droidcamPreviewText: document.getElementById("droidcamPreviewText"),
    droidcamFeedback: document.getElementById("droidcamFeedback"),
    btnTestDroidcam: document.getElementById("btnTestDroidcam"),
    btnQuickDroidcam: document.getElementById("btnQuickDroidcam"),
    // PC Kamerası / DroidCam USB
    webcamSelect: document.getElementById("webcamSelect"),
    btnScanWebcams: document.getElementById("btnScanWebcams"),
    webcamFeedback: document.getElementById("webcamFeedback"),
    btnStartWebcam: document.getElementById("btnStartWebcam"),
    btnQuickConnect: document.getElementById("btnQuickConnect"),
    btnQuickWebcam: document.getElementById("btnQuickWebcam"),
  };

  function showFeedback(targetEl, type, text) {
    targetEl.className = `feedback ${type}`;
    targetEl.textContent = text;
    targetEl.classList.remove("hidden");
  }

  function switchTab(tabId) {
    document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === tabId));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === tabId));
  }
  document.querySelectorAll(".tab").forEach((btn) => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));

  // =========================================================
  // SESLİ BİLDİRİM — SADECE ÇÖP KATEGORİSİNİ SÖYLER!
  // =========================================================
  function loadTurkishVoice() {
    if (!("speechSynthesis" in window)) return;
    const voices = window.speechSynthesis.getVoices() || [];
    state.turkishVoice = voices.find((v) => v.lang && v.lang.toLowerCase().startsWith("tr")) || null;
  }
  if ("speechSynthesis" in window) {
    loadTurkishVoice();
    window.speechSynthesis.onvoiceschanged = loadTurkishVoice;
  }

  function playServerTts(text, onDone) {
    try {
      if (state.audioPlayer) state.audioPlayer.pause();
      const audio = new Audio(`/api/tts?text=${encodeURIComponent(text)}`);
      state.audioPlayer = audio;
      audio.onended = () => onDone && onDone();
      audio.onerror = () => onDone && onDone();
      audio.play().catch(() => onDone && onDone());
    } catch {
      if (onDone) onDone();
    }
  }

  function processSpeechQueue() {
    if (state.isSpeaking || state.speechQueue.length === 0) return;
    const text = state.speechQueue.shift();
    if (!text) return;
    state.isSpeaking = true;

    let finished = false;
    let guardTimer = null;
    const done = () => {
      if (finished) return;
      finished = true;
      if (guardTimer) clearTimeout(guardTimer);
      state.isSpeaking = false;
      setTimeout(processSpeechQueue, 120);
    };
    guardTimer = setTimeout(done, 4500);

    if ("speechSynthesis" in window) {
      loadTurkishVoice();
      if (state.turkishVoice) {
        try {
          const utter = new SpeechSynthesisUtterance(text);
          utter.voice = state.turkishVoice;
          utter.lang = "tr-TR";
          utter.rate = 1.05;
          utter.onend = done;
          utter.onerror = done;
          window.speechSynthesis.speak(utter);
          return;
        } catch {}
      }
    }
    playServerTts(text, done);
  }

  function speakCategoryOnly(categoryName) {
    if (!state.voiceEnabled || !categoryName) return;
    const cleanCat = categoryName.replace(/\s*\/\s*/g, " ").trim();
    if (state.speechQueue.length >= 4) state.speechQueue.shift();
    state.speechQueue.push(cleanCat);
    processSpeechQueue();
  }

  el.btnVoiceToggle.addEventListener("click", () => {
    state.voiceEnabled = !state.voiceEnabled;
    el.voiceIcon.textContent = state.voiceEnabled ? "🔊" : "🔇";
    el.btnVoiceToggle.classList.toggle("active", state.voiceEnabled);
    if (!state.voiceEnabled && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
      state.speechQueue = [];
    }
  });

  // Tam Ekran
  el.btnFullscreen.addEventListener("click", () => {
    if (!document.fullscreenElement) el.videoStage.requestFullscreen?.().catch(() => {});
    else document.exitFullscreen?.().catch(() => {});
  });

  // Algılamayı Başlat / Durdur (Zemin çizildikten sonra!)
  el.btnStartDetection.addEventListener("click", async () => {
    const res = await fetch("/api/detection/start", { method: "POST" });
    const data = await res.json();
    if (!data.ok) {
      alert(data.message || "Önce zemini çizin.");
    }
    pollState();
  });

  el.btnStopDetection.addEventListener("click", async () => {
    await fetch("/api/detection/stop", { method: "POST" });
    pollState();
  });

  // Ortamı Yeniden Öğren (algılama açıkken, sayaçları silmeden)
  el.btnRelearn.addEventListener("click", async () => {
    await fetch("/api/ground/relearn", { method: "POST" });
    pollState();
  });

  // Zemini Sıfırla (Eski çizili zemini ve arka planı siler)
  el.btnResetGround.addEventListener("click", async () => {
    await fetch("/api/ground/reset", { method: "POST" });
    pollState();
  });

  // Görüntüyü 90° Döndür (Telefon dik/yan montaj düzeltmesi)
  el.btnRotateCamera.addEventListener("click", async () => {
    const res = await fetch("/api/camera/rotate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({}) });
    const data = await res.json();
    if (data.ok) {
      el.btnRotateCamera.textContent = data.rotation ? `↻ Döndür (${data.rotation}°)` : "↻ Döndür";
    }
    pollState();
  });

  // Dahua RTSP Önizleme
  function updateRtspPreview() {
    const ip = el.dahuaIp.value.trim() || "192.168.1.x";
    const port = el.dahuaPort.value || "554";
    const user = el.dahuaUser.value.trim();
    const hasPass = el.dahuaPass.value.length > 0;
    const ch = el.dahuaChannel.value || "1";
    const sub = el.dahuaSubtype.value || "0";
    const auth = user ? `${user}${hasPass ? ":****" : ""}@` : "";
    el.rtspPreviewText.textContent = `rtsp://${auth}${ip}:${port}/cam/realmonitor?channel=${ch}&subtype=${sub}`;
  }
  [el.dahuaIp, el.dahuaPort, el.dahuaUser, el.dahuaPass, el.dahuaChannel, el.dahuaSubtype].forEach((i) =>
    i.addEventListener("input", updateRtspPreview)
  );
  updateRtspPreview();

  el.btnTogglePass.addEventListener("click", () => {
    el.dahuaPass.type = el.dahuaPass.type === "password" ? "text" : "password";
  });

  function activateVideoElement(forceReload = false) {
    state.connectingUntil = Date.now() + 4500;
    if (!state.streamActive || forceReload) {
      el.videoStream.src = `/video_feed?t=${Date.now()}`;
      state.streamActive = true;
    }
    el.videoStream.classList.remove("hidden");
    el.videoHud.classList.remove("hidden");
    el.videoEmpty.classList.add("hidden");
    el.btnStopCamera.classList.remove("hidden");
    el.btnRotateCamera.classList.remove("hidden");
  }

  function deactivateVideoElement() {
    state.streamActive = false;
    state.streamSessionId = 0;
    el.videoStream.removeAttribute("src");
    el.videoStream.classList.add("hidden");
    el.videoHud.classList.add("hidden");
    el.videoEmpty.classList.remove("hidden");
    el.btnStopCamera.classList.add("hidden");
    el.btnRotateCamera.classList.add("hidden");
  }

  // Akış bağlantısı kesilirse otomatik yeniden bağlan
  el.videoStream.addEventListener("error", () => {
    if (state.streamActive) {
      setTimeout(() => {
        if (state.streamActive) {
          el.videoStream.src = `/video_feed?t=${Date.now()}`;
        }
      }, 1000);
    }
  });

  function getDahuaPayload() {
    return {
      ip: el.dahuaIp.value.trim(),
      port: Number(el.dahuaPort.value) || 554,
      username: el.dahuaUser.value.trim(),
      password: el.dahuaPass.value,
      channel: Number(el.dahuaChannel.value) || 1,
      subtype: Number(el.dahuaSubtype.value) || 0,
    };
  }

  el.btnTestDahua.addEventListener("click", async () => {
    const payload = getDahuaPayload();
    if (!payload.ip) return showFeedback(el.dahuaFeedback, "err", "Lütfen IP adresini girin.");
    el.btnTestDahua.disabled = true;
    showFeedback(el.dahuaFeedback, "info", "Bağlantı test ediliyor...");
    try {
      const res = await fetch("/api/camera/test", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
      const data = await res.json();
      showFeedback(el.dahuaFeedback, data.ok ? "ok" : "err", data.message);
    } catch {
      showFeedback(el.dahuaFeedback, "err", "Sunucuya ulaşılamadı.");
    } finally {
      el.btnTestDahua.disabled = false;
    }
  });

  el.dahuaForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const payload = getDahuaPayload();
    if (!payload.ip) return showFeedback(el.dahuaFeedback, "err", "Lütfen IP adresini girin.");
    showFeedback(el.dahuaFeedback, "info", "Dahua RTSP akışı başlatılıyor...");
    const res = await fetch("/api/camera/dahua", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
    const data = await res.json();
    if (data.ok) {
      state.streamSessionId = data.camera ? data.camera.session_id : 0;
      activateVideoElement(true);
      showFeedback(el.dahuaFeedback, "ok", "Dahua kamera akışı başlatıldı.");
    } else {
      showFeedback(el.dahuaFeedback, "err", data.message || "Bağlantı başlatılamadı.");
    }
  });

  el.btnConnectCustomRtsp.addEventListener("click", async () => {
    const url = el.customRtsp.value.trim();
    if (!/^(rtsp|https?):\/\//i.test(url)) return showFeedback(el.dahuaFeedback, "err", "Geçerli rtsp:// veya http:// adresi girin.");
    const res = await fetch("/api/camera/rtsp", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ rtsp_url: url }) });
    const data = await res.json();
    if (data.ok) {
      state.streamSessionId = data.camera ? data.camera.session_id : 0;
      activateVideoElement(true);
    }
  });

  el.btnStopCamera.addEventListener("click", async () => {
    state.connectingUntil = 0;
    await fetch("/api/camera/stop", { method: "POST" });
    deactivateVideoElement();
    el.dahuaFeedback.classList.add("hidden");
    el.droidcamFeedback.classList.add("hidden");
    el.webcamFeedback.classList.add("hidden");
  });

  // DroidCam Wi-Fi Telefon Kamerası
  function updateDroidcamPreview() {
    const ip = el.droidcamIp.value.trim() || "192.168.1.x";
    const port = el.droidcamPort.value || "4747";
    const q = el.droidcamQuality.value || "auto";
    if (/^https?:\/\//i.test(ip)) {
      el.droidcamPreviewText.textContent = ip;
      return;
    }
    const suffix = q === "1080p" ? "/mjpegfeed?1920x1080" : q === "720p" ? "/mjpegfeed?1280x720" : "/video";
    el.droidcamPreviewText.textContent = `http://${ip}:${port}${suffix}`;
  }
  [el.droidcamIp, el.droidcamPort, el.droidcamQuality].forEach((i) => i.addEventListener("input", updateDroidcamPreview));
  updateDroidcamPreview();

  function getDroidcamPayload() {
    return {
      ip: el.droidcamIp.value.trim(),
      port: Number(el.droidcamPort.value) || 4747,
      quality: el.droidcamQuality.value || "auto",
    };
  }

  el.btnTestDroidcam.addEventListener("click", async () => {
    const payload = getDroidcamPayload();
    if (!payload.ip) return showFeedback(el.droidcamFeedback, "err", "Lütfen telefonun DroidCam IP adresini girin.");
    el.btnTestDroidcam.disabled = true;
    showFeedback(el.droidcamFeedback, "info", "DroidCam bağlantısı test ediliyor...");
    try {
      const res = await fetch("/api/camera/droidcam/test", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      showFeedback(el.droidcamFeedback, data.ok ? "ok" : "err", data.message);
    } catch {
      showFeedback(el.droidcamFeedback, "err", "Sunucuya ulaşılamadı.");
    } finally {
      el.btnTestDroidcam.disabled = false;
    }
  });

  el.droidcamForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const payload = getDroidcamPayload();
    if (!payload.ip) return showFeedback(el.droidcamFeedback, "err", "Lütfen telefonun DroidCam IP adresini girin.");
    showFeedback(el.droidcamFeedback, "info", "DroidCam telefon kamerası başlatılıyor...");
    const res = await fetch("/api/camera/droidcam", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (data.ok) {
      state.streamSessionId = data.camera ? data.camera.session_id : 0;
      activateVideoElement(true);
      showFeedback(el.droidcamFeedback, "ok", "DroidCam akışı başlatıldı.");
    } else {
      showFeedback(el.droidcamFeedback, "err", data.message || "DroidCam başlatılamadı.");
    }
  });

  // PC Kamerası Tarama
  async function scanWebcams() {
    el.btnScanWebcams.disabled = true;
    showFeedback(el.webcamFeedback, "info", "PC kameraları taranıyor...");
    try {
      const res = await fetch("/api/camera/webcams");
      const data = await res.json();
      if (data.ok && Array.isArray(data.webcams) && data.webcams.length > 0) {
        el.webcamSelect.innerHTML = data.webcams
          .map((c) => `<option value="${c.index}">${c.is_droidcam ? "📱 " : "📷 "}#${c.index} — ${c.name}</option>`)
          .join("");
        showFeedback(el.webcamFeedback, "ok", `${data.webcams.length} kamera bulundu.`);
      } else {
        showFeedback(el.webcamFeedback, "err", "Aktif PC kamerası bulunamadı.");
      }
    } catch {
      showFeedback(el.webcamFeedback, "err", "Kamera taraması başarısız.");
    } finally {
      el.btnScanWebcams.disabled = false;
    }
  }
  el.btnScanWebcams.addEventListener("click", scanWebcams);

  async function startWebcam() {
    const idx = Number(el.webcamSelect.value) || 0;
    const selOpt = el.webcamSelect.options[el.webcamSelect.selectedIndex];
    const lbl = selOpt ? selOpt.textContent.replace(/^[📱📷]\s*/, "").trim() : `PC Kamerası #${idx}`;
    showFeedback(el.webcamFeedback, "info", `${lbl} açılıyor...`);
    const res = await fetch("/api/camera/webcam", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ index: idx, label: lbl }),
    });
    const data = await res.json();
    if (data.ok) {
      state.streamSessionId = data.camera ? data.camera.session_id : 0;
      activateVideoElement(true);
      showFeedback(el.webcamFeedback, "ok", `${lbl} başlatıldı.`);
    }
  }
  el.btnStartWebcam.addEventListener("click", startWebcam);
  el.btnQuickDroidcam.addEventListener("click", () => { switchTab("tab-droidcam"); el.droidcamIp.focus(); });
  el.btnQuickWebcam.addEventListener("click", () => { switchTab("tab-webcam"); startWebcam(); });
  el.btnQuickConnect.addEventListener("click", () => { switchTab("tab-dahua"); el.dahuaIp.focus(); });

  // Sıfırla (Sayaçlar + geçmiş + eski çizili zemini siler)
  el.btnResetStats.addEventListener("click", async () => {
    await fetch("/api/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ clear_roi: true }),
    });
    state.lastSpokenEventId = 0;
    state.spokenEventIds.clear();
    state.lastHistoryKey = "";
    pollState();
  });

  // Yalnızca geçmişi temizle (çizili zemini korur)
  el.btnClearHistory.addEventListener("click", async () => {
    await fetch("/api/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ clear_roi: false }),
    });
    state.lastSpokenEventId = 0;
    state.spokenEventIds.clear();
    state.lastHistoryKey = "";
    pollState();
  });

  // Zemin ROI Çizimi
  function getRenderedImageBox() {
    const stageRect = el.videoStage.getBoundingClientRect();
    const natW = el.videoStream.naturalWidth || 16;
    const natH = el.videoStream.naturalHeight || 9;
    const stageRatio = stageRect.width / stageRect.height;
    const imgRatio = natW / natH;
    let drawW, drawH, offsetX, offsetY;
    if (imgRatio > stageRatio) {
      drawW = stageRect.width; drawH = stageRect.width / imgRatio; offsetX = 0; offsetY = (stageRect.height - drawH) / 2;
    } else {
      drawH = stageRect.height; drawW = stageRect.height * imgRatio; offsetX = (stageRect.width - drawW) / 2; offsetY = 0;
    }
    return { drawW, drawH, offsetX, offsetY };
  }

  function exitRoiMode() {
    state.drawingRoi = false;
    state.roiDragStart = null;
    state.roiDragCurrent = null;
    el.roiCanvas.getContext("2d").clearRect(0, 0, el.roiCanvas.width, el.roiCanvas.height);
    el.roiCanvas.classList.add("hidden");
    el.roiHint.classList.add("hidden");
    el.btnDrawRoi.classList.remove("active");
  }

  el.btnDrawRoi.addEventListener("click", () => {
    if (state.drawingRoi) return exitRoiMode();
    if (!state.streamActive) return alert("Önce IP Kamera, DroidCam veya PC kamerasını başlatın.");
    state.drawingRoi = true;
    el.roiCanvas.width = el.videoStage.clientWidth;
    el.roiCanvas.height = el.videoStage.clientHeight;
    el.roiCanvas.classList.remove("hidden");
    el.roiHint.classList.remove("hidden");
    el.btnDrawRoi.classList.add("active");
  });

  window.addEventListener("keydown", (e) => { if (e.key === "Escape" && state.drawingRoi) exitRoiMode(); });

  el.roiCanvas.addEventListener("mousedown", (e) => {
    const r = el.roiCanvas.getBoundingClientRect();
    state.roiDragStart = { x: e.clientX - r.left, y: e.clientY - r.top };
    state.roiDragCurrent = { ...state.roiDragStart };
  });

  el.roiCanvas.addEventListener("mousemove", (e) => {
    if (!state.roiDragStart) return;
    const r = el.roiCanvas.getBoundingClientRect();
    state.roiDragCurrent = { x: e.clientX - r.left, y: e.clientY - r.top };
    const ctx = el.roiCanvas.getContext("2d");
    ctx.clearRect(0, 0, el.roiCanvas.width, el.roiCanvas.height);
    const x = Math.min(state.roiDragStart.x, state.roiDragCurrent.x);
    const y = Math.min(state.roiDragStart.y, state.roiDragCurrent.y);
    const w = Math.abs(state.roiDragCurrent.x - state.roiDragStart.x);
    const h = Math.abs(state.roiDragCurrent.y - state.roiDragStart.y);
    ctx.fillStyle = "rgba(56, 189, 248, 0.18)";
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2.5;
    ctx.fillRect(x, y, w, h);
    ctx.strokeRect(x, y, w, h);
  });

  el.roiCanvas.addEventListener("mouseup", async () => {
    if (!state.roiDragStart || !state.roiDragCurrent) return;
    const box = getRenderedImageBox();
    const nx1 = Math.min(Math.max((Math.min(state.roiDragStart.x, state.roiDragCurrent.x) - box.offsetX) / box.drawW, 0), 1);
    const ny1 = Math.min(Math.max((Math.min(state.roiDragStart.y, state.roiDragCurrent.y) - box.offsetY) / box.drawH, 0), 1);
    const nx2 = Math.min(Math.max((Math.max(state.roiDragStart.x, state.roiDragCurrent.x) - box.offsetX) / box.drawW, 0), 1);
    const ny2 = Math.min(Math.max((Math.max(state.roiDragStart.y, state.roiDragCurrent.y) - box.offsetY) / box.drawH, 0), 1);
    exitRoiMode();
    if (nx2 - nx1 > 0.04 && ny2 - ny1 > 0.04) {
      await fetch("/api/roi", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ roi_enabled: true, roi: { x1: nx1, y1: ny1, x2: nx2, y2: ny2 } }),
      });
      pollState();
    }
  });

  // Render Fonksiyonları (SADECE ÇÖP KATEGORİSİ — CİSİM ADI YOK!)
  function renderLiveDetections(detections) {
    el.activeCountLabel.textContent = `${detections.length} atık tespit edildi`;
    if (!detections.length) {
      el.liveCategoryContainer.innerHTML = `
        <div class="no-trash-state">
          <span class="check-badge">✓</span>
          <div>
            <strong>Zeminde yeni atık tespit edilmedi</strong>
            <p>Yere yeni atılan atıkların kategorisi (Metal, Cam, Kağıt / Karton, Plastik) burada gösterilir.</p>
          </div>
        </div>`;
      return;
    }
    el.liveCategoryContainer.innerHTML = detections.map((d) => `
      <div class="detected-card" style="--cat-color: ${d.color_hex}">
        <div class="detected-card-top">
          <span class="detected-category-title">${d.category_name}</span>
          <span class="detected-conf">%${d.confidence_pct}</span>
        </div>
        <div class="detected-bin"><span class="bin-dot"></span><span>${d.bin_name}</span></div>
      </div>`).join("");
  }

  function renderCategoryGrid(categories, counts, activeDetections, total) {
    const activeIds = new Set(activeDetections.map((d) => d.category_id));
    el.totalLoggedCount.textContent = total;
    el.categoryGrid.innerHTML = Object.values(categories).map((cat) => {
      const count = counts[cat.id] || 0;
      const pct = total > 0 ? Math.round((count / total) * 100) : 0;
      return `
        <div class="cat-stat-card ${activeIds.has(cat.id) ? "is-active" : ""}" style="--cat-color: ${cat.color_hex}">
          <div class="cat-stat-head">
            <span class="cat-stat-name">${cat.name}</span>
            <span class="cat-stat-count">${count}</span>
          </div>
          <div class="cat-stat-bin">${cat.bin_name}</div>
          <div class="cat-bar-track"><div class="cat-bar-fill" style="width: ${pct}%"></div></div>
        </div>`;
    }).join("");
  }

  function renderHistory(history) {
    const key = history.length ? `${history[0].id}-${history.length}` : "empty";
    if (key === state.lastHistoryKey) return;
    state.lastHistoryKey = key;
    if (!history.length) {
      el.historyList.innerHTML = `<div class="history-empty">Henüz tespit kaydı yok.</div>`;
      return;
    }
    el.historyList.innerHTML = history.map((item) => {
      const photoHref = item.photo_url || item.snapshot_url || "";
      const thumb = item.snapshot_url
        ? (photoHref
            ? `<a href="${photoHref}" target="_blank" title="Tarih ve saat damgalı tam fotoğrafı aç"><img class="history-thumb" src="${item.snapshot_url}" alt="${item.category_name}" loading="lazy" /></a>`
            : `<img class="history-thumb" src="${item.snapshot_url}" alt="${item.category_name}" loading="lazy" />`)
        : `<div class="history-thumb"></div>`;
      const photoBtn = photoHref
        ? `<a href="${photoHref}" target="_blank" class="history-photo-link" title="Tarih/saat damgalı tam fotoğrafı aç">📷 Tam Fotoğraf</a>`
        : "";
      return `
      <div class="history-item" style="--cat-color: ${item.color_hex}">
        ${thumb}
        <div class="history-info">
          <div class="history-top">
            <span class="history-cat">${item.category_name}</span>
            <span class="history-time">${item.timestamp || item.time_short}</span>
          </div>
          <div class="history-meta">${item.bin_name} • %${item.confidence_pct} ${photoBtn}</div>
        </div>
      </div>`;
    }).join("");
  }

  async function pollState() {
    if (state.polling) return;
    state.polling = true;
    try {
      const res = await fetch("/api/state");
      if (!res.ok) return;
      const data = await res.json();
      state.categories = data.categories || {};
      if (!state.defaultsApplied && data.dahua_defaults) {
        state.defaultsApplied = true;
        const dd = data.dahua_defaults;
        if (dd.ip && !el.dahuaIp.value) el.dahuaIp.value = dd.ip;
        if (dd.username && !el.dahuaUser.value) el.dahuaUser.value = dd.username;
        if (dd.password && !el.dahuaPass.value) el.dahuaPass.value = dd.password;
        if (dd.port) el.dahuaPort.value = dd.port;
        updateRtspPreview();
      }
      const cam = data.camera;
      const det = data.detector;

      el.modelBadge.className = "badge badge-model";
      if (det.model_mode === "loading") {
        el.modelBadge.classList.add("loading");
        el.modelBadge.textContent = "Yapay Zeka Yükleniyor...";
      } else if (det.model_mode === "error") {
        el.modelBadge.classList.add("error");
        el.modelBadge.textContent = "Model Hatası";
      } else {
        el.modelBadge.textContent = `AI Hazır: ${det.model_name}`;
      }

      el.cameraStatusDot.className = "dot";
      if (cam.status === "connected") {
        el.cameraStatusDot.classList.add("dot-connected");
        el.cameraStatusText.textContent = cam.source_label;
        if (!state.streamActive || (cam.session_id && cam.session_id !== state.streamSessionId)) {
          state.streamSessionId = cam.session_id || 0;
          activateVideoElement(true);
        }
      } else if (cam.status === "connecting" || cam.status === "reconnecting") {
        el.cameraStatusDot.classList.add("dot-connecting");
        el.cameraStatusText.textContent = cam.message;
      } else if (cam.status === "error") {
        el.cameraStatusDot.classList.add("dot-error");
        el.cameraStatusText.textContent = cam.message;
        if (cam.source_type === "webcam") {
          showFeedback(el.webcamFeedback, "err", cam.message);
        } else if (cam.source_type === "droidcam") {
          showFeedback(el.droidcamFeedback, "err", cam.message);
        } else {
          showFeedback(el.dahuaFeedback, "err", cam.message);
        }
      } else {
        el.cameraStatusDot.classList.add("dot-idle");
        el.cameraStatusText.textContent = "Kamera Beklemede";
        if (state.streamActive && Date.now() > state.connectingUntil) {
          deactivateVideoElement();
        }
      }

      el.streamMeta.textContent = cam.status === "connected" && cam.width > 0
        ? `${cam.source_label} • ${cam.width}x${cam.height}`
        : (cam.message || "Kaynak bağlı değil");
      el.hudFps.textContent = `${cam.fps} FPS`;
      if (el.btnRotateCamera) {
        el.btnRotateCamera.textContent = cam.rotation ? `↻ Döndür (${cam.rotation}°)` : "↻ Döndür";
      }

      // 2 Aşamalı Akış Durumu: 1) Zemini Çiz -> 2) Algılamayı Başlat
      const roiDrawn = Boolean(det.roi_drawn);
      const detActive = Boolean(det.detection_active);

      el.btnStartDetection.disabled = !roiDrawn || !state.streamActive;
      el.btnStartDetection.classList.toggle("hidden", detActive);
      el.btnStopDetection.classList.toggle("hidden", !detActive);
      el.btnRelearn.classList.toggle("hidden", !detActive);
      el.btnResetGround.classList.toggle("hidden", !detActive);

      if (!state.streamActive) {
        el.workflowBanner.classList.add("hidden");
      } else if (!roiDrawn) {
        el.hudGround.className = "hud-pill hud-wait";
        el.hudGround.textContent = "⬚ 1. Adım: Zemini Çizin";
        el.workflowBanner.classList.remove("hidden");
        el.workflowBanner.innerHTML =
          "1. Adım: <strong>⬚ 1. Zemini Çiz</strong> butonuna basıp zemin alanını fare ile seçin.";
      } else if (!detActive) {
        el.hudGround.className = "hud-pill hud-wait";
        el.hudGround.textContent = "▶ 2. Adım: Algılamayı Başlatın";
        el.workflowBanner.classList.remove("hidden");
        el.workflowBanner.innerHTML =
          "Zemin seçildi! Zemin boşken <strong>▶ 2. Algılamayı Başlat</strong> butonuna tıklayın.";
      } else {
        el.workflowBanner.classList.add("hidden");
        el.hudGround.className = "hud-pill hud-ground";
        el.hudGround.textContent =
          det.ground_status && det.ground_status.bg_ready
            ? (det.ground_status.scene_state === "insan/kol var"
                ? "✋ Kol / İnsan Algılandı — Bekleniyor"
                : det.ground_status.scene_state === "hareket var"
                ? "⏳ Hareket Var — Nesnenin Durması Bekleniyor"
                : "⚡ Algılama Aktif (Yeni Atıklar İzleniyor)")
            : `⏳ Zemin Öğreniliyor (%${det.ground_status ? det.ground_status.warmup_progress : 0})`;
      }

      // Yeni kayıt geldiğinde SADECE çöp kategorisini sesli söyle (her cisim 1 kez!)
      if (state.lastSpokenEventId === -1) {
        state.lastSpokenEventId = det.latest_event_id;
        (det.history || []).forEach((ev) => state.spokenEventIds.add(ev.id));
      } else if (det.latest_event_id > state.lastSpokenEventId && det.history.length > 0) {
        const newEvents = det.history
          .filter((ev) => ev.id > state.lastSpokenEventId && !state.spokenEventIds.has(ev.id))
          .reverse();
        state.lastSpokenEventId = det.latest_event_id;
        newEvents.forEach((ev) => {
          state.spokenEventIds.add(ev.id);
          speakCategoryOnly(ev.category_name);
        });
      }

      renderLiveDetections(det.active_detections || []);
      renderCategoryGrid(state.categories, det.counts || {}, det.active_detections || [], det.total_logged || 0);
      renderHistory(det.history || []);
    } catch {
    } finally {
      state.polling = false;
    }
  }

  pollState();
  setInterval(pollState, 350);
})();
