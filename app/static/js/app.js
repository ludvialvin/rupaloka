/**
 * Rupaloka — logika antarmuka v0.2
 * Fitur: multi-file, undo/redo, crop interaktif, watermark, hapus latar,
 * batch dengan progres SSE, preset pipeline, tema, dan pintasan keyboard.
 */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const state = {
    files: [],            // File terpilih (multi)
    activeIndex: 0,       // Indeks file aktif
    originalURL: null,    // Object URL gambar asli
    resultBlob: null,     // Blob hasil terakhir
    resultURL: null,
    history: [],          // Riwayat Blob hasil (untuk undo)
    redoStack: [],
    busy: false,
    cropActive: false,
    view: "split",
    batchJobId: null,
    lastMetrics: null,
  };

  const ui = {
    dropzone: $("dropzone"), fileInput: $("fileInput"), dropPrompt: $("dropPrompt"),
    previewWrap: $("previewWrap"), imgBefore: $("imgBefore"), imgAfter: $("imgAfter"),
    divider: $("divider"), compare: $("compare"), spinner: $("spinner"),
    spinnerText: $("spinnerText"), progressBar: $("progressBar"),
    origMeta: $("origMeta"), newMeta: $("newMeta"), toast: $("toast"),
    gallery: $("gallery"), cropLayer: $("cropLayer"), cropBox: $("cropBox"),
    sideView: $("sideView"), sideBefore: $("sideBefore"), sideAfter: $("sideAfter"),
    metricsBox: $("metricsBox"), viewTabs: $("viewTabs"),
  };

  /* ------------------------------------------------------------------ *
   * Utilitas
   * ------------------------------------------------------------------ */

  function toast(message, type = "info") {
    const styles = {
      info: "bg-slate-800 text-slate-200",
      error: "bg-rose-500/15 text-rose-300 ring-1 ring-inset ring-rose-500/30",
      success: "bg-emerald-500/15 text-emerald-300 ring-1 ring-inset ring-emerald-500/30",
    };
    ui.toast.textContent = message;
    ui.toast.className = `ml-auto rounded-lg px-3 py-1.5 text-xs font-medium ${styles[type] || styles.info}`;
    clearTimeout(toast._t);
    toast._t = setTimeout(() => ui.toast.classList.add("hidden"), 4500);
  }

  function fmtSize(bytes) {
    if (!bytes && bytes !== 0) return "";
    if (bytes < 1024) return `${bytes} B`;
    const kb = bytes / 1024;
    return kb >= 1024 ? `${(kb / 1024).toFixed(1)} MB` : `${kb.toFixed(1)} KB`;
  }

  /** Nama berkas aman untuk diunduh. */
  function safeName(base, suffix, extension) {
    const stem = (base || "gambar").replace(/\.[^.]+$/, "").replace(/[^\w\-. ]+/g, "_").slice(0, 60);
    return `${stem}${suffix}.${extension}`;
  }

  const activeFile = () => state.files[state.activeIndex] || null;

  function setProgress(ratio) {
    ui.progressBar.style.width = `${Math.round(Math.max(0, Math.min(1, ratio)) * 100)}%`;
  }

  function setBusy(busy, label = "Memproses…") {
    state.busy = busy;
    ui.spinner.classList.toggle("hidden", !busy);
    ui.spinner.classList.toggle("grid", busy);
    ui.spinnerText.textContent = label;
    if (!busy) setProgress(0);
    syncButtons();
  }

  function syncButtons() {
    const has = Boolean(activeFile());
    const busy = state.busy;
    document.querySelectorAll("button[data-op], #btnConvert, #btnUpscale, #btnEnhance, #btnWatermark, #btnBgRemove, #btnCropStart")
      .forEach((btn) => { btn.disabled = busy || !has; });
    $("btnReset").disabled = busy || !has;
    $("btnDownload").disabled = busy || !state.resultBlob;
    $("btnShare").disabled = busy || !state.resultBlob;
    $("btnUndo").disabled = busy || state.history.length === 0;
    $("btnRedo").disabled = busy || state.redoStack.length === 0;
    $("btnBatch").disabled = busy || state.files.length === 0;
    $("batchCount").textContent = `${state.files.length} gambar terpilih.`;
  }

  /* ------------------------------------------------------------------ *
   * Pratinjau & riwayat
   * ------------------------------------------------------------------ */

  function updateMeta() {
    const file = activeFile();
    if (ui.imgBefore.naturalWidth) {
      ui.origMeta.textContent = `${ui.imgBefore.naturalWidth}×${ui.imgBefore.naturalHeight} · ${fmtSize(file?.size)}`;
    }
    ui.newMeta.textContent = ui.imgAfter.naturalWidth && state.resultBlob
      ? `${ui.imgAfter.naturalWidth}×${ui.imgAfter.naturalHeight} · ${fmtSize(state.resultBlob.size)}`
      : "";
  }

  function pushHistory(blob) {
    state.history.push(blob);
    if (state.history.length > 20) state.history.shift();
    state.redoStack = [];
  }

  function renderResult(blob, { announce = null, record = true } = {}) {
    if (state.resultURL) URL.revokeObjectURL(state.resultURL);
    state.resultBlob = blob;
    state.resultURL = URL.createObjectURL(blob);
    ui.imgAfter.src = state.resultURL;
    ui.sideAfter.src = state.resultURL;
    ui.imgAfter.style.opacity = "1";
    ui.divider.classList.remove("hidden");
    ui.viewTabs.classList.remove("hidden");
    ui.viewTabs.classList.add("flex");
    if (record) pushHistory(blob);
    setComparePosition(0.5);
    if (announce) toast(`${announce} — ${fmtSize(blob.size)}`, "success");
    updateMeta();
    if (blob.type === "image/png" || blob.type === "image/webp") refreshMetrics(blob);
    syncButtons();
  }

  /** Tampilkan gambar asli tanpa menyentuh riwayat (dipakai undo/redo). */
  function showOriginal() {
    if (state.resultURL) URL.revokeObjectURL(state.resultURL);
    state.resultURL = null;
    state.resultBlob = null;
    ui.imgAfter.removeAttribute("src");
    ui.imgAfter.style.opacity = "0";
    ui.sideAfter.removeAttribute("src");
    ui.divider.classList.add("hidden");
    ui.viewTabs.classList.add("hidden");
    ui.viewTabs.classList.remove("flex");
    ui.sideView.classList.add("hidden");
    ui.metricsBox.classList.add("hidden");
    ui.compare.classList.remove("hidden");
    updateMeta();
    syncButtons();
  }

  /** Undo/redo memakai riwayat blob hasil. */
  function undo() {
    if (!state.history.length) return;
    state.redoStack.push(state.history.pop());
    if (state.history.length) {
      renderResult(state.history[state.history.length - 1], { record: false });
    } else {
      showOriginal();
    }
    toast("Undo diterapkan.", "info");
  }

  function redo() {
    const next = state.redoStack.pop();
    if (!next) return;
    state.history.push(next);
    renderResult(next, { record: false });
    toast("Redo diterapkan.", "info");
  }

  /** Reset penuh: kembali ke gambar asli dan bersihkan riwayat. */
  function resetToOriginal() {
    state.history = [];
    state.redoStack = [];
    showOriginal();
  }

  /* ------------------------------------------------------------------ *
   * Mode tampilan (split / berdampingan / hasil)
   * ------------------------------------------------------------------ */

  function setView(mode) {
    state.view = mode;
    document.querySelectorAll("[data-view]").forEach((b) => b.classList.toggle("tab-active", b.dataset.view === mode));
    const hasResult = Boolean(state.resultURL);
    ui.compare.classList.toggle("hidden", mode === "side");
    ui.sideView.classList.toggle("hidden", mode !== "side");
    ui.sideView.classList.toggle("grid", mode === "side");
    if (mode === "after" && hasResult) {
      ui.imgAfter.style.clipPath = "inset(0 0 0 0%)";
      ui.divider.classList.add("hidden");
    } else if (mode === "split" && hasResult) {
      setComparePosition(0.5);
      ui.divider.classList.remove("hidden");
    }
    if (mode !== "side" && hasResult && mode === "split") setComparePosition(0.5);
  }

  function setComparePosition(ratio) {
    const pct = Math.max(0, Math.min(1, ratio)) * 100;
    ui.imgAfter.style.clipPath = `inset(0 0 0 ${pct}%)`;
    ui.divider.style.left = `${pct}%`;
  }

  let dragging = false;
  const onMove = (clientX) => {
    const rect = ui.compare.getBoundingClientRect();
    if (rect.width) setComparePosition((clientX - rect.left) / rect.width);
  };
  ui.compare.addEventListener("pointerdown", (e) => {
    if (state.busy || !state.resultURL || state.view !== "split") return;
    dragging = true;
    ui.compare.setPointerCapture(e.pointerId);
    onMove(e.clientX);
  });
  ui.compare.addEventListener("pointermove", (e) => dragging && onMove(e.clientX));
  ui.compare.addEventListener("pointerup", () => (dragging = false));
  ui.compare.addEventListener("pointercancel", () => (dragging = false));
  document.querySelectorAll("[data-view]").forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));

  /* ------------------------------------------------------------------ *
   * Unggah & galeri multi-file
   * ------------------------------------------------------------------ */

  function loadFiles(fileList) {
    const incoming = Array.from(fileList || []);
    if (!incoming.length) return;
    const valid = incoming.filter((f) => {
      if (!f.type.startsWith("image/")) { toast(`${f.name} bukan gambar — dilewati.`, "error"); return false; }
      if (f.size > 25 * 1024 * 1024) { toast(`${f.name} melebihi 25 MB — dilewati.`, "error"); return false; }
      return true;
    });
    if (!valid.length) return;
    state.files = valid;
    state.activeIndex = 0;
    renderGallery();
    selectFile(0);
    if (valid.length > 1) toast(`${valid.length} gambar dimuat. Gunakan tab Batch untuk memproses semuanya.`, "info");
  }

  function renderGallery() {
    ui.gallery.innerHTML = "";
    if (state.files.length <= 1) { ui.gallery.classList.add("hidden"); return; }
    ui.gallery.classList.remove("hidden");
    state.files.forEach((file, index) => {
      const url = URL.createObjectURL(file);
      const button = document.createElement("button");
      button.className = `h-14 w-14 overflow-hidden rounded-lg border-2 ${index === state.activeIndex ? "border-indigo-400" : "border-slate-700"}`;
      button.title = file.name;
      button.innerHTML = `<img src="${url}" alt="${file.name}" class="h-full w-full object-cover" />`;
      button.addEventListener("click", () => { URL.revokeObjectURL(url); selectFile(index); });
      ui.gallery.appendChild(button);
    });
  }

  function selectFile(index) {
    const file = state.files[index];
    if (!file) return;
    state.activeIndex = index;
    if (state.originalURL) URL.revokeObjectURL(state.originalURL);
    state.originalURL = URL.createObjectURL(file);
    resetToOriginal();
    ui.imgBefore.src = state.originalURL;
    ui.sideBefore.src = state.originalURL;
    ui.dropPrompt.classList.add("hidden");
    ui.previewWrap.classList.remove("hidden");
    renderGallery();
    syncButtons();
  }

  ui.dropzone.addEventListener("click", (e) => {
    if (e.target.closest("#compare") || e.target.closest("#cropLayer") || e.target.closest("button")) return;
    ui.fileInput.click();
  });
  ui.fileInput.addEventListener("change", (e) => { loadFiles(e.target.files); ui.fileInput.value = ""; });
  ["dragenter", "dragover"].forEach((evt) =>
    ui.dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      ui.dropzone.classList.add("border-indigo-400/70", "bg-indigo-500/5");
    })
  );
  ["dragleave", "drop"].forEach((evt) =>
    ui.dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      ui.dropzone.classList.remove("border-indigo-400/70", "bg-indigo-500/5");
    })
  );
  ui.dropzone.addEventListener("drop", (e) => loadFiles(e.dataTransfer?.files));

  /* ------------------------------------------------------------------ *
   * Panggilan API
   * ------------------------------------------------------------------ */

  async function postImage(path, formData, label, { suffix = "-hasil", download = false } = {}) {
    if (!activeFile()) return null;
    setBusy(true, label);
    setProgress(0.15);
    try {
      const res = await fetch(path, { method: "POST", body: formData });
      setProgress(0.85);
      if (!res.ok) throw new Error(await readError(res));
      const blob = await res.blob();
      setProgress(1);
      if (download) {
        downloadBlob(blob, safeName(activeFile().name, suffix, blob.type.split("/")[1] || "png"));
        toast("Hasil diunduh.", "success");
      } else {
        renderResult(blob, { announce: label.replace("…", "") + " selesai" });
      }
      return blob;
    } catch (err) {
      toast(`Gagal: ${err.message}`, "error");
      return null;
    } finally {
      setBusy(false);
    }
  }

  async function readError(res) {
    try {
      const data = await res.json();
      return typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
    } catch {
      return `HTTP ${res.status}`;
    }
  }

  const formWithFile = (extra = {}) => {
    const fd = new FormData();
    const file = activeFile();
    fd.append("file", file, file.name);
    for (const [k, v] of Object.entries(extra)) fd.append(k, v);
    return fd;
  };

  const outputSettings = () => ({ format: $("format").value, quality: $("quality").value });

  /* ------------------------------------------------------------------ *
   * Metrik kualitas (PSNR/SSIM)
   * ------------------------------------------------------------------ */

  async function refreshMetrics(resultBlob) {
    if (!ui.imgBefore.naturalWidth) return;
    try {
      const reference = await fetch(state.originalURL).then((r) => r.blob());
      const fd = new FormData();
      fd.append("file", resultBlob, "hasil.png");
      fd.append("reference", reference, activeFile().name);
      const res = await fetch("/api/compare-quality", { method: "POST", body: fd });
      if (!res.ok) return;
      const data = await res.json();
      state.lastMetrics = data;
      ui.metricsBox.innerHTML =
        `<span>PSNR <b class="text-slate-200">${data.psnr_db} dB</b></span>` +
        `<span>SSIM <b class="text-slate-200">${data.ssim}</b></span>` +
        `<span>${data.enhanced_size[0]}×${data.enhanced_size[1]}</span>`;
      ui.metricsBox.classList.remove("hidden");
      ui.metricsBox.classList.add("flex");
    } catch { /* metrik bersifat opsional */ }
  }

  /* ------------------------------------------------------------------ *
   * Slider & kontrol nilai
   * ------------------------------------------------------------------ */

  [
    ["brightness", "valBrightness", 2], ["contrast", "valContrast", 2],
    ["saturation", "valSaturation", 2], ["sharpness", "valSharpness", 2],
    ["whiteBalance", "valWhiteBalance", 2], ["denoise", "valDenoise", 2],
    ["rotateValue", "valRotate", 0], ["width", "valWidth", 0],
    ["quality", "valQuality", 0], ["wmOpacity", "valWmOpacity", 2],
  ].forEach(([inputId, labelId, digits]) => {
    const input = $(inputId), label = $(labelId);
    if (!input || !label) return;
    const sync = () => (label.textContent = digits ? Number(input.value).toFixed(digits) : input.value);
    input.addEventListener("input", sync);
    sync();
  });

  /* ------------------------------------------------------------------ *
   * Tab panel
   * ------------------------------------------------------------------ */

  document.querySelectorAll("[data-tab]").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll("[data-tab]").forEach((t) => t.classList.toggle("tab-active", t === tab));
      document.querySelectorAll("[data-panel]").forEach((panel) =>
        panel.classList.toggle("hidden", panel.dataset.panel !== tab.dataset.tab)
      );
    });
  });

  /* ------------------------------------------------------------------ *
   * Aksi: enhance & upscale
   * ------------------------------------------------------------------ */

  $("btnUpscale").addEventListener("click", () =>
    postImage("/api/upscale", formWithFile({
      format: $("format").value,
      quality: $("quality").value,
      sharpen: $("sharpenAfter").checked ? "true" : "false",
      denoise: $("denoise").value,
      white_balance: $("whiteBalance").value,
    }), "Enhance 3×…", { suffix: "-upscaled" })
  );

  $("btnEnhance").addEventListener("click", () =>
    postImage("/api/enhance", formWithFile({
      brightness: $("brightness").value,
      contrast: $("contrast").value,
      saturation: $("saturation").value,
      sharpness: $("sharpness").value,
      white_balance: $("whiteBalance").value,
      denoise: $("denoise").value,
      auto_levels: $("autoLevels").checked ? "true" : "false",
      ...outputSettings(),
    }), "Enhance…", { suffix: "-enhanced" })
  );

  /* ------------------------------------------------------------------ *
   * Aksi: edit
   * ------------------------------------------------------------------ */

  document.querySelectorAll("button[data-op]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const op = btn.dataset.op;
      if (op === "reset-op") { resetToOriginal(); toast("Kembali ke gambar asli.", "info"); return; }
      const extra = { operation: op, ...outputSettings() };
      if (op === "rotate") extra.value = 90;
      if (op === "rotate_free") extra.value = $("rotateValue").value;
      if (op === "blur") extra.value = 2;
      if (op === "sharpen") extra.value = 1.5;
      if (op === "flip") extra.value = 1;
      if (op === "resize") extra.width = $("width").value;
      postImage("/api/edit", formWithFile(extra), `Edit ${op}…`, { suffix: `-${op}` });
    });
  });

  /* ------------------------------------------------------------------ *
   * Crop interaktif
   * ------------------------------------------------------------------ */

  function startCrop() {
    if (!activeFile()) return;
    // Crop membutuhkan gambar yang terlihat, jadi paksa kembali ke mode split
    // bila pengguna sedang berada di mode berdampingan/hasil-saja.
    if (state.view !== "split") setView("split");
    if (!ui.imgBefore.naturalWidth) { toast("Gambar belum termuat.", "error"); return; }
    // Posisikan overlay tepat menutupi gambar yang ditampilkan, sehingga
    // koordinat persentase kotak crop sama dengan area gambar sebenarnya.
    ui.cropLayer.classList.remove("hidden");
    const img = ui.imgBefore.getBoundingClientRect();
    const host = ui.dropzone.getBoundingClientRect();
    if (img.width < 4 || img.height < 4) {
      ui.cropLayer.classList.add("hidden");
      toast("Gambar belum termuat.", "error");
      return;
    }
    state.cropActive = true;
    ui.cropLayer.style.left = `${img.left - host.left}px`;
    ui.cropLayer.style.top = `${img.top - host.top}px`;
    ui.cropLayer.style.width = `${img.width}px`;
    ui.cropLayer.style.height = `${img.height}px`;
    ui.cropBox.style.left = "10%";
    ui.cropBox.style.top = "10%";
    ui.cropBox.style.width = "60%";
    ui.cropBox.style.height = "60%";
    toast("Tarik kotak untuk memilih area, lalu klik Terapkan Crop.", "info");
  }

  function endCrop() {
    state.cropActive = false;
    ui.cropLayer.classList.add("hidden");
  }

  $("btnCropStart").addEventListener("click", startCrop);
  $("cropCancel").addEventListener("click", endCrop);

  document.querySelectorAll("[data-ratio]").forEach((btn) =>
    btn.addEventListener("click", () => {
      if (!state.cropActive) startCrop();
      const ratio = Number(btn.dataset.ratio);
      const parent = ui.cropBox.parentElement.getBoundingClientRect();
      if (!parent.width || !parent.height) return;
      // Ukuran kotak mengikuti rasio, dibatasi 80% area gambar.
      const maxW = parent.width * 0.8;
      const maxH = parent.height * 0.8;
      let width = maxW;
      let height = width / ratio;
      if (height > maxH) { height = maxH; width = height * ratio; }
      ui.cropBox.style.left = `${((parent.width - width) / 2 / parent.width) * 100}%`;
      ui.cropBox.style.top = `${((parent.height - height) / 2 / parent.height) * 100}%`;
      ui.cropBox.style.width = `${(width / parent.width) * 100}%`;
      ui.cropBox.style.height = `${(height / parent.height) * 100}%`;
    })
  );

  // Geser & ubah ukuran kotak crop.
  (() => {
    let mode = null, startX = 0, startY = 0, rect = null;
    const handle = document.createElement("div");
    handle.className = "absolute -bottom-1 -right-1 h-4 w-4 cursor-se-resize rounded-sm bg-indigo-400";
    ui.cropBox.appendChild(handle);

    const down = (m) => (e) => {
      e.preventDefault();
      e.stopPropagation();
      mode = m;
      startX = e.clientX;
      startY = e.clientY;
      const parent = ui.cropBox.parentElement.getBoundingClientRect();
      const box = ui.cropBox.getBoundingClientRect();
      rect = { left: box.left - parent.left, top: box.top - parent.top, width: box.width, height: box.height, pw: parent.width, ph: parent.height };
      ui.cropBox.setPointerCapture?.(e.pointerId);
    };
    ui.cropBox.addEventListener("pointerdown", down("move"));
    handle.addEventListener("pointerdown", down("size"));

    document.addEventListener("pointermove", (e) => {
      if (!mode || !rect) return;
      const dx = e.clientX - startX, dy = e.clientY - startY;
      const clamp = (v, min, max) => Math.max(min, Math.min(max, v));
      if (mode === "move") {
        ui.cropBox.style.left = `${(clamp(rect.left + dx, 0, rect.pw - rect.width) / rect.pw) * 100}%`;
        ui.cropBox.style.top = `${(clamp(rect.top + dy, 0, rect.ph - rect.height) / rect.ph) * 100}%`;
      } else {
        ui.cropBox.style.width = `${(clamp(rect.width + dx, 24, rect.pw - rect.left) / rect.pw) * 100}%`;
        ui.cropBox.style.height = `${(clamp(rect.height + dy, 24, rect.ph - rect.top) / rect.ph) * 100}%`;
      }
    });
    document.addEventListener("pointerup", () => { mode = null; rect = null; });
  })();

  $("cropApply").addEventListener("click", async () => {
    if (!activeFile() || !ui.imgBefore.naturalWidth) return;
    const box = ui.cropBox.getBoundingClientRect();
    const layer = ui.cropLayer.getBoundingClientRect(); // overlay == area gambar
    const scaleX = ui.imgBefore.naturalWidth / layer.width;
    const scaleY = ui.imgBefore.naturalHeight / layer.height;
    // Batasi kotak ke dalam gambar lalu konversi ke koordinat piksel asli.
    const left = Math.max(0, Math.round((Math.max(box.left, layer.left) - layer.left) * scaleX));
    const top = Math.max(0, Math.round((Math.max(box.top, layer.top) - layer.top) * scaleY));
    const right = Math.min(ui.imgBefore.naturalWidth, Math.round((Math.min(box.right, layer.right) - layer.left) * scaleX));
    const bottom = Math.min(ui.imgBefore.naturalHeight, Math.round((Math.min(box.bottom, layer.bottom) - layer.top) * scaleY));
    if (right - left < 2 || bottom - top < 2) { toast("Area crop terlalu kecil.", "error"); return; }
    endCrop();
    await postImage("/api/edit", formWithFile({
      operation: "crop", left, top, right, bottom, ...outputSettings(),
    }), "Crop…", { suffix: "-crop" });
  });

  /* ------------------------------------------------------------------ *
   * Alat: watermark, hapus latar, konversi
   * ------------------------------------------------------------------ */

  $("btnWatermark").addEventListener("click", () => {
    const text = $("wmText").value.trim();
    if (!text) { toast("Isi teks watermark lebih dulu.", "error"); return; }
    postImage("/api/watermark", formWithFile({
      text, position: $("wmPosition").value, opacity: $("wmOpacity").value, scale: "0.05", ...outputSettings(),
    }), "Watermark…", { suffix: "-watermark" });
  });

  $("btnBgRemove").addEventListener("click", () => {
    const mode = $("bgMode").value;
    const colors = { white: "255,255,255", black: "0,0,0", green: "0,177,64" };
    const fd = formWithFile({
      threshold: "0.5", feather: "1", background: colors[mode] || "", format: $("format").value, quality: $("quality").value,
    });
    postImage("/api/remove-background", fd, "Hapus latar…", { suffix: "-no-bg" });
  });

  $("btnConvert").addEventListener("click", async () => {
    if (!activeFile()) return;
    setBusy(true, "Konversi…");
    try {
      const res = await fetch("/api/convert", {
        method: "POST",
        body: formWithFile({ format: $("format").value, quality: $("quality").value }),
      });
      if (!res.ok) throw new Error(await readError(res));
      const blob = await res.blob();
      downloadBlob(blob, safeName(activeFile().name, "-konversi", $("format").value.toLowerCase().replace("jpeg", "jpg")));
      toast("Konversi berhasil diunduh.", "success");
    } catch (err) {
      toast(`Gagal: ${err.message}`, "error");
    } finally {
      setBusy(false);
    }
  });

  /* ------------------------------------------------------------------ *
   * Batch + progres SSE
   * ------------------------------------------------------------------ */

  $("btnBatch").addEventListener("click", async () => {
    if (!state.files.length) return;
    const fd = new FormData();
    state.files.forEach((f) => fd.append("files", f, f.name));
    fd.append("operation", $("batchOp").value);
    fd.append("format", $("format").value);
    fd.append("quality", $("quality").value);

    setBusy(true, "Membuat pekerjaan batch…");
    $("batchMsg").textContent = "Mengirim gambar…";
    $("batchBar").style.width = "0%";
    try {
      const res = await fetch("/api/batch", { method: "POST", body: fd });
      if (!res.ok) throw new Error(await readError(res));
      const data = await res.json();
      state.batchJobId = data.job.id;
      $("batchMsg").textContent = `Pekerjaan ${data.job.id} berjalan…`;
      watchJob(data.job.id);
    } catch (err) {
      toast(`Batch gagal: ${err.message}`, "error");
      $("batchMsg").textContent = `Gagal: ${err.message}`;
      setBusy(false);
    }
  });

  /** Pantau progres pekerjaan lewat SSE, dengan fallback polling. */
  function watchJob(jobId) {
    let finished = false;
    const finish = (status, payload) => {
      if (finished) return;
      finished = true;
      setBusy(false);
      if (status === "done") {
        $("batchMsg").textContent = `${payload.message} — siap diunduh.`;
        $("batchBar").style.width = "100%";
        downloadJob(jobId);
        toast("Batch selesai. Mengunduh ZIP…", "success");
      } else {
        $("batchMsg").textContent = `Gagal: ${payload.error || "tidak diketahui"}`;
        toast(`Batch gagal: ${payload.error || ""}`, "error");
      }
    };

    try {
      const source = new EventSource(`/api/jobs/${jobId}/events`);
      source.addEventListener("progress", (event) => {
        const job = JSON.parse(event.data);
        $("batchBar").style.width = `${job.progress * 100}%`;
        $("batchMsg").textContent = `${job.completed}/${job.total} — ${job.message || job.status}`;
      });
      source.addEventListener("done", (event) => { source.close(); finish("done", JSON.parse(event.data)); });
      source.addEventListener("error", () => {
        source.close();
        if (!finished) pollJob(jobId, finish);
      });
    } catch {
      pollJob(jobId, finish);
    }
  }

  async function pollJob(jobId, finish) {
    const deadline = Date.now() + 240000;
    while (Date.now() < deadline) {
      try {
        const job = await fetch(`/api/jobs/${jobId}`).then((r) => r.json());
        $("batchBar").style.width = `${job.progress * 100}%`;
        $("batchMsg").textContent = `${job.completed}/${job.total} — ${job.message || job.status}`;
        if (job.status === "done" || job.status === "error") { finish(job.status, job); return; }
      } catch { /* coba lagi */ }
      await new Promise((r) => setTimeout(r, 800));
    }
    finish("error", { error: "waktu tunggu habis" });
  }

  function downloadJob(jobId) {
    const a = document.createElement("a");
    a.href = `/api/jobs/${jobId}/result`;
    a.download = `rupaloka-batch-${jobId}.zip`;
    a.click();
  }

  /* ------------------------------------------------------------------ *
   * Preset pipeline
   * ------------------------------------------------------------------ */

  async function loadPresets() {
    try {
      const data = await fetch("/api/presets").then((r) => r.json());
      $("presetList").innerHTML = "";
      if (!data.presets.length) {
        $("presetList").innerHTML = '<li class="text-slate-600">Belum ada preset.</li>';
        return;
      }
      data.presets.forEach((preset) => {
        const li = document.createElement("li");
        li.className = "flex items-center justify-between gap-2 rounded border border-slate-800 px-2 py-1";
        li.innerHTML = `<span class="truncate">${preset.name} <span class="text-slate-600">(${preset.steps.length} langkah)</span></span>`;
        const actions = document.createElement("span");
        actions.className = "flex shrink-0 items-center gap-1";

        const apply = document.createElement("button");
        apply.textContent = "▶";
        apply.title = "Terapkan preset ke gambar aktif";
        apply.className = "text-emerald-400 hover:text-emerald-300";
        apply.addEventListener("click", () => applyPreset(preset));

        const del = document.createElement("button");
        del.textContent = "✕";
        del.title = "Hapus preset";
        del.className = "text-rose-400 hover:text-rose-300";
        del.addEventListener("click", async () => {
          await fetch(`/api/presets/${preset.id}`, { method: "DELETE" });
          loadPresets();
        });

        actions.append(apply, del);
        li.appendChild(actions);
        $("presetList").appendChild(li);
      });
    } catch { /* daftar preset opsional */ }
  }

  /** Jalankan rantai langkah preset pada gambar aktif lewat /api/pipeline. */
  function applyPreset(preset) {
    if (!activeFile()) { toast("Pilih gambar lebih dulu.", "error"); return; }
    postImage("/api/pipeline", formWithFile({
      steps: JSON.stringify(preset.steps), ...outputSettings(),
    }), `Preset ${preset.name}…`, { suffix: "-preset" });
  }

  $("btnSavePreset").addEventListener("click", async () => {
    const name = $("presetName").value.trim() || "Preset saya";
    const steps = currentSteps();
    if (!steps.length) { toast("Tidak ada langkah untuk disimpan.", "error"); return; }
    const res = await fetch("/api/presets", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, steps }),
    });
    if (res.ok) { toast("Preset disimpan.", "success"); $("presetName").value = ""; loadPresets(); }
    else toast("Gagal menyimpan preset.", "error");
  });

  /** Susun langkah pipeline dari nilai panel saat ini. */
  function currentSteps() {
    const steps = [];
    const b = Number($("brightness").value), c = Number($("contrast").value);
    const s = Number($("saturation").value), sh = Number($("sharpness").value);
    if (b !== 1 || c !== 1 || s !== 1 || sh !== 1) steps.push({ op: "enhance", brightness: b, contrast: c, saturation: s, sharpness: sh });
    if ($("autoLevels").checked) steps.push({ op: "auto_levels" });
    const wb = Number($("whiteBalance").value);
    if (wb > 0) steps.push({ op: "white_balance", value: wb });
    const dn = Number($("denoise").value);
    if (dn > 0) steps.push({ op: "denoise", value: dn });
    return steps;
  }

  /* ------------------------------------------------------------------ *
   * Unduh, bagikan, reset
   * ------------------------------------------------------------------ */

  function downloadBlob(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1500);
  }

  $("btnDownload").addEventListener("click", () => {
    if (!state.resultBlob) return;
    const ext = { "image/jpeg": "jpg", "image/webp": "webp", "image/png": "png" }[state.resultBlob.type] || "png";
    downloadBlob(state.resultBlob, safeName(activeFile()?.name, "-rupaloka", ext));
  });

  $("btnShare").addEventListener("click", async () => {
    if (!state.resultBlob) return;
    setBusy(true, "Membuat tautan…");
    try {
      const fd = new FormData();
      fd.append("file", state.resultBlob, "hasil.png");
      fd.append("ttl_minutes", "1440");
      const res = await fetch("/api/store", { method: "POST", body: fd });
      if (!res.ok) throw new Error(await readError(res));
      const data = await res.json();
      const url = `${location.origin}${data.url}`;
      try {
        await navigator.clipboard.writeText(url);
        toast("Tautan disalin ke papan klip.", "success");
      } catch {
        prompt("Salin tautan berbagi:", url);
      }
      window.open(data.url, "_blank", "noopener");
    } catch (err) {
      toast(`Gagal membagikan: ${err.message}`, "error");
    } finally {
      setBusy(false);
    }
  });

  $("btnReset").addEventListener("click", () => {
    resetToOriginal();
    ["brightness", "contrast", "saturation", "sharpness"].forEach((id) => { $(id).value = 1; $(id).dispatchEvent(new Event("input")); });
    ["whiteBalance", "denoise"].forEach((id) => { $(id).value = 0; $(id).dispatchEvent(new Event("input")); });
    $("autoLevels").checked = false;
    $("sharpenAfter").checked = false;
    toast("Direset ke gambar asli.", "info");
  });

  $("btnUndo").addEventListener("click", undo);
  $("btnRedo").addEventListener("click", redo);

  /* ------------------------------------------------------------------ *
   * Tema & bantuan
   * ------------------------------------------------------------------ */

  /**
   * Tema 3 mode: "system" (default, mengikuti prefers-color-scheme),
   * "light", dan "dark". Mode tersimpan di localStorage.
   */
  const themePrefs = window.matchMedia("(prefers-color-scheme: light)");
  const THEME_ICONS = { system: "🖥️", light: "☀️", dark: "🌙" };

  function resolvedTheme(mode) {
    if (mode === "system") return themePrefs.matches ? "light" : "dark";
    return mode;
  }

  function applyTheme(mode) {
    const safeMode = mode in THEME_ICONS ? mode : "system";
    document.documentElement.dataset.theme = resolvedTheme(safeMode);
    document.documentElement.dataset.themeMode = safeMode;
    localStorage.setItem("rupaloka-theme", safeMode);
    $("themeIcon").textContent = THEME_ICONS[safeMode];
    $("btnTheme").title = `Mode tema: ${safeMode} (T)`;
    $("themeToggle").dataset.current = safeMode;
    document.querySelectorAll("[data-theme-opt]").forEach((option) => {
      option.setAttribute("aria-checked", String(option.dataset.themeOpt === safeMode));
    });
  }

  function setThemeMenu(open) {
    $("themeMenu").classList.toggle("hidden", !open);
    $("btnTheme").setAttribute("aria-expanded", String(open));
  }

  $("btnTheme").addEventListener("click", (event) => {
    event.stopPropagation();
    setThemeMenu($("themeMenu").classList.contains("hidden"));
  });

  document.querySelectorAll("[data-theme-opt]").forEach((option) =>
    option.addEventListener("click", () => {
      applyTheme(option.dataset.themeOpt);
      setThemeMenu(false);
      toast(`Mode tema: ${option.dataset.themeOpt}.`, "info");
    })
  );

  document.addEventListener("click", (event) => {
    if (!$("themeToggle").contains(event.target)) setThemeMenu(false);
  });

  // Selalu ikuti perubahan tema sistem saat mode "system" aktif.
  themePrefs.addEventListener("change", () => {
    if ((localStorage.getItem("rupaloka-theme") || "system") === "system") {
      applyTheme("system");
    }
  });

  const helpModal = $("helpModal");
  const toggleHelp = (show) => {
    helpModal.classList.toggle("hidden", !show);
    helpModal.classList.toggle("grid", show);
  };
  $("btnHelp").addEventListener("click", () => toggleHelp(true));
  $("helpClose").addEventListener("click", () => toggleHelp(false));
  helpModal.addEventListener("click", (e) => { if (e.target === helpModal) toggleHelp(false); });

  /* ------------------------------------------------------------------ *
   * Pintasan keyboard
   * ------------------------------------------------------------------ */

  document.addEventListener("keydown", (e) => {
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName);
    if (e.key === "Escape") {
      if (state.cropActive) { endCrop(); return; }
      toggleHelp(false);
      return;
    }
    if (typing) return;
    const ctrl = e.ctrlKey || e.metaKey;
    if (ctrl && e.key.toLowerCase() === "z") { e.preventDefault(); undo(); return; }
    if (ctrl && e.key.toLowerCase() === "y") { e.preventDefault(); redo(); return; }
    if (ctrl && e.key.toLowerCase() === "s") { e.preventDefault(); $("btnDownload").click(); return; }
    if (e.key === "?") { toggleHelp(true); return; }
    if (e.key.toLowerCase() === "t") {
      const order = ["system", "light", "dark"];
      const currentMode = document.documentElement.dataset.themeMode || "system";
      applyTheme(order[(order.indexOf(currentMode) + 1) % order.length]);
      return;
    }
    if (e.key.toLowerCase() === "u") { $("btnUpscale").click(); return; }
    if (e.key.toLowerCase() === "e") { $("btnEnhance").click(); return; }
  });

  /* ------------------------------------------------------------------ *
   * Status layanan & statistik
   * ------------------------------------------------------------------ */

  fetch("/api/health")
    .then((r) => r.json())
    .then(async (data) => {
      const ok = data.model_ready;
      $("statusDot").className = `h-2 w-2 rounded-full ${ok ? "bg-emerald-400" : "bg-amber-400 animate-pulse"}`;
      $("statusText").textContent = ok ? `Siap · model ${data.scale}× aktif` : "Model belum tersedia";
      if (!data.background_model_ready) $("bgNote").textContent = "Model hapus latar belum diunduh (opsional).";
      if (data.auth_enabled) $("statLine").textContent = "Mode token aktif pada API.";
      try {
        const metrics = await fetch("/api/metrics").then((r) => r.json());
        const requests = metrics.counters?.["http.requests"] || 0;
        $("statLine").textContent += ` · ${requests} permintaan dilayani`;
      } catch { /* opsional */ }
    })
    .catch(() => {
      $("statusDot").className = "h-2 w-2 rounded-full bg-rose-500";
      $("statusText").textContent = "Backend offline";
    });


  /* ================================================================== *
   * Halaman Generate gambar (pelatihan + inferensi)
   * ================================================================== */

  const genState = {
    files: [],          // File contoh untuk pelatihan
    models: [],         // Daftar model tersimpan
    selectedId: null,   // Model terpilih
    previewBlob: null,   // Hasil generate terakhir
    previewURL: null,
    busy: false,
  };

  function genToast(message, type = "info") {
    const styles = {
      info: "bg-slate-800 text-slate-200",
      error: "bg-rose-500/15 text-rose-300 ring-1 ring-inset ring-rose-500/30",
      success: "bg-emerald-500/15 text-emerald-300 ring-1 ring-inset ring-emerald-500/30",
    };
    const el = $("genToast");
    el.textContent = message;
    el.className = `ml-auto rounded-lg px-3 py-1.5 text-xs font-medium ${styles[type] || styles.info}`;
    clearTimeout(genToast._t);
    genToast._t = setTimeout(() => el.classList.add("hidden"), 4500);
  }

  function genSetBusy(busy, label = "Memproses…") {
    genState.busy = busy;
    $("genSpinner").classList.toggle("hidden", !busy);
    $("genSpinner").classList.toggle("grid", busy);
    $("genSpinnerText").textContent = label;
    genSyncButtons();
  }

  function genSyncButtons() {
    const hasModel = Boolean(genState.selectedId);
    const busy = genState.busy;
    $("genBtnRun").disabled = busy || !hasModel;
    $("genBtnBatch").disabled = busy || !hasModel;
    $("genBtnDownload").disabled = busy || !genState.previewBlob;
    $("genBtnUseInEditor").disabled = busy || !genState.previewBlob;
    $("trainRunBtn").disabled = busy || genState.files.length === 0;
    $("modelDeleteBtn").disabled = busy || !hasModel;
  }

  /* ---------------- Navigasi menu ---------------- */

  function showMenu(menu) {
    document.querySelectorAll("[data-menu]").forEach((btn) =>
      btn.classList.toggle("nav-active", btn.dataset.menu === menu)
    );
    $("panel-edit").classList.toggle("hidden", menu !== "edit");
    $("panel-edit").classList.toggle("grid", menu === "edit");
    $("panel-generate").classList.toggle("hidden", menu !== "generate");
    $("panel-generate").classList.toggle("grid", menu === "generate");
    if (menu === "generate") {
      genLoadModels();
    }
  }

  document.querySelectorAll("[data-menu]").forEach((btn) =>
    btn.addEventListener("click", () => showMenu(btn.dataset.menu))
  );

  /* ---------------- Pelatihan dari contoh ---------------- */

  $("trainPickBtn").addEventListener("click", () => $("trainFiles").click());

  $("trainFiles").addEventListener("change", (event) => {
    const files = Array.from(event.target.files || []).filter((f) => f.type.startsWith("image/"));
    genState.files = files.slice(0, 40);
    $("trainThumbs").innerHTML = "";
    genState.files.forEach((file) => {
      const url = URL.createObjectURL(file);
      const img = document.createElement("img");
      img.src = url;
      img.alt = file.name;
      img.title = file.name;
      img.className = "h-9 w-9 rounded border border-slate-700 object-cover";
      img.addEventListener("load", () => URL.revokeObjectURL(url));
      $("trainThumbs").appendChild(img);
    });
    const skipped = (event.target.files || []).length - genState.files.length;
    $("trainStatus").textContent = genState.files.length
      ? `${genState.files.length} contoh siap dilatih${skipped > 0 ? ` (${skipped} dilewati, maks 40)` : ""}.`
      : "Belum ada contoh dipilih.";
    event.target.value = "";
    genSyncButtons();
  });

  $("trainRunBtn").addEventListener("click", async () => {
    if (!genState.files.length) return;
    const fd = new FormData();
    genState.files.forEach((file) => fd.append("files", file, file.name));
    fd.append("name", $("trainName").value.trim() || "Model saya");
    fd.append("colors", $("trainColors").value);
    fd.append("cell", $("trainCell").value);
    genSetBusy(true, "Melatih model dari contoh…");
    $("trainStatus").textContent = "Melatih…";
    try {
      const res = await fetch("/api/generate/train-upload", { method: "POST", body: fd });
      if (!res.ok) throw new Error(await readError(res));
      const data = await res.json();
      genState.selectedId = data.model.id;
      $("trainStatus").textContent = data.message;
      genToast(data.message, "success");
      await genLoadModels();
      await genSelectModel(data.model.id);
    } catch (err) {
      $("trainStatus").textContent = `Gagal melatih: ${err.message}`;
      genToast(`Gagal melatih: ${err.message}`, "error");
    } finally {
      genSetBusy(false);
    }
  });

  /* ---------------- Daftar & pemilihan model ---------------- */

  async function genLoadModels() {
    try {
      const data = await fetch("/api/generate/models").then((r) => r.json());
      genState.models = data.models || [];
      if (genState.selectedId && !genState.models.some((m) => m.id === genState.selectedId)) {
        genState.selectedId = null;
      }
      genRenderModels();
    } catch { /* daftar model opsional */ }
  }

  function genRenderModels() {
    const list = $("modelList");
    const filter = ($("modelSearch").value || "").toLowerCase().trim();
    const models = genState.models.filter((m) => !filter || m.name.toLowerCase().includes(filter));
    list.innerHTML = "";
    if (!models.length) {
      list.innerHTML = '<p class="text-slate-600">Belum ada model. Unggah contoh lalu latih.</p>';
      $("modelList").dataset.selected = genState.selectedId || "none";
      genSyncButtons();
      return;
    }
    models.forEach((model) => {
      const summary = model.summary || {};
      const button = document.createElement("button");
      const selected = model.id === genState.selectedId;
      button.className = `flex w-full items-center justify-between gap-2 rounded-lg border px-2.5 py-2 text-left transition ${
        selected
          ? "border-indigo-400 bg-indigo-500/15 text-white"
          : "border-slate-800 bg-slate-900/40 text-slate-300 hover:border-slate-600"
      }`;
      const info = summary.samples ? `${summary.samples} contoh · ${summary.grid_w}×${summary.grid_h} sel` : "model";
      button.innerHTML = `<span class="truncate">${escapeHtml(model.name)}</span><span class="shrink-0 text-[10px] text-slate-500">${info}</span>`;
      button.addEventListener("click", () => genSelectModel(model.id));
      list.appendChild(button);
    });
    $("modelList").dataset.selected = genState.selectedId || "none";
    genSyncButtons();
  }

  function escapeHtml(text) {
    return String(text).replace(/[&<>"']/g, (ch) => (
      { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]
    ));
  }

  async function genSelectModel(modelId) {
    genState.selectedId = modelId;
    genRenderModels();
    $("genModelBadge").textContent = "Memuat detail…";
    try {
      const data = await fetch(`/api/generate/colors?model_id=${encodeURIComponent(modelId)}`).then((r) => r.json());
      $("genModelBadge").textContent =
        `${data.name} · ${data.colors.length} warna · ${data.grid[0]}×${data.grid[1]} sel · kontras ${data.perplexity}`;
      const box = $("palettePreview");
      box.innerHTML = "";
      data.colors.slice(0, 24).forEach((hex) => {
        const chip = document.createElement("button");
        chip.className = "h-5 w-5 rounded border border-slate-700";
        chip.style.backgroundColor = hex;
        chip.title = `${hex} — klik untuk menambah ke prompt`;
        chip.addEventListener("click", () => {
          const input = $("genPrompt");
          input.value = (input.value.trim() ? input.value.trim() + " " : "") + hex;
        });
        box.appendChild(chip);
      });
    } catch {
      $("genModelBadge").textContent = "Model terpilih";
    }
    genSyncButtons();
  }

  $("modelSearch").addEventListener("input", genRenderModels);

  $("modelDeleteBtn").addEventListener("click", async () => {
    if (!genState.selectedId) return;
    const id = genState.selectedId;
    const res = await fetch(`/api/generate/models/${encodeURIComponent(id)}`, { method: "DELETE" });
    if (res.ok) {
      genState.selectedId = null;
      $("genModelBadge").textContent = "Belum ada model terpilih";
      $("palettePreview").innerHTML = "";
      genToast("Model dihapus.", "info");
      await genLoadModels();
    } else {
      genToast("Gagal menghapus model.", "error");
    }
  });

  /* ---------------- Generasi ---------------- */

  function genForm() {
    const fd = new FormData();
    fd.append("model_id", genState.selectedId);
    fd.append("prompt", $("genPrompt").value);
    fd.append("creativity", $("genCreativity").value);
    fd.append("texture", $("genTexture").value);
    fd.append("smooth", $("genSmooth").checked ? "true" : "false");
    fd.append("width", $("genWidth").value);
    fd.append("height", $("genHeight").value);
    const seed = $("genSeed").value.trim();
    if (seed !== "") fd.append("seed", seed);
    return fd;
  }

  $("genBtnRun").addEventListener("click", async () => {
    if (!genState.selectedId) return;
    genSetBusy(true, "Membangkitkan gambar…");
    try {
      const res = await fetch("/api/generate/preview", { method: "POST", body: genForm() });
      if (!res.ok) throw new Error(await readError(res));
      const blob = await res.blob();
      const seed = res.headers.get("X-Generate-Seed") || "";
      if (genState.previewURL) URL.revokeObjectURL(genState.previewURL);
      genState.previewBlob = blob;
      genState.previewURL = URL.createObjectURL(blob);
      const img = $("genImage");
      img.src = genState.previewURL;
      img.onload = () => {
        $("genMeta").textContent = `${img.naturalWidth}×${img.naturalHeight} · ${fmtSize(blob.size)}${seed ? ` · seed ${seed}` : ""}`;
      };
      $("genEmpty").classList.add("hidden");
      $("genPreviewWrap").classList.remove("hidden");
      genToast("Gambar berhasil dibangkitkan.", "success");
    } catch (err) {
      genToast(`Gagal generate: ${err.message}`, "error");
    } finally {
      genSetBusy(false);
      genSyncButtons();
    }
  });

  $("genBtnBatch").addEventListener("click", async () => {
    if (!genState.selectedId) return;
    const fd = genForm();
    fd.append("count", "4");
    genSetBusy(true, "Membangkitkan 4 gambar…");
    try {
      const res = await fetch("/api/generate/batch", { method: "POST", body: fd });
      if (!res.ok) throw new Error(await readError(res));
      const blob = await res.blob();
      downloadBlob(blob, `rupaloka-generated-${genState.selectedId}.zip`);
      genToast("4 gambar diunduh sebagai ZIP.", "success");
    } catch (err) {
      genToast(`Gagal generate batch: ${err.message}`, "error");
    } finally {
      genSetBusy(false);
    }
  });

  $("genBtnDownload").addEventListener("click", () => {
    if (!genState.previewBlob) return;
    const ext = { "image/jpeg": "jpg", "image/webp": "webp", "image/png": "png" }[genState.previewBlob.type] || "png";
    downloadBlob(genState.previewBlob, `generated-${genState.selectedId || "model"}.${ext}`);
  });

  /** Kirim gambar hasil generate ke halaman Editor untuk diedit lebih lanjut. */
  $("genBtnUseInEditor").addEventListener("click", () => {
    if (!genState.previewBlob) return;
    const file = new File([genState.previewBlob], "generated.png", { type: genState.previewBlob.type || "image/png" });
    showMenu("edit");
    loadFiles([file]);
    toast("Hasil generate dibuka di Editor.", "success");
  });

  /* ---------------- Slider & inisialisasi ---------------- */

  [
    ["trainColors", "valColors", 0], ["trainCell", "valCell", 0],
    ["genCreativity", "valCreativity", 2], ["genTexture", "valTexture", 2],
    ["genWidth", "valGenW", 0], ["genHeight", "valGenH", 0],
  ].forEach(([inputId, labelId, digits]) => {
    const input = $(inputId), label = $(labelId);
    if (!input || !label) return;
    const sync = () => (label.textContent = digits ? Number(input.value).toFixed(digits) : input.value);
    input.addEventListener("input", sync);
    sync();
  });

  genLoadModels();
  genSyncButtons();

  ui.imgBefore.addEventListener("load", updateMeta);
  ui.imgAfter.addEventListener("load", updateMeta);

  applyTheme(localStorage.getItem("rupaloka-theme") || "system");
  loadPresets();
  syncButtons();

  // Daftarkan service worker untuk dukungan PWA (offline shell).
  if ("serviceWorker" in navigator) {
    window.addEventListener("load", () => navigator.serviceWorker.register("/static/sw.js").catch(() => {}));
  }
})();
