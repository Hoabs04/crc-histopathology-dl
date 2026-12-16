/**
 * Điều khiển giao diện Web Demo Phân loại mô bệnh học đại trực tràng (9 lớp H&E + Grad-CAM).
 */

document.addEventListener("DOMContentLoaded", () => {
  const fileInput = document.getElementById("image-input");
  const dropzone = document.getElementById("dropzone");
  const selectedMeta = document.getElementById("selected-file-meta");
  const macenkoToggle = document.getElementById("macenko-toggle");
  const predictBtn = document.getElementById("predict-btn");
  const errorBox = document.getElementById("error-box");
  const modelStatus = document.getElementById("model-status");
  const disclaimerText = document.getElementById("disclaimer-text");

  const origPreview = document.getElementById("orig-preview");
  const origPlaceholder = document.getElementById("orig-placeholder");
  const gradcamPreview = document.getElementById("gradcam-preview");
  const gradcamPlaceholder = document.getElementById("gradcam-placeholder");
  const leftCaptionTitle = document.getElementById("left-caption-title");
  const togglePrepBtn = document.getElementById("toggle-preprocessed-btn");
  const macenkoBadge = document.getElementById("macenko-badge");

  const latencyTag = document.getElementById("latency-tag");
  const lowConfBox = document.getElementById("low-confidence-box");
  const summaryBox = document.getElementById("prediction-summary");
  const probBars = document.getElementById("probability-bars");

  let selectedFile = null;
  let lastImages = { original: null, preprocessed: null, showingPreprocessed: false };

  async function checkHealth() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) return;
      const data = await res.json();
      const ckptLabel = data.checkpoint_loaded ? "Checkpoint đã nạp" : "Chế độ Demo (chưa nạp .pth)";
      modelStatus.textContent = `Mô hình: ${data.model_name} (${ckptLabel})`;
      if (data.disclaimer) {
        disclaimerText.textContent = data.disclaimer;
      }
    } catch {
      modelStatus.textContent = "Không kết nối được API";
    }
  }

  function showError(message) {
    errorBox.textContent = message;
    errorBox.hidden = false;
  }

  function clearError() {
    errorBox.textContent = "";
    errorBox.hidden = true;
  }

  function handleFileSelected(file) {
    clearError();
    if (!file) return;
    selectedFile = file;
    const sizeKb = (file.size / 1024).toFixed(1);
    selectedMeta.textContent = `Đã chọn: ${file.name} (${sizeKb} KB)`;
    predictBtn.disabled = false;
  }

  fileInput.addEventListener("change", (event) => {
    const file = event.target.files && event.target.files[0];
    handleFileSelected(file);
  });

  ["dragenter", "dragover"].forEach((evtName) => {
    dropzone.addEventListener(evtName, (event) => {
      event.preventDefault();
      dropzone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((evtName) => {
    dropzone.addEventListener(evtName, (event) => {
      event.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });

  dropzone.addEventListener("drop", (event) => {
    const file = event.dataTransfer && event.dataTransfer.files[0];
    if (file) {
      handleFileSelected(file);
    }
  });

  togglePrepBtn.addEventListener("click", () => {
    if (!lastImages.original || !lastImages.preprocessed) return;
    lastImages.showingPreprocessed = !lastImages.showingPreprocessed;
    if (lastImages.showingPreprocessed) {
      origPreview.src = lastImages.preprocessed;
      leftCaptionTitle.textContent = "Ảnh sau chuẩn hóa Macenko (224×224)";
      togglePrepBtn.textContent = "Xem ảnh gốc";
    } else {
      origPreview.src = lastImages.original;
      leftCaptionTitle.textContent = "Ảnh tiêu bản gốc (224×224)";
      togglePrepBtn.textContent = "Xem ảnh Macenko";
    }
  });

  function renderResults(data) {
    lastImages = {
      original: data.original_image_base64,
      preprocessed: data.images ? data.images.preprocessed_base64 : null,
      showingPreprocessed: false,
    };

    origPreview.src = data.original_image_base64;
    origPreview.hidden = false;
    origPlaceholder.hidden = true;
    leftCaptionTitle.textContent = "Ảnh tiêu bản gốc (224×224)";

    if (data.macenko_enabled) {
      macenkoBadge.hidden = false;
      macenkoBadge.textContent = data.macenko_applied
        ? "Macenko: Đã chuẩn hóa"
        : "Macenko: Giữ nguyên (vùng nền sáng)";
      togglePrepBtn.hidden = !data.macenko_applied;
      togglePrepBtn.textContent = "Xem ảnh Macenko";
    } else {
      macenkoBadge.hidden = true;
      togglePrepBtn.hidden = true;
    }

    gradcamPreview.src = data.gradcam_image_base64;
    gradcamPreview.hidden = false;
    gradcamPlaceholder.hidden = true;

    latencyTag.textContent = `${data.inference_time_ms.toFixed(1)} ms`;
    lowConfBox.hidden = !data.low_confidence_warning;

    const lbl = data.predicted_label;
    const isTum = lbl.code === "TUM";
    summaryBox.replaceChildren();

    const headerDiv = document.createElement("div");
    headerDiv.className = "pred-header";

    const badgeSpan = document.createElement("span");
    badgeSpan.className = `pred-badge${isTum ? " is-tum" : ""}`;
    badgeSpan.textContent = lbl.code;

    const confSpan = document.createElement("span");
    confSpan.className = "pred-confidence";
    confSpan.textContent = `Độ tin cậy: ${data.confidence_percent.toFixed(2)}%`;

    headerDiv.append(badgeSpan, confSpan);

    const namesP = document.createElement("p");
    namesP.className = "pred-names";
    namesP.textContent = `${lbl.name_vi} — ${lbl.name_en}`;

    const descP = document.createElement("p");
    descP.className = "pred-desc";
    descP.textContent = lbl.description_vi;

    summaryBox.append(headerDiv, namesP, descP);

    probBars.replaceChildren();
    const sortedItems = [...data.probabilities_detail].sort((a, b) => b.probability - a.probability);
    sortedItems.forEach((item, idx) => {
      const row = document.createElement("div");
      row.className = `prob-row${idx === 0 ? " is-top" : ""}${item.code === "TUM" ? " is-tum" : ""}`;

      const labelDiv = document.createElement("div");
      labelDiv.className = "prob-label";
      labelDiv.title = `${item.code}: ${item.name_vi} (${item.name_en})`;

      const codeSpan = document.createElement("span");
      codeSpan.className = "prob-code";
      codeSpan.textContent = item.code;

      const viSpan = document.createElement("span");
      viSpan.textContent = item.name_vi;
      labelDiv.append(codeSpan, viSpan);

      const track = document.createElement("div");
      track.className = "prob-track";
      const fill = document.createElement("div");
      fill.className = "prob-fill";
      fill.style.width = `${Math.max(0, Math.min(100, item.percent))}%`;
      track.appendChild(fill);

      const pctDiv = document.createElement("div");
      pctDiv.className = "prob-pct";
      pctDiv.textContent = `${item.percent.toFixed(2)}%`;

      row.append(labelDiv, track, pctDiv);
      probBars.appendChild(row);
    });
  }

  predictBtn.addEventListener("click", async () => {
    if (!selectedFile) return;
    clearError();
    predictBtn.disabled = true;
    const originalBtnText = predictBtn.textContent;
    predictBtn.textContent = "Đang phân tích & sinh Grad-CAM...";

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);
      formData.append("use_macenko", macenkoToggle.checked ? "true" : "false");

      const response = await fetch("/api/predict", {
        method: "POST",
        body: formData,
      });
      const payload = await response.json();
      if (!response.ok) {
        showError(payload.detail || "Không thể xử lý file tải lên.");
        return;
      }
      renderResults(payload);
    } catch (err) {
      showError(`Lỗi kết nối máy chủ: ${err.message}`);
    } finally {
      predictBtn.disabled = false;
      predictBtn.textContent = originalBtnText;
    }
  });

  checkHealth();
});
