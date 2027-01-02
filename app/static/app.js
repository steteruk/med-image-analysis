let selectedFiles = [];
let authToken = localStorage.getItem("jwt_token") || null;
let currentUsername = localStorage.getItem("auth_username") || null;

document.addEventListener("DOMContentLoaded", () => {
  setupUploadHandlers();
  setupMetadataJsonHandlers();
  updateAuthUI();
  loadHistory();
  checkHealth();
});

function checkHealth() {
  fetch("/health")
    .then((r) => r.json())
    .then((data) => {
      const badge = document.getElementById("health-badge");
      if (data.status === "ok") {
        badge.className = "inline-flex items-center px-2.5 py-1 rounded-full text-xs font-medium bg-emerald-950/80 text-emerald-400 border border-emerald-800/60";
        badge.innerHTML = '<span class="w-2 h-2 mr-1.5 rounded-full bg-emerald-400 animate-pulse"></span>Сервис готов';
      } else {
        badge.className = "inline-flex items-center px-2.5 py-1 rounded-full text-xs font-medium bg-rose-950/80 text-rose-400 border border-rose-800/60";
        badge.innerHTML = '<span class="w-2 h-2 mr-1.5 rounded-full bg-rose-400"></span>Сбой БД';
      }
    })
    .catch(() => {});
}

function setupUploadHandlers() {
  const dropZone = document.getElementById("drop-zone");
  const fileInput = document.getElementById("file-input");

  dropZone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files.length > 0) {
      handleFiles(Array.from(e.target.files));
    }
  });

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("border-cyan-400", "bg-slate-800/60");
  });

  ["dragleave", "dragend"].forEach((type) => {
    dropZone.addEventListener(type, () => {
      dropZone.classList.remove("border-cyan-400", "bg-slate-800/60");
    });
  });

  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("border-cyan-400", "bg-slate-800/60");
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFiles(Array.from(e.dataTransfer.files));
    }
  });
}

function handleFiles(files) {
  selectedFiles = files;
  document.getElementById("drop-prompt").classList.add("hidden");
  const container = document.getElementById("preview-container");
  container.classList.remove("hidden");

  const grid = document.getElementById("preview-grid");
  grid.innerHTML = "";

  files.forEach((file) => {
    const reader = new FileReader();
    reader.onload = (e) => {
      const img = document.createElement("img");
      img.src = e.target.result;
      img.className = "w-14 h-14 rounded-lg object-cover border border-slate-700 shadow";
      img.title = file.name;
      grid.appendChild(img);
    };
    reader.readAsDataURL(file);
  });

  const countEl = document.getElementById("preview-count");
  countEl.textContent = files.length === 1 ? files[0].name : `Выбрано файлов: ${files.length}`;
  document.getElementById("analyze-btn").disabled = false;
}

function setupMetadataJsonHandlers() {
  const fileInput = document.getElementById("meta-file-input");
  const textarea = document.getElementById("meta-json");

  if (fileInput) {
    fileInput.addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      if (file) {
        const reader = new FileReader();
        reader.onload = (ev) => {
          try {
            const parsed = JSON.parse(ev.target.result);
            textarea.value = JSON.stringify(parsed, null, 2);
            validateMetaJson();
          } catch (err) {
            alert("Выбранный файл содержит невалидный JSON: " + err.message);
          }
        };
        reader.readAsText(file);
      }
    });
  }

  if (textarea) {
    textarea.addEventListener("input", () => {
      validateMetaJson();
    });
  }
}

function validateMetaJson() {
  const textarea = document.getElementById("meta-json");
  const validBadge = document.getElementById("json-valid-badge");
  const invalidBadge = document.getElementById("json-invalid-badge");
  if (!textarea || !validBadge || !invalidBadge) return true;

  const val = textarea.value.trim();
  if (!val) {
    validBadge.classList.add("hidden");
    invalidBadge.classList.add("hidden");
    textarea.classList.remove("border-rose-500", "border-emerald-500");
    return true;
  }

  try {
    JSON.parse(val);
    validBadge.classList.remove("hidden");
    invalidBadge.classList.add("hidden");
    textarea.classList.remove("border-rose-500");
    textarea.classList.add("border-emerald-500");
    return true;
  } catch {
    validBadge.classList.add("hidden");
    invalidBadge.classList.remove("hidden");
    textarea.classList.remove("border-emerald-500");
    textarea.classList.add("border-rose-500");
    return false;
  }
}

function insertSampleJson() {
  const textarea = document.getElementById("meta-json");
  if (!textarea) return;
  textarea.value = JSON.stringify(
    {
      age_approx: 65,
      sex: "male",
      anatom_site_general: "posterior torso",
      clin_size_long_diam_mm: 9.5,
      tbp_lv_location: "upper back",
      tbp_lv_H: 47.3,
      tbp_lv_deltaB: -0.65,
      tbp_lv_nevi_confidence: 0.49
    },
    null,
    2
  );
  validateMetaJson();
}

function clearMetaJson() {
  const textarea = document.getElementById("meta-json");
  const fileInput = document.getElementById("meta-file-input");
  if (textarea) textarea.value = "";
  if (fileInput) fileInput.value = "";
  validateMetaJson();
}

async function submitPrediction() {
  if (selectedFiles.length === 0) return;

  const btn = document.getElementById("analyze-btn");
  const btnText = document.getElementById("analyze-btn-text");
  btn.disabled = true;
  btnText.textContent = "Инференс ONNX...";

  const formData = new FormData();
  if (selectedFiles.length === 1) {
    formData.append("file", selectedFiles[0]);
  } else {
    selectedFiles.forEach((f) => formData.append("files", f));
  }

  // Append ISIC 2024 metadata JSON if provided
  const metaJsonEl = document.getElementById("meta-json");
  const metaJsonVal = metaJsonEl ? metaJsonEl.value.trim() : "";
  if (metaJsonVal) {
    try {
      JSON.parse(metaJsonVal);
      formData.append("metadata", metaJsonVal);
    } catch (err) {
      alert("Пожалуйста, исправьте синтаксическую ошибку в JSON метаданных: " + err.message);
      btn.disabled = false;
      btnText.textContent = "Выполнить анализ (ONNX)";
      return;
    }
  }

  const headers = {};
  if (authToken) headers["Authorization"] = `Bearer ${authToken}`;

  try {
    const resp = await fetch("/forward", {
      method: "POST",
      headers: headers,
      body: formData,
    });

    if (!resp.ok) {
      const err = await resp.json();
      alert("Ошибка инференса: " + (err.detail || "Не удалось обработать изображения"));
      return;
    }

    const data = await resp.json();
    renderGallery(Array.isArray(data) ? data : [data]);
    loadHistory();
  } catch (err) {
    alert("Сетевая ошибка: " + err);
  } finally {
    btn.disabled = false;
    btnText.textContent = "Выполнить анализ (ONNX)";
  }
}


function renderGallery(items) {
  document.getElementById("empty-state").classList.add("hidden");
  const gallery = document.getElementById("results-gallery");
  gallery.classList.remove("hidden");
  gallery.innerHTML = "";

  const countBadge = document.getElementById("results-count-badge");
  countBadge.textContent = `${items.length} снимка(ов)`;
  countBadge.classList.remove("hidden");

  items.forEach((item, idx) => {
    const isMal = item.predicted_class === "malignant";
    const badgeCls = isMal
      ? "bg-rose-950/80 text-rose-300 border border-rose-800/80"
      : "bg-emerald-950/80 text-emerald-300 border border-emerald-800/80";
    const barCls = isMal ? "from-amber-500 to-rose-500" : "from-teal-500 to-emerald-400";
    const confPct = Math.round(item.confidence * 100);

    let metaTags = "";
    if (item.metadata) {
      const badges = [];
      const m = item.metadata;
      if (m.age_approx !== undefined && m.age_approx !== null) badges.push(`Возраст: ${m.age_approx}`);
      if (m.sex) badges.push(`Пол: ${m.sex}`);
      if (m.anatom_site_general) badges.push(m.anatom_site_general);
      if (m.clin_size_long_diam_mm !== undefined && m.clin_size_long_diam_mm !== null) badges.push(`Ø ${m.clin_size_long_diam_mm} мм`);
      if (m.tbp_lv_location) badges.push(m.tbp_lv_location);
      if (m.tbp_lv_H !== undefined && m.tbp_lv_H !== null) badges.push(`Hue: ${m.tbp_lv_H}`);
      if (m.tbp_lv_deltaB !== undefined && m.tbp_lv_deltaB !== null) badges.push(`ΔB: ${m.tbp_lv_deltaB}`);
      if (m.tbp_lv_nevi_confidence !== undefined && m.tbp_lv_nevi_confidence !== null) badges.push(`Nevi conf: ${m.tbp_lv_nevi_confidence}`);
      if (badges.length > 0) {
        metaTags = `<div class="text-[10px] text-slate-400 flex flex-wrap gap-1.5 pt-1 border-t border-slate-800">
          ${badges.map((b) => `<span class="bg-slate-800 px-1.5 py-0.5 rounded">${b}</span>`).join("")}
        </div>`;
      }
    }

    const card = document.createElement("div");
    card.className = "bg-slate-900/80 border border-slate-700/80 rounded-xl p-4 space-y-3 shadow-lg";
    card.innerHTML = `
      <div class="flex items-center justify-between pb-2 border-b border-slate-800">
        <span class="text-xs font-semibold text-slate-200 truncate max-w-xs flex items-center space-x-1.5">
          <i class="fa-regular fa-file-image text-cyan-400"></i>
          <span>${item.input_filename}</span>
        </span>
        <span class="text-xs font-mono text-cyan-400 bg-cyan-950/70 border border-cyan-800/60 px-2 py-0.5 rounded">
          ${item.latency_ms} ms
        </span>
      </div>

      <div class="grid grid-cols-1 sm:grid-cols-2 gap-3 text-center">
        <div class="bg-slate-950/50 rounded-lg p-2 border border-slate-800">
          <span class="text-[11px] text-slate-400 block mb-1">Исходный снимок</span>
          <img src="" id="orig-img-${idx}" class="h-32 mx-auto rounded object-contain">
        </div>
        <div class="bg-slate-950/50 rounded-lg p-2 border border-cyan-900/60">
          <span class="text-[11px] text-cyan-400 block mb-1 font-medium flex items-center justify-center space-x-1">
            <i class="fa-solid fa-draw-polygon text-xs"></i>
            <span>Контур (ISIC 2018)</span>
          </span>
          <img src="${item.annotated_image_base64}" class="h-32 mx-auto rounded object-contain">
        </div>
      </div>

      <div class="grid grid-cols-1 sm:grid-cols-2 gap-3">
        <div class="bg-slate-800/50 rounded-lg p-2.5 space-y-1.5 border border-slate-700/50">
          <div class="flex justify-between items-center text-xs">
            <span class="text-slate-400 font-medium">Класс (ISIC 2024):</span>
            <span class="px-2 py-0.5 rounded text-xs font-bold ${badgeCls}">
              ${isMal ? "Malignant" : "Benign"}
            </span>
          </div>
          <div>
            <div class="flex justify-between text-[11px] text-slate-400 mb-0.5">
              <span>Уверенность:</span>
              <span class="font-mono text-white font-bold">${confPct}%</span>
            </div>
            <div class="w-full bg-slate-700 rounded-full h-1.5 overflow-hidden">
              <div class="h-full rounded-full bg-gradient-to-r ${barCls}" style="width: ${confPct}%"></div>
            </div>
          </div>
        </div>

        <div class="bg-slate-800/50 rounded-lg p-2.5 space-y-1 border border-slate-700/50 text-xs">
          <div class="flex justify-between">
            <span class="text-slate-400">Контур:</span>
            <span class="${item.lesion_detected ? "text-emerald-400 font-semibold" : "text-slate-400"}">
              ${item.lesion_detected ? "Выделен" : "Не обнаружен"}
            </span>
          </div>
          <div class="flex justify-between">
            <span class="text-slate-400">Площадь патологии:</span>
            <span class="font-mono font-bold text-slate-200">${item.lesion_area_percentage}%</span>
          </div>
        </div>
      </div>

      ${metaTags}
    `;
    gallery.appendChild(card);

    const matchedFile = selectedFiles[idx] || selectedFiles[0];
    if (matchedFile) {
      const reader = new FileReader();
      reader.onload = (e) => {
        const el = document.getElementById(`orig-img-${idx}`);
        if (el) el.src = e.target.result;
      };
      reader.readAsDataURL(matchedFile);
    }
  });
}


async function loadStats() {
  const statTotal = document.getElementById("stat-total");
  if (!statTotal) return;
  try {
    const res = await fetch("/stats");
    if (!res.ok) return;
    const data = await res.json();
    statTotal.textContent = data.total_requests;
    const successPct = data.total_requests > 0
      ? Math.round((data.successful_predictions / data.total_requests) * 100)
      : 100;
    const statSuccess = document.getElementById("stat-success");
    if (statSuccess) statSuccess.textContent = `${successPct}%`;
    const statP50 = document.getElementById("stat-p50");
    if (statP50) statP50.textContent = `${data.latency_quantiles.p50_ms} ms`;
    const statP95 = document.getElementById("stat-p95");
    if (statP95) statP95.textContent = `${data.latency_quantiles.p95_ms} ms`;
    const statP99 = document.getElementById("stat-p99");
    if (statP99) statP99.textContent = `${data.latency_quantiles.p99_ms} ms`;
  } catch (err) {
    console.error("Failed to load stats", err);
  }
}

async function loadHistory() {
  try {
    const res = await fetch("/history?limit=8");
    if (!res.ok) return;
    const data = await res.json();
    const tbody = document.getElementById("history-body");

    if (data.items.length === 0) {
      tbody.innerHTML = '<tr><td colspan="6" class="text-center py-6 text-slate-400">История пуста</td></tr>';
      return;
    }

    tbody.innerHTML = data.items.map((item) => {
      const isMal = item.predicted_class === "malignant";
      const clsBadge = isMal
        ? '<span class="text-[10px] px-2 py-0.5 rounded bg-rose-950/70 text-rose-300 border border-rose-800">malignant</span>'
        : '<span class="text-[10px] px-2 py-0.5 rounded bg-emerald-950/70 text-emerald-300 border border-emerald-800">benign</span>';

      const contourBadge = item.lesion_detected
        ? `<span class="text-[10px] text-emerald-400 font-mono">${item.lesion_area_percentage}%</span>`
        : '<span class="text-[10px] text-slate-500 font-mono">—</span>';

      return `
        <tr class="hover:bg-slate-800/40 transition">
          <td class="py-2 px-3 font-mono text-slate-400">#${item.id}</td>
          <td class="py-2 px-3 truncate max-w-[120px]" title="${item.input_filename}">${item.input_filename}</td>
          <td class="py-2 px-3">${clsBadge}</td>
          <td class="py-2 px-3 font-mono">${Math.round(item.confidence * 100)}%</td>
          <td class="py-2 px-3">${contourBadge}</td>
          <td class="py-2 px-3 font-mono text-slate-400">${item.latency_ms} ms</td>
        </tr>
      `;
    }).join("");
  } catch (err) {
    console.error("Failed to load history", err);
  }
}

async function clearHistory() {
  if (!authToken) {
    alert("Для очистки истории требуется авторизация (DELETE /history защищен JWT). Пожалуйста, войдите как admin.");
    openAuthModal();
    return;
  }

  if (!confirm("Очистить историю всех инференсов в базе данных?")) return;

  try {
    const res = await fetch("/history", {
      method: "DELETE",
      headers: { Authorization: `Bearer ${authToken}` },
    });

    if (res.status === 401 || res.status === 403) {
      alert("Ошибка доступа: требуется роль 'admin'.");
      openAuthModal();
      return;
    }

    const data = await res.json();
    alert(`История успешно очищена. Удалено записей: ${data.deleted_count}`);
    loadHistory();
    loadStats();
  } catch (err) {
    alert("Ошибка при очистке: " + err);
  }
}

function openAuthModal() {
  if (authToken) {
    if (confirm(`Вы вошли как ${currentUsername}. Выйти?`)) {
      authToken = null;
      currentUsername = null;
      localStorage.removeItem("jwt_token");
      localStorage.removeItem("auth_username");
      updateAuthUI();
    }
    return;
  }
  document.getElementById("auth-error").classList.add("hidden");
  document.getElementById("auth-modal").classList.remove("hidden");
}

function closeAuthModal() {
  document.getElementById("auth-modal").classList.add("hidden");
}

async function handleLogin(e) {
  e.preventDefault();
  const username = document.getElementById("modal-user").value;
  const password = document.getElementById("modal-pwd").value;
  const errEl = document.getElementById("auth-error");

  try {
    const res = await fetch("/auth/token", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, password }),
    });

    if (!res.ok) {
      errEl.textContent = "Неверный логин или пароль";
      errEl.classList.remove("hidden");
      return;
    }

    const data = await res.json();
    authToken = data.access_token;
    currentUsername = username;
    localStorage.setItem("jwt_token", authToken);
    localStorage.setItem("auth_username", currentUsername);

    closeAuthModal();
    updateAuthUI();
  } catch (err) {
    errEl.textContent = "Ошибка сети: " + err;
    errEl.classList.remove("hidden");
  }
}

function updateAuthUI() {
  const btn = document.getElementById("auth-btn");
  const label = document.getElementById("auth-label");
  if (!btn || !label) return;
  if (authToken && currentUsername) {
    label.textContent = `${currentUsername} (Выйти)`;
    btn.className = "text-xs px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white font-medium transition flex items-center space-x-1.5 shadow-md shadow-emerald-600/30";
  } else {
    label.textContent = "Войти (Admin)";
    btn.className = "text-xs px-3 py-1.5 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-white font-medium transition flex items-center space-x-1.5 shadow-md shadow-cyan-600/30";
  }
}

