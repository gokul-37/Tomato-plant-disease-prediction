(() => {
  const INPUT_SIZE = 224;
  const MODEL_URL = "./model/model.json";
  const DISEASES_URL = "./data/diseases.json";

  const statusPill = document.getElementById("modelStatus");
  const statusText = document.getElementById("modelStatusText");
  const dropZone = document.getElementById("dropZone");
  const fileInput = document.getElementById("fileInput");
  const uploadPrompt = document.getElementById("uploadPrompt");
  const previewWrap = document.getElementById("previewWrap");
  const previewImage = document.getElementById("previewImage");
  const imageMeta = document.getElementById("imageMeta");
  const predictBtn = document.getElementById("predictBtn");
  const clearBtn = document.getElementById("clearBtn");
  const errorBanner = document.getElementById("errorBanner");

  const emptyState = document.getElementById("emptyState");
  const loadingState = document.getElementById("loadingState");
  const resultContent = document.getElementById("resultContent");
  const inferenceTimeEl = document.getElementById("inferenceTime");

  const diseaseNameEl = document.getElementById("diseaseName");
  const scientificNameEl = document.getElementById("scientificName");
  const confidenceValueEl = document.getElementById("confidenceValue");
  const topBarsEl = document.getElementById("topBars");
  const remedyEnEl = document.getElementById("remedyEn");
  const remedyTaEl = document.getElementById("remedyTa");
  const symptomsListEl = document.getElementById("symptomsList");
  const conditionsListEl = document.getElementById("conditionsList");
  const causalOrganismEl = document.getElementById("causalOrganism");
  const survivalTextEl = document.getElementById("survivalText");
  const spreadTextEl = document.getElementById("spreadText");
  const sourceLinkEl = document.getElementById("sourceLink");
  const diseaseGridEl = document.getElementById("diseaseGrid");
  const langTabs = Array.from(document.querySelectorAll(".lang-tab"));

  let model = null;
  let diseases = [];
  let currentLang = "en";
  let currentRecord = null;
  let hasImage = false;
  let tamilCache = new Map();

  function setStatus(state, text) {
    statusPill.className = `status-pill status-${state}`;
    statusText.textContent = text;
  }

  function showError(msg) {
    if (!msg) {
      errorBanner.hidden = true;
      errorBanner.textContent = "";
      return;
    }
    errorBanner.hidden = false;
    errorBanner.textContent = msg;
  }

  function updateAnalyzeButton() {
    predictBtn.disabled = !(model && hasImage);
  }

  async function init() {
    try {
      const res = await fetch(DISEASES_URL);
      if (!res.ok) throw new Error("Could not load disease reference data.");
      diseases = await res.json();
      renderDiseaseGrid();
    } catch (err) {
      console.error(err);
      showError("Failed to load disease details data.");
    }

    try {
      if (typeof tf === "undefined") {
        throw new Error("TensorFlow.js failed to load from CDN.");
      }
      model = await tf.loadLayersModel(MODEL_URL);
      // Warm up with a tiny dummy pass for snappy first prediction
      tf.tidy(() => {
        const dummy = tf.zeros([1, INPUT_SIZE, INPUT_SIZE, 3]);
        model.predict(dummy);
      });
      setStatus("ready", "Model ready");
      updateAnalyzeButton();
    } catch (err) {
      console.error(err);
      setStatus("error", "Model failed to load");
      showError("Could not load the CNN model in the browser. Refresh to try again.");
    }
  }

  function renderDiseaseGrid() {
    const detectable = diseases.slice(0, 10);
    diseaseGridEl.innerHTML = "";
    detectable.forEach((item, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "disease-tile";
      const title = document.createElement("strong");
      title.textContent = item.disease;
      const sci = document.createElement("span");
      sci.textContent = item.scientificName || `Class ${idx + 1}`;
      btn.append(title, sci);
      btn.addEventListener("click", () => {
        showRecord(item, null, []);
        resultContent.scrollIntoView({ behavior: "smooth", block: "nearest" });
      });
      diseaseGridEl.appendChild(btn);
    });
  }

  function handleFile(file) {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      showError("Please upload a valid image file (JPG, PNG, or WebP).");
      return;
    }
    showError("");
    const reader = new FileReader();
    reader.onload = () => {
      previewImage.onload = () => {
        hasImage = true;
        uploadPrompt.hidden = true;
        previewWrap.hidden = false;
        dropZone.classList.add("has-image");
        clearBtn.hidden = false;
        imageMeta.hidden = false;
        imageMeta.textContent = `${previewImage.naturalWidth} × ${previewImage.naturalHeight}`;
        updateAnalyzeButton();
      };
      previewImage.onerror = () => {
        showError("Could not read that image. Try another photo.");
      };
      previewImage.src = reader.result;
    };
    reader.readAsDataURL(file);
  }

  function clearImage() {
    hasImage = false;
    fileInput.value = "";
    previewImage.removeAttribute("src");
    previewWrap.hidden = true;
    uploadPrompt.hidden = false;
    dropZone.classList.remove("has-image");
    clearBtn.hidden = true;
    imageMeta.hidden = true;
    inferenceTimeEl.hidden = true;
    showError("");
    updateAnalyzeButton();
  }

  async function runPrediction() {
    if (!model || !hasImage) return;
    showError("");
    emptyState.hidden = true;
    resultContent.hidden = true;
    loadingState.hidden = false;
    predictBtn.disabled = true;

    try {
      await new Promise((r) => requestAnimationFrame(r));
      const t0 = performance.now();

      // Match app.py preprocessing: resize to 224x224 RGB and scale by / 255.0
      const canvas = document.createElement("canvas");
      canvas.width = INPUT_SIZE;
      canvas.height = INPUT_SIZE;
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
      ctx.drawImage(previewImage, 0, 0, INPUT_SIZE, INPUT_SIZE);

      const probs = await tf.tidy(() => {
        const tensor = tf.browser.fromPixels(canvas, 3).toFloat().div(255.0).expandDims(0);
        return model.predict(tensor);
      }).data();

      const elapsedMs = Math.round(performance.now() - t0);
      inferenceTimeEl.hidden = false;
      inferenceTimeEl.textContent = `${elapsedMs} ms`;

      const ranked = Array.from(probs)
        .map((prob, index) => ({
          index,
          prob,
          label: diseases[index]?.disease || `Class ${index}`,
        }))
        .sort((a, b) => b.prob - a.prob);

      const top = ranked[0];
      const record = diseases[top.index];
      showRecord(record, top.prob, ranked.slice(0, 3));
    } catch (err) {
      console.error(err);
      loadingState.hidden = true;
      emptyState.hidden = false;
      showError("Analysis failed. Please try another leaf image.");
    } finally {
      updateAnalyzeButton();
    }
  }

  function renderBullets(container, items) {
    container.innerHTML = "";
    const list = items && items.length ? items : ["Not specified."];
    list.forEach((text) => {
      const li = document.createElement("li");
      li.textContent = text;
      container.appendChild(li);
    });
  }

  async function translateToTamil(text) {
    if (!text) return "Translation unavailable";
    if (tamilCache.has(text)) return tamilCache.get(text);

    // Primary: Google Translate public endpoint (matches deep-translator behavior)
    try {
      const url = `https://translate.googleapis.com/translate_a/single?client=gtx&sl=en&tl=ta&dt=t&q=${encodeURIComponent(text)}`;
      const res = await fetch(url);
      if (res.ok) {
        const data = await res.json();
        const translated = (data[0] || []).map((chunk) => chunk[0]).join("");
        if (translated) {
          tamilCache.set(text, translated);
          return translated;
        }
      }
    } catch (_) {
      // Fallback below
    }

    // Secondary: MyMemory free API
    try {
      const url = `https://api.mymemory.translated.net/get?q=${encodeURIComponent(text.slice(0, 480))}&langpair=en|ta`;
      const res = await fetch(url);
      if (res.ok) {
        const data = await res.json();
        const translated = data?.responseData?.translatedText;
        if (translated) {
          tamilCache.set(text, translated);
          return translated;
        }
      }
    } catch (_) {
      // Final fallback below
    }

    return "Translation unavailable offline. Please check your internet connection.";
  }

  async function renderTamilForRecord(record) {
    if (!record) return;
    const text = record.remedyText || (record.remedySteps || []).join("; ");
    remedyTaEl.textContent = "Translating to Tamil…";
    const translated = await translateToTamil(text);
    // Avoid overwriting if the user switched diseases mid-request
    if (currentRecord !== record) return;
    const parts = translated
      .split(";")
      .map((s) => s.trim())
      .filter(Boolean);
    remedyTaEl.innerHTML = "";
    const ul = document.createElement("ul");
    ul.className = "remedy-list";
    (parts.length ? parts : [translated]).forEach((line) => {
      const li = document.createElement("li");
      li.textContent = line;
      ul.appendChild(li);
    });
    remedyTaEl.appendChild(ul);
  }

  function setLang(lang) {
    currentLang = lang;
    langTabs.forEach((tab) => {
      const active = tab.dataset.lang === lang;
      tab.classList.toggle("active", active);
      tab.setAttribute("aria-selected", String(active));
    });
    remedyEnEl.hidden = lang !== "en";
    remedyTaEl.hidden = lang !== "ta";
    if (lang === "ta" && currentRecord) {
      renderTamilForRecord(currentRecord);
    }
  }

  function showRecord(record, confidence, topRanked) {
    if (!record) return;
    currentRecord = record;

    loadingState.hidden = true;
    emptyState.hidden = true;
    resultContent.hidden = false;

    diseaseNameEl.textContent = record.disease;
    scientificNameEl.textContent = record.scientificName || "";

    const confBox = confidenceValueEl.parentElement;
    if (typeof confidence === "number") {
      confBox.hidden = false;
      confidenceValueEl.textContent = `${(confidence * 100).toFixed(1)}%`;
    } else {
      confBox.hidden = true;
    }

    const barsSection = topBarsEl.parentElement;
    if (topRanked && topRanked.length) {
      barsSection.hidden = false;
      topBarsEl.innerHTML = "";
      topRanked.forEach((entry) => {
        const row = document.createElement("div");
        row.className = "prob-row";

        const name = document.createElement("span");
        name.className = "prob-name";
        name.textContent = entry.label;

        const track = document.createElement("div");
        track.className = "prob-track";
        const fill = document.createElement("div");
        fill.className = "prob-fill";
        fill.style.width = `${Math.max(entry.prob * 100, 1.5).toFixed(1)}%`;
        track.appendChild(fill);

        const pct = document.createElement("span");
        pct.className = "prob-pct";
        pct.textContent = `${(entry.prob * 100).toFixed(1)}%`;

        row.append(name, track, pct);
        topBarsEl.appendChild(row);
      });
    } else {
      barsSection.hidden = true;
    }

    remedyEnEl.innerHTML = "";
    const enList = document.createElement("ul");
    enList.className = "remedy-list";
    (record.remedySteps && record.remedySteps.length
      ? record.remedySteps
      : [record.remedyText || "No remedy listed."]
    ).forEach((step) => {
      const li = document.createElement("li");
      li.textContent = step;
      enList.appendChild(li);
    });
    remedyEnEl.appendChild(enList);

    renderBullets(symptomsListEl, record.symptoms);
    renderBullets(conditionsListEl, record.favourableConditions);
    causalOrganismEl.textContent = record.causalOrganism || "—";
    survivalTextEl.textContent = record.survival || "—";
    spreadTextEl.textContent = record.spread || "—";

    if (record.url) {
      sourceLinkEl.hidden = false;
      sourceLinkEl.href = record.url;
    } else {
      sourceLinkEl.hidden = true;
    }

    setLang(currentLang);
  }

  // Events
  fileInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    handleFile(file);
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropZone.classList.add("drag-over");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropZone.classList.remove("drag-over");
    });
  });

  dropZone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    handleFile(file);
  });

  predictBtn.addEventListener("click", runPrediction);
  clearBtn.addEventListener("click", clearImage);

  langTabs.forEach((tab) => {
    tab.addEventListener("click", () => setLang(tab.dataset.lang));
  });

  init();
})();
