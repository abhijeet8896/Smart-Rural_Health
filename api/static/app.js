/**
 * app.js
 * Handles disease selection, dynamic form generation,
 * input validation, and prediction API calls.
 */

const DISEASE_INFO = {
  diabetes: {
    name:     "Diabetes",
    icon:     "🩸",
    subtitle: "Predicts risk of Type 2 Diabetes based on clinical markers.",
  },
  heart: {
    name:     "Heart Disease",
    icon:     "🫀",
    subtitle: "Assesses cardiovascular disease risk from cardiac measurements.",
  },
  kidney: {
    name:     "Kidney Disease",
    icon:     "🔬",
    subtitle: "Identifies chronic kidney disease from lab test results.",
  },
  liver: {
    name:     "Liver Disease",
    icon:     "🧪",
    subtitle: "Detects liver disease risk from enzyme and protein levels.",
  },
};

let currentDisease = null;

/* ── Step helpers ──────────────────────────────────────────────────────────── */
function setStep(active) {
  document.querySelectorAll(".step").forEach((el, i) => {
    const n = i + 1;
    el.classList.remove("active", "done");
    if (n < active)  el.classList.add("done");
    if (n === active) el.classList.add("active");
  });
}

/* ── Disease selection ─────────────────────────────────────────────────────── */
document.querySelectorAll(".disease-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    const disease = btn.dataset.disease;
    selectDisease(disease);
  });
});

function selectDisease(disease) {
  currentDisease = disease;

  // Highlight selected button
  document.querySelectorAll(".disease-btn").forEach(b => {
    b.classList.toggle("selected", b.dataset.disease === disease);
  });

  setStep(2);
  hideResult();
  loadForm(disease);
}

/* ── Load form dynamically from /features/<disease> ────────────────────────── */
async function loadForm(disease) {
  const formCard  = document.getElementById("form-card");
  const formTitle = document.getElementById("form-disease-title");
  const formSub   = document.getElementById("form-disease-subtitle");
  const fieldsDiv = document.getElementById("fields-grid");
  const errorBanner = document.getElementById("form-error");

  const info = DISEASE_INFO[disease];
  formTitle.textContent = `${info.icon}  ${info.name} Risk Assessment`;
  formSub.textContent   = info.subtitle;
  fieldsDiv.innerHTML   = "<p style='color:var(--text-muted);font-size:13px'>Loading fields…</p>";
  errorBanner.classList.remove("visible");

  formCard.classList.add("visible");

  try {
    const res  = await fetch(`/features/${disease}`);
    const data = await res.json();

    if (data.error) throw new Error(data.error);
    if (!data.features || data.features.length === 0) {
      fieldsDiv.innerHTML = "<p style='color:var(--red);font-size:13px'>⚠ No features found. Make sure the model is trained.</p>";
      return;
    }

    fieldsDiv.innerHTML = "";
    data.features.forEach(f => {
      const group = document.createElement("div");
      group.className = "field-group";
      group.dataset.field = f.name;
      group.innerHTML = `
        <label for="field-${f.name}">${f.label}</label>
        <input
          id="field-${f.name}"
          type="number"
          name="${f.name}"
          placeholder="${f.placeholder}"
          min="${f.min}"
          max="${f.max}"
          step="${f.step}"
          autocomplete="off"
        />
        <span class="field-error">Please enter a valid value (${f.min}–${f.max})</span>
      `;
      fieldsDiv.appendChild(group);
    });

  } catch (err) {
    fieldsDiv.innerHTML = "";
    errorBanner.textContent = `Failed to load fields: ${err.message}`;
    errorBanner.classList.add("visible");
  }
}

/* ── Validation ────────────────────────────────────────────────────────────── */
function validateForm() {
  let valid = true;
  document.querySelectorAll("#fields-grid .field-group").forEach(group => {
    const input = group.querySelector("input");
    if (!input) return;
    const val = input.value.trim();
    const isEmpty = val === "";
    const isNum   = !isNaN(parseFloat(val));
    if (isEmpty || !isNum) {
      group.classList.add("has-error");
      input.classList.add("error");
      valid = false;
    } else {
      group.classList.remove("has-error");
      input.classList.remove("error");
    }
  });
  return valid;
}

// Real-time clear on input
document.getElementById("fields-grid").addEventListener("input", e => {
  if (e.target.tagName === "INPUT") {
    const group = e.target.closest(".field-group");
    if (group) {
      group.classList.remove("has-error");
      e.target.classList.remove("error");
    }
  }
});

/* ── Predict ───────────────────────────────────────────────────────────────── */
document.getElementById("predict-btn").addEventListener("click", submitPrediction);

async function submitPrediction() {
  if (!currentDisease) return;

  if (!validateForm()) {
    document.getElementById("form-error").textContent = "Please fill in all fields correctly.";
    document.getElementById("form-error").classList.add("visible");
    return;
  }

  document.getElementById("form-error").classList.remove("visible");

  const btn = document.getElementById("predict-btn");
  btn.disabled = true;
  btn.classList.add("loading");

  // Gather inputs
  const payload = { disease: currentDisease };
  document.querySelectorAll("#fields-grid input").forEach(inp => {
    payload[inp.name] = parseFloat(inp.value);
  });

  try {
    const res  = await fetch("/predict", {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify(payload),
    });
    const data = await res.json();

    if (!res.ok || data.error) throw new Error(data.error || "Prediction failed");

    showResult(data);
    setStep(3);

  } catch (err) {
    document.getElementById("form-error").textContent = `Error: ${err.message}`;
    document.getElementById("form-error").classList.add("visible");
  } finally {
    btn.disabled = false;
    btn.classList.remove("loading");
  }
}

/* ── Show result ────────────────────────────────────────────────────────────── */
function showResult(data) {
  const card    = document.getElementById("result-card");
  const isHigh  = data.risk === "High Risk";
  const pct     = Math.round(data.probability * 100);
  const info    = DISEASE_INFO[data.disease];

  document.getElementById("result-disease-label").textContent =
    `${info.icon} ${info.name}`;

  const badge = document.getElementById("result-badge");
  badge.textContent = "";
  badge.className   = `result-badge ${isHigh ? "high" : "low"}`;

  const dot  = document.createElement("span");
  dot.className = "dot";
  const text = document.createTextNode(data.risk);
  badge.appendChild(dot);
  badge.appendChild(text);

  document.getElementById("result-risk-label").textContent = data.risk;

  const fill = document.getElementById("prob-fill");
  fill.className = `prob-fill ${isHigh ? "high" : "low"}`;
  fill.style.width = "0%";
  requestAnimationFrame(() => {
    requestAnimationFrame(() => { fill.style.width = pct + "%"; });
  });

  document.getElementById("prob-value").textContent = `${pct}%`;
  document.getElementById("meta-disease").textContent = info.name;
  document.getElementById("meta-version").textContent = `v${data.model_version}`;
  document.getElementById("meta-prob").textContent    = data.probability.toFixed(4);

  card.classList.add("visible");
  card.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function hideResult() {
  document.getElementById("result-card").classList.remove("visible");
}

/* ── Reset ──────────────────────────────────────────────────────────────────── */
document.getElementById("reset-btn").addEventListener("click", () => {
  currentDisease = null;
  document.querySelectorAll(".disease-btn").forEach(b => b.classList.remove("selected"));
  document.getElementById("form-card").classList.remove("visible");
  hideResult();
  setStep(1);
});
