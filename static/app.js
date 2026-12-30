const PRESETS = {
  high: {
    gender: "Female", SeniorCitizen: 0, Partner: "No", Dependents: "No",
    tenure: 2, PhoneService: "Yes", MultipleLines: "No",
    InternetService: "Fiber optic", OnlineSecurity: "No", OnlineBackup: "No",
    DeviceProtection: "No", TechSupport: "No", StreamingTV: "Yes",
    StreamingMovies: "Yes", Contract: "Month-to-month", PaperlessBilling: "Yes",
    PaymentMethod: "Electronic check", MonthlyCharges: 95.5, TotalCharges: 191.0
  },
  low: {
    gender: "Male", SeniorCitizen: 0, Partner: "Yes", Dependents: "Yes",
    tenure: 60, PhoneService: "Yes", MultipleLines: "Yes",
    InternetService: "DSL", OnlineSecurity: "Yes", OnlineBackup: "Yes",
    DeviceProtection: "Yes", TechSupport: "Yes", StreamingTV: "No",
    StreamingMovies: "No", Contract: "Two year", PaperlessBilling: "No",
    PaymentMethod: "Credit card (automatic)", MonthlyCharges: 64.5, TotalCharges: 3870.0
  }
};

const INTERNET_ADDONS = [
  "OnlineSecurity", "OnlineBackup", "DeviceProtection",
  "TechSupport", "StreamingTV", "StreamingMovies"
];

function openPredictor(preset) {
  if (preset) loadPreset(preset);
  document.getElementById("predictorModal").classList.add("open");
  document.body.classList.add("modal-open");
}

function closePredictor() {
  document.getElementById("predictorModal").classList.remove("open");
  document.body.classList.remove("modal-open");
}

document.getElementById("predictorModal").addEventListener("click", (e) => {
  if (e.target.id === "predictorModal") closePredictor();
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closePredictor();
});

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function syncDependentFields() {
  const phone = document.getElementById("PhoneService").value;
  const multi = document.getElementById("MultipleLines");
  if (phone === "No") {
    multi.value = "No phone service";
    multi.disabled = true;
  } else {
    multi.disabled = false;
    if (multi.value === "No phone service") multi.value = "No";
  }

  const internet = document.getElementById("InternetService").value;
  INTERNET_ADDONS.forEach(id => {
    const el = document.getElementById(id);
    if (internet === "No") {
      el.value = "No internet service";
      el.disabled = true;
    } else {
      el.disabled = false;
      if (el.value === "No internet service") el.value = "No";
    }
  });
}

function syncTotalCharges() {
  const tenure = Number(document.getElementById("tenure").value);
  const monthly = Number(document.getElementById("MonthlyCharges").value);
  if (Number.isFinite(tenure) && Number.isFinite(monthly) && tenure >= 0 && monthly >= 0) {
    const total = tenure === 0 ? 0 : Math.min(50000, tenure * monthly);
    document.getElementById("TotalCharges").value = total.toFixed(2);
  }
}

document.getElementById("PhoneService").addEventListener("change", syncDependentFields);
document.getElementById("InternetService").addEventListener("change", syncDependentFields);
document.getElementById("tenure").addEventListener("input", syncTotalCharges);
document.getElementById("MonthlyCharges").addEventListener("input", syncTotalCharges);
syncDependentFields();

function loadPreset(type) {
  const data = PRESETS[type];
  if (!data) return;
  Object.entries(data).forEach(([key, val]) => {
    const el = document.getElementById(key);
    if (el) el.value = val;
  });
  syncDependentFields();
  const resultArea = document.getElementById("resultArea");
  resultArea.className = "placeholder";
  resultArea.textContent = "Sample loaded. Click Run Prediction.";
}

function formatApiError(status, body) {
  if (body && Array.isArray(body.detail) && body.detail.length > 0) {
    const messages = body.detail.map(item => {
      const loc = Array.isArray(item.loc) ? item.loc.slice(1).join(".") : "";
      return loc ? `${loc}: ${item.msg}` : item.msg;
    });
    return `Validation error (${status}): ${messages.join(" | ")}`;
  }
  if (body && typeof body.detail === "string") {
    return `API error (${status}): ${body.detail}`;
  }
  return `API error (${status})`;
}

document.getElementById("churnForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = document.getElementById("submitBtn");
  btn.disabled = true;
  btn.textContent = "Running...";

  const payload = {
    gender: document.getElementById("gender").value,
    SeniorCitizen: Number(document.getElementById("SeniorCitizen").value),
    Partner: document.getElementById("Partner").value,
    Dependents: document.getElementById("Dependents").value,
    tenure: Number(document.getElementById("tenure").value),
    PhoneService: document.getElementById("PhoneService").value,
    MultipleLines: document.getElementById("MultipleLines").value,
    InternetService: document.getElementById("InternetService").value,
    OnlineSecurity: document.getElementById("OnlineSecurity").value,
    OnlineBackup: document.getElementById("OnlineBackup").value,
    DeviceProtection: document.getElementById("DeviceProtection").value,
    TechSupport: document.getElementById("TechSupport").value,
    StreamingTV: document.getElementById("StreamingTV").value,
    StreamingMovies: document.getElementById("StreamingMovies").value,
    Contract: document.getElementById("Contract").value,
    PaperlessBilling: document.getElementById("PaperlessBilling").value,
    PaymentMethod: document.getElementById("PaymentMethod").value,
    MonthlyCharges: Number(document.getElementById("MonthlyCharges").value),
    TotalCharges: Number(document.getElementById("TotalCharges").value)
  };

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    if (!res.ok) {
      let errBody = null;
      try { errBody = await res.json(); } catch (_) {}
      throw new Error(formatApiError(res.status, errBody));
    }
    const data = await res.json();
    renderResult(data);
  } catch (err) {
    const resultArea = document.getElementById("resultArea");
    resultArea.className = "";
    resultArea.innerHTML = "";
    const box = document.createElement("div");
    box.className = "error-box";
    box.textContent = err.message;
    resultArea.appendChild(box);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Prediction";
  }
});

function renderResult(data) {
  const pct = (Number(data.churn_probability) * 100).toFixed(1);
  const safeTier = escapeHtml(data.risk_tier);
  const safeModel = escapeHtml(data.model_name);
  const barColor = data.risk_tier === "High" ? "#b91c1c"
                 : data.risk_tier === "Medium" ? "#b45309" : "#15803d";
  const verdict = data.churn_prediction ? "Likely to churn" : "Likely to stay";

  const rowsHtml = data.top_risk_factors.map(f => {
    const isUp = f.direction === "increases_risk";
    const sign = f.shap_impact > 0 ? "+" : "";
    return `
      <tr>
        <td>${escapeHtml(f.feature)}</td>
        <td class="${isUp ? "dir-up" : "dir-down"}">${isUp ? "Increases risk" : "Decreases risk"}</td>
        <td class="num">${sign}${Number(f.shap_impact).toFixed(3)}</td>
      </tr>
    `;
  }).join("");

  const resultArea = document.getElementById("resultArea");
  resultArea.className = "";
  resultArea.innerHTML = `
    <div class="score-row">
      <div class="prob-value">${pct}%</div>
      <span class="badge badge-${safeTier}">${safeTier} Risk</span>
    </div>
    <div class="bar-track">
      <div class="bar-fill" style="width:${pct}%; background:${barColor};"></div>
    </div>
    <div class="meta-note">
      <strong>${verdict}</strong>
      Model: ${safeModel} &middot; Threshold: ${(Number(data.threshold_used) * 100).toFixed(1)}%
    </div>
    <div class="table-title">Top SHAP Factors</div>
    <table class="data-table">
      <thead>
        <tr>
          <th>Feature</th>
          <th>Effect</th>
          <th class="num">Impact</th>
        </tr>
      </thead>
      <tbody>
        ${rowsHtml}
      </tbody>
    </table>
  `;
}
