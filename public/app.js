const queryApiBase = new URLSearchParams(window.location.search).get("api");
if (queryApiBase !== null) {
  localStorage.setItem("icoApiBaseUrl", queryApiBase);
}

function normalizeApiBase(value) {
  return String(value || "").trim().replace(/\/+$/, "");
}

const API_BASE_URL = normalizeApiBase(
  window.API_BASE_URL || localStorage.getItem("icoApiBaseUrl") || ""
);
const WARMUP_INITIAL_MIN_MS = 2500;
const WARMUP_INITIAL_MAX_MS = 9000;
const WARMUP_REPEAT_MIN_MS = 10 * 60 * 1000;
const WARMUP_REPEAT_MAX_MS = 16 * 60 * 1000;
let warmupTimer = null;

function apiUrl(path) {
  return `${API_BASE_URL}${path}`;
}

function assetUrl(url) {
  if (!url) return "";
  if (/^https?:\/\//i.test(url)) return url;
  const path = url.startsWith("/") ? url : `/${url}`;
  return API_BASE_URL ? `${API_BASE_URL}${path}` : path;
}

function randomDelay(min, max) {
  return Math.floor(min + Math.random() * (max - min));
}

async function warmBackend() {
  if (document.hidden) return;
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), 15000);
  try {
    await fetch(apiUrl("/api/health"), {
      cache: "no-store",
      signal: controller.signal
    });
  } catch {
    // Cold starts or network hiccups are surfaced by loadMetadata/predict.
  } finally {
    window.clearTimeout(timeout);
  }
}

function scheduleSessionWarmup(initial = false) {
  if (warmupTimer) {
    window.clearTimeout(warmupTimer);
    warmupTimer = null;
  }
  if (document.hidden) return;

  const delay = initial
    ? randomDelay(WARMUP_INITIAL_MIN_MS, WARMUP_INITIAL_MAX_MS)
    : randomDelay(WARMUP_REPEAT_MIN_MS, WARMUP_REPEAT_MAX_MS);

  warmupTimer = window.setTimeout(async () => {
    await warmBackend();
    scheduleSessionWarmup(false);
  }, delay);
}

const state = {
  countryDropdownOpen: false,
  selectedBlockedCountries: new Set(),
  figures: []
};

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const BLOCKED_COUNTRIES = [
  "USA",
  "US non-accredited investors",
  "China",
  "Canada",
  "Australia",
  "New Zealand",
  "North Korea",
  "South Korea",
  "Iran",
  "Iraq",
  "Cuba",
  "Syria",
  "Sudan",
  "Crimea region",
  "Ukraine",
  "Afghanistan",
  "Albania",
  "Bosnia and Herzegovina",
  "Burundi",
  "Central African Republic",
  "Comoros",
  "Congo",
  "Cote D'Ivoire",
  "Eritrea",
  "Ethiopia",
  "Guinea-Bissau",
  "Hong Kong",
  "Korea",
  "Lebanon",
  "Liberia",
  "Libya",
  "Myanmar",
  "Pakistan",
  "Puerto Rico",
  "Somalia",
  "South Sudan",
  "Sri Lanka",
  "Trinidad",
  "Tobago",
  "Tunisia",
  "Uganda",
  "Vanuatu",
  "Venezuela",
  "Yemen",
  "Zimbabwe"
];

function formatMetric(value, digits = 3) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "-";
  return Number(value).toFixed(digits);
}

function formatCount(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "-";
  return Number(value).toLocaleString("id-ID");
}

function formatFeatureName(name) {
  const cleaned = String(name || "").replace(/^num__|^cat__/, "");
  const labels = {
    num_blocked_countries: "Blocked Countries",
    interest_level: "Minat Historis",
    fundraising_goal_amount_log: "Fundraising Goal",
    has_exact_dates: "Exact Dates",
    category_clean_Platform: "Kategori: Platform",
    token_type_clean_ERC20: "Token Type: ERC20",
    category_clean_Marketplace: "Kategori: Marketplace",
    category_clean_DeFi: "Kategori: DeFi",
    category_clean_Exchange: "Kategori: Exchange",
    role_of_token_clean_Unknown: "Role Token: Unknown",
    category_clean_infrequent_sklearn: "Kategori Jarang",
    has_whitelist: "Whitelist/KYC",
    has_personal_cap: "Personal Cap",
    has_token_issue_info: "Token Issue Info",
    num_currencies: "Jumlah Payment",
    blocks_usa: "Blokir USA"
  };
  return labels[cleaned] || cleaned.replace(/_/g, " ");
}

function setActiveTab(name) {
  $$(".tab").forEach((button) => button.classList.toggle("active", button.dataset.tab === name));
  $$(".tab-panel").forEach((panel) => panel.classList.toggle("active", panel.id === name));
}

function validatePredictionInput(payload) {
  const requiredFields = [
    ["category", "Kategori"],
    ["role_of_token", "Role Token"],
    ["token_type", "Token Type"]
  ];

  for (const [key, label] of requiredFields) {
    const value = String(payload[key] || "").trim();
    if (!value || value.toLowerCase() === "unknown") {
      return `${label} wajib dipilih dan tidak boleh Unknown.`;
    }
  }

  if (!Number.isFinite(payload.fundraising_goal_amount) || payload.fundraising_goal_amount <= 0) {
    return "Fundraising Goal USD wajib diisi lebih dari 0.";
  }

  if (!payload.accepts.length) {
    return "Pilih minimal satu payment.";
  }

  return "";
}

function formPayload() {
  const payments = $$("#paymentGroup input:checked").map((input) => input.value);
  const blockedCountries = [...state.selectedBlockedCountries];
  return {
    category: $("#category").value,
    role_of_token: $("#roleOfToken").value,
    token_type: $("#tokenType").value,
    fundraising_goal_amount: Number($("#fundraisingGoal").value || 0),
    accepts: payments,
    cant_participate: blockedCountries.join(", "),
    has_exact_dates: $('[name="has_exact_dates"]').checked ? 1 : 0,
    has_whitelist: $('[name="has_whitelist"]').checked ? 1 : 0,
    has_personal_cap: $('[name="has_personal_cap"]').checked ? 1 : 0,
    has_token_issue_info: $('[name="has_token_issue_info"]').checked ? 1 : 0
  };
}

function setBlockedCountries(values) {
  state.selectedBlockedCountries = new Set(values);
  $("#blockedCountrySearch").value = "";
  state.countryDropdownOpen = false;
  renderCountrySelector();
}

function openCountryDropdown() {
  state.countryDropdownOpen = true;
  renderCountrySelector();
}

function closeCountryDropdown() {
  state.countryDropdownOpen = false;
  renderCountrySelector();
}

function toggleBlockedCountry(country) {
  if (state.selectedBlockedCountries.has(country)) {
    state.selectedBlockedCountries.delete(country);
  } else {
    state.selectedBlockedCountries.add(country);
  }
  state.countryDropdownOpen = true;
  renderCountrySelector();
}

function removeBlockedCountry(country) {
  state.selectedBlockedCountries.delete(country);
  renderCountrySelector();
}

function applyCommonRestrictions() {
  setBlockedCountries(["USA", "China", "Canada"]);
  openCountryDropdown();
}

function renderCountrySelector() {
  const search = ($("#blockedCountrySearch")?.value || "").trim().toLowerCase();
  const selected = [...state.selectedBlockedCountries];
  const matches = BLOCKED_COUNTRIES
    .filter((country) => country.toLowerCase().includes(search))
    .sort((a, b) => {
      const aSelected = state.selectedBlockedCountries.has(a) ? 0 : 1;
      const bSelected = state.selectedBlockedCountries.has(b) ? 0 : 1;
      return aSelected - bSelected || a.localeCompare(b);
    })
    .slice(0, 12);

  $("#countrySelect").classList.toggle("open", state.countryDropdownOpen);
  $("#blockedCountrySearch").setAttribute("aria-expanded", String(state.countryDropdownOpen));

  $("#selectedCountries").innerHTML = selected.length
    ? selected.map((country) => `
        <span class="country-chip">
          ${country}
          <button type="button" data-remove-country="${country}" aria-label="Hapus ${country}">x</button>
        </span>
      `).join("")
    : `<span class="country-empty">Tidak ada negara dipilih</span>`;

  $("#countryOptions").innerHTML = matches.length
    ? matches.map((country) => {
        const isSelected = state.selectedBlockedCountries.has(country);
        return `
          <button type="button" class="country-option${isSelected ? " selected" : ""}" data-country="${country}" role="option" aria-selected="${isSelected}">
            <span>${country}</span>
            <strong>${isSelected ? "Dipilih" : "Pilih"}</strong>
          </button>
        `;
      }).join("")
    : `<div class="country-empty option-empty">Negara tidak ditemukan</div>`;
}

function fillSample() {
  $("#category").value = "Platform";
  $("#roleOfToken").value = "Utility";
  $("#tokenType").value = "ERC20";
  $("#fundraisingGoal").value = "5000000";
  setBlockedCountries([]);
  $('[name="has_exact_dates"]').checked = true;
  $('[name="has_whitelist"]').checked = true;
  $('[name="has_personal_cap"]').checked = true;
  $('[name="has_token_issue_info"]').checked = true;
  $$("#paymentGroup input").forEach((input) => {
    input.checked = ["ETH", "BTC", "USDT"].includes(input.value);
  });
  resetPredictionOutput();
}

function fillRiskSample() {
  $("#category").value = "Other";
  $("#roleOfToken").value = "Utility";
  $("#tokenType").value = "BEP-20";
  $("#fundraisingGoal").value = "50000000";
  setBlockedCountries(["USA", "China", "Canada", "North Korea", "Iran", "Cuba", "Syria", "Sudan"]);
  $('[name="has_exact_dates"]').checked = false;
  $('[name="has_whitelist"]').checked = false;
  $('[name="has_personal_cap"]').checked = false;
  $('[name="has_token_issue_info"]').checked = false;
  $$("#paymentGroup input").forEach((input) => {
    input.checked = input.value === "BNB";
  });
  resetPredictionOutput();
}

function resetPredictionOutput() {
  $("#resultPanel").classList.remove("result-funded", "result-not-funded", "result-error");
  $("#predictionLabel").textContent = "Belum ada prediksi";
  $("#actionText").textContent = "Isi data proyek lalu klik Prediksi Pendanaan.";
  $("#interestSummary").textContent = "Belum tersedia.";
}

function renderPrediction(result) {
  const panel = $("#resultPanel");
  panel.classList.remove("result-funded", "result-not-funded", "result-error");

  if (!result.ok) {
    panel.classList.add("result-error");
    $("#predictionLabel").textContent = "Prediksi gagal";
    $("#actionText").textContent = result.error || "Prediksi gagal.";
    $("#interestSummary").textContent = "Belum tersedia.";
    return;
  }

  panel.classList.add(result.prediction_class === 1 ? "result-funded" : "result-not-funded");
  $("#predictionLabel").textContent = result.prediction_label;
  $("#actionText").textContent = result.prediction_summary || "-";
  $("#modelName").textContent = result.model_name || "Model";

  const interest = result.historical_interest || {};
  $("#interestSummary").innerHTML = `
    <strong>${interest.label || "-"}</strong>
    <span>${interest.summary || "Minat historis belum tersedia."}</span>
  `;
}

function renderModelSummary(payload) {
  const metadata = payload.metadata || {};
  const evaluation = payload.evaluation?.[0] || {};
  const dataQuality = payload.dataQuality || {};
  const cards = [
    ["Profile", metadata.profile || "dashboard"],
    ["Model Final", metadata.best_model_name || "-"],
    ["Threshold", metadata.best_threshold ?? "-"],
    ["F1 Macro", formatMetric(evaluation.F1_Macro)],
    ["AUC ROC", formatMetric(evaluation.AUC_ROC)],
    ["Recall Tidak Didanai", formatMetric(evaluation.Recall_Pending)],
    ["Rows Dedup", formatCount(dataQuality.deduplicated_rows)]
  ];

  $("#modelSummary").innerHTML = cards.map(([label, value]) => `
    <div class="metric">
      <span>${label}</span>
      <strong>${value}</strong>
    </div>
  `).join("");
}

function renderDataQuality(payload) {
  const dataQuality = payload.dataQuality || {};
  const targetDistribution = dataQuality.target_distribution || {};
  const funded = Number(targetDistribution["1"] || 0);
  const notFunded = Number(targetDistribution["0"] || 0);
  const items = [
    ["Raw Rows", formatCount(dataQuality.raw_rows)],
    ["Unique Rows", formatCount(dataQuality.deduplicated_rows)],
    ["Duplicates Removed", formatCount(dataQuality.duplicates_removed)],
    ["Didanai / Tidak Didanai", `${formatCount(funded)} / ${formatCount(notFunded)}`],
    ["Clean Categories", formatCount(dataQuality.category_count_after_cleaning)],
    ["Token Types", formatCount(dataQuality.token_type_count_after_cleaning)]
  ];

  $("#dataQuality").innerHTML = items.map(([label, value]) => `
    <div class="quality-item">
      <span>${label}</span>
      <strong>${value}</strong>
    </div>
  `).join("");

  const notes = dataQuality.remaining_risks || [];
  $("#riskNotes").innerHTML = notes.length
    ? notes.map((note) => `<div class="risk-note">${note}</div>`).join("")
    : `<div class="risk-note">Tidak ada catatan risiko dari artifact aktif.</div>`;
}

function renderValidationTable(rows) {
  const metrics = [
    "model",
    "Threshold",
    "Accuracy",
    "F1_Macro",
    "Recall_Pending",
    "F1_Pending",
    "Recall_Funded",
    "F1_Funded",
    "AUC_ROC",
    "Selection_Score"
  ];
  const labels = {
    model: "Model",
    Threshold: "Threshold",
    Accuracy: "Accuracy",
    F1_Macro: "F1 Macro",
    Recall_Pending: "Recall Tidak Didanai",
    F1_Pending: "F1 Tidak Didanai",
    Recall_Funded: "Recall Didanai",
    F1_Funded: "F1 Didanai",
    AUC_ROC: "AUC",
    Selection_Score: "Selection"
  };

  $("#validationTable").innerHTML = `
    <thead>
      <tr>${metrics.map((metric) => `<th>${labels[metric]}</th>`).join("")}</tr>
    </thead>
    <tbody>
      ${(rows || []).map((row) => `
        <tr>
          ${metrics.map((metric) => {
            const value = metric === "model" ? row[metric] : formatMetric(row[metric]);
            return `<td>${value}</td>`;
          }).join("")}
        </tr>
      `).join("")}
    </tbody>
  `;
}

function renderFeatureLineage(rows) {
  const columns = ["ui_input", "source_column", "model_feature", "explanation"];
  const labels = {
    ui_input: "Input UI",
    source_column: "Kolom Asal",
    model_feature: "Fitur Model",
    explanation: "Keterangan"
  };

  $("#featureLineageTable").innerHTML = `
    <thead>
      <tr>${columns.map((column) => `<th>${labels[column]}</th>`).join("")}</tr>
    </thead>
    <tbody>
      ${(rows || []).map((row) => `
        <tr>
          ${columns.map((column) => `<td>${row[column] ?? "-"}</td>`).join("")}
        </tr>
      `).join("")}
    </tbody>
  `;
}

function renderImportance(items) {
  const max = Math.max(...(items || []).map((item) => Number(item.importance || 0)), 0.01);
  $("#importanceList").innerHTML = (items || []).map((item) => {
    const width = (Number(item.importance || 0) / max) * 100;
    const label = formatFeatureName(item.feature);
    return `
      <div class="importance-item">
        <strong>${label}</strong>
        <div class="bar"><span style="--value:${width}%"></span></div>
        <span>${Number(item.importance || 0).toFixed(3)}</span>
      </div>
    `;
  }).join("");
}

function renderFigures(figures) {
  $("#figureCount").textContent = `${figures.length} gambar`;
  $("#figureGrid").innerHTML = figures.map((figure) => `
    <article class="figure-card">
      <img src="${assetUrl(figure.url)}" alt="${figure.title}" loading="lazy" />
      <h3>${figure.title}</h3>
    </article>
  `).join("");
}

async function loadMetadata() {
  const health = await fetch(apiUrl("/api/health")).then((res) => res.json());
  const status = $("#healthStatus");
  status.textContent = health.ok ? "Artifacts ready" : "Artifacts missing";
  status.classList.toggle("ok", health.ok);
  status.classList.toggle("warn", !health.ok);

  const payload = await fetch(apiUrl("/api/metadata")).then((res) => res.json());
  state.figures = payload.figures || [];
  $("#topMeta").textContent = `${payload.metadata?.best_model_name || "Model"} | ${payload.metadata?.all_features?.length || 0} fields`;
  renderModelSummary(payload);
  renderDataQuality(payload);
  renderValidationTable(payload.validation || []);
  renderFeatureLineage(payload.featureLineage || []);
  renderImportance(payload.featureImportance || []);
  renderFigures(state.figures);

  if (payload.metadata?.best_model_name) {
    $("#modelName").textContent = payload.metadata.best_model_name;
  }
}

async function submitPrediction(event) {
  event.preventDefault();
  const payload = formPayload();
  const validationError = validatePredictionInput(payload);
  if (validationError) {
    renderPrediction({ ok: false, error: validationError });
    return;
  }

  const button = $(".primary-button");
  button.disabled = true;
  button.textContent = "Memproses";

  try {
    const response = await fetch(apiUrl("/api/predict"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const result = await response.json();
    renderPrediction(result);
  } catch (err) {
    renderPrediction({ ok: false, error: err.message });
  } finally {
    button.disabled = false;
    button.textContent = "Prediksi Pendanaan";
  }
}

function init() {
  $$(".tab").forEach((button) => {
    button.addEventListener("click", () => setActiveTab(button.dataset.tab));
  });
  $("#blockedCountrySearch").addEventListener("input", () => {
    state.countryDropdownOpen = true;
    renderCountrySelector();
  });
  $("#blockedCountrySearch").addEventListener("focus", openCountryDropdown);
  $("#blockedCountrySearch").addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      closeCountryDropdown();
      event.currentTarget.blur();
    }
  });
  $("#countryOptions").addEventListener("click", (event) => {
    const button = event.target.closest("[data-country]");
    if (!button) return;
    toggleBlockedCountry(button.dataset.country);
    $("#blockedCountrySearch").focus();
  });
  $("#selectedCountries").addEventListener("click", (event) => {
    const button = event.target.closest("[data-remove-country]");
    if (!button) return;
    removeBlockedCountry(button.dataset.removeCountry);
    $("#blockedCountrySearch").focus();
  });
  document.addEventListener("click", (event) => {
    if (!event.target.closest("#countrySelect")) {
      closeCountryDropdown();
    }
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && warmupTimer) {
      window.clearTimeout(warmupTimer);
      warmupTimer = null;
      return;
    }
    scheduleSessionWarmup(true);
  });
  $("#predictionForm").addEventListener("submit", submitPrediction);
  $("#fillSample").addEventListener("click", fillSample);
  $("#fillRisk").addEventListener("click", fillRiskSample);
  $("#fillCommonRestrictions").addEventListener("click", applyCommonRestrictions);
  $("#clearBlockedCountries").addEventListener("click", () => setBlockedCountries([]));
  renderCountrySelector();
  resetPredictionOutput();
  scheduleSessionWarmup(true);
  loadMetadata().catch((err) => {
    $("#healthStatus").textContent = "Metadata error";
    $("#healthStatus").classList.add("warn");
    console.error(err);
  });
}

init();
