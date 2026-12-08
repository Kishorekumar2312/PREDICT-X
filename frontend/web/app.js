/* PredictX Enterprise Web Application Controller */

const DEMO_MACHINES = [
  { machine_id: "M101", name: "CNC Milling Spindle A1", machine_type: "H", location: "Line A - Machining", status: "Excellent", health_score: 94.2, failure_probability: 0.02, rul_days: 72.0, air_temperature: 298.0, process_temperature: 308.1, rotational_speed: 1580, torque: 36.0, tool_wear: 45, vibration: 1.6, pressure: 6.6 },
  { machine_id: "M102", name: "CNC Lathe Drive A2", machine_type: "M", location: "Line A - Machining", status: "Good", health_score: 86.5, failure_probability: 0.05, rul_days: 54.0, air_temperature: 299.1, process_temperature: 309.5, rotational_speed: 1510, torque: 41.0, tool_wear: 90, vibration: 2.3, pressure: 6.3 },
  { machine_id: "M103", name: "Hydraulic Press B1", machine_type: "H", location: "Line B - Forming", status: "Warning", health_score: 68.4, failure_probability: 0.24, rul_days: 29.0, air_temperature: 300.2, process_temperature: 311.8, rotational_speed: 1410, torque: 49.0, tool_wear: 155, vibration: 3.8, pressure: 5.2 },
  { machine_id: "M104", name: "Heavy Stamping Press B2", machine_type: "H", location: "Line B - Forming", status: "Critical", health_score: 18.4, failure_probability: 0.96, rul_days: 13.0, air_temperature: 301.8, process_temperature: 315.4, rotational_speed: 1140, torque: 64.0, tool_wear: 218, vibration: 6.7, pressure: 3.5 },
  { machine_id: "M105", name: "Robotic Weld Arm C1", machine_type: "M", location: "Line C - Assembly", status: "Excellent", health_score: 92.8, failure_probability: 0.03, rul_days: 66.0, air_temperature: 298.4, process_temperature: 308.6, rotational_speed: 1560, torque: 38.0, tool_wear: 60, vibration: 1.9, pressure: 6.5 },
  { machine_id: "M106", name: "Conveyor Gearbox C2", machine_type: "L", location: "Line C - Assembly", status: "Warning", health_score: 61.2, failure_probability: 0.31, rul_days: 21.0, air_temperature: 299.8, process_temperature: 312.6, rotational_speed: 1340, torque: 53.0, tool_wear: 178, vibration: 4.5, pressure: 5.1 },
  { machine_id: "M108", name: "Chiller Pump D2", machine_type: "L", location: "Line D - Utilities", status: "Excellent", health_score: 96.5, failure_probability: 0.01, rul_days: 85.0, air_temperature: 297.8, process_temperature: 307.9, rotational_speed: 1610, torque: 34.0, tool_wear: 35, vibration: 1.4, pressure: 6.8 },
  { machine_id: "M109", name: "Turbofan Test Rig E1", machine_type: "H", location: "Line E - Propulsion", status: "Critical", health_score: 26.1, failure_probability: 0.89, rul_days: 11.0, air_temperature: 301.2, process_temperature: 314.8, rotational_speed: 1190, torque: 61.5, tool_wear: 206, vibration: 5.9, pressure: 4.1 }
];

const DEMO_TASKS = [
  { machine_id: "M104", priority: "Critical", issue: "High vibration (6.70 mm/s) & Pressure drop (3.50 bar)", recommendation: "Inspect bearings, check shaft alignment, and inspect hydraulic system for leaks.", scheduled_date: "2026-12-09", estimated_downtime_hours: 4.0 },
  { machine_id: "M109", priority: "Critical", issue: "High vibration (5.90 mm/s) & High temp (314.8 K)", recommendation: "Inspect bearings and check lubrication oil flow.", scheduled_date: "2026-12-09", estimated_downtime_hours: 3.5 },
  { machine_id: "M106", priority: "High", issue: "Elevated vibration (4.50 mm/s)", recommendation: "Inspect bearings and verify mounting bolt torque.", scheduled_date: "2026-12-11", estimated_downtime_hours: 2.5 },
  { machine_id: "M103", priority: "Medium", issue: "Moderate thermal & wear drift", recommendation: "Check lubrication pump pressure and inspect tool wear.", scheduled_date: "2026-12-13", estimated_downtime_hours: 1.5 }
];

const VIEW_META = {
  overview: ["Fleet Overview", "Real-time asset health monitoring, failure prediction, and Remaining Useful Life telemetry"],
  diagnostics: ["Diagnostics Lab", "Interactive fault simulator backed by Random Forest / XGBoost and TensorFlow Keras LSTM"],
  maintenance: ["Maintenance Plan", "Automated work-order priority queue and maintenance scheduling"],
  assistant: ["Manual AI Assistant", "Retrieval-Augmented Generation grounded strictly in uploaded OEM manuals"],
  analytics: ["Model Analytics", "Classifier benchmarks, LSTM RUL evaluation metrics, and EDA visualizations"],
  reports: ["Reports & Data", "Export executive PDF, CSV, and Excel reports or upload custom CSV datasets"]
};

const PRESETS = {
  healthy: { id: "M108", type: "L", air: 298.0, proc: 308.0, rpm: 1590, torque: 35.0, wear: 30, vib: 1.4, press: 6.8 },
  vibration: { id: "M102", type: "M", air: 299.0, proc: 309.5, rpm: 1500, torque: 42.0, wear: 110, vib: 7.6, press: 6.3 },
  thermal: { id: "M101", type: "H", air: 302.5, proc: 318.0, rpm: 1480, torque: 45.0, wear: 120, vib: 2.4, press: 6.2 },
  pressure: { id: "M103", type: "H", air: 299.5, proc: 309.5, rpm: 1490, torque: 44.0, wear: 100, vib: 2.5, press: 3.1 },
  critical: { id: "M104", type: "H", air: 301.8, proc: 315.4, rpm: 1140, torque: 64.0, wear: 218, vib: 6.7, press: 3.5 }
};

const state = {
  apiBase: localStorage.getItem("predictx_api_base") || "",
  apiConnected: false,
  machines: [],
  tasks: [],
  selectedMachineId: "M104",
  tierFilter: "ALL",
  maintPriority: "ALL",
  searchQuery: "",
  chartSeries: "vib_press",
  telemetryChart: null,
  modelChart: null,
  currentHistory: []
};

function apiUrl(path) {
  const base = state.apiBase.trim().replace(/\/+$/, "");
  if (base) return `${base}${path}`;
  if (window.location.protocol === "http:" || window.location.protocol === "https:") {
    return path;
  }
  return `http://localhost:8000${path}`;
}

function tierColor(score) {
  if (score >= 90) return { label: "Excellent", hex: "#16a34a" };
  if (score >= 75) return { label: "Good", hex: "#2563eb" };
  if (score >= 50) return { label: "Warning", hex: "#d97706" };
  return { label: "Critical", hex: "#dc2626" };
}

function setGauge(arcId, scoreId, tierId, score) {
  const arc = document.getElementById(arcId);
  const scoreEl = document.getElementById(scoreId);
  const tierEl = document.getElementById(tierId);
  if (!arc || !scoreEl || !tierEl) return;

  const clamped = Math.max(0, Math.min(100, Number(score) || 0));
  const totalLen = 276.46;
  const offset = totalLen * (1 - clamped / 100);
  const { label, hex } = tierColor(clamped);

  arc.style.strokeDashoffset = offset.toFixed(1);
  arc.style.stroke = hex;
  scoreEl.textContent = clamped.toFixed(1);
  tierEl.textContent = label.toUpperCase();
  tierEl.style.color = hex;
}

async function fetchJson(path, options = {}) {
  const res = await fetch(apiUrl(path), options);
  if (!res.ok) {
    const msg = await res.text();
    throw new Error(msg || `HTTP ${res.status}`);
  }
  return res.json();
}

async function initData() {
  const dot = document.getElementById("apiStatusDot");
  const statusText = document.getElementById("apiStatusText");
  const metaText = document.getElementById("apiModelMeta");

  try {
    const health = await fetchJson("/api/health");
    state.apiConnected = true;
    dot.classList.remove("warn");
    statusText.textContent = "API Connected";
    metaText.textContent = `${health.classifier_name || "Classifier"} + Keras LSTM`;

    const [machines, tasks] = await Promise.all([
      fetchJson("/api/machines"),
      fetchJson("/api/maintenance/calendar")
    ]);
    state.machines = machines;
    state.tasks = tasks;
  } catch (err) {
    state.apiConnected = false;
    dot.classList.add("warn");
    statusText.textContent = "Demo Preview Mode";
    metaText.textContent = "Connect FastAPI in Settings";
    state.machines = DEMO_MACHINES;
    state.tasks = DEMO_TASKS;
  }

  if (!state.machines.some(m => m.machine_id === state.selectedMachineId) && state.machines.length) {
    state.selectedMachineId = state.machines[0].machine_id;
  }

  populateScopeSelect();
  renderOverview();
  renderMaintenance();
  loadSpotlightHistory(state.selectedMachineId);
  loadAnalyticsAndManuals();
}

function filteredMachines() {
  return state.machines.filter(m => {
    const matchesTier = state.tierFilter === "ALL" || m.status === state.tierFilter;
    const q = state.searchQuery.toLowerCase();
    const matchesSearch = !q ||
      m.machine_id.toLowerCase().includes(q) ||
      m.name.toLowerCase().includes(q) ||
      m.location.toLowerCase().includes(q);
    return matchesTier && matchesSearch;
  });
}

function renderOverview() {
  const list = filteredMachines();
  const total = list.length;
  const avgHealth = total ? (list.reduce((a, b) => a + b.health_score, 0) / total).toFixed(1) : "0.0";
  const critical = list.filter(m => m.health_score < 50).length;
  const highRisk = list.filter(m => m.failure_probability >= 0.5).length;
  const avgRul = total ? (list.reduce((a, b) => a + b.rul_days, 0) / total).toFixed(1) : "0.0";

  const kpis = [
    { label: "Monitored Assets", val: total, sub: "Active shop-floor units", color: "#1d4ed8" },
    { label: "Fleet Health Index", val: `${avgHealth}`, sub: "Composite score (0–100)", color: "#0284c7" },
    { label: "Critical Alerts", val: critical, sub: "Assets below 50 health", color: "#dc2626" },
    { label: "High Failure Risk", val: highRisk, sub: "Failure probability ≥ 50%", color: "#d97706" },
    { label: "Mean Fleet RUL", val: `${avgRul} d`, sub: "LSTM remaining life avg", color: "#16a34a" }
  ];

  document.getElementById("overviewKpis").innerHTML = kpis.map(k => `
    <div class="kpi-card" style="--kpi-color:${k.color}">
      <div class="kpi-label">${k.label}</div>
      <div class="kpi-val">${k.val}</div>
      <div class="kpi-sub">${k.sub}</div>
    </div>
  `).join("");

  document.getElementById("registryCountBadge").textContent = `${total} Units`;

  const tbody = document.getElementById("fleetTableBody");
  if (!list.length) {
    tbody.innerHTML = `<tr><td colspan="7" style="text-align:center;color:var(--text-muted);padding:24px;">No machines match the active filter.</td></tr>`;
  } else {
    tbody.innerHTML = list.map(m => {
      const t = tierColor(m.health_score);
      const riskPct = (m.failure_probability * 100).toFixed(1);
      const riskCol = m.failure_probability >= 0.5 ? "#dc2626" : m.failure_probability >= 0.2 ? "#d97706" : "#16a34a";
      const selectedCls = m.machine_id === state.selectedMachineId ? "selected-row" : "";
      return `
        <tr class="${selectedCls}" data-id="${m.machine_id}">
          <td><strong>${m.machine_id}</strong><div style="font-size:0.75rem;color:var(--text-muted)">${m.name}</div></td>
          <td>${m.location}</td>
          <td><span class="badge badge-${m.status}">${m.status}</span></td>
          <td>
            <div class="prog-wrap">
              <div class="prog-bar"><div class="prog-fill" style="width:${m.health_score}%;background:${t.hex}"></div></div>
              <span>${m.health_score.toFixed(1)}</span>
            </div>
          </td>
          <td>
            <div class="prog-wrap">
              <div class="prog-bar"><div class="prog-fill" style="width:${Math.min(100, riskPct)}%;background:${riskCol}"></div></div>
              <span>${riskPct}%</span>
            </div>
          </td>
          <td><strong>${m.rul_days.toFixed(1)} d</strong></td>
          <td>${m.vibration.toFixed(2)} mm/s</td>
        </tr>
      `;
    }).join("");

    tbody.querySelectorAll("tr[data-id]").forEach(tr => {
      tr.addEventListener("click", () => {
        state.selectedMachineId = tr.dataset.id;
        renderOverview();
        loadSpotlightHistory(state.selectedMachineId);
      });
    });
  }

  renderSpotlightCard();
}

function renderSpotlightCard() {
  const m = state.machines.find(x => x.machine_id === state.selectedMachineId) || state.machines[0];
  if (!m) return;
  document.getElementById("spotlightSubtitle").textContent = `${m.machine_id} · ${m.name} (${m.location})`;
  setGauge("spotlightGaugeArc", "spotlightScore", "spotlightTier", m.health_score);
  document.getElementById("spotlightSensors").innerHTML = `
    <div class="sensor-cell"><span>RUL Estimate</span><strong>${m.rul_days.toFixed(1)} Days</strong></div>
    <div class="sensor-cell"><span>Failure Prob</span><strong>${(m.failure_probability * 100).toFixed(1)}%</strong></div>
    <div class="sensor-cell"><span>Vibration</span><strong>${m.vibration.toFixed(2)} mm/s</strong></div>
    <div class="sensor-cell"><span>Process Temp</span><strong>${m.process_temperature.toFixed(1)} K</strong></div>
    <div class="sensor-cell"><span>Pressure</span><strong>${m.pressure.toFixed(2)} bar</strong></div>
    <div class="sensor-cell"><span>Speed</span><strong>${Math.round(m.rotational_speed)} rpm</strong></div>
  `;
}

async function loadSpotlightHistory(machineId) {
  document.getElementById("telemetryChartTitle").textContent = `24-Hour Sensor Telemetry — ${machineId}`;
  if (state.apiConnected) {
    try {
      const data = await fetchJson(`/api/machines/${machineId}/history`);
      state.currentHistory = data.readings || [];
    } catch {
      state.currentHistory = [];
    }
  } else {
    const m = state.machines.find(x => x.machine_id === machineId) || DEMO_MACHINES[0];
    state.currentHistory = Array.from({ length: 12 }, (_, idx) => ({
      timestamp: `${String(idx * 2).padStart(2, "0")}:00`,
      vibration: Number((m.vibration - (11 - idx) * 0.08 + (Math.random() - 0.5) * 0.2).toFixed(2)),
      pressure: Number((m.pressure + (11 - idx) * 0.04 + (Math.random() - 0.5) * 0.1).toFixed(2)),
      process_temperature: Number((m.process_temperature - (11 - idx) * 0.1).toFixed(1)),
      air_temperature: Number((m.air_temperature + (Math.random() - 0.5) * 0.3).toFixed(1)),
      rotational_speed: Math.round(m.rotational_speed + (11 - idx) * 6),
      torque: Number((m.torque - (11 - idx) * 0.2).toFixed(1))
    }));
  }
  drawTelemetryChart();
}

function drawTelemetryChart() {
  const ctx = document.getElementById("telemetryChart");
  if (!ctx || !window.Chart) return;
  if (state.telemetryChart) state.telemetryChart.destroy();

  const labels = state.currentHistory.map((r, i) => {
    if (!r.timestamp) return `T-${12 - i}`;
    const d = new Date(r.timestamp);
    return isNaN(d.getTime()) ? r.timestamp : d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  });

  const seriesCfg = {
    vib_press: [
      { label: "Vibration (mm/s)", data: state.currentHistory.map(r => r.vibration), color: "#dc2626" },
      { label: "Pressure (bar)", data: state.currentHistory.map(r => r.pressure), color: "#0284c7" }
    ],
    thermal: [
      { label: "Process Temp (K)", data: state.currentHistory.map(r => r.process_temperature), color: "#ea580c" },
      { label: "Air Temp (K)", data: state.currentHistory.map(r => r.air_temperature), color: "#2563eb" }
    ],
    rpm_torque: [
      { label: "Speed (rpm)", data: state.currentHistory.map(r => r.rotational_speed), color: "#1d4ed8" },
      { label: "Torque (Nm)", data: state.currentHistory.map(r => r.torque), color: "#16a34a" }
    ]
  }[state.chartSeries];

  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
  const gridCol = isDark ? "rgba(148,163,184,0.14)" : "rgba(148,163,184,0.22)";
  const textCol = isDark ? "#cbd5e1" : "#475569";

  state.telemetryChart = new Chart(ctx, {
    type: "line",
    data: {
      labels,
      datasets: seriesCfg.map(s => ({
        label: s.label,
        data: s.data,
        borderColor: s.color,
        backgroundColor: `${s.color}20`,
        fill: true,
        tension: 0.34,
        borderWidth: 2.2,
        pointRadius: 3
      }))
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: textCol } } },
      scales: {
        x: { grid: { color: gridCol }, ticks: { color: textCol } },
        y: { grid: { color: gridCol }, ticks: { color: textCol } }
      }
    }
  });
}

/* Diagnostics Lab */
function applyPreset(key) {
  const p = PRESETS[key];
  if (!p) return;
  document.getElementById("simMachineId").value = p.id;
  document.getElementById("simType").value = p.type;
  document.getElementById("simAirTemp").value = p.air;
  document.getElementById("simProcTemp").value = p.proc;
  document.getElementById("simRpm").value = p.rpm;
  document.getElementById("simTorque").value = p.torque;
  document.getElementById("simWear").value = p.wear;
  document.getElementById("simVib").value = p.vib;
  document.getElementById("simPress").value = p.press;
  syncSliderLabels();
}

function syncSliderLabels() {
  document.getElementById("valAirTemp").textContent = document.getElementById("simAirTemp").value;
  document.getElementById("valProcTemp").textContent = document.getElementById("simProcTemp").value;
  document.getElementById("valRpm").textContent = document.getElementById("simRpm").value;
  document.getElementById("valTorque").textContent = document.getElementById("simTorque").value;
  document.getElementById("valWear").textContent = document.getElementById("simWear").value;
  document.getElementById("valVib").textContent = document.getElementById("simVib").value;
  document.getElementById("valPress").textContent = document.getElementById("simPress").value;
}

async function runDiagnostics() {
  const payload = {
    machine_id: document.getElementById("simMachineId").value || "M104",
    machine_type: document.getElementById("simType").value,
    air_temperature: Number(document.getElementById("simAirTemp").value),
    process_temperature: Number(document.getElementById("simProcTemp").value),
    rotational_speed: Number(document.getElementById("simRpm").value),
    torque: Number(document.getElementById("simTorque").value),
    tool_wear: Number(document.getElementById("simWear").value),
    vibration: Number(document.getElementById("simVib").value),
    pressure: Number(document.getElementById("simPress").value)
  };

  let failRes, rulRes, healthRes, maintRes;
  if (state.apiConnected) {
    [failRes, rulRes, healthRes, maintRes] = await Promise.all([
      fetchJson("/api/predict/failure", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) }),
      fetchJson("/api/predict/rul", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ machine_id: payload.machine_id, current_reading: payload }) }),
      fetchJson("/api/health-score", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) }),
      fetchJson("/api/maintenance/recommend", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) })
    ]);
  } else {
    const isFail = payload.vibration > 5 || payload.process_temperature > 314 || payload.pressure < 4.2 || payload.rotational_speed < 1150;
    const prob = isFail ? 0.91 : 0.04;
    const rul = isFail ? 12.5 : 74.0;
    const score = isFail ? 24.5 : 94.0;
    const t = tierColor(score);
    failRes = { failure_prediction: isFail ? "Yes" : "No", failure_probability: prob };
    rulRes = { remaining_useful_life_days: rul };
    healthRes = { health_score: score, category: t.label, color: t.hex };
    maintRes = {
      overall_priority: isFail ? "Critical" : "Low",
      scheduled_date: "2026-12-09",
      recommendations: isFail
        ? [{ severity: "Critical", subsystem: "Bearings / Hydraulic", trigger: "Threshold breach", action: "Inspect bearings, lubrication, and hydraulic lines.", estimated_downtime_hours: 3.5, recommended_within_days: 1 }]
        : [{ severity: "Low", subsystem: "General", trigger: "Nominal envelope", action: "Continue routine monitoring.", estimated_downtime_hours: 0.5, recommended_within_days: 30 }]
    };
  }

  document.getElementById("diagResultKpis").innerHTML = `
    <div class="kpi-card" style="--kpi-color:${failRes.failure_prediction === "Yes" ? "#dc2626" : "#16a34a"}">
      <div class="kpi-label">Failure Prediction</div>
      <div class="kpi-val">${failRes.failure_prediction}</div>
      <div class="kpi-sub">Prob: ${(failRes.failure_probability * 100).toFixed(1)}%</div>
    </div>
    <div class="kpi-card" style="--kpi-color:#0284c7">
      <div class="kpi-label">Remaining Useful Life</div>
      <div class="kpi-val">${rulRes.remaining_useful_life_days} d</div>
      <div class="kpi-sub">TensorFlow/Keras LSTM</div>
    </div>
    <div class="kpi-card" style="--kpi-color:${healthRes.color}">
      <div class="kpi-label">Health Score</div>
      <div class="kpi-val">${healthRes.health_score}</div>
      <div class="kpi-sub">Tier: ${healthRes.category}</div>
    </div>
    <div class="kpi-card" style="--kpi-color:#1d4ed8">
      <div class="kpi-label">Target Service Date</div>
      <div class="kpi-val" style="font-size:1.25rem">${maintRes.scheduled_date}</div>
      <div class="kpi-sub">Priority: ${maintRes.overall_priority}</div>
    </div>
  `;

  setGauge("diagGaugeArc", "diagGaugeScore", "diagGaugeTier", healthRes.health_score);
  document.getElementById("diagActionCount").textContent = `${maintRes.recommendations.length} Actions`;
  document.getElementById("diagRecommendationsList").innerHTML = maintRes.recommendations.map(rec => {
    const col = { Critical: "#dc2626", High: "#ea580c", Medium: "#d97706", Low: "#16a34a" }[rec.severity] || "#2563eb";
    return `
      <div class="action-card" style="border-left-color:${col}">
        <div class="action-top">
          <div><span class="badge badge-${rec.severity}">${rec.severity}</span> <strong>${rec.subsystem}</strong></div>
          <span class="panel-sub">SLA ${rec.recommended_within_days}d · ${rec.estimated_downtime_hours}h</span>
        </div>
        <div class="action-trigger">Trigger: ${rec.trigger}</div>
        <div class="action-text">${rec.action}</div>
      </div>
    `;
  }).join("");
}

/* Maintenance Calendar */
function renderMaintenance() {
  const all = state.tasks;
  const crit = all.filter(t => t.priority === "Critical").length;
  const high = all.filter(t => t.priority === "High").length;
  const med = all.filter(t => t.priority === "Medium").length;
  const hrs = all.reduce((a, b) => a + (b.estimated_downtime_hours || 0), 0).toFixed(1);

  document.getElementById("maintKpis").innerHTML = `
    <div class="kpi-card" style="--kpi-color:#dc2626"><div class="kpi-label">Critical Orders</div><div class="kpi-val">${crit}</div><div class="kpi-sub">Immediate dispatch</div></div>
    <div class="kpi-card" style="--kpi-color:#ea580c"><div class="kpi-label">High Priority</div><div class="kpi-val">${high}</div><div class="kpi-sub">1–3 day window</div></div>
    <div class="kpi-card" style="--kpi-color:#d97706"><div class="kpi-label">Medium Priority</div><div class="kpi-val">${med}</div><div class="kpi-sub">Scheduled check</div></div>
    <div class="kpi-card" style="--kpi-color:#1d4ed8"><div class="kpi-label">Planned Downtime</div><div class="kpi-val">${hrs} h</div><div class="kpi-sub">Service capacity</div></div>
  `;

  const rows = state.maintPriority === "ALL" ? all : all.filter(t => t.priority === state.maintPriority);
  document.getElementById("maintTableBody").innerHTML = rows.map(t => `
    <tr>
      <td><strong>${t.machine_id}</strong></td>
      <td><span class="badge badge-${t.priority}">${t.priority}</span></td>
      <td>${t.issue}</td>
      <td>${t.recommendation}</td>
      <td>${t.scheduled_date}</td>
      <td>${t.estimated_downtime_hours} hrs</td>
    </tr>
  `).join("");
}

/* Analytics, Manuals, Reports */
async function loadAnalyticsAndManuals() {
  if (!state.apiConnected) {
    document.getElementById("indexedManualsList").innerHTML = `<li>cnc_spindle_maintenance_manual.txt</li><li>hydraulic_press_manual.txt</li>`;
    return;
  }

  try {
    const manualsRes = await fetchJson("/api/rag/manuals");
    document.getElementById("indexedManualsList").innerHTML = (manualsRes.manuals || [])
      .map(m => `<li>${m}</li>`).join("") || "<li>No manuals indexed yet</li>";
  } catch {}

  try {
    const metrics = await fetchJson("/api/models/metrics");
    const best = metrics.best_classifier;
    const stats = metrics.models[best] || {};
    const lstm = metrics.lstm_metrics || {};

    document.getElementById("analyticsKpis").innerHTML = `
      <div class="kpi-card" style="--kpi-color:#1d4ed8"><div class="kpi-label">Selected Classifier</div><div class="kpi-val" style="font-size:1.25rem">${best}</div><div class="kpi-sub">F1 Score: ${(stats.f1_score || 0).toFixed(4)}</div></div>
      <div class="kpi-card" style="--kpi-color:#16a34a"><div class="kpi-label">ROC AUC / Accuracy</div><div class="kpi-val">${(stats.roc_auc || 0).toFixed(4)}</div><div class="kpi-sub">Accuracy: ${(stats.accuracy || 0).toFixed(4)}</div></div>
      <div class="kpi-card" style="--kpi-color:#0284c7"><div class="kpi-label">LSTM RUL RMSE</div><div class="kpi-val">${(lstm.rmse || 0).toFixed(2)} d</div><div class="kpi-sub">MAE: ${(lstm.mae || 0).toFixed(2)} days</div></div>
      <div class="kpi-card" style="--kpi-color:#6366f1"><div class="kpi-label">LSTM R² Score</div><div class="kpi-val">${(lstm.r2_score || 0).toFixed(4)}</div><div class="kpi-sub">Seq length: ${lstm.sequence_length || 15}</div></div>
    `;

    document.getElementById("modelMetricsBody").innerHTML = Object.entries(metrics.models).map(([name, m]) => `
      <tr>
        <td><strong>${name}</strong></td>
        <td>${m.accuracy.toFixed(4)}</td>
        <td>${m.precision.toFixed(4)}</td>
        <td>${m.recall.toFixed(4)}</td>
        <td>${m.f1_score.toFixed(4)}</td>
        <td>${m.roc_auc.toFixed(4)}</td>
      </tr>
    `).join("");

    drawModelBenchmark(metrics.models);

    const edaRes = await fetchJson("/api/eda/charts");
    document.getElementById("edaGallery").innerHTML = (edaRes.charts || []).map(c => `
      <div class="eda-card">
        <img src="${apiUrl(`/api/eda/charts/${c}`)}" alt="${c}" loading="lazy" />
        <span>${c.replace(".png", "").replaceAll("_", " ").toUpperCase()}</span>
      </div>
    `).join("");
  } catch {}
}

function drawModelBenchmark(models) {
  const ctx = document.getElementById("modelBenchmarkChart");
  if (!ctx || !window.Chart) return;
  if (state.modelChart) state.modelChart.destroy();

  const names = Object.keys(models);
  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
  const textCol = isDark ? "#cbd5e1" : "#475569";
  const gridCol = isDark ? "rgba(148,163,184,0.14)" : "rgba(148,163,184,0.22)";

  state.modelChart = new Chart(ctx, {
    type: "bar",
    data: {
      labels: names,
      datasets: [
        { label: "Accuracy", data: names.map(n => models[n].accuracy), backgroundColor: "#1d4ed8" },
        { label: "F1 Score", data: names.map(n => models[n].f1_score), backgroundColor: "#16a34a" },
        { label: "ROC AUC", data: names.map(n => models[n].roc_auc), backgroundColor: "#0284c7" }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: textCol } } },
      scales: {
        x: { grid: { color: gridCol }, ticks: { color: textCol } },
        y: { min: 0.9, max: 1.0, grid: { color: gridCol }, ticks: { color: textCol } }
      }
    }
  });
}

async function askRag(question) {
  const thread = document.getElementById("chatThread");
  if (thread.querySelector(".chat-empty")) thread.innerHTML = "";

  const qDiv = document.createElement("div");
  qDiv.className = "chat-msg-q";
  qDiv.textContent = question;
  thread.appendChild(qDiv);

  const aDiv = document.createElement("div");
  aDiv.className = "chat-msg-a";
  aDiv.textContent = "Searching uploaded manuals...";
  thread.appendChild(aDiv);
  thread.scrollTop = thread.scrollHeight;

  try {
    let resp;
    if (state.apiConnected) {
      resp = await fetchJson("/api/rag/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, top_k: 4 })
      });
    } else {
      const q = question.toLowerCase();
      if (q.includes("vibration")) {
        resp = { found_in_manuals: true, answer: "Based on cnc_spindle_maintenance_manual.txt: High vibration (>4.5 mm/s) is caused by worn spindle bearings, rotor imbalance, loose mounting bolts, or shaft misalignment.", sources: [{ source: "cnc_spindle_maintenance_manual.txt", chunk_id: 1, relevance_score: 0.89 }] };
      } else {
        resp = { found_in_manuals: false, answer: "I couldn't find this information in the uploaded manuals.", sources: [] };
      }
    }

    const badge = resp.found_in_manuals
      ? `<span class="badge badge-Excellent">GROUNDED IN MANUALS</span>`
      : `<span class="badge badge-Warning">NOT FOUND IN MANUALS</span>`;

    const cites = (resp.sources || []).length
      ? `<div class="chat-sources"><strong>Sources:</strong> ${resp.sources.map(s => `${s.source} (Chunk ${s.chunk_id})`).join(" · ")}</div>`
      : "";

    aDiv.innerHTML = `<div style="margin-bottom:6px">${badge}</div><div>${resp.answer.replace(/\n/g, "<br/>")}</div>${cites}`;
  } catch (err) {
    aDiv.textContent = `Error: ${err.message}`;
  }
  thread.scrollTop = thread.scrollHeight;
}

function populateScopeSelect() {
  const sel = document.getElementById("reportScopeSelect");
  sel.innerHTML = `<option value="">All Fleet Assets</option>` +
    state.machines.map(m => `<option value="${m.machine_id}">${m.machine_id} — ${m.name}</option>`).join("");
}

async function generateReport(format, machineId = "") {
  const msg = document.getElementById("reportStatusMsg");
  if (!state.apiConnected) {
    alert("Connect to the FastAPI backend to export PDF, CSV, or Excel files.");
    return;
  }
  if (msg) msg.textContent = `Generating ${format.toUpperCase()} report...`;
  const resp = await fetchJson("/api/reports/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ format, machine_id: machineId || null })
  });
  if (msg) msg.textContent = `Ready: ${resp.filename}`;
  window.open(apiUrl(resp.download_url), "_blank");
}

function switchView(viewId) {
  document.querySelectorAll(".nav-item").forEach(b => b.classList.toggle("active", b.dataset.view === viewId));
  document.querySelectorAll(".view").forEach(v => v.classList.toggle("active", v.id === `view-${viewId}`));
  const [title, sub] = VIEW_META[viewId];
  document.getElementById("pageTitle").textContent = title;
  document.getElementById("pageSubtitle").textContent = sub;
  document.getElementById("sidebar").classList.remove("open");
}

/* Event Bindings */
document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".nav-item").forEach(btn => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });

  document.getElementById("mobileMenuBtn").addEventListener("click", () => {
    document.getElementById("sidebar").classList.toggle("open");
  });

  document.getElementById("globalSearch").addEventListener("input", e => {
    state.searchQuery = e.target.value;
    renderOverview();
  });

  document.querySelectorAll("#tierFilterPills .pill").forEach(p => {
    p.addEventListener("click", () => {
      document.querySelectorAll("#tierFilterPills .pill").forEach(x => x.classList.remove("active"));
      p.classList.add("active");
      state.tierFilter = p.dataset.tier;
      renderOverview();
    });
  });

  document.querySelectorAll("#chartSeriesTabs .pill").forEach(p => {
    p.addEventListener("click", () => {
      document.querySelectorAll("#chartSeriesTabs .pill").forEach(x => x.classList.remove("active"));
      p.classList.add("active");
      state.chartSeries = p.dataset.series;
      drawTelemetryChart();
    });
  });

  document.querySelectorAll("#presetButtons .pill").forEach(p => {
    p.addEventListener("click", () => {
      document.querySelectorAll("#presetButtons .pill").forEach(x => x.classList.remove("active"));
      p.classList.add("active");
      applyPreset(p.dataset.preset);
      runDiagnostics();
    });
  });

  ["simAirTemp", "simProcTemp", "simRpm", "simTorque", "simWear", "simVib", "simPress"].forEach(id => {
    document.getElementById(id).addEventListener("input", syncSliderLabels);
  });

  document.getElementById("runDiagnosticsBtn").addEventListener("click", runDiagnostics);
  document.getElementById("simulateSelectedBtn").addEventListener("click", () => {
    const m = state.machines.find(x => x.machine_id === state.selectedMachineId);
    if (m) {
      document.getElementById("simMachineId").value = m.machine_id;
      document.getElementById("simType").value = m.machine_type;
      document.getElementById("simAirTemp").value = m.air_temperature;
      document.getElementById("simProcTemp").value = m.process_temperature;
      document.getElementById("simRpm").value = m.rotational_speed;
      document.getElementById("simTorque").value = m.torque;
      document.getElementById("simWear").value = m.tool_wear;
      document.getElementById("simVib").value = m.vibration;
      document.getElementById("simPress").value = m.pressure;
      syncSliderLabels();
      switchView("diagnostics");
      runDiagnostics();
    }
  });

  document.querySelectorAll("#maintPriorityFilter .pill").forEach(p => {
    p.addEventListener("click", () => {
      document.querySelectorAll("#maintPriorityFilter .pill").forEach(x => x.classList.remove("active"));
      p.classList.add("active");
      state.maintPriority = p.dataset.priority;
      renderMaintenance();
    });
  });

  document.getElementById("chatForm").addEventListener("submit", e => {
    e.preventDefault();
    const input = document.getElementById("chatInput");
    const q = input.value.trim();
    if (!q) return;
    input.value = "";
    askRag(q);
  });

  document.querySelectorAll(".sample-q-btn").forEach(b => {
    b.addEventListener("click", () => {
      switchView("assistant");
      askRag(b.dataset.q);
    });
  });

  document.getElementById("uploadManualBtn").addEventListener("click", async () => {
    const file = document.getElementById("manualFileInput").files[0];
    const msg = document.getElementById("manualUploadMsg");
    if (!file) { msg.textContent = "Please choose a PDF, DOCX, or TXT file."; return; }
    const fd = new FormData();
    fd.append("file", file);
    msg.textContent = `Uploading & indexing ${file.name}...`;
    try {
      const res = await fetchJson("/api/rag/upload-manual", { method: "POST", body: fd });
      msg.textContent = `Indexed ${res.filename} (${res.chunks_indexed} chunks).`;
      loadAnalyticsAndManuals();
    } catch (err) {
      msg.textContent = `Upload failed: ${err.message}`;
    }
  });

  document.getElementById("generateReportBtn").addEventListener("click", () => {
    const fmt = document.getElementById("reportFormatSelect").value;
    const scope = document.getElementById("reportScopeSelect").value;
    generateReport(fmt, scope);
  });

  document.getElementById("quickPdfBtn").addEventListener("click", () => generateReport("pdf", ""));
  document.getElementById("quickRefreshBtn").addEventListener("click", initData);

  document.getElementById("uploadDatasetBtn").addEventListener("click", async () => {
    const file = document.getElementById("datasetFileInput").files[0];
    const msg = document.getElementById("datasetUploadMsg");
    if (!file) { msg.textContent = "Please select a CSV file."; return; }
    const fd = new FormData();
    fd.append("file", file);
    msg.textContent = "Uploading dataset & retraining classifiers...";
    try {
      await fetchJson("/api/dataset/upload", { method: "POST", body: fd });
      const res = await fetchJson("/api/models/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ retrain_lstm: false, epochs: 10 })
      });
      msg.textContent = `Retrained! Best classifier: ${res.best_classifier}`;
      loadAnalyticsAndManuals();
    } catch (err) {
      msg.textContent = `Error: ${err.message}`;
    }
  });

  document.getElementById("retrainModelsBtn").addEventListener("click", async () => {
    const btn = document.getElementById("retrainModelsBtn");
    btn.textContent = "Training...";
    btn.disabled = true;
    try {
      await fetchJson("/api/models/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ retrain_lstm: true, epochs: 10 })
      });
      await loadAnalyticsAndManuals();
    } finally {
      btn.textContent = "Retrain All Models";
      btn.disabled = false;
    }
  });

  // Theme toggle
  const themeBtn = document.getElementById("themeToggleBtn");
  themeBtn.addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    themeBtn.textContent = next === "dark" ? "Switch to Light Mode" : "Switch to Dark Mode";
    drawTelemetryChart();
  });

  // Backend URL Modal
  const modal = document.getElementById("apiModal");
  document.getElementById("openApiSettingsBtn").addEventListener("click", () => {
    document.getElementById("backendUrlInput").value = state.apiBase;
    modal.classList.add("open");
  });
  document.getElementById("closeApiModalBtn").addEventListener("click", () => modal.classList.remove("open"));
  document.getElementById("saveBackendUrlBtn").addEventListener("click", () => {
    state.apiBase = document.getElementById("backendUrlInput").value.trim();
    localStorage.setItem("predictx_api_base", state.apiBase);
    modal.classList.remove("open");
    initData();
  });
  document.getElementById("resetBackendUrlBtn").addEventListener("click", () => {
    state.apiBase = "";
    localStorage.removeItem("predictx_api_base");
    document.getElementById("backendUrlInput").value = "";
    modal.classList.remove("open");
    initData();
  });

  initData();
  runDiagnostics();
});
