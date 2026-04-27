const apiBase = window.location.origin;
const wsProtocol = window.location.protocol === "https:" ? "wss:" : "ws:";
const wsBase = `${wsProtocol}//${window.location.host}`;

const state = {
  liveSocket: null,
  lastStepIndex: 0,
  currentPayload: null,
  currentSequence: null,
  currentScenario: "normal",
  fleetRows: [],
  whatIfAdjustments: {},
  featureCount: 87,
  chatHistory: [],
};

const sequenceInput = document.getElementById("sequence");
const roleInput = document.getElementById("role");
const subsetInput = document.getElementById("subset");
const unitIdInput = document.getElementById("unit-id");
const intervalInput = document.getElementById("interval-ms");
const runButton = document.getElementById("run-btn");
const startLiveButton = document.getElementById("start-live-btn");
const stopLiveButton = document.getElementById("stop-live-btn");
const pauseLiveButton = document.getElementById("pause-live-btn");
const resumeLiveButton = document.getElementById("resume-live-btn");
const refreshFleetButton = document.getElementById("refresh-fleet-btn");
const loadTopRiskButton = document.getElementById("load-top-risk-btn");
const applyWhatIfButton = document.getElementById("apply-whatif-btn");
const resetWhatIfButton = document.getElementById("reset-whatif-btn");
const exportAuditButton = document.getElementById("export-audit-btn");
const exportPdfButton = document.getElementById("export-pdf-btn");
const streamStatus = document.getElementById("stream-status");
const streamMeta = document.getElementById("stream-meta");
const truthMeta = document.getElementById("truth-meta");
const eventLog = document.getElementById("event-log");
const sliderContainer = document.getElementById("slider-container");
const whatIfSummary = document.getElementById("whatif-summary");
const scenarioRow = document.getElementById("scenario-row");
const counterfactualText = document.getElementById("counterfactual-text");
const explanationText = document.getElementById("explanation-text");
const chatLog = document.getElementById("chat-log");
const chatQuestionInput = document.getElementById("chat-question");
const chatSendButton = document.getElementById("chat-send-btn");
const chatClearButton = document.getElementById("chat-clear-btn");

const riskScoreEl = document.getElementById("risk-score");
const rulEl = document.getElementById("rul");
const priorityEl = document.getElementById("priority");
const cycleEl = document.getElementById("cycle-value");
const riskStdEl = document.getElementById("risk-std");
const rulStdEl = document.getElementById("rul-std");
const riskBandEl = document.getElementById("risk-band");
const rulBandEl = document.getElementById("rul-band");
const anomalyScoreEl = document.getElementById("anomaly-score");
const anomalyProbabilityEl = document.getElementById("anomaly-probability");
const anomalyThresholdEl = document.getElementById("anomaly-threshold");
const digitalTwinStatusEl = document.getElementById("digital-twin-status");
const costNowEl = document.getElementById("cost-now");
const costDeferEl = document.getElementById("cost-defer");
const costSavingsEl = document.getElementById("cost-savings");
const costActionEl = document.getElementById("cost-action");
const costSummaryEl = document.getElementById("cost-summary");

function buildSyntheticSequence(featureCount) {
  return Array.from({ length: 30 }, (_, t) =>
    Array.from({ length: featureCount }, (_, f) =>
      Number((Math.sin((t + 1) / 4.8 + f * 0.19) + Math.cos((f + 2) / 7.3) * 0.35 + t * 0.02).toFixed(5))
    )
  );
}

const featureChart = new Chart(document.getElementById("feature-chart"), {
  type: "bar",
  data: {
    labels: [],
    datasets: [
      {
        label: "Feature importance",
        data: [],
        borderRadius: 12,
        backgroundColor: ["#ff9f43", "#ffc168", "#38d39f", "#84d8ff", "#ffd166"],
      },
    ],
  },
  options: {
    responsive: true,
    plugins: { legend: { display: false } },
    scales: {
      x: { ticks: { color: "#91a6bd" }, grid: { display: false } },
      y: { ticks: { color: "#91a6bd" }, grid: { color: "rgba(145,166,189,0.10)" } },
    },
  },
});

const trendChart = new Chart(document.getElementById("trend-chart"), {
  type: "line",
  data: {
    labels: [],
    datasets: [
      {
        label: "Risk",
        data: [],
        borderColor: "#ff9f43",
        backgroundColor: "rgba(255,159,67,0.14)",
        tension: 0.3,
        fill: true,
        yAxisID: "riskAxis",
      },
      {
        label: "RUL",
        data: [],
        borderColor: "#38d39f",
        backgroundColor: "rgba(56,211,159,0.10)",
        tension: 0.3,
        fill: true,
        yAxisID: "rulAxis",
      },
    ],
  },
  options: {
    responsive: true,
    plugins: { legend: { labels: { color: "#91a6bd" } } },
    scales: {
      x: { ticks: { color: "#91a6bd" }, grid: { color: "rgba(145,166,189,0.08)" } },
      riskAxis: {
        type: "linear",
        position: "left",
        min: 0,
        max: 1,
        ticks: { color: "#91a6bd" },
        grid: { color: "rgba(145,166,189,0.08)" },
      },
      rulAxis: {
        type: "linear",
        position: "right",
        ticks: { color: "#91a6bd" },
        grid: { drawOnChartArea: false },
      },
    },
  },
});

function resetTrendChart() {
  trendChart.data.labels = [];
  trendChart.data.datasets[0].data = [];
  trendChart.data.datasets[1].data = [];
  trendChart.update();
}

function appendTrendPoint(cycle, risk, rul) {
  trendChart.data.labels.push(cycle);
  trendChart.data.datasets[0].data.push(risk);
  trendChart.data.datasets[1].data.push(rul);
  if (trendChart.data.labels.length > 40) {
    trendChart.data.labels.shift();
    trendChart.data.datasets[0].data.shift();
    trendChart.data.datasets[1].data.shift();
  }
  trendChart.update();
}

function addEventLine(text) {
  const current = eventLog.textContent === "Waiting for live replay..." ? "" : eventLog.textContent;
  eventLog.textContent = `${text}\n${current}`.trim();
}

function priorityClass(priority) {
  return `priority-${String(priority || "").toLowerCase()}`;
}

function round(value, digits = 2) {
  return Number(value || 0).toFixed(digits);
}

function currency(value) {
  return new Intl.NumberFormat("en-IN", {
    style: "currency",
    currency: "INR",
    maximumFractionDigits: 0,
  }).format(Number(value || 0));
}

function renderFleetTable(rows) {
  const tbody = document.getElementById("fleet-table-body");
  tbody.innerHTML = rows
    .map(
      (row) => `
        <tr data-unit="${row.unit_id}">
          <td>${row.unit_id}</td>
          <td>${row.cycle}</td>
          <td>${round(row.risk_score)}</td>
          <td>${round(row.rul_prediction, 0)}</td>
          <td class="${priorityClass(row.priority)}">${row.priority}</td>
        </tr>
      `
    )
    .join("");

  Array.from(tbody.querySelectorAll("tr")).forEach((row) => {
    row.addEventListener("click", () => {
      unitIdInput.value = row.dataset.unit;
      startLiveReplay(true);
    });
  });
}

function drawGraph(payload) {
  const graph = payload || { nodes: [], edges: [] };
  const svg = d3.select("#graph");
  svg.selectAll("*").remove();

  if (!graph.nodes?.length) {
    svg
      .append("text")
      .attr("x", 20)
      .attr("y", 40)
      .attr("fill", "#91a6bd")
      .text("No propagation graph available yet.");
    return;
  }

  const width = svg.node().clientWidth || 500;
  const height = 330;

  const simulation = d3
    .forceSimulation(graph.nodes.map((node) => ({ ...node })))
    .force("link", d3.forceLink(graph.edges.map((edge) => ({ ...edge }))).id((d) => d.id).distance(110))
    .force("charge", d3.forceManyBody().strength(-360))
    .force("center", d3.forceCenter(width / 2, height / 2));

  const defs = svg.append("defs");
  defs
    .append("marker")
    .attr("id", "arrow")
    .attr("viewBox", "0 -5 10 10")
    .attr("refX", 18)
    .attr("refY", 0)
    .attr("markerWidth", 6)
    .attr("markerHeight", 6)
    .attr("orient", "auto")
    .append("path")
    .attr("fill", "#91a6bd")
    .attr("d", "M0,-5L10,0L0,5");

  const link = svg
    .append("g")
    .selectAll("line")
    .data(simulation.force("link").links())
    .join("line")
    .attr("stroke", "rgba(145,166,189,0.45)")
    .attr("stroke-width", (d) => 1 + d.probability * 3)
    .attr("marker-end", "url(#arrow)");

  const node = svg.append("g").selectAll("g").data(simulation.nodes()).join("g");

  node
    .append("circle")
    .attr("r", 24)
    .attr("fill", (d) => d3.interpolateTurbo(Math.max(0.1, d.risk_score || 0.1)))
    .attr("stroke", "#ffffff")
    .attr("stroke-opacity", 0.24);

  node
    .append("text")
    .text((d) => d.id)
    .attr("fill", "#09121f")
    .attr("text-anchor", "middle")
    .attr("dy", 4)
    .attr("font-weight", 700)
    .attr("font-size", 10);

  simulation.on("tick", () => {
    link
      .attr("x1", (d) => d.source.x)
      .attr("y1", (d) => d.source.y)
      .attr("x2", (d) => d.target.x)
      .attr("y2", (d) => d.target.y);
    node.attr("transform", (d) => `translate(${d.x},${d.y})`);
  });
}

function updateUncertainty(uncertainty = {}) {
  riskStdEl.textContent = round(uncertainty.risk_std);
  rulStdEl.textContent = round(uncertainty.rul_std);
  riskBandEl.textContent = `P10 ${round(uncertainty.risk_p10)} / P90 ${round(uncertainty.risk_p90)}`;
  rulBandEl.textContent = `P10 ${round(uncertainty.rul_p10, 0)} / P90 ${round(uncertainty.rul_p90, 0)}`;
}

function updateDigitalTwin(digitalTwin = {}) {
  anomalyScoreEl.textContent = round(digitalTwin.anomaly_score, 4);
  anomalyProbabilityEl.textContent = round(digitalTwin.anomaly_probability);
  anomalyThresholdEl.textContent = `Threshold ${round(digitalTwin.threshold, 4)}`;
  digitalTwinStatusEl.textContent = digitalTwin.status || "Twin not initialized yet.";
}

function updateCosts(costAssessment = {}) {
  costNowEl.textContent = currency(costAssessment.immediate_maintenance_cost);
  costDeferEl.textContent = currency(costAssessment.defer_cost);
  costSavingsEl.textContent = currency(costAssessment.savings_if_maintained_now);
  costActionEl.textContent = costAssessment.recommendation || "-";
  costSummaryEl.textContent = costAssessment.narrative || "Run a replay or manual analysis to estimate maintenance economics.";
}

function renderChat() {
  if (!state.chatHistory.length) {
    chatLog.innerHTML = `<div class="chat-msg ai">Hello. I am your Engine Health Co-Pilot. Ask me anything about the data.</div>`;
    return;
  }

  chatLog.innerHTML = state.chatHistory
    .map(
      (message) => {
        const isUser = message.role !== "Engine Copilot";
        return `<div class="chat-msg ${isUser ? 'user' : 'ai'}">${message.text}</div>`;
      }
    )
    .join("");
  chatLog.scrollTop = chatLog.scrollHeight;
}

function renderWhatIfSliders(payload) {
  const topFeatures = payload?.prediction?.top_features?.slice(0, 3) || [];
  if (!topFeatures.length) {
    sliderContainer.innerHTML = '<div class="footer-note">No adjustable drivers are available yet.</div>';
    return;
  }

  const existing = { ...state.whatIfAdjustments };
  sliderContainer.innerHTML = topFeatures
    .map((item) => {
      const current = existing[item.feature] ?? 0;
      const percent = Math.round(current * 100);
      return `
        <div class="slider-item">
          <div class="slider-head">
            <strong>${item.feature}</strong>
            <span class="slider-value" data-feature-value="${item.feature}">${percent > 0 ? "+" : ""}${percent}%</span>
          </div>
          <input type="range" min="-30" max="30" step="1" value="${percent}" data-feature-slider="${item.feature}" />
        </div>
      `;
    })
    .join("");

  Array.from(sliderContainer.querySelectorAll("[data-feature-slider]")).forEach((slider) => {
    slider.addEventListener("input", () => {
      const feature = slider.dataset.featureSlider;
      const delta = Number(slider.value) / 100;
      state.whatIfAdjustments[feature] = delta;
      const valueEl = sliderContainer.querySelector(`[data-feature-value="${feature}"]`);
      if (valueEl) {
        valueEl.textContent = `${delta > 0 ? "+" : ""}${Math.round(delta * 100)}%`;
      }
    });
  });
}

function refreshSequenceTextarea() {
  if (state.currentSequence) {
    sequenceInput.value = JSON.stringify(state.currentSequence, null, 2);
  }
}

function updateUi(payload) {
  state.currentPayload = payload;
  state.currentSequence = payload.sequence || state.currentSequence;
  refreshSequenceTextarea();

  riskScoreEl.textContent = round(payload.prediction?.risk_score);
  
  if (payload.prediction?.risk_score > 0.8) {
    riskScoreEl.classList.add("critical-glow");
  } else {
    riskScoreEl.classList.remove("critical-glow");
  }

  rulEl.textContent = round(payload.prediction?.rul_prediction, 0);
  priorityEl.textContent = payload.decision?.priority || "-";
  counterfactualText.textContent = payload.counterfactual?.message || "No counterfactual output available.";
  explanationText.textContent = payload.explanation || "No explanation available.";

  featureChart.data.labels = (payload.prediction?.top_features || []).slice(0, 5).map((item) => item.feature);
  featureChart.data.datasets[0].data = (payload.prediction?.top_features || []).slice(0, 5).map((item) => item.importance);
  featureChart.update();

  updateUncertainty(payload.uncertainty);
  updateDigitalTwin(payload.digital_twin);
  updateCosts(payload.cost_assessment);
  renderWhatIfSliders(payload);
  drawGraph(payload.propagation?.graph);

  if (payload.stream) {
    cycleEl.textContent = payload.stream.cycle;
    streamMeta.textContent = `Subset ${payload.stream.subset} | Unit ${payload.stream.unit_id} | Cycle ${payload.stream.cycle} | Scenario ${payload.stream.scenario}`;
    truthMeta.textContent = `Ground truth RUL: ${round(payload.stream.true_rul, 0)} | True failure label: ${payload.stream.true_failure}`;
    state.lastStepIndex = (payload.stream.step_index || 0) + 1;
    appendTrendPoint(payload.stream.cycle, payload.prediction.risk_score, payload.prediction.rul_prediction);
  } else {
    cycleEl.textContent = "-";
    truthMeta.textContent = "Manual mode active. Ground truth is unavailable for custom input.";
  }
}

async function postJson(path, body) {
  const response = await fetch(`${apiBase}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || `Request failed for ${path}`);
  }
  return response.json();
}

async function fetchHealth() {
  const response = await fetch(`${apiBase}/health`);
  const health = await response.json();
  state.featureCount = Number(health.feature_count || 87);
  if (!state.currentSequence) {
    state.currentSequence = buildSyntheticSequence(state.featureCount);
    refreshSequenceTextarea();
  }
}

async function fetchFleetOverview() {
  streamStatus.textContent = "Refreshing fleet overview...";
  const response = await fetch(
    `${apiBase}/live/fleet?subset=${encodeURIComponent(subsetInput.value)}&split=test&limit=12&scenario=${encodeURIComponent(state.currentScenario)}`
  );
  const payload = await response.json();
  state.fleetRows = payload.rows || [];
  renderFleetTable(state.fleetRows);
  streamStatus.textContent = "Fleet overview ready";
}

async function runManualAnalysis() {
  let sequence;
  try {
    sequence = JSON.parse(sequenceInput.value);
  } catch (error) {
    window.alert("Sequence input must be valid JSON.");
    return;
  }
  resetTrendChart();
  const payload = await postJson("/decision", { sequence, role: roleInput.value });
  addEventLine(`Manual analysis completed for role ${roleInput.value}.`);
  updateUi(payload);
}

function stopLiveReplay(message = "Live stream idle") {
  if (state.liveSocket) {
    state.liveSocket.close();
    state.liveSocket = null;
  }
  streamStatus.textContent = message;
}

function startLiveReplay(resetToStart = true) {
  stopLiveReplay("Connecting live replay...");
  if (resetToStart) {
    state.lastStepIndex = 0;
    resetTrendChart();
    eventLog.textContent = "Waiting for live replay...";
  }

  const params = new URLSearchParams({
    subset: subsetInput.value,
    split: "test",
    role: roleInput.value,
    interval_ms: intervalInput.value || "800",
    scenario: state.currentScenario,
    start_index: String(state.lastStepIndex),
  });
  if (unitIdInput.value) {
    params.set("unit_id", unitIdInput.value);
  }

  state.liveSocket = new WebSocket(`${wsBase}/ws/live/replay?${params.toString()}`);
  state.liveSocket.onmessage = (event) => {
    const payload = JSON.parse(event.data);
    if (payload.type === "meta") {
      streamStatus.textContent = `Live replay running: ${payload.subset} unit ${payload.unit_id}`;
      streamMeta.textContent = `Subset ${payload.subset} | Unit ${payload.unit_id} | ${payload.window_count} windows | Scenario ${payload.scenario}`;
      addEventLine(`Replay started for ${payload.subset} unit ${payload.unit_id}.`);
      return;
    }
    if (payload.type === "complete") {
      streamStatus.textContent = `Replay complete for unit ${payload.unit_id}`;
      addEventLine(`Replay complete for unit ${payload.unit_id}.`);
      return;
    }
    if (payload.type === "error") {
      streamStatus.textContent = `Replay error: ${payload.message}`;
      addEventLine(`Replay error: ${payload.message}`);
      return;
    }

    if (payload.prediction?.risk_score > 0.8) {
      addEventLine(`Cycle ${payload.stream.cycle}: critical risk detected for unit ${payload.stream.unit_id}.`);
    }
    updateUi(payload);
  };
  state.liveSocket.onclose = () => {
    if (streamStatus.textContent === "Connecting live replay...") {
      streamStatus.textContent = "Live stream closed";
    }
  };
}

function pauseReplay() {
  stopLiveReplay(`Replay paused at step ${state.lastStepIndex}`);
}

function resumeReplay() {
  startLiveReplay(false);
}

function setScenario(scenario) {
  state.currentScenario = scenario;
  Array.from(document.querySelectorAll(".scenario-pill")).forEach((pill) => {
    pill.classList.toggle("active", pill.dataset.scenario === scenario);
  });
  streamStatus.textContent = `Scenario set to ${scenario}`;
  fetchFleetOverview().catch(() => {
    streamStatus.textContent = "Scenario updated, fleet refresh failed";
  });
}

async function loadTopRiskUnit() {
  if (!state.fleetRows.length) {
    await fetchFleetOverview();
  }
  if (state.fleetRows.length) {
    unitIdInput.value = state.fleetRows[0].unit_id;
    startLiveReplay(true);
  }
}

async function applyWhatIf() {
  const sequence = state.currentSequence || JSON.parse(sequenceInput.value);
  if (!sequence) {
    window.alert("Run manual analysis or live replay first.");
    return;
  }

  const adjustments = Object.fromEntries(
    Object.entries(state.whatIfAdjustments).filter(([, value]) => Number(value) !== 0)
  );

  const payload = await postJson("/whatif", {
    sequence,
    role: roleInput.value,
    adjustments,
  });

  state.currentSequence = payload.sequence;
  updateUi({
    ...payload.adjusted,
    sequence: payload.sequence,
  });

  const riskDelta = payload.delta?.risk_score || 0;
  const rulDelta = payload.delta?.rul_prediction || 0;
  whatIfSummary.textContent = `What-if applied. Risk ${riskDelta >= 0 ? "increased" : "decreased"} by ${round(Math.abs(riskDelta))} and RUL ${rulDelta >= 0 ? "increased" : "decreased"} by ${round(Math.abs(rulDelta), 0)}.`;
  addEventLine(`What-if simulation executed with ${Object.keys(adjustments).length || 0} adjusted features.`);
}

async function askEngineCopilot() {
  const question = chatQuestionInput.value.trim();
  if (!question) return;

  if (!state.currentSequence) {
    state.chatHistory.push({ role: "Engine Copilot", text: "⚠️ Please start a Replay or click 'Load Broken Engine' first so I have engine data to analyze!" });
    renderChat();
    return;
  }

  state.chatHistory.push({ role: "Engineer", text: question });
  renderChat();
  chatQuestionInput.value = "";

  try {
    const payload = await postJson("/chat", {
      sequence: state.currentSequence,
      role: roleInput.value,
      question,
      unit_id: unitIdInput.value ? Number(unitIdInput.value) : null,
      cycle: state.currentPayload?.stream?.cycle || null,
      subset: subsetInput.value,
      split: "test",
    });
    state.chatHistory.push({ role: "Engine Copilot", text: payload.answer });
  } catch (err) {
    state.chatHistory.push({ role: "Engine Copilot", text: `⚠️ Co-Pilot error: ${err.message}` });
  }
  renderChat();
}

function clearChat() {
  state.chatHistory = [];
  renderChat();
}

function resetWhatIfSliders() {
  state.whatIfAdjustments = {};
  Array.from(sliderContainer.querySelectorAll("[data-feature-slider]")).forEach((slider) => {
    slider.value = 0;
    const feature = slider.dataset.featureSlider;
    const valueEl = sliderContainer.querySelector(`[data-feature-value="${feature}"]`);
    if (valueEl) {
      valueEl.textContent = "0%";
    }
  });
  whatIfSummary.textContent = "Sliders reset. Current prediction remains unchanged until you apply a new what-if.";
}

function downloadJson(filename, data) {
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}

function exportPdfReport() {
  if (!state.currentPayload) {
    window.alert("Run a live replay or manual analysis first.");
    return;
  }
  const { jsPDF } = window.jspdf;
  const doc = new jsPDF();
  const payload = state.currentPayload;
  const topFeatures = (payload.prediction?.top_features || [])
    .slice(0, 5)
    .map((item) => `${item.feature}: ${round(item.importance)}`)
    .join(", ");

  let y = 18;
  const addLine = (text, gap = 8) => {
    const lines = doc.splitTextToSize(text, 180);
    doc.text(lines, 14, y);
    y += gap + lines.length * 5;
  };

  doc.setFont("helvetica", "bold");
  doc.setFontSize(16);
  doc.text("AeroXAI Decision Report", 14, y);
  y += 10;
  doc.setFont("helvetica", "normal");
  doc.setFontSize(11);
  addLine(`Generated: ${new Date().toLocaleString()}`);
  addLine(`Risk score: ${round(payload.prediction?.risk_score)} | Predicted RUL: ${round(payload.prediction?.rul_prediction, 0)} | Priority: ${payload.decision?.priority || "-"}`);
  addLine(`Recommendation: ${payload.decision?.recommendation || "Not available"}`);
  addLine(`Risk uncertainty: std ${round(payload.uncertainty?.risk_std)} | P10 ${round(payload.uncertainty?.risk_p10)} | P90 ${round(payload.uncertainty?.risk_p90)}`);
  addLine(`RUL uncertainty: std ${round(payload.uncertainty?.rul_std)} | P10 ${round(payload.uncertainty?.rul_p10, 0)} | P90 ${round(payload.uncertainty?.rul_p90, 0)}`);
  addLine(`Digital twin: ${payload.digital_twin?.status || "Unavailable"} | anomaly score ${round(payload.digital_twin?.anomaly_score, 4)} | novelty ${round(payload.digital_twin?.anomaly_probability)}`);
  addLine(`Maintenance economics: fix now ${currency(payload.cost_assessment?.immediate_maintenance_cost)} | defer ${currency(payload.cost_assessment?.defer_cost)} | recommendation ${payload.cost_assessment?.recommendation || "-"}`);
  addLine(`Top drivers: ${topFeatures || "Not available"}`);
  addLine(`Counterfactual: ${payload.counterfactual?.message || "Not available"}`);
  addLine(`Explanation: ${payload.explanation || "Not available"}`);
  addLine(`Cascade nodes: ${(payload.audit?.cascade_nodes || []).join(", ") || "Not available"}`);
  addLine(`Evidence hash: ${payload.audit?.evidence_hash || "Not available"}`);
  doc.save("aeroxai-report.pdf");
}

scenarioRow.addEventListener("click", (event) => {
  const pill = event.target.closest(".scenario-pill");
  if (!pill) {
    return;
  }
  setScenario(pill.dataset.scenario);
});

runButton.addEventListener("click", () => runManualAnalysis().catch((error) => window.alert(error.message)));
startLiveButton.addEventListener("click", () => startLiveReplay(true));
stopLiveButton.addEventListener("click", () => stopLiveReplay());
pauseLiveButton.addEventListener("click", pauseReplay);
resumeLiveButton.addEventListener("click", resumeReplay);
refreshFleetButton.addEventListener("click", () => fetchFleetOverview().catch((error) => window.alert(error.message)));
loadTopRiskButton.addEventListener("click", () => loadTopRiskUnit().catch((error) => window.alert(error.message)));
applyWhatIfButton.addEventListener("click", () => applyWhatIf().catch((error) => window.alert(error.message)));
resetWhatIfButton.addEventListener("click", resetWhatIfSliders);
exportAuditButton.addEventListener("click", () => {
  if (!state.currentPayload?.audit) {
    window.alert("No audit payload is available yet.");
    return;
  }
  downloadJson("aeroxai-audit.json", state.currentPayload.audit);
});
exportPdfButton.addEventListener("click", exportPdfReport);
chatSendButton.addEventListener("click", () => askEngineCopilot().catch((error) => window.alert(error.message)));
chatClearButton.addEventListener("click", clearChat);
subsetInput.addEventListener("change", () => {
  unitIdInput.value = "";
  fetchFleetOverview().catch(() => {});
});

async function initialize() {
  await fetchHealth();
  await fetchFleetOverview();
  renderWhatIfSliders();
  drawGraph();
  updateDigitalTwin();
  updateCosts();
  renderChat();
  whatIfSummary.textContent = "Run a manual analysis or live replay to activate the sliders.";
}

initialize().catch((error) => {
  streamStatus.textContent = "Frontend initialization failed";
  streamMeta.textContent = error.message;
});
