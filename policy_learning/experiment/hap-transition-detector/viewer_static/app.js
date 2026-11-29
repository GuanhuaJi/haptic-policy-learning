"use strict";

const state = {
  index: null,
  domain: "haptic",
  episodes: [],
  episodeIndex: 0,
  prediction: null,
  animationFrame: null,
  loadToken: 0,
};

const $ = id => document.getElementById(id);
const elements = {
  domainTabs: $("domainTabs"),
  episodeSelect: $("episodeSelect"),
  previous: $("previousButton"),
  next: $("nextButton"),
  video: $("episodeVideo"),
  videoStatus: $("videoStatus"),
  episodeName: $("episodeName"),
  forceTime: $("forceTime"),
  probability: $("currentProbability"),
  phase: $("currentPhase"),
  chart: $("probabilityChart"),
  chartEmpty: $("chartEmpty"),
  modelBadge: $("modelBadge"),
};

async function api(url) {
  const response = await fetch(url);
  const body = await response.json().catch(() => ({error: response.statusText}));
  if (!response.ok) throw new Error(body.error || response.statusText);
  return body;
}

function episodeQuery(episode) {
  return new URLSearchParams({domain: state.domain, batch: episode.batch_id, episode: episode.episode_id});
}

function renderDomainTabs() {
  elements.domainTabs.replaceChildren(...["haptic", "nonhaptic"].map(domain => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = `domain-tab${domain === state.domain ? " active" : ""}`;
    const count = state.index.domains[domain].episode_count;
    button.textContent = `${domain === "haptic" ? "Haptic" : "Nonhaptic"} test (${count})`;
    button.addEventListener("click", () => activateDomain(domain));
    return button;
  }));
}

function renderEpisodeSelect() {
  elements.episodeSelect.replaceChildren(...state.episodes.map((episode, index) => {
    const option = document.createElement("option");
    option.value = String(index);
    option.textContent = `${episode.batch_id} / ${episode.episode_id} · error ${episode.transition_abs_error_sec.toFixed(2)} s`;
    return option;
  }));
  elements.episodeSelect.value = String(state.episodeIndex);
  elements.previous.disabled = state.episodeIndex <= 0;
  elements.next.disabled = state.episodeIndex >= state.episodes.length - 1;
}

async function activateDomain(domain) {
  if (domain === state.domain && state.prediction) return;
  state.domain = domain;
  state.episodes = state.index.domains[domain].episodes;
  state.episodeIndex = 0;
  renderDomainTabs();
  renderEpisodeSelect();
  await loadEpisode();
}

function stopAnimation() {
  if (state.animationFrame !== null) cancelAnimationFrame(state.animationFrame);
  state.animationFrame = null;
}

async function loadEpisode() {
  const token = ++state.loadToken;
  stopAnimation();
  elements.video.pause();
  elements.video.removeAttribute("src");
  elements.video.load();
  state.prediction = null;
  elements.videoStatus.hidden = false;
  elements.videoStatus.textContent = "Preparing held-out video and model output…";
  elements.chartEmpty.hidden = false;
  elements.chartEmpty.textContent = "Loading held-out prediction…";
  renderEpisodeSelect();
  const episode = state.episodes[state.episodeIndex];
  const query = episodeQuery(episode);
  try {
    const prediction = await api(`/api/prediction?${query}`);
    if (token !== state.loadToken) return;
    state.prediction = prediction;
    elements.episodeName.textContent = `${state.domain} · ${episode.batch_id} / ${episode.episode_id}`;
    elements.video.src = `/api/video?${query}`;
    elements.video.load();
    elements.chartEmpty.hidden = true;
    updateAtForceTime(prediction.time_sec[0]);
    drawChart(prediction.time_sec[0]);
  } catch (error) {
    if (token !== state.loadToken) return;
    elements.videoStatus.textContent = `Loading error: ${error.message}`;
    elements.chartEmpty.textContent = `Loading error: ${error.message}`;
  }
}

function prefetchNextVideo() {
  const next = state.episodes[state.episodeIndex + 1];
  if (!next) return;
  fetch(`/api/video?${episodeQuery(next)}`, {headers: {Range: "bytes=0-0"}}).catch(() => {});
}

function interpolate(time, values, target) {
  if (target <= time[0]) return values[0];
  const last = time.length - 1;
  if (target >= time[last]) return values[last];
  let low = 0, high = last;
  while (high - low > 1) {
    const middle = (low + high) >> 1;
    if (time[middle] <= target) low = middle;
    else high = middle;
  }
  const fraction = (target - time[low]) / (time[high] - time[low]);
  return values[low] + fraction * (values[high] - values[low]);
}

function currentForceTime() {
  if (!state.prediction) return 0;
  return elements.video.currentTime - state.prediction.video_force_offset_sec;
}

function updateAtForceTime(forceTime) {
  if (!state.prediction) return;
  const p = interpolate(state.prediction.time_sec, state.prediction.probability_mean, forceTime);
  elements.forceTime.textContent = `${forceTime.toFixed(2)} s`;
  elements.probability.textContent = p.toFixed(3);
  elements.phase.textContent = p >= state.prediction.threshold ? "rotation (1)" : "insertion (0)";
  elements.phase.style.color = p >= state.prediction.threshold ? "var(--red)" : "var(--green)";
}

function animationTick() {
  const forceTime = currentForceTime();
  updateAtForceTime(forceTime);
  drawChart(forceTime);
  if (!elements.video.paused && !elements.video.ended) {
    state.animationFrame = requestAnimationFrame(animationTick);
  } else {
    state.animationFrame = null;
  }
}

function resizeCanvas() {
  const canvas = elements.chart;
  const ratio = window.devicePixelRatio || 1;
  const width = Math.max(1, Math.floor(canvas.clientWidth * ratio));
  const height = Math.max(1, Math.floor(canvas.clientHeight * ratio));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  return ratio;
}

function drawChart(forceTime = currentForceTime()) {
  const data = state.prediction;
  if (!data) return;
  const ratio = resizeCanvas();
  const canvas = elements.chart;
  const context = canvas.getContext("2d");
  const width = canvas.width / ratio;
  const height = canvas.height / ratio;
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.clearRect(0, 0, width, height);

  const margin = {left: 56, right: 20, top: 15, bottom: 34};
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const time = data.time_sec;
  const start = time[0], end = time[time.length - 1];
  const x = value => margin.left + ((value - start) / (end - start)) * plotWidth;
  const y = value => margin.top + (1 - value) * plotHeight;

  context.strokeStyle = "#2b3c56";
  context.lineWidth = 1;
  context.fillStyle = "#8fa3be";
  context.font = "11px system-ui";
  context.textAlign = "right";
  context.textBaseline = "middle";
  for (let value = 0; value <= 1.0001; value += 0.25) {
    context.beginPath(); context.moveTo(margin.left, y(value)); context.lineTo(width - margin.right, y(value)); context.stroke();
    context.fillText(value.toFixed(2), margin.left - 8, y(value));
  }
  context.textAlign = "center";
  context.textBaseline = "top";
  const tickCount = Math.max(3, Math.min(8, Math.floor(plotWidth / 130)));
  for (let index = 0; index <= tickCount; index++) {
    const value = start + (index / tickCount) * (end - start);
    context.fillText(`${value.toFixed(1)} s`, x(value), height - margin.bottom + 8);
  }

  const nextIndex = time.findIndex(value => value > forceTime);
  const finalIndex = nextIndex < 0 ? time.length - 1 : Math.max(0, nextIndex - 1);
  if (forceTime >= start) {
    context.beginPath();
    for (let index = 0; index <= finalIndex; index++) {
      const px = x(time[index]), py = y(data.probability_max[index]);
      if (index === 0) context.moveTo(px, py); else context.lineTo(px, py);
    }
    for (let index = finalIndex; index >= 0; index--) context.lineTo(x(time[index]), y(data.probability_min[index]));
    context.closePath();
    context.fillStyle = "#55a7ff38";
    context.fill();

    context.beginPath();
    for (let index = 0; index <= finalIndex; index++) {
      const px = x(time[index]), py = y(data.probability_mean[index]);
      if (index === 0) context.moveTo(px, py); else context.lineTo(px, py);
    }
    context.strokeStyle = "#55a7ff";
    context.lineWidth = 2.2;
    context.stroke();
  }

  function vertical(value, color, label, dash) {
    const px = x(value);
    context.save();
    context.setLineDash(dash);
    context.strokeStyle = color;
    context.lineWidth = 1.8;
    context.beginPath(); context.moveTo(px, margin.top); context.lineTo(px, margin.top + plotHeight); context.stroke();
    context.setLineDash([]);
    context.fillStyle = color;
    context.font = "11px system-ui";
    context.textAlign = "center";
    context.textBaseline = "top";
    context.fillText(label, px, margin.top + 3);
    context.restore();
  }
  vertical(data.reviewed_transition_sec, "#44d37e", "GT", [6, 4]);
  vertical(data.predicted_transition_sec, "#ff6470", "predicted", [3, 3]);
  if (forceTime >= start && forceTime <= end) vertical(forceTime, "#ffd166", "now", []);

  context.save();
  context.setLineDash([2, 4]);
  context.strokeStyle = "#aab8cb";
  context.beginPath(); context.moveTo(margin.left, y(data.threshold)); context.lineTo(width - margin.right, y(data.threshold)); context.stroke();
  context.restore();
}

function seekFromChart(event) {
  if (!state.prediction || !Number.isFinite(elements.video.duration)) return;
  const rect = elements.chart.getBoundingClientRect();
  const marginLeft = 56, marginRight = 20;
  const fraction = Math.max(0, Math.min(1, (event.clientX - rect.left - marginLeft) / (rect.width - marginLeft - marginRight)));
  const time = state.prediction.time_sec;
  const forceTime = time[0] + fraction * (time[time.length - 1] - time[0]);
  elements.video.currentTime = Math.max(0, Math.min(elements.video.duration, forceTime + state.prediction.video_force_offset_sec));
  updateAtForceTime(forceTime);
  drawChart(forceTime);
}

elements.episodeSelect.addEventListener("change", () => {
  state.episodeIndex = Number(elements.episodeSelect.value);
  loadEpisode();
});
elements.previous.addEventListener("click", () => {
  if (state.episodeIndex > 0) { state.episodeIndex--; loadEpisode(); }
});
elements.next.addEventListener("click", () => {
  if (state.episodeIndex < state.episodes.length - 1) { state.episodeIndex++; loadEpisode(); }
});
elements.video.addEventListener("loadedmetadata", () => {
  elements.videoStatus.hidden = true;
  if (state.prediction) {
    elements.video.currentTime = Math.max(0, state.prediction.time_sec[0] + state.prediction.video_force_offset_sec);
    animationTick();
    prefetchNextVideo();
  }
});
elements.video.addEventListener("waiting", () => {
  elements.videoStatus.hidden = false;
  elements.videoStatus.textContent = "Buffering browser-compatible video…";
});
elements.video.addEventListener("playing", () => {
  elements.videoStatus.hidden = true;
  stopAnimation();
  state.animationFrame = requestAnimationFrame(animationTick);
});
elements.video.addEventListener("pause", animationTick);
elements.video.addEventListener("seeked", animationTick);
elements.video.addEventListener("ended", animationTick);
elements.chart.addEventListener("click", seekFromChart);
window.addEventListener("resize", () => drawChart());

async function initialize() {
  try {
    state.index = await api("/api/index");
    if (!state.index.test_only || state.index.split !== "test") throw new Error("Viewer index is not test-only");
    elements.modelBadge.textContent = `${state.index.parameter_count.toLocaleString()} parameters · ${state.index.seeds.length}-seed ensemble · 8:1:1 split`;
    state.episodes = state.index.domains[state.domain].episodes;
    renderDomainTabs();
    renderEpisodeSelect();
    await loadEpisode();
  } catch (error) {
    elements.videoStatus.textContent = `Initialization error: ${error.message}`;
    elements.chartEmpty.textContent = `Initialization error: ${error.message}`;
  }
}

initialize();
