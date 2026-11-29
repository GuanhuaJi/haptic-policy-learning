"use strict";

const state = {
  batches: [], activeBatch: null, episodesByBatch: {}, activeEpisode: null,
  force: null, split: 0, dirty: false, loadingToken: 0,
  videoSeekFrame: null,
  videoTrackingFrame: null,
  syncingVideoFromBoundary: false,
  prefetchedVideos: new Set(),
};

const $ = (id) => document.getElementById(id);
const els = {
  tabs: $("batchTabs"), list: $("episodeList"), summary: $("listSummary"),
  outcomeFilter: $("outcomeFilter"), annotationFilter: $("annotationFilter"), sort: $("sortOrder"),
  empty: $("emptyState"), annotator: $("annotator"), title: $("episodeTitle"),
  outcomeBadge: $("outcomeBadge"), annotationBadge: $("annotationBadge"), saveState: $("saveState"),
  canvas: $("forceChart"), tooltip: $("tooltip"), slider: $("splitSlider"), number: $("splitNumber"),
  details: $("splitDetails"), save: $("saveButton"), prev: $("prevButton"), next: $("nextButton"),
  video: $("episodeVideo"), videoWrap: $("videoWrap"), videoStatus: $("videoStatus"), useVideoTime: $("useVideoTime"),
};

async function api(url, options = {}) {
  const response = await fetch(url, options);
  const body = await response.json().catch(() => ({error: response.statusText}));
  if (!response.ok) throw new Error(body.error || response.statusText);
  return body;
}

function setSaveState(text, kind = "") {
  els.saveState.textContent = text;
  els.saveState.className = `save-state ${kind}`;
}

function markDirty() {
  state.dirty = true;
  setSaveState("Unsaved changes", "dirty");
}

function renderTabs() {
  els.tabs.replaceChildren(...state.batches.map(batch => {
    const button = document.createElement("button");
    button.className = `batch-tab${batch.batch_id === state.activeBatch ? " active" : ""}`;
    button.innerHTML = `${batch.batch_id}<small>${batch.annotated_count}/${batch.episode_count} annotated</small>`;
    button.addEventListener("click", () => activateBatch(batch.batch_id));
    return button;
  }));
}

function visibleEpisodes() {
  let episodes = [...(state.episodesByBatch[state.activeBatch] || [])];
  const outcome = els.outcomeFilter.value;
  const annotation = els.annotationFilter.value;
  if (outcome !== "all") episodes = episodes.filter(ep => ep.outcome === outcome);
  if (annotation === "annotated" || annotation === "unannotated") {
    episodes = episodes.filter(ep => ep.annotated === (annotation === "annotated"));
  } else if (annotation === "needs-review") {
    episodes = episodes.filter(ep => ep.review_status === "needs_review");
  } else if (annotation === "reviewed") {
    episodes = episodes.filter(ep => ep.review_status === "reviewed");
  }
  const numeric = ep => Number(ep.episode_id.slice(8));
  const order = els.sort.value;
  episodes.sort((a, b) => {
    if (order === "episode-desc") return numeric(b) - numeric(a);
    if (order === "success-first" || order === "fail-first") {
      const preferred = order === "success-first" ? "success" : "fail";
      const outcomeOrder = Number(b.outcome === preferred) - Number(a.outcome === preferred);
      return outcomeOrder || numeric(a) - numeric(b);
    }
    if (order === "review-first") {
      return Number(b.review_status === "needs_review") - Number(a.review_status === "needs_review") || numeric(a) - numeric(b);
    }
    if (order === "confidence-asc") {
      const confidenceA = a.confidence ?? 2;
      const confidenceB = b.confidence ?? 2;
      return confidenceA - confidenceB || numeric(a) - numeric(b);
    }
    return numeric(a) - numeric(b);
  });
  return episodes;
}

function renderEpisodeList() {
  const all = state.episodesByBatch[state.activeBatch] || [];
  const episodes = visibleEpisodes();
  els.summary.textContent = `${episodes.length} / ${all.length} episodes`;
  els.list.replaceChildren(...episodes.map(ep => {
    const button = document.createElement("button");
    button.className = `episode-item${ep.episode_id === state.activeEpisode ? " active" : ""}`;
    const dot = document.createElement("span");
    dot.className = `dot${ep.review_status === "needs_review" ? " auto" : ep.annotated ? " annotated" : ""}`;
    const name = document.createElement("span");
    name.className = "name";
    name.textContent = ep.episode_id;
    const outcome = document.createElement("span");
    outcome.className = `outcome ${ep.outcome}`;
    outcome.textContent = ep.outcome;
    button.append(dot, name, outcome);
    button.addEventListener("click", () => openEpisode(ep.episode_id));
    return button;
  }));
  updateNavigation();
}

async function activateBatch(batchId) {
  if (state.activeBatch === batchId) return;
  if (state.dirty && !window.confirm("You have unsaved changes. Discard them and switch batches?")) return;
  state.activeBatch = batchId;
  state.activeEpisode = null;
  state.force = null;
  els.annotator.hidden = true;
  els.empty.hidden = false;
  els.empty.textContent = "Loading…";
  renderTabs();
  try {
    if (!state.episodesByBatch[batchId]) {
      state.episodesByBatch[batchId] = (await api(`/api/episodes?batch=${encodeURIComponent(batchId)}`)).episodes;
    }
    els.empty.textContent = "Select an episode";
    renderEpisodeList();
  } catch (error) {
    els.empty.textContent = `Error: ${error.message}`;
  }
}

async function openEpisode(episodeId) {
  if (state.activeEpisode && state.activeEpisode !== episodeId && state.dirty &&
      !window.confirm("You have unsaved changes. Discard them and open another episode?")) return;
  const token = ++state.loadingToken;
  state.activeEpisode = episodeId;
  state.dirty = false;
  els.empty.hidden = false;
  els.empty.textContent = "Loading force data…";
  els.annotator.hidden = true;
  renderEpisodeList();
  setSaveState("Loading…");
  try {
    const data = await api(`/api/force?batch=${encodeURIComponent(state.activeBatch)}&episode=${encodeURIComponent(episodeId)}`);
    if (token !== state.loadingToken) return;
    state.force = data;
    state.split = data.annotation?.split_row_index ?? Math.floor(data.sample_count / 2);
    els.slider.max = data.sample_count;
    els.number.max = data.sample_count;
    syncSplitControls(false);
    const ep = currentEpisode();
    els.title.textContent = `${state.activeBatch} / ${episodeId}`;
    els.outcomeBadge.textContent = ep.outcome;
    els.outcomeBadge.className = `badge ${ep.outcome}`;
    updateAnnotationBadge(data.annotation);
    els.empty.hidden = true;
    els.annotator.hidden = false;
    loadEpisodeVideo(data);
    setSaveState(data.annotation ? `Saved ${formatDate(data.annotation.updated_at)}` : "Not annotated");
    requestAnimationFrame(drawChart);
    updateNavigation();
  } catch (error) {
    if (token !== state.loadingToken) return;
    els.empty.hidden = false;
    els.empty.textContent = `Loading error: ${error.message}`;
    setSaveState("Loading error", "error");
  }
}

function currentEpisode() {
  return (state.episodesByBatch[state.activeBatch] || []).find(ep => ep.episode_id === state.activeEpisode);
}

function formatDate(value) {
  if (!value) return "";
  return new Date(value).toLocaleString("en-GB", {hour12: false});
}

function updateAnnotationBadge(annotation) {
  if (!annotation) {
    els.annotationBadge.textContent = "Not annotated";
    els.annotationBadge.style.color = "var(--muted)";
  } else if (annotation.review_status === "needs_review") {
    const confidence = annotation.confidence == null ? "" : ` · ${Math.round(annotation.confidence * 100)}% confidence`;
    els.annotationBadge.textContent = `Auto · Review needed${confidence}`;
    els.annotationBadge.style.color = "#ffd166";
  } else {
    els.annotationBadge.textContent = "Reviewed";
    els.annotationBadge.style.color = "var(--zero)";
  }
}

function setSplit(value, dirty = true) {
  if (!state.force) return;
  state.split = Math.max(0, Math.min(state.force.sample_count, Math.round(Number(value) || 0)));
  syncSplitControls(dirty);
  drawChart();
  syncVideoToSplit();
}

function loadEpisodeVideo(data) {
  if (state.videoSeekFrame != null) cancelAnimationFrame(state.videoSeekFrame);
  if (state.videoTrackingFrame != null) cancelAnimationFrame(state.videoTrackingFrame);
  state.videoTrackingFrame = null;
  state.syncingVideoFromBoundary = true;
  els.video.pause();
  els.video.removeAttribute("src");
  els.video.load();
  if (!data.video) {
    els.videoWrap.hidden = true;
    state.syncingVideoFromBoundary = false;
    return;
  }
  els.videoWrap.hidden = false;
  els.videoStatus.hidden = false;
  els.videoStatus.textContent = "Preparing browser-compatible video…";
  const params = new URLSearchParams({batch: data.batch_id, episode: data.episode_id, camera: data.video.camera});
  els.video.src = `/api/video?${params}`;
  els.video.load();
}

function boundaryVideoTime() {
  if (!state.force?.video || !state.force.sample_count) return 0;
  const position = Math.min(state.split, state.force.sample_count - 1);
  return Math.max(0, state.force.time_sec[position] + state.force.video.force_to_video_offset_sec);
}

function syncVideoToSplit() {
  if (!state.force?.video || els.video.readyState < 1) return;
  state.syncingVideoFromBoundary = true;
  els.video.pause();
  const target = Math.min(els.video.duration || Infinity, boundaryVideoTime());
  if (state.videoSeekFrame != null) cancelAnimationFrame(state.videoSeekFrame);
  state.videoSeekFrame = requestAnimationFrame(() => {
    if (Math.abs(els.video.currentTime - target) > 0.005) {
      els.video.currentTime = target;
    } else {
      state.syncingVideoFromBoundary = false;
    }
    state.videoSeekFrame = null;
  });
}

function videoTimeToPosition() {
  if (!state.force?.video || !state.force.sample_count) return;
  const forceTime = els.video.currentTime - state.force.video.force_to_video_offset_sec;
  const times = state.force.time_sec;
  if (forceTime >= times[times.length - 1]) return times.length;
  if (forceTime <= times[0]) return 0;
  let low = 0, high = times.length - 1;
  while (low < high) {
    const mid = Math.floor((low + high) / 2);
    if (times[mid] < forceTime) low = mid + 1;
    else high = mid;
  }
  if (low > 0 && Math.abs(times[low - 1] - forceTime) < Math.abs(times[low] - forceTime)) low -= 1;
  return low;
}

function updateBoundaryFromVideo() {
  if (state.syncingVideoFromBoundary) return;
  const position = videoTimeToPosition();
  if (position == null || position === state.split) return;
  state.split = position;
  syncSplitControls(true);
  drawChart();
}

function trackVideoPlayback() {
  updateBoundaryFromVideo();
  if (!els.video.paused && !els.video.ended) {
    state.videoTrackingFrame = requestAnimationFrame(trackVideoPlayback);
  } else {
    state.videoTrackingFrame = null;
  }
}

function setBoundaryFromVideo() {
  state.syncingVideoFromBoundary = false;
  updateBoundaryFromVideo();
}

function prefetchNextVideo() {
  const episodes = visibleEpisodes();
  const currentIndex = episodes.findIndex(ep => ep.episode_id === state.activeEpisode);
  const next = currentIndex >= 0 ? episodes.slice(currentIndex + 1).find(ep => ep.has_force) : null;
  if (!next) return;
  const key = `${state.activeBatch}/${next.episode_id}/external`;
  if (state.prefetchedVideos.has(key)) return;
  state.prefetchedVideos.add(key);
  const params = new URLSearchParams({batch: state.activeBatch, episode: next.episode_id, camera: "external"});
  fetch(`/api/video/prefetch?${params}`)
    .then(response => { if (!response.ok) throw new Error(response.statusText); })
    .catch(() => state.prefetchedVideos.delete(key));
}

function syncSplitControls(dirty) {
  els.slider.value = state.split;
  els.number.value = state.split;
  const n = state.force?.sample_count || 0;
  let time = "end";
  let sourceRow = "—";
  if (state.force && state.split < n) {
    time = `${state.force.time_sec[state.split].toFixed(3)} s`;
    sourceRow = state.force.row_index[state.split];
  }
  els.details.textContent = `${state.split} / ${n} (time ${time}, source row ${sourceRow})`;
  if (dirty) markDirty();
}

function canvasMetrics() {
  const canvas = els.canvas;
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const width = Math.max(1, Math.round(rect.width * dpr));
  const height = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width; canvas.height = height;
  }
  return {ctx: canvas.getContext("2d"), width, height, dpr, left: 58*dpr, right: 18*dpr, top: 18*dpr, bottom: 36*dpr};
}

function drawChart() {
  if (!state.force || els.annotator.hidden) return;
  const m = canvasMetrics();
  const {ctx, width, height, dpr, left, right, top, bottom} = m;
  const plotW = width - left - right, plotH = height - top - bottom;
  const n = state.force.sample_count;
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#0c1119"; ctx.fillRect(0, 0, width, height);
  if (!n) { ctx.fillStyle = "#9aa8bc"; ctx.fillText("No samples", left, top + 20*dpr); return; }
  const f = state.force.force;
  const magnitude = f.corrected_Fx_N.map((x, i) => Math.hypot(x, f.corrected_Fy_N[i], f.corrected_Fz_N[i]));
  const series = [f.corrected_Fx_N, f.corrected_Fy_N, f.corrected_Fz_N, magnitude];
  let ymin = Infinity, ymax = -Infinity;
  for (const values of series) for (const value of values) { ymin = Math.min(ymin, value); ymax = Math.max(ymax, value); }
  const pad = Math.max((ymax-ymin)*.08, .1); ymin -= pad; ymax += pad;
  const xAt = position => left + (position / Math.max(1, n)) * plotW;
  const yAt = value => top + (ymax-value)/(ymax-ymin)*plotH;
  const splitX = xAt(state.split);
  ctx.fillStyle = "rgba(70,215,161,.10)"; ctx.fillRect(left, top, splitX-left, plotH);
  ctx.fillStyle = "rgba(192,132,252,.10)"; ctx.fillRect(splitX, top, left+plotW-splitX, plotH);
  ctx.font = `${11*dpr}px system-ui`;
  ctx.textBaseline = "middle";
  ctx.strokeStyle = "#263142"; ctx.lineWidth = dpr;
  ctx.fillStyle = "#8290a5";
  for (let i=0; i<=5; i++) {
    const y = top + plotH*i/5;
    const value = ymax - (ymax-ymin)*i/5;
    ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(left+plotW, y); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(value.toFixed(1), left-7*dpr, y);
  }
  const duration = state.force.time_sec[n-1] || 0;
  for (let i=0; i<=5; i++) {
    const x = left + plotW*i/5;
    ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, top+plotH); ctx.stroke();
    ctx.textAlign = "center"; ctx.fillText(`${(duration*i/5).toFixed(1)}s`, x, top+plotH+18*dpr);
  }
  ctx.save(); ctx.translate(13*dpr, top+plotH/2); ctx.rotate(-Math.PI/2); ctx.fillText("Force (N)", 0, 0); ctx.restore();
  const colors = ["#5dade2", "#f5b041", "#ec7063", "#ecf0f1"];
  const step = Math.max(1, Math.floor(n / (plotW / dpr * 1.5)));
  series.forEach((values, s) => {
    ctx.strokeStyle = colors[s]; ctx.lineWidth = (s === 3 ? 1.2 : 1.5)*dpr; ctx.beginPath();
    for (let i=0; i<n; i+=step) { const x=xAt(i), y=yAt(values[i]); i===0 ? ctx.moveTo(x,y) : ctx.lineTo(x,y); }
    if ((n-1)%step) ctx.lineTo(xAt(n-1), yAt(values[n-1]));
    ctx.stroke();
  });
  ctx.strokeStyle = "#f8f9fa"; ctx.lineWidth = 2*dpr; ctx.setLineDash([5*dpr, 4*dpr]);
  ctx.beginPath(); ctx.moveTo(splitX, top); ctx.lineTo(splitX, top+plotH); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = "#46d7a1"; ctx.textAlign = "left"; ctx.fillText("0 insertion", left+7*dpr, top+12*dpr);
  ctx.fillStyle = "#c084fc"; ctx.textAlign = "right"; ctx.fillText("1 rotation", left+plotW-7*dpr, top+12*dpr);
  state.chartMetrics = {...m, plotW, plotH, n, ymin, ymax};
}

function pointerPosition(event) {
  const m = state.chartMetrics;
  if (!m || !state.force) return null;
  const rect = els.canvas.getBoundingClientRect();
  const px = (event.clientX - rect.left) * m.dpr;
  const position = Math.max(0, Math.min(m.n, Math.round((px-m.left)/m.plotW*m.n)));
  return position;
}

function showTooltip(event) {
  const position = pointerPosition(event);
  const n = state.force?.sample_count || 0;
  if (position == null || position >= n) { els.tooltip.hidden = true; return; }
  const f = state.force.force;
  const text = `pos ${position} / row ${state.force.row_index[position]} / ${state.force.time_sec[position].toFixed(3)} s\nFx ${f.corrected_Fx_N[position].toFixed(2)}  Fy ${f.corrected_Fy_N[position].toFixed(2)}  Fz ${f.corrected_Fz_N[position].toFixed(2)} N`;
  els.tooltip.textContent = text;
  els.tooltip.hidden = false;
  const rect = els.canvas.getBoundingClientRect();
  els.tooltip.style.left = `${Math.min(event.clientX-rect.left+12, rect.width-290)}px`;
  els.tooltip.style.top = `${Math.max(5, event.clientY-rect.top-48)}px`;
}

async function saveAnnotation(moveNext = true) {
  if (!state.force) return;
  const beforeSave = visibleEpisodes();
  const currentIndex = beforeSave.findIndex(ep => ep.episode_id === state.activeEpisode);
  const nextEpisodeId = currentIndex >= 0 ? beforeSave[currentIndex + 1]?.episode_id : null;
  els.save.disabled = true;
  setSaveState("Saving…");
  try {
    const body = await api("/api/annotations", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({batch_id: state.activeBatch, episode_id: state.activeEpisode, split_row_index: state.split}),
    });
    state.force.annotation = body.annotation;
    state.dirty = false;
    const ep = currentEpisode();
    ep.annotated = true; ep.split_row_index = state.split; ep.updated_at = body.annotation.updated_at;
    ep.annotation_source = "manual"; ep.review_status = "reviewed"; ep.confidence = null;
    const batch = state.batches.find(item => item.batch_id === state.activeBatch);
    batch.annotated_count = (state.episodesByBatch[state.activeBatch] || []).filter(item => item.annotated).length;
    renderTabs(); renderEpisodeList(); updateAnnotationBadge(body.annotation);
    setSaveState(`Saved ${formatDate(body.annotation.updated_at)}`, "saved");
    if (moveNext && nextEpisodeId) openEpisode(nextEpisodeId);
  } catch (error) {
    setSaveState(`Save error: ${error.message}`, "error");
  } finally { els.save.disabled = false; }
}

function updateNavigation() {
  const visible = visibleEpisodes();
  const index = visible.findIndex(ep => ep.episode_id === state.activeEpisode);
  els.prev.disabled = index <= 0;
  els.next.disabled = index < 0 || index >= visible.length-1;
}

function goRelative(delta) {
  const visible = visibleEpisodes();
  const index = visible.findIndex(ep => ep.episode_id === state.activeEpisode);
  const target = visible[index + delta];
  if (target) openEpisode(target.episode_id);
}

[els.outcomeFilter, els.annotationFilter, els.sort].forEach(el => el.addEventListener("change", renderEpisodeList));
els.slider.addEventListener("input", event => setSplit(event.target.value));
els.number.addEventListener("change", event => setSplit(event.target.value));
els.canvas.addEventListener("click", event => setSplit(pointerPosition(event)));
els.canvas.addEventListener("mousemove", showTooltip);
els.canvas.addEventListener("mouseleave", () => { els.tooltip.hidden = true; });
els.save.addEventListener("click", () => saveAnnotation(true));
els.prev.addEventListener("click", () => goRelative(-1));
els.next.addEventListener("click", () => goRelative(1));
els.useVideoTime.addEventListener("click", setBoundaryFromVideo);
els.video.addEventListener("loadedmetadata", () => {
  els.videoStatus.hidden = true;
  syncVideoToSplit();
});
els.video.addEventListener("play", () => {
  state.syncingVideoFromBoundary = false;
  if (state.videoTrackingFrame != null) cancelAnimationFrame(state.videoTrackingFrame);
  state.videoTrackingFrame = requestAnimationFrame(trackVideoPlayback);
});
els.video.addEventListener("timeupdate", updateBoundaryFromVideo);
els.video.addEventListener("seeking", updateBoundaryFromVideo);
els.video.addEventListener("pause", updateBoundaryFromVideo);
els.video.addEventListener("ended", updateBoundaryFromVideo);
els.video.addEventListener("waiting", () => {
  els.videoStatus.hidden = false;
  els.videoStatus.textContent = "Loading video frame…";
});
els.video.addEventListener("canplay", () => {
  els.videoStatus.hidden = true;
  prefetchNextVideo();
});
els.video.addEventListener("loadeddata", () => {
  els.videoStatus.hidden = true;
  prefetchNextVideo();
});
els.video.addEventListener("seeked", () => {
  els.videoStatus.hidden = true;
  if (state.syncingVideoFromBoundary) state.syncingVideoFromBoundary = false;
  else updateBoundaryFromVideo();
});
els.video.addEventListener("playing", () => { els.videoStatus.hidden = true; });
els.video.addEventListener("error", () => {
  els.videoStatus.hidden = false;
  els.videoStatus.textContent = "Video could not be loaded";
});
window.addEventListener("resize", drawChart);
window.addEventListener("beforeunload", event => { if (state.dirty) { event.preventDefault(); event.returnValue = ""; } });
window.addEventListener("keydown", event => {
  if (!state.force || event.ctrlKey || event.metaKey || event.altKey) return;
  const editing = ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName);
  if ((event.key === "ArrowLeft" || event.key === "ArrowRight") && !editing) {
    setSplit(state.split + (event.key === "ArrowRight" ? 1 : -1)); event.preventDefault();
  } else if (!editing && event.key.toLowerCase() === "s") { saveAnnotation(true); }
  else if (!editing && event.key.toLowerCase() === "n") { goRelative(1); }
  else if (!editing && event.key.toLowerCase() === "p") { goRelative(-1); }
});

(async function init() {
  try {
    state.batches = (await api("/api/batches")).batches;
    if (!state.batches.length) throw new Error("No batches found");
    await activateBatch(state.batches[0].batch_id);
    setSaveState("Not annotated");
  } catch (error) {
    setSaveState(`Initialization error: ${error.message}`, "error");
    els.empty.textContent = error.message;
  }
})();
