"use strict";

const review = JSON.parse(document.getElementById("review-data").textContent);
const samples = review.samples;
const stateText = {empty: "空地", growing: "生长中", ripe: "成熟", unknown: "无法确定", occluded: "遮挡严重"};
const stateSymbol = {empty: "○", growing: "1", ripe: "✓", unknown: "?", occluded: "×"};
const byId = (id) => document.getElementById(id);
const scene = byId("scene");
const frame = byId("frame");
const markerLayer = byId("tile-markers");
const stateLayer = byId("state-markers");
const humanLayer = byId("manual-markers");
const numberButtons = byId("sample-list");
const brushButtons = [...byId("brush-palette").querySelectorAll("[data-brush-state]")];
const undoButton = byId("undo-stroke");
const historyButton = byId("show-history");
const tileList = byId("tile-list");
const tileSearch = byId("tile-search");
const tileNote = byId("tile-note");
const sampleNote = byId("sample-note");
const imageButtons = [...byId("experiment-views").querySelectorAll("[data-image-mode]")];
const stateInputs = Array.from(document.querySelectorAll("input[name=tile-state]"));
const storageKey = "sgs-field-review/v1/" + review.round_id;
const markers = new Map();
const predictedMarks = new Map();
const humanMarks = new Map();
const historyBySample = new Map();
const lists = new Map();
let sampleIndex = 0;
let imageMode = "raw";
let tileId = null;
let numbersVisible = false;
let statesVisible = false;
let showingHistory = false;
let brush = "inspect";
let stroke = null;
let brushTiles = [];
let draft = Object.create(null);
let storageWarning = false;

function report(message, failed = false) {
  const status = byId("status");
  status.textContent = message;
  status.classList.toggle("error", failed);
}

function fromExport(items) {
  if (!Array.isArray(items)) throw new Error("请选择本轮导出的 JSON 意见文件。");
  const parsed = Object.create(null);
  for (const item of items) {
    if (!item || typeof item !== "object") throw new Error("意见文件格式无效。");
    const sample = samples.find((entry) => entry.sample_id === item.sample_id);
    if (!sample || parsed[item.sample_id] || (item.round_id && item.round_id !== review.round_id)) {
      throw new Error("意见文件含有未知或重复的截图。");
    }
    if (item.sample_digest && item.sample_digest !== sample.digest) {
      throw new Error("意见文件对应的原图版本不同。");
    }
    if (item.confirm_remaining !== undefined && typeof item.confirm_remaining !== "boolean") {
      throw new Error("截图确认标记无效。");
    }
    const tileIds = new Set(sample.tiles.map((tile) => tile.tile_id));
    const corrections = Object.create(null);
    const notes = Object.create(null);
    for (const [id, state] of Object.entries(item.corrections || {})) {
      if (!tileIds.has(id) || !Object.hasOwn(stateText, state)) throw new Error("田格编号或状态无效。");
      corrections[id] = state;
    }
    for (const [id, value] of Object.entries(item.notes || {})) {
      if (!tileIds.has(id) || typeof value !== "string") throw new Error("田格备注无效。");
      if (value.trim()) notes[id] = value.slice(0, 2000);
    }
    if (item.sample_note !== undefined && typeof item.sample_note !== "string") {
      throw new Error("截图备注无效。");
    }
    parsed[item.sample_id] = {
      corrections,
      notes,
      confirmed: item.confirm_remaining === true,
      sampleNote: (item.sample_note || "").slice(0, 2000),
    };
  }
  return parsed;
}

function toExport() {
  return samples.flatMap((sample) => {
    const row = draft[sample.sample_id];
    if (!row || !(Object.keys(row.corrections).length || Object.keys(row.notes).length ||
                  row.confirmed || row.sampleNote.trim())) return [];
    return [{
      round_id: review.round_id,
      sample_id: sample.sample_id,
      sample_digest: sample.digest,
      confirm_remaining: row.confirmed,
      corrections: row.corrections,
      notes: row.notes,
      sample_note: row.sampleNote,
    }];
  });
}

function persist(message) {
  try {
    localStorage.setItem(storageKey, JSON.stringify({
      feedback: toExport(),
      currentSample: samples[sampleIndex].sample_id,
      numbersVisible,
      showPredictions: statesVisible,
    }));
    storageWarning = false;
  } catch {
    storageWarning = true;
  }
  if (storageWarning) report("此浏览器无法自动保存，请导出意见。", true);
  else if (message) report(message);
  refreshCount();
}

function currentDraft() {
  const id = samples[sampleIndex].sample_id;
  draft[id] ??= {corrections: Object.create(null), notes: Object.create(null), confirmed: false, sampleNote: ""};
  return draft[id];
}

function refreshCount() {
  byId("saved-count").textContent = "本图 " + editedCount(currentDraft()) + " 格已批注";
  byId("export-feedback").disabled = !toExport().length;
}

function editedCount(row) {
  return new Set([...Object.keys(row.corrections), ...Object.keys(row.notes)]).size;
}

function currentTile() {
  return samples[sampleIndex].tiles.find((tile) => tile.tile_id === tileId);
}

function takeTile(id) {
  tileId = id;
  const tile = currentTile();
  for (const [key, marker] of markers) {
    marker.classList.toggle("is-selected", key === id);
    marker.setAttribute("aria-pressed", String(key === id));
  }
  for (const [key, button] of lists) button.setAttribute("aria-pressed", String(key === id));
  byId("tile-editor").hidden = !tile;
  byId("tile-title").textContent = tile ? tile.tile_id : "选择一格";
  byId("prediction").textContent = !tile ? "点田格或输入编号查看。" :
    statesVisible ? "原识别为" + stateText[tile.state] :
    hasVisiblePart(tile) ? "可点击或拖过田格修改标注。" : "已保留这格的历史批注。";
  if (!tile) return;
  const row = currentDraft();
  stateInputs.forEach((input) => {
    input.checked = input.value === row.corrections[id];
    input.disabled = !canEditTile(tile);
  });
  tileNote.value = row.notes[id] || "";
  byId("reset-tile").disabled = !(id in row.corrections || id in row.notes);
}

function highlightEdit(id) {
  const row = currentDraft();
  const edited = id in row.corrections || id in row.notes;
  markers.get(id)?.classList.toggle("is-edited", edited);
  if (lists.has(id)) lists.get(id).textContent = id + (edited ? " ·" : "");
  byId("reset-tile").disabled = !edited;
}

function renderTileList() {
  tileList.replaceChildren();
  lists.clear();
  const filter = tileSearch.value.trim().toUpperCase();
  for (const tile of samples[sampleIndex].tiles) {
    const id = tile.tile_id;
    if (!tileVisible(tile) || (filter && !id.includes(filter))) continue;
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = id + (id in currentDraft().corrections || id in currentDraft().notes ? " ·" : "");
    button.dataset.tileId = id;
    button.setAttribute("aria-pressed", String(id === tileId));
    button.addEventListener("click", () => takeTile(id));
    tileList.append(button);
    lists.set(id, button);
  }
  if (!lists.size) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "这张截图没有匹配的编号。";
    tileList.append(empty);
  }
}

function hasVisiblePart(tile) {
  return tile.visible_polygon.length >= 3;
}

function canEditTile(tile) {
  return hasVisiblePart(tile) || showingHistory;
}

function tileVisible(tile) {
  if (scene.hidden || imageMode === "path") return false;
  if (hasVisiblePart(tile)) return true;
  const row = currentDraft();
  return showingHistory && (tile.tile_id in row.corrections || tile.tile_id in row.notes);
}

function placeMark(mark, tile) {
  mark.style.left = 100 * tile.mark_x / review.width + "%";
  mark.style.top = 100 * tile.mark_y / review.height + "%";
  mark.style.setProperty("--mark-size", 100 * tile.mark_size / review.width + "cqw");
}

function addSymbol(layer, tile, state) {
  const symbol = document.createElement("span");
  symbol.className = "state-mark";
  symbol.dataset.state = state;
  symbol.dataset.symbolFor = tile.tile_id;
  symbol.textContent = stateSymbol[state];
  placeMark(symbol, tile);
  layer.append(symbol);
  return symbol;
}

function refreshSymbol(tile) {
  const id = tile.tile_id;
  const state = currentDraft().corrections[id];
  predictedMarks.get(id)?.toggleAttribute("hidden", Boolean(state));
  humanMarks.get(id)?.remove();
  humanMarks.delete(id);
  if (state && tile.mark_size > 0 && hasVisiblePart(tile)) {
    humanMarks.set(id, addSymbol(humanLayer, tile, state));
  }
}

function availableSamples() {
  return samples.map((sample, index) => ({sample, index})).filter(({sample}) => {
    if (!showingHistory) return sample.review_list;
    const row = draft[sample.sample_id];
    return row && (editedCount(row) || row.confirmed || row.sampleNote.trim());
  });
}

function renderNavigation() {
  const entries = availableSamples();
  const position = entries.findIndex(({index}) => index === sampleIndex);
  byId("previous").disabled = position <= 0;
  byId("next").disabled = position < 0 || position === entries.length - 1;
  historyButton.setAttribute("aria-pressed", String(showingHistory));
  historyButton.textContent = showingHistory ? "返回清晰样本" : "已有批注";
  numberButtons.replaceChildren();
  for (const {sample, index} of entries) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = review.experiment ? sample.focus : sample.sample_id;
    button.title = sample.focus;
    button.dataset.sampleId = sample.sample_id;
    button.setAttribute("aria-current", String(index === sampleIndex));
    button.addEventListener("click", () => selectSample(index));
    numberButtons.append(button);
  }
  return position >= 0;
}

function refreshProgress() {
  const row = currentDraft();
  const marked = brushTiles.filter(({tile}) => tile.tile_id in row.corrections).length;
  byId("sample-progress").textContent = imageMode === "path" ? "切回原图或识别图可标注" :
    "已标 " + marked + " / " + brushTiles.length + " 格";
  undoButton.disabled = !(historyBySample.get(sampleIndex)?.length);
  refreshCount();
}

function updateImageLayers() {
  stateLayer.hidden = imageMode !== "raw" || !statesVisible;
  markerLayer.hidden = imageMode !== "raw" || !numbersVisible;
  humanLayer.hidden = imageMode === "path";
  byId("show-predictions").disabled = imageMode !== "raw";
  byId("toggle-labels").disabled = imageMode !== "raw";
}

function updateExperimentView(sample, applicable) {
  if (!review.experiment) return;
  const images = {raw: sample.raw, overlay: sample.overlay, path: sample.path};
  if (!images[imageMode]) imageMode = "raw";
  scene.dataset.imageMode = imageMode;
  byId("experiment-views").hidden = !applicable;
  byId("experiment-statistics").href = review.experiment.statistics;
  for (const button of imageButtons) {
    const mode = button.dataset.imageMode;
    button.disabled = !images[mode];
    button.setAttribute("aria-pressed", String(mode === imageMode));
  }
  if (applicable) {
    frame.src = images[imageMode];
    frame.alt = sample.focus + " · " + ({raw: "原图", overlay: "识别叠加图", path: "实际路径"})[imageMode];
  }
  const pending = review.experiment.missing_stages;
  const skipped = pending.length ? "本轮未取得" + pending.join("、") + "的原图。" : "";
  const caption = byId("evidence-caption");
  caption.textContent = [skipped, imageMode === "path" ? review.experiment.path_legend : sample.note]
    .filter(Boolean).join(" ");
  caption.hidden = !applicable || !caption.textContent;
  updateImageLayers();
}

function renderSample(index) {
  sampleIndex = index;
  const sample = samples[index];
  const applicable = renderNavigation();
  scene.hidden = !applicable;
  byId("open-raw").hidden = !applicable;
  byId("sample-empty").hidden = applicable;
  byId("sample-empty").textContent = showingHistory ? "此浏览器还没有保存批注。" : "本批次没有清晰样本。";
  byId("sample-title").textContent = applicable ? sample.sample_id + " · " + sample.focus : "";
  if (applicable) {
    frame.src = sample.raw;
    frame.alt = sample.sample_id + " 实机原图";
    byId("open-raw").href = sample.raw;
  }
  updateExperimentView(sample, applicable);

  [markerLayer, stateLayer, humanLayer].forEach((layer) => layer.replaceChildren());
  [markers, predictedMarks, humanMarks].forEach((items) => items.clear());
  const row = currentDraft();
  brushTiles = [];
  for (const tile of applicable ? sample.tiles : []) {
    if (!hasVisiblePart(tile)) continue;
    const id = tile.tile_id;
    brushTiles.push({tile, polygon: tile.visible_polygon});
    if (tile.reviewable && tile.mark_size > 0) {
      predictedMarks.set(id, addSymbol(stateLayer, tile, tile.state));
    }
    refreshSymbol(tile);
    const number = document.createElement("button");
    number.type = "button";
    number.className = "marker";
    number.dataset.tileId = id;
    placeMark(number, tile);
    number.textContent = id;
    number.classList.toggle("is-edited", id in row.corrections || id in row.notes);
    number.addEventListener("click", (event) => {
      event.stopPropagation();
      if (brush === "inspect") takeTile(id);
    });
    markerLayer.append(number);
    markers.set(id, number);
  }
  tileSearch.value = "";
  renderTileList();
  takeTile(null);
  byId("legacy-confirm").hidden = !(applicable && showingHistory && row.confirmed);
  byId("confirm-sample").checked = row.confirmed;
  sampleNote.disabled = !applicable || !sample.tiles.length || imageMode === "path";
  sampleNote.value = applicable ? row.sampleNote : "";
  if (!storageWarning) report("");
  setBrush(applicable ? brush : "inspect");
  refreshProgress();
}

function framePoint(event) {
  const bounds = frame.getBoundingClientRect();
  return {
    x: (event.clientX - bounds.left) * review.width / bounds.width,
    y: (event.clientY - bounds.top) * review.height / bounds.height,
  };
}

function withinFrame(point) {
  return point.x >= 0 && point.x < review.width && point.y >= 0 && point.y < review.height;
}

function lineHitsPlot(start, end, polygon) {
  // 用菱形的四个半平面裁切线段，稀疏的鼠标事件也能覆盖沿途田格。
  let low = 0;
  let high = 1;
  const signedArea = polygon.reduce((area, [x, y], index) => {
    const [nextX, nextY] = polygon[(index + 1) % polygon.length];
    return area + x * nextY - y * nextX;
  }, 0);
  const side = Math.sign(signedArea);
  if (!side) return false;
  for (let i = 0; i < polygon.length; i++) {
    const [ax, ay] = polygon[i];
    const [bx, by] = polygon[(i + 1) % polygon.length];
    const dx = bx - ax;
    const dy = by - ay;
    // 轨迹若只贴着公共边走，不算进入边上的两格。
    const inset = .01 * Math.hypot(dx, dy);
    const from = side * (dx * (start.y - ay) - dy * (start.x - ax)) - inset;
    const to = side * (dx * (end.y - ay) - dy * (end.x - ax)) - inset;
    if (from < 0 && to < 0) return false;
    if (from < 0) low = Math.max(low, from / (from - to));
    if (to < 0) high = Math.min(high, from / (from - to));
    if (low > high) return false;
  }
  return true;
}

function tileAt(point, allowed) {
  let nearest = null;
  let distance = Infinity;
  for (const tile of samples[sampleIndex].tiles) {
    if (!allowed(tile) || !hasVisiblePart(tile) || !lineHitsPlot(point, point, tile.visible_polygon)) continue;
    const gap = (tile.x - point.x) ** 2 + (tile.y - point.y) ** 2;
    if (gap < distance) {
      nearest = tile;
      distance = gap;
    }
  }
  return nearest;
}

scene.addEventListener("click", (event) => {
  if (brush !== "inspect") return;
  const tile = tileAt(framePoint(event), tileVisible);
  if (tile) takeTile(tile.tile_id);
});

function setBrush(state) {
  brush = state;
  const available = brushTiles.length > 0 && imageMode !== "path";
  for (const button of brushButtons) {
    button.disabled = button.dataset.brushState !== "inspect" && !available;
    button.setAttribute("aria-pressed", String(button.dataset.brushState === state));
  }
  scene.classList.toggle("painting", available && state !== "inspect");
}

function markTile(tile) {
  const id = tile.tile_id;
  const row = currentDraft();
  if (stroke.changed.has(tile) || row.corrections[id] === stroke.state) return;
  stroke.changed.set(tile, row.corrections[id]);
  row.corrections[id] = stroke.state;
  refreshSymbol(tile);
  markers.get(id)?.classList.add("is-edited");
}

function paintPointer(event) {
  if (!stroke || event.pointerId !== stroke.pointerId) return;
  const point = framePoint(event);
  const previous = stroke.previous;
  stroke.previous = withinFrame(point) ? point : null;
  if (!stroke.previous && !previous) return;
  for (const {tile, polygon} of brushTiles) {
    if (lineHitsPlot(previous || point, point, polygon)) markTile(tile);
  }
}

function beginStroke(event, origin) {
  if (event.button !== 0 || !event.isPrimary || stroke || scene.hidden || !brushTiles.length || imageMode === "path") return;
  stroke = {pointerId: event.pointerId, state: brush, previous: null, changed: new Map()};
  origin.setPointerCapture(event.pointerId);
  paintPointer(event);
}

function restoreChanges(changed, written) {
  const row = currentDraft();
  let count = 0;
  for (const [tile, before] of changed) {
    const id = tile.tile_id;
    if (row.corrections[id] !== written) continue;
    if (before === undefined) delete row.corrections[id];
    else row.corrections[id] = before;
    refreshSymbol(tile);
    highlightEdit(id);
    count++;
  }
  return count;
}

function finishStroke(cancelled) {
  if (!stroke) return;
  const {changed, state} = stroke;
  stroke = null;
  if (!changed.size) return;
  if (cancelled) {
    restoreChanges(changed, state);
  } else {
    if (!historyBySample.has(sampleIndex)) historyBySample.set(sampleIndex, []);
    const history = historyBySample.get(sampleIndex);
    history.push({changed, state});
    if (history.length > 40) history.shift();
    persist("已标注 " + changed.size + " 格 · " + stateText[state]);
  }
  renderTileList();
  takeTile(tileId);
  refreshProgress();
}

for (const button of brushButtons) {
  button.addEventListener("click", () => setBrush(button.dataset.brushState));
  button.addEventListener("pointerdown", (event) => {
    const state = button.dataset.brushState;
    if (event.button !== 0 || !event.isPrimary || state === "inspect") return;
    setBrush(state);
    beginStroke(event, button);
  });
}
scene.addEventListener("pointerdown", (event) => {
  if (brush !== "inspect") beginStroke(event, scene);
});
window.addEventListener("pointermove", paintPointer);
window.addEventListener("pointerup", (event) => {
  if (stroke && event.pointerId === stroke.pointerId) {
    paintPointer(event);
    finishStroke(false);
  }
});
for (const type of ["pointercancel", "lostpointercapture"]) {
  window.addEventListener(type, (event) => {
    if (stroke && event.pointerId === stroke.pointerId) finishStroke(true);
  });
}
window.addEventListener("blur", () => finishStroke(true));

undoButton.addEventListener("click", () => {
  const entry = historyBySample.get(sampleIndex)?.pop();
  if (!entry) return;
  const undone = restoreChanges(entry.changed, entry.state);
  renderTileList();
  takeTile(tileId);
  persist("已撤销 " + undone + " 格。");
  refreshProgress();
});

function selectSample(index) {
  finishStroke(true);
  renderSample(index);
  persist();
}

function stepSample(direction) {
  const entries = availableSamples();
  const offset = entries.findIndex(({index}) => index === sampleIndex);
  const next = entries[offset + direction];
  if (next) selectSample(next.index);
}

historyButton.addEventListener("click", () => {
  showingHistory = !showingHistory;
  const entries = availableSamples();
  selectSample(entries.some(({index}) => index === sampleIndex) ? sampleIndex : entries[0]?.index ?? 0);
});
byId("previous").addEventListener("click", () => stepSample(-1));
byId("next").addEventListener("click", () => stepSample(1));
tileSearch.addEventListener("input", renderTileList);
tileSearch.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && lists.size === 1) takeTile(lists.keys().next().value);
});
function saveTile() {
  const tile = currentTile();
  if (!tile) return;
  const row = currentDraft();
  const chosen = stateInputs.find((input) => input.checked);
  if (chosen && canEditTile(tile)) row.corrections[tileId] = chosen.value;
  if (tileNote.value.trim()) row.notes[tileId] = tileNote.value;
  else delete row.notes[tileId];
  refreshSymbol(tile);
  highlightEdit(tileId);
  persist("已保存 " + tileId + " 的意见。");
  refreshProgress();
}
for (const input of stateInputs) input.addEventListener("change", saveTile);
tileNote.addEventListener("input", saveTile);
byId("save-tile").addEventListener("click", saveTile);
byId("reset-tile").addEventListener("click", () => {
  const row = currentDraft();
  delete row.corrections[tileId];
  delete row.notes[tileId];
  refreshSymbol(currentTile());
  takeTile(tileId);
  highlightEdit(tileId);
  persist("已清除 " + tileId + " 的意见。");
  refreshProgress();
});
for (const button of imageButtons) {
  button.addEventListener("click", () => {
    finishStroke(true);
    imageMode = button.dataset.imageMode;
    renderSample(sampleIndex);
  });
}

byId("toggle-labels").addEventListener("change", (event) => {
  numbersVisible = event.target.checked;
  updateImageLayers();
  persist();
});
byId("show-predictions").addEventListener("change", (event) => {
  statesVisible = event.target.checked;
  updateImageLayers();
  takeTile(tileId);
  persist();
});
byId("confirm-sample").addEventListener("change", (event) => {
  currentDraft().confirmed &&= event.target.checked;
  byId("legacy-confirm").hidden = !currentDraft().confirmed;
  persist("已保存本图确认选项。");
});
sampleNote.addEventListener("input", () => {
  currentDraft().sampleNote = sampleNote.value;
  persist("已保存本图备注。");
});
byId("export-feedback").addEventListener("click", () => {
  const items = toExport();
  if (!items.length) return;
  const link = document.createElement("a");
  const url = URL.createObjectURL(new Blob([JSON.stringify(items, null, 2) + "\n"], {type:"application/json"}));
  link.href = url;
  link.download = "屯田反馈_" + review.round_id + ".json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  report("已导出意见文件。");
});
byId("import-button").addEventListener("click", () => byId("import-file").click());
byId("import-file").addEventListener("change", async (event) => {
  try {
    const file = event.target.files[0];
    if (!file) return;
    const incoming = fromExport(JSON.parse(await file.text()));
    for (const [id, item] of Object.entries(incoming)) {
      const before = draft[id];
      draft[id] = before ? {
        corrections: Object.assign(Object.create(null), before.corrections, item.corrections),
        notes: Object.assign(Object.create(null), before.notes, item.notes),
        confirmed: item.confirmed,
        sampleNote: item.sampleNote || before.sampleNote,
      } : item;
    }
    renderSample(sampleIndex);
    persist("已导入当前轮次的意见。");
  } catch (error) {
    report(error.message, true);
  } finally {
    event.target.value = "";
  }
});

try {
  const saved = JSON.parse(localStorage.getItem(storageKey) || "{}");
  if (saved.feedback) draft = fromExport(saved.feedback);
  const index = samples.findIndex((sample) => sample.sample_id === saved.currentSample);
  if (index >= 0 && samples[index].review_list) sampleIndex = index;
  numbersVisible = saved.numbersVisible === true;
  statesVisible = saved.showPredictions === true;
} catch {
  storageWarning = true;
}
byId("toggle-labels").checked = numbersVisible;
markerLayer.hidden = !numbersVisible;
byId("show-predictions").checked = statesVisible;
stateLayer.hidden = !statesVisible;
if (!samples[sampleIndex].review_list) sampleIndex = availableSamples()[0]?.index ?? 0;
renderSample(sampleIndex);
if (storageWarning) report("无法载入本地草稿，可通过导入意见继续。", true);

