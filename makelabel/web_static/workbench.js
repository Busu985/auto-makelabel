"use strict";

const $ = (id) => document.getElementById(id);
const canvas = $("canvas");
const ctx = canvas.getContext("2d");
const toolButtons = Array.from(document.querySelectorAll("[data-tool]"));
const tools = {
  select: "同一重叠处连点切换掩膜；拖动顶点，双击边线加点（重叠处 Alt+双击）。",
  polygon: "单击加点；Shift+D 闭合，Shift+X 撤回上一点。",
  freehand: "沿石块边缘描画，松手点会沿虚线直连起点。",
  box: "拖动框住石块，再点击分割预览。",
  points: "左键加前景点，右键加背景点，再点击分割预览。",
  "delete-box": "红框内完整包含的掩膜会在松手后删除。按 Z 可整批撤销。",
};
const states = { new: "未处理", pending: "待审核", reviewed: "已审核", unavailable: "文件异常" };
const markers = { new: "○", pending: "●", reviewed: "✓", unavailable: "!" };
const sources = { manual: "手工", "sam-auto": "自动", "sam-prompt": "SAM", imported: "导入" };
const editButtons = ["undo", "redo", "fit", "delete", "simplify", "sam", "resegment", "auto", "batch", "import-labels", "apply-preview",
  "clear-preview", "reload", "save", "review", "class", "previous", "next"];
const state = {
  token: "", project: {images: [], classes: []}, projectId: null, projectName: "", library: null,
  modelOptions: null, models: {}, job: null, upload: null,
  index: null, doc: null, image: null, dirty: false, busy: false,
  selected: null, layerPick: null, tool: "select", continuous: false, drawing: [], hints: [], box: null, preview: null,
  undo: [], redo: [], gesture: null, cursor: null, space: false, view: {x: 0, y: 0, scale: 1},
};
let saveTimer;

async function request(path, options = {}) {
  const headers = {Authorization: "Bearer " + state.token};
  if (options.body) headers["Content-Type"] = typeof options.body === "string" ? "application/json" : "application/octet-stream";
  const response = await fetch(path, {...options, headers});
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    const error = new Error(body.error || "请求失败，请检查工作台连接。");
    error.status = response.status;
    throw error;
  }
  return response;
}

async function json(path, options) {
  return (await request(path, options)).json();
}

function route(action = "", index = state.index) {
  return projectRoute("/images/" + index + (action ? "/" + action : ""));
}

function projectRoute(action = "") {
  return "/api/projects/" + state.projectId + action;
}

function hasModel(kind) {
  return state.modelOptions?.[kind].some((model) => model.id === (state.models[kind] || "default") && model.available);
}

function say(message, tone = "") {
  $("notice").textContent = message;
  $("notice").className = tone;
}

function button(text, name) {
  const element = document.createElement("button");
  element.type = "button";
  element.className = name;
  element.textContent = text;
  return element;
}

function filteredImages() {
  const term = $("search").value.trim().toLowerCase();
  return state.project.images.filter((row) =>
    (!$("filter").value || $("filter").value === row.state) && row.name.toLowerCase().includes(term));
}

function renderImages() {
  const count = state.project.images.filter((row) => row.state === "reviewed").length;
  $("project-stats").textContent = state.projectId ? state.projectName + " · " + state.project.images.length + " 张 · 已审核 " + count : "";
  const list = $("image-list");
  list.replaceChildren();
  for (const row of filteredImages()) {
    const item = button("", "image-row" + (row.index === state.index ? " active" : ""));
    const icon = document.createElement("span"), name = document.createElement("span");
    icon.className = "marker " + row.state;
    icon.textContent = markers[row.state];
    name.textContent = row.name;
    item.append(icon, name);
    item.title = row.name + " · " + states[row.state];
    item.disabled = state.busy;
    item.onclick = () => openImage(row.index);
    list.append(item);
  }
}

function renderObjects() {
  const list = $("object-list");
  const scroll = list.scrollTop;
  list.replaceChildren();
  const labels = state.doc?.annotations || [];
  $("object-count").textContent = labels.length + " 个";
  for (const [index, ann] of labels.entries()) {
    const item = button("", "object-row" + (ann.id === state.selected ? " active" : ""));
    const name = document.createElement("span"), details = document.createElement("small");
    name.textContent = (index + 1) + "  " + state.project.classes[ann.class_id];
    details.textContent = (sources[ann.source] || ann.source) + " · " + ann.points.length + " 点";
    item.append(name, details);
    item.title = ann.warning || "";
    item.disabled = state.busy;
    item.onclick = () => select(ann);
    list.append(item);
  }
  list.scrollTop = scroll;
}

function controls() {
  const disabled = !state.doc || state.busy;
  for (const id of editButtons) $(id).disabled = disabled;
  for (const item of toolButtons) {
    item.classList.toggle("active", item.dataset.tool === state.tool);
    item.disabled = disabled || (["box", "points"].includes(item.dataset.tool) && !hasModel("sam"));
  }
  $("continuous").disabled = !state.continuous && (disabled || !hasModel("sam"));
  $("continuous").classList.toggle("active", state.continuous);
  $("continuous").setAttribute("aria-pressed", String(state.continuous));
  $("undo").disabled = disabled || !state.undo.length;
  $("redo").disabled = disabled || !state.redo.length;
  $("delete").disabled = disabled || !state.selected;
  $("simplify").disabled = disabled || !state.selected;
  $("save").disabled = disabled || !state.dirty;
  $("sam").disabled = disabled || !hasModel("sam") || !(state.box || state.hints.length);
  $("resegment").disabled = disabled || !hasModel("sam") || !state.selected;
  $("auto").disabled = disabled || !hasModel("sam") || !hasModel("yolo");
  $("batch").disabled = $("auto").disabled || !state.project.images.some((row) => row.state === "new");
  $("apply-preview").disabled = disabled || !state.preview?.annotations.length;
  $("clear-preview").disabled = disabled || !(state.box || state.hints.length || state.preview);
  const layer = state.layerPick;
  if (state.continuous) {
    $("tool-tip").textContent = "连续标注 · 拖框松手后自动分割并采用。按 K 或其他标注快捷键退出。";
  } else if (layer) {
    $("tool-tip").textContent = "已选第 " + (layer.index + 1) + "/" + layer.ids.length + " 层（由上到下）· 再点同一处切换。";
  } else {
    $("tool-tip").textContent = tools[state.tool];
  }
  canvas.style.cursor = state.busy && state.continuous ? "progress" : state.tool === "select" ? "default" : "crosshair";
  $("empty-workbench").hidden = Boolean(state.doc);
  $("import-project").disabled = $("empty-import").disabled = state.busy || !state.library?.imports;
  $("open-project").disabled = $("model-settings").disabled = state.busy;
  $("export-project").disabled = state.busy || !state.projectId;
  $("save-local").disabled = state.busy || !state.projectId;
  $("refresh-list").disabled = state.busy || !state.projectId;
  $("cancel-job").hidden = !state.job;
  if (!state.doc) {
    for (const key of ["position", "image-name", "image-state", "zoom"]) $(key).textContent = "";
  }
  if (!state.doc) return;
  const row = state.project.images[state.index];
  $("position").textContent = (state.index + 1) + " / " + state.project.images.length;
  $("image-name").textContent = row.name;
  $("image-name").title = row.name;
  $("image-state").textContent = state.dirty ? "有未保存修改" : states[row.state] + " · 已载入";
}

function render() {
  renderImages();
  renderObjects();
  controls();
  draw();
}

function busy(value) {
  state.busy = value;
  render();
}

function canLeave() {
  return !(state.dirty || state.drawing.length || state.preview) ||
    window.confirm("当前有未保存的修改或预览。放弃后继续？");
}

async function openImage(index, reload = false) {
  if (state.busy || (!reload && index === state.index) || (reload ? !canLeave() : !await flush())) return;
  busy(true);
  say("正在读取图片…");
  try {
    const [doc, data] = await Promise.all([
      json(route("", index)),
      request(route("image", index)).then((response) => response.blob()),
    ]);
    const objectUrl = URL.createObjectURL(data);
    const image = new Image();
    try {
      image.src = objectUrl;
      await image.decode();
    } finally {
      URL.revokeObjectURL(objectUrl);
    }
    Object.assign(state, {
      index, doc, image, dirty: false, selected: null, layerPick: null, tool: "select", continuous: false,
      drawing: [], hints: [], box: null, preview: null, undo: [], redo: [], gesture: null,
    });
    state.project.images[index].state = doc.reviewed ? "reviewed" : doc.processed ? "pending" : "new";
    fit();
    say(doc.warning || "", doc.warning ? "warning" : "");
  } catch (error) {
    say(error.message, "error");
  } finally {
    busy(false);
    $("image-list").querySelector(".active")?.scrollIntoView({block: "nearest"});
  }
}

function navigate(direction) {
  if (!state.doc) return;
  const rows = filteredImages();
  const candidate = direction > 0 ? rows.find((r) => r.index > state.index) :
    rows.findLast((r) => r.index < state.index);
  if (candidate) return openImage(candidate.index);
  say("已到当前列表边界。");
}

async function refreshImages() {
  if (!state.projectId) return;
  try {
    const project = await json(projectRoute());
    state.project.images = project.images;
    renderImages();
    controls();
  } catch (error) {
    say(error.message, "error");
  }
}

async function login(token) {
  state.token = token.trim();
  $("login-error").textContent = "";
  try {
    [state.library, state.modelOptions] = await Promise.all([json("/api/projects"), json("/api/models")]);
    sessionStorage.setItem("makelabel-access", state.token);
    state.models = JSON.parse(localStorage.getItem("makelabel-models") || "{}");
    $("login").hidden = true;
    $("workbench").hidden = false;
    render();
    const recent = sessionStorage.getItem("makelabel-project");
    if (state.library.projects.some((project) => project.id === recent)) await openProject(recent);
  } catch (error) {
    sessionStorage.removeItem("makelabel-access");
    $("login-error").textContent = error.message;
  }
}

async function openProject(id) {
  if (state.busy || !await flush()) return;
  const entry = state.library.projects.find((project) => project.id === id);
  if (!entry) throw new Error("找不到该项目。");
  busy(true);
  let project;
  try {
    project = await json("/api/projects/" + id);
    Object.assign(state, {project, projectId: id, projectName: entry.name, index: null, doc: null, continuous: false,
      image: null, dirty: false, selected: null, layerPick: null, drawing: [], hints: [], box: null,
      preview: null, undo: [], redo: []});
    $("filter").value = "";
    $("search").value = "";
    hideDownload();
    $("class").replaceChildren(...project.classes.map((name, i) => new Option(i + " · " + name, i)));
    sessionStorage.setItem("makelabel-project", id);
  } finally {
    busy(false);
  }
  if (project?.images.length) await openImage(project.images[0].index);
}

async function chooseProject() {
  try {
    state.library = await json("/api/projects");
    const entries = state.library.projects;
    $("project-select").replaceChildren(...entries.map((row) => new Option(row.name + " · " + row.count + " 张", row.id)));
    if (state.projectId) $("project-select").value = state.projectId;
    $("confirm-project").disabled = !entries.length;
    $("project-error").textContent = entries.length ? "" : "目前没有已保存项目，请先导入图片文件夹。";
    $("project-dialog").showModal();
  } catch (error) { say(error.message, "error"); }
}

const imageType = /\.(jpe?g|png|bmp|tiff?|webp)$/i;
const relativeFile = (file) => file.webkitRelativePath.split("/").slice(1).join("/") || file.name;

function beginImport() {
  $("import-form").reset();
  $("import-error").textContent = "";
  $("upload-progress").hidden = true;
  $("import-dialog").showModal();
}

async function uploadProject(event) {
  event.preventDefault();
  if (state.upload) return;
  if (!await flush()) {
    $("import-error").textContent = "请先处理当前图的未保存修改。";
    return;
  }
  const images = Array.from($("image-folder").files).filter((file) => imageType.test(file.name));
  const nativeFiles = Array.from($("native-folder").files);
  const classes = $("new-project-classes").value.split(/[,，]/).map((v) => v.trim()).filter(Boolean);
  const name = $("new-project-name").value.trim();
  const progress = $("upload-progress");
  const controller = new AbortController();
  let uploadId;
  state.upload = controller;
  $("create-project").disabled = true;
  $("import-error").textContent = "";
  progress.hidden = false;
  progress.value = 0;
  progress.max = Math.max(images.length, 1);
  try {
    let nativeLabels = [];
    if (nativeFiles.length) {
      const config = nativeFiles.find((file) => relativeFile(file) === "project.json");
      if (!config) throw new Error("已有项目文件夹中没有 project.json。");
      const original = JSON.parse(await config.text());
      if (JSON.stringify(original.classes) !== JSON.stringify(classes)) throw new Error("类别及顺序须与原项目一致。");
      nativeLabels = nativeFiles.filter((file) => /^annotations\/[a-f0-9]+\.json$/i.test(relativeFile(file)));
    }
    const {id} = await json("/api/imports", {method: "POST",
      body: JSON.stringify({name, classes, count: images.length})});
    uploadId = id;
    const base = "/api/imports/" + id;
    const signal = controller.signal;
    progress.max = images.length + nativeLabels.length + 1;
    for (const image of images) {
      await request(base + "/file?path=" + encodeURIComponent(relativeFile(image)), {method: "PUT", body: image, signal});
      progress.value++;
    }
    for (const file of nativeLabels) {
      await request(base + "/annotation", {method: "POST", body: await file.text(), signal});
      progress.value++;
    }
    const imported = await json(base + "/finish", {method: "POST", signal});
    uploadId = null;
    progress.value++;
    state.library = await json("/api/projects");
    state.drawing = [];
    state.preview = null;
    $("import-dialog").close();
    await openProject(imported.id);
    say("已导入 " + images.length + " 张图片。");
  } catch (error) {
    $("import-error").textContent = controller.signal.aborted ? "已取消上传。" : error.message;
    if (uploadId) await json("/api/imports/" + uploadId + "/cancel", {method: "POST"}).catch(() => {});
  } finally {
    state.upload = null;
    $("create-project").disabled = false;
  }
}

const modelNames = {
  confidence: "检测置信度", tile_size: "切块尺寸", inference_size: "推理尺寸",
  overlap_ratio: "切块重叠比例", mask_iou_threshold: "轮廓去重 IoU",
  max_detections_per_tile: "单区域最大目标数", max_regions: "每张图最大区域数",
  max_review_rounds: "边界复查轮数", sam_batch: "SAM 每批框数", box_expand_ratio: "SAM 框扩展比例",
};

async function openModels() {
  try {
    const options = await json("/api/models");
    state.modelOptions = options;
    const fields = $("models-fields");
    fields.replaceChildren();
    const add = (key, name, input) => {
      const label = document.createElement("label");
      label.textContent = name;
      input.name = key;
      label.append(input);
      fields.append(label);
    };
    for (const [key, name, values] of [
      ["yolo", "YOLO 分割权重", options.yolo],
      ["sam", "SAM 权重", options.sam],
      ["sam_type", "SAM 架构", ["vit_b", "vit_l", "vit_h"].map(id => ({id, name: id, available: true}))],
      ["device", "计算设备", ["auto", "cuda", "cpu"].map(id => ({id, name: id, available: true}))],
    ]) {
      const select = document.createElement("select");
      select.replaceChildren(...values.map((value) => {
        const option = new Option(value.name, value.id);
        option.disabled = !value.available;
        return option;
      }));
      if (!values.length) select.append(new Option("主机未配置", ""));
      const current = state.models[key] ?? options.defaults[key] ?? "default";
      if (values.some((option) => option.id === current)) select.value = current;
      add(key, name, select);
    }
    for (const [key, name] of Object.entries(modelNames)) {
      const input = document.createElement("input");
      input.type = "number";
      [input.min, input.max] = options.limits[key];
      input.step = "any";
      input.value = state.models[key] ?? options.defaults[key];
      input.required = true;
      add(key, name, input);
    }
    $("models-error").textContent = "";
    $("models-dialog").showModal();
  } catch (error) { say(error.message, "error"); }
}

async function saveModels(event) {
  event.preventDefault();
  const values = Object.fromEntries(Array.from(new FormData(event.currentTarget))
    .filter(([, value]) => value !== "").map(([key, value]) => [key, key in modelNames ? Number(value) : value]));
  try {
    state.modelOptions = await json("/api/models", {method: "POST", body: JSON.stringify(values)});
    state.models = values;
    localStorage.setItem("makelabel-models", JSON.stringify(values));
    $("models-dialog").close();
    controls();
    say("模型设置已保存。");
  } catch (error) { $("models-error").textContent = error.message; }
}

const jobStages = {export: "导出图片与标签", backup: "打包本机标注", zip: "打包 ZIP", load_yolo: "加载 YOLO", load_sam: "加载 SAM",
  overview: "整图定位", tiles: "切块识别", review: "复查边界", merge: "合并轮廓", encode: "编码图片", sam: "分割轮廓"};

function supportsFilePicker() {
  return window.isSecureContext && typeof window.showSaveFilePicker === "function";
}

function hideDownload() {
  $("download").hidden = true;
  $("download-help").hidden = true;
  $("local-destination").hidden = true;
}

async function chooseLocalDestination() {
  const link = $("download");
  const url = link.getAttribute("href");
  const filename = link.download;
  $("local-destination").disabled = true;
  try {
    const file = await window.showSaveFilePicker({
      id: "makelabel-labels", suggestedName: filename,
      types: [{description: "标注 ZIP", accept: {"application/zip": [".zip"]}}],
    });
    const response = await request(url);
    await response.body.pipeTo(await file.createWritable());
    if (link.getAttribute("href") === url) say("已保存到本机 · " + file.name);
  } catch (error) {
    if (error.name !== "AbortError") say("本机写入失败，可以右键 ZIP 链接另存为。", "error");
  } finally {
    $("local-destination").disabled = false;
  }
}

async function runJob(action, body) {
  if (state.busy || !await flush()) return;
  busy(true);
  say("主机正在准备任务…");
  hideDownload();
  try {
    const {id} = await json(projectRoute(action), {method: "POST", body: JSON.stringify(body)});
    state.job = id;
    $("cancel-job").disabled = false;
    controls();
    let status;
    do {
      status = await json("/api/jobs/" + id);
      if (status.state === "running") {
        const p = status.progress;
        const image = p.image_total ? "第 " + p.image_index + "/" + p.image_total + " 张 · " : "";
        say(image + (jobStages[p.stage] || "正在准备") + (p.total ? " " + p.completed + "/" + p.total : ""));
        await new Promise((resolve) => setTimeout(resolve, 550));
      }
    } while (status.state === "running");
    if (status.state === "error") throw new Error(status.error);
    if (status.state === "cancelled") {
      if (action === "/batch") await refreshImages();
      say("任务已取消，已完成的标注已保存。");
    } else if (status.result.download) {
      const local = action === "/local-backup";
      $("download").href = status.result.download;
      $("download").download = status.result.filename || "makelabel-dataset.zip";
      $("download").textContent = local ? "标注 ZIP · " + status.result.filename : "下载导出的数据集";
      $("download").hidden = false;
      if (local) {
        $("local-destination").hidden = !supportsFilePicker();
        $("download-help").hidden = false;
        say("标注包已生成 · " + status.result.images + " 张已保存的图片。");
      } else {
        const enhanced = status.result.augmented ? "（含 " + status.result.augmented + " 张增强图）" : "";
        say("导出完成 · 训练 " + status.result.train + " 张" + enhanced + " · 验证 " + status.result.val + " 张。");
      }
    } else {
      const message = "批量标注完成 · 已处理 " + status.result.processed + " 张，跳过 " + status.result.skipped + " 张。";
      busy(false);
      await refreshImages();
      if (state.doc && !state.dirty) await openImage(state.index, true);
      say(message);
    }
  } catch (error) { say(error.message, "error"); }
  finally { state.job = null; busy(false); }
}

async function cancelJob() {
  if (!state.job) return;
  try {
    $("cancel-job").disabled = true;
    await json("/api/jobs/" + state.job + "/cancel", {method: "POST"});
    say("正在取消，等待当前图片处理结束…");
  } catch (error) { $("cancel-job").disabled = false; say(error.message, "error"); }
}

async function importLabels(file) {
  if (!file || !state.doc || state.busy) return;
  if (state.doc.annotations.length && !window.confirm("用导入的标签替换当前标注？可通过撤销恢复。")) return;
  busy(true);
  try {
    const result = await json(route("import"), {method: "POST",
      body: JSON.stringify({revision: state.doc.revision, image_stamp: state.doc.image_stamp, text: await file.text()})});
    const before = capture();
    state.doc.annotations = result.annotations;
    state.selected = null;
    record(before);
    say("已导入 " + result.annotations.length + " 个轮廓。");
  } catch (error) { say(error.message, "error"); }
  finally { busy(false); }
}

async function simplify() {
  const annotation = selection();
  if (!annotation || state.busy) return;
  busy(true);
  try {
    const {points} = await json(route("simplify"), {method: "POST",
      body: JSON.stringify({revision: state.doc.revision, image_stamp: state.doc.image_stamp, annotation})});
    const before = capture();
    annotation.points = points;
    manual(annotation);
    record(before);
  } catch (error) { say(error.message, "error"); }
  finally { busy(false); }
}

function capture() {
  return {annotations: structuredClone(state.doc.annotations), warning: state.doc.warning, reviewed: state.doc.reviewed};
}

function record(before) {
  state.undo.push(before);
  if (state.undo.length > 40) state.undo.shift();
  state.redo.length = 0;
  state.dirty = true;
  state.doc.reviewed = false;
  state.layerPick = null;
  render();
  queueSave();
}

function queueSave() {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => {
    if (!state.dirty) return;
    if (state.busy || state.gesture) queueSave();
    else if (!state.drawing.length && !state.preview) save(false);
  }, 1600);
}

function travelHistory(from, to) {
  if (state.busy || !from.length) return;
  to.push(capture());
  Object.assign(state.doc, from.pop());
  state.selected = null;
  state.layerPick = null;
  state.dirty = true;
  render();
  queueSave();
}

function selection() {
  return state.doc?.annotations.find((ann) => ann.id === state.selected);
}

function select(annotation, layerPick = null) {
  if (state.busy) return;
  state.selected = annotation?.id ?? null;
  state.layerPick = layerPick;
  if (annotation) $("class").value = annotation.class_id;
  renderObjects();
  if (layerPick) $("object-list").querySelector(".active")?.scrollIntoView({block: "nearest"});
  controls();
  draw();
}

function manual(annotation) {
  Object.assign(annotation, {source: "manual", confidence: null, warning: ""});
}

function cleanPoints(points) {
  return points.filter((point, i) => !i || point[0] !== points[i - 1][0] || point[1] !== points[i - 1][1]);
}

function turn(a, b, c) {
  return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
}

function segmentsMeet(a, b, c, d) {
  for (const axis of [0, 1]) {
    if (Math.max(a[axis], b[axis]) < Math.min(c[axis], d[axis]) ||
        Math.max(c[axis], d[axis]) < Math.min(a[axis], b[axis])) return false;
  }
  return turn(a, b, c) * turn(a, b, d) <= 0 && turn(c, d, a) * turn(c, d, b) <= 0;
}

function drawingProblem(points) {
  if (points.length < 3) return "轮廓至少需要 3 个顶点，请重新描边。";
  if (points.length > 10000) return "轮廓顶点过多，请重新描边。";
  // Pointer coordinates are recorded to a tenth of a pixel. Use that integer
  // grid to distinguish a straight edge from a tiny floating-point turn.
  const vertices = points.map((point) => point.map((value) => Math.round(value * 10)));
  const size = vertices.length;
  const crossed = "轮廓边线交叉或重合，请重新描边。";
  let twiceArea = 0;
  for (let i = 0; i < size; i++) {
    const a = vertices[i], b = vertices[(i + 1) % size], c = vertices[(i + 2) % size];
    twiceArea += a[0] * b[1] - b[0] * a[1];
    // Adjacent edges may share a corner, but they cannot retrace one another.
    if (turn(a, b, c) === 0 && (a[0] - b[0]) * (c[0] - b[0]) + (a[1] - b[1]) * (c[1] - b[1]) > 0) {
      return crossed;
    }
    for (let j = i + 2; j < size - (i === 0 ? 1 : 0); j++) {
      if (segmentsMeet(a, b, vertices[j], vertices[(j + 1) % size])) return crossed;
    }
  }
  // The server's minimum area is 0.5 square pixels.
  return Math.abs(twiceArea) < 100 ? "轮廓面积太小，请重新描边。" : "";
}

function finishDrawing() {
  const points = cleanPoints(state.drawing);
  state.drawing = [];
  if (points.length > 1 && points[0].every((v, i) => v === points.at(-1)[i])) points.pop();
  const problem = drawingProblem(points);
  if (problem) {
    draw();
    say(problem, "warning");
    return;
  }
  const before = capture();
  const id = Array.from(crypto.getRandomValues(new Uint8Array(16)), (n) => n.toString(16).padStart(2, "0")).join("");
  const annotation = {id, points, class_id: Number($("class").value)};
  manual(annotation);
  state.doc.annotations.push(annotation);
  state.selected = id;
  record(before);
  say("已添加石块。");
}

function deleteObject() {
  if (state.busy || !selection()) return;
  const before = capture();
  state.doc.annotations = state.doc.annotations.filter((ann) => ann.id !== state.selected);
  state.selected = null;
  record(before);
}

function boxBetween([x, y], [otherX, otherY]) {
  return [Math.min(x, otherX), Math.min(y, otherY), Math.max(x, otherX), Math.max(y, otherY)];
}

function insideBox(annotation, [left, top, right, bottom]) {
  return annotation.points.every(([x, y]) => x >= left && x <= right && y >= top && y <= bottom);
}

function deleteInBox(box) {
  const [left, top, right, bottom] = box;
  if (right === left || bottom === top) return;
  const remaining = state.doc.annotations.filter((annotation) => !insideBox(annotation, box));
  const removed = state.doc.annotations.length - remaining.length;
  if (!removed) {
    say("框内没有完整包含的掩膜。");
    return;
  }
  const before = capture();
  state.doc.annotations = remaining;
  if (!selection()) state.selected = null;
  record(before);
  say("已批量删除 " + removed + " 个掩膜。按 Z 可撤销。");
}

function changeTool(name) {
  if (state.busy || !state.doc || (["box", "points"].includes(name) && !hasModel("sam"))) return;
  if (state.drawing.length && state.tool !== name && !window.confirm("放弃正在绘制的轮廓？")) return;
  if (state.continuous) stopContinuous();
  if (state.tool !== name) state.drawing = [];
  if (state.tool !== name && (state.preview || name === "delete-box")) clearHints();
  state.tool = name;
  state.layerPick = null;
  controls();
  draw();
}

function stopContinuous() {
  state.continuous = false;
  if (state.gesture?.kind === "box") state.gesture = null;
  clearHints();
  say("已退出连续标注。");
}

function toggleContinuous() {
  if (state.continuous) {
    stopContinuous();
    return;
  }
  if (!state.doc || state.busy || state.gesture || !hasModel("sam")) return;
  if (state.preview && !window.confirm("放弃当前预览并进入连续标注？")) return;
  changeTool("box");
  if (state.tool !== "box") return;
  state.continuous = true;
  clearHints();
  say("连续标注已开启。拖框松手即可添加轮廓。");
}

async function flush() {
  if (state.drawing.length || state.preview) {
    if (!window.confirm("放弃尚未完成的描边或预览后继续？")) return false;
    state.drawing = [];
    clearHints();
  }
  return !state.dirty || await save(false);
}

async function save(reviewed) {
  if (state.busy || !state.doc || (!reviewed && !state.dirty)) return false;
  if (state.drawing.length || state.preview) {
    say("请先完成描边，或采用、清除分割预览。", "warning");
    return false;
  }
  if (reviewed && !state.doc.annotations.length && !window.confirm("确认将没有标注的图片作为空图审核？")) return false;
  const desiredReview = reviewed || state.doc.reviewed;
  clearTimeout(saveTimer);
  busy(true);
  try {
    const result = await json(route("labels"), {
      method: "PUT",
      body: JSON.stringify({revision: state.doc.revision, image_stamp: state.doc.image_stamp,
        annotations: state.doc.annotations, warning: state.doc.warning, reviewed: desiredReview}),
    });
    state.doc.revision = result.revision;
    state.doc.reviewed = desiredReview;
    state.dirty = false;
    state.project.images[state.index].state = result.state;
    say(reviewed ? "已审核并保存。" : "标注已保存。");
    return true;
  } catch (error) {
    say(error.message, error.status === 409 ? "warning" : "error");
    return false;
  } finally {
    busy(false);
  }
}

function clearHints(announce = false) {
  Object.assign(state, {hints: [], box: null, preview: null});
  if (announce) say(state.doc.warning || "");
  controls();
  draw();
}

async function infer(mode, replace = false, continuous = false) {
  const trigger = mode === "auto" ? "auto" : replace ? "resegment" : "sam";
  if (state.busy || !state.doc || $(trigger).disabled) return;
  if (state.drawing.length) { say("请先完成当前描边。", "warning"); return; }
  if (mode === "auto") {
    if (state.preview) { say("请先处理当前分割预览。", "warning"); return; }
    if (state.doc.annotations.length &&
        !window.confirm("重新自动标注会替换当前图片的轮廓，原结果可撤销恢复。继续吗？")) return;
    if (!await flush()) return;
  }
  const body = {revision: state.doc.revision, image_stamp: state.doc.image_stamp, models: state.models};
  let target = null;
  if (mode === "sam") {
    body.class_id = Number($("class").value);
    body.points = state.hints.map((hint) => hint.point);
    body.labels = state.hints.map((hint) => hint.label);
    body.box = state.box;
    const selected = replace ? selection() : null;
    if (selected) {
      body.class_id = selected.class_id;
      target = selected.id;
    }
    if (!body.box && selected) {
      const xs = selected.points.map((p) => p[0]), ys = selected.points.map((p) => p[1]);
      body.box = [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
    }
  }
  busy(true);
  say(continuous ? "正在分割当前框…" :
    mode === "auto" ? "主机正在自动标注当前图片…" : "主机正在计算分割预览…");
  try {
    const result = await json(route(mode), {method: "POST", body: JSON.stringify(body)});
    if (continuous && !state.continuous) return;
    if (mode === "auto") {
      const before = capture();
      state.doc.annotations = result.annotations;
      state.doc.warning = result.warning;
      state.selected = null;
      clearHints();
      record(before);
      busy(false);
      if (await save(false)) say(result.warning || "自动标注完成，请人工审核。", result.warning ? "warning" : "");
      return;
    }
    if (continuous) {
      if (!result.annotations.length) {
        clearHints();
        say("该框未生成有效轮廓，请重新框选。", "warning");
        return;
      }
      state.preview = {...result, mode, target};
      busy(false);
      applyPreview();
      say("已添加 " + result.annotations.length + " 个轮廓，可继续框选。");
      return;
    }
    state.preview = {...result, mode, target};
    say(result.annotations.length ?
      "已生成 " + result.annotations.length + " 个轮廓预览。" + (result.warning ? " " + result.warning : "") :
      "没有检测到有效轮廓。", result.warning || !result.annotations.length ? "warning" : "");
  } catch (error) {
    if (continuous && !state.continuous) return;
    if (continuous) clearHints();
    say(error.message, "error");
  } finally {
    if (state.busy) busy(false);
  }
}

function applyPreview() {
  const preview = state.preview;
  if (state.busy || !preview?.annotations.length) return;
  const before = capture();
  state.doc.annotations = state.doc.annotations.filter((ann) => ann.id !== preview.target).concat(preview.annotations);
  state.selected = preview.annotations.length === 1 ? preview.annotations[0].id : null;
  clearHints();
  record(before);
  say("已采用预览，请检查轮廓后保存。");
}

function fit() {
  if (!state.image) return;
  const width = canvas.clientWidth, height = canvas.clientHeight;
  if (!width || !height) return;
  const scale = Math.max(.02, Math.min((width - 20) / state.image.width, (height - 20) / state.image.height));
  state.view = {scale, x: (width - state.image.width * scale) / 2, y: (height - state.image.height * scale) / 2};
  state.layerPick = null;
  controls();
  draw();
}

function path(points, close) {
  if (!points.length) return;
  ctx.beginPath();
  ctx.moveTo(points[0][0], points[0][1]);
  for (const [x, y] of points.slice(1)) ctx.lineTo(x, y);
  if (close) ctx.closePath();
}

function draw() {
  const width = canvas.clientWidth, height = canvas.clientHeight;
  if (!width || !height) return;
  const ratio = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
  }
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  if (!state.image) return;
  const {x, y, scale} = state.view, unit = 1 / scale;
  ctx.translate(x, y);
  ctx.scale(scale, scale);
  ctx.drawImage(state.image, 0, 0);
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, state.image.width, state.image.height);
  ctx.clip();
  const shade = Number($("opacity").value) / 100;
  const deletionBox = state.gesture?.kind === "delete-box" ? state.gesture.box : null;
  const selected = selection();
  let deletionCount = 0;
  for (const ann of state.doc.annotations) {
    const deleting = deletionBox && insideBox(ann, deletionBox);
    if (ann === selected && !deleting) continue;
    if (deleting) deletionCount++;
    path(ann.points, true);
    ctx.lineWidth = (deleting ? 2.2 : 1.1) * unit;
    ctx.fillStyle = deleting ? "rgba(240,95,81,.29)" : "rgba(76,222,185," + shade + ")";
    ctx.strokeStyle = deleting ? "#ff9b8b" : "#53d7b8";
    ctx.fill();
    ctx.stroke();
  }
  // Highlight the active mask above the stack without changing annotation order.
  if (selected && (!deletionBox || !insideBox(selected, deletionBox))) {
    path(selected.points, true);
    ctx.lineWidth = 2.2 * unit;
    ctx.fillStyle = "rgba(251,229,153,.27)";
    ctx.strokeStyle = "#ffe598";
    ctx.fill();
    ctx.stroke();
    if (state.tool === "select") {
      ctx.fillStyle = "#fff5cf";
      for (const [vx, vy] of selected.points) {
        ctx.fillRect(vx - 2.5 * unit, vy - 2.5 * unit, 5 * unit, 5 * unit);
      }
    }
  }
  ctx.lineWidth = 1.6 * unit;
  ctx.strokeStyle = "#f5d175";
  ctx.setLineDash([5 * unit, 4 * unit]);
  for (const ann of state.preview?.annotations || []) {
    path(ann.points, true);
    ctx.stroke();
  }
  const box = state.gesture?.kind === "box" ? state.gesture.box : state.box;
  if (box) ctx.strokeRect(box[0], box[1], box[2] - box[0], box[3] - box[1]);
  if (deletionBox) {
    const [left, top, right, bottom] = deletionBox;
    ctx.strokeStyle = "#ff9b8b";
    ctx.strokeRect(left, top, right - left, bottom - top);
    $("tool-tip").textContent = "松手将删除 " + deletionCount + " 个掩膜 · Esc 取消";
  }
  ctx.setLineDash([]);
  for (const {point, label} of state.hints) {
    ctx.beginPath();
    ctx.arc(point[0], point[1], 4 * unit, 0, Math.PI * 2);
    ctx.fillStyle = label ? "#53e9ac" : "#ff7a83";
    ctx.fill();
  }
  if (state.drawing.length) {
    const points = state.cursor ? [...state.drawing, state.cursor] : state.drawing;
    path(points, false);
    ctx.strokeStyle = "#fff5cf";
    ctx.stroke();
    if (state.gesture?.kind === "freehand" && points.length > 1) {
      ctx.setLineDash([4 * unit, 4 * unit]);
      ctx.strokeStyle = "#f5d175";
      path([points.at(-1), points[0]], false);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }
  ctx.restore();
  $("zoom").textContent = Math.round(scale * 100) + "%";
}

function localPoint(event, clamp = false) {
  const rect = canvas.getBoundingClientRect(), {x, y, scale} = state.view;
  const point = [(event.clientX - rect.left - x) / scale, (event.clientY - rect.top - y) / scale];
  if (!clamp) return point;
  return point.map((v, i) => Math.round(Math.min(Math.max(v, 0), i ? state.image.height : state.image.width) * 10) / 10);
}

function includesPoint(points, [x, y]) {
  let inside = false;
  for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
    const [a, b] = points[i], [c, d] = points[j];
    if (x >= Math.min(a, c) && x <= Math.max(a, c) && y >= Math.min(b, d) && y <= Math.max(b, d) &&
        Math.abs((c - a) * (y - b) - (d - b) * (x - a)) <= 1e-7) return true;
    if ((b > y) !== (d > y) && x < (c - a) * (y - b) / (d - b) + a) inside = !inside;
  }
  return inside;
}

function selectAt(point, vertex = null) {
  const hits = state.doc.annotations.filter((ann) => includesPoint(ann.points, point)).reverse();
  if (hits.length < 2) {
    select(vertex || hits[0]);
    return;
  }
  const ids = hits.map((ann) => ann.id);
  const previous = state.layerPick;
  const repeat = previous && ids.length === previous.ids.length && ids.every((id, i) => id === previous.ids[i])
    && Math.hypot(point[0] - previous.point[0], point[1] - previous.point[1]) * state.view.scale <= 8;
  const index = repeat ? (previous.index + 1) % hits.length : 0;
  select(hits[index], {ids, index, point: repeat ? previous.point : point});
}

function nearestVertex(annotation, [x, y]) {
  let closest = -1, best = 7 / state.view.scale;
  for (const [i, [a, b]] of annotation.points.entries()) {
    const distance = Math.hypot(a - x, b - y);
    if (distance <= best) { best = distance; closest = i; }
  }
  return closest;
}

function insertVertex(event) {
  const ann = selection();
  if (state.busy || state.tool !== "select" || !ann || (state.layerPick && !event.altKey)) return;
  const [x, y] = localPoint(event, true);
  let position = -1, limit = 7 / state.view.scale, projected;
  for (const [i, [ax, ay]] of ann.points.entries()) {
    const [bx, by] = ann.points[(i + 1) % ann.points.length];
    const dx = bx - ax, dy = by - ay, size = dx * dx + dy * dy;
    if (!size) continue;
    const fraction = ((x - ax) * dx + (y - ay) * dy) / size;
    if (fraction <= .02 || fraction >= .98) continue;
    const point = [ax + fraction * dx, ay + fraction * dy];
    const distance = Math.hypot(x - point[0], y - point[1]);
    if (distance < limit) { position = i + 1; projected = point; limit = distance; }
  }
  if (position < 0) return;
  const before = capture();
  ann.points.splice(position, 0, projected);
  manual(ann);
  record(before);
}

canvas.addEventListener("pointerdown", (event) => {
  if (state.busy || !state.doc) return;
  canvas.focus({preventScroll: true});
  if (event.button === 1 || (event.button === 0 && state.space)) {
    event.preventDefault();
    state.layerPick = null;
    controls();
    state.gesture = {kind: "pan", x: event.clientX - state.view.x, y: event.clientY - state.view.y};
    canvas.setPointerCapture(event.pointerId);
    return;
  }
  const [x, y] = localPoint(event);
  if (x < 0 || y < 0 || x > state.image.width || y > state.image.height) return;
  const point = localPoint(event, true);
  if (state.tool === "points" && [0, 2].includes(event.button)) {
    if (event.altKey && event.button === 0) {
      const distance = (hint) => Math.hypot(hint.point[0] - x, hint.point[1] - y);
      const nearest = state.hints.reduce((best, hint) => !best || distance(hint) < distance(best) ? hint : best, null);
      if (nearest && distance(nearest) * state.view.scale <= 9) {
        state.hints = state.hints.filter((hint) => hint !== nearest);
        state.preview = null;
        controls();
        draw();
      }
      return;
    }
    if (state.hints.length >= 32) { say("最多可添加 32 个提示点。", "warning"); return; }
    state.hints.push({point, label: event.button === 0 ? 1 : 0});
    state.preview = null;
    controls();
    draw();
    return;
  }
  if (state.tool === "select") {
    const ann = selection(), vertex = ann ? nearestVertex(ann, point) : -1;
    if (event.altKey && event.button === 0 && ann) return;
    if (vertex >= 0 && event.button === 2 && ann.points.length > 3) {
      const before = capture();
      ann.points.splice(vertex, 1);
      manual(ann);
      record(before);
    } else if (vertex >= 0 && event.button === 0) {
      state.gesture = {kind: "vertex", ann, vertex, origin: point, before: capture(), changed: false};
      canvas.setPointerCapture(event.pointerId);
    } else if (event.button === 0) {
      selectAt(point);
    }
    return;
  }
  if (event.button !== 0) return;
  if (state.tool === "polygon") {
    if (event.detail <= 1) state.drawing.push(point);
    draw();
  } else {
    if (state.tool === "freehand") {
      state.drawing = [point];
      state.cursor = point;
    }
    state.gesture = {kind: state.tool, origin: point};
    canvas.setPointerCapture(event.pointerId);
  }
});

canvas.addEventListener("pointermove", (event) => {
  if (!state.image || state.busy) return;
  const point = localPoint(event, true);
  state.cursor = point;
  const gesture = state.gesture;
  if (gesture?.kind === "pan") {
    state.view.x = event.clientX - gesture.x;
    state.view.y = event.clientY - gesture.y;
  } else if (gesture?.kind === "vertex") {
    if (!gesture.changed && Math.hypot(point[0] - gesture.origin[0], point[1] - gesture.origin[1]) * state.view.scale < 3) return;
    const previous = gesture.ann.points[gesture.vertex];
    if (point[0] !== previous[0] || point[1] !== previous[1]) {
      gesture.ann.points[gesture.vertex] = point;
      gesture.changed = true;
    }
  } else if (gesture?.kind === "box" || gesture?.kind === "delete-box") {
    gesture.box = boxBetween(gesture.origin, point);
  } else if (gesture?.kind === "freehand") {
    const [x, y] = state.drawing.at(-1);
    if (Math.hypot(point[0] - x, point[1] - y) * state.view.scale >= 4) state.drawing.push(point);
  }
  if (gesture || state.drawing.length) draw();
});

canvas.addEventListener("pointerup", (event) => {
  const gesture = state.gesture;
  state.gesture = null;
  if (gesture?.kind === "freehand") {
    state.drawing.push(localPoint(event, true));
    finishDrawing();
  }
  if (gesture?.kind === "vertex") {
    if (gesture.changed) {
      manual(gesture.ann);
      record(gesture.before);
    } else {
      selectAt(gesture.origin, gesture.ann);
    }
  }
  if (gesture?.kind === "delete-box") deleteInBox(boxBetween(gesture.origin, localPoint(event, true)));
  if (gesture?.kind === "box" && gesture.box &&
      gesture.box[2] - gesture.box[0] > 2 && gesture.box[3] - gesture.box[1] > 2) {
    state.box = gesture.box;
    state.preview = null;
    if (state.continuous) {
      controls();
      infer("sam", false, true);
      return;
    }
  }
  controls();
  draw();
});

canvas.addEventListener("pointercancel", () => {
  if (state.gesture?.kind === "vertex") Object.assign(state.doc, state.gesture.before);
  if (state.gesture?.kind === "freehand") state.drawing = [];
  state.gesture = null;
  controls();
  draw();
});

canvas.addEventListener("dblclick", (event) => {
  if (state.tool === "polygon" && !state.busy) finishDrawing();
  else insertVertex(event);
});
canvas.addEventListener("contextmenu", (event) => event.preventDefault());
canvas.addEventListener("wheel", (event) => {
  if (!state.image) return;
  event.preventDefault();
  const [x, y] = localPoint(event);
  const scale = Math.min(12, Math.max(.03, state.view.scale * Math.exp(-event.deltaY * .0015)));
  state.view.x += x * (state.view.scale - scale);
  state.view.y += y * (state.view.scale - scale);
  state.view.scale = scale;
  state.layerPick = null;
  controls();
  draw();
}, {passive: false});

for (const item of toolButtons) item.onclick = () => changeTool(item.dataset.tool);
$("search").oninput = renderImages;
$("filter").onchange = renderImages;
$("refresh-list").onclick = refreshImages;
$("previous").onclick = () => navigate(-1);
$("next").onclick = () => navigate(1);
$("reload").onclick = () => openImage(state.index, true);
$("delete").onclick = deleteObject;
$("simplify").onclick = simplify;
$("undo").onclick = () => travelHistory(state.undo, state.redo);
$("redo").onclick = () => travelHistory(state.redo, state.undo);
$("fit").onclick = fit;
$("continuous").onclick = toggleContinuous;
$("opacity").oninput = draw;
$("sam").onclick = () => infer("sam");
$("resegment").onclick = () => infer("sam", true);
$("auto").onclick = () => infer("auto");
$("batch").onclick = () => runJob("/batch", {models: state.models});
$("cancel-job").onclick = cancelJob;
$("import-labels").onclick = () => $("labels-file").click();
$("labels-file").onchange = (event) => {
  const file = event.target.files[0];
  event.target.value = "";
  importLabels(file);
};
$("apply-preview").onclick = applyPreview;
$("clear-preview").onclick = () => clearHints(true);
$("save").onclick = () => save(false);
$("review").onclick = async () => { if (await save(true)) await navigate(1); };
$("class").onchange = () => {
  const ann = selection();
  if (!ann || state.busy || ann.class_id === Number($("class").value)) return;
  const before = capture();
  ann.class_id = Number($("class").value);
  manual(ann);
  record(before);
};
$("access-form").onsubmit = (event) => { event.preventDefault(); login($("access-code").value); };
$("import-project").onclick = $("empty-import").onclick = beginImport;
$("image-folder").onchange = (event) => {
  const first = event.target.files[0];
  const root = first?.webkitRelativePath.split("/")[0];
  if (root && !$("new-project-name").value.trim()) $("new-project-name").value = root.slice(0, 120);
};
$("native-folder").onchange = async (event) => {
  const manifest = Array.from(event.target.files).find((file) => relativeFile(file) === "project.json");
  if (!manifest) return;
  try {
    const config = JSON.parse(await manifest.text());
    if (Array.isArray(config.classes)) $("new-project-classes").value = config.classes.join(", ");
  } catch (error) { $("import-error").textContent = error.message; }
};
$("import-form").onsubmit = uploadProject;
$("open-project").onclick = chooseProject;
$("project-form").onsubmit = async (event) => {
  event.preventDefault();
  const projectId = $("project-select").value;
  $("project-dialog").close();
  try { await openProject(projectId); }
  catch (error) { say(error.message, "error"); }
};
$("model-settings").onclick = openModels;
$("models-form").onsubmit = saveModels;
$("save-local").onclick = () => {
  $("local-save-method").textContent = supportsFilePicker()
    ? "生成后点「选择本机保存位置」，也可以右键下载链接另存为。"
    : "生成后右键 ZIP 链接，选「链接另存为」，在下载窗口选择本机目录。";
  $("save-local-dialog").showModal();
};
$("save-local-form").onsubmit = (event) => {
  event.preventDefault();
  $("save-local-dialog").close();
  runJob("/local-backup", {include_images: $("backup-images").checked});
};
$("local-destination").onclick = chooseLocalDestination;
$("export-project").onclick = () => $("export-dialog").showModal();
$("export-augment").onchange = () => {
  const disabled = !$("export-augment").checked;
  $("augmentation-count").disabled = disabled;
  $("augmentation-mode").disabled = disabled;
};
$("export-form").onsubmit = (event) => {
  event.preventDefault();
  $("export-dialog").close();
  runJob("/export", {ratio: Number($("val-ratio").value), reviewed_only: !$("export-unreviewed").checked,
    grouped: $("export-grouped").checked,
    augmentation_count: $("export-augment").checked ? Number($("augmentation-count").value) : 0,
    augmentation_mode: $("augmentation-mode").value});
};
for (const close of document.querySelectorAll("[data-close]")) {
  close.onclick = () => {
    const dialog = close.closest("dialog");
    if (dialog.id === "import-dialog" && state.upload) { state.upload.abort(); return; }
    dialog.close();
  };
}
$("import-dialog").oncancel = (event) => {
  if (state.upload) { event.preventDefault(); state.upload.abort(); }
};

const shortcutButtons = Array.from(document.querySelectorAll("button[aria-keyshortcuts]"));
const shortcutCommands = new Map(shortcutButtons.flatMap((button) =>
  button.getAttribute("aria-keyshortcuts").split(" ").map((key) => [key, button])));

function showShortcuts() {
  const entries = shortcutButtons.map((button) => {
    const label = button.getAttribute("aria-label") || button.firstChild.textContent.trim();
    return [label, button.querySelector("kbd").textContent];
  });
  entries.push(
    ["闭合多边形", "Shift+D"], ["撤回最后一个多边形顶点", "Shift+X"],
    ["取消描边、清除提示", "Esc"], ["按住后用鼠标拖动画布", "空格"],
  );
  const content = entries.flatMap(([label, key]) => {
    const description = document.createElement("dt");
    const binding = document.createElement("dd");
    const kbd = document.createElement("kbd");
    description.textContent = label;
    kbd.textContent = key;
    binding.append(kbd);
    return [description, binding];
  });
  $("shortcut-list").replaceChildren(...content);
  $("shortcuts-dialog").showModal();
}

function shortcutKey(event) {
  const key = /^Key[A-Z]$/.test(event.code) ? event.code.slice(3) : event.key;
  return [
    event.altKey && "Alt", event.ctrlKey && "Control", event.metaKey && "Meta",
    event.shiftKey && "Shift", key.length === 1 ? key.toUpperCase() : key,
  ].filter(Boolean).join("+");
}

$("shortcuts").onclick = showShortcuts;

window.addEventListener("keydown", (event) => {
  const target = event.target;
  if (!state.doc || event.defaultPrevented || event.isComposing || event.key === "Process" ||
      document.querySelector("dialog[open]") ||
      (target instanceof Element && (target.isContentEditable || target.closest("input, select, textarea")))) return;

  const key = shortcutKey(event);
  const command = shortcutCommands.get(key);
  if (command) {
    event.preventDefault();
    if (event.repeat) return;
    if (command.id === "continuous") {
      command.click();
      return;
    }
    if (state.continuous) stopContinuous();
    if (!state.busy && !state.gesture) command.click();
    return;
  }
  if (state.continuous && (key === "Escape" || (key === " " && target.tagName !== "BUTTON"))) stopContinuous();
  if (key === "Escape" && state.gesture?.kind === "delete-box") {
    state.gesture = null;
    controls();
    draw();
    say("已取消框选删除。");
    return;
  }
  if (state.busy || state.gesture) return;
  if (state.tool === "polygon" && state.drawing.length &&
      ["Enter", "Backspace", "Shift+D", "Shift+X"].includes(key)) {
    event.preventDefault();
    if (event.repeat) return;
    if (key === "Enter" || key === "Shift+D") finishDrawing();
    else { state.drawing.pop(); draw(); }
  } else if (key === "Escape") {
    state.drawing = [];
    clearHints();
  } else if (key === " " && target.tagName !== "BUTTON") {
    event.preventDefault();
    state.space = true;
  }
});
window.addEventListener("keyup", (event) => { if (event.key === " ") state.space = false; });
window.addEventListener("blur", () => { state.space = false; });
window.addEventListener("beforeunload", (event) => {
  if (state.dirty || state.drawing.length || state.preview) { event.preventDefault(); event.returnValue = ""; }
});
new ResizeObserver(draw).observe($("viewport"));

const invitation = location.hash.slice(1);
if (invitation) history.replaceState(null, "", location.pathname);
const savedCode = invitation || sessionStorage.getItem("makelabel-access");
if (savedCode) login(savedCode);
