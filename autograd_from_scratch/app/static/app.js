"use strict";

const $ = (id) => document.getElementById(id);
// one colour per class, up to ten
const COLORS = [
  [37, 99, 235], [234, 88, 12], [22, 163, 74], [220, 38, 38], [147, 51, 234],
  [120, 83, 58], [219, 39, 119], [82, 82, 91], [161, 161, 0], [8, 145, 178],
];
const TOY = ["moons", "circles", "xor"];
const MAX_FRAMES = 1000;

let frames = []; // one snapshot per epoch, used by the time slider
let points = [];
let bounds = null;
let info = {}; // classes, axis names and split sizes of the current run
let playing = false;
let queue = Promise.resolve();

const learningRate = () => Number((10 ** Number($("lr").value)).toPrecision(2));
const rates = () => ({ lr: learningRate(), batch_size: Number($("batch_size").value) });

function config() {
  return {
    ...rates(),
    dataset: $("dataset").value,
    view: $("view").value,
    x_feature: Number($("x_feature").value || 0),
    y_feature: Number($("y_feature").value || 1),
    target: $("target").value || null,
    layers: Number($("layers").value),
    neurons: Number($("neurons").value),
    activation: $("activation").value,
    noise: Number($("noise").value),
    seed: Number($("seed").value),
  };
}

function showValues() {
  $("lr-out").value = learningRate();
  for (const id of ["layers", "neurons", "noise"]) $(id + "-out").value = $(id).value;
}

function status(text, isError = false) {
  $("status").textContent = text;
  $("status").className = isError ? "error" : "";
}

// Requests run one after another, so a late reply can never overwrite a newer one.
function send(path, body, mode) {
  queue = queue.then(async () => {
    try {
      const response = await fetch(path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(typeof data.detail === "string" ? data.detail : "Check the settings.");
      }
      if (mode === "csv") showTargets(data.columns);
      else if (mode === "test") showTest(data);
      else receive(data, mode);
    } catch (error) {
      setPlaying(false);
      status(error.message, true);
    }
  });
  return queue;
}

function receive(snapshot, mode) {
  points = snapshot.points;
  bounds = snapshot.bounds;
  const frame = {
    epoch: snapshot.epoch,
    loss: snapshot.loss,
    valLoss: snapshot.val_loss,
    matrix: snapshot.matrix,
    precision: snapshot.precision,
    recall: snapshot.recall,
    accuracy: snapshot.accuracy,
    grid: snapshot.grid,
    count: points.length,
    parameters: snapshot.parameters,
  };
  info = snapshot;
  $("test-result").textContent = ""; // it belonged to older weights
  if (mode === "reset") {
    frames = [frame];
    describeRun();
  } else if (mode === "point") frames[frames.length - 1] = frame;
  else frames.push(frame);
  if (frames.length > MAX_FRAMES) frames.shift();
  $("time").max = frames.length - 1;
  $("time").value = frames.length - 1;
  draw();
}

function draw() {
  const index = Number($("time").value);
  const frame = frames[index];
  if (!frame) return;
  const real = info.kind === "real";
  if (frame.grid) drawBoundary(frame);
  const train = frames.map((f) => f.loss);
  const series = real ? [train, frames.map((f) => f.valLoss)] : [train];
  const top = Math.max(...series.map((line) => Math.max(...line)));
  drawCurve($("loss"), real ? "Loss (blue train, orange validation)" : "Loss", series, top, index);
  drawCurve($("accuracy"), real ? "Validation accuracy" : "Accuracy", [frames.map((f) => f.accuracy)], 1, index);
  drawMatrix($("matrix"), frame);
  status(`Epoch ${frame.epoch} · loss ${frame.loss.toFixed(3)} · ${real ? "validation " : ""}accuracy ${(frame.accuracy * 100).toFixed(1)}% · ${frame.parameters} parameters`);
}

function drawBoundary(frame) {
  const canvas = $("boundary");
  const ctx = canvas.getContext("2d");
  const size = frame.grid.class.length;
  const cell = canvas.width / size;

  // Colour shows the predicted class; pale means the model is unsure.
  frame.grid.class.forEach((row, j) => {
    row.forEach((label, i) => {
      const strength = 0.08 + 0.5 * frame.grid.sure[j][i];
      const [r, g, b] = COLORS[label].map((c) => Math.round(255 + (c - 255) * strength));
      ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
      ctx.fillRect(Math.floor(i * cell), Math.floor(canvas.height - (j + 1) * cell), Math.ceil(cell) + 1, Math.ceil(cell) + 1);
    });
  });

  const [xMin, xMax, yMin, yMax] = bounds;
  for (const [x, y, label, heldOut] of points.slice(0, frame.count)) {
    ctx.beginPath();
    ctx.arc(((x - xMin) / (xMax - xMin)) * canvas.width, canvas.height - ((y - yMin) / (yMax - yMin)) * canvas.height, points.length > 500 ? 3 : 5, 0, 2 * Math.PI);
    ctx.fillStyle = `rgb(${COLORS[label].join(",")})`;
    ctx.fill();
    // validation points have a dark ring
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = heldOut ? "#111" : "#fff";
    ctx.stroke();
  }
}

// Names can come from an uploaded file, so they are only ever set as text.
function element(tag, text, className = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  node.className = className;
  return node;
}

function drawMatrix(table, frame) {
  const percent = (v) => (v === null ? "-" : `${Math.round(v * 100)}%`);
  const head = document.createElement("tr");
  head.append(element("th", "true \\ predicted"));
  info.classes.forEach((name) => head.append(element("th", name)));
  head.append(element("th", "recall"));
  const rows = frame.matrix.map((counts, i) => {
    const row = document.createElement("tr");
    row.append(element("th", info.classes[i]));
    counts.forEach((n, j) => row.append(element("td", n, n ? (i === j ? "hit" : "miss") : "")));
    row.append(element("td", percent(frame.recall[i])));
    return row;
  });
  const foot = document.createElement("tr");
  foot.append(element("th", "precision"));
  frame.precision.forEach((v) => foot.append(element("td", percent(v))));
  table.replaceChildren(head, ...rows, foot);
}

// Parts of the page that change only when a new run starts.
function describeRun() {
  const real = info.kind === "real";
  $("plot").hidden = !info.grid;
  $("test-controls").hidden = !real;
  $("point-controls").hidden = real;
  $("scores-title").textContent = real ? "Confusion matrix (validation rows)" : "Confusion matrix";
  const notes = real ? info.notes : [];
  $("split").textContent = real
    ? [`${info.split.train} train, ${info.split.val} validation, ${info.split.test} test rows`, ...notes].join(". ")
    : "";
  $("axes").textContent = info.axes ? `Across: ${info.axes[0]}. Up: ${info.axes[1]}.` + (real ? " Dark rings are validation rows." : "") : "";
  $("legend").replaceChildren(...info.classes.map((name, i) => {
    const item = element("span", "");
    const dot = element("i", "", "dot");
    dot.style.background = `rgb(${COLORS[i].join(",")})`;
    item.append(dot, name);
    return item;
  }));
  if (real && $("x_feature").options.length !== info.features.length) {
    fill($("x_feature"), info.features, 0);
    fill($("y_feature"), info.features, Math.min(1, info.features.length - 1));
  }
}

function fill(select, names, chosen) {
  select.replaceChildren(...names.map((name, i) => {
    const option = element("option", name);
    option.value = i;
    return option;
  }));
  select.value = chosen;
}

function showControls() {
  const name = $("dataset").value;
  const toy = TOY.includes(name);
  $("noise-control").hidden = !toy;
  $("view-controls").hidden = toy;
  $("csv-controls").hidden = name !== "csv";
  $("pair-controls").hidden = $("view").value !== "pair";
}

function showTargets(columns) {
  $("target").replaceChildren(...columns.map((name) => element("option", name)));
  $("target").value = columns[columns.length - 1];
  reset();
}

function showTest(score) {
  $("test-result").textContent = `Test accuracy ${(score.accuracy * 100).toFixed(1)}% on ${score.rows} rows. Use this as a final check, not for choosing settings.`;
}

function drawCurve(canvas, title, series, top, marker) {
  const values = series[0];
  const ctx = canvas.getContext("2d");
  const left = 40, right = canvas.width - 12, high = 30, low = canvas.height - 20;
  const ceiling = top > 0 ? top : 1;
  const x = (i) => left + (values.length > 1 ? (i / (values.length - 1)) * (right - left) : 0);
  const y = (v) => low - (v / ceiling) * (low - high);

  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#1d2430";
  ctx.font = "13px system-ui, sans-serif";
  ctx.fillText(title, left, 18);
  ctx.fillStyle = "#6b7382";
  ctx.fillText(ceiling.toFixed(2), 6, high + 4);
  ctx.fillText("0", 26, low + 4);

  ctx.strokeStyle = "#dde0e6";
  ctx.lineWidth = 1;
  ctx.strokeRect(left, high, right - left, low - high);

  ctx.lineWidth = 2;
  series.forEach((line, k) => {
    ctx.strokeStyle = k ? "#ea580c" : "#2563eb";
    ctx.beginPath();
    line.forEach((v, i) => (i ? ctx.lineTo(x(i), y(v)) : ctx.moveTo(x(i), y(v))));
    ctx.stroke();
  });

  ctx.fillStyle = "#ea580c";
  ctx.beginPath();
  ctx.arc(x(marker), y(values[marker]), 4, 0, 2 * Math.PI);
  ctx.fill();
}

function setPlaying(value) {
  playing = value;
  $("play").textContent = value ? "Pause" : "Play";
}

async function playLoop() {
  while (playing) {
    await send("/api/step", rates(), "step");
    await new Promise((resolve) => setTimeout(resolve, 30));
  }
}

function reset() {
  setPlaying(false);
  showControls();
  // A CSV run can start only once a file has been read.
  if ($("dataset").value === "csv" && !$("target").value) {
    status("Choose a CSV file to start.");
    return queue;
  }
  if (!$("fixed").checked) $("seed").value = Math.floor(Math.random() * 1000000);
  return send("/api/reset", config(), "reset");
}

$("play").onclick = () => {
  setPlaying(!playing);
  if (playing) playLoop();
};
$("step").onclick = () => {
  setPlaying(false);
  send("/api/step", rates(), "step");
};
$("reset").onclick = reset;
$("lr").oninput = showValues;
// Sensible starting values differ between toy and real data.
$("dataset").addEventListener("change", () => {
  const toy = TOY.includes($("dataset").value);
  $("x_feature").replaceChildren();
  $("y_feature").replaceChildren();
  $("layers").value = toy ? 2 : 1;
  $("neurons").value = toy ? 8 : 16;
  $("lr").value = toy ? -0.5 : -1;
  showValues();
});
for (const control of document.querySelectorAll(".restart")) {
  control.oninput = showValues;
  control.addEventListener("change", () => {
    // Typing a seed means "use exactly this one".
    if (control.id === "seed") $("fixed").checked = true;
    reset();
  });
}
$("time").oninput = () => {
  setPlaying(false);
  draw();
};
$("test").onclick = () => send("/api/test", {}, "test");
$("file").onchange = async () => {
  const file = $("file").files[0];
  if (!file) return;
  setPlaying(false);
  $("x_feature").replaceChildren(); // the new file has its own columns
  $("y_feature").replaceChildren();
  send("/api/csv", { text: await file.text() }, "csv");
};
$("boundary").onclick = (event) => {
  if (!bounds || info.kind !== "synthetic") return;
  const box = event.target.getBoundingClientRect();
  const [xMin, xMax, yMin, yMax] = bounds;
  const x = xMin + ((event.clientX - box.left) / box.width) * (xMax - xMin);
  const y = yMax - ((event.clientY - box.top) / box.height) * (yMax - yMin);
  const label = Number(document.querySelector("input[name=label]:checked").value);
  send("/api/point", { x, y, label }, "point");
};

showValues();
reset();
