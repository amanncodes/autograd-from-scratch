"use strict";

const $ = (id) => document.getElementById(id);
const COLORS = [[37, 99, 235], [234, 88, 12]]; // class 0, class 1
const MAX_FRAMES = 1000;

let frames = []; // one snapshot per epoch, used by the time slider
let points = [];
let bounds = null;
let playing = false;
let queue = Promise.resolve();

const learningRate = () => Number((10 ** Number($("lr").value)).toPrecision(2));
const rates = () => ({ lr: learningRate(), batch_size: Number($("batch_size").value) });

function config() {
  return {
    ...rates(),
    dataset: $("dataset").value,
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
      receive(data, mode);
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
    accuracy: snapshot.accuracy,
    grid: snapshot.grid,
    count: points.length,
    parameters: snapshot.parameters,
  };
  if (mode === "reset") frames = [frame];
  else if (mode === "point") frames[frames.length - 1] = frame;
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
  drawBoundary(frame);
  drawCurve($("loss"), "Loss", frames.map((f) => f.loss), Math.max(...frames.map((f) => f.loss)), index);
  drawCurve($("accuracy"), "Accuracy", frames.map((f) => f.accuracy), 1, index);
  status(`Epoch ${frame.epoch} · loss ${frame.loss.toFixed(3)} · accuracy ${(frame.accuracy * 100).toFixed(1)}% · ${frame.count} points · ${frame.parameters} parameters`);
}

function drawBoundary(frame) {
  const canvas = $("boundary");
  const ctx = canvas.getContext("2d");
  const size = frame.grid.length;
  const cell = canvas.width / size;

  // Colour shows the predicted class; pale means the model is unsure.
  frame.grid.forEach((row, j) => {
    row.forEach((p, i) => {
      const color = COLORS[p > 0.5 ? 1 : 0];
      const strength = 0.08 + 0.5 * Math.abs(p - 0.5) * 2;
      const [r, g, b] = color.map((c) => Math.round(255 + (c - 255) * strength));
      ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
      ctx.fillRect(Math.floor(i * cell), Math.floor(canvas.height - (j + 1) * cell), Math.ceil(cell) + 1, Math.ceil(cell) + 1);
    });
  });

  const [xMin, xMax, yMin, yMax] = bounds;
  for (const [x, y, label] of points.slice(0, frame.count)) {
    ctx.beginPath();
    ctx.arc(((x - xMin) / (xMax - xMin)) * canvas.width, canvas.height - ((y - yMin) / (yMax - yMin)) * canvas.height, 5, 0, 2 * Math.PI);
    ctx.fillStyle = `rgb(${COLORS[label].join(",")})`;
    ctx.fill();
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = "#fff";
    ctx.stroke();
  }
}

function drawCurve(canvas, title, values, top, marker) {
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

  ctx.strokeStyle = "#2563eb";
  ctx.lineWidth = 2;
  ctx.beginPath();
  values.forEach((v, i) => (i ? ctx.lineTo(x(i), y(v)) : ctx.moveTo(x(i), y(v))));
  ctx.stroke();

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
for (const element of document.querySelectorAll(".restart")) {
  element.oninput = showValues;
  element.onchange = () => {
    // Typing a seed means "use exactly this one".
    if (element.id === "seed") $("fixed").checked = true;
    reset();
  };
}
$("time").oninput = () => {
  setPlaying(false);
  draw();
};
$("boundary").onclick = (event) => {
  if (!bounds) return;
  const box = event.target.getBoundingClientRect();
  const [xMin, xMax, yMin, yMax] = bounds;
  const x = xMin + ((event.clientX - box.left) / box.width) * (xMax - xMin);
  const y = yMax - ((event.clientY - box.top) / box.height) * (yMax - yMin);
  const label = Number(document.querySelector("input[name=label]:checked").value);
  send("/api/point", { x, y, label }, "point");
};

showValues();
reset();
