"use strict";
// The "Compare and tune" view: two networks, same dots. Uses app.js and inside.js.

let lab = null;
let lands = null;
let training = false;
let generation = 0; // replies from before the latest reset are ignored

const labNote = (text, isError = false) => {
  $("lab-note").textContent = text;
  $("lab-note").style.color = isError ? "#8f1d0c" : "";
};

function runConfig(key) {
  const config = {};
  for (const input of document.querySelectorAll(`.run[data-run=${key}] [data-key]`)) {
    const name = input.dataset.key;
    config[name] = input.type === "checkbox" ? input.checked : input.type === "number" ? Number(input.value) : input.value;
  }
  return config;
}

async function call(path, body) {
  const options = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Check the settings: a number is out of range.");
  return data;
}

function setTraining(value) {
  training = value;
  $("lab-train").textContent = value ? "Pause" : lab && !lab.done && lab.runs[0].epoch > 0 ? "Continue" : "Train both";
}

async function labReset() {
  const mine = ++generation;
  setTraining(false);
  try {
    const data = await call("/api/lab/reset", {
      dataset: $("lab-dataset").value,
      train_points: Number($("lab-points").value),
      noise: Number($("lab-noise").value),
      neurons: Number($("lab-neurons").value),
      seed: Number($("lab-seed").value),
      a: runConfig("a"),
      b: runConfig("b"),
    });
    if (mine !== generation) return;
    lab = data;
    lands = null;
    setTraining(false);
    drawLab();
    labNote("Both networks see the same few dots. Dots with a dark ring are never learned from. Press Train both.");
  } catch (error) {
    labNote(error.message, true);
  }
}

async function labTrain() {
  if (training) return setTraining(false);
  if (!lab || lab.done) await labReset();
  if (!lab) return;
  const mine = generation;
  setTraining(true);
  try {
    while (training && !lab.done) {
      const data = await call("/api/lab/step", {});
      if (mine !== generation) return;
      lab = data;
      drawLab();
      labNote(`Practising: round ${Math.max(...lab.runs.map((r) => r.epoch))} of 400.`);
    }
    setTraining(false);
    labNote(verdict());
    const data = await call("/api/lab/landscape");
    if (mine !== generation) return;
    lands = data;
    drawLab();
  } catch (error) {
    setTraining(false);
    labNote(error.message, true);
  }
}

function verdict() {
  const [a, b] = lab.runs;
  if (a.diverged || b.diverged) return "A network blew up. Lower its learning speed and start over.";
  const parts = [];
  for (const [name, run] of [["A", a], ["B", b]]) {
    if (run.val_loss > 2 * run.train_loss && run.val_loss > 0.3) {
      parts.push(`${name} memorised its dots (overfitting): mistake score ${run.train_loss.toFixed(2)} on those, but ${run.val_loss.toFixed(2)} on new ones.`);
    }
  }
  const gap = a.val_loss - b.val_loss;
  parts.push(Math.abs(gap) < 0.02 ? "On new dots they do about equally well." : `On new dots, ${gap > 0 ? "B" : "A"} does better (${Math.min(a.val_loss, b.val_loss).toFixed(2)} against ${Math.max(a.val_loss, b.val_loss).toFixed(2)}, lower is better).`);
  return parts.join(" ");
}

function drawLab() {
  if (!lab || view !== "lab") return;
  const highest = Math.max(1e-3, ...lab.runs.flatMap((r) => [...r.history.train, ...r.history.val]));
  ["a", "b"].forEach((key, k) => {
    const run = lab.runs[k];
    drawLabMap(`map-${key}`, run);
    drawLabCurve(`curve-${key}`, run, highest);
    const name = document.createElement("b");
    name.textContent = `Network ${key.toUpperCase()}`;
    const stopped = run.stopped_at === null ? "" : ` · stopped early, kept round ${run.stopped_at}`;
    const right = run.history.accuracy.length ? ` · ${Math.round(run.history.accuracy[run.history.accuracy.length - 1] * 100)}% of new dots right` : "";
    $(`title-${key}`).replaceChildren(name, run.stopped_at === null ? right : stopped);
  });
  drawLandscape();
}

function drawLabMap(id, run) {
  const { ctx, width, height } = prepare(id);
  if (!run.grid) {
    ctx.fillText("Blew up: learning speed too high.", 4, 16);
    return;
  }
  const side = Math.min(width, height);
  const left = (width - side) / 2, top = (height - side) / 2;
  const cell = side / run.grid.length;
  run.grid.forEach((row, j) => row.forEach((p, i) => {
    ctx.fillStyle = tint((p > 0.5 ? -1 : 1) * (0.1 + 0.5 * Math.abs(2 * p - 1)));
    ctx.fillRect(left + i * cell, top + side - (j + 1) * cell, cell + 0.7, cell + 0.7);
  }));
  const [xMin, xMax, yMin, yMax] = lab.bounds;
  for (const [x, y, label, held] of lab.points) {
    ctx.beginPath();
    ctx.arc(left + ((x - xMin) / (xMax - xMin)) * side, top + side - ((y - yMin) / (yMax - yMin)) * side, held ? 2.2 : 4, 0, 2 * Math.PI);
    ctx.fillStyle = rgb(COLORS[label]);
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.strokeStyle = held ? "#111" : "#fff";
    ctx.stroke();
  }
}

function drawLabCurve(id, run, highest) {
  const { ctx, width, height } = prepare(id);
  const left = 28, right = width - 4, high = 16, low = height - 4;
  ctx.fillText("Mistakes: blue learned dots, orange new dots", left, 11);
  ctx.fillText(highest.toFixed(1), 2, high + 8);
  ctx.fillText("0", 16, low);
  ctx.strokeStyle = "#e3d6ae";
  ctx.strokeRect(left, high, right - left, low - high);
  [run.history.train, run.history.val].forEach((line, k) => {
    ctx.strokeStyle = rgb(COLORS[k]);
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    // both networks share the same 400-round axis and the same height
    line.forEach((v, i) => {
      const x = left + (i / 400) * (right - left), y = low - (v / highest) * (low - high);
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    });
    ctx.stroke();
  });
}

function drawLandscape() {
  const { ctx, width, height } = prepare("landscape");
  const land = lands && lands[Number($("land-run").value)];
  if (!land) {
    ctx.fillText("Appears when training pauses or ends.", 4, 16);
    $("land-note").textContent = "";
    return;
  }
  const side = Math.min(width, height);
  const left = (width - side) / 2, top = (height - side) / 2;
  const cell = side / land.grid.length;
  const logs = land.grid.map((row) => row.map((v) => Math.log(v + 1e-3)));
  const lowest = Math.min(...logs.flat()), highest = Math.max(...logs.flat());
  logs.forEach((row, j) => row.forEach((v, i) => {
    const t = (v - lowest) / (highest - lowest || 1);
    // bands make it read like a contour map
    const band = Math.floor(t * 12) / 12;
    ctx.fillStyle = rgb([253, 249, 234].map((c, k) => Math.round(c + ([122, 78, 12][k] - c) * band)));
    ctx.fillRect(left + i * cell, top + side - (j + 1) * cell, cell + 0.7, cell + 0.7);
  }));
  // path points sit at grid samples, which are the centres of the cells
  const at = ([u, v]) => [left + cell / 2 + u * (side - cell), top + side - cell / 2 - v * (side - cell)];
  ctx.strokeStyle = "#1d4ed8";
  ctx.lineWidth = 2;
  ctx.beginPath();
  land.path.forEach((p, i) => (i ? ctx.lineTo(...at(p)) : ctx.moveTo(...at(p))));
  ctx.stroke();
  for (const [point, colour] of [[land.path[0], "#fff"], [land.path[land.path.length - 1], "#ea580c"]]) {
    ctx.beginPath();
    ctx.arc(...at(point), 5, 0, 2 * Math.PI);
    ctx.fillStyle = colour;
    ctx.fill();
    ctx.stroke();
  }
  $("land-note").textContent = `Darker is more mistakes (on learned dots). White is the start, orange the end. A flat slice showing ${Math.round(land.explained * 100)}% of the movement.`;
}

$("lab-train").onclick = labTrain;
$("lab-reset").onclick = labReset;
$("land-run").onchange = drawLandscape;
for (const control of document.querySelectorAll(".lab [data-key], .lab .bar input, .lab .bar select")) {
  control.onchange = labReset;
}
for (const button of document.querySelectorAll("nav button[data-view]")) {
  button.addEventListener("click", () => {
    if (view !== "lab") return setTraining(false);
    setPlaying(false);
    lab ? drawLab() : labReset();
  });
}
new ResizeObserver(drawLab).observe(document.querySelector("main"));
