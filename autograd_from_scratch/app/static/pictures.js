"use strict";
// The digit reader and the picture redrawing views. Uses app.js and inside.js.

const ink = (id) => $(id).getContext("2d");

// Square grey images, laid out to fill a canvas.
function drawTiles(id, grids, colour) {
  const { ctx, width, height } = prepare(id);
  let columns = 1, side = 0;
  for (let c = 1; c <= grids.length; c++) {
    const s = Math.min(width / c, height / Math.ceil(grids.length / c)) - 4;
    if (s > side) [columns, side] = [c, s];
  }
  const rows = Math.ceil(grids.length / columns);
  const offset = (width - columns * (side + 4)) / 2;
  grids.forEach((grid, k) => {
    const left = offset + (k % columns) * (side + 4), top = Math.floor(k / columns) * (side + 4);
    const cell = side / grid.length;
    grid.forEach((row, j) => row.forEach((value, i) => {
      ctx.fillStyle = colour(value);
      ctx.fillRect(left + i * cell, top + j * cell, cell + 0.5, cell + 0.5);
    }));
  });
  return rows;
}
const grey = (v) => {
  const level = Math.round(255 * Math.max(0, Math.min(1, v)));
  return `rgb(${level},${level},${level})`;
};
const square = (flat, side) => Array.from({ length: side }, (_, i) => flat.slice(i * side, (i + 1) * side));

// --- Read my digit ------------------------------------------------------

let reading = null;
let drawing = false;
let last = null;
let sampleIndex = 0;
let latest = 0; // only the newest request may update the page

function sizePad() {
  const box = $("pad").parentElement;
  const side = Math.floor(Math.min(box.clientWidth, box.clientHeight));
  if (side > 0) $("pad").style.width = $("pad").style.height = `${side}px`;
}

function clearPad() {
  latest += 1;
  reading = null;
  ink("pad").clearRect(0, 0, 280, 280);
  ink("seen").clearRect(0, 0, 84, 84);
  for (const id of ["cnn-bars", "mlp-bars", "filters", "maps1", "maps2"]) prepare(id);
  $("digit-note").textContent = "Draw one digit from 0 to 9 in the box. Two networks, trained on 60,000 handwritten digits, will guess it.";
}

function point(event) {
  const box = $("pad").getBoundingClientRect();
  return [((event.clientX - box.left) / box.width) * 280, ((event.clientY - box.top) / box.height) * 280];
}

function stroke(from, to) {
  const ctx = ink("pad");
  ctx.strokeStyle = "#fff";
  ctx.lineWidth = 20;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(...from);
  ctx.lineTo(...to);
  ctx.stroke();
}

async function readDigit(pixels, centre, answer) {
  const mine = ++latest;
  try {
    const result = await call("/api/digit", { pixels, centre });
    if (mine !== latest) return;
    reading = result;
    const best = (p) => p.indexOf(Math.max(...p));
    const sure = (p) => `${best(p)} (${Math.round(Math.max(...p) * 100)}% sure)`;
    const truth = answer === undefined ? "" : ` The right answer is ${answer}.`;
    $("digit-note").textContent = `The CNN says ${sure(reading.cnn)}. The MLP says ${sure(reading.mlp)}.${truth}`;
    const score = (v) => `${(v * 100).toFixed(2)}% right on 10,000 unseen digits`;
    $("cnn-title").textContent = `CNN, looks at small patches: ${score(reading.scores.cnn)}`;
    $("mlp-title").textContent = `MLP, looks at loose pixels: ${score(reading.scores.mlp)}`;
    drawDigit();
  } catch (error) {
    $("digit-note").textContent = error.message;
  }
}

function drawBars(id, probabilities) {
  const { ctx, width, height } = prepare(id);
  const wide = width / 10, best = Math.max(...probabilities);
  probabilities.forEach((p, digit) => {
    const tall = p * (height - 28);
    ctx.fillStyle = p === best ? "#8a5a0b" : "#cfa94f";
    ctx.fillRect(digit * wide + 3, height - 14 - tall, wide - 6, tall);
    ctx.fillStyle = "#2e2819";
    ctx.textAlign = "center";
    ctx.fillText(digit, digit * wide + wide / 2, height - 2);
    if (p > 0.005) ctx.fillText(`${Math.round(p * 100)}%`, digit * wide + wide / 2, height - 18 - tall);
  });
}

function drawDigit() {
  if (!reading || view !== "digits") return;
  const ctx = ink("seen");
  reading.seen.forEach((row, j) => row.forEach((v, i) => {
    ctx.fillStyle = grey(v);
    ctx.fillRect(i * 3, j * 3, 3, 3);
  }));
  drawBars("cnn-bars", reading.cnn);
  drawBars("mlp-bars", reading.mlp);
  drawTiles("filters", reading.filters, (v) => tint(v * 0.9));
  drawTiles("maps1", reading.maps1, grey);
  drawTiles("maps2", reading.maps2, grey);
}

const pad = $("pad");
pad.onpointerdown = (event) => {
  drawing = true;
  last = point(event);
  stroke(last, last);
  pad.setPointerCapture(event.pointerId);
};
pad.onpointermove = (event) => {
  if (!drawing) return;
  const next = point(event);
  stroke(last, next);
  last = next;
};
pad.onpointerup = pad.onpointercancel = () => {
  if (!drawing) return;
  drawing = false;
  const data = ink("pad").getImageData(0, 0, 280, 280).data;
  const pixels = [];
  for (let i = 3; i < data.length; i += 4) pixels.push(data[i] / 255);
  readDigit(pixels, true);
};
$("pad-clear").onclick = clearPad;
$("pad-sample").onclick = async () => {
  const sample = await call(`/api/digit/sample/${sampleIndex++}`);
  const ctx = ink("pad");
  ctx.clearRect(0, 0, 280, 280);
  square(sample.pixels, 28).forEach((row, j) => row.forEach((v, i) => {
    ctx.fillStyle = `rgba(255,255,255,${v})`;
    ctx.fillRect(i * 10, j * 10, 10, 10);
  }));
  readDigit(sample.pixels, false, sample.label);
};

// --- Redraw a picture ---------------------------------------------------

let siren = null;
let sketching = false;
let custom = null; // pixels of an uploaded picture
let run = 0;

function setSketching(value) {
  sketching = value;
  $("siren-play").textContent = value ? "Pause" : siren && siren.step > 0 && !siren.done ? "Continue" : "Start drawing";
}

async function sirenReset() {
  const mine = ++run;
  setSketching(false);
  const target = $("siren-target").value;
  $("siren-file-label").hidden = target !== "custom";
  if (target === "custom" && !custom) {
    siren = null;
    for (const id of ["siren-target-view", "siren-view", "relu-view"]) prepare(id);
    $("siren-note").textContent = "Choose an image file. It is shrunk to 48×48 grey dots.";
    return;
  }
  const result = await call("/api/siren/reset", { target, pixels: target === "custom" ? custom : null });
  if (mine !== run) return;
  siren = result;
  setSketching(false);
  drawSiren();
}

function drawPicture(id, values) {
  if (siren.kind === "image") {
    drawTiles(id, [square(values, siren.size)], grey);
    return;
  }
  const { ctx, width, height } = prepare(id);
  const line = (points, colour, thick) => {
    ctx.strokeStyle = colour;
    ctx.lineWidth = thick;
    ctx.beginPath();
    points.forEach((v, i) => {
      const x = (i / (points.length - 1)) * width, y = height / 2 - v * height * 0.45;
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    });
    ctx.stroke();
  };
  line(siren.target, "#cfa94f", 4);
  if (values !== siren.target) line(values, "#1d4ed8", 1.8);
}

function drawSiren() {
  if (!siren || view !== "redraw") return;
  drawPicture("siren-target-view", siren.target);
  drawPicture("siren-view", siren.siren.values);
  drawPicture("relu-view", siren.relu.values);
  const title = (id, name, error) => {
    const bold = document.createElement("b");
    bold.textContent = name;
    $(id).replaceChildren(bold, ` · mistake score ${error.toFixed(4)}`);
  };
  title("siren-title", "Sine network (SIREN)", siren.siren.error);
  title("relu-title", "ReLU network", siren.relu.error);
  $("siren-note").textContent = siren.step === 0
    ? "Each network is only told positions and must work out the value there. Neither has practised yet."
    : `After ${siren.step} steps of practice. Lower mistake score means closer to the target.`;
}

async function sirenPlay() {
  if (sketching) return setSketching(false);
  if (!siren || siren.done) await sirenReset();
  if (!siren) return;
  const mine = run;
  setSketching(true);
  while (sketching && !siren.done) {
    const result = await call("/api/siren/step", {});
    if (mine !== run) return;
    siren = result;
    drawSiren();
  }
  setSketching(false);
}

$("siren-play").onclick = () => sirenPlay().catch((error) => ($("siren-note").textContent = error.message));
$("siren-reset").onclick = sirenReset;
$("siren-target").onchange = sirenReset;
$("siren-file").onchange = async () => {
  const file = $("siren-file").files[0];
  if (!file) return;
  try {
    const image = await createImageBitmap(file);
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 48;
    const ctx = canvas.getContext("2d");
    const side = Math.min(image.width, image.height); // centre square
    ctx.drawImage(image, (image.width - side) / 2, (image.height - side) / 2, side, side, 0, 0, 48, 48);
    const data = ctx.getImageData(0, 0, 48, 48).data;
    custom = [];
    for (let i = 0; i < data.length; i += 4) {
      custom.push((0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]) / 255);
    }
    sirenReset();
  } catch {
    $("siren-note").textContent = "That file could not be read as an image.";
  }
};

for (const button of document.querySelectorAll("nav button[data-view]")) {
  button.addEventListener("click", () => {
    if (view !== "redraw") setSketching(false);
    if (view === "digits") {
      setPlaying(false);
      sizePad();
      drawDigit();
    }
    if (view === "redraw") {
      setPlaying(false);
      siren ? drawSiren() : sirenReset();
    }
  });
}
new ResizeObserver(() => {
  sizePad();
  drawDigit();
  drawSiren();
}).observe(document.querySelector("main"));
