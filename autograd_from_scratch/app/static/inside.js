"use strict";
// The "Look inside" and "Step by step" views. Uses helpers from app.js.

let view = "learn";
let inside = null;

const rgb = (c) => `rgb(${c.join(",")})`;
const PAPER = [253, 249, 234];
const tint = (value) => {
  const colour = value >= 0 ? COLORS[0] : COLORS[1];
  const strength = Math.min(1, Math.abs(value));
  return rgb(PAPER.map((p, k) => Math.round(p + (colour[k] - p) * strength)));
};

// Size a canvas to its box, sharp on high-resolution screens.
function prepare(id) {
  const canvas = $(id);
  const width = canvas.clientWidth, height = canvas.clientHeight;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  ctx.font = "11px system-ui, sans-serif";
  ctx.fillStyle = "#6b6046";
  return { ctx, width, height };
}

function showInside(data) {
  inside = data;
  const count = data.sizes.length - 1;
  if ($("layer").options.length !== count) {
    fill($("layer"), Array.from({ length: count }, (_, i) => (i === count - 1 ? "Answer" : `Layer ${i + 1}`)), 0);
  }
  $("layer").value = data.layer;
  drawInside();
}

function drawInside() {
  if (!inside || view !== "inside") return;
  drawNetwork();
  drawMaps();
  drawHidden();
  drawGradients();
  const grads = inside.mean_gradient;
  const first = grads[0], last = grads[grads.length - 1];
  const times = last / Math.max(first, 1e-30);
  $("inside-note").textContent = grads.length < 2 ? "" : times > 10
    ? `The first layer gets corrections about ${Math.round(times).toLocaleString()} times smaller than the last, so it barely learns.`
    : "Corrections are reaching the early layers, so the whole network can learn.";
}

function drawNetwork() {
  const { ctx, width, height } = prepare("network");
  const corrections = $("show-grads").checked;
  const values = corrections ? inside.gradients : inside.weights;
  const shown = inside.sizes.map((n) => Math.min(n, 10));
  const x = (l) => 20 + (l / (shown.length - 1)) * (width - 40);
  const y = (l, i) => ((i + 0.5) / shown[l]) * (height - 14);
  // Weights share one scale; so do gradients, which lets layers be compared.
  const top = Math.max(1e-12, ...values.flat(2).map(Math.abs));
  values.forEach((matrix, l) => {
    for (let i = 0; i < shown[l]; i++) {
      for (let j = 0; j < shown[l + 1]; j++) {
        const share = Math.abs(matrix[i][j]) / top;
        ctx.strokeStyle = rgb(matrix[i][j] >= 0 ? COLORS[0] : COLORS[1]);
        ctx.globalAlpha = 0.15 + 0.75 * share;
        ctx.lineWidth = 0.3 + 3.5 * share;
        ctx.beginPath();
        ctx.moveTo(x(l), y(l, i));
        ctx.lineTo(x(l + 1), y(l + 1, j));
        ctx.stroke();
      }
    }
  });
  ctx.globalAlpha = 1;
  shown.forEach((n, l) => {
    for (let i = 0; i < n; i++) {
      ctx.beginPath();
      ctx.arc(x(l), y(l, i), 5, 0, 2 * Math.PI);
      ctx.fillStyle = l === inside.layer + 1 ? "#8a5a0b" : "#fff";
      ctx.fill();
      ctx.strokeStyle = "#8a5a0b";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
    ctx.fillStyle = "#6b6046";
    ctx.textAlign = "center";
    const extra = inside.sizes[l] > n ? ` (+${inside.sizes[l] - n})` : "";
    ctx.fillText(l === 0 ? `in${extra}` : l === shown.length - 1 ? `out${extra}` : `${l}${extra}`, x(l), height - 2);
  });
}

function drawMaps() {
  const { ctx, width, height } = prepare("neurons-map");
  if (!inside.maps) {
    ctx.fillText("Needs a 2D picture. Choose a view with two inputs.", 4, 16);
    return;
  }
  const count = inside.maps.length;
  // the column count that gives the biggest squares
  let columns = 1, side = 0;
  for (let c = 1; c <= count; c++) {
    const s = Math.min(width / c, height / Math.ceil(count / c)) - 6;
    if (s > side) [columns, side] = [c, s];
  }
  inside.maps.forEach((map, k) => {
    const left = (k % columns) * (side + 6), top = Math.floor(k / columns) * (side + 6);
    const cell = side / map.length;
    map.forEach((row, j) => row.forEach((value, i) => {
      ctx.fillStyle = tint(value * 0.8);
      ctx.fillRect(left + i * cell, top + side - (j + 1) * cell, cell + 0.6, cell + 0.6);
    }));
    ctx.strokeStyle = "#e3d6ae";
    ctx.strokeRect(left, top, side, side);
  });
}

function drawHidden() {
  const { ctx, width, height } = prepare("hidden-space");
  const hidden = inside.hidden;
  $("hidden-caption").textContent = hidden ? hidden.method : "";
  if (!hidden) return;
  const xs = hidden.points.map((p) => p[0]), ys = hidden.points.map((p) => p[1]);
  const place = (v, values, size) => {
    const low = Math.min(...values), high = Math.max(...values);
    return high > low ? 8 + ((v - low) / (high - low)) * (size - 16) : size / 2;
  };
  for (const [px, py, label] of hidden.points) {
    ctx.beginPath();
    ctx.arc(place(px, xs, width), height - place(py, ys, height), hidden.points.length > 500 ? 2 : 3.5, 0, 2 * Math.PI);
    ctx.fillStyle = rgb(COLORS[label]);
    ctx.fill();
  }
}

function drawGradients() {
  const bars = prepare("grad-bars");
  const logs = inside.mean_gradient.map((g) => Math.log10(g + 1e-30));
  const each = bars.width / logs.length;
  logs.forEach((value, i) => {
    const share = Math.max(0.02, Math.min(1, (value + 8) / 9));
    const tall = share * (bars.height - 30);
    bars.ctx.fillStyle = i === inside.layer ? "#8a5a0b" : "#cfa94f";
    bars.ctx.fillRect(i * each + 4, bars.height - 14 - tall, each - 8, tall);
    bars.ctx.fillStyle = "#6b6046";
    bars.ctx.textAlign = "center";
    bars.ctx.fillText(inside.mean_gradient[i].toExponential(0), i * each + each / 2, bars.height - 18 - tall);
    bars.ctx.fillText(i === logs.length - 1 ? "out" : `layer ${i + 1}`, i * each + each / 2, bars.height - 2);
  });

  const hist = prepare("grad-hist");
  const most = Math.max(1, ...inside.histogram);
  const wide = hist.width / inside.histogram.length;
  inside.histogram.forEach((n, i) => {
    hist.ctx.fillStyle = "#8a5a0b";
    const tall = (n / most) * (hist.height - 14);
    hist.ctx.fillRect(i * wide + 1, hist.height - 14 - tall, wide - 2, tall);
  });
  hist.ctx.fillStyle = "#6b6046";
  hist.ctx.fillText("0.00000001", 2, hist.height - 2);
  hist.ctx.textAlign = "right";
  hist.ctx.fillText("10", hist.width - 2, hist.height - 2);
}

const askInside = () => send("/api/xray", { layer: Number($("layer").value || 0) }, "xray");
afterSnapshot = () => {
  if (view === "inside") askInside();
};
$("layer").onchange = askInside;
$("show-grads").onchange = drawInside;

$("slow-demo").onclick = () => {
  setPlaying(false);
  $("dataset").value = "circles";
  $("layers").value = 6;
  $("neurons").value = 8;
  $("activation").value = "sigmoid";
  $("lr").value = -0.5;
  $("fixed").checked = true;
  $("seed").value = 0;
  $("layer").value = 0;
  showValues();
  reset();
};

// --- Step by step -------------------------------------------------------

let graph = null;
let stage = 0; // how many steps have been revealed
let timer = null;

const steps = () => (graph ? 2 * graph.nodes.length : 0);
const number = (v) => (Math.abs(v) >= 0.001 || v === 0 ? Number(v.toFixed(4)).toString() : v.toExponential(1));

function svg(tag, attributes, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

function drawGraph() {
  if (!graph || view !== "steps") return;
  const board = $("graph");
  const width = board.clientWidth, height = board.clientHeight;
  const n = graph.nodes.length;
  const depths = Math.max(...graph.nodes.map((node) => node.depth)) + 1;
  const columns = Array.from({ length: depths }, (_, d) => graph.nodes.map((node, i) => i).filter((i) => graph.nodes[i].depth === d));
  const w = Math.min(132, width / depths - 14), h = 56;
  const at = [];
  columns.forEach((column, d) => column.forEach((i, k) => {
    at[i] = [(d + 0.5) * (width / depths), ((k + 0.5) / column.length) * height];
  }));
  const active = stage === 0 ? -1 : stage <= n ? stage - 1 : 2 * n - stage;
  const parts = [];
  graph.nodes.forEach((node, i) => node.parents.forEach((p) => {
    parts.push(svg("line", { x1: at[p][0] + w / 2, y1: at[p][1], x2: at[i][0] - w / 2, y2: at[i][1], stroke: "#cbb985", "stroke-width": 2 }));
  }));
  graph.nodes.forEach((node, i) => {
    const [x, y] = at[i];
    const known = stage > i;
    const corrected = stage > n && i >= 2 * n - stage;
    parts.push(svg("rect", { x: x - w / 2, y: y - h / 2, width: w, height: h, rx: 8, fill: i === active ? "#f0e2b6" : "#fffdf4", stroke: i === active ? "#8a5a0b" : "#e3d6ae", "stroke-width": i === active ? 2.5 : 1 }));
    const line = (dy, text, colour, weight = 400) => parts.push(svg("text", { x, y: y + dy, "text-anchor": "middle", "font-size": 12, fill: colour, "font-weight": weight }, text));
    line(-12, node.label, "#6b6046", 600);
    line(4, known ? `value ${number(node.data)}` : "value ?", "#2e2819");
    line(20, corrected ? `gradient ${number(node.grad)}` : "gradient ?", "#a2440f");
  });
  board.replaceChildren(...parts);
  $("graph-note").textContent = explain(n, active);
}

function explain(n, active) {
  if (stage === 0) return "Press Play. First the numbers flow left to right to get an answer, then the blame flows back right to left.";
  const node = graph.nodes[active];
  if (stage <= n) {
    return node.parents.length
      ? `Forward: "${node.label}" is worked out from the boxes feeding it. It is ${number(node.data)}.`
      : `Forward: "${node.label}" is a starting number, ${number(node.data)}.`;
  }
  const end = active === n - 1 ? "This is the end, so its gradient is 1. " : "";
  const done = stage === steps() ? " Done: every box now knows how much it affects the result." : "";
  return `Backward: ${end}Nudge "${node.label}" up a tiny bit and the result changes ${number(node.grad)} times as much.${done}`;
}

function stopGraph() {
  clearInterval(timer);
  timer = null;
  $("graph-play").textContent = "Play";
}

function advanceGraph() {
  if (stage < steps()) stage += 1;
  if (stage >= steps()) stopGraph();
  drawGraph();
}

async function loadGraph() {
  stopGraph();
  stage = 0;
  const response = await fetch(`/api/graph/${$("graph-name").value}`);
  graph = await response.json();
  drawGraph();
}

$("graph-name").onchange = loadGraph;
$("graph-restart").onclick = loadGraph;
$("graph-next").onclick = () => {
  stopGraph();
  advanceGraph();
};
$("graph-play").onclick = () => {
  if (timer) return stopGraph();
  if (stage >= steps()) stage = 0;
  $("graph-play").textContent = "Pause";
  timer = setInterval(advanceGraph, 900);
};

// --- Switching views ----------------------------------------------------

for (const button of document.querySelectorAll("nav button[data-view]")) {
  button.onclick = () => {
    view = button.dataset.view;
    document.querySelector("main").dataset.view = view;
    for (const other of document.querySelectorAll("nav button[data-view]")) {
      other.setAttribute("aria-pressed", other === button);
    }
    if (view !== "steps") stopGraph();
    if (view === "inside") askInside();
    else if (view === "steps") graph ? drawGraph() : loadGraph();
    else {
      fitBoard();
      drawCharts();
    }
  };
}
new ResizeObserver(() => {
  drawInside();
  drawGraph();
}).observe(document.querySelector("main"));
