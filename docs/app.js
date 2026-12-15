// Handwritten letter demo: canvas -> EMNIST-style preprocessing -> ONNX model in the browser.
const LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("");
const BOX = 24;            // EMNIST letters span ~23.7 of 28 px on average (measured in src/train.py)
const pad = document.getElementById("pad");
const ctx = pad.getContext("2d", { willReadFrequently: true });
const seen = document.getElementById("seen").getContext("2d");
const status = document.getElementById("status");
let session = null;

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";

function clearPad() {
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, pad.width, pad.height);
  seen.fillStyle = "#000";
  seen.fillRect(0, 0, 140, 140);
  document.getElementById("top").textContent = "–";
  document.getElementById("probs").innerHTML = "";
}

// ---- drawing ---------------------------------------------------------------
let drawing = false, last = null;
function pos(e) {
  const r = pad.getBoundingClientRect();
  return [(e.clientX - r.left) * pad.width / r.width, (e.clientY - r.top) * pad.height / r.height];
}
function stroke(a, b) {
  ctx.strokeStyle = "#fff";
  ctx.lineWidth = 20;
  ctx.lineCap = ctx.lineJoin = "round";
  ctx.beginPath();
  ctx.moveTo(a[0], a[1]);
  ctx.lineTo(b[0], b[1]);
  ctx.stroke();
}
pad.addEventListener("pointerdown", e => { drawing = true; last = pos(e); stroke(last, last); pad.setPointerCapture(e.pointerId); });
pad.addEventListener("pointermove", e => { if (!drawing) return; const p = pos(e); stroke(last, p); last = p; });
pad.addEventListener("pointerup", () => { drawing = false; predictFromPad(); });
document.getElementById("clear").addEventListener("click", clearPad);

// ---- preprocessing (mirror of how EMNIST was built) ------------------------
// EMNIST: crop the letter's bounding box, centre it in a square keeping the aspect
// ratio, downsample to 28x28, slight blur. We match the average letter size too.
function preprocess(source) {
  const w = source.width, h = source.height;
  const img = source.getContext("2d").getImageData(0, 0, w, h).data;
  let x0 = w, y0 = h, x1 = -1, y1 = -1;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    if (img[(y * w + x) * 4] > 40) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  }
  if (x1 < 0) return null;
  const bw = x1 - x0 + 1, bh = y1 - y0 + 1, k = BOX / Math.max(bw, bh);
  // Downscale in two steps for smoother anti-aliasing.
  const mid = document.createElement("canvas");
  mid.width = mid.height = 112;
  const m = mid.getContext("2d");
  m.fillStyle = "#000"; m.fillRect(0, 0, 112, 112);
  m.imageSmoothingQuality = "high";
  const tw = bw * k * 4, th = bh * k * 4;
  m.drawImage(source, x0, y0, bw, bh, (112 - tw) / 2, (112 - th) / 2, tw, th);
  const small = document.createElement("canvas");
  small.width = small.height = 28;
  const s = small.getContext("2d", { willReadFrequently: true });
  s.imageSmoothingQuality = "high";
  s.drawImage(mid, 0, 0, 28, 28);
  const px = s.getImageData(0, 0, 28, 28).data;
  const g = new Float32Array(784);
  for (let i = 0; i < 784; i++) g[i] = px[i * 4] / 255;
  // 3x3 Gaussian blur, then stretch so the brightest stroke is 1 (EMNIST strokes saturate).
  const kern = [1, 2, 1, 2, 4, 2, 1, 2, 1];
  const out = new Float32Array(784);
  let max = 0;
  for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) {
    let acc = 0, wsum = 0;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const yy = y + dy, xx = x + dx;
      if (yy < 0 || yy > 27 || xx < 0 || xx > 27) continue;
      const kw = kern[(dy + 1) * 3 + dx + 1];
      acc += g[yy * 28 + xx] * kw; wsum += kw;
    }
    out[y * 28 + x] = acc / wsum;
    if (out[y * 28 + x] > max) max = out[y * 28 + x];
  }
  if (max > 0) for (let i = 0; i < 784; i++) out[i] = Math.min(1, out[i] / max);
  return out;
}

function showSeen(x) {
  const im = seen.createImageData(28, 28);
  for (let i = 0; i < 784; i++) { const v = Math.round(x[i] * 255); im.data.set([v, v, v, 255], i * 4); }
  const tmp = document.createElement("canvas");
  tmp.width = tmp.height = 28;
  tmp.getContext("2d").putImageData(im, 0, 0);
  seen.imageSmoothingEnabled = false;
  seen.drawImage(tmp, 0, 0, 140, 140);
}

async function classify(x) {
  const out = await session.run({ image: new ort.Tensor("float32", x, [1, 1, 28, 28]) });
  const logits = Array.from(out.logits.data);
  const mx = Math.max(...logits);
  const e = logits.map(v => Math.exp(v - mx));
  const sum = e.reduce((a, b) => a + b, 0);
  return e.map(v => v / sum);
}

async function predictFromPad() {
  if (!session) return;
  const x = preprocess(pad);
  if (!x) return;
  showSeen(x);
  const p = await classify(x);
  const order = p.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, 5);
  document.getElementById("top").textContent = LETTERS[order[0][1]];
  document.getElementById("probs").innerHTML = order.map(([v, i]) =>
    `<li><b>${LETTERS[i]}</b><span class="bar" style="width:${(v * 100).toFixed(1)}%"></span><span>${(v * 100).toFixed(1)}%</span></li>`).join("");
}

// ---- self-test: ?selftest=1 -------------------------------------------------
// 1) real EMNIST test images, scaled up onto the pad, through the full pipeline;
// 2) letters drawn with strokes, like a user would.
const STROKES = {
  L: [[[80, 50], [80, 230], [200, 230]]],
  T: [[[60, 60], [220, 60]], [[140, 60], [140, 230]]],
  O: [Array.from({ length: 41 }, (_, i) => [140 + 80 * Math.cos(i * Math.PI / 20), 140 + 95 * Math.sin(i * Math.PI / 20)])],
  C: [Array.from({ length: 31 }, (_, i) => [150 + 85 * Math.cos(Math.PI / 4 + i * 1.5 * Math.PI / 30), 140 + 95 * Math.sin(Math.PI / 4 + i * 1.5 * Math.PI / 30)])],
  V: [[[60, 50], [140, 230], [220, 50]]],
  X: [[[70, 50], [210, 230]], [[210, 50], [70, 230]]],
  Z: [[[70, 60], [210, 60], [70, 225], [210, 225]]],
  N: [[[75, 230], [75, 50], [205, 230], [205, 50]]],
  E: [[[200, 50], [80, 50], [80, 230], [200, 230]], [[80, 140], [180, 140]]],
  H: [[[75, 50], [75, 230]], [[205, 50], [205, 230]], [[75, 140], [205, 140]]],
};

async function selftest() {
  const outEl = document.getElementById("selftest");
  outEl.hidden = false;
  const lines = [];
  const samples = await (await fetch("samples.json")).json();
  let ok = 0;
  const tmp = document.createElement("canvas");
  tmp.width = tmp.height = 28;
  for (const s of samples) {
    const im = tmp.getContext("2d").createImageData(28, 28);
    s.pixels.forEach((v, i) => im.data.set([v, v, v, 255], i * 4));
    tmp.getContext("2d").putImageData(im, 0, 0);
    clearPad();
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(tmp, 0, 0, 280, 280);
    const p = await classify(preprocess(pad));
    if (LETTERS[p.indexOf(Math.max(...p))] === s.label) ok++;
  }
  lines.push(`EMNIST test images through the page pipeline: ${ok}/${samples.length}`);
  let sok = 0;
  const drawn = [];
  for (const [letter, paths] of Object.entries(STROKES)) {
    clearPad();
    for (const path of paths) for (let i = 1; i < path.length; i++) stroke(path[i - 1], path[i]);
    const p = await classify(preprocess(pad));
    const guess = LETTERS[p.indexOf(Math.max(...p))];
    if (guess === letter) sok++;
    drawn.push(`${letter}->${guess}`);
  }
  lines.push(`Stroke-drawn letters: ${sok}/${Object.keys(STROKES).length}  (${drawn.join(" ")})`);
  lines.push("SELFTEST_DONE");
  outEl.textContent = lines.join("\n");
  clearPad();
}

(async () => {
  clearPad();
  try {
    session = await ort.InferenceSession.create("model.onnx", { executionProviders: ["wasm"] });
    status.textContent = "Model loaded. Draw a letter.";
    const q = new URLSearchParams(location.search);
    if (q.has("selftest")) await selftest();
    const d = q.get("draw");  // ?draw=E draws a sample letter, e.g. for screenshots
    if (d && STROKES[d]) { for (const path of STROKES[d]) for (let i = 1; i < path.length; i++) stroke(path[i - 1], path[i]); await predictFromPad(); }
  } catch (err) {
    status.textContent = "Could not load the model: " + err;
    document.getElementById("selftest").hidden = false;
    document.getElementById("selftest").textContent = "SELFTEST_ERROR " + err;
  }
})();
