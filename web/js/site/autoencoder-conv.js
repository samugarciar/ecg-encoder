// Sección 3 de autoencoder.html: un filtro real de la primera capa recorre el latido.
// En cada posición se multiplican 7 muestras por los 7 pesos y se suman (más el sesgo): ese
// número es un punto del mapa de activación. Es la misma cuenta que hace PyTorch (Conv1d con paso
// 2 y relleno de ceros); scripts/build_web_autoencoder.py verifica que coincidan.
import { el, fmt } from "./plot.js";
import { chipGroup, reduceMotion, watchVisible, watchWidth } from "./autoencoder-common.js";

const STEP_MS = 85;
const HOLD_MS = 1600;
const NARROW = 640;
const KIND_LABEL = { subida: "Subida", bajada: "Bajada", promedio: "Promedio" };
const KIND_TEXT = { subida: "una rampa de subida", bajada: "una rampa de bajada", promedio: "un promedio de 7 muestras" };

export function convolve(x, f, stride, pad) {
  const K = f.w.length;
  const n = Math.floor((x.length + 2 * pad - K) / stride) + 1;
  const at = (i) => (i < 0 || i >= x.length ? 0 : x[i]);
  return Array.from({ length: n }, (_, j) => f.w.reduce((s, w, k) => s + w * at(j * stride - pad + k), f.b));
}

function glyph(w) {
  const svg = el("svg", { viewBox: "0 0 30 16", class: "ae-glyph", "aria-hidden": "true" });
  const m = Math.max(...w.map(Math.abs));
  w.forEach((v, i) => {
    const h = (Math.abs(v) / m) * 7;
    el("rect", { x: 1 + i * 4, y: v >= 0 ? 8 - h : 8, width: 3, height: Math.max(h, 0.6) }, svg);
  });
  return svg;
}

function render(host, x, f, out, conv, vertical) {
  const K = f.w.length;
  const G = vertical
    ? { W: 360, H: 402, x0: 10, x1: 350, beat: [24, 122], zoom: [144, 244], cols: (k) => 98 + k * 40, rowLabelX: 72,
      rows: [170, 200, 230], sumAt: [180, 268], map: [296, 392] }
    : { W: 1040, H: 438, x0: 44, x1: 1024, beat: [24, 156], zoom: [188, 316], cols: (k) => 372 + k * 64, rowLabelX: 334,
      rows: [222, 262, 302], sumAt: [900, 0], map: [346, 432] };
  host.textContent = "";
  const svg = el("svg", { viewBox: `0 0 ${G.W} ${G.H}`, role: "img",
    "aria-label": `Un filtro de ${K} pesos recorre el latido y produce un mapa de ${out.length} valores.` }, host);
  const sx = (i) => G.x0 + ((i + 4) * (G.x1 - G.x0)) / (x.length + 7);
  const lo = Math.min(...x), hi = Math.max(...x);
  const sy = (v) => G.beat[0] + 6 + ((hi + 0.3 - v) * (G.beat[1] - G.beat[0] - 12)) / (hi - lo + 0.6);
  const mMax = Math.max(...out.map(Math.abs));
  const mz = (G.map[0] + G.map[1]) / 2 + 6;
  const mh = (G.map[1] - G.map[0] - 12) / 2;
  const my = (v) => mz - (v / mMax) * mh;
  const txt = (x0, y0, s, cls, anchor = "start", parent = svg) => {
    const t = el("text", { x: x0, y: y0, class: cls, "text-anchor": anchor }, parent);
    t.textContent = s;
    return t;
  };

  // Panel del latido
  txt(G.x0, 14, "Latido normalizado", "ae-panel-label");
  el("line", { x1: G.x0, x2: G.x1, y1: sy(0), y2: sy(0), class: "ae-zero" }, svg);
  let d = "";
  x.forEach((v, i) => { d += `${i ? "L" : "M"}${sx(i).toFixed(1)},${sy(v).toFixed(1)}`; });
  const guide = el("line", { class: "ae-guide", y1: G.beat[0], y2: G.map[1] }, svg);
  const win = el("rect", { class: "ae-window", y: G.beat[0], height: G.beat[1] - G.beat[0], rx: 4 }, svg);
  el("path", { d, class: "ae-trace ae-trace-thin" }, svg);
  const dots = Array.from({ length: K }, () => el("circle", { r: vertical ? 2.6 : 3.4, class: "ae-dot" }, svg));

  // Lupa: muestras × pesos = productos
  const zx0 = G.cols(0) - (vertical ? 22 : 34), zx1 = G.cols(K - 1) + (vertical ? 22 : 34);
  const callout = [el("line", { class: "ae-callout" }, svg), el("line", { class: "ae-callout" }, svg)];
  el("rect", { x: vertical ? 6 : zx0 - 128, y: G.zoom[0], width: vertical ? 348 : G.x1 - zx0 + 128, height: G.zoom[1] - G.zoom[0], rx: 8, class: "ae-zoom" }, svg);
  const labels = vertical ? ["Latido", "× Filtro", "= Prod."] : ["Latido", "× Filtro", "= Producto"];
  labels.forEach((s, r) => txt(G.rowLabelX, G.rows[r], s, "ae-row-label", "end"));
  const cells = [0, 1, 2].map((r) => Array.from({ length: K }, (_, k) => txt(G.cols(k), G.rows[r], "", `ae-cell${r === 1 ? " ae-cell-w" : ""}`, "middle")));
  f.w.forEach((w, k) => { cells[1][k].textContent = fmt(w, 2); cells[1][k].classList.toggle("is-neg", w < 0); });
  el("line", { x1: G.cols(0) - 20, x2: G.cols(K - 1) + 20, y1: G.rows[1] + 12, y2: G.rows[1] + 12, class: "ae-rule" }, svg);
  let sum;
  if (vertical) {
    sum = txt(G.sumAt[0], G.sumAt[1], "", "ae-sum", "middle");
  } else {
    const sx0 = G.sumAt[0];
    txt(sx0, G.rows[0], "suma de los 7", "ae-row-label", "middle");
    sum = {
      total: txt(sx0, G.rows[0] + 22, "", "ae-sum-part", "middle"),
      bias: txt(sx0, G.rows[1] + 8, `sesgo ${fmt(f.b, 2)}`, "ae-row-label", "middle"),
      result: txt(sx0, G.rows[2], "", "ae-sum", "middle"),
    };
  }

  // Mapa de activación
  txt(G.x0, G.map[0] + 2, `Mapa de activación: ${out.length} valores`, "ae-panel-label");
  el("line", { x1: G.x0, x2: G.x1, y1: mz, y2: mz, class: "ae-zero" }, svg);
  const bw = Math.max(((G.x1 - G.x0) / out.length) * 0.62, 1.4);
  const bars = out.map((v, j) => {
    const y0 = Math.min(my(v), mz), h = Math.max(Math.abs(my(v) - mz), 0.6);
    return el("rect", { x: (sx(j * conv.stride) - bw / 2).toFixed(2), y: y0.toFixed(2), width: bw.toFixed(2), height: h.toFixed(2), class: `ae-mbar${v < 0 ? " is-neg" : ""}` }, svg);
  });

  return function update(j, growing) {
    const c = j * conv.stride;
    const a = c - conv.padding - 0.5, b = c - conv.padding + K - 0.5;
    win.setAttribute("x", sx(a).toFixed(1));
    win.setAttribute("width", (sx(b) - sx(a)).toFixed(1));
    guide.setAttribute("x1", sx(c).toFixed(1));
    guide.setAttribute("x2", sx(c).toFixed(1));
    callout[0].setAttribute("x1", sx(a)); callout[0].setAttribute("y1", G.beat[1]);
    callout[0].setAttribute("x2", zx0); callout[0].setAttribute("y2", G.zoom[0]);
    callout[1].setAttribute("x1", sx(b)); callout[1].setAttribute("y1", G.beat[1]);
    callout[1].setAttribute("x2", zx1); callout[1].setAttribute("y2", G.zoom[0]);
    let total = 0;
    for (let k = 0; k < K; k++) {
      const i = c - conv.padding + k;
      const inside = i >= 0 && i < x.length;
      const v = inside ? x[i] : 0;
      dots[k].setAttribute("cx", sx(i).toFixed(1));
      dots[k].setAttribute("cy", sy(v).toFixed(1));
      dots[k].classList.toggle("is-pad", !inside);
      cells[0][k].textContent = fmt(v, 2);
      cells[2][k].textContent = fmt(v * f.w[k], 2);
      total += v * f.w[k];
    }
    if (vertical) {
      sum.textContent = `suma ${fmt(total, 2)} + sesgo ${fmt(f.b, 2)} = ${fmt(out[j], 2)}`;
    } else {
      sum.total.textContent = fmt(total, 2);
      sum.result.textContent = `= ${fmt(out[j], 2)}`;
    }
    bars.forEach((r, i) => {
      r.classList.toggle("is-future", growing && i > j);
      r.classList.toggle("is-current", i === j);
    });
  };
}

export function convFigure(d, ui) {
  const conv = d.conv;
  const x = d.pipeline[0].x;
  const host = ui.host;
  let fi = 0, j = 0, vertical = false, update = null, timer = null;
  let playing = !reduceMotion.matches, visible = false;
  const outs = conv.filters.map((f) => convolve(x, f, conv.stride, conv.padding));
  ui.slider.max = String(outs[0].length - 1);

  const draw = () => {
    update = render(host, x, conv.filters[fi], outs[fi], conv, vertical);
    update(j, playing);
    const f = conv.filters[fi];
    ui.caption.textContent = `Filtro ${f.channel + 1} de los 16 de la primera capa, con sus pesos reales: de los 16, es el que más se parece a ${KIND_TEXT[f.kind]}. `
      + `Recorre el mismo latido normal de la sección 1 (registro ${d.pipeline[0].record}), ya normalizado; en los bordes se completa con ceros. `
      + "Arriba de cero, el trozo de latido se parece a la forma del filtro; abajo, a su forma invertida.";
  };
  const show = (pos) => { j = pos; ui.slider.value = String(pos); update(j, playing); };
  const setPlaying = (on) => {
    playing = on;
    ui.play.classList.toggle("is-paused", !on);
    ui.play.setAttribute("aria-pressed", String(!on));
    ui.play.querySelector("span").textContent = on ? "Pausa" : "Reproducir";
    clearTimeout(timer);
    if (on) tick(); else update(j, false);
  };
  const tick = () => {
    clearTimeout(timer);
    if (!playing || !visible) return;
    const last = outs[fi].length - 1;
    if (j >= last) {
      timer = setTimeout(() => { show(0); tick(); }, HOLD_MS);
    } else {
      timer = setTimeout(() => { show(j + 1); tick(); }, STEP_MS);
    }
  };

  chipGroup(ui.chips, conv.filters.map((f, i) => ({ key: i, label: KIND_LABEL[f.kind] ?? f.kind, node: glyph(f.w) })),
    (i) => { fi = i; draw(); if (playing) { show(0); tick(); } });
  ui.slider.addEventListener("input", () => { setPlaying(false); show(Number(ui.slider.value)); });
  ui.play.addEventListener("click", () => setPlaying(!playing));

  watchWidth(host, NARROW, (narrow) => { vertical = narrow; draw(); });
  if (!update) draw();
  if (!playing) {
    // Sin animación: se muestra el mapa completo, con el filtro sobre el pico del mapa
    const peak = outs[fi].reduce((best, v, i, a) => (Math.abs(v) > Math.abs(a[best]) ? i : best), 0);
    setPlaying(false);
    show(peak);
  }
  watchVisible(host, (v) => { visible = v; if (v) tick(); else clearTimeout(timer); });
}
