// Sección 4 de autoencoder.html: del error a la alarma.
// Histograma del error de val en escala log: arriba los N sin ruido, abajo los anómalos (por clase).
// El umbral se mueve por bordes de barra del histograma fino, que tiene uno justo en el P95, así que
// los conteos que se muestran son exactos (el script los verifica contra C3).
import { el, fmt } from "./plot.js";
import { fmtErr, pct, watchWidth } from "./autoencoder-common.js";

const NARROW = 640;
const GROUP = 2; // barras finas que se juntan en cada barra dibujada
const ANOM = ["V", "S", "other"];

export function errorsFigure(d, ui) {
  const E = d.errors;
  const nb = E.hist.N.length;
  const kMin = E.k_min, kMax = kMin + nb; // k = posición del umbral en bordes de barra fina; 0 es el P95
  const L = (k) => E.log_threshold + k * E.step;
  const nAnom = ANOM.reduce((s, g) => s + E.n[g], 0);
  const above = (g, k) => E.hist[g].slice(Math.max(k - kMin, 0)).reduce((s, v) => s + v, 0);

  // Barras dibujadas: GROUP finas cada una, alineadas para que el umbral del P95 caiga en un borde
  const bMin = Math.floor(kMin / GROUP), bMax = Math.floor((kMax - 1) / GROUP);
  const bins = Array.from({ length: bMax - bMin + 1 }, (_, b) => ({ k0: (bMin + b) * GROUP, N: 0, V: 0, S: 0, other: 0 }));
  for (const g of ["N", ...ANOM]) E.hist[g].forEach((v, i) => { bins[Math.floor((kMin + i) / GROUP) - bMin][g] += v; });
  const share = (b, g) => (100 * b[g]) / (g === "N" ? E.n.N : nAnom);
  const yMax = Math.max(...bins.map((b) => share(b, "N")), ...bins.map((b) => ANOM.reduce((s, g) => s + share(b, g), 0)));
  const yTop = Math.ceil(yMax / 5) * 5;

  let k = 0, refs = null;
  ui.slider.min = String(kMin);
  ui.slider.max = String(kMax);
  ui.slider.value = "0";

  const draw = (narrow) => {
    const G = narrow
      ? { W: 360, H: 316, m: { l: 38, r: 10, t: 30, b: 44 }, ticks: [0.01, 0.1, 1] }
      : { W: 1040, H: 344, m: { l: 52, r: 16, t: 30, b: 46 }, ticks: [0.003, 0.01, 0.03, 0.1, 0.3, 1] };
    const host = ui.host;
    host.textContent = "";
    const svg = el("svg", { viewBox: `0 0 ${G.W} ${G.H}`, role: "img" }, host);
    const x0 = G.m.l, x1 = G.W - G.m.r, y0 = G.m.t, y1 = G.H - G.m.b, zy = (y0 + y1) / 2;
    const lo = L(bMin * GROUP), hi = L((bMax + 1) * GROUP);
    const sx = (lg) => x0 + ((lg - lo) * (x1 - x0)) / (hi - lo);
    const h = (p) => (p / yTop) * (zy - y0);
    const txt = (x, y, s, cls, anchor = "middle") => {
      const t = el("text", { x, y, class: cls, "text-anchor": anchor }, svg);
      t.textContent = s;
      return t;
    };
    const zone = el("rect", { y: y0, height: y1 - y0, class: "ae-alarm-zone" }, svg);
    // Cuadrícula de porcentajes, arriba y abajo
    for (let p = 5; p <= yTop; p += 5) {
      for (const s of [-1, 1]) {
        el("line", { x1: x0, x2: x1, y1: zy - s * h(p), y2: zy - s * h(p), class: "grid-plain" }, svg);
        txt(x0 - 6, zy - s * h(p) + 4, `${p} %`, "ae-axis", "end");
      }
    }
    for (const b of bins) {
      const xa = sx(L(b.k0)) + 0.5, w = Math.max(sx(L(b.k0 + GROUP)) - sx(L(b.k0)) - 1, 0.8);
      const hn = h(share(b, "N"));
      if (hn > 0) el("rect", { x: xa, y: zy - hn, width: w, height: hn, class: "ae-h-n" }, svg);
      let y = zy;
      for (const g of ANOM) {
        const hg = h(share(b, g));
        if (hg > 0) el("rect", { x: xa, y, width: w, height: hg, class: `ae-h-${g}` }, svg);
        y += hg;
      }
    }
    el("line", { x1: x0, x2: x1, y1: zy, y2: zy, class: "ae-axis-line" }, svg);
    for (const t of G.ticks) {
      const x = sx(Math.log10(t));
      if (x < x0 || x > x1) continue;
      el("line", { x1: x, x2: x, y1: y1, y2: y1 + 4, class: "ae-axis-line" }, svg);
      txt(x, y1 + 18, fmt(t, t < 0.01 ? 3 : t < 0.1 ? 2 : t < 1 ? 1 : 0), "ae-axis");
    }
    txt(x1, G.H - 4, "error de reconstrucción (escala log)", "axis-label", "end");
    const half = txt(x0 + 6, y0 + 14, `${narrow ? "Normales" : "Normales sin ruido"} · ${fmt(E.n.N)}`, "ae-half-label", "start");
    txt(x0 + 6, y1 - 8, `Anómalos · ${fmt(nAnom)}`, "ae-half-label", "start");
    const line = el("line", { y1: y0 - 8, y2: y1, class: "ae-thr-line" }, svg);
    const tag = txt(0, y0 - 12, "", "ae-thr-tag");
    const zy0 = y0 + (narrow ? 32 : 14);
    const left = txt(0, zy0, "← sin alarma", "ae-zone-label", "end");
    const right = txt(0, zy0, "alarma →", "ae-zone-label ae-zone-alarm", "start");
    // Borde derecho del rótulo de los normales, para no encimarle los de las zonas
    const halfEnd = narrow ? -Infinity : half.getBBox().x + half.getBBox().width + 8;
    refs = { zone, line, tag, left, right, sx, x0, x1, halfEnd, leftW: left.getBBox().width };
  };

  const update = () => {
    const thr = 10 ** L(k);
    const x = refs.sx(L(k));
    refs.zone.setAttribute("x", x);
    refs.zone.setAttribute("width", Math.max(refs.x1 - x, 0));
    refs.line.setAttribute("x1", x);
    refs.line.setAttribute("x2", x);
    refs.tag.setAttribute("x", x);
    refs.tag.textContent = k === 0 ? `umbral P95 · ${fmtErr(thr)}` : `umbral · ${fmtErr(thr)}`;
    // Que el rótulo del umbral no se salga del gráfico
    refs.tag.setAttribute("text-anchor", x > refs.x1 - 90 ? "end" : x < refs.x0 + 90 ? "start" : "middle");
    refs.left.setAttribute("x", x - 8);
    refs.right.setAttribute("x", x + 8);
    refs.left.classList.toggle("is-hidden", x - 8 - refs.leftW < Math.max(refs.x0 + 4, refs.halfEnd));
    refs.right.classList.toggle("is-hidden", x + 8 < refs.halfEnd || x > refs.x1 - 70);

    const fp = above("N", k), tn = E.n.N - fp;
    const tp = ANOM.reduce((s, g) => s + above(g, k), 0), fn = nAnom - tp;
    ui.readout.textContent = k === 0
      ? `Umbral: ${fmtErr(thr)}, el percentil 95 del error de los normales de validación (D‑010).`
      : `Umbral: ${fmtErr(thr)}, ${k > 0 ? "más alto" : "más bajo"} que el del proyecto (${fmtErr(10 ** L(0))}).`;
    const cells = [
      ["ae-cm-tp", "Anómalos detectados", tp, `de ${fmt(nAnom)} · ${pct(tp, nAnom)}`,
        `S: ${fmt(above("S", k))} de ${fmt(E.n.S)} · V: ${fmt(above("V", k))} de ${fmt(E.n.V)}`],
      ["ae-cm-fn", "Anómalos que se escapan", fn, `falsos negativos · ${pct(fn, nAnom)}`, ""],
      ["ae-cm-fp", "Falsas alarmas", fp, `de ${fmt(E.n.N)} normales · ${pct(fp, E.n.N)}`, ""],
      ["ae-cm-tn", "Normales sin alarma", tn, `${pct(tn, E.n.N)} de los normales`, ""],
    ];
    ui.confusion.innerHTML = cells.map(([cls, dt, n, sub, extra]) =>
      `<div class="ae-cm ${cls}"><dt>${dt}</dt><dd><strong>${fmt(n)}</strong><span>${sub}</span>${extra ? `<span>${extra}</span>` : ""}</dd></div>`).join("");
  };

  watchWidth(ui.host, NARROW, (narrow) => { draw(narrow); update(); });
  ui.slider.addEventListener("input", () => { k = Number(ui.slider.value); update(); });
  ui.reset.addEventListener("click", () => { k = 0; ui.slider.value = "0"; update(); });

  const nn = E.noisy_normal;
  const fpAll = d.run.confusion.fp, nAll = d.run.n.normal;
  ui.note.textContent = `El umbral se calculó con los ${fmt(nAll)} normales de validación, incluidos ${fmt(nn.n)} cuya señal tiene ruido. `
    + `Esos latidos ruidosos se copian peor: ${fmt(nn.above)} de los ${fmt(nn.n)} quedan sobre el umbral. Por eso, entre los ${fmt(E.n.N)} normales sin ruido `
    + `de la figura, las falsas alarmas son ${fmt(E.above.N)} (${pct(E.above.N, E.n.N)}); contando todos los normales, son ${fmt(fpAll)} de ${fmt(nAll)} (${pct(fpAll, nAll)}).`;
  ui.caption.textContent = `Error de reconstrucción de los latidos de validación, en escala logarítmica: arriba, los ${fmt(E.n.N)} normales sin ruido; `
    + `abajo, los ${fmt(nAnom)} anómalos (${fmt(E.n.V)} V, ${fmt(E.n.S)} S y ${fmt(E.n.other)} de otros tipos). Cada mitad muestra qué porcentaje de su grupo cae en cada franja de error. `
    + "Son los pacientes con que se fijó el umbral; la medición con los pacientes de prueba se hace una sola vez, al final.";
}
