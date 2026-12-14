// Sección 1 de autoencoder.html: un latido real atraviesa el autoencoder.
// Entrada → encoder (mapas cada vez más cortos) → cuello (los números latentes) → decoder → copia.
// La geometría se calcula en coordenadas de flujo: u avanza con el latido y v es la dirección
// transversal. Así el mismo dibujo sirve en horizontal (pantallas anchas) y en vertical (móvil).
import { el, fmt } from "./plot.js";
import { chipGroup, fmtErr, instantly, onceVisible, reduceMotion, watchWidth } from "./autoencoder-common.js";

const STEP_MS = [1800, 3000, 2400, 3000, 3200];
const STEP_NAMES = ["Entrada", "Encoder", "Cuello", "Decoder", "Comparación"];
const NARROW = 760; // por debajo de este ancho, el dibujo va en vertical
let uid = 0;

// Mapa interno en escala de grises; se usa como máscara, así el color sale del CSS (tema claro u oscuro)
function mapImage(map, timeAlongX) {
  const key = timeAlongX ? "urlX" : "urlY";
  map.cache ??= {};
  if (map.cache[key]) return map.cache[key];
  const { rows, length, data } = map;
  const canvas = document.createElement("canvas");
  canvas.width = timeAlongX ? length : rows;
  canvas.height = timeAlongX ? rows : length;
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(canvas.width, canvas.height);
  for (let r = 0; r < rows; r++) {
    for (let t = 0; t < length; t++) {
      const g = Math.round(255 * Math.sqrt(parseInt(data[r * length + t], 16) / 15));
      const p = 4 * (timeAlongX ? r * length + t : t * rows + r);
      img.data[p] = img.data[p + 1] = img.data[p + 2] = g;
      img.data[p + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  map.cache[key] = canvas.toDataURL();
  return map.cache[key];
}

// Escalas de un gráfico de latido dentro de un recuadro de pantalla
function scaler(box, n, yr, pad = 8) {
  return {
    x: (i) => box.x + pad + (i * (box.w - 2 * pad)) / (n - 1),
    y: (v) => box.y + pad + ((yr[1] - v) * (box.h - 2 * pad)) / (yr[1] - yr[0]),
  };
}

function tracePath(sc, ys) {
  return ys.map((v, i) => `${i ? "L" : "M"}${sc.x(i).toFixed(1)},${sc.y(v).toFixed(1)}`).join("");
}

// Zona entre el latido y su copia: ida por uno y vuelta por la otra
function gapPath(sc, a, b) {
  let d = tracePath(sc, a);
  for (let i = b.length - 1; i >= 0; i--) d += `L${sc.x(i).toFixed(1)},${sc.y(b[i]).toFixed(1)}`;
  return `${d}Z`;
}

function render(host, ex, ctx, vertical) {
  const k = ex.latent.length;
  const vals = [...ex.x, ...ex.recon];
  const yr = [Math.min(...vals) - 0.3, Math.max(...vals) + 0.3];
  const lv = (m) => Math.log2(m.channels / 16);
  const G = vertical
    ? { W: 360, chartU: 104, chartV: 340, thick: (m) => 9 + 5 * lv(m), len: (m) => 44 + 1.55 * m.length,
      inner: 26, outer: 46, pitch: 17, barW: 11, barMax: 44, head: 36, vc: 180, tail: 24 }
    : { W: 1040, H: 266, chartU: 150, chartV: 132, thick: (m) => 12 + 6 * lv(m), len: (m) => 44 + 0.97 * m.length,
      inner: 32, pitch: 26, barW: 14, barMax: 50, head: 0, vc: 128, tail: 10 };
  const groupsDef = [
    { key: "in", label: "Entrada", items: [{ kind: "chart" }] },
    { key: "enc", label: "Encoder", items: ex.encoder.map((m) => ({ kind: "map", m })) },
    { key: "z", label: "Cuello", items: [{ kind: "bars" }] },
    { key: "dec", label: "Decoder", items: ex.decoder.map((m) => ({ kind: "map", m })) },
    { key: "out", label: "Salida", items: [{ kind: "chart" }] },
  ];
  const du = (it) => it.kind === "chart" ? G.chartU : it.kind === "bars" ? k * G.pitch : G.thick(it.m);
  const dv = (it) => it.kind === "chart" ? G.chartV : it.kind === "bars" ? 2 * G.barMax : G.len(it.m);
  if (!vertical) {
    const used = groupsDef.flatMap((g) => g.items).reduce((s, it) => s + du(it), 0) + 6 * G.inner;
    G.outer = (G.W - used) / 4;
  }
  // Posiciones a lo largo del flujo
  let u = vertical ? 6 : 0;
  for (const [gi, g] of groupsDef.entries()) {
    if (gi) u += G.outer;
    g.headU = u;
    u += G.head;
    g.items.forEach((it, i) => {
      if (i) u += G.inner;
      it.u0 = u; it.du = du(it); it.dv = dv(it); u += it.du; it.u1 = u;
    });
    g.u0 = g.items[0].u0; g.u1 = u;
  }
  const H = vertical ? u + 30 : G.H;
  const vc = G.vc;
  // De coordenadas de flujo a pantalla
  const R = (u0, v0, w, h) => vertical ? { x: v0, y: u0, w: h, h: w } : { x: u0, y: v0, w, h };
  const P = (uu, vv) => vertical ? [vv, uu] : [uu, vv];
  const pts = (list) => list.map(([a, b]) => P(a, b).map((n) => n.toFixed(1)).join(",")).join(" ");
  const rectAttrs = (r, extra = {}) => ({ x: r.x.toFixed(1), y: r.y.toFixed(1), width: r.w.toFixed(1), height: r.h.toFixed(1), ...extra });

  host.textContent = "";
  const svg = el("svg", { viewBox: `0 0 ${G.W} ${H.toFixed(0)}`, role: "img", class: vertical ? "is-vertical" : "" }, host);
  const above = ex.error > ctx.thr;
  svg.setAttribute("aria-label", `Un latido ${ex.kind === "N" ? "normal" : "ventricular"} del registro ${ex.record} entra al autoencoder, `
    + `se resume en ${k} números y se reconstruye. Error de reconstrucción ${fmtErr(ex.error)}, `
    + `${above ? "sobre" : "bajo"} el umbral de ${fmtErr(ctx.thr)}.`);
  const defs = el("defs", {}, svg);
  const back = el("g", { class: "ae-skel" }, svg);
  const front = el("g", {}, svg);
  const items = [];
  const groups = [];
  const add = (node, step, delay = 0) => { node.classList.add("ae-st"); items.push({ node, step, delay }); return node; };
  const label = (x, y, txt, cls, anchor = "middle", parent = back) => {
    const t = el("text", { x: x.toFixed(1), y: y.toFixed(1), class: cls, "text-anchor": anchor }, parent);
    t.textContent = txt;
    return t;
  };
  const arrow = (u1, u2, step) => {
    const g = add(el("g", { class: "ae-arrow" }, front), step);
    el("path", { d: `M${P(u1, vc).join(",")}L${P(u2, vc).join(",")}` }, g);
    el("polyline", { points: pts([[u2 - 6, vc - 5], [u2, vc], [u2 - 6, vc + 5]]) }, g);
  };
  const bottomY = H - 12;

  // Gráfico de entrada o de salida, con la traza revelada de izquierda a derecha
  const chartBox = (it) => R(it.u0, vc - it.dv / 2, it.du, it.dv);
  const reveal = (box, step, delay) => {
    const id = `ae-clip-${++uid}`;
    const cp = el("clipPath", { id }, defs);
    add(el("rect", rectAttrs(box, { class: "ae-reveal" }), cp), step, delay);
    return `url(#${id})`;
  };

  groupsDef.forEach((g, gi) => {
    const step = gi + 1;
    const gNode = el("g", { class: `ae-group ae-group-${g.key}` }, back);
    groups.push({ node: gNode, step });
    // Rótulos del grupo
    if (vertical) {
      label(10, g.headU + 16, g.label, "ae-group-label", "start", gNode);
    } else {
      label((g.u0 + g.u1) / 2, 18, g.label, "ae-group-label", "middle", gNode);
    }
    if (gi) arrow(groupsDef[gi - 1].u1 + (groupsDef[gi - 1].items[0].kind === "map" ? G.tail + 6 : 8),
      g.u0 - (g.items[0].kind === "map" ? 16 : 8), step);

    if (g.key === "in" || g.key === "out") {
      const box = chartBox(g.items[0]);
      const sc = scaler(box, ex.x.length, yr);
      el("rect", rectAttrs(box, { rx: 6, class: "ae-box" }), gNode);
      el("line", { x1: box.x + 4, x2: box.x + box.w - 4, y1: sc.y(0), y2: sc.y(0), class: "ae-zero" }, gNode);
      const countPos = vertical ? [350, g.headU + 16] : [(g.u0 + g.u1) / 2, bottomY];
      if (g.key === "in") {
        el("path", { d: tracePath(sc, ex.x), class: "ae-trace", "clip-path": reveal(box, step, 0.1) }, front);
        label(...countPos, `${ex.x.length} números`, "ae-dim", vertical ? "end" : "middle", gNode);
      } else {
        add(el("path", { d: tracePath(sc, ex.x), class: "ae-ghost" }, front), step, 0);
        add(el("path", { d: gapPath(sc, ex.x, ex.recon), class: `ae-gap${above ? " is-above" : ""}` }, front), step, 1.6);
        el("path", { d: tracePath(sc, ex.recon), class: "ae-recon", "clip-path": reveal(box, step, 0.3) }, front);
        const t = label(...countPos, `${above ? "▲ " : ""}error ${fmtErr(ex.error)}`, `ae-err${above ? " is-above" : ""}`,
          vertical ? "end" : "middle", front);
        add(t, step, 1.8);
      }
    } else if (g.key === "enc" || g.key === "dec") {
      const first = g.items[0], last = g.items[g.items.length - 1];
      const pad = 10;
      el("polygon", {
        class: "ae-funnel",
        points: pts([[first.u0 - pad, vc - first.dv / 2 - pad], [last.u1 + G.tail, vc - last.dv / 2 - pad],
          [last.u1 + G.tail, vc + last.dv / 2 + pad], [first.u0 - pad, vc + first.dv / 2 + pad]]),
      }, gNode);
      g.items.forEach((it, i) => {
        const box = R(it.u0, vc - it.dv / 2, it.du, it.dv);
        const id = `ae-mask-${++uid}`;
        const mask = el("mask", { id, maskUnits: "userSpaceOnUse", ...rectAttrs(box) }, defs);
        el("image", { href: mapImage(it.m, vertical), preserveAspectRatio: "none", class: "ae-map-img", ...rectAttrs(box) }, mask);
        el("rect", rectAttrs(box, { class: "ae-map-bg" }), gNode);
        const mg = add(el("g", { class: `ae-map ae-map-${g.key}` }, front), step, 0.35 + i * 0.55);
        el("rect", rectAttrs(box, { class: "ae-map-fill", mask: `url(#${id})` }), mg);
        el("rect", rectAttrs(box, { class: "ae-map-frame" }), mg);
        const dims = `${it.m.channels}×${it.m.length}`;
        if (vertical) label(vc, it.u1 + 16, dims, "ae-dim", "middle", gNode);
        else label((it.u0 + it.u1) / 2, bottomY, dims, "ae-dim", "middle", gNode);
      });
    } else {
      const it = g.items[0];
      el("rect", rectAttrs(R(it.u0 - 8, vc - G.barMax - 8, it.du + 16, 2 * G.barMax + 16), { rx: 8, class: "ae-waist" }), gNode);
      el("line", { class: "ae-zero", ...(vertical
        ? { x1: vc, x2: vc, y1: it.u0 - 4, y2: it.u1 + 4 }
        : { x1: it.u0 - 4, x2: it.u1 + 4, y1: vc, y2: vc }) }, gNode);
      const scaleZ = G.barMax / ctx.zMax;
      ex.latent.forEach((z, i) => {
        const uc = it.u0 + G.pitch * (i + 0.5);
        const len = Math.max(Math.abs(z) * scaleZ, 0.8);
        const up = z >= 0;
        // Positivo: hacia arriba (horizontal) o hacia la derecha (vertical)
        const v0 = vertical ? (up ? vc : vc - len) : (up ? vc - len : vc);
        const grow = vertical ? (up ? "grow-right" : "grow-left") : (up ? "grow-up" : "grow-down");
        add(el("rect", rectAttrs(R(uc - G.barW / 2, v0, G.barW, len), { rx: 2, class: `ae-bar ${grow}` }), front), step, 0.25 + i * 0.1);
        const val = vertical
          ? label(vc + G.barMax + 12, uc + 4, fmt(z, 1), "ae-val", "start", front)
          : label(uc, vc + G.barMax + 22, fmt(z, 1), "ae-val", "middle", front);
        add(val, step, 0.8 + i * 0.1);
      });
      if (vertical) label(350, g.headU + 16, `${k} números`, "ae-dim", "end", gNode);
      else label((g.u0 + g.u1) / 2, bottomY, `${k} números`, "ae-dim", "middle", gNode);
    }
  });
  return { items, groups };
}

function stepText(s, ex, ctx) {
  const k = ex.latent.length;
  const n = ex.x.length;
  const above = ex.error > ctx.thr;
  const who = ex.kind === "N" ? "un latido normal (N)" : "una extrasístole ventricular (V)";
  return [
    "",
    `Entra ${who} del registro ${ex.record}: ${n} números, uno por cada muestra de la señal (${fmt(n / ctx.fs, 2)} s), ya normalizados.`,
    "El encoder lo recorre con filtros, en cuatro niveles. Cada mapa mide la mitad de largo que el anterior y tiene el doble de filtros: ve trozos cada vez más largos del latido.",
    `El cuello: una capa resume todos esos mapas en ${k} números, ${fmt(n / k)} veces menos que la entrada. Es lo único que pasa al otro lado.`,
    `El decoder hace el camino inverso: con solo esos ${k} números dibuja mapas cada vez más largos, hasta volver a ${n} muestras.`,
    above
      ? `La copia (en cian) no sigue bien al original: el decoder solo sabe dibujar variaciones de un latido normal, y este no lo es. Error: ${fmtErr(ex.error)}, ${fmt(ex.error / ctx.thr, 1)} veces el umbral (${fmtErr(ctx.thr)}). Alarma.`
      : `La copia (en cian) casi tapa al original. Error: ${fmtErr(ex.error)}, por debajo del umbral (${fmtErr(ctx.thr)}). Sin alarma.`,
  ][s];
}

export function pipelineFigure(d, ui) {
  const examples = d.pipeline;
  const ctx = {
    zMax: Math.max(...examples.flatMap((e) => e.latent.map(Math.abs))),
    thr: d.run.threshold,
    fs: d.run.fs,
  };
  const host = ui.host;
  let ex = 0, step = 0, timer = null, playing = false, vertical = false, fig = null, built = false;

  const stepButtons = STEP_NAMES.map((name, i) => {
    const li = document.createElement("li");
    const b = document.createElement("button");
    b.type = "button";
    b.innerHTML = `<span class="ae-step-bar"><span></span></span><span class="ae-step-name"><span class="ae-step-n">${i + 1}</span><span class="ae-step-label">${name}</span></span>`;
    b.setAttribute("aria-label", `Paso ${i + 1}: ${name}`);
    b.style.setProperty("--dur", `${STEP_MS[i]}ms`);
    b.addEventListener("click", () => { stop(); apply(i + 1, !reduceMotion.matches); });
    li.appendChild(b);
    ui.steps.appendChild(li);
    return b;
  });

  function apply(s, animate) {
    step = s;
    for (const it of fig.items) {
      it.node.style.setProperty("--d", animate && it.step === s ? `${it.delay}s` : "0s");
      it.node.classList.toggle("is-shown", it.step <= s);
    }
    for (const g of fig.groups) g.node.classList.toggle("is-current", g.step === s);
    stepButtons.forEach((b, i) => {
      const n = i + 1;
      b.classList.toggle("is-done", n < s || (n === s && !playing));
      b.classList.toggle("is-filling", playing && n === s);
      if (n === s) b.setAttribute("aria-current", "step"); else b.removeAttribute("aria-current");
    });
    ui.text.textContent = stepText(s, examples[ex], ctx);
  }

  function build() {
    fig = render(host, examples[ex], ctx, vertical);
    instantly(host, () => apply(step, false));
    ui.caption.textContent = `Un latido real de validación (registro ${examples[ex].record}), de un paciente que la red no vio al entrenar, `
      + `atraviesa el modelo final, con cuello de ${examples[ex].latent.length} (D‑024); es el de error mediano entre los de su tipo. Los mapas brillan donde se activan los filtros de cada nivel; `
      + "debajo de cada uno, cuántos filtros tiene y cuántos valores mide. Las barras son los números del cuello de este latido. "
      + "El error es el promedio de las diferencias al cuadrado entre la copia y el original.";
  }

  function stop() {
    clearTimeout(timer);
    playing = false;
  }

  function advance(s) {
    apply(s, true);
    timer = setTimeout(() => {
      if (s < STEP_MS.length) advance(s + 1);
      else { playing = false; apply(s, false); }
    }, STEP_MS[s - 1]);
  }

  function play() {
    stop();
    if (reduceMotion.matches) { apply(STEP_MS.length, false); return; }
    playing = true;
    instantly(host, () => apply(0, false));
    requestAnimationFrame(() => advance(1));
  }

  chipGroup(ui.chips, examples.map((e, i) => ({
    key: i, label: e.kind === "N" ? "Latido normal (N)" : "Latido ventricular (V)",
  })), (i) => { ex = i; stop(); build(); play(); });
  ui.play.addEventListener("click", play);

  watchWidth(host, NARROW, (narrow) => {
    vertical = narrow;
    host.classList.toggle("is-vertical", narrow);
    build();
    built = true;
  });
  if (!built) build();
  if (reduceMotion.matches) apply(STEP_MS.length, false);
  else onceVisible(host, () => { if (step === 0 && !playing) play(); });
}
