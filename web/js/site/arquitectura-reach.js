// Secciones 2 y 3 de arquitectura.html: el campo receptivo de cada nivel sobre un latido real, y un
// filtro real del primer nivel recorriendo ese latido. Los números salen de content/arquitectura.json.
import { chart, el, fmt, line, range } from "./plot.js";
import { $, animator, pct, reducedMotion, responsive, toMs } from "./arquitectura-util.js";

const RF_TEXT = {
  1: "Un trozo de onda: alcanza para saber si la señal sube, baja o hace pico.",
  2: "Media onda P, o medio QRS.",
  3: "Un QRS completo, o una onda P entera.",
  4: "El QRS con parte de la P o de la T.",
  dense: "El latido entero: cada número del cuello depende de todas las muestras.",
};
const levelName = (lv) => (lv.level === "dense" ? "Capa densa" : `Nivel ${lv.level}`);
const ticksIn = (lo, hi, step) => range(Math.floor(hi / step) - Math.ceil(lo / step) + 1, (i) => (Math.ceil(lo / step) + i) * step);

// ---------- Qué ve cada nivel ----------
export function reach(d) {
  const model = d.model, beat = d.examples[0], L = model.input_length;
  const levels = model.receptive_field;
  const t = range(L, (i) => toMs(i, model));
  const host = $("fig-rf"), list = $("rf-list");
  let center = model.win_pre, active = null, refs = null, resume = 0;

  // Tramo de la entrada [a, b] que resume la posición del nivel más cercana a la muestra p
  const windowOf = (lv, p) => {
    if (lv.level === "dense") return [0, L - 1];
    const m = Math.min(lv.positions - 1, Math.max(0, Math.round(p / lv.stride)));
    const c = m * lv.stride, h = (lv.samples - 1) / 2;
    return [Math.max(0, c - h), Math.min(L - 1, c + h)];
  };

  function draw(W) {
    const compact = W < 560;
    const height = compact ? 310 : 350, rowH = compact ? 16 : 18;
    const margin = { top: 26, right: 14, bottom: 32, left: 46 };
    const bars = levels.length * rowH + 12;
    const ph = height - margin.top - margin.bottom;
    const lo = Math.min(...beat.mv), hi = Math.max(...beat.mv), span = hi - lo;
    const y0 = lo - 0.1 * span, y1 = hi + 0.06 * span + ((hi - lo + 0.16 * span) * bars) / (ph - bars);
    const c = chart(host, {
      width: W, height, margin, x: [t[0], t[L - 1]], y: [y0, y1], paper: { xUnit: 1000 },
      xTicks: compact ? [-200, 0, 200, 400] : [-200, -100, 0, 100, 200, 300, 400], yTicks: ticksIn(y0, hi + 0.1, 0.5),
      xFormat: (v) => `${fmt(v)} ms`, yLabel: "mV",
      label: "Latido normal con el tramo que ve una posición de cada nivel de la red",
    });
    const xS = (s) => Math.min(W - margin.right, Math.max(margin.left, c.sx(toMs(s, model))));
    const plotTop = margin.top + bars, plotBottom = height - margin.bottom;
    const bands = el("g", { class: "rf-bands" }, c.plot);
    const bandEls = levels.filter((lv) => lv.level !== "dense").map((lv) =>
      el("rect", { y: plotTop, height: plotBottom - plotTop, class: `rf-band rf-band-${lv.level}` }, bands));
    line(c, t, beat.mv, "s-trace s-thick");
    const cline = el("line", { y1: plotTop - 4, y2: plotBottom, class: "rf-center" }, c.plot);
    const dot = el("circle", { r: 4, class: "rf-dot" }, c.plot);
    const barEls = levels.map((lv, i) => {
      const y = margin.top + 2 + i * rowH;
      const g = el("g", { class: `rf-row rf-row-${lv.level}` }, c.plot);
      el("line", { x1: margin.left, x2: W - margin.right, y1: y + 5, y2: y + 5, class: "rf-track" }, g);
      const r = el("rect", { y, height: 10, rx: 2, class: "rf-bar" }, g);
      const tx = el("text", { y: y + 9, class: "rf-label" }, g);
      tx.textContent = `${levelName(lv)} · ${fmt(lv.ms)} ms`;
      return { g, r, tx, lv };
    });
    refs = { c, xS, bandEls, barEls, cline, dot, margin, W };
    update();
  }

  function update() {
    if (!refs) return;
    const { c, xS, bandEls, barEls, cline, dot, margin, W } = refs;
    let k = 0;
    for (const b of barEls) {
      const [a, z] = windowOf(b.lv, center);
      const xa = xS(a - 0.5), xz = xS(z + 0.5);
      b.r.setAttribute("x", xa.toFixed(1));
      b.r.setAttribute("width", Math.max(2, xz - xa).toFixed(1));
      const w = b.tx.getComputedTextLength ? b.tx.getComputedTextLength() : 90;
      if (b.lv.level === "dense") { b.tx.setAttribute("x", ((xa + xz) / 2).toFixed(1)); b.tx.setAttribute("text-anchor", "middle"); b.tx.classList.add("rf-label-in"); }
      else if (xz + 6 + w < W - margin.right) { b.tx.setAttribute("x", (xz + 6).toFixed(1)); b.tx.setAttribute("text-anchor", "start"); }
      else { b.tx.setAttribute("x", (xa - 6).toFixed(1)); b.tx.setAttribute("text-anchor", "end"); }
      b.g.classList.toggle("is-active", active === b.lv.level);
      if (b.lv.level !== "dense") {
        const band = bandEls[k++];
        band.setAttribute("x", xa.toFixed(1));
        band.setAttribute("width", Math.max(2, xz - xa).toFixed(1));
        band.classList.toggle("is-active", active === b.lv.level);
      }
    }
    const x = c.sx(t[center]);
    cline.setAttribute("x1", x.toFixed(1));
    cline.setAttribute("x2", x.toFixed(1));
    dot.setAttribute("cx", x.toFixed(1));
    dot.setAttribute("cy", c.sy(beat.mv[center]).toFixed(1));
  }

  // Barrido automático de ida y vuelta por el latido; arranca en el pico R
  const PERIOD = 14;
  const anim = animator(host, (s) => {
    center = Math.round(((L - 1) / 2) * (1 - Math.cos((2 * Math.PI * s) / PERIOD)));
    update();
  }, PERIOD);
  anim.seek((Math.acos(1 - (2 * model.win_pre) / (L - 1)) / (2 * Math.PI)) * PERIOD);

  const setFromPointer = (ev) => {
    if (!refs) return;
    const box = refs.c.svg.getBoundingClientRect();
    const x = ((ev.clientX - box.left) / box.width) * refs.W;
    const ms = refs.c.sx.invert(x);
    center = Math.min(L - 1, Math.max(0, Math.round((ms * model.fs) / 1000 + model.win_pre)));
    update();
  };
  const hold = () => { clearTimeout(resume); if (anim.playing) anim.pause(); };
  const release = () => {
    clearTimeout(resume);
    if (!reducedMotion()) resume = setTimeout(() => {
      // Retoma el barrido desde donde quedó el cursor
      const u = 1 - (2 * center) / (L - 1);
      anim.seek((Math.acos(Math.max(-1, Math.min(1, u))) / (2 * Math.PI)) * PERIOD);
      anim.play();
    }, 2500);
  };
  host.addEventListener("pointermove", (ev) => { hold(); setFromPointer(ev); });
  host.addEventListener("pointerdown", (ev) => { hold(); setFromPointer(ev); });
  host.addEventListener("pointerleave", release);
  host.tabIndex = 0;
  host.setAttribute("aria-label", "Figura del campo receptivo: use las flechas izquierda y derecha para mover el punto de mira");
  host.addEventListener("keydown", (ev) => {
    if (ev.key !== "ArrowLeft" && ev.key !== "ArrowRight") return;
    ev.preventDefault();
    hold();
    center = Math.min(L - 1, Math.max(0, center + (ev.key === "ArrowRight" ? 4 : -4)));
    update();
  });
  host.addEventListener("blur", release);

  for (const lv of levels) {
    const li = document.createElement("li");
    li.tabIndex = 0;
    li.dataset.level = String(lv.level);
    li.innerHTML = `<strong>${levelName(lv)}</strong><span class="rf-num">${lv.samples} muestras · ${fmt(lv.ms)} ms</span><span class="rf-desc">${RF_TEXT[lv.level]}</span>`;
    const on = () => {
      active = lv.level;
      for (const o of list.children) o.classList.toggle("is-active", o === li);
      update();
    };
    li.addEventListener("mouseenter", on);
    li.addEventListener("focus", on);
    li.addEventListener("click", on);
    list.appendChild(li);
  }
  list.addEventListener("mouseleave", () => {
    active = null;
    for (const o of list.children) o.classList.remove("is-active");
    update();
  });

  const strides = levels.filter((lv) => lv.stride).map((lv) => lv.stride);
  $("cap-rf").textContent = `Latido normal del registro ${beat.record} (validación), el más parecido a la forma mediana de los ${fmt(beat.group_size)} N limpios de val, en milivoltios. Cada barra es el tramo que resume una sola posición de ese nivel; las posiciones van de a ${strides.slice(0, -1).join(", ")} y ${strides.at(-1)} muestras, por eso las barras avanzan a saltos. Mueve el cursor sobre el latido para elegir dónde mirar.`;
  const last = levels.filter((lv) => lv.level !== "dense").at(-1), dense = levels.find((lv) => lv.level === "dense");
  $("rf-note").innerHTML = `<strong>El nivel ${last.level} todavía no ve el latido entero.</strong><span>Sus ${last.samples} muestras son ${fmt(last.ms)} ms, el ${pct(last.samples / dense.samples)} de la ventana de ${fmt(dense.ms)} ms. El latido completo recién se junta en la capa densa del cuello, donde cada número depende de las ${dense.samples} muestras: por eso el cuello es denso y no convolucional (D‑022).</span>`;

  responsive(host, draw);
}

// ---------- Un filtro real recorriendo el latido ----------
export function kernelDemo(d) {
  const kd = d.kernel_demo, model = d.model, z = d.examples[0].z, L = model.input_length;
  const host = $("fig-kernel");
  host.classList.add("stack");
  const t = range(L, (i) => toMs(i, model));
  const n = kd.out.length, half = (kd.weights.length - 1) / 2;
  const tOut = range(n, (j) => toMs(j * kd.stride, model));
  const peak = kd.out.indexOf(Math.max(...kd.out));
  const STEP = 0.05, PERIOD = n * STEP + 1.8;
  let refs = null;

  function draw(W) {
    host.textContent = "";
    const compact = W < 520;
    const top = document.createElement("div"), bottom = document.createElement("div");
    host.append(top, bottom);
    const margin = { top: 66, right: 14, bottom: 14, left: 46 };
    const zlo = Math.min(...z), zhi = Math.max(...z);
    const a = chart(top, {
      width: W, height: compact ? 210 : 230, margin, x: [t[0], t[L - 1]], y: [zlo - 0.3, zhi + 0.4], yTicks: [0],
      yFormat: () => "0", yLabel: "latido (z)", label: "Latido normalizado con la ventana del filtro",
    });
    const win = el("rect", { y: margin.top, height: a.height - margin.top - margin.bottom, class: "k-window" }, a.plot);
    line(a, t, z, "s-trace s-thick");
    const taps = range(kd.weights.length, () => el("circle", { r: 2.6, class: "k-tap" }, a.plot));

    // El filtro: sus 7 pesos, en un recuadro
    const gw = compact ? 78 : 96, gh = 44, gx = W - margin.right - gw, gy = 16;
    const glyph = el("g", { class: "k-glyph" }, a.svg);
    el("rect", { x: gx, y: gy, width: gw, height: gh, rx: 6, class: "k-glyph-bg" }, glyph);
    const wmax = Math.max(...kd.weights.map(Math.abs));
    const base = gy + gh / 2, step = (gw - 16) / (kd.weights.length - 1);
    el("line", { x1: gx + 6, x2: gx + gw - 6, y1: base, y2: base, class: "k-glyph-axis" }, glyph);
    kd.weights.forEach((w, i) => {
      const x = gx + 8 + i * step, y = base - (w / wmax) * 14;
      el("line", { x1: x, x2: x, y1: base, y2: y, class: "k-stem" }, glyph);
      el("circle", { cx: x, cy: y, r: 2.2, class: "k-stem-dot" }, glyph);
    });
    el("text", { x: gx - 8, y: gy + gh / 2 + 4, "text-anchor": "end", class: "k-glyph-label" }, glyph).textContent = `el filtro: ${kd.weights.length} pesos`;

    const omax = Math.max(...kd.out);
    const b = chart(bottom, {
      width: W, height: compact ? 130 : 140, margin: { top: 26, right: 14, bottom: 32, left: 46 },
      x: [t[0], t[L - 1]], y: [0, omax * 1.12], yTicks: [0], yFormat: () => "0",
      xTicks: compact ? [-200, 0, 200, 400] : [-200, -100, 0, 100, 200, 300, 400], xFormat: (v) => `${fmt(v)} ms`,
      yLabel: "salida del filtro", label: "Salida del filtro a lo largo del latido",
    });
    const out = el("path", { class: "k-out" }, b.plot);
    const odot = el("circle", { r: 3.5, class: "k-out-dot" }, b.plot);
    const guides = [a, b].map((ch) => el("line", { y1: ch.margin.top, y2: ch.height - ch.margin.bottom, class: "k-guide" }, ch.plot));
    refs = { a, b, win, taps, out, odot, guides };
    if (anim.playing) frame(anim.t); else show(reducedMotion() ? peak : n - 1, true);
  }

  function show(m, full = false) {
    if (!refs) return;
    const { a, b, win, taps, out, odot, guides } = refs;
    const c = m * kd.stride;
    const lo = a.margin.left, hi = a.width - a.margin.right;
    const xa = Math.max(lo, a.sx(toMs(c - half - 0.5, model))), xz = Math.min(hi, a.sx(toMs(c + half + 0.5, model)));
    win.setAttribute("x", xa.toFixed(1));
    win.setAttribute("width", (xz - xa).toFixed(1));
    taps.forEach((tap, i) => {
      const s = c - half + i, inside = s >= 0 && s < L;
      tap.classList.toggle("is-pad", !inside);
      tap.setAttribute("cx", a.sx(toMs(s, model)).toFixed(1));
      tap.setAttribute("cy", a.sy(inside ? z[s] : 0).toFixed(1));
    });
    const upto = full ? n - 1 : m;
    let dd = "";
    for (let j = 0; j <= upto; j++) dd += `${j ? "L" : "M"}${b.sx(tOut[j]).toFixed(1)},${b.sy(kd.out[j]).toFixed(1)}`;
    out.setAttribute("d", dd);
    odot.setAttribute("cx", b.sx(tOut[m]).toFixed(1));
    odot.setAttribute("cy", b.sy(kd.out[m]).toFixed(1));
    const x = a.sx(toMs(c, model)).toFixed(1);
    for (const g of guides) { g.setAttribute("x1", x); g.setAttribute("x2", x); }
  }

  const frame = (s) => show(Math.min(n - 1, Math.floor(s / STEP)));
  const anim = animator(host, frame, PERIOD);

  $("kernel-n").textContent = String(kd.n_filters);
  $("cap-kernel").textContent = `Uno de los ${kd.n_filters} filtros del primer nivel del modelo con cuello de ${kd.latent_dim}${d.decision.chosen === kd.latent_dim ? ", el modelo final" : ""} (el canal ${kd.channel + 1}), tal como quedó entrenado, sobre el latido normal de ejemplo. Arriba, la ventana de ${kd.weights.length} muestras avanza de a ${kd.stride}; abajo, la salida del filtro después de BatchNorm y ReLU, con la mitad de posiciones (${n}). Su salida es máxima a ${fmt(toMs(peak * kd.stride, model))} ms del pico R, en pleno QRS, y mucho menor en el resto del latido.`;

  responsive(host, draw);
}
