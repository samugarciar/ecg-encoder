// Sección 1 de arquitectura.html: el reloj de arena. La red capa por capa con la forma real de
// cada tensor (medida en scripts/build_web_arquitectura.py), un pulso que la recorre de la
// entrada a la salida y un panel que explica la capa elegida.
import { el, fmt, pathFrom, range, scale } from "./plot.js";
import { animator, fmtSig, responsive } from "./arquitectura-util.js";

const ORDER = ["input", "enc1", "enc2", "enc3", "enc4", "to_latent", "latent", "from_latent", "dec1", "dec2", "dec3", "dec4"];

// Línea de tiempo del pulso, en segundos: la entrada se dibuja, el pulso pasa por cada capa y la
// salida se dibuja; luego una pausa y se borra para empezar otra vez.
const T_INPUT = 1.0, T_STEP = 0.45, T_OUTPUT = 1.2, T_HOLD = 1.6, T_FADE = 0.4;
const STEPS = ORDER.slice(1, -1); // del nivel 1 a la subida 3
const T_OUT0 = T_INPUT + STEPS.length * T_STEP;
const PERIOD = T_OUT0 + T_OUTPUT + T_HOLD + T_FADE;
const ease = (u) => (u < 0 ? 0 : u > 1 ? 1 : u * u * (3 - 2 * u));

export function hourglass(d, ui) {
  const model = d.model;
  const S = Object.fromEntries(model.stages.map((s) => [s.id, s]));
  const rf = Object.fromEntries(model.receptive_field.map((r) => [r.level, r]));
  const ex = d.examples[0];
  const run = (lat) => d.runs.find((r) => r.latent_dim === lat);
  const flat = S.to_latent.in[0];
  const k = model.kernel_size;
  const preMs = (model.win_pre * 1000) / model.fs;
  const winMs = (model.input_length * 1000) / model.fs;

  let latent = d.decision.chosen ?? d.runs[0].latent_dim; // el modelo final (D-024), si ya hay
  let rows = {};     // id → { g, y0, y1, cy }
  let parts = {};    // elementos que anima el pulso
  let hovered = null, lit = null, shown = null;

  const LxC = (shape) => (shape.length === 2 ? `${fmt(shape[1])} × ${fmt(shape[0])}` : fmt(shape[0]));
  const denseIn = () => flat * latent + latent;
  const denseOut = () => latent * flat + flat;
  const totalParams = () => model.params_by_latent[String(latent)];

  // ---------- Qué hace cada capa (texto del panel) ----------
  const BN = ["BatchNorm", "Reescala cada canal para que su media y su varianza se mantengan estables mientras la red aprende: entrena más rápido y más parejo."];
  const RELU = ["ReLU", "La activación: deja pasar los valores positivos y pone en cero los negativos. Cada canal se enciende solo donde aparece su patrón."];

  function describe(id) {
    const s = S[id];
    if (id === "input") {
      return {
        kicker: "Entrada", title: "El latido, normalizado",
        shape: `${LxC(s.out)}: ${fmt(s.out[1])} posiciones, 1 canal`,
        ops: [
          ["Ventana", `${fmt(model.input_length)} muestras alrededor del pico R: ${fmt(preMs)} ms antes y ${fmt(winMs - preMs)} ms después, ${fmt(winMs)} ms a ${fmt(model.fs)} Hz.`],
          ["z-score", "A cada latido se le resta su media y se divide por su desviación, para que la red compare formas y no amplitudes (D‑008)."],
        ],
        meta: [["parámetros", "0"]],
      };
    }
    if (s && s.kind === "down") {
      const [cin, lin] = s.in, [cout, lout] = s.out, r = rf[s.level];
      return {
        kicker: "Encoder", title: `Nivel ${s.level}`, shape: `entra ${LxC(s.in)} → sale ${LxC(s.out)}`,
        ops: [
          ["Convolución", `${fmt(cout)} filtros de ${k} muestras recorren ${cin === 1 ? "el latido" : `los ${fmt(cin)} canales del nivel anterior`}. Cada filtro mide, en cada lugar, cuánto se parece la señal a su patrón.`],
          ["Bajada ×2", `El filtro avanza de a 2 posiciones (paso 2): de ${fmt(lin)} quedan ${fmt(lout)}. Se pierde resolución y se gana alcance.`],
          BN, RELU,
        ],
        meta: [["parámetros", fmt(s.params)], ["ve del latido", `${fmt(r.ms)} ms (${r.samples} muestras)`]],
      };
    }
    if (id === "to_latent") {
      const [c4, l4] = S.enc4.out;
      return {
        kicker: "Hacia el cuello", title: "Capa densa", shape: `entra ${fmt(flat)} → sale ${latent}`,
        ops: [
          ["Aplanar", `Las ${fmt(l4)} × ${fmt(c4)} salidas del nivel 4 se ponen en fila: ${fmt(flat)} números.`],
          ["Capa densa", `Cada uno de los ${latent} números del cuello es una suma ponderada de los ${fmt(flat)}, así que depende del latido entero (${fmt(winMs)} ms).`],
        ],
        meta: [["parámetros", fmt(denseIn())], ["ve del latido", `${fmt(winMs)} ms (todo)`]],
      };
    }
    if (id === "latent") {
      return {
        kicker: "El cuello de botella", title: `${latent} números por latido`, shape: `${latent} valores, sin eje de tiempo`,
        ops: [
          ["El resumen", `Todo lo que la red guarda de un latido cabe en ${latent} números. Las barritas del cuello son los de este latido de ejemplo.`],
          ["Por qué sirve", "Solo vio latidos normales al entrenar, así que aprendió a describir bien esos. Un latido raro no cabe bien en estos números y se reconstruye peor."],
        ],
        meta: [["parámetros", "0"], ["compresión", `${fmt(model.input_length / latent)} veces menos que la entrada`]],
      };
    }
    if (id === "from_latent") {
      const [c4, l4] = s.out;
      return {
        kicker: "Desde el cuello", title: "Capa densa", shape: `entra ${latent} → sale ${LxC(s.out)}`,
        ops: [
          ["Capa densa", `De ${latent} números vuelve a ${fmt(flat)}.`],
          ["Reordenar", `Se acomodan en ${fmt(l4)} posiciones × ${fmt(c4)} canales, la forma que tenía el nivel 4: aquí empieza el espejo.`],
        ],
        meta: [["parámetros", fmt(denseOut())]],
      };
    }
    if (s && s.kind === "up") {
      const i = Number(id.slice(3)), [cin, lin] = s.in, cout = s.out[0];
      const mirror = model.stages.find((m) => m.kind === "down" && m.out[0] === s.out[0] && m.out[1] === s.out[1]);
      return {
        kicker: "Decoder", title: `Subida ${i}`, shape: `entra ${LxC(s.in)} → sale ${LxC(s.out)}`,
        ops: [
          ["Subida ×2", `Interpolación lineal: entre cada dos posiciones agrega una intermedia, de ${fmt(lin)} a ${fmt(lin * 2)}. No tiene pesos.`],
          ["Convolución", `${fmt(cout)} filtros de ${k} muestras, de a una posición: rellenan el detalle y pasan de ${fmt(cin)} a ${fmt(cout)} canales.`],
          BN, RELU,
        ],
        meta: [["parámetros", fmt(s.params)], ["misma forma que", mirror ? `el nivel ${mirror.level}` : "—"]],
      };
    }
    // Última subida y salida
    const r = run(latent), e = ex.runs[String(latent)];
    return {
      kicker: "Salida", title: "El latido reconstruido", shape: `entra ${LxC(s.in)} → sale ${LxC(s.out)}`,
      ops: [
        ["Subida ×2", `De ${fmt(s.in[1])} a ${fmt(s.up[1])} posiciones, otra vez por interpolación.`],
        ["Convolución final", `Un solo filtro de ${k} junta los ${fmt(s.in[0])} canales en una señal: el latido reconstruido. Sin activación, para que pueda ser negativa como el latido normalizado.`],
        ["Error", `Se compara con la entrada muestra a muestra (MSE). Para este latido normal, con cuello de ${latent}: ${fmtSig(e.error)}. El umbral de ese modelo es ${fmtSig(r.val.threshold)}.`],
      ],
      meta: [["parámetros", fmt(s.params)]],
    };
  }

  function renderPanel(id) {
    const p = describe(id);
    ui.panel.innerHTML = `
      <p class="hg-kicker">${p.kicker}</p>
      <h3>${p.title}</h3>
      <p class="hg-shape">${p.shape}</p>
      <dl class="hg-ops">${p.ops.map(([a, b]) => `<div><dt>${a}</dt><dd>${b}</dd></div>`).join("")}</dl>
      <dl class="hg-meta">${p.meta.map(([a, b]) => `<div><dt>${a}</dt><dd>${b}</dd></div>`).join("")}</dl>`;
  }

  function show(id) {
    if (id === shown) return;
    shown = id;
    renderPanel(id);
    for (const [rid, r] of Object.entries(rows)) r.g.classList.toggle("is-selected", rid === hovered);
  }

  // ---------- Dibujo ----------
  function draw(W) {
    const host = ui.host;
    host.textContent = "";
    const compact = W < 470;
    const L0 = model.input_length;
    const labelL = compact ? 60 : 108, labelR = compact ? 62 : 92;
    const avail = W - labelL - labelR, cx = labelL + avail / 2;
    const sx = avail / L0, sy = compact ? 0.5 : 0.62;
    const beatH = compact ? 50 : 62, gap = compact ? 16 : 20, funnel = compact ? 22 : 28;
    const pitch = compact ? 2.6 : 3;

    // Posiciones verticales de cada fila
    const pos = {};
    let y = 24;
    const put = (id, h, after = gap) => { pos[id] = { y0: y, y1: y + h }; y += h + after; };
    put("input", beatH);
    for (const id of ["enc1", "enc2", "enc3"]) put(id, S[id].out[0] * sy);
    put("enc4", S.enc4.out[0] * sy, 0);
    put("to_latent", funnel, 0);
    put("latent", 32 * pitch, 0);
    put("from_latent", funnel + S.from_latent.out[0] * sy);
    for (const id of ["dec1", "dec2"]) put(id, S[id].out[0] * sy);
    put("dec3", S.dec3.out[0] * sy);
    put("dec4", beatH, 10);
    const H = y;

    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "hg-svg", role: "group", "aria-label": "Diagrama del autoencoder, capa por capa" }, host);
    const blockOf = (id, y0) => {
      const [c, len] = S[id].out;
      const w = len * sx;
      return { x: cx - w / 2, y: y0, w, h: c * sy };
    };

    // Encabezados de las columnas
    const head = el("g", { class: "hg-head", "aria-hidden": "true" }, svg);
    el("text", { x: labelL - 14, y: 12, "text-anchor": "end" }, head).textContent = "Capa";
    el("text", { x: W - 6, y: 12, "text-anchor": "end" }, head).textContent = compact ? "Forma" : "posiciones × canales";

    // Encoder y decoder, al costado
    if (!compact) {
      const side = el("g", { class: "hg-side", "aria-hidden": "true" }, svg);
      for (const [label, a, b] of [["Encoder", pos.enc1.y0, pos.to_latent.y1], ["Decoder", pos.from_latent.y0, pos.dec4.y0 - 4]]) {
        el("line", { x1: 22, x2: 22, y1: a, y2: b }, side);
        const t = el("text", { x: 0, y: 0, transform: `translate(12 ${(a + b) / 2}) rotate(-90)`, "text-anchor": "middle" }, side);
        t.textContent = label;
      }
    }

    el("line", { x1: cx, x2: cx, y1: pos.input.y1, y2: pos.dec4.y0, class: "hg-spine" }, svg);

    rows = {};
    parts = {};
    const zAll = [...ex.z, ...ex.runs[String(latent)].recon];
    const zLo = Math.min(...zAll), zHi = Math.max(...zAll);
    const xb = (i) => cx - avail / 2 + (i + 0.5) * sx;
    const xs = range(L0);
    const beatPath = (vals, y0, y1) => pathFrom(xs, vals, xb, scale(zLo, zHi, y1 - 4, y0 + 4));

    ORDER.forEach((id, i) => {
      const { y0, y1 } = pos[id];
      // Zona sensible: toda la franja hasta la mitad del espacio con sus vecinas, etiquetas incluidas
      const top = i ? (pos[ORDER[i - 1]].y1 + y0) / 2 : y0 - 8;
      const bottom = i < ORDER.length - 1 ? (y1 + pos[ORDER[i + 1]].y0) / 2 : y1 + 8;
      const g = el("g", { class: `hg-stage hg-${S[id]?.kind || id}`, "data-id": id, tabindex: "0", role: "button" }, svg);
      const desc = describe(id);
      g.setAttribute("aria-label", `${desc.kicker}: ${desc.title}. ${desc.shape}`);
      el("rect", { x: 0, y: top, width: W, height: bottom - top, class: "hg-hit" }, g);
      let cy = (y0 + y1) / 2, dims = "";

      if (id === "input") {
        el("rect", { x: cx - avail / 2, y: y0, width: avail, height: y1 - y0, class: "hg-beat-bg", rx: 4 }, g);
        parts.input = el("path", { d: beatPath(ex.z, y0, y1), class: "hg-beat", pathLength: 1 }, g);
        dims = LxC(S.input.out);
      } else if (id === "dec4") {
        el("rect", { x: cx - avail / 2, y: y0, width: avail, height: y1 - y0, class: "hg-beat-bg", rx: 4 }, g);
        parts.ghost = el("path", { d: beatPath(ex.z, y0, y1), class: "hg-ghost" }, g);
        parts.output = el("path", { d: beatPath(ex.runs[String(latent)].recon, y0, y1), class: "hg-recon", pathLength: 1 }, g);
        dims = LxC(S.dec4.out);
      } else if (id === "to_latent" || id === "from_latent") {
        const b4 = blockOf("enc4", pos.enc4.y0);
        const nh = (latent * pitch) / 2, lc = (pos.latent.y0 + pos.latent.y1) / 2;
        if (id === "to_latent") {
          el("path", { d: `M${b4.x},${y0}H${b4.x + b4.w}L${cx + 3},${lc - nh}H${cx - 3}Z`, class: "hg-funnel" }, g);
          dims = `${fmt(flat)} → ${latent}`;
        } else {
          const b = blockOf("from_latent", y0 + funnel);
          el("path", { d: `M${cx - 3},${lc + nh}H${cx + 3}L${b.x + b.w},${b.y}H${b.x}Z`, class: "hg-funnel" }, g);
          el("rect", { x: b.x, y: b.y, width: b.w, height: b.h, class: "hg-block" }, g);
          cy = b.y + b.h / 2;
          dims = LxC(S.from_latent.out);
        }
      } else if (id === "latent") {
        const code = ex.runs[String(latent)].latent;
        const m = Math.max(...code.map(Math.abs)) || 1, half = compact ? 12 : 16;
        const lc = (y0 + y1) / 2;
        el("rect", { x: cx - half - 4, y: lc - (latent * pitch) / 2 - 4, width: 2 * half + 8, height: latent * pitch + 8, rx: 5, class: "hg-code-bg" }, g);
        el("line", { x1: cx, x2: cx, y1: lc - (latent * pitch) / 2, y2: lc + (latent * pitch) / 2, class: "hg-code-axis" }, g);
        code.forEach((v, i) => {
          const yy = lc + (i - (latent - 1) / 2) * pitch - pitch * 0.35;
          const w = (Math.abs(v) / m) * half;
          el("rect", { x: v < 0 ? cx - w : cx, y: yy, width: Math.max(w, 0.8), height: pitch * 0.7, class: "hg-code" }, g);
        });
        cy = lc;
        dims = `${latent}`;
      } else {
        const b = blockOf(id, y0);
        el("rect", { x: b.x, y: b.y, width: b.w, height: b.h, class: "hg-block" }, g);
        dims = LxC(S[id].out);
      }

      el("text", { x: labelL - 14, y: cy + 4, "text-anchor": "end", class: "hg-name" }, g).textContent = shortName(id, compact);
      el("text", { x: W - 6, y: cy + 4, "text-anchor": "end", class: "hg-dims" }, g).textContent = dims;
      rows[id] = { g, y0, y1, cy };

      g.addEventListener("mouseenter", () => { hovered = id; shown = null; show(id); });
      g.addEventListener("focus", () => { hovered = id; shown = null; show(id); });
      g.addEventListener("click", () => { hovered = id; shown = null; show(id); });
    });
    svg.addEventListener("mouseleave", () => { hovered = null; shown = null; show(lit || "input"); });

    parts.pulse = el("circle", { cx, cy: rows.enc1.cy, r: compact ? 4 : 5, class: "hg-pulse" }, svg);
    parts.cx = cx;

    shown = null;
    show(hovered || lit || "input");
    if (anim.playing) frame(anim.t);
    else still();
  }

  function shortName(id, compact) {
    if (id === "input") return "Entrada";
    if (id === "dec4") return "Salida";
    if (id === "latent") return "Cuello";
    if (id === "to_latent" || id === "from_latent") return compact ? "Densa" : "Capa densa";
    if (id.startsWith("enc")) return `Nivel ${id.slice(3)}`;
    return `Subida ${id.slice(3)}`;
  }

  // ---------- Animación ----------
  function setLit(id, t) {
    lit = id;
    const idx = ORDER.indexOf(id);
    for (const [rid, r] of Object.entries(rows)) {
      const i = ORDER.indexOf(rid);
      r.g.classList.toggle("is-lit", rid === id);
      r.g.classList.toggle("is-done", t !== null && i < idx);
    }
    if (!hovered) show(id);
  }

  function frame(t) {
    if (!parts.pulse) return;
    let id, py = null;
    const fade = t > PERIOD - T_FADE ? 1 - (t - (PERIOD - T_FADE)) / T_FADE : 1;
    parts.input.style.setProperty("stroke-dashoffset", String(1 - ease(t / T_INPUT)));
    parts.output.style.setProperty("stroke-dashoffset", String(1 - ease((t - T_OUT0) / T_OUTPUT)));
    for (const p of [parts.input, parts.output, parts.ghost]) p.style.setProperty("opacity", String(fade));
    if (t < T_INPUT) id = "input";
    else if (t < T_OUT0) {
      const s = Math.floor((t - T_INPUT) / T_STEP), u = (t - T_INPUT - s * T_STEP) / T_STEP;
      id = STEPS[s];
      const from = s === 0 ? rows.input.y1 : rows[STEPS[s - 1]].cy;
      py = from + (rows[id].cy - from) * ease(u / 0.45);
    } else id = "dec4";
    if (id !== lit) setLit(id, t);
    parts.pulse.classList.toggle("is-on", py !== null);
    if (py !== null) parts.pulse.setAttribute("cy", py.toFixed(1));
  }

  // Sin animación: los dos latidos completos y ninguna capa encendida
  function still() {
    if (!parts.pulse) return;
    for (const p of [parts.input, parts.output]) p.style.setProperty("stroke-dashoffset", "0");
    for (const p of [parts.input, parts.output, parts.ghost]) p.style.setProperty("opacity", "1");
    parts.pulse.classList.remove("is-on");
    for (const r of Object.values(rows)) r.g.classList.remove("is-lit", "is-done");
    lit = null;
  }

  const anim = animator(ui.host, frame, PERIOD);

  // ---------- Controles ----------
  const playLabel = () => {
    ui.playBtn.textContent = anim.playing ? "Pausar" : "Reproducir";
    ui.playBtn.setAttribute("aria-label", anim.playing ? "Pausar la animación" : "Reproducir la animación");
  };
  ui.playBtn.addEventListener("click", () => {
    if (anim.playing) anim.pause(); else anim.play();
    playLabel();
  });
  playLabel();

  const updateTotal = () => {
    const share = (denseIn() + denseOut()) / totalParams();
    ui.total.textContent = `${fmt(totalParams())} parámetros; las dos capas densas son el ${fmt(100 * share)}\u00a0%.`;
  };
  for (const lat of d.runs.map((r) => r.latent_dim)) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = String(lat);
    b.setAttribute("aria-pressed", String(lat === latent));
    b.setAttribute("aria-label", `Cuello de ${lat} números`);
    b.addEventListener("click", () => {
      latent = lat;
      for (const o of ui.latentGroup.children) o.setAttribute("aria-pressed", String(o === b));
      updateTotal();
      redraw();
    });
    ui.latentGroup.appendChild(b);
  }
  updateTotal();

  const [c1, l1] = S.enc1.out;
  const same = model.stages.filter((s) => s.kind === "down").map((s) => `${fmt(s.out[1])} × ${fmt(s.out[0])}`).join(" = ");
  ui.caption.textContent = `Los bloques de convolución están a escala: el ancho es el número de posiciones en el tiempo y el alto, el número de canales. Del nivel 1 al 4 hay siempre ${fmt(l1 * c1)} números (${same}): cada nivel cambia resolución por canales. La compresión de verdad está en el cuello, que no está a escala: sus barritas son los números que describen el latido de ejemplo, un N del registro ${ex.record} (validación).`;

  let lastW = 0;
  const redraw = () => draw(lastW);
  responsive(ui.host, (w) => { lastW = w; draw(w); });
}
