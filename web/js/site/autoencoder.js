// Figuras de autoencoder.html. El contenido sale de content/autoencoder.json
// (scripts/build_web_autoencoder.py), que solo usa registros de validación (DS1).
import { band, chart, el, fmt, line, loadJSON, range } from "./plot.js";
import { CLASS_NAMES, chipGroup, fmtErr, SYMBOL_NAMES } from "./autoencoder-common.js";
import { convFigure } from "./autoencoder-conv.js";
import { errorsFigure } from "./autoencoder-errors.js";
import { pipelineFigure } from "./autoencoder-pipeline.js";

const $ = (id) => document.getElementById(id);

function facts(d) {
  const r = d.run;
  const values = { latent: fmt(r.latent_dim), ntrain: fmt(r.n_train), params: fmt(r.parameters) };
  for (const node of document.querySelectorAll("[data-fact]")) node.textContent = values[node.dataset.fact];
  $("ae-latent-n").textContent = fmt(r.latent_dim);
  $("ae-ntrain").textContent = fmt(r.n_train);
  $("ae-params").textContent = fmt(r.parameters);
  $("conv-k").textContent = fmt(r.kernel_size);
  $("conv-stride").textContent = fmt(d.conv.stride);
}

// Qué significa cada ejemplo para la detección: acierto, falsa alarma o latido que se escapa
function verdict(kind, above) {
  if (kind === "N") return above ? ["is-alarm", "▲ Falsa alarma"] : ["is-ok", "Sin alarma · correcto"];
  return above ? ["is-alarm", "▲ Alarma · detectado"] : ["is-miss", "Se escapa · no detectado"];
}

// Lo que se ve en los ejemplos del run de cuello 8 (revisados a mano): si se regenera con otro
// run, hay que volver a mirarlos antes de publicar estas frases
const GALLERY_NOTES = {
  N: (n) => (n ? `${n === 1 ? "El último supera" : `${n} superan`} el umbral: ${n === 1 ? "es una falsa alarma" : "son falsas alarmas"}.` : ""),
  S: () => "En varios de los que se marcan, el error no viene del QRS, que es casi normal, sino del latido siguiente: llega tan pronto que entra en la ventana.",
  V: () => "En varios de los que se marcan, la copia dibuja un QRS angosto, como el de un latido normal, donde el original lo tiene ancho.",
};

function gallery(d) {
  const thr = d.run.threshold;
  const G = d.gallery;
  const kinds = ["N", "S", "V"];
  const all = kinds.flatMap((k) => G[k].flatMap((g) => [...g.x, ...g.recon]));
  const y0 = Math.floor(Math.min(...all)), y1 = Math.ceil(Math.max(...all));
  const n = G.N[0].x.length;
  const t = range(n, (i) => ((i * G.every - d.run.win_pre) * 1000) / d.run.fs);
  // Escala del medidor: la misma del histograma de la sección 4
  const E = d.errors;
  const lo = E.log_threshold + E.k_min * E.step, hi = E.log_threshold + (E.k_min + E.hist.N.length) * E.step;
  const host = $("gallery");

  const render = (kind) => {
    host.textContent = "";
    const nAbove = G[kind].filter((g) => g.error > thr).length;
    $("gallery-hint").textContent = `Seis latidos ${CLASS_NAMES[kind][1]} de validación, de pacientes que la red no vio al entrenar, `
      + `ordenados del que mejor copia al que peor (del percentil 2 al 98 del error de su tipo). ${GALLERY_NOTES[kind](nAbove)}`;
    for (const g of G[kind]) {
      const above = g.error > thr;
      const [vcls, vtext] = verdict(kind, above);
      const card = document.createElement("article");
      card.className = `ae-card ${vcls}`;
      card.innerHTML = `
        <header class="type-head">
          <span class="type-symbol">${g.symbol}</span>
          <span class="type-name">${SYMBOL_NAMES[g.symbol] ?? g.symbol}</span>
          <span class="type-aami">Registro ${g.record}</span>
        </header>
        <div class="ae-card-chart"></div>
        <div class="ae-meter"></div>
        <p class="ae-card-foot"><span>Error <strong>${fmtErr(g.error)}</strong></span><span class="ae-verdict">${vtext}</span></p>`;
      host.appendChild(card);
      const c = chart(card.querySelector(".ae-card-chart"), {
        width: 300, height: 130, x: [t[0], t[t.length - 1]], y: [y0, y1], margin: { top: 6, right: 6, bottom: 6, left: 6 },
        yTicks: [0], yFormat: () => "", label: `Latido ${g.symbol} del registro ${g.record} y su copia; error ${fmtErr(g.error)}`,
      });
      band(c, t, g.x, g.recon, `ae-gap${above ? " is-above" : ""}`);
      line(c, t, g.x, "s-trace");
      line(c, t, g.recon, "s-recon");
      meter(card.querySelector(".ae-meter"), g.error, thr, lo, hi);
    }
  };

  chipGroup($("gallery-filter"), kinds.map((k) => ({ key: k, label: `${CLASS_NAMES[k][0]} (${k})` })), render);
  render("N");

  const m = E.median;
  const times = (k) => fmt(m[k] / m.N, 0);
  $("gallery-summary").innerHTML = `Error mediano en validación: <strong>N ${fmtErr(m.N)}</strong> · `
    + `<strong>S ${fmtErr(m.S)}</strong> (${times("S")} veces el de los N) · <strong>V ${fmtErr(m.V)}</strong> (${times("V")} veces). `
    + `El umbral es ${fmtErr(thr)}.`;
}

// Dónde cae el error de un latido respecto del umbral, en la escala log de la sección 4
function meter(host, error, thr, lo, hi) {
  const W = 300, H = 32, x0 = 8, x1 = W - 8, y = 23;
  const sx = (v) => x0 + ((Math.log10(v) - lo) * (x1 - x0)) / (hi - lo);
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, "aria-hidden": "true" }, host);
  el("line", { x1: x0, x2: x1, y1: y, y2: y, class: "ae-meter-track" }, svg);
  el("line", { x1: sx(thr), x2: x1, y1: y, y2: y, class: "ae-meter-alarm" }, svg);
  el("line", { x1: sx(thr), x2: sx(thr), y1: y - 8, y2: y + 8, class: "ae-meter-thr" }, svg);
  const t = el("text", { x: sx(thr) + 5, y: 12, class: "ae-meter-label" }, svg);
  t.textContent = "umbral";
  el("circle", { cx: sx(error), cy: y, r: 5, class: `ae-meter-dot${error > thr ? " is-above" : ""}` }, svg);
}

async function main() {
  try {
    const d = await loadJSON("content/autoencoder.json");
    facts(d);
    pipelineFigure(d, { host: $("fig-pipeline"), chips: $("pipe-examples"), play: $("pipe-play"), steps: $("pipe-steps"),
      text: $("pipe-text"), caption: $("cap-pipeline") });
    gallery(d);
    convFigure(d, { host: $("fig-conv"), chips: $("conv-filters"), play: $("conv-play"), slider: $("conv-pos"), caption: $("cap-conv") });
    errorsFigure(d, { host: $("fig-errors"), slider: $("thr-pos"), reset: $("thr-reset"), readout: $("thr-readout"),
      confusion: $("thr-confusion"), note: $("thr-note-text"), caption: $("cap-errors") });
  } catch (e) {
    console.error(e);
    for (const id of ["fig-pipeline", "gallery", "fig-conv", "fig-errors"]) {
      const host = $(id);
      if (host) host.textContent = "No se pudieron cargar las figuras. Abra la página desde el servidor (python scripts/serve_web.py).";
    }
  }
}

main();
