// Ficha del modelo en herramienta.html: arquitectura y entrenamiento, leídos de model/model.json
// (scripts/export_web_model.py), para que la ficha siempre describa el modelo que se usa.
import { el, fmt } from "./plot.js";

const $ = (id) => document.getElementById(id);

/** Formas (canales × muestras) de cada capa: encoder, cuello denso y decoder espejo (D-022). */
function shapes(arch, inputLength) {
  const enc = [{ c: 1, n: inputLength }];
  for (const c of arch.channels) enc.push({ c, n: enc[enc.length - 1].n / 2 });
  return [...enc, { latent: arch.latent_dim }, ...enc.slice().reverse()];
}

function hourglass(host, arch, inputLength) {
  const layers = shapes(arch, inputLength);
  const W = 640, H = 190, mid = 82, x0 = 30, step = (W - 2 * x0) / (layers.length - 1);
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": `Reloj de arena del autoencoder: ${layers.map((l) => (l.latent ? `cuello de ${l.latent}` : `${l.c}×${l.n}`)).join(", ")}` }, host);
  const half = layers.length >> 1;
  const maxC = Math.max(...arch.channels);
  layers.forEach((l, i) => {
    const x = x0 + i * step;
    if (l.latent) {
      // El cuello: un punto por valor
      const gap = 9, top = mid - ((l.latent - 1) * gap) / 2;
      for (let k = 0; k < l.latent; k++) el("circle", { cx: x, cy: top + k * gap, r: 3.4, class: "mc-latent" }, svg);
      const t = el("text", { x, y: H - 30, class: "mc-label mc-label-strong" }, svg);
      t.textContent = `${l.latent}`;
      return;
    }
    const h = Math.max(4, (l.n / inputLength) * 130);
    const w = 6 + 16 * Math.sqrt(l.c / maxC);
    const cls = i < half ? "mc-enc" : "mc-dec";
    el("rect", { x: x - w / 2, y: mid - h / 2, width: w, height: h, rx: 2, class: cls }, svg);
    const t = el("text", { x, y: H - 30, class: "mc-label" }, svg);
    t.textContent = `${l.c}×${l.n}`;
  });
  const enc = el("text", { x: x0 + step * ((half - 1) / 2), y: H - 8, class: "mc-part" }, svg);
  enc.textContent = "Encoder: comprime";
  const dec = el("text", { x: x0 + step * (half + 1 + (half - 1) / 2), y: H - 8, class: "mc-part" }, svg);
  dec.textContent = "Decoder: reconstruye";
}

async function main() {
  const host = $("mc-figure");
  if (!host) return;
  try {
    const res = await fetch("model/model.json");
    if (!res.ok) throw new Error(`model.json: ${res.status}`);
    const card = await res.json();
    const arch = card.architecture;
    if (!arch) {
      $("model-card").hidden = true;  // un modelo exportado antes de la ficha
      return;
    }
    hourglass(host, arch, card.input_length);
    const g = card.validation.global;
    const set = (key, value) => { const node = document.querySelector(`[data-mc="${key}"]`); if (node) node.textContent = value; };
    set("latent", `${arch.latent_dim} valores`);
    set("parameters", fmt(arch.parameters));
    set("layers", `${arch.channels.length} niveles convolucionales (${arch.channels.join(", ")} canales), filtros de ${arch.kernel_size}`);
    if (card.training?.n_train) set("training", `${fmt(card.training.n_train)} latidos normales sin ruido de 18 pacientes`);
    if (card.training?.best_epoch) set("epochs", `${card.training.best_epoch} de ${card.training.epochs_run} (detención temprana)`);
    set("threshold", `${fmt(card.threshold.value, 4)} (percentil ${fmt(card.threshold.percentile)} de los normales de validación)`);
    set("validation", `AUC-ROC ${fmt(g.auc_roc, 3)} · sensibilidad ${fmt(g.sensitivity, 2)} · especificidad ${fmt(g.specificity, 2)}`);
    set("run", card.run_id);
  } catch (err) {
    console.error(err);
    $("model-card").hidden = true;
  }
}

main();
