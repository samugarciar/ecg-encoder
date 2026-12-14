// Figuras de evaluacion.html. El contenido sale de content/evaluacion.json
// (scripts/build_web_evaluacion.py), que solo usa train y val.
import { chart, el, fmt, line, loadJSON, range, text } from "./plot.js";

const $ = (id) => document.getElementById(id);
const pct = (v, d = 1) => `${fmt(100 * v, d)} %`;
const sum = (xs) => xs.reduce((a, b) => a + b, 0);
const ticks = (from, to, step) => range(Math.round((to - from) / step) + 1, (i) => +(from + i * step).toFixed(6));

let DATA;
const visible = new Set();  // modelos que se muestran en ROC y PR

function confusion(f) {
  const c = f.confusion;
  const host = $("confusion");
  const cell = (cls, n, title, sub) =>
    `<div class="cm-cell ${cls}" role="cell"><span class="cm-n">${fmt(n)}</span><span class="cm-title">${title}</span><span class="cm-sub">${sub}</span></div>`;
  host.innerHTML = `
    <div class="cm-corner" role="columnheader"></div>
    <div class="cm-head" role="columnheader">El modelo dice <strong>atípico</strong></div>
    <div class="cm-head" role="columnheader">El modelo dice <strong>normal</strong></div>
    <div class="cm-side" role="rowheader">Los cardiólogos: <strong>anómalo</strong></div>
    ${cell("cm-good", c.tp, "Encontrados", "verdaderos positivos")}
    ${cell("cm-bad", c.fn, "Se escapan", "falsos negativos")}
    <div class="cm-side" role="rowheader">Los cardiólogos: <strong>normal</strong></div>
    ${cell("cm-warn", c.fp, "Falsas alarmas", "falsos positivos")}
    ${cell("cm-good", c.tn, "Bien descartados", "verdaderos negativos")}`;
  const g = f.global;
  $("cap-confusion").textContent = `Modelo final (cuello de 8) en validación, con el umbral del proyecto. Sensibilidad ${fmt(c.tp)} / ${fmt(c.tp + c.fn)} = ${pct(g.sensitivity)}; especificidad ${fmt(c.tn)} / ${fmt(c.tn + c.fp)} = ${pct(g.specificity)}; precisión ${fmt(c.tp)} / ${fmt(c.tp + c.fp)} = ${pct(g.precision)}.`;
}

function thresholdExplorer(f) {
  const h = f.hist;
  const lx = h.edges.map((e) => Math.log10(e));
  const groups = [["N", "Normales", "g-n"], ["S", "Supraventriculares (S)", "g-s"], ["V", "Ventriculares (V)", "g-v"]];
  const frac = Object.fromEntries(groups.map(([k]) => [k, h[k].map((n) => n / sum(h[k]))]));
  const ymax = Math.ceil(Math.max(...groups.flatMap(([k]) => frac[k])) * 20) / 20;
  const x0 = Math.floor(lx[0]), x1 = Math.ceil(lx[lx.length - 1]);
  const c = chart($("fig-threshold"), {
    width: 1040, height: 300, x: [x0, x1], y: [0, ymax], yTicks: ticks(0, ymax, 0.05),
    xTicks: range(x1 - x0 + 1, (i) => x0 + i), xFormat: (v) => fmt(10 ** v, v < 0 ? -v : 0),
    yFormat: (v) => pct(v, 0), yLabel: "fracción de cada grupo", xLabel: "error de reconstrucción (escala log)",
    label: "Distribución del error de los latidos normales, supraventriculares y ventriculares, con el umbral",
  });
  // Área marcada (a la derecha del umbral)
  const shade = el("rect", { y: c.margin.top, height: c.sy(0) - c.margin.top, class: "thr-shade" }, c.plot);
  for (const [k, , cls] of groups) {
    // Histograma en escalones
    const xs = [], ys = [];
    frac[k].forEach((v, i) => { xs.push(lx[i], lx[i + 1]); ys.push(v, v); });
    line(c, xs, ys, `hist-line ${cls}`);
  }
  const rule = el("line", { y1: c.margin.top, y2: c.sy(0), class: "thr-rule" }, c.plot);
  const ruleLabel = el("text", { y: c.margin.top + 12, class: "thr-rule-label" }, c.svg);
  // Leyenda
  const ul = document.createElement("ul");
  ul.className = "legend legend-row figure-legend";
  ul.innerHTML = groups.map(([, name, cls]) => `<li><span class="key key-line ${cls}"></span>${name}</li>`).join("");
  $("fig-threshold").appendChild(ul);

  const nTot = sum(h.N), aTot = sum(h.S) + sum(h.V) + sum(h.otros);
  const input = $("thr-range");
  input.max = String(h.edges.length - 1);
  const update = (k) => {
    const x = c.sx(lx[k]);
    rule.setAttribute("x1", x); rule.setAttribute("x2", x);
    shade.setAttribute("x", x); shade.setAttribute("width", Math.max(0, c.width - c.margin.right - x));
    const isProject = k === h.threshold_index;
    ruleLabel.setAttribute("x", x + 6);
    ruleLabel.textContent = isProject ? "umbral del proyecto (P95)" : "umbral";
    const fa = sum(h.N.slice(k));
    const tp = sum(h.S.slice(k)) + sum(h.V.slice(k)) + sum(h.otros.slice(k));
    $("thr-value").textContent = fmt(h.edges[k], 4) + (isProject ? " (P95)" : "");
    $("thr-sens").textContent = `${pct(tp / aTot)} · ${fmt(tp)} de ${fmt(aTot)}`;
    $("thr-spec").textContent = pct(1 - fa / nTot);
    $("thr-prec").textContent = tp + fa ? pct(tp / (tp + fa)) : "—";
    $("thr-fa").textContent = `${fmt((100 * fa) / nTot, 1)} de cada 100 normales`;
    input.setAttribute("aria-valuetext", `umbral ${fmt(h.edges[k], 4)}, sensibilidad ${pct(tp / aTot)}, especificidad ${pct(1 - fa / nTot)}`);
  };
  input.value = String(h.threshold_index);
  input.addEventListener("input", () => update(Number(input.value)));
  $("thr-reset").addEventListener("click", () => { input.value = String(h.threshold_index); update(h.threshold_index); });
  update(h.threshold_index);
}

function typesBars(f) {
  const host = $("types-bars");
  for (const t of f.per_symbol) {
    const share = t.flagged / t.n;
    const row = document.createElement("div");
    row.className = `tb-row${t.normal ? " tb-normal" : ""}`;
    const what = t.normal ? "falsas alarmas" : "detectados";
    row.innerHTML = `
      <div class="tb-label"><span class="type-symbol">${t.symbol}</span><span>${t.name}</span><span class="tb-aami">AAMI ${t.aami}</span></div>
      <div class="tb-bar"><span></span></div>
      <div class="tb-value"><strong>${pct(share, 0)}</strong> ${what} · ${fmt(t.flagged)} de ${fmt(t.n)}</div>`;
    row.querySelector(".tb-bar span").style.setProperty("--w", `${100 * share}%`);
    host.appendChild(row);
  }
  const note = document.createElement("p");
  note.className = "caption";
  note.textContent = "Modelo final en validación. Con pocos latidos de un tipo (por ejemplo, 1 de 1), el porcentaje no dice mucho.";
  host.appendChild(note);
}

function modelChips() {
  const host = $("model-chips");
  for (const m of DATA.models) {
    visible.add(m.latent);
    const b = document.createElement("button");
    b.type = "button";
    b.className = `chip chip-model m${m.latent}`;
    b.innerHTML = `<span class="key key-line mline m${m.latent}"></span>Cuello ${m.latent}${m.latent === DATA.final ? " · final" : ""}`;
    b.setAttribute("aria-pressed", "true");
    b.addEventListener("click", () => {
      const on = !visible.has(m.latent);
      if (on) visible.add(m.latent); else if (visible.size > 1) visible.delete(m.latent); else return;
      b.setAttribute("aria-pressed", String(on));
      rocPr();
    });
    host.appendChild(b);
  }
}

function rocPr() {
  const models = DATA.models.filter((m) => visible.has(m.latent));
  const order = (m) => (m.latent === DATA.final ? 1 : 0);  // el final, encima
  const roc = chart($("fig-roc"), {
    width: 520, height: 420, x: [0, 1], y: [0, 1], xTicks: ticks(0, 1, 0.2), yTicks: ticks(0, 1, 0.2),
    xFormat: (v) => fmt(v, 1), yFormat: (v) => fmt(v, 1), xLabel: "falsas alarmas (1 − especificidad)", yLabel: "sensibilidad",
    label: "Curvas ROC de los modelos en validación",
  });
  line(roc, [0, 1], [0, 1], "ref-line");
  const pr = chart($("fig-pr"), {
    width: 520, height: 420, x: [0, 1], y: [0, 1], xTicks: ticks(0, 1, 0.2), yTicks: ticks(0, 1, 0.2),
    xFormat: (v) => fmt(v, 1), yFormat: (v) => fmt(v, 1), xLabel: "sensibilidad", yLabel: "precisión",
    label: "Curvas de precisión y sensibilidad de los modelos en validación",
  });
  for (const m of [...models].sort((a, b) => order(a) - order(b))) {
    const thick = m.latent === DATA.final ? " s-thick" : "";
    line(roc, m.roc.fpr, m.roc.tpr, `mline m${m.latent}${thick}`);
    line(pr, m.pr.recall, m.pr.precision, `mline m${m.latent}${thick}`);
    el("circle", { cx: roc.sx(1 - m.val.specificity), cy: roc.sy(m.val.sensitivity), r: 5, class: `mdot m${m.latent}` }, roc.plot);
    el("circle", { cx: pr.sx(m.val.sensitivity), cy: pr.sy(m.val.precision), r: 5, class: `mdot m${m.latent}` }, pr.plot);
  }
  // AUC en la esquina
  models.forEach((m, i) => {
    text(roc, roc.width - roc.margin.right - 8, roc.sy(0) - 12 - 18 * (models.length - 1 - i), `cuello ${m.latent} · AUC ${fmt(m.val.auc_roc, 3)}`, `mlabel m${m.latent}`, "end");
    text(pr, pr.margin.left + 8, pr.sy(0) - 12 - 18 * (models.length - 1 - i), `cuello ${m.latent} · AUC-PR ${fmt(m.val.auc_pr, 3)}`, `mlabel m${m.latent}`, "start");
  });
}

function compareTable() {
  const ms = DATA.models;
  const best = (vals, higher = true) => { const v = vals.filter((x) => x != null); return higher ? Math.max(...v) : Math.min(...v); };
  const rows = [
    ["AUC-ROC", (m) => m.val.auc_roc, (v) => fmt(v, 3), true],
    ["AUC-PR", (m) => m.val.auc_pr, (v) => fmt(v, 3), true],
    ["Sensibilidad", (m) => m.val.sensitivity, (v) => pct(v), true],
    ["Precisión", (m) => m.val.precision, (v) => pct(v), true],
    ["Sensibilidad V", (m) => m.per_aami.V, (v) => pct(v), true],
    ["Sensibilidad S", (m) => m.per_aami.S, (v) => pct(v), true],
    ["Separación en pacientes nuevos", (m) => m.gaps.separation_val, (v) => `${fmt(v, 1)}×`, true],
    ["Peor paciente (AUC)", (m) => Math.min(...Object.values(m.per_record).filter((x) => x != null)), (v) => fmt(v, 3), true],
    ["Parámetros", (m) => m.parameters, (v) => fmt(v), null],
    ["Mejor época / total", (m) => m.best_epoch, (v, m) => `${v} / ${m.epochs_run}`, null],
  ];
  const head = `<thead><tr><th scope="col">En validación</th>${ms.map((m) => `<th scope="col" class="${m.latent === DATA.final ? "is-final" : ""}">Cuello ${m.latent}${m.latent === DATA.final ? "<span class=\"final-tag\">final</span>" : ""}</th>`).join("")}</tr></thead>`;
  const body = rows.map(([name, get, show, higher]) => {
    const vals = ms.map(get);
    const top = higher == null ? null : best(vals, higher);
    return `<tr><th scope="row">${name}</th>${ms.map((m, i) => `<td class="${m.latent === DATA.final ? "is-final" : ""}${vals[i] === top ? " is-best" : ""}">${show(vals[i], m)}</td>`).join("")}</tr>`;
  }).join("");
  $("cmp-table").insertAdjacentHTML("beforeend", head + `<tbody>${body}</tbody>`);
}

function history() {
  const host = $("fig-history");
  const all = DATA.models.flatMap((m) => [...m.history.train, ...m.history.val]);
  const ly0 = Math.floor(Math.log10(Math.min(...all)) * 2) / 2, ly1 = Math.ceil(Math.log10(Math.max(...all)) * 2) / 2;
  for (const m of DATA.models) {
    const box = document.createElement("figure");
    box.className = "figure-frame sm";
    host.appendChild(box);
    const maxE = Math.max(...m.history.epoch);
    const c = chart(box, {
      width: 300, height: 210, x: [0, Math.max(30, maxE)], y: [ly0, ly1], margin: { top: 26, right: 10, bottom: 30, left: 46 },
      xTicks: ticks(0, Math.max(30, maxE) - (Math.max(30, maxE) % 20), 20), xFormat: (v) => fmt(v),
      yTicks: ticks(Math.ceil(ly0), Math.floor(ly1), 1),
      yFormat: (v) => fmt(10 ** v, Math.max(0, -v)), label: `Curva de aprendizaje del cuello ${m.latent}`,
    });
    line(c, m.history.epoch, m.history.train.map(Math.log10), `mline m${m.latent} dashed`);
    line(c, m.history.epoch, m.history.val.map(Math.log10), `mline m${m.latent} s-thick`);
    const be = m.best_epoch, bv = m.history.val[be - 1];
    el("circle", { cx: c.sx(be), cy: c.sy(Math.log10(bv)), r: 4.5, class: `mdot m${m.latent}` }, c.plot);
    text(c, c.margin.left, 14, `Cuello ${m.latent}${m.latent === DATA.final ? " (final)" : ""}`, "sm-title", "start");
    text(c, c.width - c.margin.right, 14, `mejor época ${be} de ${m.epochs_run}`, "axis-label", "end");
  }
}

function byEpoch() {
  const series = DATA.models.map((m) => ({ m, rows: m.by_epoch.filter((r) => r.split === "val").sort((a, b) => a.epoch - b.epoch) }));
  const maxE = Math.max(...series.flatMap((s) => s.rows.map((r) => r.epoch)));
  const draw = (hostId, key, yr, step, yFormat, label) => {
    const c = chart($(hostId), {
      width: 520, height: 320, x: [0, maxE + 4], y: yr, xTicks: ticks(0, maxE - (maxE % 10), 10), xFormat: (v) => fmt(v),
      yTicks: ticks(yr[0], yr[1], step),
      yFormat, xLabel: "época", label,
    });
    for (const { m, rows } of series) {
      line(c, rows.map((r) => r.epoch), rows.map((r) => r[key]), `mline m${m.latent}${m.latent === DATA.final ? " s-thick" : ""}`);
      for (const r of rows) el("circle", { cx: c.sx(r.epoch), cy: c.sy(r[key]), r: r.is_best ? 6.5 : 3.2, class: `mdot m${m.latent}${r.is_best ? " is-best" : ""}` }, c.plot);
    }
    const ul = document.createElement("ul");
    ul.className = "legend legend-row figure-legend";
    ul.innerHTML = DATA.models.map((m) => `<li><span class="key key-line mline m${m.latent}"></span>Cuello ${m.latent}</li>`).join("");
    $(hostId).appendChild(ul);
  };
  const sens = series.flatMap((s) => s.rows.map((r) => r.sensitivity));
  const auc = series.flatMap((s) => s.rows.map((r) => r.auc_roc));
  draw("fig-epoch-sens", "sensitivity", [Math.floor(Math.min(...sens) * 20) / 20, Math.ceil(Math.max(...sens) * 20) / 20], 0.05, (v) => pct(v, 0), "Sensibilidad en validación por época");
  draw("fig-epoch-auc", "auc_roc", [Math.floor(Math.min(...auc) * 50) / 50, Math.ceil(Math.max(...auc) * 50) / 50], 0.02, (v) => fmt(v, 2), "AUC-ROC en validación por época");

  // El texto de la nota sale de los mismos números
  const get = (L) => series.find((s) => s.m.latent === L);
  const parts = [];
  const s32 = get(32), s16 = get(16), s8 = get(DATA.final);
  if (s32) {
    const first = s32.rows[0], best = s32.rows.find((r) => r.is_best);
    parts.push(`Con el cuello de 32, la sensibilidad baja de ${pct(first.sensitivity, 0)} en la época ${first.epoch} a ${pct(best.sensitivity, 0)} en la época que elige la detención temprana (${best.epoch}), aunque el error de los normales sigue bajando: el modelo aprende a reconstruir también lo anómalo.`);
  }
  if (s16) {
    const top = s16.rows.reduce((a, b) => (b.auc_roc > a.auc_roc ? b : a)), best = s16.rows.find((r) => r.is_best);
    parts.push(`Con el de 16, la AUC llega a ${fmt(top.auc_roc, 3)} en la época ${top.epoch} y baja a ${fmt(best.auc_roc, 3)} en la ${best.epoch}.`);
  }
  if (s8) {
    const lo = Math.min(...s8.rows.map((r) => r.sensitivity)), hi = Math.max(...s8.rows.map((r) => r.sensitivity));
    parts.push(`El de 8 se mantiene estable (sensibilidad entre ${pct(lo, 0)} y ${pct(hi, 0)}): con tan poco espacio en el cuello no alcanza a aprender lo anómalo.`);
  }
  $("note-epochs-text").textContent = parts.join(" ");
}

function separation() {
  const ms = DATA.models;
  const ymax = Math.ceil(Math.max(...ms.flatMap((m) => [m.gaps.separation_train, m.gaps.separation_val])) / 5) * 5;
  const c = chart($("fig-separation"), {
    width: 520, height: 320, x: [0, ms.length], y: [0, ymax], yTicks: ticks(0, ymax, 5), yFormat: (v) => `${v}×`,
    margin: { top: 26, right: 14, bottom: 46, left: 46 }, label: "Separación entre anómalos y normales, en entrenamiento y en validación",
  });
  const bw = 0.32;
  ms.forEach((m, i) => {
    const pairs = [[m.gaps.separation_train, "bar-train", -bw], [m.gaps.separation_val, "bar-val", 0]];  // claro: train; pleno: val
    for (const [v, cls, dx] of pairs) {
      const x = c.sx(i + 0.5 + dx), w = c.sx(bw) - c.sx(0);
      el("rect", { x, y: c.sy(v), width: w, height: c.sy(0) - c.sy(v), class: `${cls} m${m.latent}` }, c.plot);
      text(c, x + w / 2, c.sy(v) - 5, `${fmt(v, 1)}`, "bar-label");
    }
    text(c, c.sx(i + 0.5), c.sy(0) + 18, `Cuello ${m.latent}`, "axis-label");
    text(c, c.sx(i + 0.5), c.sy(0) + 34, `normales ×${fmt(m.gaps.normal_ratio, 1)}`, "bar-note");
  });
  const ul = document.createElement("ul");
  ul.className = "legend legend-row figure-legend";
  ul.innerHTML = `<li><span class="key key-box bar-train m${DATA.final}"></span>Pacientes de entrenamiento (barra clara)</li><li><span class="key key-box bar-val m${DATA.final}"></span>Pacientes nuevos, de validación (barra plena)</li><li class="legend-note">«normales ×» = cuántas veces más error tienen los normales de pacientes nuevos que los de entrenamiento</li>`;
  $("fig-separation").appendChild(ul);
}

function patients() {
  const ms = DATA.models;
  const records = Object.keys(ms[0].per_record);
  const vals = ms.flatMap((m) => Object.values(m.per_record).filter((v) => v != null));
  const y0 = Math.floor((Math.min(...vals) - 0.02) * 20) / 20;
  const c = chart($("fig-patients"), {
    width: 520, height: 320, x: [0, records.length], y: [y0, 1], yTicks: ticks(y0, 1, 0.05), yFormat: (v) => fmt(v, 2),
    margin: { top: 26, right: 14, bottom: 46, left: 46 }, label: "AUC-ROC por paciente de validación",
  });
  const bw = 0.8 / ms.length;
  records.forEach((rec, i) => {
    ms.forEach((m, j) => {
      const v = m.per_record[rec];
      if (v == null) return;
      const x = c.sx(i + 0.1 + j * bw), w = c.sx(bw) - c.sx(0) - 2;
      el("rect", { x, y: c.sy(v), width: w, height: c.sy(y0) - c.sy(v), class: `mbar m${m.latent}` }, c.plot);
    });
    text(c, c.sx(i + 0.5), c.sy(y0) + 18, `Registro ${rec}`, "axis-label");
  });
  const ul = document.createElement("ul");
  ul.className = "legend legend-row figure-legend";
  ul.innerHTML = ms.map((m) => `<li><span class="key key-box mbar m${m.latent}"></span>Cuello ${m.latent}</li>`).join("");
  $("fig-patients").appendChild(ul);
}

async function main() {
  try {
    DATA = await loadJSON("content/evaluacion.json");
    const f = DATA.final_detail;
    confusion(f);
    thresholdExplorer(f);
    typesBars(f);
    modelChips();
    rocPr();
    compareTable();
    history();
    byEpoch();
    separation();
    patients();
  } catch (e) {
    console.error(e);
    for (const id of ["confusion", "fig-threshold", "fig-roc"]) {
      const host = $(id);
      if (host) host.textContent = "No se pudieron cargar las figuras. Abra la página desde el servidor (python scripts/serve_web.py).";
    }
  }
}

main();
