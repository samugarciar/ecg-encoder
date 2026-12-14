// Sección 4 de arquitectura.html: los runs que solo cambian el tamaño del cuello (32, 16, 8 y 4).
// Parámetros, épocas y tiempo salen de meta.json; las curvas, de history.json; las métricas, de
// results/<run_id>__val.json; los diagnósticos, de ecg.evaluate.diagnostics y checkpoint_curve.json.
// Todo pasa por content/arquitectura.json. Los textos se arman con esas cifras.
import { bandFrom, chart, el, fmt, line, pathFrom, range } from "./plot.js";
import { $, duration, fmtSig, pct, responsive, toMs } from "./arquitectura-util.js";

const SERIES = ["c1", "c2", "c3", "c4"];
const MONTHS = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"];
const COUNT = ["cero", "un", "dos", "tres", "cuatro", "cinco", "seis"];
const dayOf = (runId) => `${Number(runId.slice(6, 8))} de ${MONTHS[Number(runId.slice(4, 6)) - 1]}`;
const narrow = () => window.matchMedia("(max-width: 760px)").matches;
const did = (id) => id.replace("-", "‑");
const list = (xs) => (xs.length > 1 ? `${xs.slice(0, -1).join(", ")} y ${xs.at(-1)}` : `${xs[0] ?? ""}`);
const byLatent = (runs) => [...runs].sort((a, b) => b.latent_dim - a.latent_dim);

export function compare(d) {
  const runs = d.runs, tr = d.training, chosen = d.decision.chosen;
  const cls = (r) => SERIES[runs.indexOf(r)];
  const base = runs.find((r) => r.latent_dim === 32) || byLatent(runs)[0];
  // El modelo en el que se apoya el relato: el elegido (D-024) o, si aún no hay, el de mejor AUC de val
  const focus = runs.find((r) => r.latent_dim === chosen) || runs.reduce((a, b) => (b.val.auc_roc > a.val.auc_roc ? b : a));
  const larger = byLatent(runs).filter((r) => r.latent_dim > focus.latent_dim);
  const smaller = byLatent(runs).filter((r) => r.latent_dim < focus.latent_dim);
  const sorted = byLatent(runs);

  // ---------- Qué cambia ----------
  $("cmp-intro").innerHTML = `
    <p>El ${dayOf(runs[0].run_id)} entrenamos ${COUNT[runs.length] || runs.length} modelos en igualdad de condiciones: el
    mismo equipo (la GPU de Apple), la misma semilla (${tr.seed}), los mismos ${fmt(tr.n_train)} latidos y el mismo
    protocolo. Solo cambia el tamaño del cuello, es decir, cuántos números quedan para describir cada latido.</p>
    <p>Achicar el cuello también quita parámetros, porque se achican las dos capas densas que lo rodean: de
    ${fmt(sorted[0].parameters)} con ${sorted[0].latent_dim} a ${fmt(sorted.at(-1).parameters)} con ${sorted.at(-1).latent_dim}.
    Las convoluciones son las mismas en todos.</p>`;

  $("cfg-diff").innerHTML = `
    <p class="cfg-title">Lo único que cambia en <code>configs/train/</code></p>
    <pre class="cfg"><code>model:
  latent_dim: ${runs.map((r) => `<span class="cfg-v run-${cls(r)}">${r.latent_dim}</span>`).join(" · ")}</code></pre>
    <p class="cfg-same">Igual en todos: semilla ${tr.seed}, lotes de ${tr.batch_size}, ${tr.optimizer} con tasa
    ${fmt(tr.learning_rate, 3)}, paciencia ${tr.patience}, z-score por latido y sin latidos ruidosos.</p>`;

  const decision = $("decision");
  decision.classList.toggle("is-decided", chosen !== null);
  decision.innerHTML = `
    <span class="decision-id">${did(d.decision.id)}</span>
    <div class="decision-body">
      <p><strong>Tamaño final del cuello</strong> <span class="decision-status">${chosen === null ? "En decisión" : `Elegido: ${chosen}`}</span></p>
      <p>${chosen === null
        ? "La decide el equipo. Esta página no declara un ganador: los números de abajo son de validación, y el conjunto de prueba se mira una sola vez, con el modelo ya elegido."
        : `El modelo final usa el cuello de ${chosen}. Los números de abajo son de validación; las cifras definitivas salen de la prueba final, que se hace una sola vez con ese modelo.`}</p>
    </div>`;

  // ---------- Tarjetas de cada run ----------
  const cards = $("run-cards");
  for (const r of runs) {
    const card = document.createElement("article");
    card.className = `run-card run-${cls(r)}${chosen === r.latent_dim ? " is-chosen" : ""}`;
    card.innerHTML = `
      <header><span class="run-swatch" aria-hidden="true"></span><h3>Cuello de ${r.latent_dim}</h3>
      ${r === base ? '<span class="run-tag">la base (D‑022)</span>' : ""}
      ${r.latent_dim === chosen ? `<span class="run-tag run-tag-chosen">el elegido (${did(d.decision.id)})</span>` : ""}</header>
      <dl>
        <div><dt>Parámetros</dt><dd>${fmt(r.parameters)}</dd></div>
        <div><dt>Épocas</dt><dd>${r.epochs_run} <span>(la mejor, ${r.best_epoch})</span></dd></div>
        <div><dt>Tiempo</dt><dd>${duration(r.seconds)}</dd></div>
        <div><dt>Error de val, mejor época</dt><dd>${fmtSig(r.best_val_loss, 3)}</dd></div>
        <div><dt>Umbral (P${tr.threshold_percentile} de N de val)</dt><dd>${fmtSig(r.val.threshold, 3)}</dd></div>
      </dl>`;
    cards.appendChild(card);
  }

  curves(d, cls);
  metrics(d, cls);
  storyShrink(d, base, focus);
  examples(d, cls);
  storyEpochs(d, cls, larger, focus, smaller);
  storyLimit(d, focus, smaller);
  byRecord(d, cls, base, focus, smaller);

  $("story-end").innerHTML = chosen === null
    ? `<p>Entre los ${COUNT[runs.length] || runs.length} probados, el que mejor detecta en validación es el de
       ${focus.latent_dim}. La decisión (${did(d.decision.id)}) está pendiente.</p>`
    : `<p><strong>Entre los ${COUNT[runs.length] || runs.length} probados, el punto justo es ${focus.latent_dim}:</strong>
       números suficientes para dibujar bien un latido normal de un paciente nuevo, y no tantos como para aprender a
       dibujar también lo raro. Por eso el modelo final usa el cuello de ${focus.latent_dim} (${did(d.decision.id)}).</p>`;

  const recs = tr.val_record_ids;
  const top = topRecord(base, focus);
  $("cmp-caveat").innerHTML = `<strong>${chosen === null ? "Por qué todavía no hay ganador." : "Lo que estos números todavía no dicen."}</strong>
    <span>Validación son solo ${recs.length} pacientes (${list(recs)}), con ${fmt(base.val.n_anomalous)} latidos
    anómalos, y de los ${fmt(top.total)} V que el cuello de ${focus.latent_dim} marca de más que el de ${base.latent_dim},
    ${fmt(top.gain)} son de un solo paciente (${top.record}). En la GPU de Apple el entrenamiento no se repite bit a bit.
    Y los ${tr.test_records} pacientes de prueba todavía no se miran: se usan una sola vez, al final, con el modelo ya
    elegido (D‑012). ${chosen === null ? `Por eso ${did(d.decision.id)} sigue en decisión.` : "Por eso las cifras del informe saldrán de esa prueba, no de esta página."}</span>`;
}

// ---------- Curvas de aprendizaje ----------
function curves(d, cls) {
  const host = $("fig-curves"), runs = d.runs, tr = d.training;
  const all = runs.flatMap((r) => [...r.history.train, ...r.history.val]);
  const y0 = Math.log10(Math.min(...all) * 0.85), y1 = Math.log10(Math.max(...all) * 1.15);
  const ticks = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1].filter((v) => Math.log10(v) >= y0 && Math.log10(v) <= y1).map(Math.log10);
  const maxEp = Math.max(...runs.map((r) => r.epochs_run));
  const xTicks = range(Math.floor(maxEp / 20) + 1, (i) => i * 20);

  function draw(W) {
    host.textContent = "";
    const w = narrow() ? W : Math.floor((W - 12) / 2);
    for (const [key, title] of [["train", `Entrenamiento: ${fmt(tr.n_train)} N limpios`], ["val", `Validación: ${fmt(tr.n_val_clean)} N limpios`]]) {
      const box = document.createElement("div");
      host.appendChild(box);
      const c = chart(box, {
        width: w, height: 250, x: [0, maxEp + 1], y: [y0, y1], xTicks, yTicks: ticks,
        xFormat: (v) => fmt(v), yFormat: (v) => fmtSig(10 ** v, 1), xLabel: "época", yLabel: "MSE",
        label: `Error de ${key === "train" ? "entrenamiento" : "validación"} por época para cada cuello`,
      });
      for (const r of runs) {
        const ys = r.history[key].map(Math.log10);
        line(c, range(ys.length, (i) => i + 1), ys, `s-${cls(r)} s-thick`);
        if (key === "val") {
          el("circle", { cx: c.sx(r.best_epoch), cy: c.sy(ys[r.best_epoch - 1]), r: 4.5, class: `best-dot run-${cls(r)}` }, c.plot);
        }
      }
      el("text", { x: c.width - c.margin.right, y: 12, "text-anchor": "end", class: "axis-label" }, c.svg).textContent = title;
    }
    host.appendChild(legend(runs, cls, "Mejor época (la que se guarda)"));
  }

  const stops = byLatent(runs);
  $("cap-curves").textContent = `Error de reconstrucción por época (MSE, escala logarítmica). El de validación decide cuándo parar: el punto marca la mejor época de cada modelo, y cada curva sigue ${tr.patience} épocas más sin mejorar antes de detenerse. Con un cuello más chico el error queda más alto, incluso en los latidos normales, y el entrenamiento para antes: con ${list(stops.map((r) => r.latent_dim))}, en las épocas ${list(stops.map((r) => r.epochs_run))}.`;
  responsive(host, draw);
}

function legend(runs, cls, bestLabel) {
  const ul = document.createElement("ul");
  ul.className = "legend legend-row figure-legend";
  for (const r of runs) {
    const li = document.createElement("li");
    li.innerHTML = `<span class="key key-line s-${cls(r)}"></span>Cuello de ${r.latent_dim}`;
    ul.appendChild(li);
  }
  const li = document.createElement("li");
  li.innerHTML = `<span class="key best-key" aria-hidden="true"></span>${bestLabel}`;
  ul.appendChild(li);
  return ul;
}

// ---------- Métricas de val ----------
function metrics(d, cls) {
  const rows = [
    ["auc_roc", "AUC-ROC", "Qué tan bien ordena los latidos por su error, sin fijar umbral. 1 es perfecto; 0,5, al azar.", false],
    ["auc_pr", "AUC-PR", "Lo mismo, pero mirando sobre todo a los anómalos, que son pocos.", false],
    ["sensitivity", "Sensibilidad", "De cada 100 latidos anómalos, cuántos marca.", true],
    ["sens_S", "Sensibilidad S", "Solo los supraventriculares: nacen por encima de los ventrículos.", true],
    ["sens_V", "Sensibilidad V", "Solo los ventriculares.", true],
  ];
  const host = $("metrics");
  for (const [key, name, desc, isPct] of rows) {
    const row = document.createElement("div");
    row.className = "cmp-metric";
    row.innerHTML = `<div class="cmp-metric-head"><strong>${name}</strong><span>${desc}</span></div><div class="cmp-metric-bars"></div>`;
    const bars = row.querySelector(".cmp-metric-bars");
    for (const r of d.runs) {
      const v = r.val[key];
      const b = document.createElement("div");
      b.className = `mbar run-${cls(r)}${d.decision.chosen === r.latent_dim ? " is-chosen" : ""}`;
      b.innerHTML = `<span class="mbar-name">${r.latent_dim}</span><span class="mbar-track"><span class="mbar-fill"></span></span><span class="mbar-val">${isPct ? pct(v) : fmt(v, 3)}</span>`;
      b.setAttribute("aria-label", `Cuello de ${r.latent_dim}: ${name} ${isPct ? pct(v) : fmt(v, 3)}`);
      b.querySelector(".mbar-fill").style.setProperty("--w", `${(100 * v).toFixed(1)}%`);
      bars.appendChild(b);
    }
    host.appendChild(row);
  }
  const r0 = d.runs[0], tr = d.training;
  $("metrics-hint").textContent = `En los ${tr.val_records} pacientes de validación: ${fmt(r0.val.n_normal)} latidos normales y ${fmt(r0.val.n_anomalous)} anómalos. La especificidad es ${fmt(r0.val.specificity, 2)} en todos por construcción: el umbral deja pasar el ${tr.threshold_percentile} % de los normales de val.${earlier(d)}`;
}

// Runs anteriores del equipo con la misma configuración: ¿ordenan los cuellos igual que estos?
function earlier(d) {
  const same = d.earlier_runs.filter((e) => e.same_config);
  if (!same.length) return "";
  const now = (lat) => d.runs.find((r) => r.latent_dim === lat)?.val.auc_roc;
  const order = (f) => same.map((e) => e.latent_dim).sort((a, b) => f(b) - f(a)).join();
  const before = (lat) => same.find((e) => e.latent_dim === lat).auc_roc;
  const who = same.length === 1 ? "Un run anterior del equipo" : `Otros ${COUNT[same.length] || same.length} runs del equipo`;
  const values = list(same.map((e) => `${fmt(e.auc_roc, 3)} con cuello de ${e.latent_dim}`));
  const comparable = same.length > 1 && same.every((e) => now(e.latent_dim) !== undefined);
  const verdict = comparable ? (order(before) === order(now) ? ": el orden entre esos cuellos se repite." : ": el orden entre esos cuellos cambia.") : ".";
  return ` ${who}, con la misma configuración (${dayOf(same[0].run_id)}), ${same.length === 1 ? "dio" : "dieron"} una AUC-ROC de val de ${values}${verdict}`;
}

// ---------- 1. De 32 a 8, achicar ayuda ----------
function storyShrink(d, base, focus) {
  const top = topRecord(base, focus);
  $("story-shrink").innerHTML = `
    <p>Con ${base.latent_dim} números el modelo describe un latido con mucho detalle; tanto, que también dibuja bastante
    bien formas que nunca vio. Con ${focus.latent_dim} tiene que quedarse con lo esencial del latido normal: no le queda
    espacio para aprender a reconstruir lo anómalo. Reconstruye peor todo, también los normales (por eso su umbral sube
    de ${fmtSig(base.val.threshold)} a ${fmtSig(focus.val.threshold)}), pero lo raro lo reconstruye mucho peor, y la
    diferencia se nota más: la sensibilidad de val pasa de ${pct(base.val.sensitivity)} a ${pct(focus.val.sensitivity)}.</p>
    <p>Elige un latido para ver qué hace cada modelo con él. La zona sombreada es la diferencia entre el latido y su
    reconstrucción: se pinta de rojo cuando el error supera el umbral de ese modelo. Buena parte de la ganancia en los V
    viene de un paciente, el ${top.record} (más abajo, paciente por paciente).</p>`;
}

// ---------- Latidos de ejemplo ----------
function examples(d, cls) {
  const host = $("fig-examples"), chips = $("ex-chips"), model = d.model;
  const L = model.input_length, t = range(L, (i) => toMs(i, model));
  let current = 0, lastW = 0;
  const name = (e) => `${e.symbol === "N" ? "Normal" : e.symbol === "V" ? "Ventricular" : e.symbol} · registro ${e.record}`;

  function draw(W) {
    lastW = W;
    host.textContent = "";
    const e = d.examples[current];
    const cols = Math.min(d.runs.length, W >= 900 ? 4 : W >= 520 ? 2 : 1), gap = 12;
    host.dataset.cols = String(cols);
    const w = Math.floor((W - (cols - 1) * gap) / cols);
    const vals = [...e.z, ...d.runs.flatMap((r) => e.runs[String(r.latent_dim)].recon)];
    const lo = Math.floor(Math.min(...vals)), hi = Math.ceil(Math.max(...vals));
    for (const r of d.runs) {
      const res = e.runs[String(r.latent_dim)], thr = r.val.threshold, hit = res.error > thr;
      const cell = document.createElement("div");
      cell.className = `ex-cell run-${cls(r)}`;
      const box = document.createElement("div");
      cell.appendChild(box);
      const c = chart(box, {
        width: w, height: 180, margin: { top: 26, right: 10, bottom: 28, left: 30 }, x: [t[0], t[L - 1]], y: [lo, hi],
        yTicks: [0], yFormat: () => "0", xTicks: [-200, 0, 200, 400], xFormat: (v) => `${fmt(v)}`,
        label: `Latido ${name(e)} y su reconstrucción con cuello de ${r.latent_dim}`,
      });
      const lower = e.z.map((v, i) => Math.min(v, res.recon[i])), upper = e.z.map((v, i) => Math.max(v, res.recon[i]));
      el("path", { d: bandFrom(t, lower, upper, c.sx, c.sy), class: hit ? "ex-gap ex-gap-hit" : "ex-gap" }, c.plot);
      line(c, t, e.z, "s-trace");
      el("path", { d: pathFrom(t, res.recon, c.sx, c.sy), class: "s-recon ex-recon" }, c.plot);
      el("text", { x: c.margin.left, y: 14, class: "ex-title" }, c.svg).textContent = `Cuello de ${r.latent_dim}`;
      const foot = document.createElement("p");
      foot.className = "ex-foot";
      foot.innerHTML = `<span>error ${fmtSig(res.error)} · umbral ${fmtSig(thr)} (${fmt(res.error / thr, 1)} veces)</span>
        <strong class="${hit ? "tag-anomalous" : "ex-pass"}">${hit ? "Lo marca como atípico" : "Pasa como normal"}</strong>`;
      cell.appendChild(foot);
      host.appendChild(cell);
    }
    const key = document.createElement("ul");
    key.className = "legend figure-legend ex-legend";
    key.innerHTML = `<li><span class="key key-line s-trace-key"></span>Latido normalizado (z)</li>
      <li><span class="key key-line s-recon"></span>Reconstrucción</li>
      <li><span class="key ex-key"></span>Diferencia</li><li><span class="key ex-key ex-key-hit"></span>Diferencia, sobre el umbral</li>`;
    host.appendChild(key);
  }

  d.examples.forEach((e, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip";
    b.textContent = name(e);
    b.setAttribute("aria-pressed", String(i === current));
    b.addEventListener("click", () => {
      current = i;
      for (const o of chips.children) o.setAttribute("aria-pressed", String(o === b));
      draw(lastW);
    });
    chips.appendChild(b);
  });

  const n = d.examples[0], vs = d.examples.filter((e) => e.symbol === "V");
  $("cap-examples").textContent = `Latidos limpios de validación, cada uno el más parecido a la forma mediana de su grupo: los ${fmt(n.group_size)} N de val y los V de los ${COUNT[vs.length] || vs.length} registros de val con más V (${list(vs.map((e) => `${fmt(e.group_size)} limpios en el ${e.record}`))}). No se eligieron por su error. El eje horizontal va en ms desde el pico R.`;
  responsive(host, draw);
}

// ---------- 2. Con cuellos grandes, entrenar más empeora la detección ----------
function storyEpochs(d, cls, larger, focus, smaller) {
  const tr = d.training;
  const peak = (r) => r.diagnostics.checkpoints.reduce((a, b) => (b.sensitivity > a.sensitivity ? b : a));
  const best = (r) => r.diagnostics.checkpoints.find((c) => c.is_best);
  const span = (r) => {
    const s = r.diagnostics.checkpoints.map((c) => c.sensitivity);
    return [Math.min(...s), Math.max(...s)];
  };
  const drops = larger.map((r, i) => `${i ? "con" : "Con"} ${r.latent_dim}, ${i ? "" : "la sensibilidad de val "}llegaba a
    ${fmt(peak(r).sensitivity, 2)} en la época ${peak(r).epoch} y quedó en ${fmt(best(r).sensitivity, 2)} en la que se
    guarda (la ${best(r).epoch})`);
  const [lo, hi] = span(focus);
  $("story-epochs").innerHTML = `
    <p>Los pesos se guardaron cada 10 épocas, solo para diagnosticar. Midiendo la detección de val en cada copia aparece
    otro efecto del tamaño: con un cuello grande, entrenar más <strong>empeora</strong> la detección.
    ${drops.join("; ")}. La red sigue aprendiendo detalles después de aprender la forma normal, y esos detalles le
    sirven también para dibujar lo anómalo.</p>
    <p>Con ${focus.latent_dim} no pasa: su sensibilidad se queda entre ${fmt(lo, 2)} y ${fmt(hi, 2)} en todas las copias.
    La detención temprana no ve este efecto porque mira solo el error de los normales; se mantuvo así porque elegir la
    época por la detección usaría las anomalías de val (D‑021).${smaller.length ? ` El de ${smaller.map((r) => r.latent_dim).join(" y ")} también es estable, pero más abajo.` : ""}</p>`;

  const host = $("fig-ckpt");
  const all = d.runs.flatMap((r) => r.diagnostics.checkpoints.map((c) => c.sensitivity));
  const y0 = Math.floor(Math.min(...all) * 20 - 0.5) / 20, y1 = Math.ceil(Math.max(...all) * 20 + 0.5) / 20;
  const maxEp = Math.max(...d.runs.flatMap((r) => r.diagnostics.checkpoints.map((c) => c.epoch)));
  function draw(W) {
    host.textContent = "";
    const box = document.createElement("div");
    host.appendChild(box);
    const c = chart(box, {
      width: W, height: 240, x: [0, Math.ceil(maxEp / 10) * 10 + 8], y: [y0, y1],
      xTicks: range(Math.ceil(maxEp / 10) + 1, (i) => i * 10), yTicks: range(Math.round((y1 - y0) / 0.05) + 1, (i) => y0 + i * 0.05),
      xFormat: (v) => fmt(v), yFormat: (v) => pct(v), xLabel: "época", yLabel: "sensibilidad de val",
      label: "Sensibilidad de validación de los pesos guardados en cada época, por cuello",
    });
    for (const r of d.runs) {
      const pts = [...r.diagnostics.checkpoints].sort((a, b) => a.epoch - b.epoch);
      line(c, pts.map((p) => p.epoch), pts.map((p) => p.sensitivity), `s-${cls(r)} s-thick`);
      for (const p of pts) {
        el("circle", { cx: c.sx(p.epoch), cy: c.sy(p.sensitivity), r: p.is_best ? 5 : 3, class: p.is_best ? `best-dot run-${cls(r)}` : `ck-dot run-${cls(r)}` }, c.plot);
      }
    }
    host.appendChild(legend(d.runs, cls, "Mejor época según D‑021 (la que se guarda)"));
  }
  $("cap-ckpt").textContent = `Sensibilidad en validación de los pesos guardados cada 10 épocas y de la mejor época, cada uno con su propio umbral (P${tr.threshold_percentile} de los N de val), así que la especificidad es siempre 0,95.`;
  responsive(host, draw);
}

// ---------- 3. Con un cuello demasiado chico, empeora ----------
function storyLimit(d, focus, smaller) {
  const host = $("story-limit"), wrap = $("story-limit-wrap");
  if (!smaller.length) { wrap.hidden = true; return; }
  const s = smaller.at(-1);
  const first = (r) => r.history.val[0];
  const worst = (r) => Object.entries(r.diagnostics.auc_by_record).filter(([, v]) => v !== null)
    .reduce((a, b) => (b[1] < a[1] ? b : a));
  const [wrec, wauc] = worst(s);
  host.innerHTML = `
    <p>Achicar tiene un límite. Con ${s.latent_dim} números el modelo ya no alcanza a representar bien ni siquiera el latido
    normal. Su error de val casi no baja al entrenar (de ${fmtSig(first(s))} en la primera época a ${fmtSig(s.best_val_loss)}
    en la mejor; con ${focus.latent_dim}, de ${fmtSig(first(focus))} a ${fmtSig(focus.best_val_loss)}), y los normales de
    pacientes nuevos tienen ${fmt(s.diagnostics.normal_error_ratio, 1)} veces el error típico de los de entrenamiento,
    contra ${fmt(focus.diagnostics.normal_error_ratio, 1)} con ${focus.latent_dim}.</p>
    <p>Cuando lo normal ya se reconstruye mal, lo raro se distingue menos: la AUC-ROC de val baja de
    ${fmt(focus.val.auc_roc, 3)} a ${fmt(s.val.auc_roc, 3)}, y en el paciente ${wrec} cae a ${fmt(wauc, 3)}, contra
    ${fmt(focus.diagnostics.auc_by_record[wrec], 3)} con ${focus.latent_dim}.</p>`;
}

// ---------- Paciente por paciente ----------
function topRecord(big, small) {
  const rows = Object.keys(small.val.v_by_record).map((rec) => ({
    record: Number(rec), gain: small.val.v_by_record[rec].detected - big.val.v_by_record[rec].detected,
  }));
  const total = rows.reduce((s, r) => s + r.gain, 0);
  const top = rows.reduce((a, b) => (b.gain > a.gain ? b : a));
  return { ...top, total };
}

function byRecord(d, cls, base, focus, smaller) {
  const host = $("by-record"), runs = d.runs;
  const v = (r, rec) => r.val.v_by_record[rec];
  const vRecs = Object.keys(runs[0].val.v_by_record).map(Number).filter((rec) => v(runs[0], rec).n >= 20);
  const few = Object.keys(runs[0].val.v_by_record).map(Number).filter((rec) => !vRecs.includes(rec));
  const aRecs = Object.keys(runs[0].diagnostics.auc_by_record).map(Number);
  const worst = (r) => Object.entries(r.diagnostics.auc_by_record).filter(([, x]) => x !== null).reduce((a, b) => (b[1] < a[1] ? b : a));
  const top = topRecord(base, focus);
  const views = {
    auc: {
      label: "AUC-ROC por paciente", group: "AUC-ROC con cuello de", recs: aRecs,
      cell: (r, rec) => (r.diagnostics.auc_by_record[rec] === null ? "—" : fmt(r.diagnostics.auc_by_record[rec], 3)),
      isWorst: (r, rec) => Number(worst(r)[0]) === rec,
      hint: `El peor paciente de cada modelo, marcado: ${list(runs.map((r) => `${fmt(worst(r)[1], 3)} con ${r.latent_dim} (registro ${worst(r)[0]})`))}.${smaller.length ? ` Con ${smaller.at(-1).latent_dim}, el peor baja mucho más que con ${focus.latent_dim}.` : ""}`,
    },
    v: {
      label: "Sensibilidad V por paciente", group: "V marcados, con cuello de", recs: vRecs,
      cell: (r, rec) => pct(v(r, rec).detected / v(r, rec).n),
      isWorst: () => false,
      hint: `De los ${fmt(top.total)} V que el cuello de ${focus.latent_dim} marca de más que el de ${base.latent_dim}, ${fmt(top.gain)} son del registro ${top.record}: un solo paciente.${few.length ? ` No se muestra${few.length > 1 ? "n" : ""} ${few.map((r) => `el ${r}`).join(" ni ")}, con ${few.map((r) => v(runs[0], r).n).join(" y ")} V.` : ""}`,
    },
  };
  let current = "auc";
  host.innerHTML = `<h3>Paciente por paciente</h3><div class="chips" role="group" aria-label="Elegir la métrica por paciente"></div>
    <div class="rec-table-wrap"></div><p class="hint"></p>`;
  const chips = host.querySelector(".chips"), wrap = host.querySelector(".rec-table-wrap"), hint = host.querySelector(".hint");
  const render = () => {
    const view = views[current];
    const extra = current === "v" ? '<th scope="col" rowspan="2">Latidos V</th>' : "";
    wrap.innerHTML = `<table class="rec-table">
      <caption class="visually-hidden">${view.label} en validación, por tamaño de cuello</caption>
      <thead><tr><th scope="col" rowspan="2">Registro</th>${extra}<th scope="colgroup" colspan="${runs.length}" class="rec-group">${view.group}</th></tr>
        <tr>${runs.map((r) => `<th scope="col" class="run-${cls(r)}">${r.latent_dim}</th>`).join("")}</tr></thead>
      <tbody>${view.recs.map((rec) => `<tr><th scope="row">${rec}</th>${current === "v" ? `<td>${fmt(v(runs[0], rec).n)}</td>` : ""}${runs.map((r) => `<td${view.isWorst(r, rec) ? ' class="is-worst"' : ""}>${view.cell(r, rec)}</td>`).join("")}</tr>`).join("")}</tbody>
    </table>`;
    hint.textContent = view.hint;
  };
  for (const [key, view] of Object.entries(views)) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip";
    b.textContent = view.label;
    b.setAttribute("aria-pressed", String(key === current));
    b.addEventListener("click", () => {
      current = key;
      for (const o of chips.children) o.setAttribute("aria-pressed", String(o === b));
      render();
    });
    chips.appendChild(b);
  }
  render();
}
