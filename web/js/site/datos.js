// Figuras de datos.html. El contenido sale de content/datos.json (scripts/build_web_content.py),
// que solo usa registros de entrenamiento y validación.
import { band, chart, el, fmt, line, loadJSON, range, text } from "./plot.js";

const $ = (id) => document.getElementById(id);
const median = (xs) => { const s = [...xs].sort((a, b) => a - b); const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const roundDown = (v, step) => Math.floor(v / step) * step;
const roundUp = (v, step) => Math.ceil(v / step) * step;
const clock = (s) => `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, "0")}`;
const ticks = (from, to, step) => range(Math.round((to - from) / step) + 1, (i) => +(from + i * step).toFixed(6));

function beatFigure(beat) {
  const t = beat.t_ms, v = beat.mv;
  const y0 = roundDown(Math.min(...v) - 0.1, 0.5), y1 = roundUp(Math.max(...v) + 0.2, 0.5);
  const c = chart($("fig-beat"), {
    width: 640, height: 340, x: [t[0], t[t.length - 1]], y: [y0, y1], paper: { xUnit: 1000 },
    xTicks: ticks(-200, 400, 200), yTicks: ticks(y0, y1, 0.5), xFormat: (x) => `${fmt(x)} ms`,
    yFormat: (y) => fmt(y, 1), yLabel: "mV",
    label: "Latido normal típico con sus ondas: P, complejo QRS y T",
  });
  const at = (i) => t[i];
  const tP = at(beat.marks.P), tQ = at(beat.marks.Q), tR = at(beat.marks.R), tT = at(beat.marks.T);
  // Regiones aproximadas, ubicadas a partir de los picos de cada onda
  const regions = {
    P: [tP - 50, tP + 50], PR: [tP - 50, tQ - 12], QRS: [tQ - 12, tR + 45],
    ST: [tR + 45, tT - 110], T: [tT - 110, tT + 105],
  };
  const bands = {};
  for (const [name, [a, b]] of Object.entries(regions)) {
    const top = name === "PR" || name === "ST" ? c.sy(y0) - 26 : c.margin.top;
    const g = el("g", { class: "wave", "data-wave": name }, c.plot);
    if (name === "PR" || name === "ST") {
      el("line", { x1: c.sx(a), x2: c.sx(b), y1: top, y2: top, class: "wave-bracket" }, g);
      const tx = el("text", { x: (c.sx(a) + c.sx(b)) / 2, y: top - 6, "text-anchor": "middle", class: "wave-label" }, g);
      tx.textContent = name === "PR" ? `PR · ${fmt(b - a)} ms` : name;
    } else {
      el("rect", { x: c.sx(a), y: c.margin.top, width: c.sx(b) - c.sx(a), height: c.sy(y0) - c.margin.top, class: "wave-band" }, g);
      const tx = el("text", { x: (c.sx(a) + c.sx(b)) / 2, y: c.margin.top + 14, "text-anchor": "middle", class: "wave-label" }, g);
      tx.textContent = name === "QRS" ? `QRS · ${fmt(b - a)} ms` : name;
    }
    bands[name] = g;
  }
  line(c, t, v, "s-trace s-thick");
  for (const [name, i] of [["P", beat.marks.P], ["Q", beat.marks.Q], ["R", beat.marks.R], ["T", beat.marks.T]]) {
    el("circle", { cx: c.sx(t[i]), cy: c.sy(v[i]), r: 3.5, class: "wave-point" }, c.plot);
    text(c, c.sx(t[i]) + (name === "Q" ? -10 : 0), c.sy(v[i]) + (name === "Q" ? 16 : -10), name, "point-label");
  }
  $("cap-beat").textContent = `Forma típica de un latido normal del registro 101: mediana de sus ${fmt(beat.n)} latidos N, ya filtrados, sobre papel de ECG. Las regiones son aproximadas.`;

  const items = [...document.querySelectorAll("#wave-list li")];
  const activate = (name) => {
    for (const [n, g] of Object.entries(bands)) g.classList.toggle("is-active", n === name);
    for (const li of items) li.classList.toggle("is-active", li.dataset.wave === name);
  };
  for (const li of items) {
    li.tabIndex = 0;
    li.addEventListener("mouseenter", () => activate(li.dataset.wave));
    li.addEventListener("focus", () => activate(li.dataset.wave));
    li.addEventListener("click", () => activate(li.dataset.wave));
  }
  $("fig-beat").addEventListener("mouseleave", () => activate(null));
  activate("QRS");
}

function stripFigure(strip) {
  const n = strip.mv.length, dt = 1 / strip.fs;
  const xs = range(n, (i) => i * dt);
  const y0 = roundDown(Math.min(...strip.mv) - 0.1, 0.5), y1 = roundUp(Math.max(...strip.mv) + 0.3, 0.5);
  const c = chart($("fig-strip"), {
    width: 1040, height: 250, x: [0, xs[n - 1]], y: [y0, y1], paper: { xUnit: 1 },
    xTicks: ticks(0, 10, 1), yTicks: ticks(y0, y1, 0.5), xFormat: (x) => `${fmt(x)} s`, yLabel: "mV",
    label: "Diez segundos de ECG con los picos R anotados",
  });
  line(c, xs, strip.mv, "s-trace");
  const rs = strip.beats.map((b) => b.t);
  for (const b of strip.beats) {
    el("path", { d: `M${c.sx(b.t) - 5},${c.margin.top}h10l-5,8z`, class: "r-marker" }, c.plot);
  }
  const rr = rs.slice(1).map((r, i) => r - rs[i]);
  // RR entre los dos primeros latidos, como ejemplo
  if (rr.length) {
    const yb = c.margin.top + 20;
    el("line", { x1: c.sx(rs[0]), x2: c.sx(rs[1]), y1: yb, y2: yb, class: "wave-bracket" }, c.plot);
    text(c, (c.sx(rs[0]) + c.sx(rs[1])) / 2, yb - 6, `RR = ${fmt(rr[0], 2)} s`, "wave-label");
    const m = median(rr);
    $("cap-strip").textContent = `Diez segundos del registro 101, filtrados; cada marca es un pico R anotado por los cardiólogos. RR mediano: ${fmt(m, 2)} s, es decir, 60 / ${fmt(m, 2)} = ${fmt(60 / m)} latidos por minuto.`;
  }
}

function typesGallery(types) {
  const all = types.flatMap((ty) => [...ty.p10, ...ty.p90]);
  const y0 = roundDown(Math.min(...all), 0.5), y1 = roundUp(Math.max(...all), 0.5);
  const t = range(types[0].median.length, (i) => ((i - 90) * 1000) / 360);
  const host = $("types");
  const cards = [];
  for (const ty of types) {
    const card = document.createElement("article");
    card.className = "type-card";
    card.dataset.aami = ty.aami;
    card.innerHTML = `
      <header class="type-head">
        <span class="type-symbol">${ty.symbol}</span>
        <span class="type-name">${ty.name}</span>
        <span class="type-aami" title="Clase AAMI">AAMI ${ty.aami}</span>
      </header>
      <div class="type-chart"></div>
      <p class="type-desc">${ty.desc}</p>
      <p class="type-meta"><span>${fmt(ty.n)} latidos</span><span class="${ty.label ? "tag-anomalous" : "tag-normal"}">${ty.label ? "Anómalo para el proyecto" : "Normal para el proyecto"}</span></p>`;
    host.appendChild(card);
    const c = chart(card.querySelector(".type-chart"), {
      width: 300, height: 150, x: [t[0], t[t.length - 1]], y: [y0, y1], margin: { top: 6, right: 6, bottom: 6, left: 6 },
      yTicks: [0], label: `Forma típica del latido ${ty.name}`,
    });
    band(c, t, ty.p10, ty.p90, "s-band");
    line(c, t, ty.median, "s-trace s-thick");
    cards.push(card);
  }
  const classes = ["Todas", ...new Set(types.map((ty) => ty.aami))];
  const filter = $("type-filter");
  for (const cls of classes) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip";
    b.textContent = cls === "Todas" ? "Todas" : `Clase ${cls}`;
    b.setAttribute("aria-pressed", String(cls === "Todas"));
    b.addEventListener("click", () => {
      for (const other of filter.children) other.setAttribute("aria-pressed", String(other === b));
      for (const card of cards) card.hidden = cls !== "Todas" && card.dataset.aami !== cls;
    });
    filter.appendChild(b);
  }
}

function filterFigure(f, response) {
  const n = f.raw.length, dt = 1 / f.fs;
  const xs = range(n, (i) => f.t0 + i * dt);
  const vals = [...f.raw, ...f.filtered];
  const y0 = roundDown(Math.min(...vals), 0.5), y1 = roundUp(Math.max(...vals), 0.5);
  const host = $("fig-filter");
  host.classList.add("stack");
  const top = document.createElement("div");
  const bottom = document.createElement("div");
  host.append(top, bottom);
  const c = chart(top, {
    width: 1040, height: 260, x: [xs[0], xs[n - 1]], y: [y0, y1], paper: { xUnit: 1 },
    xTicks: ticks(f.t0, f.t0 + 7, 1), yTicks: ticks(y0, y1, 1), xFormat: clock, yLabel: "mV",
    label: "Señal cruda y filtrada del registro 108",
  });
  line(c, xs, f.raw, "s-raw");
  line(c, xs, f.filtered, "s-main");
  legend(top, [["s-raw", "Cruda"], ["s-main", "Filtrada 0,5–40 Hz"]]);

  const keep = response.gain_db.map((g) => g >= -60);
  const lx = response.f.map((v) => Math.log10(v)).filter((_, i) => keep[i]);
  const gain = response.gain_db.filter((_, i) => keep[i]);
  const r = chart(bottom, {
    width: 1040, height: 170, x: [-1, Math.log10(180)], y: [-60, 5], yTicks: [-60, -40, -20, 0],
    xTicks: [-1, 0, 1, 2], xFormat: (x) => `${fmt(10 ** x, x < 0 ? 1 : 0)} Hz`, yFormat: (y) => `${y} dB`,
    label: "Cuánto deja pasar el filtro en cada frecuencia",
  });
  for (const fc of f.band) {
    const x = r.sx(Math.log10(fc));
    el("line", { x1: x, x2: x, y1: r.margin.top, y2: r.height - r.margin.bottom, class: "ref-line" }, r.plot);
    text(r, x + 4, r.margin.top + 12, `${fmt(fc, fc < 1 ? 1 : 0)} Hz`, "wave-label", "start");
  }
  line(r, lx, gain, "s-main s-thick");
  text(r, r.sx(Math.log10(4.5)), r.sy(-38), "Cuánto deja pasar el filtro (ida y vuelta)", "axis-label");
}

function windowsFigure(w) {
  const n = w.mv.length, dt = 1 / w.fs;
  const xs = range(n, (i) => w.t0 + i * dt);
  const beats = w.beats.map((b) => ({ ...b, t: w.t0 + b.t }));
  const y0 = roundDown(Math.min(...w.mv) - 0.1, 0.5), y1 = roundUp(Math.max(...w.mv) + 0.4, 0.5);
  const c = chart($("fig-windows"), {
    width: 1040, height: 260, x: [xs[0], xs[n - 1]], y: [y0, y1], paper: { xUnit: 1 },
    xTicks: ticks(Math.ceil(xs[0]), Math.floor(xs[n - 1]), 1), yTicks: ticks(y0, y1, 1), xFormat: (x) => `${fmt(x)} s`, yLabel: "mV",
    label: "Ventanas de 711 ms alrededor de cada latido; las de un latido normal y uno ventricular se solapan",
  });
  const firstN = beats.find((b) => b.symbol === "N"), firstV = beats.find((b) => b.symbol === "V");
  for (const [b, cls] of [[firstN, "win-n"], [firstV, "win-v"]]) {
    if (!b) continue;
    const a = c.sx(b.t - w.pre_ms / 1000), z = c.sx(b.t + w.post_ms / 1000);
    el("rect", { x: a, y: c.margin.top, width: z - a, height: c.sy(y0) - c.margin.top, class: cls }, c.plot);
  }
  line(c, xs, w.mv, "s-trace");
  for (const b of beats) text(c, c.sx(b.t), c.margin.top + 14, b.symbol, b.symbol === "N" ? "beat-tag" : "beat-tag beat-tag-v");
}

function zscoreFigure(zs) {
  const host = $("fig-zscore");
  host.classList.add("pair");
  const t = range(zs[0].mv.length, (i) => ((i - 90) * 1000) / 360);
  const series = ["s-c1", "s-c2", "s-c3"];
  for (const [key, title, unit] of [["mv", "Antes: en milivoltios", "mV"], ["z", "Después: normalizado", "z-score"]]) {
    const box = document.createElement("div");
    host.appendChild(box);
    const all = zs.flatMap((z) => z[key]);
    const step = key === "mv" ? 0.5 : 2;
    const y0 = roundDown(Math.min(...all), step), y1 = roundUp(Math.max(...all), step);
    const c = chart(box, {
      width: 500, height: 250, x: [t[0], t[t.length - 1]], y: [y0, y1], xTicks: ticks(-200, 400, 200),
      yTicks: ticks(y0, y1, step), xFormat: (x) => `${fmt(x)} ms`, yLabel: unit, label: title,
    });
    zs.forEach((z, i) => line(c, t, z[key], `${series[i]} s-thick`));
    text(c, c.margin.left + 4, c.margin.top + 12, title, "axis-label", "start");
  }
  legend(host, zs.map((z, i) => [series[i], `Registro ${z.record}`]));
}

function legend(host, items) {
  const ul = document.createElement("ul");
  ul.className = "legend legend-row figure-legend";
  for (const [cls, label] of items) {
    const li = document.createElement("li");
    li.innerHTML = `<span class="key key-line ${cls}"></span>${label}`;
    ul.appendChild(li);
  }
  host.appendChild(ul);
}

function splitMap(counts) {
  const groups = [
    ["train", "Entrenamiento", "aprende la forma normal", counts.splits.train],
    ["val", "Validación", "fija el umbral y decide cuándo parar", counts.splits.val],
    ["test", "Prueba", "se evalúa una sola vez, al final", counts.splits.test],
    ["excluded", "Excluidos", "pacientes con marcapasos", counts.splits.excluded],
  ];
  const host = $("split-map");
  for (const [key, name, role, records] of groups) {
    const row = document.createElement("div");
    row.className = `split-row split-${key}`;
    const n = counts.beats_by_split[key];
    row.innerHTML = `<div class="split-name"><strong>${name}</strong><span>${records.length} registros · ${role}${n ? ` · ${fmt(n)} latidos` : ""}</span></div>`;
    const chips = document.createElement("div");
    chips.className = "split-chips";
    for (const r of records) {
      const chip = document.createElement("span");
      chip.className = "rec-chip";
      chip.textContent = r;
      if (r === 201 || r === 202) { chip.classList.add("rec-same"); chip.title = "201 y 202 son del mismo paciente"; }
      chips.appendChild(chip);
    }
    row.appendChild(chips);
    host.appendChild(row);
  }
}

function funnel(rows) {
  const host = $("funnel");
  const max = rows[0].n;
  for (const r of rows) {
    const div = document.createElement("div");
    div.className = "funnel-row";
    div.innerHTML = `<span class="funnel-n">${fmt(r.n)}</span><span class="funnel-bar"><span></span></span><span class="funnel-label">${r.label}</span>`;
    div.querySelector(".funnel-bar span").style.setProperty("--w", `${(100 * r.n) / max}%`);
    host.appendChild(div);
  }
}

async function main() {
  try {
    const d = await loadJSON("content/datos.json");
    beatFigure(d.reading.beat);
    stripFigure(d.reading.strip);
    typesGallery(d.types);
    filterFigure(d.cleaning.filter, d.cleaning.response);
    windowsFigure(d.cleaning.windows);
    zscoreFigure(d.cleaning.zscore);
    splitMap(d.counts);
    funnel(d.counts.funnel);
  } catch (e) {
    console.error(e);
    for (const id of ["fig-beat", "fig-strip", "types"]) {
      const host = $(id);
      if (host) host.textContent = "No se pudieron cargar las figuras. Abra la página desde el servidor (python scripts/serve_web.py).";
    }
  }
}

main();
