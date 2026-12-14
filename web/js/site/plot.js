// Gráficos en SVG para las páginas explicativas. Sin dependencias.
// Los colores vienen de clases CSS (site.css), así que siguen el tema claro u oscuro.

const NS = "http://www.w3.org/2000/svg";

export function el(name, attrs = {}, parent = null) {
  const node = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (parent) parent.appendChild(node);
  return node;
}

// Números en español: coma decimal y espacio fino para los miles (100 694), sin agrupar los de 4 cifras
export function fmt(value, digits = 0) {
  const v = Number(value);
  const [int, dec] = Math.abs(v).toFixed(digits).split(".");
  const grouped = int.length > 4 ? int.replace(/\B(?=(\d{3})+(?!\d))/g, "\u202f") : int;
  return `${v < 0 && Number(v.toFixed(digits)) !== 0 ? "−" : ""}${grouped}${dec ? `,${dec}` : ""}`;
}

// Escala lineal de un dominio [d0, d1] a un rango [r0, r1]
export function scale(d0, d1, r0, r1) {
  const k = (r1 - r0) / (d1 - d0 || 1);
  const f = (v) => r0 + (v - d0) * k;
  f.invert = (p) => d0 + (p - r0) / k;
  return f;
}

export function pathFrom(xs, ys, sx, sy) {
  let d = "";
  for (let i = 0; i < xs.length; i++) d += `${i ? "L" : "M"}${sx(xs[i]).toFixed(1)},${sy(ys[i]).toFixed(1)}`;
  return d;
}

export function bandFrom(xs, lo, hi, sx, sy) {
  let d = pathFrom(xs, hi, sx, sy);
  for (let i = xs.length - 1; i >= 0; i--) d += `L${sx(xs[i]).toFixed(1)},${sy(lo[i]).toFixed(1)}`;
  return `${d}Z`;
}

/**
 * Crea un gráfico de líneas y devuelve sus escalas para dibujar encima.
 * opts: width, height, x: [min, max], y: [min, max], margin, paper (cuadrícula de ECG en s y mV),
 *       xTicks, yTicks (valores), xFormat, yFormat, xLabel, yLabel, label (texto accesible)
 */
export function chart(host, opts) {
  // Con etiqueta de eje y se deja una franja arriba para escribirla sin pisar los números
  // y con etiqueta de eje x, una franja abajo para que no pise los números del eje
  const defaultMargin = { top: opts.yLabel ? 26 : 12, right: 14, bottom: opts.xLabel ? 46 : 32, left: 46 };
  const { width = 720, height = 260, margin = defaultMargin } = opts;
  host.textContent = "";
  const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": opts.label || "" }, host);
  const sx = scale(opts.x[0], opts.x[1], margin.left, width - margin.right);
  const sy = scale(opts.y[0], opts.y[1], height - margin.bottom, margin.top);
  const plot = el("g", {}, svg);
  const grid = el("g", { class: "grid" }, plot);

  if (opts.paper) {
    // Papel de ECG: cuadro chico de 0,04 s × 0,1 mV y grande de 0,2 s × 0,5 mV (con x en segundos)
    const { xUnit = 1 } = opts.paper;
    const minorX = 0.04 * xUnit, majorX = 0.2 * xUnit;
    const lines = (from, to, step, major, axis) => {
      const start = Math.ceil(from / step - 1e-9) * step;
      for (let v = start; v <= to + 1e-9; v += step) {
        const isMajor = Math.abs(v / major - Math.round(v / major)) < 1e-6;
        const cls = isMajor ? "grid-major" : "grid-minor";
        if (axis === "x") el("line", { x1: sx(v), x2: sx(v), y1: margin.top, y2: height - margin.bottom, class: cls }, grid);
        else el("line", { x1: margin.left, x2: width - margin.right, y1: sy(v), y2: sy(v), class: cls }, grid);
      }
    };
    lines(opts.x[0], opts.x[1], minorX, majorX, "x");
    lines(opts.y[0], opts.y[1], 0.1, 0.5, "y");
  } else {
    for (const v of opts.yTicks || []) el("line", { x1: margin.left, x2: width - margin.right, y1: sy(v), y2: sy(v), class: "grid-plain" }, grid);
  }

  const axes = el("g", { class: "axis" }, svg);
  const xf = opts.xFormat || ((v) => fmt(v, 1));
  const yf = opts.yFormat || ((v) => fmt(v, 1));
  for (const v of opts.xTicks || []) {
    const t = el("text", { x: sx(v), y: height - margin.bottom + 18, "text-anchor": "middle" }, axes);
    t.textContent = xf(v);
  }
  for (const v of opts.yTicks || []) {
    const t = el("text", { x: margin.left - 8, y: sy(v) + 4, "text-anchor": "end" }, axes);
    t.textContent = yf(v);
  }
  if (opts.xLabel) {
    const t = el("text", { x: width - margin.right, y: height - 6, "text-anchor": "end", class: "axis-label" }, axes);
    t.textContent = opts.xLabel;
  }
  if (opts.yLabel) {
    const t = el("text", { x: 4, y: 12, "text-anchor": "start", class: "axis-label" }, axes);
    t.textContent = opts.yLabel;
  }
  return { svg, plot, sx, sy, width, height, margin };
}

export function line(c, xs, ys, cls) {
  return el("path", { d: pathFrom(xs, ys, c.sx, c.sy), class: cls }, c.plot);
}

export function band(c, xs, lo, hi, cls) {
  return el("path", { d: bandFrom(xs, lo, hi, c.sx, c.sy), class: cls }, c.plot);
}

export function text(c, x, y, content, cls, anchor = "middle") {
  const t = el("text", { x, y, class: cls, "text-anchor": anchor }, c.svg);
  t.textContent = content;
  return t;
}

export function range(n, f = (i) => i) {
  return Array.from({ length: n }, (_, i) => f(i));
}

export async function loadJSON(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`No se pudo cargar ${url} (${res.status})`);
  return res.json();
}
