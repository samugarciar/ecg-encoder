// Utilidades compartidas por las figuras de autoencoder.html.
import { fmt } from "./plot.js";

export const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

// Error de reconstrucción: 4 decimales por debajo de 0,1 y 3 desde ahí (0,0133 · 0,242)
export function fmtErr(v) {
  return fmt(v, v < 0.1 ? 4 : 3);
}

export function pct(num, den, digits = 1) {
  return `${fmt((100 * num) / den, digits)} %`;
}

// Nombre de cada símbolo de latido que puede aparecer en los ejemplos
export const SYMBOL_NAMES = {
  N: "Normal",
  A: "Prematuro auricular",
  a: "Prematuro auricular aberrante",
  J: "Prematuro nodal",
  S: "Prematuro supraventricular",
  V: "Extrasístole ventricular",
  E: "Escape ventricular",
};

export const CLASS_NAMES = {
  N: ["Normales", "normales"],
  S: ["Supraventriculares", "supraventriculares"],
  V: ["Ventriculares", "ventriculares"],
};

// Llama a `cb` una sola vez, cuando el elemento ya se ve en pantalla
export function onceVisible(node, cb, threshold = 0.35) {
  if (!("IntersectionObserver" in window)) { cb(); return; }
  const io = new IntersectionObserver((entries) => {
    if (entries.some((e) => e.isIntersecting)) { io.disconnect(); cb(); }
  }, { threshold });
  io.observe(node);
}

// Avisa si el elemento está o no en pantalla, cada vez que eso cambia
export function watchVisible(node, cb) {
  if (!("IntersectionObserver" in window)) { cb(true); return; }
  new IntersectionObserver((entries) => cb(entries[entries.length - 1].isIntersecting)).observe(node);
}

// Avisa cuando el ancho del contenedor cruza `breakpoint` (diseño angosto o ancho)
export function watchWidth(node, breakpoint, cb) {
  let narrow = null;
  const check = () => {
    const now = node.clientWidth < breakpoint;
    if (now !== narrow) { narrow = now; cb(now); }
  };
  if ("ResizeObserver" in window) new ResizeObserver(check).observe(node);
  check();
}

// Cambia de estado sin transiciones (para reiniciar una animación o redibujar)
export function instantly(node, fn) {
  node.classList.add("ae-instant");
  fn();
  void node.getBoundingClientRect();
  requestAnimationFrame(() => requestAnimationFrame(() => node.classList.remove("ae-instant")));
}

// Grupo de chips de selección única; devuelve una función para elegir desde el código
export function chipGroup(host, items, onSelect) {
  host.textContent = "";
  const buttons = items.map((item) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip";
    if (item.node) b.append(item.node);
    b.append(item.label);
    b.addEventListener("click", () => { select(item.key); onSelect(item.key); });
    host.appendChild(b);
    return [item.key, b];
  });
  const select = (key) => { for (const [k, b] of buttons) b.setAttribute("aria-pressed", String(k === key)); };
  select(items[0].key);
  return select;
}
