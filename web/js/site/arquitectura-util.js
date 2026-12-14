// Utilidades de las figuras de arquitectura.html: formato, tamaño y animación.
import { fmt } from "./plot.js";

export const $ = (id) => document.getElementById(id);
export const reducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

// Número con `d` cifras significativas, para errores pequeños: 0,0013 · 0,043 · 0,34
export function fmtSig(v, d = 2) {
  if (!v) return "0";
  return fmt(v, Math.max(0, d - 1 - Math.floor(Math.log10(Math.abs(v)))));
}

export const pct = (v) => `${fmt(100 * v)}\u00a0%`;

export function duration(seconds) {
  const m = Math.floor(seconds / 60), s = Math.round(seconds % 60);
  return m ? `${m} min ${s} s` : `${s} s`;
}

// Milisegundos respecto del pico R de una muestra de la ventana
export const toMs = (sample, model) => ((sample - model.win_pre) * 1000) / model.fs;

// Ancho útil del contenedor (sin su relleno)
export function innerWidth(host) {
  const cs = getComputedStyle(host);
  return Math.max(260, Math.floor(host.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight)));
}

// Dibuja la figura otra vez cuando cambia el ancho, para que los textos conserven su tamaño
export function responsive(host, draw) {
  let last = -1;
  const run = () => {
    const w = innerWidth(host);
    if (Math.abs(w - last) < 6) return;
    last = w;
    draw(w);
  };
  new ResizeObserver(run).observe(host);
  run();
}

/**
 * Bucle de animación con requestAnimationFrame. Corre solo mientras la figura está en pantalla y
 * la pestaña visible; con prefers-reduced-motion no arranca solo (el usuario puede iniciarlo).
 * frame(t) recibe los segundos transcurridos dentro del ciclo de `period` segundos.
 */
export function animator(host, frame, period) {
  let playing = !reducedMotion(), visible = false, raf = 0, last = null, t = 0;
  const tick = (now) => {
    if (last !== null) t = (t + Math.min(0.1, (now - last) / 1000)) % period;
    last = now;
    frame(t);
    raf = requestAnimationFrame(tick);
  };
  const sync = () => {
    const run = playing && visible && !document.hidden;
    if (run && !raf) { last = null; raf = requestAnimationFrame(tick); }
    if (!run && raf) { cancelAnimationFrame(raf); raf = 0; }
  };
  new IntersectionObserver((entries) => { visible = entries[0].isIntersecting; sync(); }).observe(host);
  document.addEventListener("visibilitychange", sync);
  return {
    play() { playing = true; sync(); },
    pause() { playing = false; sync(); },
    get playing() { return playing; },
    get t() { return t; },
    seek(v) { t = v; frame(t); },
  };
}
