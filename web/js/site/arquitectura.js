// Figuras de arquitectura.html (paso 3 del recorrido). El contenido sale de content/arquitectura.json,
// que genera scripts/build_web_arquitectura.py a partir del modelo, los runs y results/; los latidos
// de ejemplo son de validación (DS1), nunca de prueba.
import { fmt, loadJSON } from "./plot.js";
import { $ } from "./arquitectura-util.js";
import { hourglass } from "./arquitectura-hourglass.js";
import { kernelDemo, reach } from "./arquitectura-reach.js";
import { compare } from "./arquitectura-compare.js";

function reasons(d) {
  const m = d.model, S = Object.fromEntries(m.stages.map((s) => [s.id, s]));
  const rf = m.receptive_field.filter((r) => r.level !== "dense");
  const e1 = S.enc1, flat = S.to_latent.in[0], fin = d.decision.chosen ?? 32;
  // Una capa densa con la misma entrada y salida que el nivel 1: un peso por cada par entrada–salida
  const denseSame = e1.in[0] * e1.in[1] * e1.out[0] * e1.out[1] + e1.out[0] * e1.out[1];
  const items = [
    ["Convoluciones: la misma forma, en cualquier lugar",
      `Un filtro de ${m.kernel_size} pesos recorre todo el latido. Si aprende a reconocer una subida brusca, la reconoce en la
      onda P, en el QRS o en la T, sin un detector distinto para cada lugar. Por eso el nivel 1 tiene solo ${fmt(e1.params)}
      parámetros; una capa densa con la misma entrada y la misma salida necesitaría ${fmt(denseSame)}.`],
    ["Bajar a la mitad para ver más lejos",
      `Cada nivel avanza de a 2: deja la mitad de posiciones y duplica los canales. Así el alcance crece de
      ${rf[0].samples} a ${rf.slice(1, -1).map((r) => r.samples).join(", ")} y ${rf.at(-1).samples} muestras con filtros de ${m.kernel_size}, sin
      filtros más grandes, que tendrían más parámetros para el mismo alcance.`],
    ["Un cuello denso de pocos números",
      `Las ${fmt(flat)} salidas del nivel 4 se condensan en ${fin} números con una capa densa${fin !== 32 ? " (32 en la base de D‑022)" : ""}, así
      que cada número resume el latido entero. Un cuello solo convolucional dejaría ${fmt(flat)} valores, ${fmt(flat / m.input_length)}
      veces la entrada: la red podría copiar también las anomalías.`],
    ["Un espejo para volver",
      `El decoder recorre el camino inverso: sube la resolución ×2 por interpolación y después convoluciona. Se descartaron
      las convoluciones transpuestas, que suelen dejar ondulaciones periódicas que la red tendría que aprender a borrar. La
      última capa no tiene activación, para que la salida pueda ser negativa como el latido normalizado (D‑022).`],
  ];
  const ul = $("reasons");
  items.forEach(([title, body], i) => {
    const li = document.createElement("li");
    li.className = "reason";
    li.innerHTML = `<span class="reason-n">${i + 1}</span><h3>${title}</h3><p>${body}</p>`;
    ul.appendChild(li);
  });
}

function training(d) {
  const t = d.training;
  const loop = [
    ["Una época", `En lotes de ${t.batch_size} latidos, la red reconstruye cada uno, mide el error (${t.loss}, el promedio del
      error al cuadrado muestra a muestra) y ajusta sus pesos con ${t.optimizer} (tasa de aprendizaje ${fmt(t.learning_rate, 3)}).`],
    ["El control", `Al final de cada época mide el error de ${fmt(t.n_val_clean)} N limpios de los ${t.val_records} pacientes de
      validación. Con ellos no aprende: solo mira.`],
    ["¿Mejoró?", `Si mejoró, guarda los pesos. Si pasan ${t.patience} épocas seguidas sin mejorar, se detiene y se queda con la
      mejor; como máximo, ${t.max_epochs} épocas (D‑021).`],
  ];
  const step = (title, body, n) => `<li class="train-step"><span class="train-n">${n}</span><h3>${title}</h3><p>${body}</p></li>`;
  $("train-flow").innerHTML = `
    ${step("Los datos", `${fmt(t.n_train)} latidos N limpios de ${t.train_records} pacientes. Quedan fuera los
      ${fmt(t.n_train_noisy_excluded)} de tramos ruidosos, para que aprenda la forma normal y no el ruido (D‑020).`, 1)}
    <li class="train-loop"><span class="train-loop-label">Se repite en cada época</span>
      <ol>${loop.map(([a, b], i) => step(a, b, i + 2)).join("")}</ol></li>
    ${step("El umbral", `Con el modelo final, el umbral es el percentil ${t.threshold_percentile} del error de los N de validación:
      deja pasar el ${t.threshold_percentile}\u00a0% de los normales y marca lo que lo supera (D‑010).`, loop.length + 2)}`;
  $("train-seed").textContent = `Semilla fija (${t.seed}) para los pesos iniciales y el orden de los lotes. En la GPU de Apple eso no garantiza resultados idénticos bit a bit entre corridas, pero sí comparables.`;
}

async function main() {
  try {
    const d = await loadJSON("content/arquitectura.json");
    hourglass(d, {
      host: $("fig-hourglass"), panel: $("hg-panel"), latentGroup: $("hg-latent"), playBtn: $("hg-play"),
      total: $("hg-total"), caption: $("cap-hourglass"),
    });
    reach(d);
    kernelDemo(d);
    reasons(d);
    compare(d);
    training(d);
  } catch (e) {
    console.error(e);
    for (const id of ["fig-hourglass", "fig-rf", "fig-kernel", "fig-curves"]) {
      const host = $(id);
      if (host) host.textContent = "No se pudieron cargar las figuras. Abra la página desde el servidor (python scripts/serve_web.py).";
    }
  }
}

main();
