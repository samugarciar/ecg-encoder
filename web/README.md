# Sitio web del proyecto

Sitio estático en Vercel, sin servidor, organizado como un recorrido (`index.html` es la portada):

1. `datos.html`: qué mide un ECG, cómo se lee un latido, MIT-BIH y la limpieza de los datos.
2. `autoencoder.html`: qué es un autoencoder y cómo detecta latidos raros.
3. `arquitectura.html`: la red y la comparación de los cuellos 32, 16, 8 y 4.
4. `evaluacion.html`: métricas y sobreajuste.
5. `herramienta.html`: la herramienta para médicos. Analiza un ECG en el navegador con el
   autoencoder del proyecto y señala los latidos que el modelo reconstruye mal (**atípicos**) para
   que un profesional los revise. La señal del paciente no sale de su computador.

> **Modelo publicado:** el run `20261213-1923_samugarciar_cuello8_mps`, el cuello de 8 elegido en
> D-024 (AUC-ROC 0,920 y sensibilidad 77 % en val). La herramienta muestra su ficha (arquitectura,
> entrenamiento, umbral y métricas) leída de `model/model.json`.

Prueba rápida en local:

```bash
python scripts/serve_web.py          # http://localhost:8000
# http://localhost:8000/herramienta.html?ejemplo   abre la herramienta con el ECG de ejemplo analizado
```

Las páginas del recorrido leen su contenido de `content/*.json`, que generan
`scripts/build_web_content.py` (datos), `scripts/build_web_autoencoder.py` y
`scripts/build_web_arquitectura.py` a partir de C1, los runs y `results/`. Solo usan registros
de train y val.

---

## Decisiones iniciales

Antes de construir la página se definieron estas preguntas:

| Pregunta | Qué se hizo |
| :--- | :--- |
| ¿De dónde salen los pesos del modelo? | El repositorio no tiene ningún `model.pt` (el del run de Andrés está solo en su computador). Se entrenó un **modelo de demostración** con latidos sintéticos para que la página funcione, marcado como tal en la interfaz. El modelo real se conecta con un comando (ver [Cambiar el modelo publicado](#cambiar-el-modelo-publicado)). |
| ¿Qué archivo sube el médico y cómo se ubican los latidos? | Se acepta un CSV flexible (formato MIT-BIH o una columna en mV/µV, cualquier frecuencia). Si se cargan anotaciones se usan sus picos R; si no, un **detector automático**, con una advertencia de que no está validado. |
| ¿Qué arquitectura usar en Vercel? | El modelo se exporta a **ONNX** y corre en el navegador con onnxruntime-web. PyTorch no cabe en Vercel, y así el ECG del paciente nunca sale de su computador (D-023). |
| ¿Instalar Python 3.11 para verificar? | Se instaló Python 3.11, se creó el `.venv` y se corrieron `pytest` y `ruff`. |
| ¿Instalar Node.js para comprobar el JavaScript? | Se instaló Node.js (solo para pruebas, no es dependencia del despliegue) y se agregaron pruebas que comparan el JavaScript con scipy y numpy. |

## Qué se hizo

### La interfaz (`web/`)

| Archivo | Qué hace |
| :--- | :--- |
| `herramienta.html`, `styles.css` | La herramienta (antes `index.html`): carga del archivo, resultados, ficha del modelo y “Cómo funciona y qué tener en cuenta”. Modo claro y oscuro, versión móvil e impresión. |
| `index.html`, `datos.html`, `css/site.css`, `js/site/` | La portada y las páginas del recorrido, con sus gráficos SVG (`js/site/plot.js`). |
| `js/dsp.js` | Procesamiento de señal, sin DOM: lectura del CSV y de las anotaciones, conversión a mV, remuestreo, filtro `sosfiltfilt`, detector de picos R, ventanas, z-score y MSE. |
| `js/analysis.js` | Encadena todo: de la señal cruda al error de reconstrucción y la decisión por latido. |
| `js/model.js` | Carga `model/` y corre el ONNX con onnxruntime-web 1.20.1 (WebAssembly, desde el CDN de jsDelivr). |
| `js/charts.js`, `js/app.js` | Gráficos en canvas y manejo de la página. |
| `model/model.onnx` | El autoencoder exportado (unos 1,2 MB). |
| `model/model.json` | Run, umbral, normalización y métricas de validación que se muestran al médico. |
| `model/preprocessing.json` | fs, conversión A/D, ventana y coeficientes del filtro, **generados desde `src/ecg/config.py`** (D-015). |
| `samples/` | Un minuto real del registro 223 de MIT-BIH (paciente de validación, que el modelo no vio al entrenar) con sus anotaciones, para el botón de ejemplo. Lo recorta `scripts/make_example_ecg.py`. |
| `js/site/model-card.js` | La ficha del modelo de la herramienta: dibuja el reloj de arena y llena los datos desde `model/model.json`. |
| `fonts/` | Inter (licencia OFL, en `fonts/OFL.txt`), descargada de Google Fonts y alojada en el sitio para no enviarle a Google la IP del médico. |
| `vercel.json`, `.vercelignore` | Despliegue estático y cabeceras de seguridad (CSP que solo permite el CDN de onnxruntime). El README no se publica. |

**Diseño**
- Herramienta clínica sobria, en tema oscuro. Los colores son tokens en `:root` (`styles.css`) y
  cada uno tiene un solo significado:
  - **Rojo** (`--atypical`): solo para lo atípico. Siempre va acompañado de un triángulo y de la
    palabra "Atípico", para que no dependa solo del color.
  - **Azul** (`--accent`): solo para lo interactivo.
  - **Ámbar** (`--warning`): para los avisos.
  - **Cian** (`--reconstruction`): para la curva del modelo.
  - **Azul grisáceo** (`--normal`): para los latidos dentro del umbral.
- Tipografía Inter (400, 500 y 600) con cifras tabulares. Escala de espaciado de 4 px, bordes de
  1 px y sin sombras pesadas.
- Encabezado fijo con la única pastilla de demostración. Al pasar el cursor o hacer clic, muestra
  el aviso completo.
- Barra lateral de 320 px con su propio desplazamiento, en tres secciones:
  - **Registro:** zonas de arrastre para la señal y las anotaciones. Cada archivo cargado aparece
    como una ficha con su detalle y una ✕ para quitarlo.
  - **Lectura del archivo:** opciones de lectura, botón para analizar, formatos aceptados,
    ejemplo y nota de privacidad.
  - **Modelo:** métricas y el único aviso de uso académico.
- Área principal, de hasta 1400 px, en este orden:
  1. Resultados y KPIs, con una barra de proporción de atípicos.
  2. Visor del trazado.
  3. Error por latido.
  4. Detalle del latido junto a la comparación con las anotaciones.
  5. Tabla.
  6. Cómo funciona.
- Visor del trazado:
  - Cuadrícula de papel de ECG en tonos neutros. La fina (0,04 s × 0,1 mV) se oculta en ventanas
    de más de 10 s.
  - Cada atípico lleva una banda roja sobre su ventana, y su tramo de señal se dibuja en rojo.
  - Debajo hay un minimapa con el registro completo, que se arrastra con el ratón o se mueve con
    las flechas del teclado.
- Error por latido: el eje llega al siguiente valor redondo por encima del máximo, así que ningún
  punto queda recortado. La franja de la vista actual está rotulada.
- Detalle del latido: el eje se ajusta a las dos curvas con un 10 % de margen, y el tooltip queda
  fijo arriba a la izquierda, sin tapar las curvas.
- Tabla:
  - Columna "Forma" con un mini trazo de cada latido.
  - Mini barra logarítmica junto al error, con una marca en el umbral.
  - Buscador por número o tiempo, e interruptor "Mostrar solo los atípicos".
- Seleccionar un latido en el trazado, el gráfico de error, la tabla o con "Siguiente atípico" lo
  sincroniza en todas las vistas, con el contador "3 de 14".
- Por debajo de 1100 px, la barra lateral pasa arriba como un panel plegable (se pliega sola al
  analizar). Por debajo de 640 px, los KPIs van en dos columnas y la tabla oculta "Forma" y
  "FC inst.".
- Impresión en fondo blanco, con cuadrícula rosa tipo papel y atípicos en rojo oscuro. Oculta la
  barra lateral y los controles, y agrega el aviso de que no es un dispositivo médico.

**Qué ve el médico**
1. Carga un CSV con la señal (y, opcionalmente, las anotaciones de los latidos). La derivación, la
   frecuencia y las unidades se detectan solas y se pueden corregir antes de analizar.
2. Resumen: cuántos latidos atípicos hay (n y %), duración, FC mediana, latidos analizados y, bajo
   el título, de dónde salieron los picos R.
3. El trazado filtrado con los atípicos resaltados y un marcador sobre cada latido. Al hacer clic
   en un marcador, en un punto del gráfico de errores o en una fila de la tabla, se ve el latido
   superpuesto con su reconstrucción.
4. El error de cada latido en el tiempo (veces el umbral).
5. Tabla de latidos ordenable, con navegación entre atípicos, descarga en CSV e impresión.
6. Si cargó anotaciones: cuántos latidos de cada símbolo se marcaron (sensibilidad y especificidad
   frente al cardiólogo).
7. El método, las limitaciones y las métricas del modelo, en lenguaje claro.

**Formatos que acepta**
- Señal: CSV con comas, punto y coma o tabulaciones, con o sin encabezado. Si hay una columna
  `MLII` se usa esa. Unidades: conversor A/D de MIT-BIH (`(x − 1024) / 200`), mV o µV. Con otra
  frecuencia se remuestrea a 360 Hz y la página lo advierte.
- Anotaciones (opcionales): `annotations.txt` de MIT-BIH o un CSV `muestra,símbolo`. Si no las
  hay, los R se ubican con un detector tipo Pan-Tompkins, y la página advierte que no está validado.

### Python (`scripts/`, `configs/`, `tests/`)

| Archivo | Qué hace |
| :--- | :--- |
| `scripts/export_web_model.py` | `--run runs/<run_id>` exporta un run real a `web/model/`; `--demo` entrena y exporta el modelo de demostración. Toma el umbral de `results/<run_id>__val.json` (C3) o de `scores_val.npz`. Nunca usa test. |
| `scripts/make_example_ecg.py` | Recorta un minuto de un registro de validación (por defecto, el minuto 29 del 223) a `web/samples/`. Rechaza cualquier registro que no sea de val. |
| `scripts/make_demo_ecg.py` | Genera un ECG sintético; lo usan las pruebas del procesamiento de señal (`tests/test_web_dsp.py`). |
| `scripts/serve_web.py` | Servidor local con los mismos tipos MIME y cabeceras que Vercel. |
| `scripts/validate_r_detector.py` | Mide el detector de picos R contra las anotaciones de MIT-BIH (solo DS1). |
| `configs/train/demo_web.yaml` | Hiperparámetros del modelo de demostración (misma arquitectura que el baseline). |
| `tests/test_web_export.py` | El ONNX reconstruye igual que PyTorch, el umbral sale de val, `preprocessing.json` está sincronizado con `config.py`, y el detector rechaza registros de test. |
| `tests/test_web_dsp.py` | Corre `dsp.js` con Node y lo compara con scipy y numpy. Si no hay Node, se omite (en GitHub Actions sí hay). |

Dependencia nueva: `onnx==1.17.0` en `requirements.txt` (aprobada), para verificar la exportación.

### Cómo se verificó

- **ONNX contra PyTorch:** diferencia máxima de 2,4e-6 en la reconstrucción. El ONNX solo usa
  operadores básicos: el BatchNorm queda dentro de las Conv y no hay `Resize`.
- **JavaScript contra Python:** el filtro coincide con `scipy.signal.sosfiltfilt` con un error menor
  a 1e-9. Las ventanas son idénticas y el z-score coincide a 1e-5.
- **De punta a punta:** con el ECG de ejemplo, onnxruntime-web en Node dio el mismo error por
  latido que `ecg.score` (diferencia máxima de 1,2e-7) y las mismas 72 decisiones.
- **En navegador:** Brave sin interfaz, con la CSP de `vercel.json` activa, sin errores de consola
  y sin desplazamiento horizontal. Se probaron 1440, 1000 y 390 px de ancho e impresión. También
  las interacciones: detector sin anotaciones, siguiente atípico y su contador, duración visible,
  arrastre del minimapa, tooltip fijo del latido, orden, buscador e interruptor de la tabla, quitar
  archivos con la ✕ y la pastilla de demostración.
- **Caso genérico:** una sola columna en mV a 250 Hz, sin anotaciones. Se remuestreó, el detector
  encontró los 72 latidos y salieron los mismos 14 atípicos.
- `pytest -q`: 53 aprobadas y 1 omitida (GPU). `ruff check .`: sin errores.

---

## Cambiar el modelo publicado

El modelo publicado es el cuello de 8 (D-024), exportado el 13 de diciembre de 2026. `runs/` no se
sube a git (regla 2), así que para exportar otro run hay que tener su carpeta en `runs/`:

1. Tener `runs/<run_id>/` completo (`config.yaml`, `model.pt`, `meta.json`) y su
   `results/<run_id>__val.json`, de donde sale el umbral.
2. Exportar:
   ```bash
   python -m scripts.export_web_model --run runs/<run_id>
   ```
3. `pytest -q` (revisa que `web/model/` sea coherente) y hacer commit de `web/model/`. La ficha del
   modelo y las métricas de la herramienta se actualizan solas desde `model.json`.

El `model.pt` no se sube a git: solo se publica `model.onnx`. `--demo` entrena y exporta el modelo
de demostración con latidos sintéticos (la página lo avisa con una franja roja).

## Desplegar en Vercel

La carpeta `web/` es un sitio estático: no hay build ni funciones de servidor. PyTorch no cabría en
una función de Vercel (límite de unos 250 MB), por eso la inferencia corre en el navegador.

1. En vercel.com: **Add New → Project** e importar el repositorio de GitHub.
2. **Root Directory: `web`** (importante: así Vercel no intenta instalar los paquetes de Python del
   repositorio). Framework Preset: **Other**. Build e Install quedan vacíos (`vercel.json` ya lo
   indica).
3. **Deploy.** Cada push a `main` vuelve a desplegar.

Con la CLI, desde `web/`: `npx vercel` para una vista previa y `npx vercel --prod` para producción.

Al terminar, revisar que `https://<proyecto>.vercel.app/herramienta.html?ejemplo` muestre el análisis del ECG de
ejemplo.

---

## Qué falta por hacer

**Antes de mostrárselo a médicos**
- [x] **Conectar el modelo real:** el cuello de 8 de D-024, desde el 13 de diciembre de 2026.
- [ ] **Validar el detector de picos R con MIT-BIH:** `python -m scripts.validate_r_detector`
      (requiere `data/raw/` y Node). Solo se probó con el ECG sintético. Lo esperable en la
      literatura es Se y +P por encima de 99 %. Si da menos, ajustarlo o pedir siempre anotaciones.
- [ ] **Hacer el despliegue en Vercel** (requiere la cuenta del equipo). Nadie lo ha hecho todavía.
- [ ] Revisar con alguien del área de la salud los textos de la página, sobre todo las
      limitaciones y la palabra “atípico”.

**Del proyecto, encontradas en la revisión**
- [ ] El modelo solo se ha medido en val. `src/ecg/evaluate/final_test.py` todavía no existe, así
      que no hay métricas en el conjunto de test (DS2) para mostrar.
- [ ] `src/ecg/data/` sigue vacío: C1 se genera desde el notebook (D-019 pendiente).
- [ ] Agregar `web/` y los scripts nuevos a `.github/CODEOWNERS`.

**Mejoras posibles**
- Hospedar onnxruntime-web en `web/vendor/` en vez del CDN (unos 10 MB en git), para redes
  hospitalarias que bloqueen jsDelivr.
- Leer directamente archivos `.dat`/`.hea` de PhysioNet, o EDF.
- Usar también `rr_prev` y `rr_next` en la decisión: hoy solo se mira la forma del latido, y una
  extrasístole supraventricular con QRS normal pasa por normal.

## Limitaciones que la página explica al médico

- Por construcción, cerca de 1 de cada 20 latidos normales queda por encima del umbral (el umbral
  es el percentil 95 de los N de val, D-010).
- La sensibilidad en val es del 77 %: cerca de 1 de cada 4 latidos anómalos no se marca, y un
  resultado sin atípicos no descarta una arritmia.
- “Atípico” no es un diagnóstico. El modelo no distingue tipos de arritmia, ni evalúa ritmo,
  intervalos o el segmento ST.
- Solo se entrenó con MLII a 360 Hz y 18 registros de MIT-BIH.
