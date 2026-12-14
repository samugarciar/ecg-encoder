# Registro de Decisiones de Arquitectura y Metodología (ADR)

Este documento registra las decisiones metodológicas y técnicas tomadas en el proyecto, su justificación y las alternativas evaluadas.

---

### D-001: MIT-BIH en CSV en vez de ECG5000
- **Decisión**: Utilizar la base de datos MIT-BIH Arrhythmia Database (en formato CSV con anotaciones) como fuente principal.
- **Por qué**: Es un dataset multi-paciente (48 grabaciones de 30 minutos), anotado manualmente por cardiólogos y con los picos R ya localizados y validados clínicamente. Permite evaluar la generalización real entre sujetos.
- **Alternativa descartada**: ECG5000 (UCR Archive), descartado porque proviene de un único paciente (grabación chf07 de BIDMC-CHFDB) y fue etiquetado automáticamente sin validación clínica manual, lo que imposibilita validar generalización inter-paciente.

---

### D-002: Excluir registros con marcapasos (102, 104, 107, 217)
- **Decisión**: Excluir los registros 102, 104, 107 y 217 del conjunto de estudio.
- **Por qué**: Estándar AAMI EC57. Estos registros corresponden a pacientes con marcapasos artificiales, cuyas espigas de estimulación introducen artefactos morfológicos atípicos ajenos a la fisiología intrínseca del corazón.
- **Alternativa descartada**: Incluir todos los 48 registros, lo cual distorsionaría la reconstrucción morfológica estándar.

---

### D-003: Split inter-paciente DS1/DS2 (de Chazal et al., 2004)
- **Decisión**: Dividir los 44 registros válidos siguiendo la partición inter-paciente canónica de Chazal (DS1 y DS2). Para validación interna de DS1 se asignan los registros `[116, 119, 209, 223]`, dejando 18 registros en entrenamiento y 22 en test (DS2). Nota: 201 (train) y 202 (test) corresponden al mismo paciente; se mantiene la partición original para comparar con la literatura (ver D-013).
- **Por qué**: Evitar el error metodológico más común en ECG: dividir por latidos (intra-paciente). La morfología cardíaca es paciente-específica; evaluar en pacientes nunca vistos es la única prueba real de generalización.
- **Alternativa descartada**: Validación cruzada aleatoria por latidos (infla métricas de forma artificial por fuga de información de morfología del mismo sujeto).

---

### D-004: Utilización exclusiva de la derivación MLII
- **Decisión**: Utilizar únicamente la derivación de derivación modificada II (MLII) para la extracción y reconstrucción de latidos.
- **Por qué**: Es la única derivación presente de manera homogénea y continua a lo largo de los 44 registros seleccionados de la base de datos.
- **Alternativa descartada**: Utilizar derivaciones mixtas (V1, V2, V4, V5), lo que generaría inconsistencias en canales ausentes en varios registros.

---

### D-005: Definición de normalidad (Normal = solo 'N') y reporte de vista AAMI
- **Decisión**: Para el objetivo del autoencoder, se etiquetan como normales (`label = 0`) estrictamente los latidos con símbolo `'N'`. Latidos como `L` (bloqueo de rama izquierda), `R` (bloqueo de rama derecha), `e` y `j` se tratan como anomalías (`label = 1`). En la evaluación se incluye adicionalmente la `aami_view` (donde `N, L, R, e, j` se consideran normales) para contrastar con la literatura.
- **Por qué**: Desde la perspectiva no supervisada de reconstrucción, una alteración en la conducción intraventricular (`L`, `R`) altera la morfología de activación ventricular respecto al latido sinusal típico `N`. Ofrecer ambas métricas permite rigor interno y comparabilidad externa.
- **Alternativa descartada**: Mezclar `L` y `R` en el entrenamiento de normales, lo que debilitaría la capacidad del modelo de especializarse en la forma sinusal estricta.

---

### D-006: Ventana de 256 muestras centrada asimétricamente en el pico R [r-90, r+166)
- **Decisión**: Extraer segmentos de 256 muestras tomando 90 muestras previas al pico R y 166 muestras posteriores a 360 Hz (~711 ms).
- **Por qué**: Esta ventana cubre holgadamente desde la onda P hasta el final de la onda T para ritmos típicos a taquicárdicos, y 256 es potencia de 2, óptima para convoluciones y reducciones sucesivas de dimensionalidad en Conv1D.
- **Alternativa descartada**: Ventanas simétricas (ej. 128 antes y 128 después) que cortan la onda T prematuramente o ventanas no potencias de 2 que complican el padding en arquitecturas convolucionales.

---

### D-007: Filtrado Butterworth orden 3 (0.5–40 Hz) con fase cero sobre el registro continuo
- **Decisión**: Aplicar filtro pasa banda Butterworth de orden 3 entre 0.5 Hz y 40.0 Hz usando filtrado bidireccional de fase cero (`sosfiltfilt`) directamente sobre la señal continua completa del registro antes de segmentar.
- **Por qué**: Elimina la deriva de la línea base (respiración, <0.5 Hz) y la interferencia de la red eléctrica / ruido muscular (>40 Hz) sin introducir distorsiones de fase ni artefactos de borde en los latidos individuales.
- **Alternativa descartada**: Filtrar latidos ya recortados (genera artefactos transitorios severos en los extremos de cada latido).

---

### D-008: Normalización z-score por latido individual
- **Decisión**: Aplicar estandarización z-score `(x - mean) / std` de forma independiente a cada segmento de latido recortado.
- **Por qué**: Neutraliza variaciones de impedancia de contacto del electrodo y escala de amplitud entre pacientes, forzando al modelo a aprender características puramente morfológicas. Queda pendiente el experimento contrastando con señal sin normalizar.
- **Alternativa descartada**: Escalado Min-Max global, susceptible a picos de artefactos transitorios que comprimen el rango dinámico del QRS.

---

### D-009: Arquitectura base Autoencoder Conv1D con cuello de botella latente de dimensión 32
- **Decisión**: Utilizar una red neuronal autoencoder completamente convolucional 1D con compresión a dimensión 32 como baseline.
- **Por qué**: Las convoluciones 1D capturan correlaciones locales de forma más eficiente y con órdenes de magnitud menor tiempo de entrenamiento que arquitecturas recurrentes (LSTM/GRU). Para latidos individuales segmentados de longitud fija, no se requiere recurrencia de largo alcance.
- **Alternativa descartada**: LSTM Autoencoder (más lento de entrenar, mayor varianza en convergencia y sin ventaja empírica en segmentos cortos).

---

### D-010: Selección de umbral de anomalía sobre el percentil 95 en validación
- **Decisión**: Determinar el umbral de anomalía mediante el percentil 95 del error de reconstrucción obtenido en los latidos normales del conjunto de validación (`DS1_VAL`). El split de test (`DS2_TEST`) nunca interviene en la selección del umbral.
- **Por qué**: Fija una tasa de falsos positivos controlada a priori (~5%) sobre datos no vistos en entrenamiento pero pertenecientes al split de desarrollo, respetando el aislamiento estricto de test.
- **Alternativa descartada**: Optimizar el umbral buscando maximizar F1 en test (constituye data snooping / fuga metodológica inaceptable).

---

### D-011: Framework de Deep Learning en PyTorch
- **Decisión**: Desarrollar los modelos y el bucle de entrenamiento en PyTorch (2.5+).
- **Por qué**: Control explícito del flujo computacional, reproducibilidad mediante fijación de semillas deterministas y amplia adopción académica.
- **Alternativa descartada**: TensorFlow/Keras o implementaciones manuales desde cero.

---

### D-012: Evaluación única sobre DS2 con modelo congelado
- **Decisión**: El conjunto `DS2_TEST` permanece intocado durante todo el proceso de ingeniería, ajuste de hiperparámetros y selección de umbrales. Solo se ejecuta una vez al final por la persona designada como guardiana del test, con el modelo y pesos congelados (`models/frozen/`).
- **Por qué**: Blindar el experimento contra sobreajuste al conjunto de prueba y garantizar la validez científica del reporte final.
- **Alternativa descartada**: Evaluar repetidamente sobre test para tomar decisiones de diseño o detener el entrenamiento.

---

### D-013: Mantener la partición de de Chazal con 201 en train y 202 en test
- **Decisión** (13 oct 2026): Se mantiene la partición de de Chazal et al. (2004) tal cual: el registro 201 queda en `DS1_TRAIN` y el 202 en `DS2_TEST`, aunque ambos provienen del mismo paciente.
- **Por qué**: Permite comparar directamente con la literatura que usa la partición DS1/DS2. Mover o excluir uno de los dos registros rompería esa comparabilidad.
- **Limitación**: Queda una posible fuga de morfología paciente-específica entre train y test a través de este par. Se documenta como limitación del estudio, y se sugiere a Evaluación reportar las métricas de DS2 con y sin el registro 202.
- **Alternativa descartada**: Pasar 201 a test o 202 a train (o excluir uno de los dos). Elimina la fuga, pero los resultados dejan de ser comparables con los trabajos que usan la partición estándar.

---

### D-014: Solo los 15 símbolos de `AAMI_MAP` son latidos
- **Decisión** (16 oct 2026): Entran a C1 únicamente las anotaciones con uno de los 15 símbolos de `config.AAMI_MAP` (`N L R e j A a J S V E F / f Q`). Quedan fuera las 3 153 anotaciones que no son latidos: `+` (1 291, cambios de ritmo), `~` (616, calidad de señal), `!` (472, ondas de aleteo ventricular, todas en el 207), `"` (437, comentarios), `x` (193, ondas P no conducidas), `|` (132, artefactos), `[` y `]` (6 y 6, inicio y fin de fibrilación ventricular).
- **Por qué**: Es la práctica estándar con AAMI EC57 y permite comparar los conteos con la literatura. Ninguna de las anotaciones excluidas es un complejo QRS clasificable.
- **Alternativa descartada**: Contar las ondas `!` del 207 como latidos ventriculares. Son ondas de aleteo, no QRS individuales, y no tienen clase AAMI.

---

### D-015: `config.py` es la única fuente de parámetros de datos y splits
- **Decisión** (16 oct 2026): `src/ecg/config.py` es la única fuente de los parámetros de señal (fs, conversor A/D, derivación), de ventana, de filtro y de los splits. Se elimina `configs/data.yaml`, que repetía esos valores y no lo leía ningún módulo. `configs/` queda para los hiperparámetros de entrenamiento (regla 8).
- **Por qué**: Dos copias terminan desincronizándose. La regla 5 reserva los splits para `config.py`, que además los valida al importar. La ventana y el filtro no son hiperparámetros que se ajusten: forman parte del contrato C1 y quedan registrados en `meta.json`.
- **Alternativas descartadas**: Que `config.py` lea los parámetros desde el YAML (cambia un módulo compartido sin necesidad), o quitar solo los splits del YAML (deja fs, ventana y filtro duplicados).

---

### D-016: `mlii_noisy` se marca si cualquier muestra de la ventana cae en un tramo ruidoso
- **Decisión** (16 oct 2026): `mlii_noisy = True` si alguna muestra de la ventana `[r-90, r+166)` cae en un tramo con MLII marcada como ruidosa. Los tramos se leen de las marcas `~` como un interruptor: cada marca fija el estado hasta la siguiente. El subtipo es un campo de bits (bit 0 = señal 0, bit 1 = señal 1); MLII es la señal 0 en todos los registros salvo el 114, donde es la 1. El subtipo `-1` (8 casos) tiene todos los bits encendidos y cuenta como ruidoso.
- **Por qué**: El autoencoder recibe la ventana completa, no solo el pico R. Un latido cuya ventana toca un tramo ruidoso tiene la entrada contaminada, así que este es el criterio más conservador para las métricas `clean_only`.
- **Alternativa descartada**: Mirar solo la muestra del R. Es más simple, pero deja como limpios los latidos cuyo inicio o final cae en un tramo ruidoso. Antes de descartar bordes, el criterio de ventana marca 908 / 46 / 1 076 latidos (train/val/test) y el del R, 852 / 41 / 1 002.

---

### D-017: El RR se calcula entre latidos AAMI consecutivos, antes de descartar bordes
- **Decisión** (16 oct 2026): `rr_prev` y `rr_next` se calculan registro por registro, entre latidos consecutivos con símbolo en `AAMI_MAP`, **antes** de descartar los 39 latidos cuya ventana no cabe en el registro. Solo el primer latido de cada registro tiene `rr_prev = NaN` y solo el último `rr_next = NaN`; si ese latido es de borde, se descarta junto con su `NaN`.
- **Por qué**: El RR es una propiedad fisiológica: los latidos de borde existieron aunque su ventana no quepa. Calcularlo después cambiaría el RR de 39 latidos, los vecinos de los bordes. En esta base todas las anotaciones de latido son los 15 símbolos AAMI, así que "solo latidos AAMI" y "todos los QRS" coinciden.
- **Limitación**: Los RR que cruzan episodios sin latidos anotados salen largos. En DS1 hay 22 latidos con `rr_prev` mayor de 2 s (registros 201, 207 y 208); el más largo, de 100 s, cruza el episodio de aleteo ventricular del 207 (minutos 25,7 a 27,3), marcado solo con ondas `!`.
- **Alternativa descartada**: Calcular el RR después de quitar los bordes.

---

### D-018: "Normal" es el símbolo `N` en cualquier ritmo
- **Decisión** (16 oct 2026): `label = 0` sigue siendo el símbolo `N`, sin mirar el ritmo anotado (D-005). C1 no guarda el ritmo.
- **Por qué**: Mantiene el contrato y la comparabilidad con la literatura, que define las clases por símbolo.
- **Limitación**: 4 336 de los 29 607 latidos `N` de train (14,6 %) ocurren en fibrilación auricular (201 y 203), flutter auricular (203) o preexcitación (230). El autoencoder aprende también esas formas como normales, lo que puede bajar su sensibilidad a latidos supraventriculares. Se reporta en el informe.
- **Alternativas descartadas por ahora**: Agregar una columna `rhythm` a C1 para que Modelo pruebe entrenar solo con `N` sinusales (cambio de contrato aditivo; se puede retomar con Modelo), o redefinir "normal" como `N` en ritmo sinusal (rompe D-005 y la comparación con la literatura).

---

### D-019: El pipeline de datos se documenta en un notebook y se implementa en `src/ecg/data/`
- **Decisión** (16 oct 2026): `notebooks/datos_mitbih_c1.ipynb` queda como el documento por etapas del pipeline (explicaciones, figuras y comprobaciones). El código definitivo pasa a `src/ecg/data/` (`records.py`, `filtering.py`, `segmentation.py`, `build.py`) con tests, y C1 se genera con `python -m ecg.data.build`. Cuando esos módulos existan, el notebook los importa en vez de definir sus propias funciones. Mientras tanto, el notebook genera C1.
- **Por qué**: El notebook sirve para explicar y para mirar los datos; los módulos se prueban en CI (regla 10) y dan al equipo un comando reproducible.
- **Alternativa descartada**: Dejar el notebook como generador oficial de C1, sin tests en CI ni un comando para el resto del equipo.

---

### D-020: Los latidos ruidosos quedan fuera del entrenamiento y de la detención temprana
- **Decisión** (22 oct 2026): El autoencoder se entrena solo con los latidos de train con `label == 0` y `mlii_noisy == False`: 28 893 de 29 596 (quedan fuera 703). La detención temprana (D-021) usa también solo los N limpios de val: 8 451 de 8 492. Los latidos ruidosos sí reciben su error en C2, para que Evaluación pueda medir con y sin ruido (`clean_only`).
- **Por qué**: El modelo debe aprender la forma de un latido normal limpio. Si entrena con ruido, aprende a reconstruirlo y se vuelve más tolerante con cualquier deformación, también con las anomalías.
- **Alternativa descartada**: Entrenar con todos los N de train. Son solo el 2,4 %, pero agregan variación que no es fisiológica.

---

### D-021: El entrenamiento se detiene por el error de los N limpios de val
- **Decisión** (22 oct 2026): Después de cada época se mide el MSE medio de los N limpios de val. Si no mejora durante `patience` épocas seguidas (10 en el baseline), el entrenamiento se detiene y se conservan los pesos de la mejor época. Máximo 100 épocas. Los valores están en `configs/train/*.yaml`.
- **Por qué**: Evita sobreajustar a los pacientes de train sin usar las anomalías de val para decidir nada; esas quedan intactas para Evaluación.
- **Limitación**: Los N de val sirven para detener el entrenamiento y también para fijar el umbral (D-010), así que su error puede salir levemente optimista. El efecto es pequeño, porque detener no ajusta pesos.
- **Alternativa descartada**: Elegir la época o el modelo por la AUC de val. Usa las anomalías para decidir y, con solo 4 pacientes, se sobreajusta fácil.

---

### D-022: Arquitectura base: Conv1D de cuatro niveles y cuello denso de 32
- **Decisión** (22 oct 2026): Concreta D-009.
  - Encoder: cuatro bloques (`Conv1d` con filtro de 7 y paso 2, `BatchNorm1d`, `ReLU`) con 16, 32, 64 y 128 canales, que llevan la ventana de 1×256 a 128×16.
  - Cuello: una capa densa de 2 048 a 32 valores.
  - Decoder: el camino inverso. Una capa densa de 32 a 2 048, tres bloques de interpolación lineal ×2 + `Conv1d` + `BatchNorm1d` + `ReLU`, y una última interpolación con una `Conv1d` a un canal, sin activación.
  - 284 961 parámetros. Pérdida MSE sobre el latido con z-score (D-008). Adam con tasa de aprendizaje 0,001, lotes de 256, semilla 42 y CPU. Todo en `configs/train/baseline.yaml`.
- **Por qué**: El cuello de 32 obliga al modelo a describir cada latido con pocos números, y como solo ve latidos normales, aprende a describir solo esos. Un latido anómalo se reconstruye como el normal más parecido y su error sube. El cuello es denso para que cada uno de los 32 valores resuma el latido entero. Cuatro filtros de 7 apilados abarcan 91 muestras (253 ms): un QRS completo y parte de la P o la T.
- **Alternativas descartadas**: Un cuello solo convolucional (128×16 = 2 048 valores, casi lo mismo que la entrada: podría copiar también las anomalías). Convoluciones transpuestas en el decoder (suelen dejar ondulaciones periódicas que el modelo tendría que aprender a cancelar). Filtros más grandes (más parámetros para el mismo alcance).

---

### D-023: Interfaz web estática con inferencia en el navegador
- **Decisión** (6 nov 2026): La interfaz para médicos (`web/`) es un sitio estático que se despliega en Vercel. El autoencoder se exporta a ONNX (`scripts/export_web_model.py`) y corre en el navegador con onnxruntime-web (WebAssembly). El navegador repite el pipeline de C1 y de `ecg.score`: mV, `sosfiltfilt` a 0,5–40 Hz, ventana `[r-90, r+166)`, normalización del run y MSE. El umbral es el de C3 del run (percentil 95 de los N de val, D-010). Los parámetros de señal se generan desde `config.py` en `web/model/preprocessing.json` (D-015), y una prueba falla si quedan desincronizados. Si el archivo no trae anotaciones, los R se ubican con un detector tipo Pan-Tompkins (`web/js/dsp.js`), y la página advierte que no está validado.
- **Por qué**: PyTorch no cabe en una función de Vercel (unos 250 MB). El ONNX pesa 1,2 MB. Además, la señal del paciente nunca sale de su equipo. Las pruebas comparan el JavaScript con scipy y numpy, y el ONNX con PyTorch, para que la interfaz decida igual que el pipeline evaluado.
- **Limitación**: El detector de R no se ha medido contra MIT-BIH (`scripts/validate_r_detector.py`, solo DS1). La interfaz muestra métricas de val, no de test. Mientras no se exporte un run real, se publica un modelo de demostración entrenado con latidos sintéticos (`configs/train/demo_web.yaml`), y la página lo advierte.
- **Alternativas descartadas**: Una función de Vercel con PyTorch (excede el tamaño) o con la inferencia reescrita en numpy (los datos del paciente viajarían al servidor y habría que mantener dos implementaciones del modelo). Next.js (agrega build y dependencias npm sin que la interfaz lo necesite).

---

### D-024: El cuello de botella del modelo final es de 8 valores
- **Decisión** (13 dic 2026): El modelo final usa la arquitectura de D-022 con un cuello de 8 valores en vez de 32 (`configs/train/cuello8_mps.yaml`, 186 633 parámetros). El run de referencia es `20261213-1923_samugarciar_cuello8_mps`, y es el que se exporta a la web. El resto de D-022 no cambia.
- **Por qué**: Se entrenaron cuatro cuellos (32, 16, 8 y 4) en igualdad de condiciones: mismo equipo (MPS), semilla, datos y protocolo (D-020, D-021). La evidencia está en `notebooks/evaluacion_modelos.ipynb`; todas las cifras son de val.
  - El de 8 es el mejor en detección: AUC-ROC 0,920, AUC-PR 0,777 y sensibilidad 0,770 (V 0,80, S 0,75) con especificidad 0,95. El de 32 queda en 0,903, 0,693 y 0,550.
  - Generaliza mejor a pacientes nuevos: separa los anómalos casi igual en val que en train (17,1 contra 17,7 veces el error de los normales) y su peor paciente de val tiene AUC 0,906, contra 0,856 con 32.
  - No sobre-generaliza: su detección es estable en todas las épocas guardadas. Con 32 y 16, entrenar más enseña al modelo a reconstruir también lo anómalo, y la sensibilidad baja (con 32, de 0,68 en la época 10 a 0,55 en la época que elige D-021).
  - Reproduce un resultado independiente: el run `20261112-1216_jose_latente8_mps`, con la misma configuración, obtuvo AUC-ROC 0,925 y sensibilidad 0,770.
- **Limitación**: Val son 4 pacientes y la AUC varía ±0,02 entre épocas de un mismo run; las cifras para el informe salen de test, con la evaluación final. MPS no es reproducible bit a bit. Ningún cuello detecta los escapes auriculares (`e`) ni las fusiones (F), que por su forma se parecen a un latido normal. Con 32 y 16, la época que elige D-021 no es la que mejor detecta; D-021 se mantiene porque elegir por la AUC de val usaría sus anomalías.
- **Alternativas descartadas**: Cuello de 32 (D-022): detecta menos y empeora al entrenar más. Cuello de 16: empata con 32 dentro del ruido entre épocas. Cuello de 4: AUC-ROC 0,893; reconstruye mal a los normales de pacientes nuevos (4,2 veces el error de train, contra 3,2 con 8) y su peor paciente baja a 0,774.
