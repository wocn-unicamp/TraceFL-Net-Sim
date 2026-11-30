# leaf-sync/plots: scripts de análisis del artículo JISA (revisión R2)

Los scripts están numerados en el **orden en que se ejecutan**. Sus nombres dicen qué hace cada uno y **no dependen del número de figura o tabla del artículo**, que puede cambiar entre versiones. La columna "En el artículo" de la tabla de abajo usa la numeración de la versión R2; tómala solo como referencia.

## Ejecución

```bash
cd ~/github/TraceFL-Net-Sim/leaf-sync/plots
./0_run_all.sh                      # todo, Monte Carlo con 10^6 réplicas (como en el artículo)
MC_N=200000 ./0_run_all.sh          # prueba rápida
SKIP_FITS=1 ./0_run_all.sh          # no repite los ajustes 1 y 2 (~20 min); usa params/
```

Cada paso se puede ejecutar también por separado, por ejemplo `python3 3_plot_demand_cdfs.py`. Los pasos 3 a 8 leen los modelos que escriben los pasos 1 y 2 en `params/`, así que el 1 y el 2 tienen que haberse ejecutado al menos una vez. El log de `0_run_all.sh` queda en `logs/run_all_<fecha>.log`.

## Qué hace cada script y qué produce

| # | Script | Qué hace | Lee | Produce | En el artículo (R2) |
|---|---|---|---|---|---|
| 0 | `0_run_all.sh` | Ejecuta los pasos 1 a 8 en orden y guarda un log | — | `logs/run_all_<fecha>.log` | — |
| 1 | `1_fit_lstm_lognormal.py` | Ajusta una log-normal desplazada a la demanda de FLOP por ronda del LSTM, para cada fracción de mini-batch β | `traces/sys/sys_metrics_shakespeare_*_c_20_*` | `params/lstm_beta_<β>.json`, `tables/lstm_lognormal_fit.csv` | Tabla 2 |
| 2 | `2_fit_cnn_lognormal_mixture.py` | Ajusta una mezcla de 3 log-normales desplazadas a la demanda del CNN, para cada β (~3 min por β) | `traces/sys/sys_metrics_femnist_fedavg_c_50_e_1.csv` y `..._minibatch_c_20_mb_<β>.csv` | `params/cnn_beta_<β>.json`, `tables/cnn_mixture_fit.csv`, `figures/paper/fit_validation/cnn_beta_<β>.png` | Tabla 3 |
| 3 | `3_plot_demand_cdfs.py` | Compara la CDF empírica de la demanda con la CDF del modelo truncado en U, para todos los β | `params/` y trazas | `figures/paper/lstm_demand_cdf.png`, `figures/paper/cnn_demand_cdf.png` | Figs. 5 y 7 |
| 4 | `4_plot_cnn_mixture_components.py` | Muestra la distribución empírica del CNN (β = 1.0) y las tres componentes de la mezcla, numeradas por μ creciente como en la Tabla 3 | `params/cnn_beta_1.0.json` y traza | `figures/paper/cnn_demand_empirical.png`, `figures/paper/cnn_demand_mixture.png` | Fig. 6 |
| 5 | `5_plot_accuracy_vs_rounds.py` | Dibuja la exactitud de test frente a las rondas, variando el número de clientes y el mini-batch, con una línea en la exactitud objetivo | `stat_metrics_*.csv` (ver "Origen de los datos") | `figures/paper/cnn_fedavg_clients.png`, `cnn_minibatch_c20.png`, `cnn_minibatch_c30.png`, `lstm_fedavg_clients.png`, `lstm_minibatch_c10.png` | Figs. 9 y 10 |
| 6 | `6_monte_carlo_capacity_profiles.py` | Monte Carlo del CNN (β = 1.0, 20 clientes) para cada perfil de capacidad: capacidad efectiva, tiempo de cómputo de los clientes y carga ofrecida | `params/cnn_beta_1.0.json` | `figures/paper/monte_carlo/{capacity,time,load}_<perfil>.png`, `tables/monte_carlo_summary.csv` | Figs. 16–19 (perfiles dirac, bimodal, gaussian y lognormal) |
| 7 | `7_rounds_time_load_to_target.py` | Para **todas** las configuraciones de las Figs. 9 y 10 (las que no llegan al objetivo salen con «--» y su exactitud final), calcula las rondas necesarias para la exactitud objetivo, la duración media de ronda, el tiempo total y la carga ofrecida media. Con `--trunc-rule` hace la sensibilidad al truncamiento | `stat_metrics_*.csv` y `params/` | `tables/cnn_rounds_time_load.csv`, `tables/lstm_rounds_time_load.csv`, `tables/rounds_time_load.md`, `tables/rounds_time_load_tables.tex` (filas LaTeX de las dos tablas) y las variantes `_clip` y `_no_truncation` | Tablas 5 y 6 |
| 8 | `8_check_consistency.py` | Comprueba que estén todos los modelos, que el Monte Carlo use Amdahl, y que el perfil bimodal del paso 6 y la fila de 20 clientes y β = 1.0 de la tabla del CNN den la misma duración de ronda y la misma carga. También imprime los valores que cita el texto | `params/` y `tables/` | Pantalla; termina con error si algo falla | Punto 2 del revisor |
| — | `fl_common.py` | Módulo compartido; no se ejecuta solo. Contiene las rutas, los tamaños de modelo, las distribuciones, el muestreo con truncamiento, los perfiles de capacidad y la ley de Amdahl | — | — | — |

`fl_common.py` no lleva número porque Python no puede importar un módulo cuyo nombre empieza por un dígito.

## Opciones principales

- **`2_fit_cnn_lognormal_mixture.py`:**
  - `--betas 1.0 0.9` ajusta solo los β indicados. Ojo: la tabla `cnn_mixture_fit.csv` se reescribe solo con esos β.
  - `--upper-rule q984` usa la regla antigua de U (cuantil del 98.4 % del modelo).
- **`3_plot_demand_cdfs.py`:** `--untruncated` dibuja la CDF del modelo sin truncar.
- **`4_plot_cnn_mixture_components.py`:** `--beta`, `--n` (muestras del modelo) y `--seed`.
- **`5_plot_accuracy_vs_rounds.py`:**
  - `--stat-dir DIR` usa otra carpeta de resultados de exactitud.
  - `--no-target-line` quita la línea de la exactitud objetivo.
  - `--cnn-target` y `--lstm-target` cambian la línea punteada (por defecto, `fl_common.TARGETS`).
- **`6_monte_carlo_capacity_profiles.py`:**
  - `--n` réplicas; por defecto 10^6.
  - `--clients 20`, `--beta 1.0`.
  - `--profiles dirac bimodal ...`; por defecto, los 7 perfiles. El artículo usa 4.
  - `--no-amdahl` usa capacidades de un solo núcleo.
  - `--bin-s` y `--t-max` cambian el ancho de los intervalos de carga y el límite del eje de tiempo.
  - Semillas: `--seed-flops 123` y `--seed-caps 456`.
- **`7_rounds_time_load_to_target.py`:**
  - `--n` réplicas; por defecto 10^6, igual que en el artículo.
  - `--profile bimodal`, `--seed 2026`.
  - `--cnn-target` y `--lstm-target`: exactitud objetivo de las Tablas 5 y 6 (por defecto, `fl_common.TARGETS`: 65 % y 45 %).
  - Escribe las Tablas 5 y 6 **completas** en LaTeX (leyenda, cabecera, filas y nota) en `tables/rounds_time_load_tables.tex`.
  - CNN: `--cnn-clients 3 5 10 20 30 50`, `--cnn-minibatch-clients 20`, `--cnn-minibatch-betas 0.9 0.8 0.6 0.5 0.4 0.2` y `--cnn-max-round 500` (curvas de la Fig. 9).
  - LSTM: `--lstm-clients 3 4 5 8 10 20`, `--lstm-minibatch-clients 10`, `--lstm-minibatch-betas 0.9 0.8 0.6 0.5 0.4 0.2` y `--lstm-max-round 50` (curvas de la Fig. 10).
  - `--stat-dir`.
  - `--trunc-rule {reject,clip,none}` y `--suffix`.
  - `--no-amdahl`.

## Decisiones metodológicas (revisión R2)

- **Truncamiento superior (punto 3 del revisor).**
  - U es el **máximo observado** de la demanda en la traza ajustada, para las dos aplicaciones.
  - Las muestras mayores que U se **rechazan y se vuelven a muestrear**. Es decir, siguen la ley truncada X | X ≤ U, con CDF F(x)/F(U).
  - Las tablas de ajuste dan el KS del modelo sin truncar y el del truncado.
  - Las variantes `_clip` y `_no_truncation` del paso 7 son el análisis de sensibilidad.
- **Ajuste del LSTM (paso 1):** máxima verosimilitud conjunta de 3 parámetros (`scipy.stats.lognorm.fit`). Reproduce exactamente la Tabla 2 publicada.
- **Ajuste del CNN (paso 2):**
  - Primero, una rejilla de 60 desplazamientos.
  - Para cada desplazamiento, una mezcla gaussiana de 3 componentes en el espacio logarítmico (`n_init=25`, `reg_covar=1e-3`), descartando componentes con σ < 0.02.
  - Se elige el desplazamiento que minimiza una pérdida compuesta sobre la CDF.
  - Los archivos `sys_metrics` de LEAF **no tienen cabecera**.
- **Exactitud objetivo:** 65 % para el CNN y **45 %** para el LSTM (antes 40 %; cambio del 25/11/2026). Está en un solo sitio, `fl_common.TARGETS`, que usan la línea punteada de las Figs. 9 y 10 (paso 5) y las Tablas 5 y 6 (paso 7).
- **Duración media de ronda** (pasos 6 y 7): E[max_i X_i / (C_i S_d)], es decir, el tiempo esperado del cliente más lento de una ronda síncrona.
  - Usa el perfil bimodal, el mismo de la simulación de red.
  - **Es solo cómputo: no incluye el retardo de comunicación.**
  - El percentil 99.9 de los tiempos de los clientes solo se usa como extremo de los histogramas.
- **Amdahl en el Monte Carlo:** capacidad efectiva = capacidad base × S_d.
  - Con 4 núcleos: p = 0.95 → S = 3.478 (CNN) y p = 0.4 → S = 1.429 (LSTM).
  - La capacidad base es bimodal: N(0.5, 0.12²) y N(1.5, 0.12²) GFLOP/s, recortada a [0.20, 1.80]. Es la misma que en `traces/convert_flops_to_trace.py`.
- **Carga ofrecida media:** clientes × tamaño de la actualización × 8 / duración media de ronda. Es la misma definición en las figuras y en las tablas.
- **Tamaño de la actualización** (columna `bytes_written` de las trazas):
  - CNN: 26,414,840 B, que son 26.41 MB, 6,603,710 parámetros y 62 clases.
  - LSTM: 3,271,488 B, que son 3.27 MB y 817,872 parámetros.
- **Limpieza de datos:** `sys_metrics_femnist_minibatch_c_20_mb_0.9.csv` trae 10 filas de Shakespeare en la ronda 1. `fl_common.load_flops` las descarta y avisa.

## Origen de los datos

- **Demanda de cómputo y tamaño de la actualización:** `traces/sys/`. Son las trazas de LEAF con selección aleatoria de clientes, las mismas que usa la simulación de red.
- **Exactitud (pasos 5 y 7):** los archivos `stat_metrics_*.csv` se buscan en este orden, y se usa el primero que aparece:
  1. `../results_backup/stat`
  2. `../results/stat`
  3. `../../traces/stat`

  Cada script imprime el archivo que usó. Las Figs. 9–10 y las Tablas 5–6 del artículo usan `results_backup/stat`, que es un conjunto fijo de clientes. La exactitud del CNN se evalúa cada 20 rondas y la del LSTM cada 2.

## Carpetas

| Carpeta | Contenido |
|---|---|
| `params/` | Modelos ajustados (JSON). Los escriben los pasos 1 y 2 y los leen todos los demás |
| `tables/` | Tablas en CSV y Markdown |
| `figures/paper/` | Figuras del artículo; las del Monte Carlo están en `monte_carlo/` y la validación de los ajustes en `fit_validation/` |
| `logs/` | Registros de ejecución |
| `backup_18_11_26/` | Scripts antiguos, anteriores a la reorganización del 18/11/2026 |
| `backup_24_11_26/` | Versiones anteriores a la renumeración del 24/11/2026: scripts, parches y figuras antiguas. Su `README.md` explica qué hay en cada subcarpeta |

## Correspondencia con Overleaf

| Archivo generado | Dónde va en Overleaf |
|---|---|
| `figures/paper/monte_carlo/{capacity,time,load}_{dirac,bimodal,gaussian,lognormal}.png` | `Figures/Monte_carlo2/`, con el mismo nombre |
| `figures/paper/cnn_fedavg_clients.png`, `cnn_minibatch_c20.png`, `lstm_fedavg_clients.png`, `lstm_minibatch_c10.png` | `Figures/acc/`, con el mismo nombre |
| `figures/paper/lstm_demand_cdf.png`, `cnn_demand_cdf.png`, `cnn_demand_empirical.png`, `cnn_demand_mixture.png` | Figuras de la Sección 4; la ruta está en el `.tex` de esa sección |

Las figuras de la simulación de red (capacidades efectivas, CDF de los clientes y tiempo total de entrenamiento) no salen de esta carpeta, sino de los scripts de `traces/`.

## Nombres anteriores (antes del 24/11/2026)

| Antes | Ahora |
|---|---|
| `tab02_fit_lstm_lognormal.py` | `1_fit_lstm_lognormal.py` |
| `tab03_fit_cnn_mixture.py` | `2_fit_cnn_lognormal_mixture.py` |
| `fig05_07_demand_cdfs.py` | `3_plot_demand_cdfs.py` |
| `fig06_cnn_mixture_components.py` | `4_plot_cnn_mixture_components.py` |
| `fig09_10_accuracy_vs_rounds.py` | `5_plot_accuracy_vs_rounds.py` |
| `fig16_19_monte_carlo_time_load.py` | `6_monte_carlo_capacity_profiles.py` |
| `tab05_06_rounds_time_load.py` | `7_rounds_time_load_to_target.py` |
| `run_all.sh` | `0_run_all.sh` (ahora también ejecuta el paso 7 con 10^6 réplicas y el paso 8) |
| — | `8_check_consistency.py` (nuevo) |
| `tables/table2_lstm.csv` | `tables/lstm_lognormal_fit.csv` |
| `tables/table3_cnn.csv` | `tables/cnn_mixture_fit.csv` |
| `tables/table5_cnn*.csv` | `tables/cnn_rounds_time_load*.csv` |
| `tables/table6_lstm*.csv` | `tables/lstm_rounds_time_load*.csv` |
| `tables/tables_5_6*.md` | `tables/rounds_time_load*.md` |
| `figures/paper/fig05_lstm_demand_cdf.png` | `figures/paper/lstm_demand_cdf.png` |
| `figures/paper/fig06a_cnn_demand_empirical.png` | `figures/paper/cnn_demand_empirical.png` |
| `figures/paper/fig06b_cnn_demand_mixture.png` | `figures/paper/cnn_demand_mixture.png` |
| `figures/paper/fig07_cnn_demand_cdf.png` | `figures/paper/cnn_demand_cdf.png` |
| `figures/paper/fig16_19/` | `figures/paper/monte_carlo/` |
