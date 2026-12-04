# ProyectoAA: estimación de clorofila-a en cuerpos de agua de Uruguay

Estimación de la concentración de clorofila-a (Chl-a) a partir de imágenes **Sentinel-2/MSI** corregidas atmosféricamente con **ACOLITE** y de variables meteorológicas de estaciones **INIA**, mediante modelos de regresión sobre `log10(Chl-a)` (**Random Forest** y **Mixture Density Network**), con un modelo por tipo de cuerpo de agua: río, laguna, embalse y costero.

Los modelos elegidos se publican en:

- el dashboard de **[water-watch](https://git.utec.edu.uy/proyecto-ing-datos-eb/water-watch)** (pestaña *Inferencia Chl-a*);
- el CLI autocontenido [`tools/inferencia/`](tools/inferencia/README.md);
- el release [`artefactos-v1`](https://github.com/dimy20/ProyectoAA/releases/tag/artefactos-v1), con los modelos, las entradas de inferencia y la partición de entrenamiento/prueba.

Toma como referencia a Barreneche et al. (2023), que compara 88 esquemas (3 sensores × 3 correcciones atmosféricas × 17 algoritmos). Este proyecto sigue su enfoque (regresión de `log10(Chl-a)` y métricas de regresión y binarias con corte en 8 µg/L).

Sin embargo, fijamos un unico esquema (Sentinel-2 + ACOLITE) y comparamos RF y MDN con distintos grupos de variables espectrales y meteorológicas.

## Contenido

- [Resultados publicados](#resultados-publicados)
- [Inicio rápido](#inicio-rápido)
- [Datos](#datos)
- [Pipeline](#pipeline)
- [Modelado y evaluación](#modelado-y-evaluación)
- [Herramientas de línea de comandos](#herramientas-de-línea-de-comandos)
- [Reproducir desde cero](#reproducir-desde-cero)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Relación con water-watch](#relación-con-water-watch)
- [Decisiones metodológicas y limitaciones](#decisiones-metodológicas-y-limitaciones)
- [Créditos y licencias](#créditos-y-licencias)

## Resultados publicados

Mejor modelo de cada tipo de cuerpo de agua, elegido por MNR sobre validación (ver [Modelado y evaluación](#modelado-y-evaluación)). Todos predicen `log10(Chl-a)` con 16 variables: las medianas de B02–B07 y de seis índices espectrales, tres variables climáticas (48 h o 72 h) y la estación del año.

| Tipo | Modelo | Clima |
|---|---|---|
| Río | MDN + SMOTER | 72 h |
| Embalse | MDN + SMOTER | 48 h |
| Costero | Random Forest + SMOTER | 48 h |
| Laguna | Random Forest | 48 h |

Las métricas de validación y de prueba están en `notebooks/14_modelos/2_validacion/` (tablas 7 y 8) y `notebooks/14_modelos/3_prueba/` (tablas 9 y 10, figuras 12 y 13).

## Como empezar

Requisitos: Python 3.11 y [uv](https://docs.astral.sh/uv/).

```bash
git clone --recurse-submodules git@github.com:dimy20/ProyectoAA.git
cd ProyectoAA
uv sync
```

`--recurse-submodules` trae ACOLITE  y water-watch. 

Para la inferencia y los notebooks de modelado no hace falta ninguno de los dos: se puede clonar sin `--recurse-submodules`.

### Estimar Chl-a con los modelos publicados

1. Descargar modelos y datos pre-procesados del release:

```bash
gh release download artefactos-v1 -R dimy20/ProyectoAA
sha256sum -c SHA256SUMS.txt
unzip modelos.zip -d tools/inferencia/
```

2. Correr modelos

```bash
source .venv/bin/activate

python tools/inferencia/inferir_chla.py --tipo RIO \
  --entradas mediciones_clima_demo_full_sin_nulos.csv            # JSON a stdout

.venv/bin/python tools/inferencia/inferir_chla.py --tipo LAGUNA \
  --entradas mediciones_clima_demo_full_sin_nulos.csv --output pred.csv
```

Mas detalles en [`tools/inferencia/README.md`](tools/inferencia/README.md).

## Datos

### Fuentes

| Fuente | Qué aporta | Dónde se procesa |
|---|---|---|
| **OAN** | Mediciones de Chl-a de laboratorio en superficie (µg/L). | `notebooks/02.1_OAN/` |
| **GEMS** (GEMStat) | Mediciones de Chl-a (mg/L, se convierten a µg/L). Estaciones revisadas a mano sobre imágenes Sentinel-2. | `notebooks/01_observacion_puntos_GEMS/` |
| **CYA** (CyaRisk) | Mediciones adicionales desde 2017. | `notebooks/12_puntos_finales/01_seleccion_final.ipynb` |
| **Sentinel-2 L1C** | Imágenes del catálogo STAC de Copernicus Data Space (CDSE). | `core/matchups.py`, `core/cdse.py` |
| **INIA** | Temperatura máxima, mínima y precipitación diarias de cinco estaciones (La Estanzuela, Las Brujas, Salto Grande, Tacuarembó, Treinta y Tres). | `notebooks/09.1_datos_climaticos/` |

### Limpieza y selección

- OAN y GEMS se unifican en µg/L y se deduplican: misma estación, misma fecha y mismo valor (`notebooks/03_OAN_GEMS/`). Dos filas en la misma ubicación no son duplicados si tienen fechas distintas.
- Los valores censurados (`<LC`, `<LD`, `LD<X<LC`) **se descartan**; no se imputan.
- Las estaciones se agrupan por cercanía (clustering jerárquico, 10 km) en `notebooks/04_Regiones/` y `notebooks/12_puntos_finales/`. Los grupos principales son `LDS`, `RN-UPM1`, `RN-UPM2` y `RDP-MONTES`.

- El **tipo de cuerpo de agua** (río, laguna, embalse, costero) se asignó a mano punto por punto (`notebooks/12_puntos_finales/02_seleccion_grupos.ipynb`).

### Volumen

| Etapa | Filas |
|---|---|
| Matchups con escena Sentinel-2 (2017-01 a 2026-05) | 4429 |
| Con ventana utilizable y clima completo (dataset de modelado) | 2119 |
| Entrenamiento / prueba | 1738 / 381 |

Por tipo, en el dataset de modelado: embalse 782, laguna 747, costero 344, río 246.

## Pipeline

<p align="center">
  <img src="documentacion/img/pipeline.png" alt="Pipeline: datos de campo y matchups, imagen y features, modelado y publicación" width="520">
</p>

### Corrección atmosférica (ACOLITE)

`tools/ac/run_acolite.py` descarga cada producto L1C de CDSE una sola vez, agrupa los puntos de una escena,  recorta la escena alrededor de cada grupo con un margen de 0,15° y corre ACOLITE sobre cada recorte. Los productos `*_L2W.nc` se suben a AWS S3

Configuración final (`experiments/acolite/setting_final.yaml`): margen 0,15°, corrección residual de glint activada, resolución de 20 m y salida `rhow_*`. Las otras configuraciones de `experiments/acolite/` son experimentos comparados en `notebooks/09_acolite/` y `notebooks/11.1_exploracion/`.

La imagen Docker está publicada en Docker Hub: [`enzost4/proyecto-water-acolite`](https://hub.docker.com/repository/docker/enzost4/proyecto-water-acolite/general). Se construye con `Dockerfile.acolite`.

#### Ejemplo de como correr ACOLITE utilizando la imagen:

```bash
docker pull enzost4/proyecto-water-acolite
docker run --rm --env-file .env \
  -e ACOLITE_CONFIG_FILE=/datos/setting_final.yaml \
  -v "$PWD/datos:/datos" enzost4/proyecto-water-acolite \
  python tools/ac/run_acolite.py --scenes /datos/escenas.csv \
  --matchups /datos/matchups.geojson --prefix my_run
```

### Extracción de features

`tools/ac/extract_windows.py` y `core/ventanas.py`:

- Elige el píxel más cercano al punto; si está a más de 30 m, la fila queda `sin_resultado`.
- Toma una ventana de hasta 5×5 recortada en los bordes y usa los píxeles con `l2_flags == 0` y B02–B07 finitas, se consideran al menos 5 pixeles buenos.
- Calcula los índices por píxel y después mean, median, IQR y std de cada banda e índice.

| Índice | Fórmula (reflectancias `rhow`) |
|---|---|
| `ndci` | `(B05 - B04) / (B05 + B04)` |
| `tres_bandas` | `B07 * (0.1 * B04 - 0.1 * B05)` |
| `combinado` | `B05 * (B06 + B04) / B02` |
| `green_rededge` | `B03 / B06` |
| `green_red` | `B03 / B04` |
| `mci` | `B05 - (B04 + (B06 - B04) * ((705 - 665) / (740 - 665)))` |


### Meteorologicas

Cada punto toma la estación INIA más cercana. Por fecha de medición:

- `_48`: promedio de las temperaturas máxima y mínima del día y del anterior, y suma de la precipitación;
- `_72`: lo mismo sobre tres días.

Los días faltantes se completan con el promedio de los días vecinos.

## Modelado y evaluación

Todo está en `notebooks/14_modelos/`, con un notebook por combinación:

| Eje | Variantes |
|---|---|
| Modelo | Random Forest, MDN (PyTorch, `mdn_tabular.py`) |
| Sobremuestreo | sin, con SMOTER (`external/smogn`) |
| Variables | índices; índices + clima 48 h; índices + clima 72 h |
| Ámbito | un modelo por tipo de cuerpo; un modelo para todos |

- **Target:** se descartan las filas con `chla > 150` µg/L, se aplica un piso de 0,1 y se modela `log10(chla)`.
- **Variables:** las 12 medianas de bandas e índices. Las variantes con clima agregan las tres variables climáticas y la estación del año (one-hot); el modelo para todos agrega el tipo.
- **Hiperparámetros:** validación cruzada de 5 pliegues sobre el conjunto de entrenamiento (`GridSearchCV`, o `RandomizedSearchCV` con 150 iteraciones cuando hay SMOTER). SMOTER se aplica dentro del pipeline, solo al ajustar.
- **Validación:** 15 % aleatorio del entrenamiento, por tipo (`random_state=42`).
- **Selección:** por tipo, mayor MNR sobre validación; si hay empate, menor MAE (`notebooks/14_modelos/metricas.py`).
- **Prueba:** Para cada tipo, el test sale de un único grupo de estaciones (laguna → `LDS`, río → `RN-UPM1`, embalse → `RN-UPM2`, costero → `RDP-MONTES`).

## Desarrollamos distintas CLI tools:


| Módulo | Qué hace |
|---|---|
| `ac.run_acolite` | ACOLITE por recortes sobre escenas y matchups explícitos, con estado reanudable en S3. |
| `ac.extract_windows` | Ventanas sobre los L2W de S3 y CSV de features. |
| `inferencia/inferir_chla.py` | Inferencia de Chl-a desde un CSV de entradas (autocontenido; se ejecuta como script). |
| `data.data` | `archive`, `list` y `download` de checkpoints de `data/` en S3. |
| `data.export` | Exportaciones de MongoDB/PostgreSQL de water-watch. |
| `no_acolite.*`, `rfs.*`, `clima.inumet` | Deprecado, historico: Antes de considerar ACOLITE como corrector atmosferico |

## Estructura del repositorio

| Ruta | Contenido |
|---|---|
| `core/` | Funciones compartidas: S3, CDSE, matchups, lectura de L2W, ventanas, métricas. |
| `tools/` | CLIs (ver arriba). |
| `viz/` | Visualizaciones de estaciones, productos ACOLITE y métricas. |
| `experiments/` | Configuraciones de ACOLITE (YAML) y grillas históricas de RF (JSON). |
| `notebooks/` | Investigación, preparación de datos y modelado. |
| `documentacion/` | Contratos de datos y documentación de herramientas. |
| `tests/` | Tests de la extracción de ventanas. |
| `external/acolite` | Submódulo de ACOLITE. |
| `external/smogn` | Copia de smogn corregida para NumPy 2 / pandas 3 (ver `PARCHES.md`). |
| `water-watch` | Submódulo del dashboard. |
| `models/`, `bands/` | Código de la etapa 1 (clasificación), histórico. |

### Guía de lectura de los notebooks

| Paso | Carpetas |
|---|---|
| Fuentes y limpieza | `01_observacion_puntos_GEMS`, `02.1_OAN`, `03_OAN_GEMS` |
| Grupos y selección de puntos | `04_Regiones`, `12_puntos_finales/01–03` |
| Matchups y productos L1C | `12_puntos_finales/04–07` (versión anterior en `10_matchups_geometria`) |
| ACOLITE: pruebas de configuración | `09_acolite`, `11.1_exploracion` |
| Ventanas | `12_puntos_finales/08`, `11_ventanas` |
| Clima | `analisis_fuentes_clima`, `09.1_datos_climaticos` |
| Distribución de Chl-a | `15_datos_finales` |
| Partición | `13_particion` |
| Modelos | `14_modelos` |
| Demo del dashboard | `16_demo` |
| Etapa 1, archivada | `05_Clases` (mixta), `06_Datos_Satelitales`, `07_bandas`, `08_indices`, `modelos` |

## Relación con water-watch

[water-watch](https://git.utec.edu.uy/proyecto-ing-datos-eb/water-watch) es el sistema de monitoreo hídrico del que forma parte este trabajo: ETL de fuentes públicas hacia MongoDB y PostgreSQL y un dashboard Streamlit. Está incluido como submódulo.

`tools/exportar_modelos_water_watch.py` toma los modelos elegidos en `notebooks/14_modelos/1_entrenamiento/modelos_entrega3/`, los guarda como `Pipeline` de scikit-learn sin el paso de SMOTER (que solo interviene al entrenar) y escribe en `water-watch/modelos/` el `.joblib` y el `.json` que lee el dashboard. Las entradas de la demo (puntos fijos × semanas de 2026) se preparan en `notebooks/16_demo/`.

## Decisiones metodológicas y limitaciones

## Créditos y licencias

Autores: Enzo Escobar (dimy20) y Belen Pereira (belu-uli).

Referencia base: Barreneche et al. (2023).

Componentes de terceros:

- [ACOLITE](https://github.com/acolite/acolite), GPL, como submódulo.
- [smogn](https://github.com/nickkunz/smogn), GPLv3, copia modificada en `external/smogn`.

Los datos de Chl-a de OAN, GEMS y CyaRisk están sujetos a las condiciones de uso de cada fuente.