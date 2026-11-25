# Demo / dashboard: features satelitales precalculadas

Vigente (etapa 2). Prepara la rama satelital para el demo: puntos fijos de los cuatro tipos de cuerpo de agua y una escena por punto y por semana (2026-01-01 a 2026-10-24). No hay mediciones de Chl-a; el modelo la predice a partir de estas features y del clima. Sin actualización continua: los resultados se calculan una vez y se cachean.

| Notebook | Qué hace |
|---|---|
| `01_preparacion.ipynb` | Elige los puntos, arma las filas `punto × semana`, resuelve el matchup con `core.matchups` y los L1C con `core.cdse`, y escribe las entradas de `run_acolite.py` y `extract_windows.py` en `data/demo/`. Solo consulta STAC y CDSE. |
| `02_puntos_extra.ipynb` | Busca puntos extra dentro de las cajas de los recortes del piloto (ubicaciones de entrenamiento no usadas y una grilla de píxeles de agua de la misma masa de agua, lejos de los bordes y a menos de 12 km de puntos conocidos), los extrae de los L2W existentes sin correr ACOLITE y mide cuántos salen utilizables. Escribe `data/demo/puntos_extra.geojson`. |
| `03_union_y_runpod.ipynb` | Une los puntos de `01` y `02` con el mismo criterio semanal, escribe las entradas del runner y de la extracción para la corrida completa (`matchups_demo_completo.geojson`) y reparte las escenas entre los pods. |

Orden de trabajo: `01_preparacion` → (opcional) `02_puntos_extra` → `03_union_y_runpod` → corrida de ACOLITE (`tools/ac/run_acolite.py`, prefijo `acolite_demo`) → `tools/ac/extract_windows.py` → unión con la rama climática por `punto_id` y `fecha`.
