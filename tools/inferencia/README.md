# Inferencia de clorofila-a (CLI)

Estima clorofila-a (µg/L) a partir de un CSV de entradas ya armado, igual que la pestaña Inferencia Chl-a del dashboard de water-watch, pero sin depender de ese repo. La carpeta es autocontenida: se puede copiar a otro lugar y correr desde cualquier directorio.

```bash
python tools/inferencia/inferir_chla.py --tipo RIO --entradas <csv>                  # JSON a stdout
python tools/inferencia/inferir_chla.py --tipo laguna --entradas <csv> --output pred.csv
python tools/inferencia/inferir_chla.py --tipo EMBALSE --entradas <csv> --output pred.json
```

| Argumento | Uso |
|---|---|
| `--tipo` | `RIO`, `LAGUNA`, `EMBALSE` o `COSTERO` (sin distinguir mayúsculas). |
| `--entradas` | CSV con el contrato del dashboard (por ejemplo, `mediciones_clima_demo_full_sin_nulos.csv`). |
| `--output` | Opcional. `.json` guarda JSON; cualquier otra extensión, CSV. Sin él, JSON a stdout. |
| `--modelo` | Opcional. Id del modelo si hay varios para el tipo; por defecto el primero del catálogo, como el dashboard. |
| `--modelos-dir` | Opcional. Carpeta de modelos; por defecto `modelos/` de esta carpeta. |

El nombre del modelo usado y la cantidad de filas van a stderr. Salida: `punto_id`, `tipo`, `lat`, `lon`, `semana`, `fecha_escena`, `pass_id`, `nubes_escena`, `chla_estimada`.

## Contenido

| Archivo | Origen |
|---|---|
| `modelo_chla.py` | Copia de `water-watch/streamlit/modelo_chla.py` sin las funciones de la interfaz ni las variables `WW_*`. |
| `mdn_tabular.py` | Copia idéntica de `water-watch/streamlit/mdn_tabular.py`. Debe llamarse así: los `.joblib` MDN lo referencian por ese nombre. |
| `modelos/<TIPO>/<id>.{joblib,json}` | Copia de `water-watch/modelos/` (los exporta `tools/exportar_modelos_water_watch.py`). Los `.joblib` están ignorados por Git. |

Filtros de entradas, estación del año, conversión de escala y elección de modelo son los mismos que en el dashboard. Si cambian allá, actualizar estas copias.

Dependencias: `pandas`, `numpy`, `joblib`, `scikit-learn==1.9.0` y, para los MDN, `torch` (las versiones de `water-watch/requirements-dashboard.txt`). Los `.joblib` se deserializan con pickle: cargar solo artefactos propios.
