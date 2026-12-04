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