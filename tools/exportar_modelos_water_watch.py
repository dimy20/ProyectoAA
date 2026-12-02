"""Exporta a water-watch el mejor modelo de cada tipo de cuerpo de agua (entrega 3).

Lee los .joblib de notebooks/17_entrega_final/3_modelos/modelos_entrega3 (los elegidos en
5_prueba/prueba_modelos_elegidos.ipynb), los vuelve a guardar como Pipeline de sklearn
(los de SMOTER se guardaron como Pipeline de imblearn, ya sin el paso smoter; así el dashboard no
depende de imblearn ni smogn) y escribe el .json que lee water-watch/streamlit/modelo_chla.py.

Comprueba que el pipeline exportado predice exactamente lo mismo que el original sobre el
val_<cuerpo>.csv de la misma carpeta. Ejecutar con .venv/bin/python (tiene torch e imblearn).
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

RAIZ = Path(__file__).resolve().parents[1]
MODELOS_ENTREGA = RAIZ / "notebooks/17_entrega_final/3_modelos"
sys.path.insert(0, str(MODELOS_ENTREGA))  # mdn_tabular, para deserializar los MDN

PESOS = MODELOS_ENTREGA / "modelos_entrega3"
DESTINO = RAIZ / "water-watch/modelos"
TARGET = "log10(chla)"  # los notebooks de entrega_3 entrenan con np.log10(chla)

# tipo -> (carpeta de origen, cuerpo, id en water-watch, formato, nombre)
MODELOS = {
    "RIO": ("mdn_smoter/indices_clima72/por_cuerpo", "rio", "mdn_smoter_clima72", "mdn",
            "MDN + SMOTER · índices + clima 72 h"),
    "EMBALSE": ("mdn_smoter/indices_clima48/por_cuerpo", "embalse", "mdn_smoter_clima48", "mdn",
                "MDN + SMOTER · índices + clima 48 h"),
    "COSTERO": ("rf_smoter/indices_clima48/por_cuerpo", "costero", "rf_smoter_clima48", "sklearn",
                "Random Forest + SMOTER · índices + clima 48 h"),
    "LAGUNA": ("rf/indices_clima48/por_cuerpo", "laguna", "rf_clima48", "sklearn",
               "Random Forest · índices + clima 48 h"),
}
QUITAR = ["rf_indices", "mdn_smoter_clima48", "rf_clima72"]  # modelos anteriores que se reemplazan


def main():
    for tipo, (carpeta, cuerpo, id_, formato, nombre) in MODELOS.items():
        familia = carpeta.split("/")[0]
        origen = PESOS / carpeta / f"{familia}_{cuerpo}.joblib"
        original = joblib.load(origen)
        exportado = Pipeline(original.steps)  # mismos pasos ajustados, clase de sklearn
        variables = list(original.feature_names_in_)

        val = pd.read_csv(PESOS / carpeta / f"val_{cuerpo}.csv")
        a, b = original.predict(val[variables]), exportado.predict(val[variables])
        assert np.array_equal(a, b), f"{tipo}: el pipeline exportado no predice igual que el original"

        destino = DESTINO / tipo
        destino.mkdir(parents=True, exist_ok=True)
        for viejo in QUITAR:
            for ext in (".joblib", ".json"):
                (destino / f"{viejo}{ext}").unlink(missing_ok=True)
        joblib.dump(exportado, destino / f"{id_}.joblib")
        meta = {
            "nombre": nombre,
            "formato": formato,
            "target": TARGET,
            "variables": variables,
            "origen": str(origen.relative_to(PESOS)),
        }
        (destino / f"{id_}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{tipo}: {id_} ({len(variables)} variables) <- {origen.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
