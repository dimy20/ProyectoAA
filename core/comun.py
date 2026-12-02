"""Pasos que comparten los notebooks de models/modelos-media (entrega 3).

Los notebooks agregan la raíz del repo a `sys.path` para importarlo como `core.comun`.
"""
import json
import random
import sys
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

RAIZ = Path(__file__).resolve().parents[1]

CUERPOS = ["laguna", "rio", "embalse", "costero"]

CHLA_MAX = 150
CHLA_MIN = 0.1
VAL_SIZE = 0.15
RANDOM_STATE = 42

MEDIANAS = [
    "B02_median",
    "B03_median",
    "B04_median",
    "B05_median",
    "B06_median",
    "B07_median",
    "ndci_median",
    "tres_bandas_median",
    "combinado_median",
    "green_red_median",
    "mci_median",
]


def clima(horas):
    return [f"temperatura_maxima_{horas}", f"temperatura_minima_{horas}", f"pluviometro_{horas}"]


def variables(combinacion, ambito):
    """Features y columnas categóricas de una combinación (indices, indices_clima48, indices_clima72)."""
    features, categoricas = list(MEDIANAS), []
    if combinacion.startswith("indices_clima"):
        features += clima(combinacion.removeprefix("indices_clima")) + ["estacion"]
        categoricas.append("estacion")
    if ambito == "todo":
        features.append("tipo")
        categoricas.append("tipo")
    return features, categoricas


def onehot(categoricas):
    return ColumnTransformer(
        [("categoricas", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categoricas)],
        remainder="passthrough",
    )


# estaciones del año:
# verano 21/12 al 20/3
# otoño 21/3 al 20/6
# invierno 21/6 al 20/9
# primavera 21/9 al 20/12
def estacion_categorias(fecha):
    mes_dia = fecha.strftime("%m-%d")
    if "03-21" <= mes_dia <= "06-20":
        return "O"
    if "06-21" <= mes_dia <= "09-20":
        return "I"
    if "09-21" <= mes_dia <= "12-20":
        return "P"
    else:
        return "V"


def cargar_train(data, cuerpo=None):
    """Train de un cuerpo de agua, o el de `todo` si no se indica cuerpo."""
    data = Path(data)
    if cuerpo is None:
        return pd.read_csv(data / "split_entrega3/todo/train_todo.csv")
    return pd.read_csv(data / f"split_entrega3/por_cuerpo/{cuerpo.upper()}/train.csv")


def preparar(df, con_estacion=False):
    """Sin chla mayor a CHLA_MAX y con piso en CHLA_MIN; opcionalmente agrega `estacion`.

    `estacion` y `tipo` van como object: smoter solo reconoce así las categorías.
    """
    df = df[df["chla"] <= CHLA_MAX].copy()
    df["chla"] = df["chla"].clip(lower=CHLA_MIN)
    if con_estacion:
        df["estacion"] = pd.to_datetime(df["fecha"]).apply(estacion_categorias).astype(object)
    if "tipo" in df:
        df["tipo"] = df["tipo"].astype(object)
    return df


def separar_val(df):
    return train_test_split(df, test_size=VAL_SIZE, random_state=RANDOM_STATE)


def load_train_val_cuerpos(data, con_estacion=False) -> Tuple[Dict, Dict]:
    dfs_train = {}
    dfs_val = {}
    for cuerpo in CUERPOS:
        train, val = separar_val(preparar(cargar_train(data, cuerpo), con_estacion))
        dfs_train[cuerpo] = train
        dfs_val[cuerpo] = val
    return dfs_train, dfs_val


def load_train_val_todo(data, con_estacion=False):
    """Train y val de `todo`: el 15 % de validación se toma de cada cuerpo (mismas filas que en por_cuerpo)."""
    todo = preparar(cargar_train(data), con_estacion)
    partes = [separar_val(todo[todo["tipo"] == cuerpo.upper()]) for cuerpo in CUERPOS]
    return pd.concat([p[0] for p in partes]), pd.concat([p[1] for p in partes])


def aplicar_smoter(X, y, k, rel_coef, samp_method, media):
    """SMOTER para y = chla / media: trabaja en µg/L y las filas nuevas vuelven a normalizarse."""
    # SMOGN 0.1.2 no corre con el NumPy actual: se aplica la adaptación de funciones_smogn.py
    # (ver documentacion/smogn_compatibilidad.md). Va acá y no al importar para que valga en cada proceso del grid search.
    if str(RAIZ) not in sys.path:
        sys.path.insert(0, str(RAIZ))
    from funciones_smogn import _compatibilidad_smogn
    from smogn import smoter

    _compatibilidad_smogn()
    np.random.seed(42)
    random.seed(42)
    datos = X.copy()
    datos["chla"] = y * media
    datos = smoter(
        data=datos.reset_index(drop=True),
        y="chla",
        k=k,
        rel_thres=0.5,
        rel_coef=rel_coef,
        samp_method=samp_method,
        rel_xtrm_type="high",
    )
    return datos.drop(columns="chla"), datos["chla"].clip(lower=CHLA_MIN) / media


def guardar(modelo, val, nombre, cuerpo, carpeta, carpeta_hp, registro):
    """Guarda el modelo, la validación y el registro de hiperparámetros.

    Los archivos son `<nombre>_<cuerpo>.joblib` y `.json`, y `val_<cuerpo>.csv`. `registro` trae la
    metadata del experimento (incluidos los mejores parámetros); acá se le agrega la ruta del modelo.
    """
    carpeta, carpeta_hp = Path(carpeta), Path(carpeta_hp)
    carpeta.mkdir(parents=True, exist_ok=True)
    carpeta_hp.mkdir(parents=True, exist_ok=True)

    archivo = carpeta / f"{nombre}_{cuerpo}.joblib"
    joblib.dump(modelo, archivo)
    val.to_csv(carpeta / f"val_{cuerpo}.csv", index=False)

    registro = {**registro, "archivo_modelo": str(archivo)}
    with open(carpeta_hp / f"{nombre}_{cuerpo}.json", "w", encoding="utf-8") as f:
        json.dump(registro, f, indent=2, ensure_ascii=False)
