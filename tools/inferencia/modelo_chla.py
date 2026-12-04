"""Capa de inferencia de clorofila-a, independiente del dashboard.

Copia de water-watch/streamlit/modelo_chla.py limitada a lo que usa la inferencia: lectura y filtrado
de entradas, catálogo de modelos y predicción. Se quitaron las variables de entorno WW_* y las
funciones que solo usa la interfaz (semanas, grilla semanal, estaciones INIA). La lógica de lo que
queda es la misma; si cambia allá, actualizar esta copia.

Contrato:

    Predictor.nombre       etiqueta del modelo
    Predictor.variables    columnas de entrada que consume el modelo
    Predictor.predecir(entradas) -> pd.Series
                           clorofila-a en µg/L, con el mismo índice que `entradas`

    listar_modelos(tipo, directorio) -> list[ModeloInfo]
    cargar_modelo(info)  -> Predictor

Cada modelo son dos archivos en <directorio>/<TIPO>/ (o <directorio>/TODOS/): <id>.joblib y <id>.json:
    formato   opcional, "sklearn" por defecto, o "mdn"
    nombre    opcional, etiqueta (por defecto el id)
    target    escala de la salida del modelo: "log10(chla)", "log1p(chla)", "log10(1+chla)" o "chla"
    variables opcional, por defecto estimador.feature_names_in_

Los .joblib "mdn" referencian la clase `mdn_tabular.MDNTabular`: mdn_tabular.py está en esta misma
carpeta y tiene que poder importarse con ese nombre (inferir_chla.py agrega la carpeta a sys.path).

Los .joblib se deserializan con pickle: cargar solo artefactos propios.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

MODELOS_DIR = Path(__file__).resolve().parent / "modelos"
CARPETA_TODOS = "TODOS"

TIPOS = {"RIO": "Río", "LAGUNA": "Laguna", "EMBALSE": "Embalse", "COSTERO": "Costero"}

_BANDAS = [f"B0{i}" for i in range(2, 8)]
_INDICES = ["ndci", "tres_bandas", "combinado", "green_rededge", "green_red", "mci"]
_ESTADISTICAS = ["mean", "median", "iqr", "std"]
SATELITALES = [f"{v}_{s}" for v in _BANDAS + _INDICES for s in _ESTADISTICAS]
CLIMATICAS = [f"{v}_{h}" for h in (48, 72) for v in ("temperatura_maxima", "temperatura_minima", "pluviometro")]
ESTACION = "estacion"  # derivada de `semana`, no viene en el CSV

_OBLIGATORIAS = ["tipo", "punto_id", "lon", "lat", "semana", "pass_id", "fecha_escena", "nubes_escena"]
_ESTADOS = ["sin_resultado", "pocos_pixeles_buenos", "indices_no_finitos"]


# ── Entradas ──────────────────────────────────────────────────────────────────

def cargar_entradas(ruta: Path) -> pd.DataFrame:
    """Lee el CSV de entradas, valida columnas y deja solo filas con features utilizables."""
    ruta = Path(ruta)
    if not ruta.is_file():
        raise FileNotFoundError(f"No se encontró el archivo de entradas: {ruta}")
    df = pd.read_csv(ruta)

    faltan = [c for c in _OBLIGATORIAS + SATELITALES + CLIMATICAS if c not in df.columns]
    if faltan:
        raise ValueError(f"Faltan columnas en {ruta.name}: {faltan}")
    desconocidos = sorted(set(df["tipo"]) - set(TIPOS))
    if desconocidos:
        raise ValueError(f"Tipos de cuerpo de agua desconocidos: {desconocidos}")

    usable = pd.Series(True, index=df.index)
    for estado in _ESTADOS:
        if estado in df.columns:
            usable &= ~df[estado].astype(bool)
    df = df[usable & df[SATELITALES + CLIMATICAS].notna().all(axis=1)].copy()

    df["semana"] = pd.to_datetime(df["semana"])
    df["fecha_escena"] = pd.to_datetime(df["fecha_escena"])
    df[ESTACION] = df["semana"].apply(estacion_del_anio).astype(object)
    if "delta" in df.columns:
        df["delta"] = pd.to_timedelta(df["delta"])
    df = df.drop_duplicates(["punto_id", "semana"], keep="last")
    return df.sort_values(["tipo", "punto_id", "semana"]).reset_index(drop=True)


# estaciones del año (misma función que en el entrenamiento):
# verano 21/12 al 20/3, otoño 21/3 al 20/6, invierno 21/6 al 20/9, primavera 21/9 al 20/12
def estacion_del_anio(fecha) -> str:
    """Estación del año de una fecha: "V", "O", "I" o "P"."""
    mes_dia = pd.Timestamp(fecha).strftime("%m-%d")
    if "03-21" <= mes_dia <= "06-20":
        return "O"
    if "06-21" <= mes_dia <= "09-20":
        return "I"
    if "09-21" <= mes_dia <= "12-20":
        return "P"
    return "V"


# ── Contrato ──────────────────────────────────────────────────────────────────

class Predictor(Protocol):
    nombre: str
    variables: list[str]

    def predecir(self, entradas: pd.DataFrame) -> pd.Series: ...


@dataclass(frozen=True)
class ModeloInfo:
    id: str        # "<carpeta>/<nombre de archivo>", único en el catálogo
    nombre: str    # etiqueta para mostrar
    carpeta: str   # tipo de cuerpo de agua o TODOS
    ruta: Path     # archivo .joblib


# ── Formatos ──────────────────────────────────────────────────────────────────

Cargador = Callable[[Path, dict], Predictor]
_FORMATOS: dict[str, Cargador] = {}


def registrar_formato(nombre: str):
    """Registra cómo cargar un formato de modelo: f(ruta_joblib, meta_json) -> Predictor."""
    def decorador(f: Cargador) -> Cargador:
        _FORMATOS[nombre] = f
        return f
    return decorador


def _a_ug_l(crudo, target: str) -> np.ndarray:
    """Pasa la salida del modelo a µg/L según la escala en que fue entrenado."""
    crudo = np.asarray(crudo, dtype=float)
    if target == "log10(chla)":
        return 10 ** crudo
    if target == "log1p(chla)":
        return np.expm1(crudo)
    if target == "log10(1+chla)":
        return 10 ** crudo - 1
    if target == "chla":
        return crudo
    raise ValueError(f"Escala de salida no soportada: {target!r}")


def _verificar_variables(variables: list[str], entradas: pd.DataFrame):
    faltan = [c for c in variables if c not in entradas.columns]
    if faltan:
        raise ValueError(f"Faltan variables que el modelo necesita: {faltan}")


@dataclass
class ModeloSklearn:
    """Estimador o Pipeline de sklearn con predict(); `target` indica la escala de su salida."""
    nombre: str
    estimador: object
    variables: list[str]
    target: str

    def predecir(self, entradas: pd.DataFrame) -> pd.Series:
        _verificar_variables(self.variables, entradas)
        crudo = self.estimador.predict(entradas[self.variables])
        return pd.Series(_a_ug_l(crudo, self.target), index=entradas.index, name="chla_estimada")


@registrar_formato("sklearn")
def _cargar_sklearn(ruta: Path, meta: dict) -> Predictor:
    import joblib

    if "target" not in meta:
        raise ValueError(f"{ruta.with_suffix('.json').name} no declara 'target'")
    estimador = joblib.load(ruta)
    variables = list(meta.get("variables") or getattr(estimador, "feature_names_in_", []))
    if not variables:
        raise ValueError("No se pudieron determinar las variables del modelo: declararlas en el .json")
    return ModeloSklearn(meta.get("nombre", ruta.stem), estimador, variables, meta["target"])


@registrar_formato("mdn")
def _cargar_mdn(ruta: Path, meta: dict) -> Predictor:
    """Pipeline de sklearn cuyo último paso es un MDNTabular: solo hay que tener su clase importada."""
    import mdn_tabular  # noqa: F401  (está junto a este módulo; el pickle lo referencia por ese nombre)

    return _cargar_sklearn(ruta, meta)


# ── Catálogo ──────────────────────────────────────────────────────────────────

def _leer_meta(ruta_joblib: Path) -> dict:
    ruta_json = ruta_joblib.with_suffix(".json")
    try:
        return json.loads(ruta_json.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{ruta_json.name}: JSON inválido ({e})") from e


def listar_modelos(tipo: str, directorio: Path | None = None) -> list[ModeloInfo]:
    """Modelos disponibles para un tipo: los de su carpeta y los de TODOS (con .joblib y .json)."""
    base = Path(directorio or MODELOS_DIR)
    modelos = []
    for carpeta in (tipo, CARPETA_TODOS):
        for ruta in sorted((base / carpeta).glob("*.joblib")):
            if ruta.with_suffix(".json").is_file():
                nombre = _leer_meta(ruta).get("nombre", ruta.stem)
                modelos.append(ModeloInfo(f"{carpeta}/{ruta.stem}", nombre, carpeta, ruta))
    return modelos


def cargar_modelo(modelo: ModeloInfo | Path) -> Predictor:
    """Carga un modelo del catálogo (o directamente desde la ruta de su .joblib)."""
    ruta = modelo.ruta if isinstance(modelo, ModeloInfo) else Path(modelo)
    meta = _leer_meta(ruta)
    formato = meta.get("formato", "sklearn")
    if formato not in _FORMATOS:
        raise ValueError(f"Formato de modelo no soportado: {formato!r} (disponibles: {sorted(_FORMATOS)})")
    return _FORMATOS[formato](ruta, meta)
