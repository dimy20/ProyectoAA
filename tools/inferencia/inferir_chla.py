"""Inferencia de clorofila-a por línea de comandos, independiente de water-watch.

Hace lo mismo que la pestaña Inferencia Chl-a del dashboard de water-watch: mismas validaciones y
filtros de entradas, mismo catálogo de modelos y misma predicción (en µg/L), con copias locales de
modelo_chla.py, mdn_tabular.py y modelos/. Si hay varios modelos para el tipo usa el primero del
catálogo, como el dashboard, salvo que se elija otro con --modelo.

Uso (desde cualquier directorio):
    python tools/inferencia/inferir_chla.py --tipo RIO --entradas <csv> [--output <archivo>]
        [--modelo <id>] [--modelos-dir <carpeta>]

Sin --output, imprime las predicciones como JSON en stdout. Con --output, guarda JSON si el
archivo termina en .json y CSV en cualquier otro caso.
"""

import argparse
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
# modelo_chla y mdn_tabular se importan como módulos sueltos de esta carpeta: los .joblib MDN
# referencian `mdn_tabular` por ese nombre.
sys.path.insert(0, str(AQUI))

import modelo_chla as mc  # noqa: E402

COLUMNAS_SALIDA = ["punto_id", "tipo", "lat", "lon", "semana", "fecha_escena", "pass_id", "nubes_escena", "chla_estimada"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Estima clorofila-a (µg/L) con el modelo del dashboard para un tipo de cuerpo de agua.")
    p.add_argument("--tipo", required=True, type=str.upper, choices=list(mc.TIPOS),
                   help="Tipo de cuerpo de agua.")
    p.add_argument("--entradas", required=True, type=Path,
                   help="CSV de entradas con el contrato del dashboard (p. ej. mediciones_clima_demo_full_sin_nulos.csv).")
    p.add_argument("--output", type=Path,
                   help="Archivo de salida (.json o .csv). Sin este argumento se imprime JSON en stdout.")
    p.add_argument("--modelo",
                   help="Id del modelo (nombre del .joblib sin extensión, o <carpeta>/<nombre>). "
                        "Por defecto, el primero del catálogo del tipo, como el dashboard.")
    p.add_argument("--modelos-dir", type=Path, default=mc.MODELOS_DIR,
                   help=f"Carpeta de modelos (por defecto {mc.MODELOS_DIR}).")
    return p.parse_args(argv)


def elegir_modelo(tipo, modelo_id, modelos_dir):
    catalogo = mc.listar_modelos(tipo, modelos_dir)
    if not catalogo:
        raise ValueError(f"No hay modelos para {tipo} en {modelos_dir / tipo} ni en {modelos_dir / mc.CARPETA_TODOS}")
    if modelo_id is None:
        return catalogo[0]
    for info in catalogo:
        if modelo_id in (info.id, info.ruta.stem):
            return info
    disponibles = ", ".join(i.id for i in catalogo)
    raise ValueError(f"Modelo {modelo_id!r} no encontrado para {tipo}. Disponibles: {disponibles}")


def inferir(tipo, entradas, modelo_id=None, modelos_dir=mc.MODELOS_DIR):
    """Devuelve (DataFrame de predicciones, ModeloInfo usado)."""
    df = mc.cargar_entradas(entradas)
    df = df[df["tipo"] == tipo].copy()
    if df.empty:
        raise ValueError(f"El archivo de entradas no tiene filas utilizables de tipo {tipo}")
    info = elegir_modelo(tipo, modelo_id, Path(modelos_dir))
    modelo = mc.cargar_modelo(info)
    df["chla_estimada"] = modelo.predecir(df)
    return df[COLUMNAS_SALIDA].reset_index(drop=True), info


def main(argv=None):
    args = parse_args(argv)
    try:
        pred, info = inferir(args.tipo, args.entradas, args.modelo, args.modelos_dir)
    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    print(f"Modelo: {info.nombre} ({info.id}) | {len(pred)} filas de {args.tipo}", file=sys.stderr)
    if args.output is None:
        sys.stdout.write(pred.to_json(orient="records", date_format="iso", force_ascii=False, indent=2, double_precision=15) + "\n")
    elif args.output.suffix.lower() == ".json":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pred.to_json(args.output, orient="records", date_format="iso", force_ascii=False, indent=2, double_precision=15)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pred.to_csv(args.output, index=False)
    if args.output is not None:
        print(f"Guardado en {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
