"""Prueba autocontenida de core.ventanas y de tools.ac.extract_windows.procesar_escena.

No usa data/, S3 ni red: arma L2W sinteticos chicos en memoria. Tarda menos de un segundo de calculo.

    .venv/bin/python -m unittest tests.test_ventanas -v

`_referencia` es la copia literal del calculo que estaba dentro de procesar_escena antes de extraerlo a
core.ventanas. La prueba exige resultados identicos (no aproximados) entre esa copia y el helper.
No actualizar `_referencia` para que una prueba pase: si difieren, cambio el calculo.
"""

import unittest
from unittest import mock

import numpy as np
import pandas as pd
import xarray as xr

from core.ventanas import BANDAS, ESTADISTICAS, INDICES, calcular_indices, calcular_ventana
import tools.ac.extract_windows as ew

COLUMNAS = [f"{n}_{s}" for n in BANDAS + INDICES for s in ESTADISTICAS]


def _referencia(dl, i, j, half, min_pixels):
    """Calculo original de procesar_escena (copia literal). Devuelve None o (valores, indices_no_finitos)."""
    band_names = ["B02", "B03", "B04", "B05", "B06", "B07"]
    stats_names = ["mean", "median", "iqr", "std"]
    PIXEL_BUENO = 0
    salida = {}

    flags = dl["l2_flags"]
    num_rows, num_cols = flags.shape

    sl = (slice(max(i - half, 0), min(i + half + 1, num_rows)),
          slice(max(j - half, 0), min(j + half + 1, num_cols)))

    mask_ventana = flags.values[sl] == PIXEL_BUENO
    for banda in band_names:
        mask_ventana &= np.isfinite(dl[banda].values[sl])
    buenos = mask_ventana.sum()

    if buenos < min_pixels:
        return None

    for banda in band_names:
        ventana = dl[banda].values[sl]
        ventana = ventana[mask_ventana]

        q25, q75 = np.percentile(ventana, [25, 75])
        media = float(np.mean(ventana))
        mediana = float(np.median(ventana))
        iqr = float(q75 - q25)
        std = float(np.std(ventana))

        cols = [f"{banda}_{s}" for s in stats_names]
        salida.update(zip(cols, [media, mediana, iqr, std]))

    B02 = dl["B02"].values[sl][mask_ventana]
    B03 = dl["B03"].values[sl][mask_ventana]
    B04 = dl["B04"].values[sl][mask_ventana]
    B05 = dl["B05"].values[sl][mask_ventana]
    B06 = dl["B06"].values[sl][mask_ventana]
    B07 = dl["B07"].values[sl][mask_ventana]

    L4, L5, L6 = 665, 705, 740
    ndci = (B05 - B04) / (B05 + B04)
    tres_bandas = B07 * (0.1 * B04 - 0.1 * B05)
    combinado = B05 * (B06 + B04) / B02
    green_rededge = B03 / B06
    green_red = B03 / B04
    MCI = B05 - (B04 + (B06 - B04) * ((L5 - L4) / (L6 - L4)))

    indices = {
        "ndci": ndci,
        "tres_bandas": tres_bandas,
        "combinado": combinado,
        "green_rededge": green_rededge,
        "green_red": green_red,
        "mci": MCI
    }

    no_finitos = any(not np.isfinite(valores).all() for valores in indices.values())

    for nombre, valores in indices.items():
        q25, q75 = np.percentile(valores, [25, 75])
        media = float(np.mean(valores))
        mediana = float(np.median(valores))
        iqr = float(q75 - q25)
        std = float(np.std(valores))

        cols = [f"{nombre}_{s}" for s in stats_names]
        salida.update(zip(cols, [media, mediana, iqr, std]))
        if not np.isfinite([media, mediana, iqr, std]).all():
            no_finitos = True

    return salida, bool(no_finitos)


def _l2w(semilla=0, filas=12, columnas=14):
    """L2W sintetico: grilla de 20 m aprox., bandas float32 como las de ACOLITE y l2_flags en 0."""
    rng = np.random.default_rng(semilla)
    lat = -34.0 - 0.00018 * np.arange(filas)[:, None] + np.zeros((1, columnas))
    lon = -56.0 + 0.00022 * np.arange(columnas)[None, :] + np.zeros((filas, 1))
    datos = {b: (("y", "x"), rng.uniform(0.005, 0.08, (filas, columnas)).astype(np.float32)) for b in BANDAS}
    datos["l2_flags"] = (("y", "x"), np.zeros((filas, columnas), dtype=np.int32))
    datos["lat"] = (("y", "x"), lat)
    datos["lon"] = (("y", "x"), lon)
    return xr.Dataset(datos)


def _iguales(a, b):
    return list(a) == list(b) and np.array_equal(list(a.values()), list(b.values()), equal_nan=True)


class CalcularVentana(unittest.TestCase):
    def comparar(self, dl, i, j, window_size=5, min_pixels=5):
        with np.errstate(all="ignore"):
            esperado = _referencia(dl, i, j, window_size // 2, min_pixels)
            obtenido = calcular_ventana(dl, i, j, window_size, min_pixels)
        if esperado is None:
            self.assertIsNone(obtenido)
            return None
        self.assertIsNotNone(obtenido)
        self.assertEqual(list(obtenido[0]), COLUMNAS)
        self.assertTrue(_iguales(esperado[0], obtenido[0]), f"valores distintos en ({i}, {j})")
        self.assertEqual(esperado[1], obtenido[1])
        return obtenido

    def test_todos_los_pixeles_de_la_grilla(self):
        # incluye interior, bordes y esquinas (ventana recortada), con ventanas de 3, 5 y 7
        dl = _l2w(1)
        for window_size in (3, 5, 7):
            for i in range(dl.sizes["y"]):
                for j in range(dl.sizes["x"]):
                    self.comparar(dl, i, j, window_size)

    def test_pixeles_excluidos_por_flags_y_no_finitos(self):
        dl = _l2w(2)
        dl["l2_flags"].values[4:7, 5] = 8
        dl["B04"].values[5, 6] = np.nan
        dl["B07"].values[6, 7] = np.inf
        valores, _ = self.comparar(dl, 5, 6)
        # 25 pixeles menos 3 con flag, 1 NaN y 1 inf: las estadisticas salen de 20 pixeles
        sl = (slice(3, 8), slice(4, 9))
        buenos = (dl["l2_flags"].values[sl] == 0) & np.isfinite(dl["B04"].values[sl]) & np.isfinite(dl["B07"].values[sl])
        self.assertEqual(int(buenos.sum()), 20)
        self.assertEqual(valores["B02_mean"], float(np.mean(dl["B02"].values[sl][buenos])))

    def test_pocos_pixeles_buenos(self):
        dl = _l2w(3)
        dl["l2_flags"].values[:] = 1
        dl["l2_flags"].values[5, 4:8] = 0          # 4 buenos en la ventana de (5, 6)
        self.assertIsNone(self.comparar(dl, 5, 6, min_pixels=5))
        self.assertIsNotNone(self.comparar(dl, 5, 6, min_pixels=4))

    def test_indices_no_finitos(self):
        dl = _l2w(4)
        dl["B02"].values[5, 6] = 0                 # combinado = x / 0 -> inf
        _, no_finitos = self.comparar(dl, 5, 6)
        self.assertTrue(no_finitos)

        dl = _l2w(5)
        dl["B04"].values[5, 6] = 0
        dl["B05"].values[5, 6] = 0                 # ndci = 0 / 0 -> NaN
        _, no_finitos = self.comparar(dl, 5, 6)
        self.assertTrue(no_finitos)

        _, no_finitos = self.comparar(_l2w(6), 5, 6)
        self.assertFalse(no_finitos)

    def test_formulas_con_valores_a_mano(self):
        # un solo pixel con reflectancias conocidas: fija cada formula sin depender de _referencia
        B02, B03, B04, B05, B06, B07 = (np.array([v]) for v in (0.02, 0.06, 0.04, 0.05, 0.03, 0.01))
        indices = calcular_indices(B02, B03, B04, B05, B06, B07)
        self.assertEqual(list(indices), INDICES)
        self.assertAlmostEqual(indices["ndci"][0], (0.05 - 0.04) / (0.05 + 0.04), places=15)
        self.assertAlmostEqual(indices["tres_bandas"][0], 0.01 * (0.1 * 0.04 - 0.1 * 0.05), places=15)
        self.assertAlmostEqual(indices["combinado"][0], 0.05 * (0.03 + 0.04) / 0.02, places=15)
        self.assertAlmostEqual(indices["green_rededge"][0], 0.06 / 0.03, places=15)
        self.assertAlmostEqual(indices["green_red"][0], 0.06 / 0.04, places=15)
        self.assertAlmostEqual(indices["mci"][0], 0.05 - (0.04 + (0.03 - 0.04) * (40 / 75)), places=15)


class ProcesarEscena(unittest.TestCase):
    """procesar_escena completo sobre un L2W sintetico, sin S3 ni archivos."""

    def correr(self, dl, puntos):
        for columna in COLUMNAS:
            puntos[columna] = np.nan
        for estado in ("sin_resultado", "pocos_pixeles_buenos", "indices_no_finitos"):
            puntos[estado] = False
        with mock.patch.object(ew, "download_pass_id_files", return_value=["falso_L2W.nc"]), \
             mock.patch.object(ew, "open_l2w", return_value=dl), np.errstate(all="ignore"):
            ew.procesar_escena(puntos, "ESCENA", None, "bucket", ["prefijo"], 5, 5)
        return puntos

    def test_estados_y_valores(self):
        dl = _l2w(7)
        dl["l2_flags"].values[0:4, 0:4] = 1        # alrededor de (1, 1) quedan pocos pixeles buenos
        dl["B02"].values[8, 10] = 0                # indice no finito en la ventana de (8, 10)
        lat, lon = dl["lat"].values, dl["lon"].values
        puntos = pd.DataFrame({
            "pass_id": ["ESCENA", "ESCENA", "ESCENA", "ESCENA", "OTRA"],
            "lat": [lat[5, 6], lat[1, 1], lat[8, 10], lat[5, 6] + 0.01, lat[5, 6]],
            "lon": [lon[5, 6], lon[1, 1], lon[8, 10], lon[5, 6], lon[5, 6]],
        }, index=[10, 11, 12, 13, 14])
        res = self.correr(dl, puntos)

        with np.errstate(all="ignore"):
            esperado, _ = _referencia(dl, 5, 6, 2, 5)
            esperado_inf, _ = _referencia(dl, 8, 10, 2, 5)
        self.assertTrue(np.array_equal(res.loc[10, COLUMNAS].to_numpy(float), list(esperado.values())))
        self.assertTrue(np.array_equal(res.loc[12, COLUMNAS].to_numpy(float), list(esperado_inf.values()), equal_nan=True))

        self.assertEqual(res["pocos_pixeles_buenos"].tolist(), [False, True, False, False, False])
        self.assertEqual(res["sin_resultado"].tolist(), [False, False, False, True, False])   # 13 esta a ~1 km
        self.assertEqual(res["indices_no_finitos"].tolist(), [False, False, True, False, False])
        # sin calcular: pocos pixeles, punto lejos y fila de otra escena quedan en NaN
        self.assertTrue(res.loc[[11, 13, 14], COLUMNAS].isna().all().all())

    def test_escena_sin_producto(self):
        puntos = pd.DataFrame({"pass_id": ["ESCENA"], "lat": [-34.0], "lon": [-56.0]})
        for columna in COLUMNAS:
            puntos[columna] = np.nan
        for estado in ("sin_resultado", "pocos_pixeles_buenos", "indices_no_finitos"):
            puntos[estado] = False
        with mock.patch.object(ew, "download_pass_id_files", return_value=[]):
            ew.procesar_escena(puntos, "ESCENA", None, "bucket", ["prefijo"], 5, 5)
        self.assertTrue(puntos["sin_resultado"].all())


if __name__ == "__main__":
    unittest.main()
