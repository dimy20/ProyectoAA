"""Ventana alrededor de un pixel de un L2W: pixeles buenos, indices espectrales y estadisticas.

Lo usa tools/ac/extract_windows.py. Las formulas son las del proyecto: no cambiarlas como parte de un
mantenimiento.
"""

import numpy as np

PIXEL_BUENO = 0  # valor de l2_flags sin ninguna marca

BANDAS = ["B02", "B03", "B04", "B05", "B06", "B07"]
INDICES = ["ndci", "tres_bandas", "combinado", "green_rededge", "green_red", "mci"]
ESTADISTICAS = ["mean", "median", "iqr", "std"]


def recorte_ventana(i, j, shape, window_size):
    """Slices de la ventana window_size x window_size centrada en (i, j), recortada en los bordes de la grilla."""
    num_rows, num_cols = shape
    half = window_size // 2
    return (slice(max(i - half, 0), min(i + half + 1, num_rows)),
            slice(max(j - half, 0), min(j + half + 1, num_cols)))


def mascara_buenos(dl, sl):
    """Pixeles de la ventana con l2_flags == 0 y todas las bandas finitas."""
    mask_ventana = dl["l2_flags"].values[sl] == PIXEL_BUENO
    # l2_flags == 0 no garantiza que las bandas sean finitas
    for banda in BANDAS:
        mask_ventana &= np.isfinite(dl[banda].values[sl])
    return mask_ventana


def calcular_indices(B02, B03, B04, B05, B06, B07):
    """Indices espectrales por pixel, a partir de las reflectancias rhow de cada banda."""
    L4, L5, L6 = 665, 705, 740
    ndci = (B05 - B04) / (B05 + B04)
    tres_bandas = B07 * (0.1 * B04 - 0.1 * B05)
    combinado = B05 * (B06 + B04) / B02
    green_rededge = B03 / B06
    green_red = B03 / B04
    MCI = B05 - (B04 + (B06 - B04) * ((L5 - L4) / (L6 - L4)))

    return {
        "ndci": ndci,
        "tres_bandas": tres_bandas,
        "combinado": combinado,
        "green_rededge": green_rededge,
        "green_red": green_red,
        "mci": MCI,
    }


def estadisticas(valores):
    """[mean, median, iqr, std] de los valores, en el orden de ESTADISTICAS."""
    q25, q75 = np.percentile(valores, [25, 75])
    media = float(np.mean(valores))
    mediana = float(np.median(valores))
    iqr = float(q75 - q25)
    std = float(np.std(valores))
    return [media, mediana, iqr, std]


def calcular_ventana(dl, i, j, window_size, min_pixels):
    """Estadisticas de bandas e indices de la ventana centrada en el pixel (i, j) de un L2W abierto.

    Devuelve None si la ventana tiene menos de min_pixels pixeles buenos. Si no, devuelve
    (valores, indices_no_finitos): valores es un dict "<banda o indice>_<estadistica>" -> float, e
    indices_no_finitos indica si algun indice o alguna de sus estadisticas es inf, -inf o NaN.
    """
    sl = recorte_ventana(i, j, dl["l2_flags"].shape, window_size)
    mask_ventana = mascara_buenos(dl, sl)
    if mask_ventana.sum() < min_pixels:
        return None

    valores = {}
    pixeles = {banda: dl[banda].values[sl][mask_ventana] for banda in BANDAS}
    for banda in BANDAS:
        for s, v in zip(ESTADISTICAS, estadisticas(pixeles[banda])):
            valores[f"{banda}_{s}"] = v

    indices = calcular_indices(**pixeles)
    indices_no_finitos = any(not np.isfinite(v).all() for v in indices.values())
    for nombre, v_indice in indices.items():
        stats = estadisticas(v_indice)
        for s, v in zip(ESTADISTICAS, stats):
            valores[f"{nombre}_{s}"] = v
        if not np.isfinite(stats).all():
            indices_no_finitos = True

    return valores, bool(indices_no_finitos)
