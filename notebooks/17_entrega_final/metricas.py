"""Métricas del documento (sección 2.2.9).

M: concentración de clorofila-a medida in situ (µg/L)
E: concentración de clorofila-a estimada por el modelo (µg/L)
n: cantidad de observaciones
"""

import numpy as np


def mae(M, E):
    """Error absoluto medio (MAE), en µg/L.

    MAE = (1/n) · Σ |E − M|

    Cuanto más chico, mejor. Óptimo: 0.
    """
    return np.mean(np.abs(E - M))


def msa(M, E):
    """Mean Symmetric Accuracy (MSA), en %.

    X = (1/n) · Σ |log10(E / M)|
    MSA = 100 · (10^X − 1)

    Cuanto más chico, mejor. Óptimo: 0.
    """
    X = np.mean(np.abs(np.log10(E / M)))
    return 100 * (10 ** X - 1)


def beta(M, E):
    """Sesgo porcentual simétrico con signo (β), en %.

    Z = mediana(log10(E / M))
    β = 100 · signo(Z) · (10^|Z| − 1)

    Positivo: sobreestima. Negativo: subestima. Óptimo: 0.
    """
    Z = np.median(np.log10(E / M))
    return 100 * np.sign(Z) * (10 ** abs(Z) - 1)


def mnr(tabla):
    """Mean Normalized Ranking (MNR), en %.

    r'm = rm / C
    MNR = 100 · (1/N) · Σ r'm

    tabla: una fila por configuración y una columna por métrica (MAE, MSA y |β|).
    N: cantidad de métricas. C: cantidad de configuraciones.
    rm: puesto de la configuración en la métrica m (1 para la peor y C para la mejor;
    si empatan, se les da el puesto más alto).

    Cuanto más grande, mejor.
    """
    C = len(tabla)
    puestos = tabla.rank(method="max", ascending=False)
    return 100 * (puestos / C).mean(axis=1)


def franja(chla):
    """Franja de concentración (Tabla 2 del documento) según la chla medida."""
    if chla < 2.5:
        return "< 2,5"
    if chla < 8:
        return "2,5 a < 8"
    if chla <= 25:
        return "8 a 25"
    return "> 25"
