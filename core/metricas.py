"""Métricas de Barreneche et al. (2023), sección 2.5.

M: Concentracion observada
E: Concentracion estimada
Unidad: µg/L (equivalente a mg/m³)

Las metricas de regresion se basan en log10(E/M), E/M > 0.

"""

import numpy as np
from scipy.stats import theilslopes

UMBRAL = 8  # µg/L; corte entre clorofila baja y alta en las métricas de clasificación


def msa(M, E):
    """Mean Symmetric Accuracy (%): 100 · (10^mean|log10(E/M)| − 1). Óptimo: 0."""
    q = np.log10(E / M)
    return 100 * (10 ** np.mean(np.abs(q)) - 1)


def epsilon(M, E):
    """Median Symmetric Accuracy ε (%): 100 · (10^median|log10(E/M)| − 1). Óptimo: 0."""
    q = np.log10(E / M)
    return 100 * (10 ** np.median(np.abs(q)) - 1)


def beta(M, E):
    """Symmetric Signed Percentage Bias β (%). Óptimo: 0; positivo sobreestima, negativo subestima."""
    z = np.median(np.log10(E / M))
    return 100 * np.sign(z) * (10 ** abs(z) - 1)


def pendiente(M, E):
    """Pendiente S de log10(E) = I + S · log10(M), por Theil-Sen. Óptimo: 1."""
    return theilslopes(np.log10(E), np.log10(M))[0]


def intercepto(M, E):
    """Intercepto I de log10(E) = I + S · log10(M), por Theil-Sen. Óptimo: 0."""
    return theilslopes(np.log10(E), np.log10(M))[1]


def sensibilidad(M, E, umbral=UMBRAL):
    """TP / (TP + FN): fracción de los casos altos (M >= umbral) que se predicen altos."""
    pos, pred = M >= umbral, E >= umbral
    return (pred & pos).sum() / max(pos.sum(), 1)


def especificidad(M, E, umbral=UMBRAL):
    """TN / (TN + FP): fracción de los casos bajos (M < umbral) que se predicen bajos."""
    pos, pred = M >= umbral, E >= umbral
    return (~pred & ~pos).sum() / max((~pos).sum(), 1)


def youden_j(M, E, umbral=UMBRAL):
    """Estadístico J de Youden = sensibilidad + especificidad - 1. Óptimo: 1."""
    return sensibilidad(M, E, umbral) + especificidad(M, E, umbral) - 1


def mnr(desviaciones):
    """Mean Normalized Ranking (%) de cada esquema; mayor es mejor.

    `desviaciones` es un DataFrame con un esquema por fila y una métrica por columna, ya expresada
    como desviación absoluta del óptimo (MSA, ε, |β|, |I|, |S - 1|). Cada columna se rankea con 1 para
    el peor y C (número de esquemas) para el mejor, con el rango máximo en los empates. El MNR es
    100 · mean(rango / C) sobre las métricas. Es relativo al conjunto de esquemas que se compara.
    """
    C = len(desviaciones)
    rangos = desviaciones.rank(method="max", ascending=False)
    return 100 * (rangos / C).mean(axis=1)
