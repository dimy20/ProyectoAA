"""Visualizaciones de las métricas de Barreneche et al. (2023), sin cálculo de métricas ni rutas fijas.

Consumen tablas ya calculadas (ver `core/metricas.py`). Todas devuelven figura y ejes, guardan la
imagen solo si se pasa `archivo` y aceptan `mostrar=False`.
"""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

COLORES_VARIABLES = {"satelital": "#9ca3af", "satelital+clima24": "#2563eb", "satelital+clima48": "#0f766e"}
MARCADORES_MODELO = {"Random Forest": "o", "ExtraTrees": "s", "MDN": "^"}
GRIS = "#6b7280"
ROJO = "#b91c1c"


def _terminar(fig, archivo, mostrar):
    if archivo is not None:
        archivo.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(archivo, dpi=150, bbox_inches="tight")
    if mostrar:
        plt.show()


def barras_metrica(tabla, etiqueta, ylim, *, decimales=1, sufijo="", lineas=(), nota=None,
                   colores=COLORES_VARIABLES, ancho=8, leyenda_ambito=True, archivo=None, mostrar=True):
    """Barras de una métrica global por modelo (eje x) y combinación de variables (color).

    `tabla` tiene un modelo por fila, con índice (familia, ambito), y una combinación de variables
    por columna; solo se dibujan esas filas y columnas. Las barras de ámbito `todo` van rayadas y
    se admiten valores negativos. `ylim` es (mínimo, máximo).

    `leyenda_ambito=False` oculta la leyenda de ámbito (cuando todos los modelos son del mismo ámbito).

    `lineas` es una lista de (valor, texto, estilo, color, lado, desplazamiento) para marcar
    referencias; `lado` es "der" o "izq". `nota` es un texto en la esquina superior izquierda.
    """
    grupos = list(tabla.index)
    columnas = list(tabla.columns)
    w = 0.81 / len(columnas)
    dy = 0.012 * (ylim[1] - ylim[0])
    fig, ax = plt.subplots(figsize=(ancho, 4.6))
    for j, k in enumerate(columnas):
        for i, g in enumerate(grupos):
            v, x = tabla.loc[g, k], i + (j - (len(columnas) - 1) / 2) * w
            ax.bar(x, v, w, color=colores[k], hatch="///" if g[1] == "todo" else None, edgecolor="white", linewidth=0)
            ax.text(x, v + dy if v >= 0 else v - dy, f"{v:.{decimales}f}{sufijo}",
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=7)
    if ylim[0] < 0:
        ax.axhline(0, color="k", lw=0.8)
    for valor, texto, estilo, color, lado, desp in lineas:
        ax.axhline(valor, color=color, ls=estilo, lw=1.2)
        ax.text(len(grupos) - 0.5 if lado == "der" else -0.45, valor + desp, texto,
                ha="right" if lado == "der" else "left", fontsize=8, color=color,
                zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    if nota:
        ax.text(-0.45, ylim[1] - 0.04 * (ylim[1] - ylim[0]), nota, fontsize=8, color="#4b5563", va="top")
    ax.set_xticks(range(len(grupos)))
    ax.set_xticklabels([f"{f}\n{a}" for f, a in grupos], fontsize=8)
    ax.set_ylabel(etiqueta)
    ax.set_ylim(*ylim)
    ax.spines[["top", "right"]].set_visible(False)
    leyenda_vars = ax.legend(handles=[Patch(facecolor=colores[k], label=k) for k in columnas], title="variables",
                             fontsize=8, title_fontsize=8, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    if leyenda_ambito:
        ax.add_artist(leyenda_vars)
        ax.legend(handles=[Patch(facecolor=GRIS, edgecolor="white", label="por_cuerpo: un modelo por cada cuerpo de agua"),
                           Patch(facecolor=GRIS, edgecolor="white", hatch="///", label="todo: un solo modelo con los cuatro tipos juntos")],
                  title="ámbito del modelo", fontsize=8, title_fontsize=8, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.31))
    fig.tight_layout()
    _terminar(fig, archivo, mostrar)
    return fig, ax


def mapa_calor_por_tipo(tabla, titulo, *, vmin=0, vmax=0.6, decimales=2, umbral_texto=0.35,
                        figsize=(7, 6.5), cmap="Blues", archivo=None, mostrar=True):
    """Mapa de calor de una métrica por modelo (filas) y tipo de cuerpo de agua (columnas).

    Las filas con índice en tupla se rotulan uniendo sus partes con " · ". El texto de una celda
    es blanco cuando su valor supera `umbral_texto`.
    """
    valores = tabla.values
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(valores, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(tabla.shape[1]))
    ax.set_xticklabels(tabla.columns)
    ax.set_yticks(range(tabla.shape[0]))
    ax.set_yticklabels([" · ".join(o) if isinstance(o, tuple) else str(o) for o in tabla.index], fontsize=7)
    for i in range(tabla.shape[0]):
        for j in range(tabla.shape[1]):
            ax.text(j, i, f"{valores[i, j]:.{decimales}f}", ha="center", va="center", fontsize=7,
                    color="white" if valores[i, j] > umbral_texto else "black")
    ax.set_title(titulo, fontsize=10)
    fig.tight_layout()
    if archivo is not None:
        archivo.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(archivo, dpi=150)
    if mostrar:
        plt.show()
    return fig, ax


def sensibilidad_vs_especificidad(datos, *, colores=COLORES_VARIABLES, marcadores=MARCADORES_MODELO,
                                  zoom=((0, 30), (25, 75)), posicion_nota=(14, 66), archivo=None, mostrar=True):
    """Sensibilidad contra 1  especificidad, como la Fig. 7 del paper: lo mejor es arriba a la izquierda.

    `datos` tiene una fila por modelo con las columnas familia, ambito, combinacion, sens, spec y J
    (sens y spec en [0, 1]). Relleno = `por_cuerpo`, hueco = `todo`. A la izquierda va la escala
    completa y a la derecha un zoom, donde se anota el modelo con mayor J. La cruz en el origen es
    predecir siempre la mediana.
    """
    familias = list(dict.fromkeys(datos.familia))
    mejor = datos.sort_values("J").iloc[-1]
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.4))
    for ax, (xlim, ylim, titulo) in zip(axs, [((0, 100), (0, 100), "Escala completa (como en el paper)"), (*zoom, "Zoom")]):
        ax.plot([0, 100], [0, 100], "k-", lw=1, zorder=1)
        for _, r in datos.iterrows():
            col = colores[r.combinacion]
            ax.scatter(100 * (1 - r.spec), 100 * r.sens, s=75, marker=marcadores[r.familia], zorder=3, linewidth=1.8,
                       facecolor="white" if r.ambito == "todo" else col, edgecolor=col)
        ax.scatter(0, 0, marker="x", color="k", s=50, zorder=3)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_title(titulo, fontsize=10)
        ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.set_xlabel("1 − Especificidad")
        ax.set_ylabel("Sensibilidad")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axs[1].annotate(f"{mejor.familia} · {mejor.ambito} · {mejor.combinacion}\nJ = {mejor.J:.2f}",
                    (100 * (1 - mejor.spec), 100 * mejor.sens), xytext=posicion_nota, fontsize=8,
                    arrowprops=dict(arrowstyle="-", color="#4b5563"))
    fig.suptitle("Sensibilidad vs 1 − Especificidad (umbral 8 µg/L): mejor, arriba a la izquierda", fontsize=11)
    h = lambda **k: Line2D([0], [0], linestyle="", markersize=8, **k)
    fig.legend(handles=[h(marker="o", markerfacecolor=c, markeredgecolor=c, label=k) for k, c in colores.items()],
               title="variables", loc="upper left", bbox_to_anchor=(0.08, 0.02), frameon=False, fontsize=8, title_fontsize=8)
    fig.legend(handles=[h(marker=marcadores[f], markerfacecolor=GRIS, markeredgecolor=GRIS, label=f) for f in familias],
               title="modelo", loc="upper left", bbox_to_anchor=(0.34, 0.02), frameon=False, fontsize=8, title_fontsize=8)
    fig.legend(handles=[h(marker="o", markerfacecolor=GRIS, markeredgecolor=GRIS, label="por_cuerpo (un modelo por cuerpo)"),
                        h(marker="o", markerfacecolor="white", markeredgecolor=GRIS, markeredgewidth=1.8,
                          label="todo (un modelo con los cuatro tipos)"),
                        h(marker="x", color="k", label="predecir siempre la mediana")],
               title="ámbito del modelo", loc="upper left", bbox_to_anchor=(0.52, 0.02), frameon=False, fontsize=8, title_fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _terminar(fig, archivo, mostrar)
    return fig, axs
