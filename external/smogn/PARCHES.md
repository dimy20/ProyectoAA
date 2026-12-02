# smogn: copia corregida

Copia de la versión de desarrollo de [nickkunz/smogn](https://github.com/nickkunz/smogn), commit `e4e5e4a` (rama `master`, 2022-06-14), con licencia GPLv3 (ver `LICENSE`). Se incluyen `smogn/`, `setup.py`, `README.md` y `LICENSE`. Los datos, ejemplos e imágenes del repositorio original quedaron afuera.

La versión publicada en PyPI (0.1.2) y la de desarrollo fallan con NumPy 2.4. Se corrigió solamente lo necesario, sin cambiar fórmulas ni el orden de los números aleatorios.

| Archivo | Cambio | Motivo |
|---|---|---|
| `box_plot_stats.py` | `np.quantile(..., interpolation="midpoint")` → `method="midpoint"` | NumPy 2.4 eliminó el argumento `interpolation`. `method` es su reemplazo y calcula lo mismo. |
| `over_sampling.py` (líneas 255 y 371) | `int(np.random.choice(..., size=1))` → `int(np.random.choice(..., size=1)[0])` | NumPy 2.4 ya no convierte a escalar un array de un elemento. Es el mismo sorteo. |
| `over_sampling.py` (líneas 331 y 441) | `float(np.random.normal(..., size=1) * t_pert)` → `float(np.random.normal(..., size=1)[0] * t_pert)` | Mismo motivo. Es el mismo sorteo. |
| `over_sampling.py` (línea 480) | Se agrega `data_new[data_new.columns[j]] = data_new.iloc[:, j].astype(object)` antes de devolver los códigos de cada atributo nominal a su texto original | Con pandas 3, escribir texto en una columna numérica con `.iloc` da `TypeError`. Pasar la columna a `object` permite el reemplazo. Los códigos y su correspondencia con las categorías no cambian. |
| `over_sampling.py` (línea 237) | `synth_matrix = np.ndarray(...)` → `np.zeros(...)` | El cálculo del `y` sintético lee la columna `y` de esta matriz antes de escribirla. Con `np.ndarray` esa celda contiene memoria sin inicializar y el resultado cambia entre ejecuciones aunque se fijen las semillas. Con ceros es reproducible. |

## Verificación

Se corrió el código original (solo con el cambio a `np.zeros`, sin el cual no es reproducible) con NumPy 2.2.6 y pandas 2.2.3, y esta copia con NumPy 2.4.6 y pandas 3.0.5. Se usaron los `train.csv` de `data/splits_2/targets/` de los cuatro tipos, con `k` 3/5, `rel_coef` 0.5/1.0 y `samp_method` balance/extreme. Las 32 salidas son idénticas.

## Reproducibilidad

El parámetro `seed` de la versión de desarrollo no se usa: `smoter` no se lo pasa a `over_sampling`, y además vuelve a fijar la semilla antes de cada muestra sintética. Los notebooks fijan `np.random.seed` y `random.seed` una vez antes de cada llamada a `smoter`.

## Comportamientos de la librería original que se conservaron

No se corrigieron porque cambiarían la lógica del método:

- En el `y` sintético por interpolación, el bucle que calcula las distancias `a` y `b` se sobrescribe en cada atributo. Solo cuenta el último, que es la propia columna `y` (que vale 0). Resultado: el `y` sintético queda como `2·y1·y2 / (y1 + y2)` de los dos casos originales y no depende de la posición interpolada.
- Si `a == b`, se calcula `y1 + y2 / 2` (sin paréntesis) en lugar de `(y1 + y2) / 2`.
- En el submuestreo, `data.drop(omit_index)` se aplica sobre todo el conjunto y no solo sobre el grupo "normal".

## Atributos nominales con pandas 3 (2026-10-24)

Con pandas 3 el texto se lee con tipo `str`, y `smoter` solo trata como nominales las columnas `object`, `bool` o `datetime64`. Los notebooks pasan las columnas de texto (`estacion`, `tipo`) a `object` antes de llamar a `smoter`. Se verificó con los train de `data/split_entrega3/` (cuatro tipos y todos juntos, con y sin `estacion`/`tipo`) que las categorías sintéticas son siempre valores existentes, que no hay valores no finitos y que dos ejecuciones con la misma semilla dan el mismo resultado.
