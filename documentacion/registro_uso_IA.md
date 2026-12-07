# Registro de uso de inteligencia artificial generativa

## Declaración

En este trabajo declaramos que utilizamos herramientas de inteligencia artificial generativa (Claude y ChatGPT) como apoyo durante el desarrollo del proyecto.

La IA se usó como asistente para programar, depurar, reorganizar código, verificar métricas, ayudar a preparar el código para tablas y figuras y obtener orientación técnica sobre el servidor institucional.

Las decisiones del proyecto fueron tomadas por el equipo. Revisamos y verificamos todo el contenido generado con IA antes de incorporarlo, y lo adaptamos cuando hizo falta.

## Prompts, respuestas y uso

Los prompts se presentan resumidos y reconstruidos, porque no se conservó su texto literal.

### 1. Descarga de imágenes Sentinel-2 desde Copernicus

- Prompt: ¿Cómo podemos encontrar y descargar desde Copernicus Data Space Ecosystem el producto Sentinel-2 L1C correspondiente a cada fecha y punto de medición, teniendo en cuenta que una misma adquisición puede tener varias versiones reprocesadas?
- Respuesta: explicó cómo identificar cada adquisición por satélite, hora y tile, y cómo consultar el catálogo de CDSE para quedarse con la versión más reciente. Propuso código para la búsqueda y la descarga autenticada del producto, que se revisó e incorporó en `core/cdse.py` y `notebooks/09_acolite/01_descarga_l1c_scenes.ipynb`.
- Uso: comprobamos sobre los matchups reales que cada adquisición tuviera un producto asociado y revisamos los casos sin producto o fuera de línea.

### 2. Qué producto usar y corrección atmosférica con ACOLITE

- Prompt: ¿Qué diferencia hay entre usar los productos L1C y aplicar nosotros la corrección atmosférica con ACOLITE, y cómo podemos ejecutar ACOLITE de forma automática sobre muchas escenas sin volver a procesar lo que ya está hecho si la corrida se corta?
- Respuesta: explicó que L1C es reflectancia en el tope de la atmósfera y que ACOLITE genera productos L2R y L2W, este último con la reflectancia del agua (`rhow`) y las banderas de calidad. Propuso código para descargar cada escena una vez, ejecutar ACOLITE con un archivo de configuración y registrar el estado de cada recorte para poder reanudar. Se revisó e incorporó en `tools/ac/run_acolite.py`, `core/ac_tools.py` y `Dockerfile.acolite`.
- Uso: el equipo definió las configuraciones de ACOLITE (`experiments/acolite/*.yaml`) y comparó sus resultados en `notebooks/09_acolite/05_comparacion_configuraciones.ipynb`. Probamos con un subconjunto de escenas antes de la corrida completa y revisamos los productos con los notebooks de `notebooks/09_acolite/post_descarga/`.

### 3. Agrupamiento de puntos para procesar recortes de escena

- Prompt: Una escena Sentinel-2 cubre un área muy grande y nuestros puntos están en zonas concretas. ¿Cómo podemos agrupar los puntos cercanos de una misma escena para procesar solo recortes alrededor de ellos?
- Respuesta: sugirió un agrupamiento jerárquico con enlace simple sobre coordenadas UTM y un umbral de distancia, y luego calcular una caja con margen alrededor de cada grupo. Advirtió que el enlace simple puede encadenar puntos y generar cajas más grandes que el umbral. El código se incorporó en `core/ac_tools.py` (`split_points` y `scene_box`).
- Uso: el equipo eligió el umbral de 20 km y el margen de la caja. Revisamos el tamaño de los recortes resultantes en `notebooks/09_acolite/04_tamanios_scene_box.ipynb`.

### 4. Distancia entre los puntos de medición y las estaciones meteorológicas

- Prompt: ¿Cómo podemos asignar a cada punto de medición la estación meteorológica más cercana y ver qué tan lejos queda cada grupo de puntos de su estación?
- Respuesta: sugirió usar una unión espacial por vecino más cercano (`sjoin_nearest` de GeoPandas) en un sistema de coordenadas métrico, calcular la distancia en kilómetros y resumirla por grupo. 
- Uso: lo aplicamos en `notebooks/09.1_datos_climaticos/datos_clima.ipynb` y `union_dataset_final.ipynb`. Con las distancias obtenidas, el equipo decidió qué estación asignar a cada grupo antes de unir los datos meteorológicos.


