import time
from collections.abc import Hashable

import geopandas as gpd
import pandas as pd
import pystac
from pyproj import Transformer
from pystac_client import Client
from pystac_client.exceptions import APIError
from pystac_client.stac_api_io import StacApiIO
from shapely.geometry import shape
from shapely.prepared import prep
from tqdm import tqdm
from urllib3.util.retry import Retry

CATALOG_URL = "https://stac.dataspace.copernicus.eu/v1"
COLLECTION = "sentinel-2-l1c"

Matchup = tuple[pystac.Item, Hashable, pd.Timedelta]


def abrir_catalogo(
    url: str = CATALOG_URL,
    total: int = 5,
    backoff_factor: float = 2,
) -> Client:
    """Abre el catalogo STAC reintentando ante rate limit y errores 5xx."""
    # la API tira Rate Limit a veces: reintenta en vez de crashear
    retry = Retry(
        total=total,
        backoff_factor=backoff_factor,
        status_forcelist=[429, 502, 503, 504],
        respect_retry_after_header=True,
    )
    return Client.open(url, stac_io=StacApiIO(max_retries=retry))


def compute_matchups(
    cluster_points: gpd.GeoDataFrame,
    items: list[pystac.Item],
    max_dias: float = 5,
) -> tuple[list[Matchup], list[Hashable]]:
    tolerancia = pd.Timedelta(days=max_dias)
    puntos_wgs84 = cluster_points.to_crs("EPSG:4326").geometry
    # geometrias preparadas: contains() mucho mas rapido
    geometrias = {item.id: prep(shape(item.geometry)) for item in items}

    matchups = []
    sin_cobertura = []   # puntos que tenian escena en fecha pero ninguna los contiene
    for index, fila in cluster_points.iterrows():
        fecha = fila["fecha"]
        punto = puntos_wgs84.loc[index]
        best_diff = tolerancia   # threshold AND reset, per sample
        best_item = None
        hubo_en_fecha = False

        for item in items:
            fecha_satelite = pd.Timestamp(item.datetime).tz_localize(None)
            diff = abs(fecha_satelite - fecha)
            if diff > tolerancia:
                continue
            hubo_en_fecha = True

            # el cambio importante!!
            if not geometrias[item.id].contains(punto):
                continue

            if diff <= best_diff:
                best_diff = diff
                best_item = item

        if best_item is not None:
            matchups.append((best_item, index, best_diff))
        elif hubo_en_fecha:
            sin_cobertura.append(index)
    return matchups, sin_cobertura


def buscar_items(
    catalogo: Client,
    cluster_points: gpd.GeoDataFrame,
    max_dias: float = 5,
    collection: str = COLLECTION,
    max_retries: int = 5,
    base_delay: float = 5,
    tol: float = 0.001, 
    
    desc: str = "Searching months",
) -> dict[str, pystac.Item]:
    """Escenas STAC que cubren el bbox de los puntos, mes a mes, con +-max_dias de margen.

    Devuelve un dict item.id -> item. Reintenta con backoff exponencial ante APIError.
    """
    to_wgs84 = Transformer.from_crs(cluster_points.crs, "EPSG:4326", always_xy=True)
    xmin, ymin, xmax, ymax = cluster_points.total_bounds
    xmin, ymin = to_wgs84.transform(xmin, ymin)
    xmax, ymax = to_wgs84.transform(xmax, ymax)
    bbox = [xmin - tol, ymin - tol, xmax + tol, ymax + tol]

    margen = pd.Timedelta(days=max_dias)
    months_with_samples = cluster_points["fecha"].dt.to_period("M").unique()
    items_by_id = {}

    for month in tqdm(months_with_samples, desc=desc):
        start = (month.start_time - margen).strftime("%Y-%m-%d")
        end = (month.end_time + margen).strftime("%Y-%m-%d")

        for attempt in range(max_retries):
            try:
                search = catalogo.search(
                    collections=[collection],
                    datetime=f"{start}/{end}",
                    bbox=bbox,
                )

                # Force the request inside the try
                for item in search.items():
                    items_by_id[item.id] = item

                break  # success

            except APIError:
                if attempt == max_retries - 1:
                    raise

                delay = base_delay * (2 ** attempt)

                print(
                    f"\nAPI error for {start}/{end}. "
                    f"Retrying in {delay}s "
                    f"({attempt + 1}/{max_retries})..."
                )

                time.sleep(delay)

        # Small delay even after successful requests
        time.sleep(1)

    return items_by_id


def asignar_matchups(
    gdf: gpd.GeoDataFrame,
    matchups: list[Matchup],
) -> gpd.GeoDataFrame:
    """Agrega pass_id y delta (str del Timedelta) y deja solo los puntos con matchup."""
    gdf_copy = gdf.copy()
    gdf_copy["pass_id"] = None
    gdf_copy["delta"] = None

    for item, index, delta in matchups:
        gdf_copy.loc[index, "delta"] = str(delta)
        gdf_copy.loc[index, "pass_id"] = item.id

    return gdf_copy[gdf_copy["pass_id"].notna()].copy()
