"""Discover Sentinel-2 L1C products in the CDSE catalogue."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
import requests
from tqdm.auto import tqdm

if TYPE_CHECKING:  # solo para anotaciones: el runner de ACOLITE importa este modulo sin pystac instalado
    import pystac

CATALOGUE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"


def stamp_and_tile_from_name(name: str) -> tuple[str, str] | None:
    """('20220101T135111', '21HUD') desde un nombre S2 (S2A_MSIL1C_<hora>_..._T21HUD_...), o None."""
    parts = name.split("_")
    if len(parts) >= 5 and parts[1].startswith("MSIL"):
        tile = next(p[1:] for p in parts if p.startswith("T") and len(p) == 6)
        return parts[2], tile
    return None


def sensing_and_tile(item: pystac.Item) -> tuple[str, str]:
    """Return ('20220101T135111', '21HUD') for a Sentinel-2 STAC item.

    Planetary Computer ids look like S2A_MSIL2A_20220101T135111_R024_T21HUD_...,
    the same timestamp as the SAFE name. Otherwise fall back to properties.
    """
    parsed = stamp_and_tile_from_name(item.id)
    if parsed is not None:
        return parsed
    tile = item.properties.get("s2:mgrs_tile") or item.properties.get("grid:code", "").replace("MGRS-", "")
    # datatake sensing start, as used in the SAFE name
    dt = item.properties.get("s2:datatake_id", "")  # e.g. GS2A_20220101T135111_034220_N03.01
    stamp = dt.split("_")[1] if "_" in dt else item.datetime.strftime("%Y%m%dT%H%M%S")
    return stamp, tile


def find_l1c(stamp: str, tile: str) -> dict | None:
    """Query CDSE (anonymous) for the L1C product with this sensing time and tile."""
    flt = (
        "Collection/Name eq 'SENTINEL-2' "
        f"and contains(Name,'MSIL1C_{stamp}') and contains(Name,'_T{tile}_')"
    )
    r = requests.get(CATALOGUE, params={"$filter": flt, "$top": 20}, timeout=60)
    r.raise_for_status()
    products = [p for p in r.json()["value"] if p["Name"].endswith(".SAFE")]
    if not products:
        return None
    # if reprocessed, prefer the most recent processing baseline / production time
    products.sort(key=lambda p: p["Name"].split("_")[3] + p["Name"].split("_")[-1])
    best = products[-1]
    return {"name": best["Name"], "id": best["Id"], "online": best.get("Online", True)}


def scene_key(name: str) -> tuple[str, str, str]:
    """(satelite, hora de adquisicion, tile) de un pass_id o nombre de producto S2.

    Identifica la adquisicion: una misma escena puede reprocesarse y cambiar la baseline y la
    fecha de generacion del nombre, asi que comparar nombres completos pierde escenas.
    """
    parts = name.split("_")
    return parts[0], parts[2], parts[5]


def productos_l1c(
    pass_ids: list[str],
    conocidos: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Resuelve el producto L1C de CDSE de cada pass_id.

    Devuelve (DataFrame name,id,online, pass_ids sin producto). Las escenas cuya clave
    (satelite, hora, tile) ya esta en `conocidos` (mismas columnas) no se consultan.
    """
    cache = {}
    if conocidos is not None:
        cache = {scene_key(row["name"]): row.to_dict() for _, row in conocidos.iterrows()}

    products, faltan = {}, []
    for pass_id in tqdm(pass_ids, desc="Matching L1C"):
        key = scene_key(pass_id)
        l1c = cache.get(key)
        if l1c is None:
            stamp, tile = stamp_and_tile_from_name(pass_id)
            try:
                l1c = find_l1c(stamp, tile)
            except requests.RequestException as e:
                print(f"[{pass_id}] CDSE query failed: {e}")
                faltan.append(pass_id)
                continue
            if l1c is None:
                print(f"[{pass_id}] no L1C found for {stamp} T{tile}")
                faltan.append(pass_id)
                continue
        products[key] = {"name": l1c["name"], "id": l1c["id"], "online": l1c["online"]}

    return pd.DataFrame(list(products.values()), columns=["name", "id", "online"]), faltan
