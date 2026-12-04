"""Utilidades de ubicación: coordenadas de los lugares, distancias y enlaces de navegación.

Las coordenadas salen de data/knowledge_base/coordenadas.json (Wikivoyage y, si faltan, OpenStreetMap).
Las distancias son en línea recta (fórmula del haversine): orientan sobre lo cerca o lejos que quedan dos
lugares, pero no son el recorrido real a pie ni en transporte, y así se indica en la interfaz.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from urllib.parse import urlencode

EARTH_RADIUS_KM = 6371.0


def load_coords(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def location_for(activity, coords: dict) -> dict | None:
    """Primera fuente de la actividad que tiene coordenadas (o None si ninguna la tiene)."""
    return next((coords[f] for f in activity.fuentes if f in coords), None)


def distance_km(a: dict, b: dict) -> float:
    """Distancia en línea recta entre dos puntos {lat, lon}, en kilómetros."""
    lat1, lon1, lat2, lon2 = map(math.radians, (a["lat"], a["lon"], b["lat"], b["lon"]))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(h))


def format_distance(km: float) -> str:
    """'650 m' por debajo de 1 km (redondeado a 50 m); '2,4 km' a partir de ahí."""
    if km < 1:
        return f"{max(50, round(km * 1000 / 50) * 50)} m"
    return f"{km:.1f} km".replace(".", ",")


def directions_url(loc: dict) -> str:
    """Enlace de Google Maps con la ruta hasta el lugar desde la ubicación actual del usuario."""
    return "https://www.google.com/maps/dir/?" + urlencode({"api": 1, "destination": f"{loc['lat']:.6f},{loc['lon']:.6f}"})


def day_legs(day, coords: dict) -> list[float | None]:
    """Distancia entre cada actividad y la siguiente (None si a alguna de las dos le falta ubicación)."""
    locs = [location_for(a, coords) for a in day.actividades]
    return [distance_km(x, y) if x and y else None for x, y in zip(locs, locs[1:])]


def search_url(query: str) -> str:
    """Búsqueda en Google Maps por nombre, para los lugares sin coordenadas fiables (no inventa la ubicación)."""
    return "https://www.google.com/maps/search/?" + urlencode({"api": 1, "query": query})
