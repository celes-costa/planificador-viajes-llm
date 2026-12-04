"""Ubica en OpenStreetMap los dos lugares que la búsqueda general resolvió mal.

En la primera pasada (geocodificar_osm.py), Nominatim confundió:
  - VLC-WV-06 Jardí del Túria  → una plaza de La Pobla de Vallbona (comarca del Camp de Túria), a 20 km.
  - RIO-WV-19 Aprazível        → la calle Monte Aprazível de Tomás Coelho, a 14 km.
Aquí se buscan con consultas más precisas y con comprobaciones antes de guardar:
  - Jardí del Túria: solo se acepta un resultado a menos de 4 km del centro de València. El jardín ocupa el
    antiguo cauce (unos 7 km), así que el punto es representativo del parque, no de una entrada concreta.
  - Aprazível: dirección publicada por la Guía Michelin (Rua Aprazível 62, Santa Teresa, CEP 20241-270).
    Solo se acepta si el resultado está en Santa Teresa.
Imprime un enlace para comprobar cada punto en openstreetmap.org. Necesita conexión a Internet.

Uso:  python scripts/ubicaciones_revisadas_osm.py
Datos © colaboradores de OpenStreetMap (licencia ODbL).
"""
from __future__ import annotations

import json
import math
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "knowledge_base" / "coordenadas.json"
UA = "Itinera-caso-practico-IEP/1.0 (prototipo academico; uso puntual)"

VALENCIA = (39.4699, -0.3763)
RIO_SANTA_TERESA = (-22.9200, -43.1880)

BUSQUEDAS = [
    # (id, parámetros de Nominatim, centro, radio máximo en km, texto que debe aparecer en el resultado)
    ("VLC-WV-06", {"q": "Jardí del Túria, València"}, VALENCIA, 4, "València"),
    ("VLC-WV-06", {"q": "Jardín del Turia, Valencia"}, VALENCIA, 4, "Val"),
    ("RIO-WV-19", {"street": "62 Rua Aprazível", "city": "Rio de Janeiro", "country": "Brasil"}, RIO_SANTA_TERESA, 3, "Santa Teresa"),
    ("RIO-WV-19", {"q": "Rua Aprazível, Santa Teresa, Rio de Janeiro"}, RIO_SANTA_TERESA, 3, "Santa Teresa"),
]


def km(a, b) -> float:
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    dp, dl = p2 - p1, math.radians(b[1] - a[1])
    return 2 * 6371 * math.asin(math.sqrt(math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2))


def buscar(params: dict, centro, radio_km: float):
    d = radio_km / 111
    lat, lon = centro
    full = {**params, "format": "json", "limit": 3, "viewbox": f"{lon - d},{lat + d},{lon + d},{lat - d}", "bounded": 1}
    req = urllib.request.Request("https://nominatim.openstreetmap.org/search?" + urllib.parse.urlencode(full), headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> None:
    coords = json.loads(OUT.read_text(encoding="utf-8"))
    hechos = set()
    for cid, params, centro, radio, debe in BUSQUEDAS:
        if cid in hechos or cid in coords:
            continue
        try:
            hits = buscar(params, centro, radio)
        except Exception as exc:  # noqa: BLE001
            print(f"{cid}: error de red ({exc})")
            hits = []
        time.sleep(1.2)
        for h in hits:
            p = (float(h["lat"]), float(h["lon"]))
            nombre = h.get("display_name", "")
            if km(centro, p) <= radio and debe in nombre:
                consulta = params.get("q") or ", ".join(params.values())
                coords[cid] = {"lat": p[0], "lon": p[1], "fuente": "OpenStreetMap", "referencia": nombre[:160], "consulta": consulta}
                hechos.add(cid)
                print(f"{cid}: OK ← {nombre[:110]}")
                print(f"    Compruébalo: https://www.openstreetmap.org/?mlat={p[0]:.5f}&mlon={p[1]:.5f}#map=17/{p[0]:.5f}/{p[1]:.5f}")
                break
        else:
            print(f"{cid}: sin resultado con «{params.get('q') or params.get('street')}»")
    OUT.write_text(json.dumps(dict(sorted(coords.items())), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nTotal con coordenadas: {len(coords)}")


if __name__ == "__main__":
    main()
