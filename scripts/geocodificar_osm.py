"""Completa con OpenStreetMap (Nominatim) las coordenadas que Wikivoyage no publica.

Para cada fragmento de lugar sin coordenadas en data/knowledge_base/coordenadas.json busca su nombre
original en Nominatim, limitado a un recuadro alrededor de la ciudad para evitar homónimos de otros
lugares. Respeta la política de uso de Nominatim: 1 petición por segundo y un User-Agent identificable.
Lo que no encuentra se queda sin ubicación (no se inventa). Necesita conexión a Internet.

Uso:  python scripts/geocodificar_osm.py
Los datos de OpenStreetMap se publican con licencia ODbL: © colaboradores de OpenStreetMap.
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
PAUSA_S = 1.2

# Centro aproximado de cada ciudad y radio máximo admitido (km)
CIUDAD = {"VLC": (39.4699, -0.3763, 30), "MDE": (6.2442, -75.5812, 25), "RIO": (-22.9068, -43.1729, 30), "KIO": (35.0116, 135.7681, 30)}

# Nombre original con el que buscar cada fragmento (revisado a mano a partir del texto del fragmento)
CONSULTAS = {
    "VLC-WV-06": ["Jardí del Túria, València", "Jardín del Turia, Valencia"],
    "VLC-WV-19": ["Parc Natural de l'Albufera, València", "Albufera, Valencia"],
    "MDE-WV-01": ["Museo de Antioquia, Medellín", "Plaza Botero, Medellín"],
    "MDE-WV-02": ["Museo Universitario Universidad de Antioquia, Medellín", "Universidad de Antioquia, Medellín"],
    "MDE-WV-03": ["Museo Interactivo EPM, Medellín", "Parque de los Deseos, Medellín"],
    "MDE-WV-04": ["Parque de los Deseos, Medellín", "Planetario de Medellín"],
    "MDE-WV-05": ["Jardín Botánico de Medellín", "Jardín Botánico Joaquín Antonio Uribe"],
    "MDE-WV-06": ["Estación Santo Domingo Savio, Medellín", "Santo Domingo Savio, Medellín"],
    "MDE-WV-07": ["San Félix, Bello, Antioquia"],
    "MDE-WV-08": ["Verdeo, Medellín"],
    "MDE-WV-09": ["Mondongo's, Medellín"],
    "MDE-WV-10": ["Pastelería Santa Elena, Medellín"],
    "MDE-WV-11": ["El Cielo, Medellín"],
    "MDE-WV-13": ["Casa Gardeliana, Medellín"],
    "MDE-WV-14": ["Parque Explora, Medellín"],
    "MDE-WV-15": ["Parque Arví, Medellín", "Parque Ecológico Arví"],
    "MDE-WV-16": ["Comuna 13, Medellín", "San Javier, Medellín"],
    "MDE-WV-17": ["Pueblito Paisa, Medellín", "Cerro Nutibara, Medellín"],
    "MDE-WV-18": ["Lenteja Express, Medellín"],
    "MDE-WV-19": ["Hato Viejo, Medellín"],
    "MDE-WV-20": ["Casa Museo Otraparte, Envigado"],
    "RIO-WV-06": ["Pedra Bonita, Rio de Janeiro"],
    "RIO-WV-07": ["Pedra da Gávea, Rio de Janeiro"],
    "RIO-WV-09": ["Gula Gula, Rio de Janeiro"],
    "RIO-WV-10": ["Carretão, Rio de Janeiro"],
    "RIO-WV-13": ["Carioca da Gema, Rio de Janeiro"],
    "RIO-WV-16": ["Praça General Osório, Rio de Janeiro"],
    "RIO-WV-18": ["Feira de São Cristóvão, Rio de Janeiro", "Centro Luiz Gonzaga de Tradições Nordestinas"],
    "RIO-WV-19": ["Aprazível, Rio de Janeiro"],
    "RIO-WV-20": ["Espírito Santa, Rio de Janeiro"],
    "KIO-WV-04": ["Musashi Sushi, Kyoto"],
    "KIO-WV-10": ["Philosopher's Path, Kyoto", "哲学の道"],
    "KIO-WV-17": ["Pontocho, Kyoto", "先斗町"],
    "KIO-WV-19": ["Kurama Onsen, Kyoto", "くらま温泉"],
    "KIO-WV-20": ["Siam, Kyoto"],
}


# Resultados revisados a mano y descartados por ser otro lugar con nombre parecido
DESCARTADOS = {
    "VLC-WV-06": "Nominatim devuelve una plaza de la comarca del Camp de Túria, no el jardín del antiguo cauce",
    "RIO-WV-19": "Nominatim devuelve la Rua Monte Aprazível (Tomás Coelho), no el restaurante de Santa Teresa",
}


def km(a, b):
    r = 6371
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    dp, dl = p2 - p1, math.radians(b[1] - a[1])
    return 2 * r * math.asin(math.sqrt(math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2))


def buscar(q: str, centro):
    lat, lon, rad = centro
    d = rad / 111
    params = {"q": q, "format": "json", "limit": 1,
              "viewbox": f"{lon - d},{lat + d},{lon + d},{lat - d}", "bounded": 1}
    req = urllib.request.Request("https://nominatim.openstreetmap.org/search?" + urllib.parse.urlencode(params), headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read().decode("utf-8"))
    return data[0] if data else None


def main() -> None:
    coords = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    nuevos = 0
    for cid, consultas in CONSULTAS.items():
        if cid in coords or cid in DESCARTADOS:
            continue
        centro = CIUDAD[cid.split("-")[0]]
        for q in consultas:
            try:
                hit = buscar(q, centro)
            except Exception as exc:  # noqa: BLE001
                print(f"{cid}: error de red ({exc}); se reintentará en otra ejecución")
                hit = None
            time.sleep(PAUSA_S)
            if hit:
                p = (float(hit["lat"]), float(hit["lon"]))
                dist = km(centro[:2], p)
                if dist <= centro[2]:
                    coords[cid] = {"lat": p[0], "lon": p[1], "fuente": "OpenStreetMap", "referencia": hit.get("display_name", "")[:160], "consulta": q}
                    nuevos += 1
                    print(f"{cid}: OK  ({dist:.1f} km del centro) ← {hit.get('display_name', '')[:90]}")
                    break
        else:
            print(f"{cid}: sin resultado fiable; se queda sin ubicación")
    OUT.write_text(json.dumps(dict(sorted(coords.items())), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{nuevos} ubicaciones nuevas. Total con coordenadas: {len(coords)} → {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
