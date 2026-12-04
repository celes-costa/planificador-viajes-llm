"""Descarga de Wikivoyage (inglés) el texto fuente de las guías de los cuatro destinos.

Se ejecuta una vez en el equipo del usuario (necesita Internet):
    python scripts\\descargar_wikivoyage.py

Guarda el wikitexto original en data/wikivoyage_raw/<destino>/ y un manifiesto con el
título, la revisión y la fecha de cada artículo, que se usan para la atribución.
El contenido de Wikivoyage está bajo licencia CC BY-SA 4.0.
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.parse
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "wikivoyage_raw"
API = "https://en.wikivoyage.org/w/api.php"
UA = "PlanificadorViajesIEP/1.0 (caso practico academico; uso no comercial)"
ARTICULOS = {"valencia": "Valencia", "medellin": "Medellin", "rio": "Rio de Janeiro", "kioto": "Kyoto"}
MAX_DISTRITOS = 12
PAUSA_S = 3  # Wikimedia limita la frecuencia de peticiones (error 429)


def _get(url: str, intentos: int = 5) -> dict:
    """Petición con reintentos: ante un 429 espera lo que pida el servidor (o cada vez más)."""
    for n in range(intentos):
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 503) or n == intentos - 1:
                raise
            espera = int(exc.headers.get("Retry-After") or 0) or 10 * (n + 1)
            print(f"    (el servidor pide esperar: {espera} s)")
            time.sleep(espera)
    raise RuntimeError("sin respuesta")


def fetch(title: str) -> dict | None:
    params = {
        "action": "query", "prop": "revisions", "rvprop": "content|ids|timestamp", "rvslots": "main",
        "titles": title, "redirects": 1, "format": "json", "formatversion": 2,
    }
    data = _get(API + "?" + urllib.parse.urlencode(params))
    page = data["query"]["pages"][0]
    if page.get("missing"):
        return None
    rev = page["revisions"][0]
    return {
        "title": page["title"],
        "revid": rev["revid"],
        "timestamp": rev["timestamp"],
        "url": "https://en.wikivoyage.org/wiki/" + urllib.parse.quote(page["title"].replace(" ", "_")),
        "text": rev["slots"]["main"]["content"],
    }


def main() -> int:
    manifest = []
    for destino, title in ARTICULOS.items():
        folder = OUT / destino
        folder.mkdir(parents=True, exist_ok=True)
        page = fetch(title)
        if page is None:
            print(f"[!] No existe el artículo {title}")
            continue
        pages = [page]
        # Las ciudades grandes reparten los listados en artículos de distrito ("Kyoto/Eastern"...).
        subtitles = []
        for m in re.finditer(r"\[\[(" + re.escape(page["title"]) + r"/[^|\]#]+)", page["text"]):
            t = m.group(1).strip()
            if t not in subtitles:
                subtitles.append(t)
        for t in subtitles[:MAX_DISTRITOS]:
            time.sleep(PAUSA_S)
            sub = fetch(t)
            if sub:
                pages.append(sub)
        for p in pages:
            name = re.sub(r"[^A-Za-z0-9_-]+", "_", p["title"]) + ".wiki"
            (folder / name).write_text(p["text"], encoding="utf-8")
            manifest.append({"destino": destino, "fichero": f"{destino}/{name}",
                             **{k: p[k] for k in ("title", "revid", "timestamp", "url")}})
            print(f"  {destino}: {p['title']} (revisión {p['revid']}, {len(p['text']):,} caracteres)")
        time.sleep(PAUSA_S)
    (OUT / "manifiesto.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{len(manifest)} artículos guardados en {OUT}")
    return 0 if manifest else 1


if __name__ == "__main__":
    sys.exit(main())
