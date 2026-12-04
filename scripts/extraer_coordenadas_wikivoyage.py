"""Asocia coordenadas de Wikivoyage a los fragmentos de la base de conocimiento.

Lee el wikitexto descargado (data/wikivoyage_raw/<destino>/*.wiki), extrae lat/long de las fichas
{{see|do|eat|drink|buy|sleep|listing}} y las asigna a cada fragmento por coincidencia de nombre
(nombre o nombre alternativo de la ficha frente al título del fragmento). Los fragmentos cuya ficha
no tiene coordenadas, o que no son un lugar concreto, se quedan sin ubicación: no se inventan.

Uso:  python scripts/extraer_coordenadas_wikivoyage.py
Salida: data/knowledge_base/coordenadas.json  {id_fragmento: {lat, lon, fuente, referencia, articulo}}
Los fragmentos sin coordenadas en Wikivoyage se completan con scripts/geocodificar_osm.py.
"""
from __future__ import annotations

import difflib
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.config import KB_DIR  # noqa: E402
from src.rag import load_corpus  # noqa: E402

RAW = ROOT / "data" / "wikivoyage_raw"
OUT = KB_DIR / "coordenadas.json"
TEMPLATE = re.compile(r"\{\{\s*(see|do|eat|drink|buy|sleep|listing|marker)\s*\|(.*?)\}\}", re.S | re.I)

# Correspondencias revisadas a mano cuando el título traducido no se parece al nombre de la ficha
MANUAL = json.loads((Path(__file__).with_name("coordenadas_manual.json")).read_text(encoding="utf-8")) \
    if Path(__file__).with_name("coordenadas_manual.json").exists() else {}


def norm(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    text = re.sub(r"\(.*?\)", " ", text)
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def listings(dest_dir: Path) -> list[dict]:
    out = []
    for f in sorted(dest_dir.glob("*.wiki")):
        for m in TEMPLATE.finditer(f.read_text(encoding="utf-8")):
            fields = {}
            for part in m.group(2).split("|"):
                if "=" in part:
                    k, v = part.split("=", 1)
                    fields[k.strip().lower()] = v.strip()
            try:
                lat, lon = float(fields.get("lat", "")), float(fields.get("long", ""))
            except ValueError:
                continue
            names = [fields.get("name", "")] + [a.strip() for a in re.split(r"[/;,]", fields.get("alt", "")) if a.strip()]
            out.append({"lat": lat, "lon": lon, "ficha": fields.get("name", ""), "names": [n for n in names if n],
                        "articulo": f.stem})
    return out


def best_match(title: str, cands: list[dict]) -> tuple[float, dict | None]:
    t = norm(title)
    best, hit = 0.0, None
    for c in cands:
        for n in c["names"]:
            nn = norm(n)
            if not nn:
                continue
            score = difflib.SequenceMatcher(None, t, nn).ratio()
            if len(nn) >= 5 and (nn in t or t in nn):
                score = max(score, 0.9)
            if score > best:
                best, hit = score, c
    return best, hit


def main() -> None:
    chunks = [c for c in load_corpus(KB_DIR) if c.doc == "WV"]
    by_dest = {d.name: listings(d) for d in RAW.iterdir() if d.is_dir()}
    result, report = {}, []
    for c in chunks:
        cands = by_dest.get(c.destino, [])
        if c.id in MANUAL:
            name = MANUAL[c.id]
            if name is None:
                report.append((c.id, c.titulo, "—", 0.0, "sin ubicación (revisado)"))
                continue
            hit = next((x for x in cands if name in x["names"]), None)
            score = 1.0 if hit else 0.0
        else:
            score, hit = best_match(c.titulo, cands)
        if hit and score >= 0.82:
            result[c.id] = {"lat": hit["lat"], "lon": hit["lon"], "fuente": "Wikivoyage", "referencia": hit["ficha"],
                            "articulo": hit["articulo"]}
            report.append((c.id, c.titulo, hit["ficha"], score, "ok"))
        else:
            report.append((c.id, c.titulo, hit["ficha"] if hit else "—", score, "sin coincidencia"))
    # Conserva las coordenadas obtenidas de OpenStreetMap para los fragmentos que Wikivoyage no ubica
    if OUT.exists():
        for k, v in json.loads(OUT.read_text(encoding="utf-8")).items():
            if k not in result and v.get("fuente") == "OpenStreetMap":
                result[k] = v
    OUT.write_text(json.dumps(dict(sorted(result.items())), ensure_ascii=False, indent=1), encoding="utf-8")
    for r in report:
        print(f"{r[0]:12} {r[4]:18} {r[3]:.2f}  {r[1][:38]:38} ← {r[2][:45]}")
    print(f"\n{len(result)} de {len(chunks)} fragmentos de lugares con coordenadas → {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
