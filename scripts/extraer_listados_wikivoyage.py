"""Extrae los listados (see/do/eat/drink/buy) del wikitexto descargado de Wikivoyage.

    python scripts/extraer_listados_wikivoyage.py

Genera data/wikivoyage_raw/listados.json con nombre, tipo, precio, descripción y artículo
de origen de cada listado. Es el paso determinista previo a la selección y traducción
de los fragmentos que se añaden a la base de conocimiento (doc WV).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "wikivoyage_raw"
TIPOS = ("see", "do", "eat", "drink", "buy")


def _templates(text: str):
    """Devuelve (tipo, cuerpo) de cada plantilla {{see|...}} respetando el anidamiento."""
    pat = re.compile(r"\{\{\s*(" + "|".join(TIPOS) + r")\s*\|", re.I)
    for m in pat.finditer(text):
        depth, i = 0, m.start()
        while i < len(text):
            if text.startswith("{{", i):
                depth += 1
                i += 2
            elif text.startswith("}}", i):
                depth -= 1
                i += 2
                if depth == 0:
                    break
            else:
                i += 1
        yield m.group(1).lower(), text[m.end():i - 2]


def _split_params(body: str) -> dict[str, str]:
    params, buf, depth = [], [], 0
    i = 0
    while i < len(body):
        two = body[i:i + 2]
        if two in ("{{", "[["):
            depth += 1; buf.append(two); i += 2; continue
        if two in ("}}", "]]"):
            depth -= 1; buf.append(two); i += 2; continue
        if body[i] == "|" and depth == 0:
            params.append("".join(buf)); buf = []; i += 1; continue
        buf.append(body[i]); i += 1
    params.append("".join(buf))
    out = {}
    for p in params:
        if "=" in p:
            k, v = p.split("=", 1)
            out[k.strip().lower()] = v.strip()
    return out


def clean(text: str) -> str:
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"<ref[^>]*>.*?</ref>|<ref[^>]*/>", "", text, flags=re.S)
    text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"\[https?://\S+\s+([^\]]+)\]", r"\1", text)
    text = re.sub(r"\[https?://\S+\]", "", text)
    for _ in range(3):  # plantillas simples: {{x|valor}} -> valor ; resto fuera
        text = re.sub(r"\{\{[^{}|]*\|([^{}|]*)\}\}", r"\1", text)
        text = re.sub(r"\{\{[^{}]*\}\}", "", text)
    text = re.sub(r"'{2,}", "", text)
    text = re.sub(r"<[^>]+>", "", text)
    return re.sub(r"\s+", " ", text).strip()


def main() -> None:
    manifest = json.loads((RAW / "manifiesto.json").read_text(encoding="utf-8"))
    rows = []
    for art in manifest:
        text = (RAW / art["fichero"]).read_text(encoding="utf-8")
        for tipo, body in _templates(text):
            p = _split_params(body)
            name, content = clean(p.get("name", "")), clean(p.get("content", ""))
            if not name or len(content) < 40:
                continue
            rows.append({
                "destino": art["destino"], "articulo": art["title"], "revision": art["revid"],
                "tipo": tipo, "nombre": name, "precio": clean(p.get("price", "")),
                "horario": clean(p.get("hours", "")), "descripcion": content,
            })
    (RAW / "listados.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    from collections import Counter
    print(Counter((r["destino"], r["tipo"]) for r in rows))
    print(len(rows), "listados con descripción")


if __name__ == "__main__":
    main()
