"""Construye el dataset JSONL para el fine-tuning (requisito 5).

Cómo se generan los ejemplos (y por qué son de "alta calidad" en el sentido que
podemos demostrar):
- Las peticiones se muestrean de forma reproducible (semilla fija) combinando destino,
  días, presupuesto, intereses, restricciones y ritmo.
- El contexto de cada ejemplo se obtiene con el MISMO recuperador del MVP (BM25,
  determinista), así que el modelo aprende a trabajar con fragmentos RAG con ID.
- La respuesta objetivo se compone por reglas a partir de esos fragmentos: solo usa
  lugares del contexto, cita sus IDs, respeta presupuesto, días, restricciones y carga
  por ritmo.
- Cada ejemplo se valida con los mismos filtros de calidad de la app (quality.py) y
  se descarta si tiene algún error.

Versión 2: la base de conocimiento son fragmentos reales de Wikivoyage (traducidos y
resumidos), con precios de Wikivoyage o verificados en otra web. Si un lugar no tiene
precio en la fuente, el ejemplo no lo inventa: lo cuenta como 0 en la suma y lo dice en
la descripción y en las advertencias, que es el comportamiento que queremos enseñar.

Limitación declarada: los itinerarios se componen por reglas a partir de esas fuentes;
no son itinerarios redactados por viajeros. El objetivo medible del ajuste es formato,
anclaje en fuentes, respeto de restricciones y honestidad con los precios, no el estilo.

Uso:  python finetuning/build_dataset.py
Salida: finetuning/dataset/{train,val,test}.jsonl y finetuning/colab_bundle.zip
"""
from __future__ import annotations

import json
import random
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import KB_DIR  # noqa: E402
from src.ft_format import FT_CONTEXT_K, FT_SYSTEM, build_ft_user  # noqa: E402
from src.quality import ERROR, run_checks  # noqa: E402
from src.rag import Chunk, HybridRetriever, RetrievedChunk, load_corpus, training_view  # noqa: E402
from src.schemas import DESTINOS, INTERESES, RESTRICCIONES, Activity, DayPlan, Itinerary, TravelRequest  # noqa: E402

SEED = 2026
N_PER_DEST = 30  # 30 x 4 destinos = 120 ejemplos -> 24/3/3 por destino (train/val/test)
OUT_DIR = Path(__file__).resolve().parent / "dataset"

SLOTS = {"tranquilo": 2, "equilibrado": 3, "intenso": 4}
SLOT_ORDER = {1: ["mañana"], 2: ["mañana", "tarde"], 3: ["mañana", "tarde", "noche"], 4: ["mañana", "tarde", "tarde", "noche"]}
INTEREST_TAGS = set(INTERESES)


def first_sentences(text: str, n: int = 1) -> str:
    text = re.sub(r"\s*\(Wikivoyage, «[^»]+»\)\s*$", "", text)
    parts = [p.strip() for p in text.split(". ") if p.strip()]
    out = ". ".join(parts[:n])
    return out if out.endswith(".") else out + "."


def describe(chunk: Chunk, req: TravelRequest) -> tuple[str, list[str]]:
    matched = [i for i in req.intereses if i in chunk.tags]
    covered = matched or [t for t in chunk.tags if t in INTEREST_TAGS][:2]
    reasons = []
    if matched:
        reasons.append("Encaja con tu interés por " + " y ".join(INTERESES[i].lower() for i in matched) + ".")
    if "movilidad_reducida" in req.restricciones and "accesible" in chunk.tags:
        reasons.append("El recorrido es accesible.")
    if "con_ninos" in req.restricciones and "apto_ninos" in chunk.tags:
        reasons.append("Es una buena opción para ir con niños.")
    if "vegetariano" in req.restricciones and "opcion_vegetariana" in chunk.tags:
        reasons.append("Tiene opciones vegetarianas.")
    if chunk.franja == "dia_completo":
        reasons.append("Ocupa la jornada completa.")
    if chunk.coste is None:
        reasons.append("La fuente no indica precio, así que no se incluye en el coste total.")
    return f"{first_sentences(chunk.texto, 2)} {' '.join(reasons)}".strip(), covered


def compose(req: TravelRequest, retrieved: list[RetrievedChunk]) -> Itinerary:
    """Compone por reglas un itinerario correcto a partir de los fragmentos recuperados."""
    pool = [r.chunk for r in retrieved if "practico" not in r.chunk.tags]
    pool.sort(key=lambda c: (-len(set(c.tags) & set(req.intereses)), c.coste or 0))
    practical = [r.chunk for r in retrieved if "practico" in r.chunk.tags]

    # SLOTS queda siempre por debajo del límite de carga de quality.py (también con niños).
    per_day = max(1, min(SLOTS[req.ritmo], len(pool) // req.dias if len(pool) >= req.dias else 1))
    budget_cap = req.presupuesto_eur * 0.95
    total, used, days = 0.0, set(), []

    def fits(c: Chunk) -> bool:
        return c.id not in used and total + (c.coste or 0) <= budget_cap

    def covered_now() -> set[str]:
        return {i for day in days for a in day.actividades for i in a.intereses}

    def pick(allowed_franjas: tuple[str, ...] | None, taken: set[str]) -> Chunk | None:
        """Elige el fragmento que cubre más intereses aún no cubiertos y, a igualdad, el más barato."""
        uncovered = set(req.intereses) - covered_now() - {i for c_id in taken for i in self_tags.get(c_id, [])}
        options = [
            c
            for c in pool
            if fits(c) and c.id not in taken and c.franja != "dia_completo"
            and (allowed_franjas is None or c.franja in allowed_franjas)
        ]
        options.sort(key=lambda c: (-len(set(c.tags) & uncovered), -len(set(c.tags) & set(req.intereses)), c.coste or 0))
        return options[0] if options else None

    self_tags = {c.id: [t for t in c.tags if t in req.intereses] for c in pool}

    for d in range(1, req.dias + 1):
        acts: list[Activity] = []
        full_day = next((c for c in pool if c.franja == "dia_completo" and fits(c)), None) if req.dias >= 3 and d == 2 else None
        if full_day:
            slots_chunks = [("mañana", full_day)]
        else:
            slots_chunks = []
            for slot in SLOT_ORDER[per_day]:
                taken = {x.id for _, x in slots_chunks}
                cand = pick((slot, "cualquiera"), taken) or pick(None, taken)
                if cand is not None:
                    slots_chunks.append((slot, cand))
        for slot, c in slots_chunks:
            desc, covered = describe(c, req)
            acts.append(Activity(franja=slot, nombre=c.titulo, descripcion=desc, coste_estimado_eur=c.coste or 0, intereses=covered, fuentes=[c.id]))
            used.add(c.id)
            total += c.coste or 0
        if not acts:  # sin hueco de presupuesto: día libre apoyado en el fragmento práctico
            ref = practical[0]
            acts.append(
                Activity(
                    franja="mañana",
                    nombre="Paseo libre por la ciudad",
                    descripcion="Día sin actividades de pago para ajustarse al presupuesto; aprovecha para pasear y usar el transporte público.",
                    coste_estimado_eur=0,
                    intereses=["relax"] if "relax" in req.intereses else [],
                    fuentes=[ref.id],
                )
            )
        main = [i for i in req.intereses if any(i in a.intereses for a in acts)]
        titulo = acts[0].nombre if len(acts) == 1 else ("Día de " + " y ".join(INTERESES[i].lower() for i in main[:2]) if main else acts[0].nombre)
        days.append(DayPlan(dia=d, titulo=titulo, actividades=acts))

    covered_all = {i for day in days for a in day.actividades for i in a.intereses}
    missing = [INTERESES[i].lower() for i in req.intereses if i not in covered_all]
    restr = [RESTRICCIONES[r].split(" (")[0].lower() for r in req.restricciones]
    resumen = (
        f"Itinerario de {req.dias} {'día' if req.dias == 1 else 'días'} en {req.destino_nombre} con ritmo {req.ritmo}, centrado en "
        f"{', '.join(INTERESES[i].lower() for i in req.intereses)}. Coste estimado de {total:.0f} €, "
        f"dentro del presupuesto de {req.presupuesto_eur:.0f} €."
    )
    if restr:
        resumen += f" Se han descartado actividades incompatibles con: {', '.join(restr)}."
    advertencias = ["Los precios y horarios son orientativos; compruébalos antes de viajar."]
    if missing:
        advertencias.append(f"El contexto no ofrece actividades compatibles para: {', '.join(missing)}.")
    unpriced = [a.nombre for day in days for a in day.actividades
                if any(next((c for c in pool + practical if c.id == f), None) is not None
                       and next(c for c in pool + practical if c.id == f).coste is None for f in a.fuentes)]
    if unpriced:
        advertencias.append("Sin precio en la fuente (no incluido en el total): " + ", ".join(unpriced) + ".")
    consejos = [f"{first_sentences(p.texto)} ({p.id})" for p in practical[:2]]
    return Itinerary(
        destino=req.destino_nombre,
        resumen=resumen,
        dias=days,
        coste_total_estimado_eur=round(total, 2),
        consejos=consejos,
        advertencias=advertencias,
        cambios_aplicados=[],
    )


def sample_request(rng: random.Random, destino: str) -> TravelRequest:
    dias = rng.choice([1, 2, 2, 3, 3, 3, 4])
    intereses = rng.sample(list(INTERESES), k=rng.choice([1, 2, 2, 3]))
    restricciones = rng.sample(list(RESTRICCIONES), k=rng.choice([0, 0, 1, 1, 2]))
    presupuesto = dias * rng.choice([20, 35, 60, 90, 140])
    notas = rng.choice(["", "", "", "Prefiero no madrugar.", "Es nuestro primer viaje al destino.", "Queremos ver el atardecer algún día."])
    return TravelRequest(
        destino=destino,
        dias=dias,
        presupuesto_eur=float(presupuesto),
        intereses=intereses,
        restricciones=restricciones,
        ritmo=rng.choice(["tranquilo", "equilibrado", "equilibrado", "intenso"]),
        notas=notas,
    )


def build_example(req: TravelRequest, retriever: HybridRetriever) -> dict | None:
    retrieved = retriever.retrieve_for_request(req, k_total=FT_CONTEXT_K)
    itin = compose(req, retrieved)
    tags = {r.chunk.id: r.chunk.tags for r in retrieved}
    checks = run_checks(itin, req, tags)
    # Se descartan ejemplos con errores y también con avisos de restricciones: el dataset
    # solo debe enseñar itinerarios que respetan al viajero.
    if any(c.estado == ERROR or (c.nombre.startswith("Restricción") and c.estado != "ok") for c in checks):
        return None
    user = build_ft_user(req, retrieved)  # mismo formato que usa la app con el motor local
    return {
        "messages": [
            {"role": "system", "content": FT_SYSTEM},
            {"role": "user", "content": user},
            {"role": "assistant", "content": json.dumps(itin.model_dump(), ensure_ascii=False)},
        ],
        "meta": {"request": req.model_dump(), "context_tags": tags, "avisos": [c.nombre for c in checks if c.estado != "ok"]},
    }


def main() -> None:
    rng = random.Random(SEED)
    # BM25: determinista y sin descargas. training_view deja la base como estaba al entrenar, para que el
    # dataset publicado se pueda regenerar idéntico aunque después se añadieran anotaciones de precio.
    retriever = HybridRetriever([training_view(c) for c in load_corpus(KB_DIR)], use_dense=False)
    splits = {"train": [], "val": [], "test": []}
    discarded = 0
    for destino in DESTINOS:
        examples, seen = [], set()
        while len(examples) < N_PER_DEST:
            req = sample_request(rng, destino)
            key = req.model_dump_json()
            if key in seen:
                continue
            seen.add(key)
            ex = build_example(req, retriever)
            if ex is None:
                discarded += 1
                continue
            examples.append(ex)
        splits["train"] += examples[:24]
        splits["val"] += examples[24:27]
        splits["test"] += examples[27:30]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        rng.shuffle(rows)
        with (OUT_DIR / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    all_rows = [r for rows in splits.values() for r in rows]
    stats = {
        "ejemplos": {k: len(v) for k, v in splits.items()},
        "descartados_por_filtros": discarded,
        "por_destino": Counter(r["meta"]["request"]["destino"] for r in all_rows),
        "con_restricciones": sum(bool(r["meta"]["request"]["restricciones"]) for r in all_rows),
        "dias": Counter(r["meta"]["request"]["dias"] for r in all_rows),
        "caracteres_medios": round(sum(len(json.dumps(r["messages"], ensure_ascii=False)) for r in all_rows) / len(all_rows)),
    }
    (OUT_DIR / "estadisticas.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2, default=dict), encoding="utf-8")

    # Paquete para subir a Colab: dataset + módulos de esquema y calidad (sin dependencias de la app).
    bundle = Path(__file__).resolve().parent / "colab_bundle.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in ("train", "val", "test"):
            zf.write(OUT_DIR / f"{name}.jsonl", f"dataset/{name}.jsonl")
        for mod in ("__init__.py", "schemas.py", "quality.py"):
            zf.write(ROOT / "src" / mod, f"src/{mod}")
    print(json.dumps(stats, ensure_ascii=False, indent=2, default=dict))
    print(f"Paquete para Colab: {bundle}")


if __name__ == "__main__":
    main()
