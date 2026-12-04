"""[DESCARTADO, ver LEEME.md] Dataset de fine-tuning por destilación de Gemini.

Por qué: el primer dataset se componía por reglas. Este usa a Gemini como "profesor":
para cada petición genera un itinerario con el mismo contexto RAG que verá el modelo
pequeño y solo se guarda si supera dos filtros:
  1. Las comprobaciones deterministas de la app (sin errores y sin avisos de restricciones).
  2. El juez LLM, con una media de al menos NOTA_MINIMA sobre 5.
Así el dataset contiene itinerarios escritos por un LLM grande, anclados en fuentes
reales (Wikivoyage) y validados, que es lo que pide el enunciado: "itinerarios de alta calidad".

Uso (en tu equipo, con la clave de Gemini en .env):
    python finetuning/destilar_dataset.py            # avanza hasta agotar la cuota del día
    python finetuning/destilar_dataset.py --estado   # muestra el progreso sin llamar a la API
    python finetuning/destilar_dataset.py --montar   # escribe train/val/test con lo aceptado

El progreso se guarda en finetuning/destilacion/, así que se puede ejecutar varios días
seguidos: cada ejecución continúa donde se quedó la anterior. Con la cuota gratuita
(unas 20 peticiones diarias por modelo) conviene lanzarlo una vez al día.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "finetuning"))

from build_dataset import sample_request  # noqa: E402
from src import prompts  # noqa: E402
from src.config import KB_DIR, get_settings  # noqa: E402
from src.ft_format import FT_CONTEXT_K, FT_SYSTEM, build_ft_user  # noqa: E402
from src.llm_client import GeminiClient, LLMError  # noqa: E402
from src.quality import check_tags, evaluate, extract_json  # noqa: E402
from src.rag import HybridRetriever, build_context, load_corpus  # noqa: E402
from src.schemas import DESTINOS  # noqa: E402

SEED = 2026
N_PER_DEST = 30          # objetivo: 30 x 4 = 120 ejemplos (24/3/3 por destino)
CANDIDATAS_POR_DEST = 60  # peticiones de reserva por si se rechazan
NOTA_MINIMA = 4.5
PAUSA_S = 13             # <= 5 peticiones por minuto en el nivel gratuito
WORK = ROOT / "finetuning" / "destilacion"
OUT_DIR = ROOT / "finetuning" / "dataset"
BUNDLE = ROOT / "finetuning" / "colab_bundle.zip"
CUOTA = ("429", "RESOURCE_EXHAUSTED", "quota")
# El profesor debe ser un modelo "grande" y distinto del juez, para que el juez no evalúe su
# propia salida (sesgo de autoevaluación). El modelo ligero solo actúa como juez.
PROFESORES = ("gemini-3.6-flash", "gemini-3.8-flash")


def requests_queue() -> list[tuple[str, object]]:
    """Peticiones reproducibles, intercaladas por destino para que un avance parcial quede equilibrado."""
    rng = random.Random(SEED)
    per_dest = {}
    for destino in DESTINOS:
        seen, reqs = set(), []
        while len(reqs) < CANDIDATAS_POR_DEST:
            r = sample_request(rng, destino)
            if r.model_dump_json() not in seen:
                seen.add(r.model_dump_json())
                reqs.append(r)
        per_dest[destino] = reqs
    queue = []
    for i in range(CANDIDATAS_POR_DEST):
        for destino in DESTINOS:
            queue.append((f"{destino}-{i:03d}", per_dest[destino][i]))
    return queue


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def status(intentos: list[dict], aceptados: list[dict]) -> str:
    acc = Counter(a["meta"]["request"]["destino"] for a in aceptados)
    rech = Counter(i["motivo"] for i in intentos if i["resultado"] == "rechazado")
    lines = [f"Aceptados: {len(aceptados)} de {N_PER_DEST * len(DESTINOS)} "
             + "(" + ", ".join(f"{d} {acc.get(d, 0)}/{N_PER_DEST}" for d in DESTINOS) + ")",
             f"Intentos: {len(intentos)} · rechazados: {sum(rech.values())}"]
    lines += [f"  - {m}: {n}" for m, n in rech.most_common()]
    return "\n".join(lines)


def is_quota(exc: Exception) -> bool:
    return any(k.lower() in str(exc).lower() for k in CUOTA)


def run(max_calls: int | None) -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    intentos_p, aceptados_p = WORK / "intentos.jsonl", WORK / "aceptados.jsonl"
    intentos, aceptados = load_jsonl(intentos_p), load_jsonl(aceptados_p)
    descartar = [a for a in aceptados if a["meta"].get("modelo_profesor") not in PROFESORES]
    if descartar:
        # Ejemplos generados por un modelo que no es profesor válido: se apartan y no cuentan.
        for a in descartar:
            append_jsonl(WORK / "descartados_profesor.jsonl", a)
        aceptados = [a for a in aceptados if a not in descartar]
        aceptados_p.write_text("".join(json.dumps(a, ensure_ascii=False) + "\n" for a in aceptados), encoding="utf-8")
        print(f"Apartados {len(descartar)} ejemplo(s) generados por un modelo que no es profesor válido.")
    # Las peticiones que fallaron por la API (versión anterior del script) se vuelven a intentar.
    if any(i.get("motivo") == "error de la API" for i in intentos):
        intentos = [i for i in intentos if i.get("motivo") != "error de la API"]
        intentos_p.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in intentos), encoding="utf-8")
    done = {i["id"] for i in intentos}
    acc = Counter(a["meta"]["request"]["destino"] for a in aceptados)

    print(status(intentos, aceptados), flush=True)
    s = get_settings()
    teacher = GeminiClient(s.api_key, PROFESORES[0], s.judge_model, fallback_models=PROFESORES[1:],
                           timeout_s=s.timeout_s, thinking_level=s.thinking_level)
    judge = GeminiClient(s.api_key, s.judge_model, s.judge_model, fallback_models=(),
                         timeout_s=s.timeout_s, thinking_level=s.thinking_level)
    if s.judge_model in PROFESORES:
        raise SystemExit("El juez no puede ser uno de los modelos profesores: revisa GEMINI_JUDGE_MODEL en .env")
    retriever = HybridRetriever(load_corpus(KB_DIR), use_dense=False)  # BM25: determinista, igual que el dataset v1
    system = prompts.system_prompt()
    calls = 0
    api_errors = 0  # errores seguidos de la API que no son de cuota (saturación, tiempo agotado...)

    for rid, req in requests_queue():
        if rid in done or acc[req.destino] >= N_PER_DEST:
            continue
        if max_calls is not None and calls + 2 > max_calls:
            print("Alcanzado el límite de llamadas de esta ejecución.")
            break
        retrieved = retriever.retrieve_for_request(req, k_total=FT_CONTEXT_K)
        context, tags = build_context(retrieved), check_tags(retrieved)
        row = {"id": rid, "destino": req.destino}
        print(f"{rid}: generando con Gemini (puede tardar 1-4 min)…", flush=True)
        try:
            gen = teacher.generate_json(system, prompts.build_generate_prompt(req, context, ""), temperature=0.7)
            calls += 1
            row["segundos_generacion"] = round(gen.latency_s)
            time.sleep(PAUSA_S)
            itin, report = evaluate(gen.text, req, tags)
            bad = [c for c in report.checks if c.estado == "error" or (c.nombre.startswith("Restricción") and c.estado != "ok")]
            if itin is None or bad:
                row |= {"resultado": "rechazado", "motivo": "filtros: " + (bad[0].nombre if bad else "JSON"), "modelo": gen.model}
            else:
                jr = judge.generate_json(prompts.JUDGE_SYSTEM, prompts.build_judge_prompt(req, itin.to_json(), context),
                                         temperature=0.0)
                calls += 1
                time.sleep(PAUSA_S)
                report.juez = json.loads(extract_json(jr.text))
                nota = report.judge_score
                if nota is None or nota < NOTA_MINIMA:
                    row |= {"resultado": "rechazado", "motivo": f"juez < {NOTA_MINIMA}", "nota": nota, "modelo": gen.model,
                            "juez": {k: report.juez.get(k) for k in ("coherencia", "relevancia", "fidelidad_fuentes",
                                                                     "ausencia_sesgos", "utilidad", "problemas")}}
                else:
                    plain_tags = {r.chunk.id: r.chunk.tags for r in retrieved}
                    example = {
                        "messages": [
                            {"role": "system", "content": FT_SYSTEM},
                            {"role": "user", "content": build_ft_user(req, retrieved)},
                            {"role": "assistant", "content": json.dumps(itin.model_dump(), ensure_ascii=False)},
                        ],
                        "meta": {"id": rid, "request": req.model_dump(), "context_tags": plain_tags,
                                 "avisos": [c.nombre for c in report.checks if c.estado != "ok"],
                                 "juez": report.juez, "nota_juez": nota, "modelo_profesor": gen.model},
                    }
                    append_jsonl(aceptados_p, example)
                    aceptados.append(example)
                    acc[req.destino] += 1
                    row |= {"resultado": "aceptado", "nota": nota, "modelo": gen.model}
        except LLMError as exc:
            if is_quota(exc):
                append_jsonl(WORK / "errores_api.jsonl", {"id": rid, "error": str(exc)[:500], "hora": time.strftime("%H:%M:%S"), "tipo": "cuota"})
                print("\nCuota diaria agotada en todos los modelos. Vuelve a ejecutar mañana (la cuota se renueva hacia las 09:00, hora de Madrid).")
                break
            # Un error de la API no dice nada de la calidad de la petición: no se marca como
            # intentada (se reintentará en otra ejecución) y se guarda el detalle para diagnosticar.
            api_errors += 1
            append_jsonl(WORK / "errores_api.jsonl", {"id": rid, "error": str(exc)[:500], "hora": time.strftime("%H:%M:%S")})
            print(f"{rid}: error de la API, se reintentará otro día ({str(exc)[:160]})", flush=True)
            if api_errors >= 3:
                print("\nTres errores seguidos de la API: el servicio parece saturado. Vuelve a ejecutarlo más tarde.")
                break
            time.sleep(PAUSA_S)
            continue
        except json.JSONDecodeError:
            row |= {"resultado": "rechazado", "motivo": "juez sin JSON"}
        api_errors = 0
        append_jsonl(intentos_p, row)
        intentos.append(row)
        print(f"{rid}: {row['resultado']} ({row.get('motivo', 'nota ' + str(row.get('nota')))}) · profesor {row.get('modelo', '-')}, {row.get('segundos_generacion', '-')} s", flush=True)
        if all(acc[d] >= N_PER_DEST for d in DESTINOS):
            print("\nObjetivo alcanzado.")
            break
    print("\n" + status(intentos, aceptados))
    if all(acc[d] >= N_PER_DEST for d in DESTINOS):
        build_splits(aceptados)


def build_splits(aceptados: list[dict]) -> None:
    """24/3/3 por destino (o la misma proporción si hay menos aceptados) y paquete para Colab."""
    by_dest = {d: [a for a in aceptados if a["meta"]["request"]["destino"] == d] for d in DESTINOS}
    n = min(len(v) for v in by_dest.values())
    if n < 10:
        print(f"Solo hay {n} ejemplos aceptados en algún destino: demasiado pocos para entrenar.")
        return
    n_test = n_val = max(1, round(n * 0.1))
    splits = {"train": [], "val": [], "test": []}
    for rows in by_dest.values():
        rows = rows[:n]
        splits["train"] += rows[: n - n_val - n_test]
        splits["val"] += rows[n - n_val - n_test : n - n_test]
        splits["test"] += rows[n - n_test :]
    old = OUT_DIR.parent / "dataset_v1_reglas"
    if OUT_DIR.exists() and not old.exists():
        shutil.copytree(OUT_DIR, old)  # se conserva el dataset compuesto por reglas
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    for name, rows in splits.items():
        rng.shuffle(rows)
        with (OUT_DIR / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    all_rows = [r for rows in splits.values() for r in rows]
    intentos = load_jsonl(WORK / "intentos.jsonl")
    stats = {
        "metodo": f"destilación de Gemini con filtros deterministas y juez >= {NOTA_MINIMA}",
        "ejemplos": {k: len(v) for k, v in splits.items()},
        "intentos": len(intentos),
        "rechazados": Counter(i["motivo"] for i in intentos if i["resultado"] == "rechazado"),
        "nota_media_juez": round(sum(r["meta"]["nota_juez"] for r in all_rows) / len(all_rows), 2),
        "modelos_profesor": Counter(r["meta"]["modelo_profesor"] for r in all_rows),
        "por_destino": Counter(r["meta"]["request"]["destino"] for r in all_rows),
        "con_restricciones": sum(bool(r["meta"]["request"]["restricciones"]) for r in all_rows),
        "dias": Counter(r["meta"]["request"]["dias"] for r in all_rows),
        "caracteres_medios": round(sum(len(json.dumps(r["messages"], ensure_ascii=False)) for r in all_rows) / len(all_rows)),
    }
    (OUT_DIR / "estadisticas.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2, default=dict), encoding="utf-8")
    with zipfile.ZipFile(BUNDLE, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in ("train", "val", "test"):
            zf.write(OUT_DIR / f"{name}.jsonl", f"dataset/{name}.jsonl")
        for mod in ("__init__.py", "schemas.py", "quality.py"):
            zf.write(ROOT / "src" / mod, f"src/{mod}")
    print(json.dumps(stats, ensure_ascii=False, indent=2, default=dict))
    print(f"Dataset escrito en {OUT_DIR} y paquete para Colab en {BUNDLE}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--estado", action="store_true", help="muestra el progreso sin llamar a la API")
    ap.add_argument("--montar", action="store_true", help="escribe train/val/test con los ejemplos aceptados")
    ap.add_argument("--max-llamadas", type=int, default=None, help="límite de llamadas en esta ejecución")
    a = ap.parse_args()
    if a.estado or a.montar:
        aceptados = load_jsonl(WORK / "aceptados.jsonl")
        print(status(load_jsonl(WORK / "intentos.jsonl"), aceptados))
        if a.montar:
            build_splits(aceptados)
        return
    run(a.max_llamadas)


if __name__ == "__main__":
    main()
