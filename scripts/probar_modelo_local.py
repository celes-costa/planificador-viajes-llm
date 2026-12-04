"""Prueba del motor local (Qwen2.5-1.5B + LoRA) fuera de la app.

Uso:  python scripts/probar_modelo_local.py
- La primera vez descarga el modelo base de Hugging Face (unos 3 GB).
- Genera un itinerario corto (Valencia, 2 días) con el mismo RAG y formato de prompt
  del entrenamiento, y lo pasa por los filtros de calidad de la app.
- Muestra tiempos de carga y de generación, tokens por segundo y memoria usada.
No usa la API de Gemini.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CACHE_DIR, KB_DIR, get_settings  # noqa: E402
from src.ft_format import FT_CONTEXT_K, build_ft_messages  # noqa: E402
from src.local_model import LocalLoRAModel, local_status  # noqa: E402
from src.quality import check_tags, evaluate  # noqa: E402
from src.rag import HybridRetriever, load_corpus  # noqa: E402
from src.schemas import TravelRequest  # noqa: E402


def main() -> int:
    ok, msg = local_status()
    print("1) Requisitos:", msg)
    if not ok:
        return 1

    t0 = time.perf_counter()
    model = LocalLoRAModel()
    print(f"2) Modelo cargado ({model.name}) en {time.perf_counter() - t0:.0f} s")
    try:
        import psutil

        print(f"   Memoria usada por el proceso: {psutil.Process().memory_info().rss / 1e9:.1f} GB")
    except ImportError:
        pass

    s = get_settings()
    retriever = HybridRetriever(load_corpus(KB_DIR), embed_model=s.embed_model, cache_dir=CACHE_DIR, alpha=s.hybrid_alpha)
    req = TravelRequest(destino="valencia", dias=2, presupuesto_eur=120, intereses=["cultura", "gastronomia"])
    retrieved = retriever.retrieve_for_request(req, k_total=FT_CONTEXT_K)
    print("3) Generando itinerario de prueba (Valencia, 2 días, 120 €)… esto puede tardar varios minutos")
    resp = model.generate(build_ft_messages(req, retrieved))
    tps = resp.output_tokens / resp.latency_s if resp.latency_s else 0
    print(f"   {resp.output_tokens} tokens en {resp.latency_s} s ({tps:.1f} tokens/s)")

    itin, report = evaluate(resp.text, req, check_tags(retrieved))
    print("4) Control de calidad:")
    for c in report.checks:
        print(f"   [{c.estado:5}] {c.nombre}: {c.detalle}")
    if itin:
        print(f"\nItinerario válido: {len(itin.dias)} días, {itin.coste_total_estimado_eur:.0f} €")
        for d in itin.dias:
            print(f"  Día {d.dia}: " + " | ".join(f"{a.franja} {a.nombre} ({a.coste_estimado_eur:.0f} €)" for a in d.actividades))
    else:
        print("\nSalida del modelo (primeros 800 caracteres):\n", resp.text[:800])
    return 0


if __name__ == "__main__":
    sys.exit(main())
