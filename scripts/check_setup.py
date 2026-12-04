"""Comprobación del entorno antes de arrancar la app.

Uso:  python scripts/check_setup.py
1. Verifica que GEMINI_API_KEY está en .env (sin mostrarla).
2. Lista los modelos Gemini disponibles para tu clave.
3. Hace una llamada mínima al modelo configurado en GEMINI_MODEL.
4. Carga la base de conocimiento y construye el índice híbrido (descarga el modelo
   de embeddings la primera vez, unos cientos de MB).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CACHE_DIR, KB_DIR, get_settings  # noqa: E402
from src.llm_client import GeminiClient, LLMError  # noqa: E402
from src.rag import HybridRetriever, load_corpus  # noqa: E402


def main() -> int:
    s = get_settings()
    print("1) API key:", "OK (detectada)" if s.api_key_ok else "FALTA -> copia .env.example a .env y pega tu clave")
    if not s.api_key_ok:
        return 1

    client = GeminiClient(s.api_key, s.gen_model, s.judge_model, fallback_models=s.fallback_models, timeout_s=s.timeout_s, thinking_level=s.thinking_level)
    try:
        models = client.list_text_models()
        flash = [m for m in models if "flash" in m]
        print(f"2) Modelos disponibles con 'flash' ({len(flash)}):", ", ".join(flash) or "(ninguno)")
        checks = [(s.gen_model, "GEMINI_MODEL"), (s.judge_model, "GEMINI_JUDGE_MODEL")]
        checks += [(m, "GEMINI_FALLBACK_MODELS") for m in s.fallback_models]
        for name, label in checks:
            print(f"   {label}={name}:", "disponible" if name in models else "NO aparece en la lista, cámbialo en .env")
    except Exception as exc:  # noqa: BLE001
        print("2) No se pudo listar modelos:", exc)

    try:
        r = client.generate_json("Responde solo con JSON.", 'Devuelve {"estado": "ok"}', temperature=0)
        print(f"3) Llamada de prueba a {r.model}: {r.text.strip()} ({r.latency_s} s)")
    except LLMError as exc:
        print("3) Error en la llamada de prueba:", exc)
        return 1

    chunks = load_corpus(KB_DIR)
    retriever = HybridRetriever(chunks, embed_model=s.embed_model, cache_dir=CACHE_DIR, alpha=s.hybrid_alpha)
    print(f"4) Base de conocimiento: {len(chunks)} fragmentos · modo de recuperación: {retriever.mode}")
    top = retriever.search("café y montaña", destino="medellin", k=3)
    print("   Prueba 'café y montaña' (Medellín):", [f"{h.chunk.id} {h.score:.2f}" for h in top])
    print("\nTodo listo. Arranca la app con:  streamlit run app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
