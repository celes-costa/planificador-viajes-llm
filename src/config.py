"""Configuración central: rutas del proyecto y parámetros leídos de .env.

La API key nunca se escribe en el código: se lee de la variable GEMINI_API_KEY
del fichero .env (ver .env.example) o, en Streamlit Community Cloud, de los
secretos de la aplicación (st.secrets), que no forman parte del repositorio.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
KB_DIR = ROOT_DIR / "data" / "knowledge_base"
PROMPTS_DIR = ROOT_DIR / "prompts"
FEEDBACK_DIR = ROOT_DIR / "data" / "feedback"
LOG_DIR = ROOT_DIR / "data" / "logs"
CACHE_DIR = ROOT_DIR / "data" / "cache"

# override=False: si la variable ya existe en el sistema, se respeta.
load_dotenv(ROOT_DIR / ".env", override=False)


def _get(name: str, default: str | None = None) -> str | None:
    """Variable de entorno (.env en local) o, si no existe, secreto de Streamlit Cloud."""
    value = os.getenv(name)
    if value is not None:
        return value
    try:
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:  # noqa: BLE001 - sin secrets.toml (uso local o fuera de Streamlit)
        pass
    return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(_get(name, default))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(_get(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    api_key: str | None
    gen_model: str
    judge_model: str
    fallback_models: tuple[str, ...]
    embed_model: str
    n_candidates: int
    top_k: int
    temperature: float
    max_repairs: int
    hybrid_alpha: float
    timeout_s: int = 300
    thinking_level: str = "low"
    demo_publica: bool = False  # DEMO_PUBLICA=1 en la demo de Streamlit Cloud (avisos de cuota y de datos no persistentes)
    app_user: str | None = None  # APP_USER y APP_PASSWORD: acceso restringido a la demo (solo en los secretos)
    app_password: str | None = None

    @property
    def api_key_ok(self) -> bool:
        return bool(self.api_key) and self.api_key != "pega_aqui_tu_api_key"


def get_settings() -> Settings:
    """Lee la configuración en cada llamada (permite cambiar .env sin reiniciar el código)."""
    return Settings(
        api_key=_get("GEMINI_API_KEY"),
        gen_model=_get("GEMINI_MODEL", "gemini-3.6-flash"),
        judge_model=_get("GEMINI_JUDGE_MODEL", "gemini-3.5-flash-lite"),
        fallback_models=tuple(
            m.strip()
            for m in _get("GEMINI_FALLBACK_MODELS", "gemini-3.8-flash,gemini-3.5-flash-lite").split(",")
            if m.strip()
        ),
        embed_model=_get(
            "EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        ),
        n_candidates=max(1, min(3, _env_int("N_CANDIDATES", 2))),
        top_k=max(4, min(20, _env_int("RAG_TOP_K", 12))),
        temperature=_env_float("GEN_TEMPERATURE", 0.8),
        max_repairs=max(0, min(3, _env_int("MAX_REPAIRS", 1))),
        hybrid_alpha=max(0.0, min(1.0, _env_float("HYBRID_ALPHA", 0.5))),
        timeout_s=max(30, min(900, _env_int("GEMINI_TIMEOUT_S", 300))),
        thinking_level=_get("GEMINI_THINKING_LEVEL", "low").strip().lower(),
        demo_publica=(_get("DEMO_PUBLICA", "0") or "0").strip().lower() in ("1", "true", "si", "sí"),
        app_user=(_get("APP_USER") or "").strip() or None,
        app_password=_get("APP_PASSWORD") or None,
    )


for _d in (FEEDBACK_DIR, LOG_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)
