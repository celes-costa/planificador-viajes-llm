"""Construcción de prompts a partir de plantillas en /prompts.

Técnicas de prompting aplicadas:
- System prompt con rol y reglas no negociables (system.md).
- Few-shot con un ejemplo de formato en un destino ficticio (fewshot_example.json),
  para enseñar estructura y estilo sin filtrar contenido de los destinos reales.
- Salida estructurada: esquema JSON explícito + modo JSON de la API.
- Grounding: el contexto RAG va etiquetado con IDs que el modelo debe citar.
- Plantillas específicas para modificar (feedback del usuario) y reparar (errores de calidad).
Se usa string.Template ($variable) para que las llaves del JSON no interfieran.
"""
from __future__ import annotations

from string import Template

from .config import PROMPTS_DIR
from .schemas import ITINERARY_SCHEMA_TEXT, TravelRequest

JUDGE_SYSTEM = (
    "Eres un evaluador estricto e imparcial de itinerarios de viaje. "
    "Respondes únicamente con JSON válido."
)


def _load(name: str) -> str:
    return (PROMPTS_DIR / name).read_text(encoding="utf-8")


def system_prompt() -> str:
    return _load("system.md")


def build_generate_prompt(req: TravelRequest, context: str, preferences: str) -> str:
    return Template(_load("generate.md")).substitute(
        schema=ITINERARY_SCHEMA_TEXT,
        fewshot=_load("fewshot_example.json"),
        context=context,
        preferences=preferences or "Sin historial suficiente todavía.",
        request=req.to_prompt_text(),
    )


def build_modify_prompt(req: TravelRequest, current_json: str, feedback: str, context: str) -> str:
    return Template(_load("modify.md")).substitute(
        feedback=feedback.strip(),
        current=current_json,
        schema=ITINERARY_SCHEMA_TEXT,
        context=context,
        request=req.to_prompt_text(),
    )


def build_repair_prompt(req: TravelRequest, previous: str, errors: list[str], context: str) -> str:
    return Template(_load("repair.md")).substitute(
        errors="\n".join(f"- {e}" for e in errors),
        previous=previous,
        schema=ITINERARY_SCHEMA_TEXT,
        context=context,
        request=req.to_prompt_text(),
    )


def build_judge_prompt(req: TravelRequest, itinerary_json: str, context: str) -> str:
    return Template(_load("judge.md")).substitute(
        request=req.to_prompt_text(), context=context, itinerary=itinerary_json
    )
