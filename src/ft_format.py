"""Formato de prompt del modelo ajustado (fine-tuning).

Es el formato exacto con el que se construyó el dataset de entrenamiento
(finetuning/build_dataset.py) y el que usa la aplicación cuando genera con el
modelo local Qwen2.5-1.5B + LoRA. Mantenerlo en un único sitio garantiza que el
modelo recibe en producción lo mismo que vio al entrenar.
"""
from __future__ import annotations

from .rag import RetrievedChunk, build_context
from .schemas import TravelRequest

FT_CONTEXT_K = 8  # número de fragmentos de contexto usados en el dataset

FT_SYSTEM = (
    "Eres un planificador de viajes. Diseña itinerarios usando solo los lugares del CONTEXTO, "
    "cita sus IDs en 'fuentes', respeta días, presupuesto, restricciones y ritmo, y responde "
    "únicamente con un JSON con las claves destino, resumen, dias (dia, titulo, actividades con "
    "franja, nombre, descripcion, coste_estimado_eur, intereses, fuentes), coste_total_estimado_eur, "
    "consejos, advertencias y cambios_aplicados."
)


def build_ft_user(req: TravelRequest, retrieved: list[RetrievedChunk]) -> str:
    return (
        f"PETICIÓN DEL VIAJERO\n{req.to_prompt_text()}\n\n"
        f"CONTEXTO RECUPERADO\n{build_context(retrieved, training_format=True)}\n\n"
        "Devuelve solo el JSON del itinerario."
    )


def build_ft_messages(req: TravelRequest, retrieved: list[RetrievedChunk]) -> list[dict]:
    return [
        {"role": "system", "content": FT_SYSTEM},
        {"role": "user", "content": build_ft_user(req, retrieved)},
    ]
