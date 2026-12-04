"""Modelos de datos (Pydantic v2): petición del usuario e itinerario estructurado.

El esquema del itinerario es el contrato entre el prompt, el LLM, los filtros de
calidad y el dataset de fine-tuning: todos usan exactamente esta estructura.
"""
from __future__ import annotations

import json
import unicodedata
from typing import Literal

from pydantic import BaseModel, Field, field_validator

DESTINOS: dict[str, str] = {
    "valencia": "Valencia (España)",
    "medellin": "Medellín (Colombia)",
    "rio": "Río de Janeiro (Brasil)",
    "kioto": "Kioto (Japón)",
}

# Clave interna (= etiqueta de la base de conocimiento) -> texto visible
INTERESES: dict[str, str] = {
    "cultura": "Cultura e historia",
    "gastronomia": "Gastronomía",
    "naturaleza": "Naturaleza y aire libre",
    "aventura": "Aventura y deporte",
    "playa": "Playa",
    "ocio_nocturno": "Vida nocturna y música",
    "innovacion": "Innovación, ciencia y tecnología",
    "mercados": "Mercados y compras",
    "relax": "Relax y ritmo tranquilo",
}

RESTRICCIONES: dict[str, str] = {
    "movilidad_reducida": "Movilidad reducida (evitar escaleras y esfuerzo alto)",
    "vegetariano": "Dieta vegetariana",
    "con_ninos": "Viajo con niños",
    "sin_alcohol": "Sin planes centrados en alcohol",
}

RITMOS = ("tranquilo", "equilibrado", "intenso")
FRANJAS = ("mañana", "tarde", "noche")


def _strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


class TravelRequest(BaseModel):
    destino: str
    dias: int = Field(ge=1, le=7)
    presupuesto_eur: float = Field(gt=0, description="Gasto en destino sin vuelos ni alojamiento")
    intereses: list[str] = Field(min_length=1)
    restricciones: list[str] = Field(default_factory=list)
    ritmo: Literal["tranquilo", "equilibrado", "intenso"] = "equilibrado"
    notas: str = ""

    @field_validator("destino")
    @classmethod
    def _destino_valido(cls, v: str) -> str:
        if v not in DESTINOS:
            raise ValueError(f"Destino no soportado: {v}")
        return v

    @property
    def destino_nombre(self) -> str:
        return DESTINOS[self.destino]

    def to_prompt_text(self) -> str:
        """Representación legible de la petición que se inserta en el prompt."""
        intereses = ", ".join(f"{INTERESES.get(i, i)} [{i}]" for i in self.intereses)
        restr = ", ".join(RESTRICCIONES.get(r, r) for r in self.restricciones) or "ninguna"
        lines = [
            f"- Destino: {self.destino_nombre}",
            f"- Duración: {self.dias} días",
            f"- Presupuesto total en destino (sin vuelos ni alojamiento): {self.presupuesto_eur:.0f} EUR por persona",
            f"- Intereses (usa estas claves en el campo 'intereses'): {intereses}",
            f"- Restricciones: {restr}",
            f"- Ritmo de viaje: {self.ritmo}",
        ]
        if self.notas.strip():
            lines.append(f"- Requisitos adicionales del viajero: {self.notas.strip()}")
        return "\n".join(lines)


class Activity(BaseModel):
    franja: str
    nombre: str = Field(min_length=2)
    descripcion: str = Field(min_length=10)
    coste_estimado_eur: float = Field(ge=0)
    intereses: list[str] = Field(default_factory=list)
    fuentes: list[str] = Field(default_factory=list)

    @field_validator("franja")
    @classmethod
    def _normaliza_franja(cls, v: str) -> str:
        raw = _strip_accents(v.strip().lower())
        if raw.startswith("man") or raw == "morning":
            return "mañana"
        if raw.startswith("medio") or raw.startswith("tarde") or raw == "afternoon":
            return "tarde"
        if raw.startswith("noche") or raw == "evening" or raw == "night":
            return "noche"
        raise ValueError(f"Franja no válida: {v}")


class DayPlan(BaseModel):
    dia: int = Field(ge=1)
    titulo: str
    actividades: list[Activity] = Field(min_length=1)


class Itinerary(BaseModel):
    destino: str
    resumen: str
    dias: list[DayPlan] = Field(min_length=1)
    coste_total_estimado_eur: float = Field(ge=0)
    consejos: list[str] = Field(default_factory=list)
    advertencias: list[str] = Field(default_factory=list)
    cambios_aplicados: list[str] = Field(default_factory=list)

    def all_activities(self) -> list[Activity]:
        return [a for d in self.dias for a in d.actividades]

    def to_json(self) -> str:
        return json.dumps(self.model_dump(), ensure_ascii=False, indent=2)


# Descripción compacta del esquema que se incluye en los prompts.
ITINERARY_SCHEMA_TEXT = """{
  "destino": "string",
  "resumen": "string (2-3 frases que expliquen cómo encaja el plan con el viajero)",
  "dias": [
    {
      "dia": 1,
      "titulo": "string",
      "actividades": [
        {
          "franja": "mañana | tarde | noche",
          "nombre": "string (nombre del lugar o actividad tal como aparece en el contexto)",
          "descripcion": "string (qué hacer y por qué encaja con el viajero)",
          "coste_estimado_eur": 0,
          "intereses": ["claves de interés que cubre, p. ej. cultura"],
          "fuentes": ["IDs de los fragmentos del contexto que respaldan la actividad, p. ej. VLC-WV-03"]
        }
      ]
    }
  ],
  "coste_total_estimado_eur": 0,
  "consejos": ["string"],
  "advertencias": ["string (limitaciones, información no disponible en el contexto, avisos de seguridad prácticos)"],
  "cambios_aplicados": ["string (solo al modificar un itinerario: qué se ha cambiado)"]
}"""
