"""Bucle de feedback del usuario (requisito 6, alcance acotado).

No es RLHF: no se actualizan pesos del modelo. Es un bucle de refuerzo ligero
inspirado en RL en tres piezas:
1. Señal de recompensa explícita: valoraciones 👍 (+1) / 👎 (-1) con comentario.
2. Actualización de la "política" de generación: pesos acumulados por interés que
   se inyectan en el prompt y añaden consultas de recuperación en las siguientes
   peticiones (los intereses que el usuario premia ganan presencia).
3. Dataset de preferencias: cada modificación guarda el par (rechazado, elegido),
   materia prima para un ajuste por preferencias (p. ej. DPO) en el futuro.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .schemas import INTERESES, Itinerary, TravelRequest

DECAY = 0.9  # las valoraciones antiguas pierden peso poco a poco


class FeedbackStore:
    def __init__(self, folder: Path):
        self.folder = folder
        self.folder.mkdir(parents=True, exist_ok=True)
        self.ratings_file = folder / "valoraciones.jsonl"
        self.pairs_file = folder / "pares_preferencia.jsonl"
        self.weights_file = folder / "pesos_preferencias.json"

    # ---------- persistencia ----------
    def _append(self, path: Path, record: dict) -> None:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _read_jsonl(self, path: Path) -> list[dict]:
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def weights(self) -> dict[str, float]:
        if not self.weights_file.exists():
            return {}
        return json.loads(self.weights_file.read_text(encoding="utf-8"))

    def _save_weights(self, w: dict[str, float]) -> None:
        self.weights_file.write_text(json.dumps(w, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- señales ----------
    def record_rating(
        self, req: TravelRequest, itin: Itinerary, rating: int, comment: str, quality_score: float, version: int
    ) -> dict[str, float]:
        """Guarda la valoración y actualiza los pesos por interés. Devuelve los pesos nuevos."""
        self._append(
            self.ratings_file,
            {
                "fecha": datetime.now().isoformat(timespec="seconds"),
                "destino": req.destino,
                "peticion": req.model_dump(),
                "version": version,
                "valoracion": rating,
                "comentario": comment,
                "puntuacion_calidad": quality_score,
                "itinerario": itin.model_dump(),
            },
        )
        w = {k: round(v * DECAY, 3) for k, v in self.weights().items()}
        # Crédito completo a los intereses pedidos y medio crédito a los que el itinerario
        # cubrió de forma incidental: la señal premia sobre todo lo que el usuario eligió.
        incidental = {i for a in itin.all_activities() for i in a.intereses if i in INTERESES} - set(req.intereses)
        for interest in req.intereses:
            w[interest] = round(w.get(interest, 0.0) + rating, 3)
        for interest in incidental:
            w[interest] = round(w.get(interest, 0.0) + 0.5 * rating, 3)
        self._save_weights(w)
        return w

    def record_pair(self, req: TravelRequest, rejected: Itinerary, chosen: Itinerary, feedback: str) -> None:
        self._append(
            self.pairs_file,
            {
                "fecha": datetime.now().isoformat(timespec="seconds"),
                "peticion": req.model_dump(),
                "feedback": feedback,
                "rechazado": rejected.model_dump(),
                "elegido": chosen.model_dump(),
            },
        )

    # ---------- uso en la generación ----------
    def learned_interests(self, top: int = 2, threshold: float = 1.0) -> list[str]:
        w = self.weights()
        return [k for k, v in sorted(w.items(), key=lambda kv: -kv[1]) if v >= threshold][:top]

    def preference_hint(self) -> str:
        w = self.weights()
        pos = [f"{INTERESES.get(k, k)} ({v:+.1f})" for k, v in sorted(w.items(), key=lambda kv: -kv[1]) if v >= 1]
        neg = [f"{INTERESES.get(k, k)} ({v:+.1f})" for k, v in sorted(w.items(), key=lambda kv: kv[1]) if v <= -1]
        parts = []
        if pos:
            parts.append("Valorados positivamente en itinerarios anteriores: " + ", ".join(pos[:3]) + ".")
        if neg:
            parts.append("Valorados negativamente: " + ", ".join(neg[:3]) + ". Dales menos peso salvo que el viajero los pida.")
        if parts:
            parts.append("Úsalo solo para desempatar: la petición actual del viajero manda.")
        return " ".join(parts)

    # ---------- consulta ----------
    def ratings(self) -> list[dict]:
        return self._read_jsonl(self.ratings_file)

    def pairs(self) -> list[dict]:
        return self._read_jsonl(self.pairs_file)
