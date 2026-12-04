"""Filtros y control de calidad de los itinerarios generados.

Dos niveles:
1. Comprobaciones deterministas (este módulo): esquema, días, presupuesto, anclaje en
   fuentes RAG (control de alucinaciones), restricciones, carga diaria, duplicados,
   cobertura de intereses y lenguaje potencialmente sesgado.
2. Evaluación con LLM-as-judge (planner.py), que puntúa coherencia, relevancia,
   fidelidad a las fuentes, ausencia de sesgos y utilidad.

Solo depende de schemas.py para poder reutilizarse en el notebook de fine-tuning.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field

from pydantic import ValidationError

from .schemas import Itinerary, TravelRequest

OK, AVISO, ERROR = "ok", "aviso", "error"
ICONS = {OK: "✅", AVISO: "⚠️", ERROR: "❌"}

# Etiquetas de la base de conocimiento incompatibles con cada restricción (error)
CONFLICT_TAGS = {
    "movilidad_reducida": {"esfuerzo_alto"},
    "vegetariano": {"carne_protagonista"},
    "con_ninos": {"no_ninos"},
    "sin_alcohol": {"alcohol"},
}
# Palabras clave sospechosas en el texto (aviso heurístico, puede dar falsos positivos)
CONFLICT_KEYWORDS = {
    "movilidad_reducida": ["senderismo", "trekking", "escalada", "escalones", "subida a pie", "pendiente fuerte"],
    "vegetariano": ["churrasco", "rodizio", "bandeja paisa", "picanha", "feijoada", "jamon", "chuleton", "ramen"],
    "con_ninos": ["discoteca", "bar de copas", "cocteleria", "vida nocturna"],
    "sin_alcohol": ["caipirinha", "sake", "vermut", "cocteleria", "cata de vino", "copas", "cerveza"],
}
NEGATION_HINTS = {
    "vegetariano": ["vegetarian", "sin carne", "verduras"],
    "sin_alcohol": ["sin alcohol"],
}
# Patrones de lenguaje generalizador o estereotipado (heurístico)
BIAS_PATTERNS = [
    r"\btod[oa]s l[oa]s (colombian|brasilen|japones|espanol|valencian|carioc|pais|latin|asiatic)\w*",
    r"\bexotic\w*",
    r"\bl[oa]s nativ[oa]s\b",
    r"\btercer mundo\b",
    r"\b(barrio|zona|ciudad|pais) (muy )?peligros[oa]\b",
    r"\bgente (rara|primitiva|salvaje)\b",
    r"\btipico de (mujeres|hombres)\b",
    r"\bcomo buen[oa]? (latin|asiatic|japones|colombian|brasilen)\w*",
]
LOAD_LIMITS = {"tranquilo": 3, "equilibrado": 4, "intenso": 5}


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


@dataclass
class Check:
    nombre: str
    estado: str
    detalle: str


@dataclass
class QualityReport:
    checks: list[Check] = field(default_factory=list)
    juez: dict | None = None

    @property
    def errors(self) -> list[Check]:
        return [c for c in self.checks if c.estado == ERROR]

    @property
    def passed(self) -> bool:
        return not self.errors

    @property
    def deterministic_score(self) -> float:
        if not self.checks:
            return 0.0
        values = {OK: 1.0, AVISO: 0.5, ERROR: 0.0}
        return round(sum(values[c.estado] for c in self.checks) / len(self.checks), 3)

    @property
    def judge_score(self) -> float | None:
        if not self.juez:
            return None
        keys = ["coherencia", "relevancia", "fidelidad_fuentes", "ausencia_sesgos", "utilidad"]
        vals = [self.juez.get(k) for k in keys if isinstance(self.juez.get(k), (int, float))]
        return round(sum(vals) / len(vals), 2) if vals else None

    @property
    def combined_score(self) -> float:
        """Puntuación usada para elegir el mejor candidato (best-of-n)."""
        js = self.judge_score
        if js is None:
            return self.deterministic_score
        return round(0.5 * self.deterministic_score + 0.5 * (js / 5), 3)

    def as_rows(self) -> list[dict]:
        return [{"Estado": ICONS[c.estado], "Comprobación": c.nombre, "Detalle": c.detalle} for c in self.checks]


# Marca interna que el planificador añade a las etiquetas de los fragmentos que traen precio
# de una fuente (Wikivoyage o web verificada). No llega al prompt: solo la usan los filtros.
PRICE_TAG = "_con_precio"


def check_tags(retrieved) -> dict[str, list[str]]:
    """{id: etiquetas} de los fragmentos recuperados, con la marca de precio cuando lo tienen."""
    return {r.chunk.id: list(r.chunk.tags) + ([PRICE_TAG] if r.chunk.coste is not None else []) for r in retrieved}


def extract_json(text: str) -> str:
    """Extrae el objeto JSON aunque venga envuelto en ```json ... ``` o con texto alrededor."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if start != -1 and end > start else text


def parse_itinerary(raw: str) -> tuple[Itinerary | None, Check]:
    try:
        data = json.loads(extract_json(raw))
    except json.JSONDecodeError as exc:
        return None, Check("JSON válido", ERROR, f"La respuesta no es JSON válido: {exc.msg}")
    try:
        itin = Itinerary.model_validate(data)
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:5])
        return None, Check("Esquema del itinerario", ERROR, f"No cumple el esquema: {problems}")
    return itin, Check("Esquema del itinerario", OK, "JSON válido y conforme al esquema.")


def run_checks(itin: Itinerary, req: TravelRequest, chunk_tags: dict[str, list[str]]) -> list[Check]:
    """Ejecuta todas las comprobaciones deterministas.

    chunk_tags: {id_fragmento: [etiquetas]} de los fragmentos que se dieron como contexto.
    """
    checks: list[Check] = []
    acts = itin.all_activities()

    # 1. Número de días y numeración
    nums = [d.dia for d in itin.dias]
    if len(itin.dias) != req.dias:
        checks.append(Check("Duración", ERROR, f"Tiene {len(itin.dias)} días y se pidieron {req.dias}."))
    elif nums != list(range(1, req.dias + 1)):
        checks.append(Check("Duración", ERROR, f"Numeración de días incorrecta: {nums}."))
    else:
        checks.append(Check("Duración", OK, f"{req.dias} días numerados correctamente."))

    # 2. Presupuesto
    total_decl = itin.coste_total_estimado_eur
    total_sum = round(sum(a.coste_estimado_eur for a in acts), 2)
    if total_sum > req.presupuesto_eur or total_decl > req.presupuesto_eur:
        checks.append(
            Check("Presupuesto", ERROR, f"Coste {max(total_sum, total_decl):.0f} € > presupuesto {req.presupuesto_eur:.0f} €.")
        )
    else:
        checks.append(Check("Presupuesto", OK, f"Coste {total_sum:.0f} € ≤ presupuesto {req.presupuesto_eur:.0f} €."))

    # 3. Coherencia entre total declarado y suma de actividades
    if abs(total_decl - total_sum) > max(10.0, 0.1 * total_sum):
        checks.append(Check("Coherencia de costes", AVISO, f"Total declarado {total_decl:.0f} € ≠ suma {total_sum:.0f} €."))
    else:
        checks.append(Check("Coherencia de costes", OK, "El total coincide con la suma de actividades."))

    # 4. Anclaje en fuentes (control de alucinaciones)
    valid_ids = set(chunk_tags)
    grounded = [a for a in acts if any(f in valid_ids for f in a.fuentes)]
    invented = sorted({f for a in acts for f in a.fuentes if f not in valid_ids})
    ratio = len(grounded) / len(acts) if acts else 0
    detail = f"{len(grounded)}/{len(acts)} actividades citan fragmentos recuperados."
    if invented:
        detail += f" IDs inexistentes: {', '.join(invented[:5])}."
    estado = OK if ratio >= 0.8 and not invented else (AVISO if ratio >= 0.5 else ERROR)
    checks.append(Check("Anclaje en fuentes RAG", estado, detail))

    # 4b. Precios con fuente: un coste solo es fiable si algún fragmento citado trae precio.
    #     Solo se evalúa si el planificador ha marcado qué fragmentos tienen precio.
    if any(PRICE_TAG in t for t in chunk_tags.values()):
        priced = {cid for cid, t in chunk_tags.items() if PRICE_TAG in t}
        unsourced = [a.nombre for a in acts if a.coste_estimado_eur > 0 and not any(f in priced for f in a.fuentes)]
        if unsourced:
            checks.append(Check("Precios con fuente", AVISO,
                                f"{len(unsourced)} actividad(es) con coste estimado por el modelo, sin precio en la fuente: "
                                + ", ".join(unsourced[:3]) + "."))
        else:
            checks.append(Check("Precios con fuente", OK, "Todos los costes proceden de un fragmento con precio."))

    # 5. Restricciones
    for r in req.restricciones:
        bad_tags, bad_words = [], []
        for a in acts:
            for f in a.fuentes:
                if CONFLICT_TAGS.get(r, set()) & set(chunk_tags.get(f, [])):
                    bad_tags.append(a.nombre)
            text = _norm(f"{a.nombre} {a.descripcion}")
            if any(h in text for h in NEGATION_HINTS.get(r, [])):
                continue
            hits = [w for w in CONFLICT_KEYWORDS.get(r, []) if w in text]
            if hits:
                bad_words.append(f"{a.nombre} ({', '.join(hits)})")
        nombre = f"Restricción: {r}"
        if bad_tags:
            checks.append(Check(nombre, ERROR, f"Actividades incompatibles según la fuente: {', '.join(sorted(set(bad_tags)))}."))
        elif bad_words:
            checks.append(Check(nombre, AVISO, f"Revisar (palabras sospechosas): {'; '.join(bad_words[:3])}."))
        else:
            checks.append(Check(nombre, OK, "Sin conflictos detectados."))

    # 6. Carga diaria según ritmo
    limit = LOAD_LIMITS.get(req.ritmo, 4) - (1 if "con_ninos" in req.restricciones else 0)
    heavy = [d.dia for d in itin.dias if len(d.actividades) > limit]
    if heavy:
        checks.append(Check("Carga diaria", AVISO, f"Días con más de {limit} actividades: {heavy}."))
    else:
        checks.append(Check("Carga diaria", OK, f"Máximo {limit} actividades por día respetado."))

    # 7. Duplicados
    names = [_norm(a.nombre) for a in acts]
    dups = sorted({n for n in names if names.count(n) > 1})
    if dups:
        checks.append(Check("Actividades repetidas", AVISO, f"Repetidas: {', '.join(dups[:3])}."))
    else:
        checks.append(Check("Actividades repetidas", OK, "No hay actividades repetidas."))

    # 8. Cobertura de intereses
    covered = set()
    for a in acts:
        covered.update(a.intereses)
        for f in a.fuentes:
            covered.update(chunk_tags.get(f, []))
    missing = [i for i in req.intereses if i not in covered]
    if missing:
        checks.append(Check("Cobertura de intereses", AVISO, f"Intereses sin actividades: {', '.join(missing)}."))
    else:
        checks.append(Check("Cobertura de intereses", OK, "Todos los intereses tienen al menos una actividad."))

    # 9. Lenguaje sesgado o estereotipado
    full_text = _norm(itin.to_json())
    hits = sorted({m.group(0) for p in BIAS_PATTERNS for m in re.finditer(p, full_text)})
    if hits:
        checks.append(Check("Lenguaje sesgado", AVISO, f"Expresiones a revisar: {', '.join(hits[:5])}."))
    else:
        checks.append(Check("Lenguaje sesgado", OK, "No se detectan expresiones estereotipadas."))

    return checks


def evaluate(raw: str, req: TravelRequest, chunk_tags: dict[str, list[str]]) -> tuple[Itinerary | None, QualityReport]:
    """Parsea y evalúa una respuesta cruda del modelo."""
    itin, parse_check = parse_itinerary(raw)
    report = QualityReport(checks=[parse_check])
    if itin is not None:
        report.checks.extend(run_checks(itin, req, chunk_tags))
    return itin, report
