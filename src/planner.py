"""Orquestación del flujo completo de planificación.

plan():   RAG multi-consulta -> prompt (system + few-shot + contexto + petición)
          -> n candidatos (best-of-n) -> control de calidad determinista
          -> reparación automática si hay errores -> juez LLM -> selección del mejor.
modify(): reutiliza el itinerario actual + comentario del usuario, recupera
          contexto nuevo a partir del comentario y vuelve a pasar los filtros.
Cada ejecución queda registrada en data/logs/ejecuciones.jsonl como evidencia.
"""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

from . import prompts
from .quality import check_tags
from .config import LOG_DIR, Settings
from .feedback import FeedbackStore
from .ft_format import FT_CONTEXT_K, build_ft_messages
from .llm_client import GeminiClient, LLMError
from .quality import QualityReport, evaluate, extract_json
from .rag import HybridRetriever, RetrievedChunk, build_context
from .schemas import Itinerary, TravelRequest

ProgressCb = Callable[[str], None]


@dataclass
class Candidate:
    idx: int
    itinerary: Itinerary | None
    report: QualityReport
    raw: str
    repairs: int = 0
    error: str | None = None


@dataclass
class PlanResult:
    request: TravelRequest
    itinerary: Itinerary
    report: QualityReport
    candidates: list[Candidate]
    retrieved: list[RetrievedChunk]
    prompt_text: str
    version: int
    llm_calls: list[dict] = field(default_factory=list)
    seconds: float = 0.0
    feedback_used: str | None = None
    engine: str = "Gemini (API)"
    # Motor local: controles del itinerario tal como lo generó el modelo ajustado,
    # antes de que Gemini lo reparase (None si no hubo reparación).
    initial_report: QualityReport | None = None


class PlanningError(RuntimeError):
    pass


def _silent(_msg: str) -> None:
    """Los hilos de trabajo no escriben en la interfaz (Streamlit solo admite el hilo principal)."""


class TravelPlanner:
    def __init__(self, retriever: HybridRetriever, client: GeminiClient, settings: Settings, store: FeedbackStore):
        self.retriever = retriever
        self.client = client
        self.settings = settings
        self.store = store
        self._calls: list[dict] = []
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ API
    def plan(self, req: TravelRequest, progress: ProgressCb | None = None) -> PlanResult:
        progress = progress or (lambda _m: None)
        self._calls = []
        t0 = time.perf_counter()

        progress("Recuperando información del destino (RAG híbrido)…")
        learned = self.store.learned_interests()
        retrieved = self.retriever.retrieve_for_request(req, k_total=self.settings.top_k, learned_interests=learned)
        context = build_context(retrieved)
        tags = check_tags(retrieved)

        prompt = prompts.build_generate_prompt(req, context, self.store.preference_hint())
        system = prompts.system_prompt()

        n = self.settings.n_candidates
        progress(f"Generando {n} candidato(s) en paralelo…")
        # Los candidatos son independientes, así que se piden a la vez: el tiempo total
        # pasa a ser el del candidato más lento y no la suma de todos.
        candidates: list[Candidate] = []
        with ThreadPoolExecutor(max_workers=n) as pool:
            futures = {
                pool.submit(self._generate_candidate, i + 1, system, prompt, req, context, tags, _silent): i + 1
                for i in range(n)
            }
            for fut in as_completed(futures):
                cand = fut.result()
                candidates.append(cand)
                estado = "válido" if cand.itinerary else f"sin itinerario ({cand.error or 'no superó los filtros'})"
                extra = f", {cand.repairs} reparación(es)" if cand.repairs else ""
                progress(f"Candidato {cand.idx} listo: {estado}{extra}.")
        candidates.sort(key=lambda c: c.idx)

        best = self._select(candidates, req, context, progress)
        result = PlanResult(
            request=req,
            itinerary=best.itinerary,
            report=best.report,
            candidates=candidates,
            retrieved=retrieved,
            prompt_text=f"[SYSTEM]\n{system}\n\n[USER]\n{prompt}",
            version=1,
            llm_calls=self._calls,
            seconds=round(time.perf_counter() - t0, 1),
        )
        self._log("plan", result)
        return result

    def plan_local(self, req: TravelRequest, local_model, progress: ProgressCb | None = None) -> PlanResult:
        """Genera con el modelo ajustado (Qwen2.5-1.5B + LoRA) en local.

        Usa el mismo formato de prompt que el dataset de entrenamiento y los mismos
        filtros de calidad que el motor Gemini. Genera un único candidato (en CPU cada
        generación tarda minutos) y, si hay clave de Gemini, lo evalúa con el mismo juez.
        """
        progress = progress or (lambda _m: None)
        self._calls = []
        t0 = time.perf_counter()
        progress("Recuperando información del destino (RAG híbrido)…")
        retrieved = self.retriever.retrieve_for_request(req, k_total=FT_CONTEXT_K)
        context = build_context(retrieved)
        tags = check_tags(retrieved)
        messages = build_ft_messages(req, retrieved)

        progress("Generando con el modelo ajustado en CPU (puede tardar varios minutos)…")
        resp = local_model.generate(messages)
        self._calls.append(
            {
                "uso": "generación c1 (local)",
                "modelo": resp.model,
                "latencia_s": resp.latency_s,
                "tokens_entrada": resp.prompt_tokens,
                "tokens_salida": resp.output_tokens,
            }
        )
        itin, report = evaluate(resp.text, req, tags)
        cand = Candidate(1, itin, report, resp.text)
        initial_report = None
        engine = resp.model
        # Si el itinerario local no supera los filtros, Gemini lo repara con la misma
        # plantilla de reparación que usa el motor principal (errores concretos + contexto RAG).
        if not report.passed and self.client is not None and self.settings.max_repairs > 0:
            initial_report = report
            progress("El itinerario local tiene errores: Gemini intenta repararlo…")
            cand = self._repair(cand, prompts.system_prompt(), req, context, tags, progress)
            itin, report = cand.itinerary, cand.report
            if cand.repairs:
                engine = f"{resp.model} + reparación con Gemini"
        if itin is None:
            raise PlanningError(
                "El modelo local no produjo un itinerario válido: "
                + "; ".join(f"{c.nombre}: {c.detalle}" for c in report.errors)
            )
        if self.client is not None:
            progress("Evaluando con el modelo juez (Gemini)…")
            self._judge(cand, req, context)
        result = PlanResult(
            request=req,
            itinerary=itin,
            report=report,
            candidates=[cand],
            retrieved=retrieved,
            prompt_text="\n\n".join(f"[{m['role'].upper()}]\n{m['content']}" for m in messages),
            version=1,
            llm_calls=self._calls,
            seconds=round(time.perf_counter() - t0, 1),
            engine=engine,
            initial_report=initial_report,
        )
        self._log("plan_local", result)
        return result

    def modify(self, current: PlanResult, feedback: str, progress: ProgressCb | None = None) -> PlanResult:
        progress = progress or (lambda _m: None)
        self._calls = []
        t0 = time.perf_counter()
        req = current.request

        progress("Buscando información relacionada con tu comentario…")
        retrieved = self.retriever.retrieve_for_request(req, k_total=self.settings.top_k, extra_queries=[feedback])
        # Se conservan los fragmentos que ya citaba el itinerario actual.
        cited = {f for a in current.itinerary.all_activities() for f in a.fuentes}
        have = {r.chunk.id for r in retrieved}
        for r in current.retrieved:
            if r.chunk.id in cited and r.chunk.id not in have:
                retrieved.append(r)
        context = build_context(retrieved)
        tags = check_tags(retrieved)

        prompt = prompts.build_modify_prompt(req, current.itinerary.to_json(), feedback, context)
        system = prompts.system_prompt()
        progress("Aplicando los cambios solicitados…")
        cand = self._generate_candidate(1, system, prompt, req, context, tags, progress, temperature=0.4)
        best = self._select([cand], req, context, progress)

        self.store.record_pair(req, current.itinerary, best.itinerary, feedback)
        result = PlanResult(
            request=req,
            itinerary=best.itinerary,
            report=best.report,
            candidates=[cand],
            retrieved=retrieved,
            prompt_text=f"[SYSTEM]\n{system}\n\n[USER]\n{prompt}",
            version=current.version + 1,
            llm_calls=self._calls,
            seconds=round(time.perf_counter() - t0, 1),
            feedback_used=feedback,
        )
        self._log("modificacion", result)
        return result

    # ------------------------------------------------------------ internals
    def _call(self, system: str, prompt: str, temperature: float, purpose: str, model: str | None = None) -> str:
        resp = self.client.generate_json(system, prompt, temperature=temperature, model=model)
        with self._lock:
            self._calls.append(
                {
                    "uso": purpose,
                    "modelo": resp.model,
                    "latencia_s": resp.latency_s,
                    "tokens_entrada": resp.prompt_tokens,
                    "tokens_salida": resp.output_tokens,
                }
            )
        return resp.text

    def _generate_candidate(
        self,
        idx: int,
        system: str,
        prompt: str,
        req: TravelRequest,
        context: str,
        tags: dict[str, list[str]],
        progress: ProgressCb,
        temperature: float | None = None,
    ) -> Candidate:
        temp = self.settings.temperature if temperature is None else temperature
        try:
            raw = self._call(system, prompt, temp, f"generación c{idx}")
        except LLMError as exc:
            return Candidate(idx, None, QualityReport(), "", error=str(exc))
        itin, report = evaluate(raw, req, tags)
        return self._repair(Candidate(idx, itin, report, raw), system, req, context, tags, progress)

    def _repair(
        self,
        cand: Candidate,
        system: str,
        req: TravelRequest,
        context: str,
        tags: dict[str, list[str]],
        progress: ProgressCb,
    ) -> Candidate:
        """Bucle de reparación: devuelve los errores concretos al LLM y vuelve a evaluar."""
        idx, itin, report, raw = cand.idx, cand.itinerary, cand.report, cand.raw
        repairs = 0
        while not report.passed and repairs < self.settings.max_repairs:
            repairs += 1
            progress(f"Candidato {idx}: corrigiendo {len(report.errors)} error(es) de calidad (intento {repairs})…")
            errors = [f"{c.nombre}: {c.detalle}" for c in report.errors]
            previous = itin.to_json() if itin else extract_json(raw)
            repair_prompt = prompts.build_repair_prompt(req, previous, errors, context)
            try:
                raw = self._call(system, repair_prompt, 0.3, f"reparación c{idx}")
            except LLMError as exc:
                return Candidate(idx, itin, report, raw, repairs, error=str(exc))
            new_itin, new_report = evaluate(raw, req, tags)
            if new_itin is not None or itin is None:
                itin, report = new_itin, new_report
        return Candidate(idx, itin, report, raw, repairs)

    def _judge(self, cand: Candidate, req: TravelRequest, context: str) -> None:
        jp = prompts.build_judge_prompt(req, cand.itinerary.to_json(), context)
        try:
            raw = self._call(prompts.JUDGE_SYSTEM, jp, 0.0, f"juez c{cand.idx}", model=self.client.judge_model)
            cand.report.juez = json.loads(extract_json(raw))
        except (LLMError, json.JSONDecodeError) as exc:
            cand.report.juez = {"error": f"No se pudo evaluar: {exc}"}

    def _select(self, candidates: list[Candidate], req: TravelRequest, context: str, progress: ProgressCb) -> Candidate:
        valid = [c for c in candidates if c.itinerary is not None]
        if not valid:
            msgs = [c.error or "; ".join(f"{x.nombre}: {x.detalle}" for x in c.report.errors) for c in candidates]
            raise PlanningError("Ningún candidato produjo un itinerario válido. " + " | ".join(msgs))
        progress(f"Evaluando {len(valid)} candidato(s) con el modelo juez…")
        with ThreadPoolExecutor(max_workers=len(valid)) as pool:
            list(pool.map(lambda c: self._judge(c, req, context), valid))
        # Prioridad: sin errores bloqueantes y, después, mayor puntuación combinada.
        return max(valid, key=lambda c: (c.report.passed, c.report.combined_score))

    def _log(self, kind: str, res: PlanResult) -> None:
        record = {
            "fecha": datetime.now().isoformat(timespec="seconds"),
            "tipo": kind,
            "motor": res.engine,
            "version": res.version,
            "peticion": res.request.model_dump(),
            "feedback": res.feedback_used,
            "modo_rag": self.retriever.mode,
            "fragmentos": [r.chunk.id for r in res.retrieved],
            "candidatos": [
                {
                    "id": c.idx,
                    "valido": c.itinerary is not None,
                    "reparaciones": c.repairs,
                    "puntuacion_determinista": c.report.deterministic_score,
                    "puntuacion_juez": c.report.judge_score,
                    "puntuacion_combinada": c.report.combined_score,
                    "error": c.error,
                }
                for c in res.candidates
            ],
            "checks_iniciales": [vars(c) for c in res.initial_report.checks] if res.initial_report else None,
            "checks_finales": [vars(c) for c in res.report.checks],
            "juez_final": res.report.juez,
            "llamadas_llm": res.llm_calls,
            "segundos": res.seconds,
        }
        with (LOG_DIR / "ejecuciones.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
