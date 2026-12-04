"""Cliente del LLM preentrenado (Google Gemini vía SDK google-genai).

Encapsula: llamada en modo JSON, reintentos con espera exponencial ante saturación
(503/500) o límite de cuota (429), cambio automático a modelos de reserva cuando el
principal no responde, y registro del modelo que respondió, la latencia y los tokens.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from google import genai
from google.genai import errors, types


class LLMError(RuntimeError):
    """Error controlado que la interfaz muestra al usuario."""


@dataclass
class LLMResponse:
    text: str
    model: str
    latency_s: float
    prompt_tokens: int | None
    output_tokens: int | None


_REASONS = {
    429: "límite de peticiones del nivel gratuito (por minuto o diario)",
    500: "error interno del servicio",
    503: "modelo saturado por alta demanda",
    504: "el servicio agotó su tiempo de respuesta",
    404: "modelo no disponible para esta clave",
}


def _is_timeout(exc: BaseException) -> bool:
    """Detecta un timeout de red sin depender de la librería HTTP concreta del SDK."""
    seen = 0
    while exc is not None and seen < 5:
        if isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower():
            return True
        exc = exc.__cause__ or exc.__context__
        seen += 1
    return False


class GeminiClient:
    RETRY_CODES = {500, 503, 504}      # se reintenta el mismo modelo
    SWITCH_CODES = {404, 429, 500, 503, 504}  # si persiste, se pasa al siguiente modelo

    def __init__(
        self,
        api_key: str,
        model: str,
        judge_model: str,
        fallback_models: tuple[str, ...] | list[str] = (),
        max_retries: int = 2,
        base_wait_s: float = 4.0,
        timeout_s: int = 300,
        thinking_level: str = "low",
    ):
        if not api_key:
            raise LLMError("Falta GEMINI_API_KEY en el fichero .env")
        # Se pasa la clave explícitamente para no depender de GOOGLE_API_KEY.
        # Tiempo máximo por llamada: evita que la app se quede colgada esperando.
        self._client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=timeout_s * 1000))
        self.timeout_s = timeout_s
        self.model = model
        self.judge_model = judge_model
        self.fallback_models = list(fallback_models)
        self.max_retries = max_retries
        # Nivel de razonamiento interno ("minimal", "low", "medium", "high" o "" para el valor por defecto).
        # Rellenar un JSON a partir de un contexto dado no necesita razonamiento largo, y bajarlo reduce la latencia.
        self.thinking_level = thinking_level
        self._no_thinking_models: set[str] = set()
        self.base_wait_s = base_wait_s

    def _chain(self, first: str) -> list[str]:
        chain = [first]
        for m in self.fallback_models:
            if m not in chain:
                chain.append(m)
        return chain

    def generate_json(
        self,
        system: str,
        prompt: str,
        temperature: float = 0.7,
        model: str | None = None,
    ) -> LLMResponse:
        """Genera JSON probando el modelo pedido y, si está saturado, los de reserva."""
        failures: list[str] = []
        for current in self._chain(model or self.model):
            for attempt in range(self.max_retries):
                config = self._config(system, temperature, current)
                t0 = time.perf_counter()
                try:
                    resp = self._client.models.generate_content(model=current, contents=prompt, config=config)
                except errors.APIError as exc:
                    code = getattr(exc, "code", None)
                    if code == 400 and config.thinking_config is not None and "think" in str(exc).lower():
                        # El modelo no admite el nivel de razonamiento pedido: se repite sin él.
                        self._no_thinking_models.add(current)
                        config = self._config(system, temperature, current)
                        t0 = time.perf_counter()
                        try:
                            resp = self._client.models.generate_content(model=current, contents=prompt, config=config)
                            return self._to_response(resp, current, time.perf_counter() - t0)
                        except errors.APIError as exc2:
                            exc, code = exc2, getattr(exc2, "code", None)
                    if code in self.RETRY_CODES and attempt < self.max_retries - 1:
                        time.sleep(self.base_wait_s * 2**attempt)
                        continue
                    if code in self.SWITCH_CODES:
                        failures.append(f"{current}: {_REASONS.get(code, code)} ({code})")
                        break  # siguiente modelo de la cadena
                    raise LLMError(f"Error de la API de Gemini ({code}) con {current}: {exc}") from exc
                except Exception as exc:  # noqa: BLE001 - solo se capturan timeouts de red
                    if not _is_timeout(exc):
                        raise
                    failures.append(f"{current}: sin respuesta en {self.timeout_s} s")
                    break  # siguiente modelo de la cadena
                return self._to_response(resp, current, time.perf_counter() - t0)
        raise LLMError(
            "Ningún modelo de Gemini pudo atender la petición. "
            + " · ".join(failures)
            + ". Suele ser temporal: espera uno o dos minutos y vuelve a intentarlo, "
            "o cambia GEMINI_MODEL / GEMINI_FALLBACK_MODELS en .env."
        )

    def _config(self, system: str, temperature: float, model: str) -> types.GenerateContentConfig:
        thinking = None
        if self.thinking_level and model not in self._no_thinking_models:
            thinking = types.ThinkingConfig(thinking_level=self.thinking_level.upper())
        return types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            response_mime_type="application/json",
            thinking_config=thinking,
        )

    @staticmethod
    def _to_response(resp, model: str, latency: float) -> LLMResponse:
        text = getattr(resp, "text", None)
        if not text:
            reason = None
            try:
                reason = resp.candidates[0].finish_reason
            except (AttributeError, IndexError, TypeError):
                pass
            raise LLMError(f"El modelo {model} no devolvió texto (motivo: {reason}).")
        usage = getattr(resp, "usage_metadata", None)
        return LLMResponse(
            text=text,
            model=model,
            latency_s=round(latency, 2),
            prompt_tokens=getattr(usage, "prompt_token_count", None),
            output_tokens=getattr(usage, "candidates_token_count", None),
        )

    def list_text_models(self) -> list[str]:
        """Devuelve los modelos de la cuenta que admiten generateContent."""
        names = []
        for m in self._client.models.list():
            actions = getattr(m, "supported_actions", None) or []
            if not actions or "generateContent" in actions:
                names.append(m.name.replace("models/", ""))
        return sorted(names)
