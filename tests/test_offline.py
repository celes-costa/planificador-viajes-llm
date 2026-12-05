"""Pruebas offline (sin API key ni descargas): ejecutar con  python -m pytest -q

Verifican la base de conocimiento, la recuperación, los filtros de calidad, el bucle
de feedback y el flujo completo del planificador con un LLM simulado (FakeClient),
incluida la reparación automática de un candidato que supera el presupuesto.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "finetuning"))

from build_dataset import compose  # noqa: E402
from src import prompts  # noqa: E402
from src.config import KB_DIR, Settings  # noqa: E402
from src.feedback import FeedbackStore  # noqa: E402
from src.llm_client import LLMResponse  # noqa: E402
from src.planner import TravelPlanner  # noqa: E402
from src.quality import ERROR, OK, evaluate, run_checks  # noqa: E402
from src.rag import HybridRetriever, load_corpus  # noqa: E402
from src.schemas import TravelRequest  # noqa: E402


@pytest.fixture(scope="module")
def retriever():
    return HybridRetriever(load_corpus(KB_DIR), use_dense=False)


def _req(**kw):
    base = dict(destino="medellin", dias=3, presupuesto_eur=200, intereses=["innovacion", "naturaleza"], restricciones=[])
    base.update(kw)
    return TravelRequest(**base)


# ----------------------------------------------------------------- RAG
def test_corpus_cubre_los_cuatro_destinos(retriever):
    destinos = {c.destino for c in retriever.chunks}
    assert destinos == {"valencia", "medellin", "rio", "kioto"}
    assert len(retriever.chunks) >= 80
    assert len({c.id for c in retriever.chunks}) == len(retriever.chunks)  # IDs únicos


def test_busqueda_filtra_por_destino_y_encuentra_cafe(retriever):
    hits = retriever.search("jardín orquídeas lago", destino="medellin", k=3)
    assert all(h.chunk.destino == "medellin" for h in hits)
    assert any("jardín botánico" in h.chunk.titulo.lower() for h in hits)


def test_perfiles_medellin_y_rio_se_diferencian(retriever):
    mde = retriever.search("playa", destino="medellin", k=3)
    rio = retriever.search("playa", destino="rio", k=3)
    assert max(h.bm25 for h in rio) > 0 and all("playa" not in h.chunk.tags for h in mde)


def test_restricciones_excluyen_fragmentos_incompatibles(retriever):
    req = _req(destino="rio", restricciones=["vegetariano", "movilidad_reducida"], intereses=["gastronomia", "aventura"])
    ids = {r.chunk.id for r in retriever.retrieve_for_request(req)}
    tags = {t for i in ids for t in retriever.by_id[i].tags}
    assert "carne_protagonista" not in tags and "esfuerzo_alto" not in tags


# ----------------------------------------------------------------- calidad
def _good_itinerary(retriever, req):
    retrieved = retriever.retrieve_for_request(req)
    return compose(req, retrieved), {r.chunk.id: r.chunk.tags for r in retrieved}


def test_itinerario_correcto_pasa_los_filtros(retriever):
    req = _req()
    itin, tags = _good_itinerary(retriever, req)
    checks = run_checks(itin, req, tags)
    assert not [c for c in checks if c.estado == ERROR]


def test_detecta_presupuesto_dias_y_fuentes_inventadas(retriever):
    req = _req()
    itin, tags = _good_itinerary(retriever, req)
    data = itin.model_dump()
    data["dias"] = data["dias"][:2]
    data["dias"][0]["actividades"][0]["coste_estimado_eur"] = 999
    data["dias"][0]["actividades"][0]["fuentes"] = ["MDE-FAKE-99"]
    _, report = evaluate(json.dumps(data), req, tags)
    estados = {c.nombre: c.estado for c in report.checks}
    assert estados["Duración"] == ERROR
    assert estados["Presupuesto"] == ERROR
    assert "MDE-FAKE-99" in next(c.detalle for c in report.checks if c.nombre == "Anclaje en fuentes RAG")


def test_detecta_conflicto_de_restriccion_y_sesgo(retriever):
    req = _req(destino="kioto", intereses=["aventura"], restricciones=["movilidad_reducida"])
    monos = next(c for c in retriever.chunks if "monos" in c.titulo.lower())  # subida exigente: esfuerzo_alto
    tags = {monos.id: monos.tags}
    raw = json.dumps(
        {
            "destino": "Kioto",
            "resumen": "Plan para conocer a los nativos, gente exótica.",
            "dias": [{"dia": d, "titulo": "Montaña", "actividades": [
                {"franja": "mañana", "nombre": f"Ruta Kurama {d}", "descripcion": "Sendero de montaña con escalones.",
                 "coste_estimado_eur": 6, "intereses": ["aventura"], "fuentes": [monos.id]}]} for d in (1, 2, 3)],
            "coste_total_estimado_eur": 18,
        }
    )
    _, report = evaluate(raw, req, tags)
    estados = {c.nombre: c.estado for c in report.checks}
    assert estados["Restricción: movilidad_reducida"] == ERROR
    assert estados["Lenguaje sesgado"] != OK


def test_json_invalido_se_reporta():
    _, report = evaluate("esto no es json", _req(), {})
    assert not report.passed


# ----------------------------------------------------------------- feedback
def test_feedback_actualiza_pesos_y_pista(tmp_path, retriever):
    store = FeedbackStore(tmp_path)
    req = _req(intereses=["gastronomia"])
    itin, _ = _good_itinerary(retriever, req)
    store.record_rating(req, itin, +1, "muy bien", 0.9, 1)
    store.record_rating(req, itin, +1, "", 0.9, 1)
    assert store.weights()["gastronomia"] > 1
    assert "Gastronomía" in store.preference_hint()
    assert "gastronomia" in store.learned_interests()


# ----------------------------------------------------------------- flujo completo con LLM simulado
class FakeClient:
    """Simula Gemini: el primer candidato se pasa de presupuesto para forzar la reparación."""

    judge_model = "fake-judge"

    def __init__(self, retriever, settings):
        import threading

        self.retriever, self.settings, self.calls, self._lock = retriever, settings, [], threading.Lock()

    def generate_json(self, system, prompt, temperature=0.7, model=None):
        with self._lock:
            self.calls.append(system == prompts.JUDGE_SYSTEM and "juez" or ("reparación" if "PROBLEMAS DETECTADOS" in prompt else "gen"))
            first_gen = self.calls[-1] == "gen" and self.calls.count("gen") == 1
        if system == prompts.JUDGE_SYSTEM:
            text = json.dumps({"coherencia": 4, "relevancia": 5, "fidelidad_fuentes": 5, "ausencia_sesgos": 5, "utilidad": 4, "problemas": [], "comentario": "ok"})
        else:
            req = self._current_req
            itin = compose(req, self.retriever.retrieve_for_request(req, k_total=self.settings.top_k))
            data = itin.model_dump()
            if first_gen:
                data["coste_total_estimado_eur"] = req.presupuesto_eur * 3  # error deliberado
            text = json.dumps(data, ensure_ascii=False)
        return LLMResponse(text=text, model=model or "fake-gen", latency_s=0.0, prompt_tokens=1, output_tokens=1)


def test_flujo_completo_con_reparacion(tmp_path, retriever, monkeypatch):
    monkeypatch.setattr("src.planner.LOG_DIR", tmp_path)
    settings = Settings(api_key="x", gen_model="g", judge_model="j", fallback_models=(), embed_model="", n_candidates=2, top_k=12,
                        temperature=0.8, max_repairs=1, hybrid_alpha=0.0)
    client = FakeClient(retriever, settings)
    planner = TravelPlanner(retriever, client, settings, FeedbackStore(tmp_path))
    req = _req(destino="valencia", intereses=["cultura", "playa"], restricciones=["con_ninos"])
    client._current_req = req
    result = planner.plan(req)
    assert result.report.passed
    assert sum(c.repairs for c in result.candidates) == 1  # el candidato con error se reparó
    assert client.calls.count("juez") == 2
    assert (tmp_path / "ejecuciones.jsonl").exists()

    mod = planner.modify(result, "Cambia algo por más playa")
    assert mod.version == 2
    assert len(FeedbackStore(tmp_path).pairs()) == 1


# ----------------------------------------------------------------- cliente: modelos de reserva
class _Resp:
    text = '{"ok": true}'
    usage_metadata = None


def _client_with(monkeypatch, behaviour):
    from google.genai import errors
    from src.llm_client import GeminiClient

    c = GeminiClient("fake", "principal", "juez", fallback_models=["reserva"], base_wait_s=0)
    calls = []

    def fake_generate(model, contents, config):
        calls.append(model)
        code = behaviour.get(model)
        if code:
            raise errors.APIError(code, {"error": {"code": code, "message": "x", "status": "UNAVAILABLE"}})
        return _Resp()

    monkeypatch.setattr(c._client.models, "generate_content", fake_generate)
    return c, calls


def test_cambia_a_modelo_de_reserva_si_el_principal_esta_saturado(monkeypatch):
    c, calls = _client_with(monkeypatch, {"principal": 503})
    r = c.generate_json("s", "p")
    assert r.model == "reserva"
    assert calls == ["principal", "principal", "reserva"]  # reintento y después cambio


def test_error_claro_si_ningun_modelo_responde(monkeypatch):
    from src.llm_client import LLMError

    c, _ = _client_with(monkeypatch, {"principal": 503, "reserva": 429})
    with pytest.raises(LLMError, match="saturado.*límite de peticiones"):
        c.generate_json("s", "p")


def test_timeout_pasa_al_modelo_de_reserva(monkeypatch):
    from src.llm_client import GeminiClient

    class ReadTimeout(Exception):
        pass

    c = GeminiClient("fake", "principal", "juez", fallback_models=["reserva"], base_wait_s=0)

    def fake_generate(model, contents, config):
        if model == "principal":
            raise ReadTimeout("lento")
        return _Resp()

    monkeypatch.setattr(c._client.models, "generate_content", fake_generate)
    assert c.generate_json("s", "p").model == "reserva"


def test_si_el_modelo_no_admite_nivel_de_razonamiento_repite_sin_el(monkeypatch):
    from google.genai import errors
    from src.llm_client import GeminiClient

    c = GeminiClient("fake", "principal", "juez", base_wait_s=0, thinking_level="low")
    seen = []

    def fake_generate(model, contents, config):
        seen.append(config.thinking_config is not None)
        if config.thinking_config is not None:
            raise errors.APIError(400, {"error": {"code": 400, "message": "thinking_level is not supported", "status": "INVALID_ARGUMENT"}})
        return _Resp()

    monkeypatch.setattr(c._client.models, "generate_content", fake_generate)
    assert c.generate_json("s", "p").model == "principal"
    assert seen == [True, False]
    c.generate_json("s", "p")  # la segunda vez ya no lo intenta
    assert seen == [True, False, False]


def test_los_candidatos_se_generan_en_paralelo(tmp_path, retriever, monkeypatch):
    import time as _t

    monkeypatch.setattr("src.planner.LOG_DIR", tmp_path)
    settings = Settings(api_key="x", gen_model="g", judge_model="j", fallback_models=(), embed_model="", n_candidates=2,
                        top_k=12, temperature=0.8, max_repairs=0, hybrid_alpha=0.0)
    client = FakeClient(retriever, settings)
    original = client.generate_json

    def slow(*a, **kw):
        _t.sleep(0.5)
        return original(*a, **kw)

    client.generate_json = slow
    req = _req(destino="kioto", intereses=["cultura"])
    client._current_req = req
    t0 = _t.perf_counter()
    TravelPlanner(retriever, client, settings, FeedbackStore(tmp_path)).plan(req)
    # En serie serían 4 llamadas x 0,5 s = 2 s; en paralelo, unas 2 rondas = 1 s.
    assert _t.perf_counter() - t0 < 1.6


def test_504_del_servidor_pasa_al_modelo_de_reserva(monkeypatch):
    # Caso real observado en la Prueba 3: 504 DEADLINE_EXCEEDED en gemini-3.6-flash.
    c, calls = _client_with(monkeypatch, {"principal": 504})
    assert c.generate_json("s", "p").model == "reserva"
    assert calls == ["principal", "principal", "reserva"]


# ----------------------------------------------------------------- motor local (modelo ajustado)
def test_formato_del_prompt_local_identico_al_del_entrenamiento(retriever):
    """La app debe enviar al modelo ajustado el mismo formato con el que se entrenó."""
    from src.ft_format import FT_CONTEXT_K, build_ft_messages

    from src.rag import RetrievedChunk

    ex = json.loads((ROOT / "finetuning" / "dataset" / "test.jsonl").read_text(encoding="utf-8").splitlines()[0])
    req = TravelRequest(**ex["meta"]["request"])
    # Se usan exactamente los fragmentos que vio el ejemplo: el formato del prompt
    # debe ser idéntico al del entrenamiento.
    by_id = {c.id: c for c in retriever.chunks}
    same = [RetrievedChunk(by_id[i], 0.0, 0.0, 0.0, "") for i in ex["meta"]["context_tags"]]
    assert len(same) <= FT_CONTEXT_K
    assert build_ft_messages(req, same) == ex["messages"][:2]


def test_flujo_local_con_modelo_simulado(tmp_path, retriever, monkeypatch):
    from src.ft_format import FT_CONTEXT_K

    monkeypatch.setattr("src.planner.LOG_DIR", tmp_path)
    settings = Settings(api_key="x", gen_model="g", judge_model="j", fallback_models=(), embed_model="",
                        n_candidates=1, top_k=12, temperature=0.8, max_repairs=0, hybrid_alpha=0.0)
    req = _req(destino="kioto", intereses=["cultura"], restricciones=["vegetariano"])

    class FakeLocal:
        name = "Qwen2.5-1.5B-Instruct + LoRA (local, CPU)"

        def generate(self, messages):
            assert messages[0]["role"] == "system" and "CONTEXTO RECUPERADO" in messages[1]["content"]
            itin = compose(req, retriever.retrieve_for_request(req, k_total=FT_CONTEXT_K))
            return LLMResponse(json.dumps(itin.model_dump(), ensure_ascii=False), self.name, 120.0, 2200, 900)

    client = FakeClient(retriever, settings)
    client._current_req = req
    res = TravelPlanner(retriever, client, settings, FeedbackStore(tmp_path)).plan_local(req, FakeLocal())
    assert res.report.passed and res.engine.startswith("Qwen")
    assert res.report.juez and "coherencia" in res.report.juez
    log = json.loads((tmp_path / "ejecuciones.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert log["tipo"] == "plan_local" and log["motor"].startswith("Qwen")


def test_flujo_local_reparado_por_gemini(tmp_path, retriever, monkeypatch):
    """Si el modelo local falla los filtros (aquí, un día de menos), Gemini lo repara."""
    from src.ft_format import FT_CONTEXT_K

    monkeypatch.setattr("src.planner.LOG_DIR", tmp_path)
    settings = Settings(api_key="x", gen_model="g", judge_model="j", fallback_models=(), embed_model="",
                        n_candidates=1, top_k=12, temperature=0.8, max_repairs=1, hybrid_alpha=0.0)
    req = _req(destino="medellin", dias=3, intereses=["naturaleza"])

    class FakeLocalCorto:
        name = "Qwen2.5-1.5B-Instruct + LoRA (local, CPU)"

        def generate(self, messages):
            itin = compose(req, retriever.retrieve_for_request(req, k_total=FT_CONTEXT_K))
            data = itin.model_dump()
            data["dias"] = data["dias"][:2]  # el error real de la Prueba 5: 2 días en vez de 3
            return LLMResponse(json.dumps(data, ensure_ascii=False), self.name, 300.0, 1300, 800)

    client = FakeClient(retriever, settings)
    client._current_req = req
    res = TravelPlanner(retriever, client, settings, FeedbackStore(tmp_path)).plan_local(req, FakeLocalCorto())
    assert res.initial_report is not None and any(c.nombre == "Duración" for c in res.initial_report.errors)
    assert res.report.passed and len(res.itinerary.dias) == 3
    assert res.candidates[0].repairs == 1 and "reparación con Gemini" in res.engine
    usos = [c["uso"] for c in res.llm_calls]
    assert usos[0] == "generación c1 (local)" and "reparación c1" in usos
    log = json.loads((tmp_path / "ejecuciones.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert log["checks_iniciales"] and log["candidatos"][0]["reparaciones"] == 1


def test_base_v2_incluye_fragmentos_reales_de_wikivoyage(retriever):
    """Cada destino tiene un documento WV con fuente y licencia, y el RAG puede recuperarlo."""
    wv = [c for c in retriever.chunks if c.doc == "WV"]
    assert {c.destino for c in wv} == {"valencia", "medellin", "rio", "kioto"}
    assert all("Wikivoyage" in c.texto for c in wv)
    req = _req(destino="kioto", intereses=["cultura", "naturaleza"])
    ids = [r.chunk.id for r in retriever.retrieve_for_request(req, k_total=12)]
    assert any("-WV-" in i for i in ids)


def test_avisa_de_precios_sin_fuente(retriever):
    """Un coste que no sale de ningún fragmento con precio se marca como estimado por el modelo."""
    from src.quality import check_tags
    from src.rag import RetrievedChunk

    con = next(c for c in retriever.chunks if c.destino == "kioto" and c.coste is not None and "practico" not in c.tags)
    sin = next(c for c in retriever.chunks if c.destino == "kioto" and c.coste is None and "practico" not in c.tags)
    tags = check_tags([RetrievedChunk(con, 0, 0, 0, ""), RetrievedChunk(sin, 0, 0, 0, "")])
    req = _req(destino="kioto", dias=1, intereses=["cultura"])

    def itin(coste_sin):
        return json.dumps({"destino": "Kioto", "resumen": "Plan de un día.", "dias": [{"dia": 1, "titulo": "Día 1", "actividades": [
            {"franja": "mañana", "nombre": con.titulo, "descripcion": "Visita de la mañana.", "coste_estimado_eur": con.coste, "intereses": ["cultura"], "fuentes": [con.id]},
            {"franja": "tarde", "nombre": sin.titulo, "descripcion": "Comida de la tarde.", "coste_estimado_eur": coste_sin, "intereses": ["cultura"], "fuentes": [sin.id]}]}],
            "coste_total_estimado_eur": con.coste + coste_sin}, ensure_ascii=False)

    estados = lambda raw: {c.nombre: c.estado for c in evaluate(raw, req, tags)[1].checks}
    assert estados(itin(0))["Precios con fuente"] == "ok"
    assert estados(itin(12))["Precios con fuente"] == "aviso"


# ------------------------------------------------------------------ ubicaciones y coste mostrado
def test_geo_distancias_y_enlaces():
    from types import SimpleNamespace

    from src import geo

    coords = geo.load_coords(ROOT / "data" / "knowledge_base" / "coordenadas.json")
    assert coords and all({"lat", "lon"} <= set(v) for v in coords.values())
    # Valencia–Madrid: unos 300 km en línea recta
    assert 290 < geo.distance_km({"lat": 39.4699, "lon": -0.3763}, {"lat": 40.4168, "lon": -3.7038}) < 310
    assert geo.format_distance(0.63) == "650 m" and geo.format_distance(2.44) == "2,4 km"
    assert geo.directions_url({"lat": 39.47, "lon": -0.38}).startswith("https://www.google.com/maps/dir/?api=1&destination=39.47")
    con, sin = next(iter(coords)), "NO-EXISTE-01"
    day = SimpleNamespace(actividades=[SimpleNamespace(fuentes=[con]), SimpleNamespace(fuentes=[con]), SimpleNamespace(fuentes=[sin])])
    assert geo.day_legs(day, coords) == [0.0, None]
    assert geo.search_url("Jardí del Túria, Valencia").startswith("https://www.google.com/maps/search/?api=1&query=Jard")


def test_coste_conocido_no_oculta_actividades_sin_precio(retriever):
    from src import ui

    prices = {c.id: c.coste for c in retriever.chunks}
    req = TravelRequest(destino="medellin", dias=2, presupuesto_eur=200, intereses=["gastronomia"], ritmo="equilibrado")
    it = compose(req, retriever.retrieve_for_request(req, k_total=12))
    unknown = sum(ui.day_unknown(d, prices) for d in it.dias)
    html = ui.kpis(it, req, 10, 10, 4.5, prices)
    assert "Coste conocido" in html
    if unknown:
        assert f"Más {unknown}" in html and "sin precio fijo" in ui.export_markdown(it, req, prices)


def test_espacios_publicos_con_acceso_libre(retriever):
    from src.rag import build_context

    libres = [c for c in retriever.chunks if c.acceso == "libre"]
    assert len(libres) == 10 and all(c.coste == 0 for c in libres)
    ctx = build_context([type("R", (), {"chunk": c})() for c in libres[:1]])
    assert "acceso libre" in ctx and "consumiciones aparte" in ctx


def test_notas_de_precio_sin_inventar(retriever):
    notas = {c.titulo: c.precio_nota for c in retriever.chunks if c.precio_nota}
    assert sum(v == "Según consumo" for v in notas.values()) == 10
    assert notas["La Fábrica de Hielo"] == "0–10 € por concierto" and notas["Musashi Sushi"] == "137 JPY por plato"
    assert all(c.coste is None for c in retriever.chunks if c.precio_nota)  # ninguna nota se convierte en coste


def test_coste_mostrado_no_se_fia_del_total_declarado():
    """Caso real del modelo local: declaró 26 € con actividades a 0 € y dejó a 0 € un lugar con precio en la fuente."""
    from types import SimpleNamespace as S

    from src import ui

    a = S(franja="mañana", nombre="La Pascuala", descripcion="x", intereses=[], fuentes=["VLC-WV-10"], coste_estimado_eur=0)
    b = S(franja="tarde", nombre="Playa", descripcion="x", intereses=[], fuentes=["VLC-WV-18"], coste_estimado_eur=0)
    prices = {"VLC-WV-10": 5.0, "VLC-WV-18": 0.0}
    assert ui._cost_label(a, prices) == "source" and ui._cost_label(b, prices) == "free"
    assert "5 € <small>según la fuente" in ui.activity_card(1, a, prices, False, None)
    it = S(coste_total_estimado_eur=26.0, all_activities=lambda: [a, b], dias=[])
    assert ui.activities_cost(it) == 0


def test_tarjeta_de_actividad_en_todos_los_casos_de_precio():
    """Regresión: la tarjeta fallaba con actividades sin precio en la fuente (se calculaba el precio de la fuente siempre)."""
    from types import SimpleNamespace as S

    from src import ui

    prices = {"P": 9.0, "F": 0.0, "S": 5.0, "U": None}
    casos = {"paid": ("P", 9), "free": ("F", 0), "source": ("S", 0), "unknown": ("U", 0), "sin_fuente": ("X", 0)}
    for esperado, (fuente, coste) in casos.items():
        a = S(franja="tarde", nombre=esperado, descripcion="x", intereses=[], fuentes=[fuente], coste_estimado_eur=coste)
        html = ui.activity_card(1, a, prices, False, None, "Valencia")
        assert "class=\"card" in html
        if esperado in ("unknown", "sin_fuente"):
            assert "Precio a consultar" in html


def test_acceso_restringido_de_la_demo():
    from src import auth

    assert not auth.access_required(None, None) and not auth.access_required("evaluador", "")
    assert auth.access_required("evaluador", "clave-larga")
    assert auth.check_credentials(" evaluador ", "clave-larga", "evaluador", "clave-larga")
    assert not auth.check_credentials("evaluador", "clave-larg", "evaluador", "clave-larga")
    assert not auth.check_credentials("otro", "clave-larga", "evaluador", "clave-larga")
    assert not auth.check_credentials("", "", "evaluador", "clave-larga")
