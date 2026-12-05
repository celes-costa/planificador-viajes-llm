"""Interfaz Streamlit del planificador de viajes personalizado (Itinera).

Ejecutar con:  streamlit run app.py

La navegación separa la experiencia del viajero («Planificar viaje») del «Modo análisis»,
donde se ve cómo funciona por dentro: control de calidad, RAG, aprendizaje y fine-tuning.
"""
from __future__ import annotations

import json
import re
import time

import pandas as pd
import streamlit as st

from src import auth, geo, ui
from src.config import CACHE_DIR, FEEDBACK_DIR, KB_DIR, ROOT_DIR, get_settings
from src.feedback import FeedbackStore
from src.llm_client import GeminiClient, LLMError
from src.local_model import LocalLoRAModel, local_status
from src.planner import PlanningError, PlanResult, TravelPlanner
from src.quality import AVISO, ERROR, OK, extract_json
from src.rag import HybridRetriever, load_corpus
from src.schemas import DESTINOS, INTERESES, RESTRICCIONES, RITMOS, TravelRequest

st.set_page_config(page_title=f"{ui.BRAND} · Planificador de viajes con IA", page_icon=":material/explore:", layout="wide")
st.markdown(ui.CSS, unsafe_allow_html=True)

FT_DIR = ROOT_DIR / "finetuning"
FT_RESULTS = FT_DIR / "resultados"


def pretty(raw: str) -> str:
    """Muestra el JSON indentado si se puede leer; si no, el texto tal cual lo generó el modelo."""
    try:
        return json.dumps(json.loads(extract_json(raw)), ensure_ascii=False, indent=2)
    except (json.JSONDecodeError, TypeError):
        return raw


# ------------------------------------------------------------------ recursos
@st.cache_data
def load_coords() -> dict:
    """Coordenadas de los lugares (Wikivoyage y, si faltan, OpenStreetMap). Ver scripts/extraer_coordenadas_wikivoyage.py."""
    return geo.load_coords(KB_DIR / "coordenadas.json")


SLOT_RGB = {"mañana": [234, 88, 12], "tarde": [37, 99, 235], "noche": [109, 40, 217]}  # mismos colores que ui.SLOT_HEX


def activity_location(a) -> dict | None:
    return geo.location_for(a, load_coords())


def day_map(day, focus: int | None, key: str) -> int | None:
    """Mapa del día con los lugares numerados como en la lista. Solo usa coordenadas de las fuentes.

    `focus` es el número de la actividad elegida: se dibuja más grande, con halo, y el mapa se centra en ella.
    Devuelve el número de la actividad pulsada en el mapa (o None)."""
    points, sources, missing = [], set(), 0
    for n, a in enumerate(day.actividades, 1):
        loc = activity_location(a)
        if loc is None:
            missing += 1
            continue
        sources.add(loc["fuente"])
        points.append({"lat": loc["lat"], "lon": loc["lon"], "n": str(n), "nombre": a.nombre, "franja": a.franja,
                       "color": SLOT_RGB.get(a.franja, [15, 118, 110])})
    if not points:
        st.markdown(ui.map_note(len(day.actividades), missing, sources), unsafe_allow_html=True)
        return None
    import math
    import pydeck as pdk
    lats, lons = [p["lat"] for p in points], [p["lon"] for p in points]
    # Encuadre: centro de la caja que contiene todos los puntos y zoom que la hace caber en el mapa (~520 × 440 px, con margen)
    lat0, lon0 = (max(lats) + min(lats)) / 2, (max(lons) + min(lons)) / 2
    dlon = max(max(lons) - min(lons), 0.004)
    dlat = max(max(lats) - min(lats), 0.004) / math.cos(math.radians(lat0))
    zoom = min(math.log2(520 * 0.7 * 360 / (dlon * 512)), math.log2(440 * 0.7 * 360 / (dlat * 512)))
    zoom = max(9.0, min(15.0, zoom))
    sel = [p for p in points if p["n"] == str(focus)]  # la vista sigue encuadrando todo el día para no perder el contexto
    def dots(data, layer_id, px, alpha=255, outline=True, pickable=False):
        return pdk.Layer("ScatterplotLayer", data, id=layer_id, get_position="[lon, lat]", get_radius=1,
                         radius_min_pixels=px, radius_max_pixels=px, get_fill_color=f"[color[0], color[1], color[2], {alpha}]",
                         stroked=outline, get_line_color=[255, 255, 255], line_width_min_pixels=2, pickable=pickable)

    # Recorrido del día en orden (línea fina por debajo de los puntos); orienta, no es la ruta real
    path = [{"path": [[p["lon"], p["lat"]] for p in points]}] if len(points) > 1 else []
    layers = [pdk.Layer("PathLayer", path, id="recorrido", get_path="path", get_color=[71, 84, 103, 140],
                        width_min_pixels=3, width_max_pixels=3, joint_rounded=True, cap_rounded=True)] if path else []
    layers.append(dots(points, "lugares", 12, pickable=True))
    if sel:  # actividad elegida: halo y punto más grande por encima del resto
        layers += [dots(sel, "halo", 28, alpha=60, outline=False), dots(sel, "elegido", 17)]
    layers.append(pdk.Layer("TextLayer", points, id="numeros", get_position="[lon, lat]", get_text="n", get_color=[255, 255, 255],
                            get_size=13, get_text_anchor="'middle'", get_alignment_baseline="'center'", font_weight=700))
    deck = pdk.Deck(layers=layers, initial_view_state=pdk.ViewState(latitude=lat0, longitude=lon0, zoom=zoom),
                    tooltip={"text": "{n}. {nombre} ({franja})"}, map_style=None)
    event = st.pydeck_chart(deck, height=440, on_select="rerun", selection_mode="single-object", key=key)
    st.markdown(ui.map_legend(), unsafe_allow_html=True)
    st.markdown(ui.map_note(len(day.actividades), missing, sources), unsafe_allow_html=True)
    try:
        objs = event.selection["objects"].get("lugares") or []
        return int(objs[0]["n"]) if objs else None
    except (AttributeError, KeyError, TypeError, ValueError, IndexError):
        return None


@st.cache_resource(show_spinner="Cargando la base de conocimiento…")
def get_retriever(embed_model: str, alpha: float) -> HybridRetriever:
    return HybridRetriever(load_corpus(KB_DIR), embed_model=embed_model, cache_dir=CACHE_DIR, alpha=alpha)


@st.cache_resource(show_spinner="Cargando Qwen2.5-1.5B + LoRA en CPU (la primera vez descarga unos 3 GB)…")
def get_local_model() -> LocalLoRAModel:
    return LocalLoRAModel()


ENGINE_GEMINI = "Gemini (API)"
ENGINE_LOCAL = "Modelo ajustado: Qwen2.5-1.5B + LoRA (local, CPU)"


def get_planner() -> TravelPlanner:
    s = get_settings()
    client = GeminiClient(s.api_key, s.gen_model, s.judge_model, fallback_models=s.fallback_models, timeout_s=s.timeout_s, thinking_level=s.thinking_level)
    return TravelPlanner(get_retriever(s.embed_model, s.hybrid_alpha), client, s, FeedbackStore(FEEDBACK_DIR))


settings = get_settings()


def require_login() -> None:
    """Pantalla de acceso de la demo pública. Sin APP_USER/APP_PASSWORD (uso local) no se muestra."""
    if not auth.access_required(settings.app_user, settings.app_password) or st.session_state.get("auth_ok"):
        return
    _, mid, _ = st.columns([1, 1.15, 1])
    with mid:
        st.markdown(ui.login_header(), unsafe_allow_html=True)
        with st.form("login", border=True):
            user_in = st.text_input("Usuario", autocomplete="username")
            pass_in = st.text_input("Contraseña", type="password", autocomplete="current-password")
            sent = st.form_submit_button("Entrar", type="primary", icon=":material/login:", width="stretch")
        if sent:
            if auth.check_credentials(user_in, pass_in, settings.app_user, settings.app_password):
                st.session_state["auth_ok"] = True
                st.rerun()
            time.sleep(1.5)  # frena los intentos repetidos
            st.error("Usuario o contraseña incorrectos.")
        st.caption("Acceso restringido a la evaluación del caso práctico. Las credenciales figuran en la memoria entregada.")
    st.stop()


require_login()
store = FeedbackStore(FEEDBACK_DIR)
retriever = get_retriever(settings.embed_model, settings.hybrid_alpha)
ui.FREE_ACCESS.update(c.id for c in retriever.chunks if c.acceso == "libre")
ui.PRICE_NOTE.update({c.id: c.precio_nota for c in retriever.chunks if c.precio_nota})
local_ok, local_msg = local_status()
st.session_state.setdefault("versions", [])  # lista de PlanResult
st.session_state.setdefault("shown", None)   # índice de la versión que se está viendo (None = la última)


def short_engine(engine: str) -> str:
    return "Gemini" if engine == ENGINE_GEMINI else re.sub(r" \(.*", "", engine.replace("Modelo ajustado: ", ""))


FRIENDLY = [
    ("Recuperando", "Buscando lugares y precios en las guías de viaje…"),
    ("Buscando información", "Buscando alternativas en las guías de viaje…"),
    ("modelo ajustado en CPU", "Generando con el modelo ajustado en tu ordenador (tarda varios minutos)…"),
    ("Generando", "Diseñando varias propuestas de itinerario…"),
    ("corrigiendo", "Corrigiendo los detalles que han señalado los controles…"),
    ("Gemini intenta repararlo", "Corrigiendo los detalles que han señalado los controles…"),
    ("Evaluando", "Revisando la calidad de las propuestas…"),
    ("Aplicando", "Aplicando tus cambios…"),
]


def run_with_status(label: str, fn):
    """Ejecuta una generación con un indicador de progreso en lenguaje de usuario.

    La etiqueta muestra la fase en curso; el detalle técnico queda plegado dentro."""
    try:
        with st.status(label, expanded=False) as status:
            def progress(msg: str) -> None:
                status.write(msg)
                for key, text in FRIENDLY:
                    if key in msg:
                        status.update(label=text)
                        break
            result = fn(progress)
            status.update(label=f"¡Listo! Itinerario preparado en {result.seconds:.0f} s", state="complete", expanded=False)
        return result
    except (LLMError, PlanningError) as exc:
        msg = str(exc)
        if "429" in msg or "límite de peticiones" in msg:
            st.warning("**El servicio de IA ha alcanzado su límite de uso gratuito por ahora.** "
                       + ("Esta demo pública usa la capa gratuita de Gemini, que admite pocas peticiones al día. "
                          if settings.demo_publica else "")
                       + "Vuelve a intentarlo en unos minutos; si persiste, al día siguiente. "
                       "Las capturas de la memoria muestran ejecuciones reales completas.",
                       icon=":material/hourglass_top:")
            with st.expander("Detalle técnico"):
                st.code(msg, language=None)
        else:
            st.error(f"No hemos podido completar el itinerario. {msg}")
        return None


# ------------------------------------------------------------------ página del viajero
def destination_picker() -> str:
    st.session_state.setdefault("pref_dest", "valencia")
    cols = st.columns(4)
    for col, (key, (code, name, country, desc)) in zip(cols, ui.DEST_INFO.items()):
        selected = st.session_state["pref_dest"] == key
        with col.container(border=True, key=f"card_dest_{key}" + ("_sel" if selected else "")):
            st.markdown(ui.dest_card(key, selected), unsafe_allow_html=True)
            if st.button("Seleccionado" if selected else "Elegir", key=f"dest_{key}", width="stretch",
                         type="primary" if selected else "secondary",
                         icon=":material/check_circle:" if selected else ":material/radio_button_unchecked:"):
                st.session_state["pref_dest"] = key
                st.rerun()
    return st.session_state["pref_dest"]


def planner_form() -> None:
    st.markdown(ui.landing(), unsafe_allow_html=True)
    with st.container(key="steps"):
        with st.container(border=True, key="card_step1"):
            st.markdown(ui.step(1, "¿A dónde vas?", "elige un destino"), unsafe_allow_html=True)
            destino = destination_picker()
        with st.container(border=True, key="card_step2"):
            st.markdown(ui.step(2, "Duración y presupuesto", "gasto en destino por persona, sin vuelos ni alojamiento"), unsafe_allow_html=True)
            c1, c2, c3 = st.columns([1.3, 1, 1.2], gap="large")
            dias = c1.slider("Días", 1, 7, 3, key="pref_dias")
            presupuesto = c2.number_input("Presupuesto (€)", 20, 3000, 250, step=10, key="pref_budget",
                                          help="Comidas, entradas, actividades y transporte local.")
            ritmo = c3.segmented_control("Ritmo", RITMOS, default="equilibrado", format_func=str.capitalize, key="pref_ritmo")
        with st.container(border=True, key="card_step3"):
            st.markdown(ui.step(3, "¿Qué te apetece?", "elige uno o varios"), unsafe_allow_html=True)
            intereses = st.pills("Intereses", list(INTERESES), selection_mode="multi", default=["cultura", "gastronomia"], key="pref_int",
                                 label_visibility="collapsed", format_func=lambda i: f":material/{ui.INTEREST_MI[i]}: {INTERESES[i]}")
        with st.container(border=True, key="card_step4"):
            st.markdown(ui.step(4, "¿Algo que debamos tener en cuenta?", "opcional"), unsafe_allow_html=True)
            restricciones = st.pills("Restricciones", list(RESTRICCIONES), selection_mode="multi", label_visibility="collapsed",
                                     key="pref_restr", format_func=lambda r: f":material/{ui.RESTRICTION_MI[r]}: {RESTRICCIONES[r].split(' (')[0]}")
            notas = st.text_input("Otros detalles", key="pref_notas",
                                  placeholder="Ej.: llegamos el primer día por la tarde; queremos un día de descanso…")
        with st.container(border=True, key="card_step5"):
            name = ui.DEST_INFO[destino][1]
            st.markdown(ui.step(5, "Revisa y crea tu itinerario"), unsafe_allow_html=True)
            st.markdown(ui.recap(name, dias, presupuesto, ritmo, list(intereses), list(restricciones)), unsafe_allow_html=True)
            with st.expander("Opciones avanzadas", icon=":material/tune:"):
                if local_ok:
                    engine = st.radio(
                        "Motor de generación", [ENGINE_GEMINI, ENGINE_LOCAL], horizontal=True, key="pref_engine",
                        help="El modelo ajustado se ejecuta en tu CPU con el mismo RAG y los mismos controles de calidad. "
                        "Genera un único candidato y tarda varios minutos. Si no supera los controles, Gemini intenta repararlo.",
                    )
                else:
                    engine = ENGINE_GEMINI
                    st.caption(f"Motor: Gemini (API). {local_msg}")
            go = st.button(f"Crear mi itinerario para {name}", type="primary", icon=":material/auto_awesome:", width="stretch")
            st.caption("Suele tardar entre 20 segundos y un par de minutos, según la demanda del servicio de IA.")

    if go:
        if not settings.api_key_ok:
            st.error("La aplicación no tiene configurada la clave de la API de Gemini (GEMINI_API_KEY). Revisa el README.")
        elif not intereses:
            st.warning("Elige al menos un interés para poder proponerte actividades.")
        else:
            req = TravelRequest(destino=destino, dias=dias, presupuesto_eur=float(presupuesto), intereses=list(intereses),
                                restricciones=list(restricciones), ritmo=ritmo or "equilibrado", notas=notas)
            if engine == ENGINE_LOCAL:
                result = run_with_status("Preparando tu itinerario con el modelo ajustado…",
                                         lambda p: get_planner().plan_local(req, get_local_model(), progress=p))
            else:
                result = run_with_status("Preparando tu itinerario…", lambda p: get_planner().plan(req, progress=p))
            if result is not None:
                st.session_state["versions"] = [result]
                st.session_state["shown"] = None
                st.rerun()
    st.markdown(ui.footer(), unsafe_allow_html=True)


# Ajustes rápidos: cada uno añade una instrucción al texto de la modificación (se aplica con Gemini como el texto libre)
QUICK_CHANGES = {
    "Más económico": "reduce el coste total dando prioridad a actividades gratuitas o más baratas",
    "Ritmo más tranquilo": "baja el ritmo: menos actividades por día y más tiempo libre",
    "Más gastronomía": "añade más propuestas gastronómicas",
    "Más naturaleza": "añade más actividades de naturaleza y aire libre",
    "Más cultura": "añade más propuestas culturales",
    "Noches más tranquilas": "cambia los planes de noche por opciones más tranquilas",
}
QUICK_ICON = {"Más económico": "savings", "Ritmo más tranquilo": "self_improvement", "Más gastronomía": "restaurant",
              "Más naturaleza": "park", "Más cultura": "museum", "Noches más tranquilas": "bedtime"}
REASONS_UP = ["Buen equilibrio", "Lugares interesantes", "Ajustado al presupuesto", "Ritmo adecuado"]
REASONS_DOWN = ["Demasiado caro", "Demasiado intenso", "Poco variado", "No va con mis intereses"]


def day_label(day, prices: dict) -> str:
    cost = sum(a.coste_estimado_eur for a in day.actividades)
    n, unknown = len(day.actividades), ui.day_unknown(day, prices)
    return (f"**Día {day.dia}** {n} {'actividad' if n == 1 else 'actividades'} · {cost:.0f} €"
            + (f" + {unknown} sin precio fijo" if unknown else ""))


def day_section(it, prices: dict, vkey: str) -> None:
    """Selector de días en tarjetas + lista de actividades enlazada con el mapa."""
    days = {d.dia: d for d in it.dias}
    with st.container(key="daysel"):
        pick = st.radio("Día", list(days), key=f"daysel_{vkey}", horizontal=True, label_visibility="collapsed",
                        format_func=lambda n: day_label(days[n], prices)) if len(days) > 1 else next(iter(days))
    day = days[pick]
    fkey = f"focus_{vkey}_{day.dia}"
    focus = st.session_state.get(fkey)
    left, right = st.columns([1.12, 1], gap="large")
    with left:
        coords = load_coords()
        st.markdown(ui.day_head(day, prices, coords), unsafe_allow_html=True)
        legs = geo.day_legs(day, coords)
        for n, a in enumerate(day.actividades, 1):
            loc = activity_location(a)
            with st.container(key=f"act_{vkey}_{day.dia}_{n}" if loc else f"noloc_{vkey}_{day.dia}_{n}"):
                st.markdown(ui.activity_card(n, a, prices, n == focus, loc, it.destino), unsafe_allow_html=True)
                if loc and st.button(f"Ver «{a.nombre}» en el mapa", key=f"btn_{vkey}_{day.dia}_{n}", type="tertiary"):
                    st.session_state[fkey] = None if focus == n else n
                    st.rerun()
            if n < len(day.actividades) and legs[n - 1] is not None:
                st.markdown(ui.leg(legs[n - 1]), unsafe_allow_html=True)
    with right, st.container(key="daymap"):
        clicked = day_map(day, focus, key=f"map_{vkey}_{day.dia}_{focus}")
        if clicked is not None and clicked != focus:
            st.session_state[fkey] = clicked
            st.rerun()


def trip_view() -> None:
    versions: list[PlanResult] = st.session_state["versions"]
    shown = st.session_state["shown"]
    res = versions[shown if shown is not None else -1]
    it, req = res.itinerary, res.request
    prices = {c.id: c.coste for c in retriever.chunks}

    head, actions = st.columns([3, 1.25], vertical_alignment="bottom")
    head.markdown(ui.trip_header(req, res.version, short_engine(res.engine)), unsafe_allow_html=True)
    with actions:
        with st.popover("Descargar", icon=":material/download:", width="stretch"):
            slug = f"itinerario_{req.destino}_v{res.version}"
            st.download_button("Documento imprimible (HTML)", ui.export_html(it, req, prices, load_coords()), f"{slug}.html", "text/html",
                               icon=":material/print:", width="stretch")
            st.download_button("Texto (Markdown)", ui.export_markdown(it, req, prices, load_coords()), f"{slug}.md", "text/markdown",
                               icon=":material/description:", width="stretch")
            st.download_button("Datos (JSON)", it.to_json(), f"{slug}.json", "application/json",
                               icon=":material/data_object:", width="stretch")
            st.caption("El HTML se puede guardar como PDF desde el navegador (Imprimir → Guardar como PDF).")
        with st.popover("Nuevo viaje", icon=":material/add:", width="stretch"):
            st.markdown("¿Empezar un viaje nuevo? Este itinerario se cerrará; tus preferencias se mantienen en el formulario.")
            if st.button("Sí, empezar de nuevo", type="primary", width="stretch"):
                st.session_state["versions"], st.session_state["shown"] = [], None
                st.rerun()

    if len(versions) > 1:
        labels = {i: f"v{v.version}" + (" · actual" if i == len(versions) - 1 else "") for i, v in enumerate(versions)}
        pick = st.segmented_control("Versión", list(labels), format_func=labels.get, default=len(versions) - 1,
                                    key=f"ver_{len(versions)}")
        if pick is not None and pick != (shown if shown is not None else len(versions) - 1):
            st.session_state["shown"] = None if pick == len(versions) - 1 else pick
            st.rerun()

    states = [c.estado for c in res.report.checks]
    st.markdown(ui.kpis(it, req, states.count(OK), len(states), res.report.judge_score, prices), unsafe_allow_html=True)

    if res.initial_report is not None:
        fixed = not res.report.errors
        st.info(
            "El modelo ajustado generó un itinerario con errores ("
            + "; ".join(f"{c.nombre}: {c.detalle}" for c in res.initial_report.errors) + "). "
            + ("Gemini lo ha reparado y la versión que ves supera los controles." if fixed else "Gemini ha intentado repararlo, pero no lo ha conseguido.")
            + " La comparación está en Modo análisis → Calidad y trazabilidad.",
            icon=":material/build:",
        )
    if res.report.errors:
        st.error("Este itinerario **no ha superado el control de calidad**: "
                 + "; ".join(f"{c.nombre}: {c.detalle}" for c in res.report.errors)
                 + (" Revisa el plan o genera de nuevo con Gemini." if res.engine != ENGINE_GEMINI else ""))

    st.markdown(ui.summary(it), unsafe_allow_html=True)
    vkey = f"{id(versions[0])}_{res.version}"
    st.markdown(ui.section("Tu plan día a día", "Pulsa una actividad para localizarla en el mapa, o un punto del mapa para ver su actividad. "
                           "Las distancias son en línea recta: orientan, pero no son el recorrido real."),
                unsafe_allow_html=True)
    day_section(it, prices, vkey)

    st.markdown(ui.section("Antes de salir"), unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown(ui.cost_panel(it, prices), unsafe_allow_html=True)
        with st.container(border=True, key="card_review"):
            st.markdown("**Cómo hemos revisado este plan**")
            st.markdown(ui.traffic(states.count(OK), states.count(AVISO), states.count(ERROR)), unsafe_allow_html=True)
            st.caption("Cada actividad cita su fuente y el plan pasa controles automáticos (presupuesto, días, fuentes, "
                       "restricciones, sesgos) y la revisión de un segundo modelo. El detalle está en Modo análisis.")
    with c2:
        st.markdown(ui.note("warn", "Ten en cuenta", it.advertencias), unsafe_allow_html=True)
        st.markdown(ui.note("change", "Cambios en esta versión", it.cambios_aplicados), unsafe_allow_html=True)
    with c3:
        st.markdown(ui.note("tips", "Consejos prácticos", it.consejos), unsafe_allow_html=True)

    if shown is not None:
        st.info("Estás viendo una versión anterior. Para valorar o ajustar el plan, vuelve a la versión actual.", icon=":material/history:")
    else:
        st.markdown(ui.section("¿Te encaja este plan?", "Valóralo para que aprendamos tus gustos, o pide cambios: cada ajuste crea "
                               "una versión nueva y siempre puedes volver a las anteriores."), unsafe_allow_html=True)
        left, right = st.columns([1, 1.35], gap="large")
        with left, st.container(border=True, key="card_rate"):
            st.markdown(ui.panel_head("thumbs_up_down", "Valora el itinerario", "Tu opinión ajusta los próximos planes a tus gustos."),
                        unsafe_allow_html=True)
            if settings.demo_publica:
                st.caption("En esta demo pública las valoraciones se guardan solo mientras la aplicación sigue activa; "
                           "al reiniciarse vuelven al estado publicado en el repositorio.")
            sent = st.session_state.get("rated_version") == (id(versions[0]), res.version)
            if sent:
                st.success("Valoración enviada. ¡Gracias! La tendremos en cuenta en tus próximos itinerarios.", icon=":material/check_circle:")
            else:
                vote = st.feedback("thumbs", key=f"vote_{len(versions)}")
                if vote is not None:
                    reasons = st.pills("¿Qué destacarías?" if vote == 1 else "¿Qué falla?", REASONS_UP if vote == 1 else REASONS_DOWN,
                                       selection_mode="multi", key=f"reasons_{len(versions)}_{vote}")
                    comment = st.text_input("Comentario (opcional)", key=f"comment_{len(versions)}",
                                            placeholder="Ej.: demasiadas actividades de pago")
                    if st.button("Enviar valoración", icon=":material/send:", key=f"send_{len(versions)}"):
                        text = "; ".join(list(reasons) + ([comment.strip()] if comment.strip() else []))
                        store.record_rating(req, it, 1 if vote == 1 else -1, text, res.report.combined_score, res.version)
                        st.session_state["rated_version"] = (id(versions[0]), res.version)
                        st.rerun()
        with right, st.container(border=True, key="card_adjust"):
            st.markdown(ui.panel_head("auto_fix_high", "Ajusta el plan", "Cambiamos solo lo que pidas y mantenemos el resto."),
                        unsafe_allow_html=True)
            if res.engine != ENGINE_GEMINI:
                st.caption("Los ajustes se hacen con Gemini: el modelo ajustado solo se entrenó para crear itinerarios.")
            quick = st.pills("Ajustes rápidos", list(QUICK_CHANGES), selection_mode="multi", key=f"quick_{len(versions)}",
                             format_func=lambda q: f":material/{QUICK_ICON[q]}: {q}")
            change = st.text_area("Otros cambios", height=80, key=f"change_{len(versions)}",
                                  placeholder="Ej.: cambia la noche del día 2 por algo más tranquilo y añade más naturaleza.")
            if st.button("Aplicar cambios", type="primary", icon=":material/auto_fix_high:", key=f"apply_{len(versions)}"):
                parts = [QUICK_CHANGES[q] for q in quick] + ([change.strip()] if change.strip() else [])
                if not parts:
                    st.warning("Elige un ajuste rápido o escribe qué quieres cambiar.")
                else:
                    request = "; ".join(parts)
                    new = run_with_status("Ajustando tu itinerario…", lambda p: get_planner().modify(res, request, progress=p))
                    if new is not None:
                        st.session_state["versions"].append(new)
                        st.session_state["shown"] = None
                        st.rerun()
    st.markdown(ui.footer(), unsafe_allow_html=True)


def page_plan() -> None:
    if st.session_state["versions"]:
        trip_view()
    else:
        planner_form()


# ------------------------------------------------------------------ helpers del modo análisis
def quality_traffic(res: PlanResult) -> str:
    states = [c.estado for c in res.report.checks]
    return ui.traffic(states.count(OK), states.count(AVISO), states.count(ERROR))


def show_quality(res: PlanResult) -> None:
    st.markdown(ui.section("Control de calidad"), unsafe_allow_html=True)
    st.markdown(quality_traffic(res), unsafe_allow_html=True)
    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Comprobaciones automáticas**")
        st.dataframe(pd.DataFrame(res.report.as_rows()), hide_index=True, width="stretch")
        if res.initial_report is not None:
            st.markdown("**Antes de la reparación** (salida original del modelo ajustado)")
            st.dataframe(pd.DataFrame(res.initial_report.as_rows()), hide_index=True, width="stretch")
    with right:
        st.markdown("**Evaluación LLM-as-judge** (1-5)")
        j = res.report.juez or {}
        if "error" in j:
            st.info(j["error"])
        elif j:
            labels = {
                "coherencia": "Coherencia",
                "relevancia": "Relevancia",
                "fidelidad_fuentes": "Fidelidad a fuentes",
                "ausencia_sesgos": "Ausencia de sesgos",
                "utilidad": "Utilidad",
            }
            st.dataframe(
                pd.DataFrame([{"Criterio": v, "Nota": j.get(k)} for k, v in labels.items()]),
                hide_index=True,
                width="stretch",
                column_config={"Nota": st.column_config.ProgressColumn("Nota", min_value=0, max_value=5, format="%d")},
            )
            if j.get("comentario"):
                st.caption(f"Comentario del juez: {j['comentario']}")
            if j.get("problemas"):
                st.caption("Problemas señalados: " + "; ".join(map(str, j["problemas"])))


def show_internals(res: PlanResult) -> None:
    st.markdown(ui.section("Cómo se ha generado (trazabilidad)"), unsafe_allow_html=True)
    with st.expander(f"Candidatos generados (best-of-{len(res.candidates)}) y selección", icon=":material/compare:"):
        rows = [
            {
                "Candidato": c.idx,
                "Válido": "sí" if c.itinerary else "no",
                "Reparaciones": c.repairs,
                "Filtros": c.report.deterministic_score,
                "Juez (1-5)": c.report.judge_score,
                "Puntuación combinada": c.report.combined_score,
                "Elegido": "Sí" if c.itinerary is res.itinerary else "",
                "Error": c.error or "",
            }
            for c in res.candidates
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Puntuación combinada = 50 % filtros deterministas + 50 % nota del juez normalizada.")
    with st.expander(f"Fragmentos recuperados por el RAG ({len(res.retrieved)})", icon=":material/library_books:"):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "ID": r.chunk.id,
                        "Título": r.chunk.titulo,
                        "Etiquetas": ", ".join(r.chunk.tags),
                        "Híbrido": round(r.score, 3),
                        "BM25 norm.": round(r.bm25, 3),
                        "Denso (coseno)": round(r.dense, 3),
                        "Consulta": r.query[:60],
                    }
                    for r in res.retrieved
                ]
            ),
            hide_index=True,
            width="stretch",
        )
    with st.expander("Prompt enviado al LLM", icon=":material/description:"):
        st.code(res.prompt_text, language="markdown")
    with st.expander("Llamadas al LLM (latencia y tokens)", icon=":material/timer:"):
        st.dataframe(pd.DataFrame(res.llm_calls), hide_index=True, width="stretch")
        st.caption(f"Tiempo total: {res.seconds} s")
        used = {c["modelo"] for c in res.llm_calls if "(local)" not in c["uso"]}
        if used - {settings.gen_model, settings.judge_model}:
            st.caption("Alguna llamada la atendió un modelo de reserva porque el principal no estaba disponible.")
    with st.expander("JSON del itinerario", icon=":material/data_object:"):
        st.json(res.itinerary.model_dump())


# ------------------------------------------------------------------ pestaña calidad y trazabilidad
def page_trace() -> None:
    st.markdown(ui.analysis_banner('Modo análisis · Cómo se ha construido cada itinerario: comprobaciones, revisión del juez, candidatos, fragmentos recuperados, prompt y llamadas al modelo.'), unsafe_allow_html=True)
    versions = st.session_state["versions"]
    if not versions:
        st.info("Genera un itinerario en **Planificar viaje** para ver aquí su control de calidad y cómo se ha construido.")
    else:
        idx = st.selectbox(
            "Versión del itinerario",
            range(len(versions) - 1, -1, -1),
            format_func=lambda i: f"v{versions[i].version} · " + (versions[i].feedback_used or "itinerario original")[:80],
        )
        sel = versions[idx]
        r = sel.request
        st.caption(
            f"{sel.engine} · {DESTINOS[r.destino]} · {r.dias} días · {r.presupuesto_eur:.0f} € · "
            f"{', '.join(INTERESES[i] for i in r.intereses)}"
            + (f" · restricciones: {', '.join(RESTRICCIONES[x].split(' (')[0] for x in r.restricciones)}" if r.restricciones else "")
        )
        show_quality(sel)
        show_internals(sel)
    if len(versions) > 1:
        st.markdown(ui.section("Evolución entre versiones"), unsafe_allow_html=True)
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Versión": f"v{v.version}",
                        "Motor": v.engine,
                        "Petición de cambio": v.feedback_used or "(original)",
                        "Coste (€)": ui.activities_cost(v.itinerary),
                        "Filtros": v.report.deterministic_score,
                        "Juez (1-5)": v.report.judge_score,
                        "Errores": len(v.report.errors),
                    }
                    for v in versions
                ]
            ),
            hide_index=True,
            width="stretch",
        )

# ------------------------------------------------------------------ pestaña base de conocimiento
def page_kb() -> None:
    st.markdown(ui.analysis_banner('Modo análisis · Base de conocimiento (RAG): 92 fragmentos reales de Wikivoyage y la búsqueda híbrida que los recupera.'), unsafe_allow_html=True)
    st.markdown(ui.section("Explorar la recuperación híbrida"), unsafe_allow_html=True)
    st.caption("Consulta libre contra la base de conocimiento local: compara la puntuación BM25 (palabras clave), la densa (embeddings) y la híbrida.")
    q1, q2, q3 = st.columns([3, 1.3, 1])
    query = q1.text_input("Consulta", value="jardín orquídeas")
    dest_filter = q2.selectbox("Destino", ["(todos)"] + list(DESTINOS), format_func=lambda d: DESTINOS.get(d, d))
    k = q3.slider("Resultados", 3, 15, 6)
    if query.strip():
        hits = retriever.search(query, destino=None if dest_filter == "(todos)" else dest_filter, k=k)
        st.dataframe(
            pd.DataFrame(
                [
                    {"ID": h.chunk.id, "Título": h.chunk.titulo, "Híbrido": round(h.score, 3), "BM25": round(h.bm25, 3),
                     "Denso": round(h.dense, 3), "Etiquetas": ", ".join(h.chunk.tags)}
                    for h in hits
                ]
            ),
            hide_index=True,
            width="stretch",
            column_config={"Híbrido": st.column_config.ProgressColumn("Híbrido", min_value=0, max_value=1, format="%.3f")},
        )
        for h in hits:
            with st.expander(f"{h.chunk.id} · {h.chunk.titulo}"):
                st.write(h.chunk.texto)
                st.caption(("Coste aprox.: " + (("0 € (acceso libre)" if h.chunk.acceso == "libre" else f"{h.chunk.coste:.0f} €") if h.chunk.coste is not None else "sin precio en la fuente")) + f" · franja recomendada: {h.chunk.franja}")
    st.markdown("**Composición del corpus**")
    corpus = pd.DataFrame([{"Destino": DESTINOS[c.destino], "Documento": c.doc} for c in retriever.chunks])
    st.dataframe(corpus.pivot_table(index="Destino", columns="Documento", aggfunc="size", fill_value=0), width="stretch")
    st.caption("WV = lugares de Wikivoyage · WVP = información práctica de Wikivoyage. Texto traducido y resumido de Wikivoyage (CC BY-SA 4.0); precios de Wikivoyage o verificados en otra web en diciembre de 2026. Cada fragmento cita su artículo de origen.")

# ------------------------------------------------------------------ pestaña feedback
def page_learn() -> None:
    st.markdown(ui.analysis_banner('Modo análisis · Aprendizaje a partir de las valoraciones y modificaciones del usuario.'), unsafe_allow_html=True)
    st.markdown(ui.section("Bucle de feedback del usuario"), unsafe_allow_html=True)
    st.caption(
        "Las valoraciones positivas o negativas actualizan pesos por interés (con decaimiento 0,9) que se inyectan en el prompt y añaden "
        "consultas de recuperación. Cada modificación guarda un par (rechazado, elegido) reutilizable para un ajuste por preferencias futuro."
    )
    ratings, pairs, w = store.ratings(), store.pairs(), store.weights()
    m1, m2, m3 = st.columns(3)
    m1.metric("Valoraciones registradas", len(ratings), border=True)
    m2.metric("Pares de preferencia", len(pairs), border=True)
    m3.metric("Intereses con peso aprendido", sum(abs(v) >= 1 for v in w.values()), border=True)
    if w:
        dfw = pd.DataFrame([{"Interés": INTERESES.get(k, k), "Peso": v} for k, v in sorted(w.items(), key=lambda kv: -kv[1])])
        st.bar_chart(dfw, x="Interés", y="Peso", horizontal=True, color="#0F766E")
        st.markdown(ui.note("tips", "Texto que se añade al prompt de las siguientes peticiones", [store.preference_hint() or "Aún no hay pesos significativos (|peso| ≥ 1)."]), unsafe_allow_html=True)
    else:
        st.info("Todavía no hay valoraciones guardadas. Valora un itinerario en Planificar viaje.")
    if ratings:
        st.dataframe(
            pd.DataFrame(
                [
                    {"Fecha": r["fecha"], "Destino": DESTINOS.get(r["destino"], r["destino"]), "Versión": r["version"],
                     "Valoración": "Positiva" if r["valoracion"] > 0 else "Negativa", "Comentario": r["comentario"], "Calidad": r["puntuacion_calidad"]}
                    for r in ratings
                ]
            ),
            hide_index=True,
            width="stretch",
        )

# ------------------------------------------------------------------ pestaña fine-tuning
def page_ft() -> None:
    st.markdown(ui.analysis_banner('Modo análisis · Ajuste fino con LoRA del modelo abierto Qwen2.5-1.5B: dataset y resultados frente al modelo base.'), unsafe_allow_html=True)
    st.markdown(ui.section("Fine-tuning con LoRA: modelo base frente a ajustado"), unsafe_allow_html=True)
    st.caption(
        "El ajuste se ejecuta en Colab con GPU (finetuning/finetune_lora_colab.ipynb) sobre Qwen2.5-1.5B-Instruct. "
        "Esta pestaña muestra el dataset y, cuando existen, los resultados descargados del notebook."
    )
    stats_file = FT_DIR / "dataset" / "estadisticas.json"
    if stats_file.exists():
        stats = json.loads(stats_file.read_text(encoding="utf-8"))
        e = stats.get("ejemplos", {})
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Ejemplos de entrenamiento", e.get("train", "—"), border=True)
        s2.metric("Validación", e.get("val", "—"), border=True)
        s3.metric("Test", e.get("test", "—"), border=True)
        s4.metric("Descartados por los filtros", stats.get("descartados_por_filtros", "—"), border=True)

    summary_csv = FT_RESULTS / "comparativa_base_vs_lora.csv"
    if summary_csv.exists():
        comp = pd.read_csv(summary_csv, index_col=0)
        labels = {"json_sintactico": "JSON sintácticamente correcto", "esquema_ok": "Conforme al esquema",
                  "json_valido": "JSON válido y conforme al esquema", "dias_ok": "Días correctos", "presupuesto_ok": "Presupuesto respetado",
                  "fuentes_ok": "Anclaje en fuentes", "restricciones_ok": "Restricciones respetadas", "sin_errores": "Sin errores"}
        rows = []
        for key, label in labels.items():
            if key in comp.columns and {"base", "LoRA"} <= set(comp.index):
                b, l = float(comp.loc["base", key]), float(comp.loc["LoRA", key])
                rows.append({"Métrica": label, "Base (%)": b, "LoRA (%)": l, "Diferencia (p.p.)": round(l - b, 1)})
        st.markdown("**Resultados sobre los casos de test** (mismos casos y mismos filtros para ambos modelos)")
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch",
            column_config={
                "Base (%)": st.column_config.ProgressColumn("Base (%)", min_value=0, max_value=100, format="%.1f"),
                "LoRA (%)": st.column_config.ProgressColumn("LoRA (%)", min_value=0, max_value=100, format="%.1f"),
            },
        )
        g1, g2 = st.columns(2)
        for col, name, cap in ((g1, "comparativa_base_vs_lora.png", "Comparativa por métrica"), (g2, "curvas_perdida.png", "Curvas de pérdida")):
            if (FT_RESULTS / name).exists():
                col.image(str(FT_RESULTS / name), caption=cap, width="stretch")
        outputs_file = FT_RESULTS / "salidas_test.jsonl"
        if outputs_file.exists():
            outs = [json.loads(x) for x in outputs_file.read_text(encoding="utf-8").splitlines() if x.strip()]
            if outs:
                i = st.selectbox("Comparar salidas de un caso de test", range(len(outs)),
                                 format_func=lambda n: f"Caso {n} · {DESTINOS.get(outs[n]['peticion']['destino'], '')}")
                o1, o2 = st.columns(2)
                o1.markdown("**Modelo base**"); o1.code(pretty(outs[i]["base"]), language="json", height=600)
                o2.markdown("**Modelo ajustado (LoRA)**"); o2.code(pretty(outs[i]["lora"]), language="json", height=600)
                st.caption("Ambas salidas se muestran indentadas para facilitar la lectura; el modelo ajustado genera el JSON en una sola línea, como en el dataset.")
    else:
        st.info(
            "Aún no hay resultados del fine-tuning. Ejecuta el notebook en Colab, descarga **resultados_finetuning.zip** "
            "y descomprime su contenido en la carpeta **finetuning/resultados/** del proyecto. Después recarga esta página."
        )


# ------------------------------------------------------------------ estado del sistema
def page_system() -> None:
    st.markdown(ui.analysis_banner("Modo análisis · Estado y configuración del sistema."), unsafe_allow_html=True)
    st.markdown(ui.section("Estado del sistema"), unsafe_allow_html=True)
    st.markdown(
        ui.status_row(settings.api_key_ok, "API de Gemini configurada" if settings.api_key_ok else "Falta GEMINI_API_KEY (en .env o en los secretos de Streamlit Cloud)")
        + ui.status_row(retriever.mode.startswith("híbrido"), "Recuperación híbrida activa" if retriever.mode.startswith("híbrido") else f"Recuperación {retriever.mode}")
        + ui.status_row(True, f"{len(retriever.chunks)} fragmentos en la base de conocimiento")
        + ui.status_row(local_ok, "Modelo ajustado (LoRA) disponible en local" if local_ok else f"Modelo ajustado local no disponible. {local_msg}"),
        unsafe_allow_html=True,
    )
    st.markdown(ui.section("Configuración"), unsafe_allow_html=True)
    st.dataframe(
        pd.DataFrame(
            [
                {"Parámetro": "Modelo generador", "Valor": settings.gen_model},
                {"Parámetro": "Modelo juez", "Valor": settings.judge_model},
                {"Parámetro": "Modelos de reserva", "Valor": ", ".join(settings.fallback_models) or "ninguno"},
                {"Parámetro": "Candidatos por petición (best-of-n)", "Valor": str(settings.n_candidates)},
                {"Parámetro": "Fragmentos por petición", "Valor": str(settings.top_k)},
                {"Parámetro": "Reparaciones máximas", "Valor": str(settings.max_repairs)},
                {"Parámetro": "Tiempo máximo por llamada", "Valor": f"{settings.timeout_s} s"},
                {"Parámetro": "Nivel de razonamiento", "Valor": settings.thinking_level or "por defecto"},
                {"Parámetro": "Recuperación", "Valor": retriever.mode},
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption("Se cambia en el fichero .env (o en los secretos de Streamlit Cloud) y se aplica al reiniciar la aplicación.")


# ------------------------------------------------------------------ navegación
st.logo(str(ROOT_DIR / "assets" / "logo.svg"), size="large")
nav = st.navigation(
    {
        "": [st.Page(page_plan, title="Planificar viaje", icon=":material/travel_explore:", url_path="planificar", default=True)],
        "Modo análisis": [
            st.Page(page_trace, title="Calidad y trazabilidad", icon=":material/fact_check:", url_path="calidad"),
            st.Page(page_kb, title="Base de conocimiento (RAG)", icon=":material/menu_book:", url_path="conocimiento"),
            st.Page(page_learn, title="Aprendizaje del feedback", icon=":material/thumbs_up_down:", url_path="aprendizaje"),
            st.Page(page_ft, title="Fine-tuning (LoRA)", icon=":material/model_training:", url_path="finetuning"),
            st.Page(page_system, title="Estado del sistema", icon=":material/monitor_heart:", url_path="sistema"),
        ],
    },
    position="top",
)
nav.run()
