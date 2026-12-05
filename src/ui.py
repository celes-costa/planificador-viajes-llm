"""Componentes visuales de la interfaz (CSS y HTML para Streamlit).

Todo el texto que procede del LLM se escapa con html.escape antes de insertarse en
HTML, para que una respuesta del modelo nunca pueda inyectar marcado en la página.
"""
from __future__ import annotations

from datetime import datetime
from html import escape

from .geo import day_legs, directions_url, format_distance, location_for, search_url
from .schemas import DESTINOS, INTERESES, RESTRICCIONES, Itinerary

BRAND = "Itinera"
TAGLINE = "Planificador de viajes con IA generativa"

# Presentación de los destinos (texto propio, no generado por el LLM). El código coincide con el prefijo
# de los fragmentos de la base de conocimiento; se usan códigos y no banderas emoji porque Windows no las dibuja.
DEST_INFO = {
    "valencia": ("VLC", "Valencia", "España", "Ciudad de las Artes, huerta, arroz y Mediterráneo"),
    "medellin": ("MDE", "Medellín", "Colombia", "Innovación urbana, metrocable y montaña"),
    "rio": ("RIO", "Río de Janeiro", "Brasil", "Playas, miradores y selva urbana"),
    "kioto": ("KIO", "Kioto", "Japón", "Templos, jardines y cocina tradicional"),
}
# Degradado de portada de cada destino (inspirado en sus colores: Mediterráneo, montaña, playa, templos)
DEST_GRADIENT = {
    "valencia": "linear-gradient(135deg, #FB923C 0%, #E11D48 100%)",
    "medellin": "linear-gradient(135deg, #22C55E 0%, #0F766E 100%)",
    "rio": "linear-gradient(135deg, #38BDF8 0%, #2563EB 100%)",
    "kioto": "linear-gradient(135deg, #F43F5E 0%, #7C3AED 100%)",
}
# Iconos: se usa en toda la app el mismo juego (Material Symbols Rounded, el que trae Streamlit),
# tanto en los widgets (:material/nombre:) como en el HTML propio (clase .mi), para que sean homogéneos.
INTEREST_MI = {
    "cultura": "museum", "gastronomia": "restaurant", "naturaleza": "park", "aventura": "hiking", "playa": "beach_access",
    "ocio_nocturno": "nightlife", "innovacion": "lightbulb", "mercados": "storefront", "relax": "spa",
}
RESTRICTION_MI = {"movilidad_reducida": "accessible", "vegetariano": "eco", "con_ninos": "family_restroom", "sin_alcohol": "no_drinks"}
SLOT_MI = {"mañana": "wb_twilight", "tarde": "light_mode", "noche": "dark_mode"}


def mi(name: str, cls: str = "") -> str:
    """Icono Material Symbols en HTML (misma fuente que los iconos de los botones de Streamlit)."""
    return f'<span class="mi {cls}" aria-hidden="true">{escape(name)}</span>'


_ICON_MAP = {"wallet": "account_balance_wallet", "pin": "location_on", "shield": "verified_user", "star": "star",
             "book": "insights", "check": "check_circle"}


def _icon(name: str, size: int = 18) -> str:
    return f'<span class="mi" style="font-size:{size + 2}px" aria-hidden="true">{_ICON_MAP.get(name, name)}</span>'


CSS = """
<style>
/* La app tiene tema claro y oscuro propios (siguen al sistema); así el navegador no la oscurece por su cuenta */
:root, html, body, [data-testid="stApp"] {color-scheme: light dark;}
:root {--ink:#0B1220; --ink2:#344054; --muted:#667085; --line:#EAECF0; --bg:#F2F4F8; --brand:#0F766E; --brand2:#0891B2;
       --surface:#fff; --surface2:var(--surface2); --tint:var(--tint); --tint-line:var(--tint-line); --tint-line2:var(--tint-line2); --chip:var(--chip); --track:var(--track);
       --sel-bg:var(--sel-bg); --btn-line:#D0D5DD; --faint:var(--faint); --brand-btn:#0F766E; --brand-btn-hover:#115E59; --header-bg:rgba(242,244,248,.82);
       --shadow:0 1px 2px rgba(16,24,40,.05), 0 10px 28px -14px rgba(16,24,40,.18); --radius:18px;}
.block-container {padding-top: 4.4rem; padding-left: 2.5rem; padding-right: 2.5rem; max-width: 1440px;}
/* Fondo: gris frío muy suave con un toque de color arriba, para que las tarjetas blancas destaquen */
[data-testid="stApp"] {background: radial-gradient(1200px 520px at 12% -8%, rgba(20,184,166,.10), transparent 60%),
  radial-gradient(1000px 480px at 92% -10%, rgba(99,102,241,.08), transparent 60%), var(--bg);}
[data-testid="stHeader"] {background: var(--header-bg); backdrop-filter: blur(10px);}
h1, h2, h3 {letter-spacing: -0.02em;}

/* Iconos */
.mi {font-family: "Material Symbols Rounded"; font-weight: normal; font-style: normal; font-size: 1.1em; line-height: 1;
     letter-spacing: normal; text-transform: none; display: inline-block; white-space: nowrap; direction: ltr;
     font-feature-settings: "liga"; -webkit-font-smoothing: antialiased; vertical-align: -0.2em;}

/* Botones y controles: una sola familia visual (píldora, 600, misma altura); primario con degradado, secundario con contorno */
.stButton button, .stDownloadButton button, [data-testid="stPopover"] button, .stFormSubmitButton button {
  min-height: 2.6rem; font-weight: 600 !important; letter-spacing: -.005em; transition: all .15s ease;}
button[kind="secondary"], [data-testid="stBaseButton-secondary"], [data-testid="stPopover"] button {
  background: var(--surface) !important; border: 1px solid var(--btn-line) !important; color: var(--ink) !important;
  box-shadow: 0 1px 2px rgba(16,24,40,.05);}
button[kind="secondary"]:hover, [data-testid="stBaseButton-secondary"]:hover, [data-testid="stPopover"] button:hover {
  border-color: var(--brand) !important; color: var(--brand) !important; background: var(--tint) !important;}
button:disabled {opacity: .55;}
button[kind="primary"], [data-testid="stBaseButton-primary"] {
  background: var(--brand-btn) !important; border: 1px solid var(--brand-btn) !important; color: #fff !important;
  box-shadow: 0 1px 2px rgba(16,24,40,.08), 0 6px 16px -8px rgba(15,118,110,.55);}
button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {background: var(--brand-btn-hover) !important; border-color: var(--brand-btn-hover) !important;}
button[kind="secondary"], [data-testid="stBaseButton-secondary"] {font-weight: 600 !important;}
/* Tarjetas: contenedores con borde. Las versiones antiguas de Streamlit los envuelven en BorderWrapper; las recientes no, por eso se marcan con clave card_* */
[data-testid="stVerticalBlockBorderWrapper"], [class*="st-key-card_"] {border-radius: var(--radius) !important; background: var(--surface);
  box-shadow: var(--shadow); border-color: var(--line) !important;}

/* Portada */
.hero {position: relative; display: grid; grid-template-columns: 1.35fr 1fr; gap: 2rem; align-items: center;
       background: var(--surface); border: 1px solid var(--line); border-radius: 26px; padding: 2.6rem 2.6rem; margin-bottom: 1.8rem;
       box-shadow: var(--shadow); overflow: hidden;}
.hero:before {content: ""; position: absolute; width: 520px; height: 520px; right: -160px; top: -220px; border-radius: 50%;
              background: radial-gradient(circle, rgba(20,184,166,.22), rgba(20,184,166,0) 65%);}
.hero:after {content: ""; position: absolute; width: 460px; height: 460px; left: 28%; bottom: -300px; border-radius: 50%;
             background: radial-gradient(circle, rgba(99,102,241,.16), rgba(99,102,241,0) 65%);}
.hero > * {position: relative; z-index: 1;}
.badge {display: inline-flex; align-items: center; gap: .4rem; background: var(--tint); color: var(--brand); border: 1px solid var(--tint-line);
        border-radius: 999px; padding: .28rem .8rem; font-size: .8rem; font-weight: 600;}
.hero h1 {font-size: 2.7rem; line-height: 1.08; color: var(--ink); margin: .9rem 0 .8rem 0; padding: 0; font-weight: 800;}
.grad {background: linear-gradient(90deg, #0F766E, #0891B2 55%, #6366F1); -webkit-background-clip: text; background-clip: text; color: transparent;}
.hero p.lead {color: var(--ink2); font-size: 1.08rem; margin: 0 0 1.3rem 0; max-width: 560px;}
.props {display: flex; flex-direction: column; gap: .65rem;}
.prop {display: flex; gap: .7rem; align-items: flex-start; color: var(--ink2); font-size: .93rem;}
.prop .ic {flex: none; width: 34px; height: 34px; border-radius: 10px; display: inline-flex; align-items: center; justify-content: center;
           background: var(--tint); color: var(--brand);}
.prop b {color: var(--ink); display: block; font-size: .95rem;}
/* Tarjeta de ejemplo del hero */
.mock {background: var(--surface); border: 1px solid var(--line); border-radius: 20px; padding: 1.1rem 1.15rem; box-shadow: 0 24px 50px -24px rgba(16,24,40,.35);
       transform: rotate(1.2deg);}
.mock .cover {height: 78px; border-radius: 14px; background: linear-gradient(135deg, #FB923C, #E11D48); color: #fff; padding: .7rem .9rem;
              display: flex; justify-content: space-between; align-items: flex-end;}
.mock .cover b {font-size: 1.15rem;} .mock .cover span {font-size: .75rem; opacity: .9;}
.mock .row {display: grid; grid-template-columns: auto 1fr auto; gap: .6rem; align-items: center; padding: .6rem 0; border-bottom: 1px dashed var(--line); font-size: .86rem; color: var(--ink2);}
.mock .row:last-child {border-bottom: 0;}
.mock .ok {color: #16A34A; font-weight: 700; display: inline-flex; gap: .3rem; align-items: center; font-size: .8rem; margin-top: .5rem;}
.mock .lbl {font-size: .68rem; color: var(--muted); text-transform: uppercase; letter-spacing: .1em; margin-top: .7rem;}

/* Tarjetas de destino */
.dest .cover {height: 92px; border-radius: 14px; color: #fff; padding: .7rem .85rem; display: flex; flex-direction: column;
              justify-content: space-between; margin-bottom: .7rem; position: relative; overflow: hidden;}
.dest .cover:after {content: ""; position: absolute; right: -30px; bottom: -40px; width: 120px; height: 120px; border-radius: 50%;
                    background: rgba(255,255,255,.16);}
.dest .code {font-weight: 800; letter-spacing: .12em; font-size: 1.35rem;}
.dest .country {font-size: .72rem; text-transform: uppercase; letter-spacing: .12em; opacity: .92;}
.dest .name {font-weight: 750; color: var(--ink); font-size: 1.05rem;}
.dest .desc {font-size: .86rem; color: var(--muted); margin-top: .2rem; min-height: 2.6rem;}
.dest.sel .cover {box-shadow: 0 0 0 3px var(--surface), 0 0 0 5px var(--brand);}

/* Pasos del formulario */
.step {display: flex; align-items: center; gap: .6rem; margin: .1rem 0 .55rem 0; flex-wrap: wrap;}
.step .n {background: var(--tint); color: var(--brand); border: 1.5px solid var(--tint-line2); border-radius: 10px; width: 1.75rem; height: 1.75rem;
          display: inline-flex; align-items: center; justify-content: center; font-weight: 800; font-size: .85rem;}
.step .t {font-weight: 700; color: var(--ink); font-size: 1.05rem;}
.step .s {color: var(--muted); font-size: .85rem;}
/* Cada paso es una tarjeta independiente con aire entre ellas */
[class*="st-key-card_step"] {padding: 1.25rem 1.4rem 1.1rem 1.4rem !important;}
.st-key-steps {gap: 1.4rem;}
/* Las tarjetas de destino van dentro de la tarjeta del paso 1: sin sombra para no apilar relieves */
.st-key-card_step1 [data-testid="stVerticalBlockBorderWrapper"], .st-key-card_step1 [class*="st-key-card_dest"] {box-shadow: none; background: var(--surface2);}
.st-key-card_step1 [class*="st-key-card_dest"][class*="_sel"] {background: var(--tint); border-color: var(--brand) !important;
  box-shadow: 0 0 0 3px rgba(15,118,110,.12);}
.recap {display: flex; flex-wrap: wrap; gap: .4rem; align-items: center; margin: .1rem 0 .8rem 0;}
.recap span {display: inline-flex; align-items: center; gap: .3rem; background: var(--chip); color: var(--ink2); border-radius: 999px;
             padding: .22rem .7rem; font-size: .84rem; font-weight: 600;}
.recap span.dest {background: var(--tint); color: var(--brand);}

/* Encabezados de sección */
.section-title {display: flex; align-items: center; gap: .6rem; margin: 1.8rem 0 .7rem 0;}
.section-title .bar {background: linear-gradient(180deg, var(--brand), var(--brand2)); width: 4px; height: 1.35rem; border-radius: 2px;}
.section-title .txt {font-size: 1.25rem; font-weight: 750; color: var(--ink);}

/* Cabecera del viaje */
.trip-cover {border-radius: 24px; color: #fff; padding: 1.6rem 1.8rem; position: relative; overflow: hidden; box-shadow: var(--shadow);}
.trip-cover:after {content: ""; position: absolute; right: -60px; top: -80px; width: 280px; height: 280px; border-radius: 50%; background: rgba(255,255,255,.14);}
.trip-cover .over {font-size: .76rem; letter-spacing: .16em; text-transform: uppercase; font-weight: 700; opacity: .9;}
.trip-cover h2 {color: #fff; margin: .25rem 0 .2rem 0; padding: 0; font-size: 2.1rem; font-weight: 800;}
.trip-cover h2 small {font-size: 1rem; font-weight: 600; opacity: .85; margin-left: .4rem;}
.trip-cover .meta {font-size: .95rem; opacity: .95;}
.trip-cover .chip {display: inline-block; background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.3); color: #fff;
                   border-radius: 999px; padding: .15rem .65rem; font-size: .8rem; margin: .55rem .35rem 0 0; backdrop-filter: blur(4px);}

/* Indicadores */
.kpis {display: grid; grid-template-columns: repeat(4, 1fr); gap: .9rem; margin: 1.1rem 0 .8rem 0;}
.kpi {background: var(--surface); border: 1px solid var(--line); border-radius: var(--radius); padding: .95rem 1.05rem; box-shadow: var(--shadow);}
.kpi .top {display: flex; align-items: center; gap: .5rem;}
.kpi .ic {width: 30px; height: 30px; border-radius: 9px; display: inline-flex; align-items: center; justify-content: center; background: var(--tint); color: var(--brand);}
.kpi .l {font-size: .8rem; color: var(--muted); font-weight: 600;}
.kpi .v {font-size: 1.6rem; font-weight: 800; color: var(--ink); margin-top: .45rem; letter-spacing: -.02em;}
.kpi .v small {font-size: .85rem; color: var(--muted); font-weight: 600;}
.kpi .h {font-size: .8rem; color: var(--muted); margin-top: .15rem;}
.bar-bg {background: var(--track); border-radius: 999px; height: 6px; margin-top: .55rem; overflow: hidden;}
.bar-fg {background: linear-gradient(90deg, var(--brand), var(--brand2)); height: 6px; border-radius: 999px;}
.bar-fg.over {background: #DC2626;}

/* Resumen */
.summary {background: var(--surface); border: 1px solid var(--line); border-radius: var(--radius); padding: 1rem 1.3rem; margin: .2rem 0 1.1rem 0;
          color: var(--ink2); font-size: .98rem; box-shadow: var(--shadow);}

/* Día y línea de tiempo */
.day-head {display: flex; justify-content: space-between; align-items: baseline; margin: .5rem 0 .8rem 0;}
.day-title {font-size: 1.2rem; font-weight: 750; color: var(--ink);}
.day-cost {font-size: .88rem; color: var(--muted);}
.day-cost b {color: var(--ink);}
.act {margin: 0 0 .75rem 0;}
.act-top {display: flex; align-items: center; gap: .5rem; margin-bottom: .3rem;}
.when {text-align: right; padding-top: .9rem;}
.slot {display: inline-flex; align-items: center; gap: .25rem; font-size: .74rem; font-weight: 700; border-radius: 999px; padding: .18rem .6rem;}
.slot.manana {background: #FFF7ED; color: #C2410C;}
.slot.tarde {background: #EFF6FF; color: #1D4ED8;}
.slot.noche {background: #F5F3FF; color: #6D28D9;}
.card {background: var(--surface); border: 1px solid var(--line); border-radius: 16px; padding: .9rem 1.1rem; box-shadow: var(--shadow);
       display: grid; grid-template-columns: 1fr auto; gap: .9rem; transition: transform .15s ease, box-shadow .15s ease;}

.act-name {font-weight: 700; color: var(--ink); font-size: 1.02rem; display: flex; align-items: center; gap: .5rem;}
.num {flex: none; width: 1.45rem; height: 1.45rem; border-radius: 50%; background: var(--slot, var(--ink)); color: #fff; font-size: .75rem;
      display: inline-flex; align-items: center; justify-content: center; font-weight: 700;}
.num.manana {--slot: #EA580C;} .num.tarde {--slot: #2563EB;} .num.noche {--slot: #6D28D9;}
.map-note {font-size: .8rem; color: var(--muted); margin: .45rem 0 0 0;}
.map-note.focus {color: var(--ink2); font-weight: 600;}
.legend {display: flex; gap: .9rem; font-size: .8rem; color: var(--ink2); margin: .55rem 0 0 0; flex-wrap: wrap;}
.legend i {display: inline-block; width: .7rem; height: .7rem; border-radius: 50%; margin-right: .3rem; vertical-align: -1px;}
/* Actividad: toda la tarjeta es clicable (botón transparente encima) y la elegida se resalta */
[class*="st-key-act_"] {position: relative;}
[class*="st-key-act_"] [data-testid="stElementContainer"]:has(.stButton) {position: absolute; inset: 0; z-index: 3; margin: 0; width: 100% !important;}
[class*="st-key-act_"] .stButton, [class*="st-key-act_"] .stButton button {width: 100%; height: 100%; opacity: 0; cursor: pointer;}
[class*="st-key-act_"]:hover .card {border-color: var(--tint-line2); box-shadow: 0 2px 4px rgba(16,24,40,.06), 0 18px 34px -16px rgba(16,24,40,.25);}
[class*="st-key-act_"]:has(button:focus-visible) .card {outline: 2px solid var(--brand); outline-offset: 2px;}
.card.sel {border: 1.5px solid var(--brand); background: var(--sel-bg); box-shadow: 0 0 0 4px rgba(15,118,110,.13), var(--shadow);}
.locate {display: inline-flex; align-items: center; gap: .25rem; font-size: .78rem; font-weight: 600; color: var(--muted); margin-top: .35rem;}
.card.sel .locate {color: var(--brand);}
.locate.off {color: var(--faint); font-weight: 500;}
.locate > span {display: inline-flex; align-items: center; gap: .25rem;}
.locate {gap: .9rem; flex-wrap: wrap;}
/* El enlace queda por encima del botón transparente de la tarjeta, para que se pueda pulsar por separado */
a.go {position: relative; z-index: 4; display: inline-flex; align-items: center; gap: .25rem; color: var(--brand) !important;
      text-decoration: none; font-weight: 700; border-radius: 999px; padding: .05rem .55rem; background: var(--tint); border: 1px solid var(--tint-line);}
a.go:hover {background: var(--tint-line);}
.leg {display: flex; align-items: center; gap: .3rem; font-size: .78rem; color: var(--muted); margin: -.45rem 0 .3rem 1.1rem;}
.leg.off {color: var(--faint);}
.day-route {display: flex; align-items: center; gap: .3rem; font-size: .82rem; color: var(--muted); margin: -.45rem 0 .8rem 0;}
.panel-foot {font-size: .78rem; color: var(--muted); margin-top: .55rem;}
.act-desc {color: var(--ink2); font-size: .92rem; margin: .2rem 0 .5rem 0; line-height: 1.5;}
.cost {font-weight: 800; color: var(--ink); white-space: nowrap; font-size: 1.05rem;}
.cost.free {color: #16A34A;}
.cost small {display: block; font-size: .72rem; color: var(--muted); font-weight: 600; text-align: right;}
.cost.unknown {color: var(--ink2); font-size: .78rem; font-weight: 600; background: var(--chip); border-radius: 999px;
              padding: .15rem .6rem; display: inline-flex; align-items: center; gap: .25rem; height: fit-content;}
.tag {display: inline-flex; align-items: center; gap: .25rem; background: var(--chip); color: var(--ink2); border-radius: 999px; padding: .1rem .6rem; font-size: .75rem; margin: 0 .3rem .25rem 0;}
.src {display: inline-block; background: var(--surface); color: var(--muted); border: 1px solid var(--line); border-radius: 6px; padding: .05rem .4rem;
      font-family: ui-monospace, Consolas, monospace; font-size: .72rem; margin: 0 .25rem .2rem 0;}

/* Panel lateral del itinerario */
.panel {background: var(--surface); border: 1px solid var(--line); border-radius: var(--radius); padding: 1rem 1.15rem; margin-bottom: .9rem; box-shadow: var(--shadow);}
.panel h4 {margin: 0 0 .6rem 0; padding: 0; font-size: .95rem; color: var(--ink);}
.cbar {display: grid; grid-template-columns: 3.2rem 1fr 3.4rem; align-items: center; gap: .5rem; font-size: .85rem; color: var(--ink2); margin: .35rem 0;}
.cbar .track {background: var(--track); border-radius: 999px; height: 8px; overflow: hidden;}
.cbar .fill {background: linear-gradient(90deg, var(--brand), var(--brand2)); height: 8px; border-radius: 999px;}
.cbar .val {text-align: right; font-weight: 700; color: var(--ink);}

/* Avisos */
.note {border-radius: var(--radius); padding: .9rem 1.15rem; margin: 0 0 .9rem 0; font-size: .9rem; border: 1px solid var(--line); background: var(--surface); box-shadow: var(--shadow);}
.note b {display: flex; align-items: center; gap: .45rem; margin-bottom: .35rem; color: var(--ink);}
.note b:before {content: ""; width: 8px; height: 8px; border-radius: 50%; background: var(--dot, #0F766E);}
.note.tips {--dot: #0F766E;} .note.warn {--dot: #F59E0B;} .note.change {--dot: #6366F1;}
.note ul {margin: 0; padding-left: 1.1rem; color: var(--ink2);}

/* Semáforo de calidad */
.traffic {display: flex; gap: .5rem; margin: .3rem 0 .6rem 0; flex-wrap: wrap;}
.traffic span {display: inline-flex; align-items: center; gap: .3rem; border-radius: 999px; padding: .2rem .7rem; font-size: .82rem; font-weight: 600;}
.t-ok {background: #ECFDF3; color: #067647;} .t-warn {background: #FFFAEB; color: #B54708;} .t-err {background: #FEF3F2; color: #B42318;}

/* Estado del sistema y varios */
.status-row {font-size: .9rem; margin: .3rem 0; color: var(--ink2);}
.dot {display: inline-block; width: .55rem; height: .55rem; border-radius: 50%; margin-right: .45rem;}
.dot.ok {background: #16A34A;} .dot.ko {background: #DC2626;}
.small-muted {font-size: .8rem; color: var(--muted);}
.login-head {text-align: center; margin: 3.5rem 0 1.2rem 0;}
.login-logo {width: 56px; height: 56px; border-radius: 16px; margin: 0 auto .7rem auto; display: flex; align-items: center;
             justify-content: center; background: var(--brand-btn); color: #fff;} .login-logo .mi {font-size: 30px;}
.login-brand {font-size: 1.8rem; font-weight: 800; color: var(--ink); letter-spacing: -.02em;}
.login-sub {color: var(--muted); font-size: .95rem;}
[data-testid="stForm"] {background: var(--surface); border-radius: var(--radius); box-shadow: var(--shadow);}
.footer {text-align: center; color: var(--faint); font-size: .78rem; margin: 2.8rem 0 .5rem 0;}
.analysis-banner {display: flex; gap: .6rem; align-items: center; background: #EEF4FF; border: 1px solid #C7D7FE; color: #3538CD;
                  border-radius: 14px; padding: .7rem 1rem; font-size: .88rem; margin-bottom: 1rem;}

[data-testid="stDeckGlJsonChart"] {border-radius: 16px; overflow: hidden; border: 1px solid var(--line); box-shadow: var(--shadow);}

/* Selector de días: cada opción del radio se dibuja como una tarjeta (selectores para el DOM nuevo y el antiguo de st.radio) */
.st-key-daysel [data-testid="stElementContainer"] {width: 100% !important;}
.st-key-daysel [role="radiogroup"] {display: grid !important; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: .75rem; width: 100%;}
.st-key-daysel [role="radiogroup"] > div {margin: 0;}
.st-key-daysel [data-testid="stRadioOption"], .st-key-daysel label[data-baseweb="radio"] {
  display: flex; width: 100%; height: 100%; box-sizing: border-box; margin: 0; padding: .8rem 1.05rem; background: var(--surface);
  border: 1px solid var(--line); border-radius: 16px; box-shadow: var(--shadow); cursor: pointer; transition: all .15s ease;}
.st-key-daysel [data-testid="stRadioOption"]:hover, .st-key-daysel label[data-baseweb="radio"]:hover {border-color: var(--tint-line2);}
.st-key-daysel [data-testid="stRadioOption"] > div > div:first-child, .st-key-daysel label[data-baseweb="radio"] > div:first-child {display: none;}
.st-key-daysel [data-testid="stRadioOption"]:has(input:checked), .st-key-daysel label[data-baseweb="radio"]:has(input:checked) {
  border-color: var(--brand); background: var(--tint); box-shadow: 0 0 0 3px rgba(15,118,110,.12);}
.st-key-daysel [role="radiogroup"] p {margin: 0; font-size: .86rem; color: var(--muted); line-height: 1.45;}
.st-key-daysel [role="radiogroup"] strong {display: block; font-size: 1.02rem; color: var(--ink); margin-bottom: .1rem;}
.st-key-daysel [role="radiogroup"] label:has(input:checked) strong {color: var(--brand);}
/* Mapa fijo mientras se recorre la lista del día */
[data-testid="stColumn"]:has(.st-key-daymap) {position: sticky; top: 4.6rem; align-self: flex-start;}
/* Tarjetas de valoración y ajuste */
.panel-head {font-weight: 700; color: var(--ink); font-size: 1.02rem; display: flex; align-items: center; gap: .45rem;}
.panel-sub {color: var(--muted); font-size: .86rem; margin: .15rem 0 .7rem 0;}
.section-sub {color: var(--muted); font-size: .92rem; margin: -.35rem 0 .9rem 0;}

/* Tema oscuro: mismos componentes, valores propios. Sigue la preferencia del sistema, igual que el tema de Streamlit */
@media (prefers-color-scheme: dark) {
  :root {--ink:#E6EAF2; --ink2:#C3CAD6; --muted:#98A2B3; --line:#2A3140; --bg:#0E1117; --brand:#2DD4BF;
         --surface:#161B24; --surface2:#121821; --tint:rgba(45,212,191,.10); --tint-line:rgba(45,212,191,.28); --tint-line2:rgba(45,212,191,.45);
         --chip:#222938; --track:#262E3D; --sel-bg:#14252A; --btn-line:#343C4C; --faint:#7A8496; --brand-btn:#0F766E; --brand-btn-hover:#0D9488;
         --header-bg:rgba(14,17,23,.82); --shadow:0 1px 2px rgba(0,0,0,.45), 0 10px 28px -14px rgba(0,0,0,.7);}
  .grad {background: linear-gradient(90deg, #2DD4BF, #38BDF8 55%, #A5B4FC); -webkit-background-clip: text; background-clip: text;}
  .slot.manana {background: rgba(234,88,12,.18); color: #FDBA74;} .slot.tarde {background: rgba(59,130,246,.18); color: #93C5FD;}
  .slot.noche {background: rgba(139,92,246,.22); color: #C4B5FD;}
  .t-ok {background: rgba(34,197,94,.15); color: #86EFAC;} .t-warn {background: rgba(245,158,11,.15); color: #FCD34D;}
  .t-err {background: rgba(239,68,68,.16); color: #FCA5A5;}
  .cost.free, .mock .ok {color: #4ADE80;}
  .bar-fg.over {background: #F87171;}
  .analysis-banner {background: rgba(99,102,241,.14); border-color: rgba(129,140,248,.35); color: #C7D2FE;}
  .mock {box-shadow: 0 24px 50px -24px rgba(0,0,0,.8);}
}

/* Pantallas estrechas */
@media (max-width: 900px) {
  .hero {grid-template-columns: 1fr; padding: 1.7rem 1.4rem;} .hero h1 {font-size: 2rem;} .mock {display: none;}
  .kpis {grid-template-columns: repeat(2, 1fr);}
  .block-container {padding-left: 1rem; padding-right: 1rem;}
  [data-testid="stColumn"]:has(.st-key-daymap) {position: static;}
}
</style>
"""

SLOT_CLASS = {"mañana": "manana", "tarde": "tarde", "noche": "noche"}
SLOT_LABEL = {"mañana": "Mañana", "tarde": "Tarde", "noche": "Noche"}


def login_header() -> str:
    return (f'<div class="login-head"><div class="login-logo">{mi("explore")}</div><div class="login-brand">{BRAND}</div>'
            f'<div class="login-sub">{escape(TAGLINE)}</div></div>')


def landing() -> str:
    props = [
        ("pin", "Lugares reales, con fuente", "Cada actividad sale de guías de Wikivoyage y cita de dónde viene."),
        ("wallet", "Tu presupuesto, bajo control", "Coste por actividad y por día, sin inventar precios."),
        ("shield", "Revisado antes de enseñártelo", "Controles automáticos y un segundo modelo revisor."),
    ]
    rows = "".join(f'<div class="prop"><span class="ic">{_icon(i)}</span><div><b>{escape(t)}</b>{escape(d)}</div></div>' for i, t, d in props)
    # Tarjeta ilustrativa con datos reales de la base de conocimiento (Valencia)
    mock = (
        '<div class="mock"><div class="cover"><div><span>DÍA 1 · VALENCIA</span><br><b>Mercado, ciencia y jardín</b></div><span>VLC</span></div>'
        '<div class="lbl">Ejemplo de itinerario</div>'
        '<div class="row"><span class="slot manana">'+mi("wb_twilight")+' Mañana</span><span>Mercat Central</span><span class="cost unknown">A consultar</span></div>'
        '<div class="row"><span class="slot tarde">'+mi("light_mode")+' Tarde</span><span>Museu de les Ciències</span><span class="cost">9 €</span></div>'
        '<div class="row"><span class="slot noche">'+mi("dark_mode")+' Noche</span><span>Jardí del Túria</span><span class="cost free">Gratis</span></div>'
        f'<div class="ok">{_icon("check", 16)} 10 de 10 controles superados</div></div>'
    )
    return (
        f'<div class="hero"><div><span class="badge">{mi("auto_awesome")} {BRAND} · {TAGLINE}</span>'
        '<h1>Tu viaje, planificado día a día y <span class="grad">adaptado a ti</span></h1>'
        '<p class="lead">Dinos a dónde vas, cuánto quieres gastar y qué te gusta. Te proponemos un itinerario con lugares reales, '
        "coste estimado y avisos útiles, y lo ajustamos contigo hasta que encaje.</p>"
        f'<div class="props">{rows}</div></div><div>{mock}</div></div>'
    )


def dest_card(key: str, selected: bool) -> str:
    code, name, country, desc = DEST_INFO[key]
    return (f'<div class="dest{" sel" if selected else ""}"><div class="cover" style="background:{DEST_GRADIENT[key]}">'
            f'<span class="country">{escape(country)}</span><span class="code">{escape(code)}</span></div>'
            f'<div class="name">{escape(name)}</div><div class="desc">{escape(desc)}</div></div>')


def step(n: int, title: str, sub: str = "") -> str:
    return (f'<div class="step"><span class="n">{n}</span><span class="t">{escape(title)}</span>'
            + (f'<span class="s">· {escape(sub)}</span>' if sub else "") + "</div>")


def section(text: str, sub: str = "") -> str:
    return (f'<div class="section-title"><span class="bar"></span><span class="txt">{escape(text)}</span></div>'
            + (f'<div class="section-sub">{escape(sub)}</div>' if sub else ""))


def trip_header(req, version: int, engine: str) -> str:
    code, name, country, _ = DEST_INFO.get(req.destino, ("", DESTINOS.get(req.destino, req.destino), "", ""))
    chips = "".join(f'<span class="chip">{mi(INTEREST_MI.get(i, "label"))} {escape(INTERESES.get(i, i))}</span>' for i in req.intereses)
    chips += "".join(f'<span class="chip">{mi(RESTRICTION_MI.get(r, "info"))} {escape(RESTRICCIONES.get(r, r).split(" (")[0])}</span>'
                     for r in req.restricciones)
    grad = DEST_GRADIENT.get(req.destino, "linear-gradient(135deg,#0F766E,#0891B2)")
    return (
        f'<div class="trip-cover" style="background:{grad}"><div class="over">Tu itinerario · versión {version} · {escape(code)}</div>'
        f"<h2>{escape(name)}<small>{escape(country)}</small></h2>"
        f'<div class="meta">{req.dias} {"día" if req.dias == 1 else "días"} · ritmo {escape(req.ritmo)} · '
        f"presupuesto en destino {req.presupuesto_eur:.0f} € · generado con {escape(engine)}</div>{chips}</div>"
    )


def _cost_label(a, prices: dict) -> str:
    """Tipo de coste de una actividad para mostrarlo sin engañar:
    'paid' si el plan le asigna coste; 'free' si alguna fuente dice que es gratis (coste 0);
    'source' si el plan la deja a 0 € pero la fuente sí da precio (se muestra el de la fuente);
    'unknown' si ninguna fuente publica precio."""
    if a.coste_estimado_eur > 0:
        return "paid"
    known = [prices.get(f) for f in a.fuentes if prices.get(f) is not None]
    if not known:
        return "unknown"
    return "free" if any(k == 0 for k in known) else "source"


def _source_price(a, prices: dict) -> float:
    return min(prices[f] for f in a.fuentes if prices.get(f) is not None)


def activities_cost(it: Itinerary) -> float:
    """Coste conocido = suma de las actividades (no el total que declara el modelo, que puede no cuadrar)."""
    return round(sum(a.coste_estimado_eur for a in it.all_activities()), 2)


def _kpi(icon: str, label: str, value: str, hint: str = "", extra: str = "") -> str:
    return (f'<div class="kpi"><div class="top"><span class="ic">{_icon(icon, 17)}</span><span class="l">{escape(label)}</span></div>'
            f'<div class="v">{value}</div>' + (f'<div class="h">{hint}</div>' if hint else "") + extra + "</div>")


def kpis(it: Itinerary, req, n_ok: int, n_checks: int, judge: float | None, prices: dict | None = None) -> str:
    prices = prices or {}
    cost, budget = activities_cost(it), req.presupuesto_eur
    pct = min(100, cost / budget * 100) if budget else 0
    acts = it.all_activities()
    n_src = len({f for a in acts for f in a.fuentes})
    kinds = [_cost_label(a, prices) for a in acts]
    free, unknown, paid = kinds.count("free"), kinds.count("unknown"), kinds.count("paid") + kinds.count("source")
    cost_hint = (f"Más {unknown} {'actividad' if unknown == 1 else 'actividades'} sin precio fijo" if unknown
                 else "Todas las actividades tienen precio o son gratuitas")
    bar = f'<div class="bar-bg"><div class="bar-fg{" over" if cost > budget else ""}" style="width:{pct:.0f}%"></div></div>'
    return (
        '<div class="kpis">'
        + _kpi("wallet", "Coste conocido", f"{cost:.0f} € <small>de {budget:.0f} €</small>", extra=bar + f'<div class="h">{cost_hint}</div>')
        + _kpi("pin", "Actividades", f"{len(acts)}", f"{paid} de pago · {_plural(free, 'gratuita', 'gratuitas')} · {unknown} sin precio fijo")
        + _kpi("shield", "Control de calidad", f"{n_ok}<small> / {n_checks}</small>", "comprobaciones superadas")
        + _kpi("star", "Nota del revisor IA", f"{judge:.1f}<small> / 5</small>" if judge is not None else "—", f"{n_src} fuentes citadas")
        + "</div>"
    )


def summary(it: Itinerary) -> str:
    return f'<div class="summary">{escape(it.resumen)}</div>'


# Fragmentos de espacios públicos sin entrada (mercados, barrios, playas, paseos). La app los carga al arrancar
# desde la base de conocimiento (metadato «acceso: libre») para mostrar «Acceso libre» en lugar de «Gratis».
FREE_ACCESS: set[str] = set()
# Nota de precio de los fragmentos sin precio fijo: «Según consumo» (restaurantes) o un rango citado en la fuente.
PRICE_NOTE: dict[str, str] = {}


def _price_note(a) -> str | None:
    return next((PRICE_NOTE[f] for f in a.fuentes if f in PRICE_NOTE), None)


def _free_text(a) -> str:
    return "Acceso libre" if any(f in FREE_ACCESS for f in a.fuentes) else "Gratis"


SLOT_HEX = {"mañana": "#EA580C", "tarde": "#2563EB", "noche": "#6D28D9"}


def day_unknown(day, prices: dict | None) -> int:
    return sum(1 for a in day.actividades if _cost_label(a, prices or {}) == "unknown")


def day_head(day, prices: dict | None = None, coords: dict | None = None) -> str:
    total = sum(a.coste_estimado_eur for a in day.actividades)
    unknown = day_unknown(day, prices)
    extra = f" + {unknown} sin precio fijo" if unknown else ""
    legs = [x for x in day_legs(day, coords or {}) if x is not None]
    route = (f'<div class="day-route">{mi("straighten")} Recorrido aproximado: {format_distance(sum(legs))} en línea recta</div>'
             if legs else "")
    return (f'<div class="day-head"><div class="day-title">{escape(day.titulo)}</div>'
            f'<div class="day-cost">Coste conocido <b>{total:.0f} €</b>{extra}</div></div>{route}')


def leg(km: float | None) -> str:
    """Separador entre dos actividades seguidas con la distancia en línea recta (nada si falta una ubicación)."""
    if km is None:
        return ""
    return f'<div class="leg">{mi("more_vert")} {format_distance(km)} en línea recta hasta la siguiente</div>'



def activity_card(n: int, a, prices: dict | None, selected: bool, loc: dict | None, place: str = "") -> str:
    """Tarjeta de una actividad. El número y la franja usan el mismo color que su punto en el mapa."""
    prices = prices or {}
    slot = SLOT_CLASS.get(a.franja, "tarde")
    tags = "".join(f'<span class="tag">{mi(INTEREST_MI.get(i, "label"))} {escape(INTERESES.get(i, i))}</span>' for i in a.intereses)
    srcs = "".join(f'<span class="src" title="Fragmento de la base de conocimiento">{escape(f)}</span>' for f in a.fuentes) \
        or '<span class="src">sin fuente</span>'
    kind = _cost_label(a, prices)
    # Solo se construye la etiqueta del tipo que corresponde (el precio de la fuente no existe en los demás casos)
    if kind == "free":
        free_title = ("Espacio público sin entrada; las compras o consumiciones van aparte" if _free_text(a) == "Acceso libre"
                      else "La fuente indica que es gratuito")
        cost = f'<div class="cost free" title="{free_title}">{_free_text(a)}</div>'
    elif kind == "unknown":
        note = _price_note(a)
        cost = (f'<div class="cost unknown" title="Precio orientativo de la guía; no se suma al coste conocido.">'
                f'{mi("payments")} {escape(note)}</div>') if note else (
                f'<div class="cost unknown" title="La guía no publica el precio: consúltalo en el lugar. No se suma al coste conocido.">'
                f'{mi("info")} Precio a consultar</div>')
    elif kind == "source":
        cost = (f'<div class="cost" title="El plan no lo ha sumado al coste, pero la fuente publica este precio">'
                f'{_source_price(a, prices):.0f} € <small>según la fuente</small></div>')
    else:
        cost = f'<div class="cost">{a.coste_estimado_eur:.0f} €</div>'
    if loc is None:  # sin coordenadas fiables: se ofrece buscarlo por nombre en lugar de situarlo a ciegas
        query = f"{a.nombre}, {place}" if place else a.nombre
        locate = (f'<div class="locate"><a class="go" href="{escape(search_url(query))}" target="_blank" rel="noopener noreferrer" '
                  f'title="No tenemos su ubicación exacta: abre una búsqueda por nombre">{mi("search")} Buscar en Google Maps</a></div>')
    else:
        state = (f'<span>{mi("my_location")} Marcado en el mapa</span>' if selected
                 else f'<span>{mi("location_on")} Ver en el mapa</span>')
        go = (f'<a class="go" href="{escape(directions_url(loc))}" target="_blank" rel="noopener noreferrer" '
              f'title="Abre Google Maps con la ruta desde tu ubicación">{mi("directions")} Cómo llegar</a>')
        info = ""
        if _price_note(a) == "Según consumo":
            query = f"{a.nombre}, {place}" if place else a.nombre
            info = (f'<a class="go" href="{escape(search_url(query))}" target="_blank" rel="noopener noreferrer" '
                    f'title="Abre la ficha del local en Google Maps: rango de precios, reseñas y horario">{mi("reviews")} Precios y reseñas</a>')
        locate = f'<div class="locate">{state}{go}{info}</div>'
    return (
        f'<div class="act"><div class="card{" sel" if selected else ""}"><div>'
        f'<div class="act-top"><span class="slot {slot}">{mi(SLOT_MI.get(a.franja, "schedule"))} {SLOT_LABEL.get(a.franja, escape(a.franja))}</span></div>'
        f'<div class="act-name"><span class="num {slot}">{n}</span>{escape(a.nombre)}</div>'
        f'<div class="act-desc">{escape(a.descripcion)}</div>{tags}{srcs}{locate}</div>{cost}</div></div>'
    )


def map_legend() -> str:
    return ('<div class="legend">' + "".join(f'<span><i style="background:{SLOT_HEX[k]}"></i>{SLOT_LABEL[k]}</span>' for k in SLOT_HEX)
            + "</div>")


def recap(dest_name: str, dias: int, presupuesto: float, ritmo: str, intereses: list[str], restricciones: list[str]) -> str:
    """Resumen de lo elegido justo antes de crear el itinerario."""
    items = [f'<span class="dest">{mi("location_on")} {escape(dest_name)}</span>',
             f'<span>{mi("calendar_month")} {dias} {"día" if dias == 1 else "días"}</span>',
             f'<span>{mi("account_balance_wallet")} {presupuesto:.0f} €</span>',
             f'<span>{mi("speed")} Ritmo {escape(ritmo or "equilibrado")}</span>']
    items += [f'<span>{mi(INTEREST_MI.get(i, "label"))} {escape(INTERESES.get(i, i))}</span>' for i in intereses]
    items += [f'<span>{mi(RESTRICTION_MI.get(r, "info"))} {escape(RESTRICCIONES.get(r, r).split(" (")[0])}</span>' for r in restricciones]
    return f'<div class="recap">{"".join(items)}</div>'


def panel_head(icon: str, title: str, sub: str) -> str:
    return f'<div class="panel-head">{mi(icon)} {escape(title)}</div><div class="panel-sub">{escape(sub)}</div>'


def cost_panel(it: Itinerary, prices: dict | None = None) -> str:
    totals = [(d.dia, sum(a.coste_estimado_eur for a in d.actividades)) for d in it.dias]
    top = max((t for _, t in totals), default=0) or 1
    bars = "".join(
        f'<div class="cbar"><span>Día {d}</span><div class="track"><div class="fill" style="width:{t / top * 100:.0f}%"></div></div>'
        f'<span class="val">{t:.0f} €</span></div>'
        for d, t in totals
    )
    unknown = sum(day_unknown(d, prices) for d in it.dias)
    foot = (f'<div class="panel-foot">Solo suma precios publicados: {unknown} '
            f'{"actividad no tiene" if unknown == 1 else "actividades no tienen"} precio fijo (según consumo, rango o a consultar).</div>' if unknown else "")
    return f'<div class="panel"><h4>Gasto conocido por día</h4>{bars}{foot}</div>'


def note(kind: str, title: str, items: list[str]) -> str:
    if not items:
        return ""
    lis = "".join(f"<li>{escape(i)}</li>" for i in items)
    return f'<div class="note {kind}"><b>{escape(title)}</b><ul>{lis}</ul></div>'


def _plural(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def traffic(n_ok: int, n_warn: int, n_err: int) -> str:
    return (
        f'<div class="traffic"><span class="t-ok">{mi("check_circle")} {_plural(n_ok, "correcta", "correctas")}</span>'
        f'<span class="t-warn">{mi("error")} {_plural(n_warn, "aviso", "avisos")}</span>'
        f'<span class="t-err">{mi("cancel")} {_plural(n_err, "error", "errores")}</span></div>'
    )


def status_row(ok: bool, label: str) -> str:
    return f'<div class="status-row"><span class="dot {"ok" if ok else "ko"}"></span>{escape(label)}</div>'


def analysis_banner(text: str) -> str:
    return f'<div class="analysis-banner">{_icon("book", 18)}<span>{escape(text)}</span></div>'


def footer() -> str:
    return (f'<div class="footer">{BRAND} · prototipo académico (IEP · Generative AI, Unidad 1) · '
            "Contenido de destinos basado en Wikivoyage (CC BY-SA 4.0) · Precios orientativos</div>")


def map_note(n_total: int, n_missing: int, sources: set[str]) -> str:
    src = " y ".join(sorted(("© colaboradores de OpenStreetMap" if x == "OpenStreetMap" else x) for x in sources)) or "—"
    miss = (f" · {n_missing} {'lugar' if n_missing == 1 else 'lugares'} sin ubicación exacta: "
            f"{'búscalo' if n_missing == 1 else 'búscalos'} por nombre desde su tarjeta") if n_missing else ""
    return f'<div class="map-note">Ubicaciones: {escape(src)}{escape(miss)}</div>'


def map_focus_note(text: str) -> str:
    return f'<div class="map-note focus">{escape(text)}</div>'


# ------------------------------------------------------------------ exportación
def _cost_text(a, prices: dict) -> str:
    kind = _cost_label(a, prices)
    if kind == "source":
        return f"{_source_price(a, prices):.0f} € según la fuente"
    return {"free": _free_text(a), "unknown": _price_note(a) or "Precio a consultar"}.get(kind, f"{a.coste_estimado_eur:.0f} €")


def _cost_line(it: Itinerary, prices: dict) -> str:
    unknown = sum(day_unknown(d, prices) for d in it.dias)
    tail = f" (más {unknown} {'actividad' if unknown == 1 else 'actividades'} sin precio fijo)" if unknown else ""
    return f"Coste conocido: {activities_cost(it):.0f} €{tail}"


def export_markdown(it: Itinerary, req, prices: dict | None = None, coords: dict | None = None) -> str:
    prices, coords = prices or {}, coords or {}
    lines = [f"# {it.destino}", "", f"{req.dias} días · ritmo {req.ritmo} · presupuesto en destino {req.presupuesto_eur:.0f} €", "",
             it.resumen, ""]
    for d in it.dias:
        lines += [f"## Día {d.dia}: {d.titulo}", ""]
        for a in d.actividades:
            coste = _cost_text(a, prices).lower()
            loc = location_for(a, coords)
            route = f" [Cómo llegar]({directions_url(loc)})" if loc else f" [Buscar en Google Maps]({search_url(a.nombre + ', ' + it.destino)})"
            lines.append(f"- **{a.franja.capitalize()} · {a.nombre}** ({coste}). {a.descripcion} _Fuentes: {', '.join(a.fuentes) or '—'}_{route}")
        lines.append("")
    lines += [f"**{_cost_line(it, prices)}**", ""]
    if it.consejos:
        lines += ["## Consejos", ""] + [f"- {c}" for c in it.consejos] + [""]
    if it.advertencias:
        lines += ["## Advertencias", ""] + [f"- {c}" for c in it.advertencias] + [""]
    lines.append(f"_Generado con {BRAND} el {datetime.now():%d/%m/%Y}. Contenido de destinos basado en Wikivoyage (CC BY-SA 4.0); precios orientativos._")
    return "\n".join(lines)


def export_html(it: Itinerary, req, prices: dict | None = None, coords: dict | None = None) -> str:
    prices, coords = prices or {}, coords or {}

    def route(a) -> str:
        loc = location_for(a, coords)
        if loc:
            return f" · <a href='{escape(directions_url(loc))}'>Cómo llegar</a>"
        return f" · <a href='{escape(search_url(a.nombre + ', ' + it.destino))}'>Buscar en Google Maps</a>"

    days = ""
    for d in it.dias:
        acts = "".join(
            f"<tr><td class='f'>{escape(a.franja.capitalize())}</td><td><b>{escape(a.nombre)}</b><br>{escape(a.descripcion)}"
            f"<br><span class='s'>Fuentes: {escape(', '.join(a.fuentes) or '—')}{route(a)}</span></td>"
            f"<td class='c'>{escape(_cost_text(a, prices))}</td></tr>"
            for a in d.actividades
        )
        days += f"<h2>Día {d.dia} · {escape(d.titulo)}</h2><table>{acts}</table>"
    lists = ""
    for title, items in (("Consejos", it.consejos), ("Advertencias", it.advertencias)):
        if items:
            lists += f"<h2>{title}</h2><ul>" + "".join(f"<li>{escape(i)}</li>" for i in items) + "</ul>"
    return (
        "<!DOCTYPE html><html lang='es'><head><meta charset='utf-8'>"
        f"<title>{escape(it.destino)} · {BRAND}</title><style>"
        "body{font-family:Segoe UI,Arial,sans-serif;color:#0F172A;max-width:820px;margin:2rem auto;padding:0 1rem;line-height:1.45}"
        "h1{color:#0F766E;margin-bottom:.2rem}h2{border-bottom:2px solid #CCFBF1;padding-bottom:.2rem;margin-top:1.6rem}"
        "table{width:100%;border-collapse:collapse}td{border-top:1px solid #E2E8F0;padding:.5rem;vertical-align:top}"
        "td.f{width:80px;color:#0F766E;font-weight:700}td.c{width:90px;text-align:right;font-weight:700}"
        ".s{color:#64748B;font-size:.85em}.meta{color:#475569}.foot{color:#94A3B8;font-size:.8em;margin-top:2rem}"
        "@media print{body{margin:0}}</style></head><body>"
        f"<h1>{escape(it.destino)}</h1><div class='meta'>{req.dias} días · ritmo {escape(req.ritmo)} · "
        f"presupuesto en destino {req.presupuesto_eur:.0f} € · {escape(_cost_line(it, prices).lower())}</div>"
        f"<p>{escape(it.resumen)}</p>{days}{lists}"
        f"<p class='foot'>Generado con {BRAND} el {datetime.now():%d/%m/%Y}. Contenido de destinos basado en Wikivoyage "
        "(CC BY-SA 4.0); precios orientativos, compruébalos antes de viajar. Para guardarlo en PDF, usa Imprimir → Guardar como PDF.</p>"
        "</body></html>"
    )
