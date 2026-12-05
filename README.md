# Planificador de viajes personalizado mediante LLM customization (MVP)

Prototipo de la Unidad 1 de Generative AI (IEP). Genera itinerarios para **Valencia, Medellín, Río de Janeiro y Kioto** combinando un LLM preentrenado (Gemini), prompting estructurado, RAG híbrido sobre una base de conocimiento local, filtros de calidad, un juez LLM, best-of-n y un bucle de feedback. El fine-tuning con LoRA se ejecuta aparte, en Colab.

## Evidencias del caso práctico

- **Demo publicada (Streamlit Community Cloud):** https://itinera-planificador-viajes.streamlit.app/. Pide usuario y contraseña (las credenciales para la evaluación están en la memoria). Usa la capa gratuita de Gemini; si se ha agotado la cuota diaria, las capturas muestran ejecuciones reales completas. Si la app lleva tiempo sin uso, Streamlit la pone en reposo: basta con pulsar "Yes, get this app back up!" y esperar unos minutos.
- **Capturas de las pruebas (4 y 5/12/2026):** carpeta [`evidencias/capturas/`](evidencias/capturas/). El prefijo indica la prueba:

| Prefijo | Qué muestra |
|---|---|
| P0 | 28 pruebas automáticas (`pytest`) y comprobación del entorno (`check_setup.py`) |
| P1 | Medellín: formulario, itinerario con mapa, control de calidad, candidatos, fragmentos RAG, prompt, llamadas al LLM y documento descargable |
| P2 | Río con movilidad reducida y dieta vegetariana: itinerario, restricciones y fragmentos recuperados |
| P3 | Ajuste del itinerario (versión 2), valoración, aprendizaje de preferencias y su uso en el prompt de un viaje nuevo |
| P4 | Fine-tuning: GPU, dataset, parámetros y curvas en Colab (P4_01–P4_04) y comparativa base frente a LoRA en la app |
| P5 | Itinerario generado con el modelo ajustado en local (CPU) y su control de calidad |
| P6 | Base de conocimiento (recuperación híbrida) y estado del sistema |
| P7 | La demo en Streamlit Community Cloud: itinerario generado, pantalla de acceso y tema oscuro en el móvil |
| P8 | Medellín, 7 días: control de calidad con dos avisos, reparación real de un candidato, selección de candidatos y los 12 fragmentos recuperados (límite de la base en viajes largos) |

- **Registro de ejecuciones reales:** `data/logs/ejecuciones.jsonl` (de aquí salen las cifras de la memoria).
- **Resultados del fine-tuning:** `finetuning/resultados/`.

La clave de la API de Gemini no está en el repositorio. Para ejecutar la aplicación, crea una gratuita en Google AI Studio y ponla en un fichero `.env` a partir de `.env.example`.

## Estructura

```
planificador-viajes-llm/
├── app.py                         Interfaz Streamlit (R1, R8): «Planificar viaje» + «Modo análisis» (5 páginas)
├── assets/logo.svg                Logotipo de la aplicación (Itinera)
├── .streamlit/config.toml         Tema visual de la interfaz
├── requirements.txt / .env.example
├── src/
│   ├── config.py                  Lectura de .env y rutas
│   ├── schemas.py                 Petición e itinerario (Pydantic), esquema JSON
│   ├── llm_client.py              Cliente Gemini (R2): modo JSON, reintentos, tokens
│   ├── prompts.py                 Construcción de prompts (R3)
│   ├── rag.py                     Corpus + recuperación híbrida BM25 + embeddings (R4)
│   ├── quality.py                 Filtros deterministas de calidad y sesgo (R7)
│   ├── planner.py                 Orquestación: RAG → n candidatos → reparación → juez → selección
│   ├── feedback.py                Valoraciones, pesos de preferencia, pares de preferencia (R6)
│   ├── geo.py                     Coordenadas, distancias en línea recta y enlaces «Cómo llegar»
│   └── ui.py                      Estilos y componentes visuales (texto del LLM siempre escapado)
├── prompts/                       system, generate, modify, repair, judge, ejemplo few-shot
├── data/knowledge_base/<destino>/ wikivoyage.md + wikivoyage_practico.md (fragmentos reales de Wikivoyage, CC BY-SA 4.0)
├── data/wikivoyage_raw/           wikitexto original descargado, manifiesto de revisiones y listados extraídos
├── finetuning/
│   ├── build_dataset.py           Genera el dataset JSONL validado (R5)
│   ├── dataset/                   train (96) / val (12) / test (12) + estadisticas.json
│   ├── colab_bundle.zip           Lo que se sube a Colab
│   └── finetune_lora_colab.ipynb  Entrenamiento LoRA + comparativa base vs ajustado
├── scripts/check_setup.py         Comprobación de clave, modelos e índice
└── tests/test_offline.py          28 pruebas sin API (incluye flujo completo con LLM simulado)
```

## Instalación en Windows 11 con Anaconda

Abre **Anaconda Prompt** y ejecuta:

```bat
conda create -n viajes-llm python=3.11 -y
conda activate viajes-llm
cd C:\ruta\a\planificador-viajes-llm
pip install -r requirements.txt
```

Se usa Python 3.11 porque todas las dependencias (sobre todo `torch`, que instala `sentence-transformers`) tienen ruedas estables para esa versión en Windows. La primera instalación descarga unos cientos de MB.

## Configurar la API key

```bat
copy .env.example .env
notepad .env
```

Sustituye `pega_aqui_tu_api_key` por tu clave de Google AI Studio en la línea `GEMINI_API_KEY=`. El código lee **solo** `GEMINI_API_KEY` y se la pasa al cliente de forma explícita. Si tienes también `GOOGLE_API_KEY` como variable del sistema, no interfiere. El `.env` está en `.gitignore`: no lo adjuntes en la entrega.

## Comprobar y arrancar

```bat
python -m pytest -q
python scripts\check_setup.py
streamlit run app.py
```

1. `pytest` debe terminar con `28 passed`. No usa la API.
2. `check_setup.py` confirma la clave, lista los modelos *flash* disponibles para tu cuenta y hace una llamada de prueba. La primera vez también descarga el modelo de embeddings (~470 MB) y construye el índice. Si `GEMINI_MODEL` o `GEMINI_JUDGE_MODEL` no aparecen como disponibles, cámbialos en `.env` por uno de la lista.
3. `streamlit run` abre la app en `http://localhost:8501`.

## Consumo de la API gratuita

Si el modelo principal responde 503 (saturado) o 429 (sin cuota), el cliente reintenta y después pasa solo a los modelos de `GEMINI_FALLBACK_MODELS`. En la tabla "Llamadas al LLM" de la app se ve qué modelo respondió cada vez.

**Cuota gratuita:** en el nivel gratuito cada modelo tiene unas 5 peticiones por minuto y 20 al día (consúltalo en AI Studio > Uso). La cuota diaria se reinicia a medianoche del Pacífico (las 9:00 en Madrid). Por eso el generador y el juez usan modelos distintos: cada uno consume su propia cuota.

**Velocidad:** los candidatos y las evaluaciones del juez se piden en paralelo, y el nivel de razonamiento del modelo se fija en `low` (`GEMINI_THINKING_LEVEL`). Si un modelo no admite ese ajuste, el cliente repite la llamada sin él de forma automática.

Cada itinerario hace unas **4 llamadas**: 2 candidatos y 2 evaluaciones del juez, más 1 por cada reparación. Una modificación hace unas 2. Si aparece el aviso de límite (429), espera un minuto o pon `N_CANDIDATES=1` en `.env`.

## Fine-tuning (Colab)

1. Si cambias la base de conocimiento, regenera el dataset con `python finetuning\build_dataset.py`. El que se entrega ya está generado.
2. Abre `finetuning/finetune_lora_colab.ipynb` en Colab y elige un entorno con GPU.
3. Ejecuta las celdas en orden y, cuando lo pida la celda 3, sube `finetuning/colab_bundle.zip`.
4. Al final se descarga `resultados_finetuning.zip`, con las curvas, la comparativa, las salidas de test y el adaptador LoRA.
5. Descomprime su contenido en `finetuning/resultados/` y recarga la app: la página **Modo análisis → Fine-tuning (LoRA)** mostrará la comparativa, las gráficas y las salidas lado a lado.

## Evidencias que se generan solas

- `data/logs/ejecuciones.jsonl`: cada planificación o modificación con fragmentos usados, candidatos, puntuaciones, checks, juez, latencias y tokens.
- `data/feedback/valoraciones.jsonl`, `pesos_preferencias.json` y `pares_preferencia.jsonl`.

## Limitaciones declaradas

- La base de conocimiento son 92 fragmentos reales de Wikivoyage (unos veinte lugares por destino) y el recuperador entrega 12 por petición. En viajes largos el plan repite actividades (prueba de siete días, capturas P8). 23 actividades no tienen precio fijo: se muestran como "según consumo", rango o "precio a consultar", nunca con un precio inventado.
- Los filtros de restricciones y sesgo combinan etiquetas de la fuente, que son fiables, con palabras clave, que son heurísticas y pueden dar falsos positivos (por eso solo generan avisos).
- R6 se implementa como bucle de feedback inspirado en RL, no como RLHF: no se modifican los pesos de Gemini.
- El modelo ajustado (Qwen2.5-1.5B + LoRA) es una alternativa experimental: en CPU es lento y menos fiable que Gemini. Su mejora se mide frente a su propia versión base en el notebook.
- El dataset de ajuste se generó con reglas a partir de la base real, no con peticiones de viajeros reales.
- El plan no se guarda entre sesiones y la demo depende de la cuota gratuita de Gemini.

## Motor local con el modelo ajustado (opcional)

La app puede generar itinerarios con el modelo ajustado en Colab (Qwen2.5-1.5B + LoRA) en lugar de con Gemini, usando el mismo RAG y los mismos filtros de calidad. Funciona en CPU (unos 6 GB de RAM).

1. Instala las librerías adicionales: `pip install -r requirements.txt`.
2. Comprueba que existe `finetuning\resultados\lora-planificador-viajes\adapter_model.safetensors`. Los pesos del adaptador (85,3 MB) y `tokenizer.json` no se incluyen en la entrega por tamaño: se obtienen ejecutando `finetuning/finetune_lora_colab.ipynb` en Colab y copiando la carpeta `lora-planificador-viajes` del zip de resultados. Las métricas y salidas de esa ejecución sí están en `finetuning/resultados/`.
3. Prueba primero fuera de la app: `python scripts\probar_modelo_local.py`. La primera vez descarga unos 3 GB y después muestra el tiempo de generación y el control de calidad.
4. En la app, abre «Opciones avanzadas» en el formulario y elige el motor «Modelo ajustado». Genera un único candidato y tarda varios minutos. Las modificaciones posteriores se hacen con Gemini.



## Fuentes y licencia de la base de conocimiento

La base de conocimiento contiene solo fragmentos de fuentes reales:

- `wikivoyage.md`: lugares (qué ver, hacer, comer, beber y comprar) y `wikivoyage_practico.md`: transporte, seguridad, clima y orientación. Traducidos y resumidos al español a partir de Wikivoyage en inglés (artículos de Valencia, Medellín, Rio de Janeiro y Kyoto, y distritos de los dos últimos). Cada fragmento indica su artículo de origen y cada documento, las revisiones usadas. Contenido © colaboradores de Wikivoyage, licencia [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); estos ficheros derivados se distribuyen bajo la misma licencia.
- Precios en tres capas: el de Wikivoyage; el verificado en otra web en diciembre de 2026 cuando el de Wikivoyage faltaba o estaba desactualizado (se cita la web y la fecha en el propio fragmento); o ninguno. Si no hay precio, el fragmento lo dice y la comprobación «Precios con fuente» avisa cuando el modelo pone un coste que no sale de ninguna fuente. Conversión a euros con un tipo aproximado (1 € ≈ 4.000 COP, 6 BRL, 180 JPY).
- Las etiquetas de interés y restricción las añadió el autor.

Para reproducir la extracción: `python scripts\descargar_wikivoyage.py` (descarga, necesita Internet) y `python scripts\extraer_listados_wikivoyage.py` (extrae los listados a `data/wikivoyage_raw/listados.json`). La selección y traducción de los fragmentos se hizo a partir de ese fichero.

## Despliegue en Streamlit Community Cloud

La demo se publica desde este repositorio en Streamlit Community Cloud (gratuito):

1. En share.streamlit.io, «Create app» → repositorio `celes-costa/planificador-viajes-llm`, rama `main`, archivo `app.py`. En «Advanced settings», Python 3.11.
2. En «Secrets» se pegan los parámetros (nunca en el repositorio; `.streamlit/secrets.toml` está en `.gitignore`):
   ```toml
   GEMINI_API_KEY = "tu clave de Google AI Studio"
   DEMO_PUBLICA = "1"
   APP_USER = "usuario de ejemplo"
   APP_PASSWORD = "contraseña de ejemplo"
   ```
3. Con `DEMO_PUBLICA = "1"` la app avisa de que usa la capa gratuita de Gemini (pocas peticiones al día) y de que las valoraciones no se conservan si la app se reinicia.
4. Con `APP_USER` y `APP_PASSWORD` la demo muestra una pantalla de acceso, para que solo la use quien tenga las credenciales y nadie más gaste la cuota gratuita. Las credenciales reales están solo en los secretos de la app; en local, si no se definen, no se pide acceso.

En la nube el motor local (LoRA) aparece desactivado, porque los pesos del adaptador no se suben al repositorio; la app usa solo Gemini. La primera carga descarga el modelo de embeddings y tarda algo más. Si el servidor se quedara sin memoria, `EMBEDDING_MODEL = ""` en los secretos deja la recuperación solo con BM25.

## Mapa y coordenadas

El mapa de cada día usa `data/knowledge_base/coordenadas.json` (78 de los 80 lugares). Las coordenadas salen, por este orden, de:

1. Las fichas de Wikivoyage (`python scripts\extraer_coordenadas_wikivoyage.py`; las correspondencias que no coinciden por nombre están revisadas a mano en `scripts/coordenadas_manual.json`).
2. OpenStreetMap, mediante Nominatim, para los lugares que Wikivoyage no ubica (`python scripts\geocodificar_osm.py`, necesita Internet). Cada resultado se limita a un radio alrededor de la ciudad y se revisó a mano; los dos que apuntaban a otro lugar (Jardí del Túria y Aprazível) se descartan ahí y se buscan con consultas más precisas y comprobaciones en `python scripts\ubicaciones_revisadas_osm.py`.

Los lugares sin coordenadas fiables no se dibujan: el mapa indica cuántos faltan. Con esas coordenadas, la app muestra la distancia en línea recta entre actividades seguidas (orientativa, no es el recorrido real) y un enlace «Cómo llegar» que abre Google Maps con la ruta hasta cada lugar. Datos de mapas © colaboradores de OpenStreetMap (licencia ODbL).

## Precios y acceso libre

El precio de cada fragmento sale del texto de Wikivoyage (metadato `coste`). Diez fragmentos de espacios públicos sin entrada (mercados, barrios, playas y paseos) están anotados a mano con `coste: 0 | acceso: libre`: la app los muestra como «Acceso libre» y avisa de que las compras o consumiciones van aparte. Diez restaurantes y zonas de restauración llevan `precio: consumo` («Según consumo», con un enlace a su ficha de Google Maps para ver precios y reseñas), y dos fragmentos llevan el rango que cita su propio texto (`rango:`). El resto de lugares sin precio en la fuente se muestran como «Precio a consultar». Nada de esto se suma al coste conocido y nunca se estima un precio. Estas anotaciones son posteriores al entrenamiento del LoRA: el modelo local y `build_dataset.py` usan la base tal como era entonces (`training_view` en `src/rag.py`), así que el dataset publicado se regenera idéntico.

## Dataset de fine-tuning

`python finetuning\build_dataset.py` compone 120 ejemplos (96/12/12) por reglas a partir de la base de conocimiento real: cada respuesta usa solo fragmentos recuperados, cita sus IDs, respeta días, presupuesto y restricciones, y si un lugar no tiene precio en la fuente lo dice en lugar de inventarlo. Todos los ejemplos se validan con los filtros de la app. La destilación con Gemini se probó y se descartó (ver `finetuning/descartado_destilacion/LEEME.md`).
