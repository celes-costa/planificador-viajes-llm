"""RAG: carga de la base de conocimiento local y recuperación híbrida (BM25 + embeddings).

Componentes (siguiendo la arquitectura recuperador -> lector -> generador):
- Recuperador: HybridRetriever combina recuperación dispersa (BM25) y densa
  (embeddings multilingües de sentence-transformers) con una suma ponderada.
- Lector: build_context() selecciona y formatea los fragmentos con su ID.
- Generador: el LLM (ver planner.py), que debe citar esos IDs.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .schemas import DESTINOS, INTERESES, RESTRICCIONES, TravelRequest

# Etiquetas que se excluyen del contexto según la restricción declarada
RESTRICTION_EXCLUDE = {
    "movilidad_reducida": {"esfuerzo_alto"},
    "vegetariano": {"carne_protagonista"},
    "con_ninos": {"no_ninos"},
    "sin_alcohol": {"alcohol"},
}
DEST_CODES = {"valencia": "VLC", "medellin": "MDE", "rio": "RIO", "kioto": "KIO"}

_META_RE = re.compile(r"<!--\s*(.*?)\s*-->")
_STOPWORDS = set(
    """a al algo algunas algunos ante antes como con contra cual cuando de del desde donde durante
    e el ella ellas ellos en entre era es esta este esto estos fue ha han hasta hay la las le les lo
    los mas me mi muy no nos o os para pero por que se ser si sin sobre su sus tambien te tiene
    tu un una unas uno unos y ya the of and to""".split()
)


@dataclass
class Chunk:
    id: str
    destino: str
    doc: str
    titulo: str
    texto: str
    tags: list[str] = field(default_factory=list)
    coste: float | None = None
    franja: str | None = None
    acceso: str | None = None  # «libre»: espacio público sin entrada (anotación manual, ver README)
    precio_nota: str | None = None  # «Según consumo» o rango citado en el texto; no se suma al total

    @property
    def full_text(self) -> str:
        return f"{self.titulo}. {self.texto}"


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    bm25: float
    dense: float
    query: str


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9ñ]+", normalize(text)) if t not in _STOPWORDS and len(t) > 1]


def _parse_meta(comment: str) -> dict[str, str]:
    meta = {}
    for part in comment.split("|"):
        if ":" in part:
            k, v = part.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta


def parse_markdown(path: Path, destino: str) -> list[Chunk]:
    """Divide un documento en fragmentos por cada encabezado '## ' y lee sus metadatos."""
    text = path.read_text(encoding="utf-8")
    header_meta = {}
    m = _META_RE.search(text.split("## ", 1)[0])
    if m:
        header_meta = _parse_meta(m.group(1))
    doc_code = header_meta.get("doc", path.stem.upper()[:4])
    chunks: list[Chunk] = []
    sections = re.split(r"^## ", text, flags=re.MULTILINE)[1:]
    for n, sec in enumerate(sections, start=1):
        lines = sec.strip().splitlines()
        titulo = lines[0].strip()
        body_lines, meta = [], {}
        for ln in lines[1:]:
            mm = _META_RE.fullmatch(ln.strip())
            if mm:
                meta = _parse_meta(mm.group(1))
            elif ln.strip():
                body_lines.append(ln.strip())
        tags = [t.strip() for t in meta.get("tags", "").split(",") if t.strip()]
        coste = float(meta["coste"]) if meta.get("coste") not in (None, "") else None
        chunks.append(
            Chunk(
                id=f"{DEST_CODES[destino]}-{doc_code}-{n:02d}",
                destino=destino,
                doc=doc_code,
                titulo=titulo,
                texto=" ".join(body_lines),
                tags=tags,
                coste=coste,
                franja=meta.get("franja"),
                acceso=meta.get("acceso"),
                precio_nota="Según consumo" if meta.get("precio") == "consumo" else (meta.get("rango") or None),
            )
        )
    return chunks


def load_corpus(kb_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for destino in DESTINOS:
        folder = kb_dir / destino
        if not folder.exists():
            continue
        for md in sorted(folder.glob("*.md")):
            chunks.extend(parse_markdown(md, destino))
    if not chunks:
        raise FileNotFoundError(f"No se encontraron documentos en {kb_dir}")
    return chunks


class HybridRetriever:
    """Recuperación híbrida con filtro por destino.

    score = alpha * similitud_coseno(embeddings) + (1 - alpha) * BM25 normalizado
    Si sentence-transformers no está disponible (o use_dense=False) funciona solo con BM25.
    """

    def __init__(
        self,
        chunks: list[Chunk],
        embed_model: str | None = None,
        cache_dir: Path | None = None,
        alpha: float = 0.5,
        use_dense: bool = True,
    ):
        self.chunks = chunks
        self.by_id = {c.id: c for c in chunks}
        self.alpha = alpha
        self._bm25 = BM25Okapi([tokenize(c.full_text + " " + " ".join(c.tags)) for c in chunks])
        self._encoder = None
        self._emb: np.ndarray | None = None
        self.mode = "solo BM25"
        if use_dense and embed_model:
            try:
                self._init_dense(embed_model, cache_dir)
                self.mode = f"híbrido (BM25 + {embed_model.split('/')[-1]})"
            except Exception as exc:  # noqa: BLE001 - se informa del motivo en la interfaz
                self.mode = f"solo BM25 (embeddings no disponibles: {type(exc).__name__})"
                self.alpha = 0.0
        else:
            self.alpha = 0.0

    def _init_dense(self, model_name: str, cache_dir: Path | None) -> None:
        from sentence_transformers import SentenceTransformer

        self._encoder = SentenceTransformer(model_name)
        texts = [c.full_text for c in self.chunks]
        digest = hashlib.sha1(("\n".join(texts) + model_name).encode("utf-8")).hexdigest()[:16]
        cache_file = (cache_dir / f"emb_{digest}.npy") if cache_dir else None
        if cache_file and cache_file.exists():
            self._emb = np.load(cache_file)
        else:
            self._emb = self._encoder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            if cache_file:
                np.save(cache_file, self._emb)

    def search(
        self,
        query: str,
        destino: str | None = None,
        k: int = 6,
        boost_tags: set[str] | None = None,
        exclude_tags: set[str] | None = None,
        boost: float = 0.25,
    ) -> list[RetrievedChunk]:
        """Búsqueda híbrida con filtrado por metadatos.

        boost_tags: suma 'boost' si el fragmento tiene alguna de esas etiquetas (p. ej. el interés).
        exclude_tags: descarta fragmentos con etiquetas incompatibles con las restricciones.
        """
        exclude_tags = exclude_tags or set()
        idx = [
            i
            for i, c in enumerate(self.chunks)
            if (destino is None or c.destino == destino) and not (exclude_tags & set(c.tags))
        ]
        if not idx:
            return []
        bm25_all = self._bm25.get_scores(tokenize(query))
        bm25 = np.array([bm25_all[i] for i in idx], dtype=float)
        bm25_n = bm25 / bm25.max() if bm25.max() > 0 else bm25
        if self._encoder is not None and self.alpha > 0:
            q = self._encoder.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
            dense = np.clip(self._emb[idx] @ q, 0, 1)
        else:
            dense = np.zeros(len(idx))
        score = self.alpha * dense + (1 - self.alpha) * bm25_n
        if boost_tags:
            score = score + boost * np.array([bool(boost_tags & set(self.chunks[i].tags)) for i in idx], dtype=float)
        order = np.argsort(-score)[:k]
        return [
            RetrievedChunk(self.chunks[idx[o]], float(score[o]), float(bm25_n[o]), float(dense[o]), query)
            for o in order
        ]

    def retrieve_for_request(
        self,
        req: TravelRequest,
        k_total: int = 12,
        extra_queries: list[str] | None = None,
        learned_interests: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Multi-consulta: una por interés + restricciones + información práctica + notas.

        Lanzar una consulta por interés evita que un interés dominante acapare el
        contexto y garantiza diversidad en los fragmentos recuperados.
        """
        restr = " ".join(RESTRICCIONES[r] for r in req.restricciones if r in RESTRICCIONES)
        # Filtrado previo por metadatos: fuera los fragmentos incompatibles con las restricciones.
        exclude = set().union(*(RESTRICTION_EXCLUDE.get(r, set()) for r in req.restricciones)) if req.restricciones else set()
        per_interest = max(4, -(-int(1.5 * k_total) // max(1, len(req.intereses))))
        queries: list[tuple[str, int, set[str] | None]] = []
        for interest in req.intereses:
            queries.append((f"{INTERESES.get(interest, interest)} {interest} {restr}", per_interest, {interest}))
        for interest in learned_interests or []:
            if interest not in req.intereses:
                queries.append((f"{INTERESES.get(interest, interest)} {interest}", 2, {interest}))
        queries.append(("información práctica transporte clima presupuesto seguridad accesibilidad", 3, {"practico"}))
        if req.notas.strip():
            queries.append((req.notas.strip(), 3, None))
        for q in extra_queries or []:
            if q.strip():
                queries.append((q.strip(), 5, None))

        best: dict[str, RetrievedChunk] = {}
        for q, k, boost_tags in queries:
            for r in self.search(q, destino=req.destino, k=k, boost_tags=boost_tags, exclude_tags=exclude):
                if r.chunk.id not in best or r.score > best[r.chunk.id].score:
                    best[r.chunk.id] = r
        ranked = sorted(best.values(), key=lambda r: -r.score)
        # Se garantiza al menos un fragmento práctico aunque puntúe bajo.
        practical = [r for r in ranked if "practico" in r.chunk.tags]
        selected = [r for r in ranked if "practico" not in r.chunk.tags][: max(1, k_total - 2)]
        selected += practical[:2]
        return selected


def training_view(c: Chunk) -> Chunk:
    """El fragmento tal como era al generar el dataset y entrenar el LoRA.

    Las anotaciones de «acceso libre» y las notas de precio se añadieron después del entrenamiento. El modelo
    ajustado debe recibir el mismo formato con el que se entrenó, así que aquí se retiran."""
    if c.acceso is None and c.precio_nota is None:
        return c
    return replace(c, coste=None if c.acceso == "libre" else c.coste, acceso=None, precio_nota=None)


def build_context(retrieved: list[RetrievedChunk], training_format: bool = False) -> str:
    """Formatea los fragmentos recuperados para el prompt, con ID, etiquetas y coste.

    training_format=True reproduce el formato del dataset de fine-tuning (lo usa el modelo local)."""
    blocks = []
    for r in retrieved:
        c = training_view(r.chunk) if training_format else r.chunk
        meta = f"etiquetas: {', '.join(c.tags) or '-'}"
        if c.coste is not None:
            meta += f" | coste aprox.: {c.coste:.0f} EUR"
        if c.acceso == "libre":
            meta += " (acceso libre: espacio público sin entrada; compras y consumiciones aparte)"
        if c.precio_nota:
            meta += f" | precio: {c.precio_nota} (orientativo; no lo sumes al coste)"
        if c.franja:
            meta += f" | franja recomendada: {c.franja}"
        blocks.append(f"[{c.id}] {c.titulo}\n({meta})\n{c.texto}")
    return "\n\n".join(blocks)
