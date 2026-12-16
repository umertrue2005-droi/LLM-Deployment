"""RAG core: PDF loading, chunking, embedding, ChromaDB retrieval, prompt building, LLM call.

Kept free of Streamlit so it can be unit-tested and reused.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field

import requests

REFUSAL_TEXT = "I'm sorry, I can't find that in the provided document."

SYSTEM_PROMPT = (
    "You are a helpful real-estate assistant. Answer the user's question using ONLY the context "
    "excerpts below, which come from a real-estate PDF. Be concise and factual. After each fact, cite "
    "the page it came from in the form [Page N]. If the context does not contain the answer, reply "
    f"exactly: \"{REFUSAL_TEXT}\" and nothing else."
)


@dataclass
class Settings:
    chroma_host: str = os.getenv("CHROMA_HOST", "localhost")
    chroma_port: int = int(os.getenv("CHROMA_PORT", "8000"))
    collection: str = os.getenv("CHROMA_COLLECTION", "real_estate_docs")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    llm_endpoint: str = os.getenv("LLM_ENDPOINT", "http://localhost:5001/invocations")
    pdf_path: str = os.getenv("PDF_PATH", "data/real_estate.pdf")
    top_k: int = int(os.getenv("TOP_K", "3"))
    min_similarity: float = float(os.getenv("MIN_SIMILARITY", "0.30"))
    max_new_tokens: int = int(os.getenv("MAX_NEW_TOKENS", "256"))
    llm_timeout: int = int(os.getenv("LLM_TIMEOUT", "600"))
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "600"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "100"))


@dataclass
class Chunk:
    id: str
    text: str
    page: int


@dataclass
class Retrieved:
    text: str
    page: int
    similarity: float


@dataclass
class RagResult:
    answer: str
    refused: bool
    citations: list[Retrieved] = field(default_factory=list)
    retrieval_seconds: float = 0.0
    llm_seconds: float = 0.0
    generated_tokens: int = 0


# --------------------------------------------------------------------------- chunking
def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(text: str, chunk_size: int = 600, overlap: int = 100) -> list[str]:
    """Split text into overlapping character windows, preferring sentence boundaries."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    text = clean_text(text)
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            # try to end on a sentence boundary in the last third of the window
            cut = text.rfind(". ", start + chunk_size * 2 // 3, end)
            if cut != -1:
                end = cut + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


def load_pdf_chunks(pdf_path: str, chunk_size: int = 600, overlap: int = 100) -> list[Chunk]:
    from pypdf import PdfReader

    reader = PdfReader(pdf_path)
    chunks: list[Chunk] = []
    for page_no, page in enumerate(reader.pages, start=1):
        for i, piece in enumerate(chunk_text(page.extract_text() or "", chunk_size, overlap)):
            chunks.append(Chunk(id=f"p{page_no}-c{i}", text=piece, page=page_no))
    return chunks


# --------------------------------------------------------------------------- prompt / answer
def build_context(docs: list[Retrieved]) -> str:
    return "\n\n".join(f"[Page {d.page}] {d.text}" for d in docs)


def build_user_prompt(question: str, docs: list[Retrieved]) -> str:
    return f"Context:\n{build_context(docs)}\n\nQuestion: {question}\nAnswer:"


REFUSAL_MARKERS = (
    "can't find that in the provided document", "cannot find that in the provided document",
    "not in the provided document", "i don't know", "does not contain", "doesn't contain",
    "no information about", "not mentioned in the", "not provided in the", "does not provide",
    "doesn't provide", "unable to find", "not available in the",
)


def is_refusal(answer: str) -> bool:
    a = answer.lower().replace("’", "'")
    return any(s in a for s in REFUSAL_MARKERS)


def filter_relevant(docs: list[Retrieved], min_similarity: float) -> list[Retrieved]:
    return [d for d in docs if d.similarity >= min_similarity]


def distance_to_similarity(distance: float) -> float:
    """Chroma cosine distance is 1 - cosine similarity."""
    return 1.0 - float(distance)


# --------------------------------------------------------------------------- services
class VectorStore:
    """Thin wrapper around a remote ChromaDB collection + a SentenceTransformer encoder."""

    def __init__(self, settings: Settings):
        import chromadb
        from sentence_transformers import SentenceTransformer

        self.settings = settings
        self.encoder = SentenceTransformer(settings.embedding_model, device="cpu")
        self.client = chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)
        self.collection = self.client.get_or_create_collection(
            name=settings.collection, metadata={"hnsw:space": "cosine"}
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.encoder.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

    def count(self) -> int:
        return self.collection.count()

    def ingest_pdf(self, pdf_path: str, reset: bool = False) -> int:
        chunks = load_pdf_chunks(pdf_path, self.settings.chunk_size, self.settings.chunk_overlap)
        if not chunks:
            return 0
        if reset:  # drop stale chunks from a previous version of the document
            self.client.delete_collection(self.settings.collection)
            self.collection = self.client.get_or_create_collection(
                name=self.settings.collection, metadata={"hnsw:space": "cosine"})
        self.collection.upsert(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=self.embed([c.text for c in chunks]),
            metadatas=[{"page": c.page, "source": os.path.basename(pdf_path)} for c in chunks],
        )
        return len(chunks)

    def search(self, query: str, k: int) -> list[Retrieved]:
        res = self.collection.query(query_embeddings=self.embed([query]), n_results=k,
                                    include=["documents", "metadatas", "distances"])
        return [
            Retrieved(text=doc, page=int(meta.get("page", 0)), similarity=distance_to_similarity(dist))
            for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]


class LLMClient:
    """Client for the Qwen model served by `mlflow models serve` (/invocations endpoint)."""

    def __init__(self, settings: Settings):
        self.settings = settings

    def health(self) -> bool:
        try:
            url = self.settings.llm_endpoint.rsplit("/", 1)[0] + "/ping"
            return requests.get(url, timeout=3).status_code == 200
        except requests.RequestException:
            return False

    def generate(self, system: str, prompt: str) -> tuple[str, int]:
        payload = {
            "dataframe_records": [{"system": system, "prompt": prompt}],
            "params": {"max_new_tokens": self.settings.max_new_tokens},
        }
        r = requests.post(self.settings.llm_endpoint, json=payload, timeout=self.settings.llm_timeout)
        r.raise_for_status()
        pred = r.json()["predictions"][0]
        return pred["answer"].strip(), int(pred.get("generated_tokens", 0))


def answer_question(question: str, store: VectorStore, llm: LLMClient, settings: Settings,
                    top_k: int | None = None, min_similarity: float | None = None) -> RagResult:
    top_k = top_k or settings.top_k
    min_similarity = settings.min_similarity if min_similarity is None else min_similarity

    t0 = time.perf_counter()
    docs = filter_relevant(store.search(question, top_k), min_similarity)
    retrieval_s = time.perf_counter() - t0

    if not docs:  # nothing relevant -> refuse without calling the LLM
        return RagResult(answer=REFUSAL_TEXT, refused=True, retrieval_seconds=retrieval_s)

    t1 = time.perf_counter()
    answer, tokens = llm.generate(SYSTEM_PROMPT, build_user_prompt(question, docs))
    llm_s = time.perf_counter() - t1

    refused = is_refusal(answer)
    return RagResult(answer=REFUSAL_TEXT if refused else answer, refused=refused,
                     citations=[] if refused else docs, retrieval_seconds=retrieval_s,
                     llm_seconds=llm_s, generated_tokens=tokens)
