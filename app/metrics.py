"""Prometheus metrics for the Streamlit RAG app (scraped on METRICS_PORT, default 8001)."""
import os

from prometheus_client import Counter, Gauge, Histogram, start_http_server

QUERIES = Counter("rag_queries_total", "User queries processed", ["status"])  # answered|refused|error
QUERY_LATENCY = Histogram("rag_query_latency_seconds", "End-to-end query latency",
                          buckets=(0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300))
RETRIEVAL_LATENCY = Histogram("rag_retrieval_latency_seconds", "Embedding + ChromaDB search latency",
                              buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5))
LLM_LATENCY = Histogram("rag_llm_latency_seconds", "Latency of calls to the MLflow model server",
                        buckets=(0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300))
TOP_SIMILARITY = Gauge("rag_last_top_similarity", "Cosine similarity of the best chunk for the last query")
DOCS_INDEXED = Gauge("rag_documents_indexed", "Chunks stored in the ChromaDB collection")
LLM_UP = Gauge("rag_llm_backend_up", "1 if the model server answered /ping on the last check")


_started = False


def start_metrics_server() -> int:
    """Idempotent: safe to call from both run.py and app.py in the same process."""
    global _started
    port = int(os.getenv("METRICS_PORT", "8001"))
    if not _started:
        try:
            start_http_server(port)
        except OSError:  # already bound in this process
            pass
        _started = True
    return port
