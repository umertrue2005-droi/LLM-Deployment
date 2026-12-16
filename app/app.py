"""Streamlit GUI: real-estate PDF question answering with Sentence Transformers + ChromaDB + Qwen (MLflow)."""
import time

import streamlit as st

import metrics as m
from rag import LLMClient, Settings, VectorStore, answer_question

st.set_page_config(page_title="Real Estate RAG Assistant", page_icon="🏠", layout="wide")
settings = Settings()


@st.cache_resource(show_spinner=False)
def metrics_server() -> int:
    return m.start_metrics_server()  # started once per process, survives Streamlit reruns


@st.cache_resource(show_spinner="Connecting to ChromaDB and loading the embedding model...")
def vector_store() -> VectorStore:
    store = VectorStore(settings)
    if store.count() == 0:
        store.ingest_pdf(settings.pdf_path)
    return store


metrics_server()
llm = LLMClient(settings)

try:
    store = vector_store()
    if store.count() == 0:  # ChromaDB restarted with an empty volume: re-index instead of refusing everything
        with st.spinner("Indexing the PDF..."):
            store.ingest_pdf(settings.pdf_path, reset=True)
    m.DOCS_INDEXED.set(store.count())
except Exception as exc:  # ChromaDB not reachable yet
    st.error(f"Vector database unavailable: {exc}")
    st.stop()

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 8, settings.top_k)
    min_sim = st.slider("Minimum similarity (refuse below)", 0.0, 1.0, settings.min_similarity, 0.05)
    st.divider()
    st.subheader("System status")
    llm_ok = llm.health()
    m.LLM_UP.set(1 if llm_ok else 0)
    st.write(f"{'🟢' if llm_ok else '🔴'} Qwen 1.5B (MLflow serving)")
    st.write(f"🟢 ChromaDB: {store.count()} chunks indexed")
    st.caption(f"Embeddings: {settings.embedding_model}")
    if st.button("Re-index PDF"):
        with st.spinner("Indexing..."):
            n = store.ingest_pdf(settings.pdf_path, reset=True)
        st.success(f"Indexed {n} chunks")
    if st.button("Clear chat"):
        st.session_state.messages = []

st.title("🏠 Real Estate Document Assistant")
st.caption("Ask questions about the Maplewood Valley Real Estate Report. Answers come only from the PDF, "
           "with page citations; anything else is refused.")

if "messages" not in st.session_state:
    st.session_state.messages = []


def render_citations(citations):
    if citations:
        with st.expander(f"📄 Sources ({len(citations)})"):
            for c in citations:
                st.markdown(f"**Page {c['page']}** · similarity {c['similarity']:.2f}")
                st.caption(c["text"])


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        render_citations(msg.get("citations"))

if question := st.chat_input("e.g. What is the property tax rate?"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        start = time.perf_counter()
        try:
            with st.spinner("Searching the document and generating an answer..."):
                result = answer_question(question, store, llm, settings, top_k=top_k, min_similarity=min_sim)
            status = "refused" if result.refused else "answered"
            m.RETRIEVAL_LATENCY.observe(result.retrieval_seconds)
            if result.llm_seconds:
                m.LLM_LATENCY.observe(result.llm_seconds)
            if result.citations:
                m.TOP_SIMILARITY.set(max(c.similarity for c in result.citations))
            citations = [{"page": c.page, "similarity": c.similarity, "text": c.text} for c in result.citations]
            content = result.answer
            if result.refused:
                content = f"🚫 {content}"
            content += (f"\n\n<sub>retrieval {result.retrieval_seconds:.2f}s · LLM {result.llm_seconds:.1f}s · "
                        f"{result.generated_tokens} tokens</sub>")
        except Exception as exc:
            status, citations = "error", []
            content = f"⚠️ Could not get an answer from the model server: {exc}"
        m.QUERIES.labels(status=status).inc()
        m.QUERY_LATENCY.observe(time.perf_counter() - start)
        st.markdown(content, unsafe_allow_html=True)
        render_citations(citations)
    st.session_state.messages.append({"role": "assistant", "content": content, "citations": citations})
