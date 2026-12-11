"""Streamlit semantic news search backed by the Qdrant vector database (Assignment 2.5).

This replaces my hw1 app (TF-IDF / BM25 / GloVe over 50 articles in memory). It searches
127,650 articles (AG News + my scraped news) by meaning: the query is embedded with GTE-base,
and Qdrant finds the nearest article embeddings in a full-precision, int8 or binary collection.

Before running:
  1. Start Qdrant:   colima start && docker start qdrant     (see vector_search.py for first-time setup)
  2. Build the collections by running notebook section 2.5 once.
Then:  streamlit run app.py
"""
import time

import streamlit as st

import vector_search as vs

KIND_LABELS = {
    "float32": "Full precision (float32)",
    "int8": "Scalar int8 (4x smaller)",
    "binary": "Binary (32x smaller)",
}
CATEGORIES = ["World", "Sports", "Business", "Sci/Tech"]
SOURCES = {"All articles": None, "AG News only": "AG News", "My scraped news only": "Scraped"}
EXAMPLES = ["a famous actor has died", "peace talks in the Middle East", "Apple launches a new music player",
            "earthquake", "oil prices", "immigration enforcement and elections"]

st.set_page_config(page_title="News Search (Qdrant)", layout="wide")


@st.cache_resource(show_spinner="Loading the GTE-base embedding model...")
def load_encoder():
    return vs.get_encoder()


@st.cache_resource
def load_client():
    return vs.get_client()


def check_ready(client) -> dict:
    """Stop the app with a helpful message if Qdrant is down or the collections are missing."""
    try:
        existing = {c.name for c in client.get_collections().collections}
    except Exception:
        st.error("Can't reach Qdrant at localhost:6333. Start it with `colima start && docker start qdrant`.")
        st.stop()
    missing = [n for n in vs.COLLECTIONS.values() if n not in existing]
    if missing:
        st.error(f"Missing collections {missing}. Run notebook section 2.5 to build them.")
        st.stop()
    return {kind: client.count(name).count for kind, name in vs.COLLECTIONS.items()}


def run_search(client, kind, query_vector, top_k, rescore, oversampling, query_filter):
    start = time.perf_counter()
    points = vs.search(client, kind, query_vector, top_k, rescore=rescore,
                       oversampling=oversampling if kind != "float32" else None, query_filter=query_filter)
    return points, (time.perf_counter() - start) * 1000


def show_results(points, ms):
    st.caption(f"{len(points)} results · {ms:.0f} ms")
    if not points:
        st.warning("No articles match these filters.")
    for rank, p in enumerate(points, start=1):
        pl = p.payload
        title = f"[{pl['title']}]({pl['link']})" if pl.get("link") else pl["title"]
        st.markdown(f"**{rank}. {title}**  \n{pl['source']} · {pl['label']} · similarity {p.score:.3f}")
        if pl.get("description"):
            desc = pl["description"]
            st.caption(desc[:220] + ("…" if len(desc) > 220 else ""))


# --- layout ---------------------------------------------------------------
client = load_client()
counts = check_ready(client)

st.title("Semantic news search")
st.write(f"Search {counts['float32']:,} articles (AG News + 50 articles I scraped from NPR, The Guardian, "
         "CBS News, Al Jazeera and PBS NewsHour) by **meaning**, using GTE-base embeddings stored in Qdrant.")

with st.sidebar:
    st.header("Index")
    mode = st.radio("Qdrant collection", list(KIND_LABELS) + ["compare"],
                    format_func=lambda k: KIND_LABELS.get(k, "Compare all three"))
    rescore = st.checkbox("Rescore with full vectors", value=True,
                          help="Quantized collections only: re-rank candidates with the original float32 vectors.")
    oversampling = st.slider("Oversampling", 1.0, 5.0, 3.0, 0.5,
                             help="Quantized collections only: fetch this many times more candidates before rescoring.")
    st.header("Filters")
    source_choice = st.radio("Source", list(SOURCES))
    labels = st.multiselect("Category", CATEGORIES)
    top_k = st.slider("Results", 3, 20, 5)

query = st.text_input("Query", placeholder="e.g. " + ", ".join(EXAMPLES[:3]))

if not query:
    st.info("Try: " + " · ".join(f"`{q}`" for q in EXAMPLES))
    st.stop()

load_encoder()
query_vector = vs.encode_queries([query])[0]
query_filter = vs.make_filter(SOURCES[source_choice], labels)

if mode == "compare":
    for col, kind in zip(st.columns(3), KIND_LABELS):
        with col:
            st.subheader(KIND_LABELS[kind])
            show_results(*run_search(client, kind, query_vector, top_k, rescore, oversampling, query_filter))
else:
    st.subheader(KIND_LABELS[mode])
    show_results(*run_search(client, mode, query_vector, top_k, rescore, oversampling, query_filter))
