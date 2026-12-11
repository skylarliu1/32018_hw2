"""Semantic news search with Qdrant (Assignment 2.5).

Shared by the notebook (which builds the collections) and app.py (which searches them).
Qdrant runs as a Docker container on localhost:6333:
    colima start                 # starts Docker
    docker start qdrant          # or, the first time:
    docker run -d --name qdrant -p 6333:6333 -p 6334:6334 -v "$(pwd)/data/qdrant_storage:/qdrant/storage" qdrant/qdrant

The same articles go into three collections that differ only in how Qdrant quantizes the vectors:
    float32  - no quantization (baseline), 3 KB per article
    int8     - scalar quantization, 4x smaller, kept in RAM; full vectors on disk for rescoring
    binary   - 1 bit per dimension, 32x smaller, kept in RAM; full vectors on disk for rescoring
"""
from functools import lru_cache

import numpy as np
from qdrant_client import QdrantClient, models

QDRANT_URL = "http://localhost:6333"
MODEL_ID = "thenlper/gte-base"          # best search model in 2.4
VECTOR_DIM = 768

COLLECTIONS = {
    "float32": "hw2_news_float32",
    "int8": "hw2_news_int8",
    "binary": "hw2_news_binary",
}
QUANTIZATION = {
    "float32": None,
    "int8": models.ScalarQuantization(
        scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8, quantile=0.99, always_ram=True)),
    "binary": models.BinaryQuantization(
        binary=models.BinaryQuantizationConfig(always_ram=True)),
}
PAYLOAD_INDEXES = ("source_group", "source", "label")   # fields the app can filter on


def get_client() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL, timeout=120)


@lru_cache(maxsize=1)
def get_encoder():
    from sentence_transformers import SentenceTransformer
    import torch
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    return SentenceTransformer(MODEL_ID, device=device)


def encode_queries(queries: list[str]) -> np.ndarray:
    """GTE needs no query prefix; vectors are L2-normalized so cosine == dot product."""
    return get_encoder().encode(queries, normalize_embeddings=True, convert_to_numpy=True)


# ---------------------------------------------------------------------------
# Building collections (used by the notebook)
# ---------------------------------------------------------------------------

def create_collection(client: QdrantClient, kind: str, recreate: bool = False) -> bool:
    """Create one collection. Returns False if it already exists and recreate is False."""
    name = COLLECTIONS[kind]
    if client.collection_exists(name):
        if not recreate:
            return False
        client.delete_collection(name)
    client.create_collection(
        name,
        # quantized collections keep the full float32 vectors on disk (only needed for rescoring)
        vectors_config=models.VectorParams(size=VECTOR_DIM, distance=models.Distance.COSINE,
                                           on_disk=kind != "float32"),
        quantization_config=QUANTIZATION[kind],
    )
    for field in PAYLOAD_INDEXES:
        client.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD)
    return True


def upload(client: QdrantClient, kind: str, vectors: np.ndarray, payloads: list[dict], batch_size: int = 256):
    client.upload_collection(COLLECTIONS[kind], vectors=vectors, payload=payloads,
                             ids=list(range(len(vectors))), batch_size=batch_size, wait=True)


# ---------------------------------------------------------------------------
# Searching (used by the notebook and the app)
# ---------------------------------------------------------------------------

def make_filter(source_group: str | None = None, labels: list[str] | None = None) -> models.Filter | None:
    must = []
    if source_group:
        must.append(models.FieldCondition(key="source_group", match=models.MatchValue(value=source_group)))
    if labels:
        must.append(models.FieldCondition(key="label", match=models.MatchAny(any=list(labels))))
    return models.Filter(must=must) if must else None


def search(client: QdrantClient, kind: str, query_vector: np.ndarray, top_k: int = 10,
           rescore: bool = True, oversampling: float | None = None,
           query_filter: models.Filter | None = None, with_payload: bool = True):
    """Approximate (HNSW) search in one collection.

    For the quantized collections, Qdrant first ranks candidates with the compact vectors. With
    rescore=True it then re-ranks the top (top_k * oversampling) candidates using the full
    float32 vectors.
    """
    params = models.SearchParams()
    if kind != "float32":
        params.quantization = models.QuantizationSearchParams(rescore=rescore, oversampling=oversampling)
    response = client.query_points(COLLECTIONS[kind], query=np.asarray(query_vector).tolist(), limit=top_k,
                                   search_params=params, query_filter=query_filter, with_payload=with_payload)
    return response.points
