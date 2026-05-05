# rag/embedder.py
# Uses sentence-transformers which runs 100% locally — no API key, no cost.
# Model "all-MiniLM-L6-v2" is small (~80MB), fast, and accurate enough for product search.

from sentence_transformers import SentenceTransformer
from typing import List

# Loaded once at startup — reused across all requests
_model = None

def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        print("[startup] Loading embedding model (first time only)...")
        _model = SentenceTransformer("all-MiniLM-L6-v2")
        print("[ok] Embedding model loaded.")
    return _model


def embed_text(text: str) -> List[float]:
    """Embed a single string into a vector."""
    model = get_model()
    return model.encode(str(text), normalize_embeddings=True).tolist()


def embed_batch(texts: List[str]) -> List[List[float]]:
    """Embed multiple strings at once (faster than one by one)."""
    model = get_model()
    return model.encode(
        [str(t) for t in texts],
        normalize_embeddings=True,
        batch_size=32,
        show_progress_bar=False
    ).tolist()