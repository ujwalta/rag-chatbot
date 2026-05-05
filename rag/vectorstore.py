# rag/vectorstore.py
# ChromaDB stores vectors as local files — no external DB service needed.
# Two collections:
#   - "macstore_products"  → product catalog embeddings
#   - "macstore_policies"  → FAQ / shipping / return policy chunks

import os
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any
from rag.embedder import embed_text, embed_batch

CHROMA_PATH = os.getenv("CHROMA_PATH", "./data/chroma_db")

# Single persistent client — reused across all requests
_client = None

def get_client() -> chromadb.PersistentClient:
    global _client
    if _client is None:
        os.makedirs(CHROMA_PATH, exist_ok=True)
        _client = chromadb.PersistentClient(
            path=CHROMA_PATH,
            settings=Settings(anonymized_telemetry=False)
        )
    return _client


def get_product_collection():
    return get_client().get_or_create_collection(
        name="macstore_products",
        metadata={"hnsw:space": "cosine"}  # cosine similarity for text
    )


def get_policy_collection():
    return get_client().get_or_create_collection(
        name="macstore_policies",
        metadata={"hnsw:space": "cosine"}
    )


# ─── PRODUCTS ────────────────────────────────────────────────────────────────

def upsert_product(product: Dict[str, Any]) -> None:
    """
    Embed and store a single product.
    Call this on webhook (product created/updated).
    """
    product_id = str(product.get("id", ""))
    if not product_id:
        print("[warn] Skipping product with no id")
        return

    # Build a rich text blob for embedding
    # More context = better semantic search results
    name        = product.get("name", "")
    description = product.get("description", "")
    category    = product.get("category", "")
    tags        = product.get("tags", "")
    stock       = product.get("stock_status", "")

    # Strip HTML from description if present
    import re
    clean_desc = re.sub(r"<[^>]+>", " ", str(description))
    clean_desc = re.sub(r"\s+", " ", clean_desc).strip()
    # Truncate to 500 chars to keep embedding quality high
    clean_desc = clean_desc[:500]

    embed_content = f"{name}. {category}. {tags}. {clean_desc}".strip()

    collection = get_product_collection()
    collection.upsert(
        ids=[product_id],
        embeddings=[embed_text(embed_content)],
        documents=[embed_content],
        metadatas=[{
            "name":     str(name),
            "price":    str(product.get("price", "")),
            "stock":    str(stock),
            "slug":     str(product.get("slug", "")),
            "category": str(category),
            "url":      str(product.get("url", "")),
        }]
    )


def upsert_products_bulk(products: List[Dict[str, Any]]) -> int:
    """
    Embed and store many products at once (batch).
    Returns count of successfully upserted products.
    """
    valid = [p for p in products if p.get("id")]
    if not valid:
        return 0

    ids, docs, metas = [], [], []
    for p in valid:
        import re
        clean_desc = re.sub(r"<[^>]+>", " ", str(p.get("description", "")))
        clean_desc = re.sub(r"\s+", " ", clean_desc).strip()[:500]

        name     = p.get("name", "")
        category = p.get("category", "")
        tags     = p.get("tags", "")
        embed_content = f"{name}. {category}. {tags}. {clean_desc}".strip()

        ids.append(str(p["id"]))
        docs.append(embed_content)
        metas.append({
            "name":     str(name),
            "price":    str(p.get("price", "")),
            "stock":    str(p.get("stock_status", "")),
            "slug":     str(p.get("slug", "")),
            "category": str(p.get("category", "")),
            "url":      str(p.get("url", "")),
        })

    embeddings = embed_batch(docs)
    collection = get_product_collection()
    # Upsert in chunks of 100 to avoid memory spikes
    chunk_size = 100
    for i in range(0, len(ids), chunk_size):
        collection.upsert(
            ids=ids[i:i+chunk_size],
            embeddings=embeddings[i:i+chunk_size],
            documents=docs[i:i+chunk_size],
            metadatas=metas[i:i+chunk_size],
        )
    return len(ids)


def delete_product(product_id: str) -> None:
    """Remove a product from the vector store (called on delete webhook)."""
    try:
        get_product_collection().delete(ids=[str(product_id)])
    except Exception as e:
        print(f"[warn] Could not delete product {product_id}: {e}")


# ─── POLICIES ────────────────────────────────────────────────────────────────

def upsert_policy(doc_id: str, text: str, source: str) -> int:
    """
    Chunk a policy page and embed each chunk.
    Returns number of chunks stored.
    """
    if not text.strip():
        return 0

    # Split into ~200-word overlapping chunks for better retrieval
    words = text.split()
    chunk_size  = 200
    overlap     = 40
    chunks      = []
    start       = 0
    while start < len(words):
        chunk = " ".join(words[start : start + chunk_size])
        chunks.append(chunk)
        start += chunk_size - overlap  # overlap for context continuity

    collection = get_policy_collection()
    ids         = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))]
    embeddings  = embed_batch(chunks)
    metas       = [{"source": source, "chunk_index": i} for i in range(len(chunks))]

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=chunks,
        metadatas=metas,
    )
    return len(chunks)


def get_collection_stats() -> Dict[str, int]:
    """Return counts for monitoring / health check."""
    return {
        "products": get_product_collection().count(),
        "policies": get_policy_collection().count(),
    }