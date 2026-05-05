# rag/retriever.py
# Semantic search — finds the most relevant products/policies
# for any user query using cosine similarity on embeddings.

from typing import List, Dict
from rag.embedder import embed_text
from rag.vectorstore import get_product_collection, get_policy_collection


def retrieve_products(query: str, top_k: int = 5) -> List[Dict]:
    """
    Find the most semantically relevant products for a query.
    Example: "lightweight laptop for college" → MacBook Air M2
    """
    collection = get_product_collection()

    # If collection is empty, return empty list gracefully
    if collection.count() == 0:
        return []

    # Cap top_k to available count
    top_k = min(top_k, collection.count())

    results = collection.query(
        query_embeddings=[embed_text(query)],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    products = []
    for i, doc in enumerate(results["documents"][0]):
        meta     = results["metadatas"][0][i]
        distance = results["distances"][0][i]  # lower = more similar (cosine)

        # Filter out very low relevance results (distance > 0.8 means almost no match)
        if distance > 0.8:
            continue

        products.append({
            "content":  doc,
            "name":     meta.get("name", ""),
            "price":    meta.get("price", ""),
            "stock":    meta.get("stock", ""),
            "slug":     meta.get("slug", ""),
            "category": meta.get("category", ""),
            "url":      meta.get("url", ""),
            "score":    round(1 - distance, 3),  # convert to similarity score
        })

    return products


def retrieve_policies(query: str, top_k: int = 4) -> List[str]:
    """
    Find the most relevant policy chunks for a query.
    Example: "how long does delivery take" → shipping policy chunks
    """
    collection = get_policy_collection()

    if collection.count() == 0:
        return []

    top_k = min(top_k, collection.count())

    results = collection.query(
        query_embeddings=[embed_text(query)],
        n_results=top_k,
        include=["documents", "distances"]
    )

    chunks = []
    for i, doc in enumerate(results["documents"][0]):
        distance = results["distances"][0][i]
        if distance > 0.75:  # skip irrelevant chunks
            continue
        chunks.append(doc)

    return chunks


def retrieve_all_context(query: str, intent: str) -> Dict:
    """
    Smart context builder — retrieves products AND/OR policies
    depending on detected intent. Avoids unnecessary DB calls.
    """
    product_context = ""
    policy_context  = ""

    if intent in ["product_search", "comparison", "product_detail", "emi_query", "other"]:
        products = retrieve_products(query, top_k=5)
        if products:
            lines = []
            for p in products:
                line = f"- {p['name']}"
                if p["price"]:
                    line += f" | Price: NPR {p['price']}"
                if p["stock"]:
                    line += f" | Stock: {p['stock']}"
                if p["slug"]:
                    line += f" | URL: /productview/{p['slug']}"
                lines.append(line)
            product_context = "\n".join(lines)

    if intent in ["policy_query", "other"]:
        policies = retrieve_policies(query, top_k=4)
        if policies:
            policy_context = "\n\n".join(policies)

    return {
        "product_context": product_context,
        "policy_context":  policy_context,
    }