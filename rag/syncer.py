# rag/syncer.py
# Fetches ALL products from the admin API and ALL policy pages,
# embeds them, and stores in ChromaDB.
# Run once on first deploy, then rely on webhooks for updates.

import os
import re
import httpx
from bs4 import BeautifulSoup
from typing import Dict

from rag.vectorstore import upsert_products_bulk, upsert_policy

ADMIN_API  = os.getenv("PRODUCT_API_BASE", "https://admin.macstore.com.np/api").rstrip("/")
SITE_URL   = os.getenv("SITE_BASE_URL", "https://macstore.com.np").rstrip("/")

POLICY_PAGES = [
    {"path": "/faqs",     "id": "faqs"},
    {"path": "/shipping", "id": "shipping"},
    {"path": "/return",   "id": "return"},
]


def clean_html(html: str) -> str:
    """Strip HTML tags and clean whitespace."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    text = soup.get_text(separator=" ", strip=True)
    text = re.sub(r"\s+", " ", text).strip()
    return text


async def sync_all_products() -> Dict:
    """
    Pull all products from admin API and embed them.
    Handles pagination if API supports it.
    """
    all_products = []
    page = 1

    async with httpx.AsyncClient(timeout=15.0) as client:
        while True:
            try:
                # Try paginated endpoint first
                url = f"{ADMIN_API}/products?page={page}&per_page=100"
                r   = await client.get(url)

                if not r.is_success:
                    # Try without pagination
                    r = await client.get(f"{ADMIN_API}/products")
                    if not r.is_success:
                        print(f"[error] Admin API returned {r.status_code}")
                        break
                    data = r.json()
                    products = _extract_products(data)
                    all_products.extend(products)
                    break  # No pagination supported

                data     = r.json()
                products = _extract_products(data)

                if not products:
                    break  # No more pages

                all_products.extend(products)

                # Check if there are more pages
                total_pages = _get_total_pages(data)
                if page >= total_pages:
                    break
                page += 1

            except Exception as e:
                print(f"[error] Error fetching products page {page}: {e}")
                break

    if not all_products:
        return {"success": False, "message": "No products fetched from API", "count": 0}

    count = upsert_products_bulk(all_products)
    return {"success": True, "message": f"Synced {count} products", "count": count}


async def sync_all_policies() -> Dict:
    """Scrape policy pages and embed their content."""
    synced = []
    failed = []

    async with httpx.AsyncClient(timeout=10.0) as client:
        for page in POLICY_PAGES:
            try:
                url = f"{SITE_URL}{page['path']}"
                r   = await client.get(url, headers={"User-Agent": "macstore-chatbot/2.0"})

                if not r.is_success:
                    failed.append(page["path"])
                    continue

                text   = clean_html(r.text)
                chunks = upsert_policy(
                    doc_id=page["id"],
                    text=text,
                    source=page["path"]
                )
                synced.append({"path": page["path"], "chunks": chunks})
                print(f"[ok] Policy synced: {page['path']} ({chunks} chunks)")

            except Exception as e:
                failed.append(page["path"])
                print(f"[error] Policy sync failed {page['path']}: {e}")

    return {
        "success": True,
        "synced":  synced,
        "failed":  failed,
    }


def _extract_products(data) -> list:
    """Handle various API response shapes."""
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ["products", "data", "items", "results"]:
            if key in data and isinstance(data[key], list):
                return data[key]
    return []


def _get_total_pages(data) -> int:
    """Try to extract total pages from paginated response."""
    if isinstance(data, dict):
        for key in ["last_page", "total_pages", "pages"]:
            if key in data:
                try:
                    return int(data[key])
                except Exception:
                    pass
        # Check nested meta
        meta = data.get("meta", {})
        if isinstance(meta, dict):
            for key in ["last_page", "total_pages"]:
                if key in meta:
                    try:
                        return int(meta[key])
                    except Exception:
                        pass
    return 1  # Default: single page