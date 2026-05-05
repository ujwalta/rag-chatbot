# utils/product_helpers.py
# Ported from the original JS: EMI calculation and product detail fetching.
# These bypass the LLM entirely for fast, accurate responses.

import os
import re
import httpx
from typing import Optional, Dict, Any
from bs4 import BeautifulSoup

ADMIN_API = os.getenv("PRODUCT_API_BASE", "https://admin.macstore.com.np/api").rstrip("/")


def extract_npr_number(text: str) -> Optional[int]:
    """
    Parse NPR price from strings like:
    "NPR 38,500", "Rs. 38500", "38500.00"
    """
    t = str(text or "").strip()

    # Plain number
    m = re.match(r"^([0-9][0-9,]*)(?:\.[0-9]+)?$", t)
    if m:
        raw = m.group(1).replace(",", "")
        try:
            return int(raw)
        except ValueError:
            return None

    # NPR / Rs prefix or suffix
    m = (re.search(r"NPR\s*([0-9][0-9,]{2,})", t, re.I) or
         re.search(r"Rs\.?\s*([0-9][0-9,]{2,})", t, re.I) or
         re.search(r"([0-9][0-9,]{2,})\s*(?:NPR|Rs)\b", t, re.I))
    if m:
        raw = m.group(1).replace(",", "")
        try:
            return int(raw)
        except ValueError:
            return None

    return None


def format_npr(n: int) -> str:
    return f"{n:,}"


def parse_tenure_months(text: str) -> Optional[int]:
    """Extract tenure in months from text like '12 months', '2 years', 'EMI 24'."""
    t = str(text or "").lower()

    m = re.search(r"(\d{1,2})\s*(?:months?|mo)\b", t)
    if m:
        return int(m.group(1))

    m = re.search(r"(\d{1,2})\s*(?:years?|yr)\b", t)
    if m:
        return int(m.group(1)) * 12

    m = re.search(r"\bemi\s*(\d{1,3})\b", t)
    if m:
        return int(m.group(1))

    return None


def strip_html(html: str) -> str:
    soup = BeautifulSoup(str(html or ""), "html.parser")
    text = soup.get_text(separator=" ", strip=True)
    return re.sub(r"\s+", " ", text).strip()


async def fetch_product_by_slug(slug: str) -> Optional[Dict[str, Any]]:
    """Fetch a single product from the admin API by slug."""
    if not slug:
        return None
    url = f"{ADMIN_API}/products/{slug}"
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            r = await client.get(url)
            if not r.is_success:
                return None
            data = r.json()
            if isinstance(data, dict):
                return data.get("product") or (data if "name" in data else None)
            if isinstance(data, list):
                return data[0] if data else None
    except Exception as e:
        print(f"[warn] fetch_product_by_slug({slug}) failed: {e}")
    return None


async def get_emi_reply(message: str, page: Optional[Dict]) -> Optional[str]:
    """
    Returns EMI reply string if this is an EMI request, else None.
    Mirrors the original JS getEmiContext logic.
    """
    emi_keywords = ["emi", "installment", "monthly payment"]
    m = str(message).lower()
    if not any(kw in m for kw in emi_keywords):
        return None

    if not page or page.get("type") != "product" or not page.get("slug"):
        return (
            "To calculate EMI, please open a product page and ask EMI for "
            "that product (or tell me the product price in NPR + tenure months)."
        )

    tenure = parse_tenure_months(message) or 12
    product = await fetch_product_by_slug(page["slug"])

    if not product:
        return "EMI calculation: please share the product price (NPR) and tenure (e.g., 12 months)."

    principal = extract_npr_number(str(product.get("price", "")))
    if not principal:
        return "EMI calculation: please share the product price (NPR) and tenure (e.g., 12 months)."

    monthly = round(principal / tenure)
    name    = page.get("name", product.get("name", "this product"))
    return (
        f"EMI estimate for {name} (approx, no-interest, using listed price). "
        f"{tenure} months: Monthly ~ NPR {format_npr(monthly)}. "
        f"Want a different tenure (6/12/18/24 months)?"
    )


async def get_product_detail_reply(message: str, page: Optional[Dict]) -> Optional[str]:
    """
    Returns product detail reply if this is a detail/spec request, else None.
    """
    detail_keywords = [
        "details", "detail", "spec", "specs", "features", "feature",
        "information", "tell me about", "how is", "advantages"
    ]
    m = str(message).lower()
    if not any(kw in m for kw in detail_keywords):
        return None

    if not page or page.get("type") != "product" or not page.get("slug"):
        return (
            'Please open a product page, then ask for details like specs/features. '
            'Example: "details for this product".'
        )

    product = await fetch_product_by_slug(page["slug"])
    if not product:
        return "I couldn't fetch this product's details. Please try again from the product page."

    text      = strip_html(product.get("description", ""))
    sentences = [s.strip() for s in re.split(r"[.!?]\s+", text) if s.strip()]
    summary   = ". ".join(sentences[:2]) if sentences else text[:180]

    name = product.get("name", page.get("name", "This product"))
    return f"{name}: {summary}{'.' if summary else ''} Want specs for another product too?"