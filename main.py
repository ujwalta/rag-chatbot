# main.py — MacStore Nepal Chatbot API

import os
from contextlib import asynccontextmanager
from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, Dict, Any
from groq import Groq

from rag.retriever import retrieve_all_context
from rag.vectorstore import upsert_product, delete_product, get_collection_stats
from rag.syncer import sync_all_products, sync_all_policies
from memory.history import init_db, save_message, get_history, clear_history
from intent.detector import detect_intent
from utils.product_helpers import get_emi_reply, get_product_detail_reply


# ───────────────── SYSTEM PROMPT ─────────────────
SYSTEM_PROMPT = """
You are a helpful product assistant for MacStore Nepal.

RULES:
- Keep replies short (max 40 words)
- Suggest max 2 products
- Use NPR only
- Never invent products
- If greeting, just greet back (NO products)
"""


# ───────────────── GROQ CLIENT ─────────────────
_groq_client = None

def get_groq_client() -> Groq:
    global _groq_client
    if _groq_client is None:
        key = os.getenv("GROQ_API_KEY")
        if not key:
            raise ValueError("Missing GROQ_API_KEY")
        _groq_client = Groq(api_key=key)
    return _groq_client


# ───────────────── FASTAPI APP ─────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    print("[startup] Chatbot running")
    yield
    print("[shutdown] Shutdown")

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ───────────────── MODELS ─────────────────
class ChatRequest(BaseModel):
    userId: str
    message: str
    model: Optional[str] = None
    page: Optional[Dict[str, Any]] = None


class ChatResponse(BaseModel):
    success: bool
    reply: str
    intent: Optional[str] = None


# ───────────────── CHAT ENDPOINT ─────────────────
@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):

    if not req.userId or not req.message:
        raise HTTPException(status_code=400, detail="Missing fields")

    msg = req.message.lower().strip()

    # ── 1. EMI FAST PATH ──
    emi_reply = await get_emi_reply(req.message, req.page)
    if emi_reply:
        save_message(req.userId, "user", req.message)
        save_message(req.userId, "assistant", emi_reply)
        return ChatResponse(success=True, reply=emi_reply, intent="emi")

    # ── 2. PRODUCT DETAIL FAST PATH ──
    detail_reply = await get_product_detail_reply(req.message, req.page)
    if detail_reply:
        save_message(req.userId, "user", req.message)
        save_message(req.userId, "assistant", detail_reply)
        return ChatResponse(success=True, reply=detail_reply, intent="product_detail")

    # ── 3. INTENT DETECTION ──
    intent = detect_intent(req.message)

    # ─────────────────────────────────────────────
    # 🔥 FIXED: GREETING STOPPER (IMPORTANT)
    # ─────────────────────────────────────────────
    greetings = ["hi", "hello", "hey", "good morning", "good afternoon"]

    if msg in greetings or intent == "greeting":
        reply = "Hi! How can I help you with MacBooks, iPhones, iPads, or accessories?"

        save_message(req.userId, "user", req.message)
        save_message(req.userId, "assistant", reply)

        return ChatResponse(success=True, reply=reply, intent="greeting")

    # ── 4. RAG ONLY FOR NON-GREETINGS ──
    context = retrieve_all_context(req.message, intent)

    product_context = context.get("product_context", "")
    policy_context = context.get("policy_context", "")

    # ── 5. PAGE CONTEXT ──
    page_context = ""
    if req.page and req.page.get("type") == "product":
        page_context = f"User viewing: {req.page.get('name')}"

    # ── 6. BUILD PROMPT ──
    prompt = SYSTEM_PROMPT
    if product_context:
        prompt += f"\nPRODUCTS:\n{product_context}"
    if policy_context:
        prompt += f"\nPOLICIES:\n{policy_context}"
    if page_context:
        prompt += f"\nPAGE:\n{page_context}"

    # ── 7. HISTORY ──
    history = get_history(req.userId, last_n=6)

    # ── 8. GROQ CALL ──
    try:
        requested_model = (req.model or "").strip()
        if requested_model.lower() in {"", "string", "null", "none"}:
            model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        else:
            model = requested_model

        response = get_groq_client().chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": prompt},
                *history,
                {"role": "user", "content": req.message},
            ],
            max_tokens=200,
            temperature=0.3,
        )

        reply = response.choices[0].message.content.strip()

    except Exception as e:
        print("[error] Groq error:", e)

        reply = "AI temporarily unavailable. Please tell your budget and usage."

        return ChatResponse(success=True, reply=reply, intent=intent)

    # ── 9. SAVE MEMORY ──
    save_message(req.userId, "user", req.message)
    save_message(req.userId, "assistant", reply)

    return ChatResponse(success=True, reply=reply, intent=intent)


# ───────────────── HEALTH ─────────────────
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "groq": bool(os.getenv("GROQ_API_KEY")),
        "db": get_collection_stats()
    }