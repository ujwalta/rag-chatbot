# intent/detector.py
# Uses a tiny Groq call (very few tokens) to classify intent.
# Much more accurate than regex keyword matching.
# Falls back to "other" gracefully if Groq is unavailable.

import os
import re
from groq import Groq

_client = None

INTENTS = [
    "product_search",   # "I need a laptop for college"
    "emi_query",        # "what's the EMI for 12 months"
    "policy_query",     # "what's the return policy" / "warranty?"
    "comparison",       # "MacBook Air vs MacBook Pro"
    "product_detail",   # "tell me specs of iPhone 15 Pro"
    "greeting",         # "hi", "hello", "how are you"
    "other",            # anything else
]

def get_client() -> Groq:
    global _client
    if _client is None:
        _client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    return _client


def detect_intent(message: str) -> str:
    """
    Classify a user message into one of the defined intents.
    Uses a very short prompt to minimize token usage.
    """
    # Fast regex pre-checks to skip Groq call for obvious cases
    m = str(message).lower()
    if re.search(r"\b(hi|hello|hey|namaste|good\s*(morning|evening|afternoon))\b", m):
        return "greeting"
    if re.search(r"\b(emi|installment|monthly\s*payment)\b", m):
        return "emi_query"
    if re.search(r"\b(warranty|guarantee|return|refund|exchange|delivery|shipping)\b", m):
        return "policy_query"
    if re.search(r"\b(vs|versus|compare|difference|between|which\s*is\s*better)\b", m):
        return "comparison"
    if re.search(r"\b(spec|specs|feature|features|detail|details|tell\s*me\s*about|advantages)\b", m):
        return "product_detail"

    # For ambiguous messages, use LLM classification
    try:
        response = get_client().chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{
                "role": "user",
                "content": (
                    f"Classify this message into exactly one label from: "
                    f"{', '.join(INTENTS)}\n\n"
                    f"Message: \"{message}\"\n\n"
                    f"Reply with ONLY the label, nothing else."
                )
            }],
            max_tokens=10,
            temperature=0.0,
        )
        intent = response.choices[0].message.content.strip().lower()
        # Validate it's a known intent
        return intent if intent in INTENTS else "other"

    except Exception as e:
        print(f"[warn] Intent detection failed: {e}")
        return "product_search"  # Safe default