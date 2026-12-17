import json
import time
import requests
import config

NVIDIA_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
DISCLAIMER = "AI suggestion, financial advice nahi"
CACHE_OK_SEC = 600      # successful result: 10 minute tak same
CACHE_ERR_SEC = 60      # error: 1 minute baad dobara try

_cache = {}


def _extract_json(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}") + 1
    if start == -1 or end == 0:
        raise ValueError(f"JSON nahi mila: {text[:120]!r}")
    return json.loads(text[start:end])


def ai_trade_check(symbol: str, indicators: dict) -> dict:
    now = time.time()
    hit = _cache.get(symbol)
    if hit and now - hit["time"] < hit["ttl"]:
        return hit["data"]

    if not config.NVIDIA_API_KEY:
        return {"verdict": "WAIT", "confidence": 0,
                "reason": "NVIDIA_API_KEY set nahi hai (Streamlit secrets mein daalo)",
                "disclaimer": DISCLAIMER}

    prompt = f"""Tum ek trading analyst ho. Neeche diye indicators dekho aur batao ki ye trade OK hai ya nahi.
Symbol: {symbol}
Indicators: {json.dumps(indicators, default=str)}

Sirf JSON mein jawab do, koi extra text nahi:
{{"verdict": "OK|NOT_OK|WAIT", "confidence": 0-100, "reason": "chhoti reason Hinglish mein", "disclaimer": "AI suggestion, financial advice nahi"}}"""

    try:
        r = requests.post(
            NVIDIA_URL,
            headers={
                "Authorization": f"Bearer {config.NVIDIA_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": config.NVIDIA_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 1500,   # reasoning models ke liye jagah
                "temperature": 0.2,
            },
            timeout=90,
        )
        r.raise_for_status()
        choice = r.json()["choices"][0]
        text = (choice.get("message") or {}).get("content") or ""
        if not text.strip():
            raise ValueError(f"model ne khali jawab diya (finish_reason={choice.get('finish_reason')})")
        data = _extract_json(text)
        ttl = CACHE_OK_SEC
    except Exception as e:
        data = {"verdict": "WAIT", "confidence": 0,
                "reason": f"AI analysis abhi nahi hua: {e}",
                "disclaimer": DISCLAIMER}
        ttl = CACHE_ERR_SEC

    _cache[symbol] = {"time": now, "ttl": ttl, "data": data}
    return data
