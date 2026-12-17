import os
import json
import time
import anthropic

client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
MODEL = "claude-sonnet-5-5"
CACHE_SECONDS = 600  # 10 minute tak same result dikhega

_cache = {}


def ai_trade_check(symbol: str, indicators: dict) -> dict:
    now = time.time()
    if symbol in _cache and now - _cache[symbol]["time"] < CACHE_SECONDS:
        return _cache[symbol]["data"]

    prompt = f"""Tum ek trading analyst ho. Neeche diye indicators dekho aur batao ki ye trade OK hai ya nahi.
Symbol: {symbol}
Indicators: {json.dumps(indicators)}

Sirf JSON mein jawab do, koi extra text nahi:
{{"verdict": "OK|NOT_OK|WAIT", "confidence": 0-100, "reason": "chhoti reason Hinglish mein", "disclaimer": "AI suggestion, financial advice nahi"}}"""

    try:
        msg = client.messages.create(
            model=MODEL,
            max_tokens=400,
            messages=[{"role": "user", "content": prompt}],
        )
        text = msg.content[0].text
        start, end = text.find("{"), text.rfind("}") + 1
        data = json.loads(text[start:end])
    except Exception as e:
        data = {"verdict": "WAIT", "confidence": 0, "reason": f"AI analysis abhi nahi hua: {e}"}

    _cache[symbol] = {"time": now, "data": data}
    return data
