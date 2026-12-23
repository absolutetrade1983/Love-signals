"""Love Signals - NVIDIA AI analysis.

Preserves the existing ai_trade_check() interface.
Adds structured OI, option premium and gamma-risk analysis.

AI is advisory only. It cannot create or modify trade prices.
"""

import hashlib
import json
import time

import requests
import config


NVIDIA_URL = "https://integrate.api.nvidia.com/v1/chat/completions"

DISCLAIMER = "AI suggestion only. Not financial advice."

CACHE_OK_SEC = 120
CACHE_ERR_SEC = 30

_cache = {}


# ============================================================
# JSON HELPERS
# ============================================================

def _extract_json(text):
    """Extract a JSON object from model output."""

    if not text:
        raise ValueError("AI returned an empty response")

    text = text.strip()

    if text.startswith("```"):
        text = text.replace("```json", "").replace("```", "").strip()

    start = text.find("{")
    end = text.rfind("}") + 1

    if start < 0 or end <= start:
        raise ValueError("AI response did not contain valid JSON")

    return json.loads(text[start:end])


def _cache_key(prefix, payload):
    raw = json.dumps(
        payload,
        sort_keys=True,
        default=str,
    )

    digest = hashlib.sha256(raw.encode()).hexdigest()

    return f"{prefix}:{digest}"


# ============================================================
# NVIDIA API
# ============================================================

def _nvidia_request(prompt, max_tokens=2000):
    """Send a prompt to NVIDIA and return the model's JSON response."""

    if not config.NVIDIA_API_KEY:
        raise RuntimeError(
            "NVIDIA_API_KEY missing from Streamlit Secrets"
        )

    response = requests.post(
        NVIDIA_URL,
        headers={
            "Authorization": f"Bearer {config.NVIDIA_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": config.NVIDIA_MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a cautious Indian index options research analyst. "
                        "Use only supplied data. Never invent prices, OI, IV, Greeks, "
                        "expiry details or market events. Clearly distinguish "
                        "observed facts from interpretations. If data is missing, "
                        "say unavailable. Never guarantee profit."
                    ),
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            "max_tokens": max_tokens,
            "temperature": 0.2,
        },
        timeout=90,
    )

    response.raise_for_status()

    body = response.json()
    choices = body.get("choices", [])

    if not choices:
        raise ValueError("NVIDIA returned no choices")

    message = choices[0].get("message") or {}
    content = message.get("content") or ""

    if not content.strip():
        raise ValueError("NVIDIA returned empty content")

    return _extract_json(content)


# ============================================================
# EXISTING DASHBOARD AI CHECK
# ============================================================

def ai_trade_check(symbol, indicators):
    """Backward-compatible AI trade check used by dashboard.py."""

    key = _cache_key(
        f"trade_check:{symbol}",
        indicators,
    )

    now = time.time()
    cached = _cache.get(key)

    if cached and now - cached["time"] < cached["ttl"]:
        return cached["data"]

    if not config.NVIDIA_API_KEY:
        return {
            "verdict": "WAIT",
            "confidence": 0,
            "reason": "NVIDIA_API_KEY missing from Streamlit Secrets",
            "disclaimer": DISCLAIMER,
        }

    prompt = f"""
Analyse the supplied Indian index trading indicators.

Symbol: {symbol}

Data:
{json.dumps(indicators, default=str)}

Rules:
- Do not invent missing market data.
- Do not create entry, stop-loss or target prices.
- Distinguish evidence from assumptions.
- If evidence conflicts, choose WAIT.
- This is an analysis, not an order instruction.

Return ONLY JSON:
{{
  "verdict": "OK|NOT_OK|WAIT",
  "confidence": 0,
  "reason": "Short explanation",
  "disclaimer": "{DISCLAIMER}"
}}
"""

    try:
        data = _nvidia_request(prompt, max_tokens=1200)

        verdict = str(data.get("verdict", "WAIT")).upper()

        if verdict not in ("OK", "NOT_OK", "WAIT"):
            verdict = "WAIT"

        result = {
            "verdict": verdict,
            "confidence": max(
                0,
                min(100, int(data.get("confidence", 0))),
            ),
            "reason": str(data.get("reason", "No explanation supplied")),
            "disclaimer": DISCLAIMER,
        }

        ttl = CACHE_OK_SEC

    except Exception as exc:
        result = {
            "verdict": "WAIT",
            "confidence": 0,
            "reason": f"AI analysis unavailable: {exc}",
            "disclaimer": DISCLAIMER,
        }
        ttl = CACHE_ERR_SEC

    _cache[key] = {
        "time": now,
        "ttl": ttl,
        "data": result,
    }

    return result


# ============================================================
# THREE-PART OPTIONS ANALYSIS
# ============================================================

def ai_options_review(signal, market_data=None):
    """
    Three independent analytical sections:

    1. OI + price action
    2. CE/PE strike and premium quality
    3. Gamma, IV and decay risk

    The deterministic options engine remains responsible for prices
    and the final BUY CE / BUY PE / NO TRADE decision.
    """

    market_data = market_data or {}

    payload = {
        "signal_engine_output": signal or {},
        "additional_market_data": market_data,
    }

    key = _cache_key("options_review", payload)

    now = time.time()
    cached = _cache.get(key)

    if cached and now - cached["time"] < CACHE_OK_SEC:
        return cached["data"]

    if not config.NVIDIA_API_KEY:
        return {
            "available": False,
            "error": "NVIDIA_API_KEY missing from Streamlit Secrets",
            "disclaimer": DISCLAIMER,
        }

    prompt = f"""
Perform THREE separate research analyses for an Indian NIFTY options buyer.

Use only the supplied snapshot. Do not use assumed live prices or outside
market data. Do not invent missing values.

INPUT:
{json.dumps(payload, default=str)}

ANALYSIS 1 — OI + PRICE ACTION
- Review PCR, Call OI, Put OI, OI change and premium movement.
- Assess long buildup, short buildup, short covering and long unwinding
  only when the supplied data supports the classification.
- Compare the supplied market bias with price action.
- Explain whether the evidence agrees, conflicts or is insufficient.

ANALYSIS 2 — CE/PE STRIKE + PREMIUM
- Review the selected contract, strike, actual premium, bid, ask,
  spread, volume, OI, IV and available Greeks.
- Assess liquidity and premium-buying suitability.
- Explain theta/IV risks only where relevant data exists.
- Do not select a different strike unless its data was supplied.
- Do not calculate or invent new entry, SL or target prices.

ANALYSIS 3 — GAMMA + BUYING BIAS
- Review supplied gamma, delta, IV, volume, OI and price action.
- Explain whether the supplied data indicates useful gamma sensitivity.
- Do not claim dealer gamma exposure or gamma positioning from ordinary
  option-chain OI.
- Explain the risk of premium decay and volatility contraction.
- State clearly when gamma information is unavailable.

IMPORTANT:
- The signal engine's BUY CE / BUY PE / NO TRADE decision is authoritative.
- AI must not upgrade NO TRADE into a BUY.
- AI must not change contract symbols, premium entries, SL or targets.
- Separate observed facts from interpretations.
- Missing data must be reported as unavailable.
- Confidence is not probability of profit.
- No guaranteed outcomes.

Return ONLY valid JSON in this exact structure:
{{
  "available": true,
  "oi_price_action": {{
    "assessment": "BULLISH|BEARISH|MIXED|INSUFFICIENT",
    "evidence": ["..."],
    "explanation": "..."
  }},
  "strike_premium": {{
    "assessment": "SUITABLE|CAUTION|UNSUITABLE|INSUFFICIENT",
    "evidence": ["..."],
    "explanation": "..."
  }},
  "gamma_decay": {{
    "assessment": "SUPPORTIVE|CAUTION|UNAVAILABLE",
    "evidence": ["..."],
    "explanation": "..."
  }},
  "overall_comment": "Short summary",
  "disclaimer": "{DISCLAIMER}"
}}
"""

    try:
        data = _nvidia_request(prompt, max_tokens=2600)

        # Ensure the AI cannot override the actual signal.
        data["available"] = True
        data["engine_action"] = (
            (signal or {}).get("action", "NO TRADE")
        )
        data["disclaimer"] = DISCLAIMER

        for section in (
            "oi_price_action",
            "strike_premium",
            "gamma_decay",
        ):
            if not isinstance(data.get(section), dict):
                data[section] = {
                    "assessment": "INSUFFICIENT",
                    "evidence": [],
                    "explanation": "AI response section unavailable",
                }

        ttl = CACHE_OK_SEC

    except Exception as exc:
        data = {
            "available": False,
            "error": str(exc),
            "engine_action": (
                (signal or {}).get("action", "NO TRADE")
            ),
            "disclaimer": DISCLAIMER,
        }
        ttl = CACHE_ERR_SEC

    _cache[key] = {
        "time": now,
        "ttl": ttl,
        "data": data,
    }

    return data
