"""
Love Signals - NVIDIA AI Analysis Engine.

Three structured NIFTY options research analyses powered by NVIDIA API:
1. OI Data + Price Action Analysis
2. CE/PE Strike Selection + Premium Decay
3. Gamma Explosion + CE/PE Buying Bias

Preserves ai_trade_check() and ai_options_review() compatibility.
AI is advisory only and cannot modify deterministic trade prices or force NO TRADE into BUY.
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
        raise ValueError("NVIDIA returned empty content")

    if not isinstance(text, str):
        text = str(text)

    text = text.strip()

    if not text:
        raise ValueError("NVIDIA returned blank content")

    if text.startswith("```"):
        text = text.replace("```json", "")
        text = text.replace("```JSON", "")
        text = text.replace("```", "").strip()

    start = text.find("{")
    end = text.rfind("}") + 1

    if start < 0 or end <= start:
        raise ValueError(
            "NVIDIA response did not contain a JSON object"
        )

    result = json.loads(text[start:end])

    if not isinstance(result, dict):
        raise ValueError("NVIDIA JSON response is not an object")

    return result


def _cache_key(prefix, payload):
    raw = json.dumps(
        payload,
        sort_keys=True,
        default=str,
    )

    digest = hashlib.sha256(
        raw.encode("utf-8")
    ).hexdigest()

    return f"{prefix}:{digest}"


def _get_api_key():
    """Read API key from config safely."""

    return getattr(config, "NVIDIA_API_KEY", None)


def _get_model():
    """Read configured NVIDIA model safely."""

    model = getattr(config, "NVIDIA_MODEL", None)

    if not model:
        raise RuntimeError(
            "NVIDIA_MODEL missing from config.py"
        )

    return model


# ============================================================
# NVIDIA RESPONSE PARSER
# ============================================================

def _read_message_content(message):
    """
    Handle normal content and alternative text fields.

    Some reasoning models return reasoning separately from
    the final response. Reasoning is not treated as the final
    answer.
    """

    if not isinstance(message, dict):
        return ""

    content = message.get("content")

    if isinstance(content, str) and content.strip():
        return content.strip()

    if isinstance(content, list):
        parts = []

        for item in content:
            if isinstance(item, dict):
                text_value = item.get("text")

                if text_value:
                    parts.append(str(text_value))

        if parts:
            return "\n".join(parts).strip()

    # Some compatible endpoints use this field.
    output_text = message.get("output_text")

    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    return ""


# ============================================================
# NVIDIA API
# ============================================================

def _nvidia_request(prompt, max_tokens=3000):
    """Send a prompt to NVIDIA and return structured JSON."""

    api_key = _get_api_key()

    if not api_key:
        raise RuntimeError(
            "NVIDIA_API_KEY missing from Streamlit Secrets"
        )

    model = _get_model()

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a cautious quantitative Indian options market analyst "
                    "specializing in NIFTY index options. Use ONLY supplied, timestamped data. "
                    "Never invent missing values (prices, OI, IV, Greeks, VWAP, expiry details, "
                    "or market events). Clearly distinguish observed facts from hypotheses. "
                    "If data is missing, explicitly state unavailable. Never assume high OI or "
                    "cheap premiums guarantee profits. Return ONLY valid JSON as requested."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        "max_tokens": max_tokens,
        "temperature": 0.2,
    }

    try:
        response = requests.post(
            NVIDIA_URL,
            headers=headers,
            json=payload,
            timeout=60,
        )

        response.raise_for_status()

    except requests.exceptions.Timeout:
        raise RuntimeError("NVIDIA API request timed out")

    except requests.exceptions.HTTPError:
        try:
            error_body = response.text[:1000]
        except Exception:
            error_body = "No error details"

        raise RuntimeError(
            f"NVIDIA HTTP {response.status_code}: {error_body}"
        )

    except requests.exceptions.RequestException as exc:
        raise RuntimeError(
            f"NVIDIA connection error: {exc}"
        )

    try:
        body = response.json()

    except ValueError:
        raise RuntimeError(
            "NVIDIA returned an invalid JSON API response"
        )

    choices = body.get("choices", [])

    if not choices:
        raise RuntimeError(
            f"NVIDIA returned no choices: {str(body)[:500]}"
        )

    choice = choices[0]

    message = choice.get("message") or {}

    content = _read_message_content(message)

    if not content:
        finish_reason = choice.get("finish_reason", "unknown")

        raise RuntimeError(
            "NVIDIA returned empty final content. "
            f"Finish reason: {finish_reason}. "
            "Check model compatibility and token limits."
        )

    try:
        return _extract_json(content)

    except Exception as exc:
        raise RuntimeError(
            f"NVIDIA response parsing failed: {exc}"
        )


# ============================================================
# CACHE HELPERS
# ============================================================

def _read_cache(key):
    cached = _cache.get(key)

    if not cached:
        return None

    if time.time() - cached["time"] < cached["ttl"]:
        return cached["data"]

    _cache.pop(key, None)

    return None


def _write_cache(key, data, ttl):
    _cache[key] = {
        "time": time.time(),
        "ttl": ttl,
        "data": data,
    }

    if len(_cache) > 100:
        oldest = min(
            _cache,
            key=lambda item: _cache[item]["time"],
        )

        _cache.pop(oldest, None)


# ============================================================
# EXISTING DASHBOARD AI CHECK
# ============================================================

def ai_trade_check(symbol, indicators):
    """Backward-compatible AI trade check."""

    key = _cache_key(
        f"trade_check:{symbol}",
        indicators,
    )

    cached = _read_cache(key)

    if cached is not None:
        return cached

    if not _get_api_key():
        return {
            "verdict": "WAIT",
            "confidence": 0,
            "reason": (
                "NVIDIA_API_KEY missing from Streamlit Secrets"
            ),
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
- This is analysis, not an order instruction.

Return ONLY JSON:
{{
  "verdict": "OK|NOT_OK|WAIT",
  "confidence": 0,
  "reason": "Short explanation"
}}
"""

    try:
        data = _nvidia_request(
            prompt,
            max_tokens=1200,
        )

        verdict = str(
            data.get("verdict", "WAIT")
        ).upper()

        if verdict not in ("OK", "NOT_OK", "WAIT"):
            verdict = "WAIT"

        try:
            confidence = int(
                float(data.get("confidence", 0))
            )
        except (TypeError, ValueError):
            confidence = 0

        result = {
            "verdict": verdict,
            "confidence": max(
                0,
                min(100, confidence),
            ),
            "reason": str(
                data.get(
                    "reason",
                    "No explanation supplied",
                )
            ),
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

    _write_cache(key, result, ttl)

    return result


# ============================================================
# THREE-PART OPTIONS ANALYSIS (USER'S 3 NIFTY PROMPTS)
# ============================================================

def ai_options_review(signal, market_data=None):
    """
    Runs the 3 NIFTY Options Trading AI analyses:

    1. OI Data + Price Action Analysis
    2. CE/PE Strike Selection + Premium Decay
    3. Gamma Explosion + CE/PE Buying Bias

    The deterministic signal engine controls the final action.
    """

    signal = signal or {}
    market_data = market_data or {}

    payload = {
        "signal_engine_output": signal,
        "additional_market_data": market_data,
    }

    key = _cache_key(
        "options_review_v2",
        payload,
    )

    cached = _read_cache(key)

    if cached is not None:
        return cached

    if not _get_api_key():
        return {
            "available": False,
            "error": (
                "NVIDIA_API_KEY missing from Streamlit Secrets"
            ),
            "disclaimer": DISCLAIMER,
        }

    prompt = f"""
Perform THREE separate institutional-grade analyses for an Indian
NIFTY options buyer using ONLY the supplied, timestamped snapshot.
Never invent missing values (if a metric like VWAP, gamma exposure,
or expiry is missing, explicitly state "unavailable").

INPUT DATA:
{json.dumps(payload, default=str)}

---
1. OI Data + Price Action Analysis
Act as an Indian options market analyst. Analyze NIFTY option-chain data,
Open Interest (OI), Change in OI, volume, PCR, price action, VWAP and
support/resistance levels. Identify long buildup, short buildup, short
covering and long unwinding where the data supports these interpretations.
Determine the bias as BULLISH, BEARISH, NEUTRAL or NO TRADE, with evidence.
Provide potential entry, stop-loss, targets and invalidation conditions only
when justified by the available data (use only the supplied signal levels;
never invent missing values).

---
2. CE/PE Strike Selection + Premium Decay
Act as a NIFTY options analyst. Using the latest option chain, spot price,
implied volatility, Greeks, OI, volume, bid-ask spread and expiry details,
compare suitable CE and PE strikes. Evaluate delta, gamma, theta decay, vega,
liquidity and risk-reward. Explain how time to expiry and volatility changes
affect premiums, and identify when option buying may be unsuitable. Do not
assume high OI or cheap premiums guarantee profits.

---
3. Gamma Explosion + CE/PE Buying Bias
Act as a quantitative NIFTY options analyst. Analyze spot price, OI changes,
volume spikes, implied volatility, gamma exposure where reliable data is
available, delta changes and breakout levels to identify potential gamma-driven
moves. Determine whether CE buying, PE buying or NO TRADE has stronger evidence.
Provide confirmation conditions, possible entry, stop-loss, targets,
invalidation and premium-decay risks. Use current, timestamped data and
distinguish facts from hypotheses.

---
CRITICAL CONSTRAINTS:
- Signal engine action (`BUY CE` / `BUY PE` / `NO TRADE`) is authoritative.
- Never upgrade `NO TRADE` into a BUY recommendation.
- Never change supplied contract symbols, entry, stop-loss or target prices.
- Clearly distinguish observed facts from hypotheses.
- Missing data must be reported as unavailable.
- Confidence/evidence score is not probability of profit. No guaranteed profits.

Return ONLY valid JSON matching this exact structure:
{{
  "available": true,
  "oi_price_action": {{
    "assessment": "BULLISH|BEARISH|NEUTRAL|NO TRADE",
    "buildup_type": "Long Buildup|Short Buildup|Short Covering|Long Unwinding|Mixed|Unavailable",
    "evidence": ["Observed fact 1...", "Observed fact 2..."],
    "trade_plan": "Entry / SL / Targets / Invalidation (only from supplied data, else unavailable)",
    "explanation": "Concise analysis distinguishing facts from interpretations."
  }},
  "strike_premium": {{
    "assessment": "SUITABLE|CAUTION|UNSUITABLE|INSUFFICIENT",
    "greeks_summary": "Delta, Gamma, Theta, Vega & IV impact summary (mark missing as unavailable)",
    "evidence": ["Liquidity / Spread / OI / Volume fact 1...", "Fact 2..."],
    "when_unsuitable": "Conditions where option buying may be unsuitable.",
    "explanation": "Comparison of CE/PE suitability and premium decay risk."
  }},
  "gamma_decay": {{
    "assessment": "CE BUYING|PE BUYING|NO TRADE",
    "gamma_risk": "HIGH|MODERATE|LOW|UNAVAILABLE",
    "confirmation_conditions": ["Condition 1...", "Condition 2..."],
    "evidence": ["Timestamped fact 1...", "Hypothesis (clearly labeled)..."],
    "risks_and_invalidation": "Invalidation levels and premium-decay / vol-crush risks.",
    "explanation": "Quantitative summary of potential gamma-driven move vs decay risk."
  }},
  "overall_comment": "Short synthesis of all 3 analyses."
}}
"""

    try:
        data = _nvidia_request(
            prompt,
            max_tokens=3000,
        )

        result = {
            "available": True,
            "oi_price_action": data.get("oi_price_action", {}),
            "strike_premium": data.get("strike_premium", {}),
            "gamma_decay": data.get("gamma_decay", {}),
            "overall_comment": str(data.get("overall_comment", "")),
            "engine_action": signal.get("action", "NO TRADE"),
            "disclaimer": DISCLAIMER,
        }

        for section in (
            "oi_price_action",
            "strike_premium",
            "gamma_decay",
        ):
            if not isinstance(result[section], dict):
                result[section] = {
                    "assessment": "INSUFFICIENT",
                    "evidence": [],
                    "explanation": "AI response section unavailable.",
                }

            if not isinstance(result[section].get("evidence"), list):
                result[section]["evidence"] = []

        ttl = CACHE_OK_SEC

    except Exception as exc:
        result = {
            "available": False,
            "error": str(exc),
            "engine_action": signal.get("action", "NO TRADE"),
            "disclaimer": DISCLAIMER,
        }

        ttl = CACHE_ERR_SEC

    _write_cache(key, result, ttl)

    return result
