"""
Love Signals - NVIDIA AI Analysis Engine.

Three structured NIFTY options research analyses powered by NVIDIA API:
1. OI Data + Price Action Analysis
2. CE/PE Strike Selection + Premium Decay
3. Gamma Explosion + CE/PE Buying Bias

Preserves ai_trade_check() and ai_options_review() compatibility.
Includes automatic fallback if configured NVIDIA_MODEL returns HTTP 404.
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


def _extract_json(text):
    if not text:
        raise ValueError("NVIDIA returned empty content")
    if not isinstance(text, str):
        text = str(text)
    text = text.strip()
    if not text:
        raise ValueError("NVIDIA returned blank content")
    if text.startswith("```"):
        text = text.replace("```json", "").replace("```JSON", "").replace("```", "").strip()
    start = text.find("{")
    end = text.rfind("}") + 1
    if start < 0 or end <= start:
        raise ValueError("NVIDIA response did not contain a JSON object")
    result = json.loads(text[start:end])
    if not isinstance(result, dict):
        raise ValueError("NVIDIA JSON response is not an object")
    return result


def _cache_key(prefix, payload):
    raw = json.dumps(payload, sort_keys=True, default=str)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return f"{prefix}:{digest}"


def _get_api_key():
    return getattr(config, "NVIDIA_API_KEY", None)


def _get_model_candidates():
    primary = getattr(config, "NVIDIA_MODEL", None)
    fallbacks = getattr(config, "NVIDIA_FALLBACK_MODELS", [
        "meta/llama-3.1-8b-instruct",
        "meta/llama-3.1-70b-instruct",
        "nvidia/llama-3.1-nemotron-70b-instruct",
    ])
    models = []
    if primary:
        models.append(primary)
    for m in fallbacks:
        if m and m not in models:
            models.append(m)
    if not models:
        raise RuntimeError("NVIDIA_MODEL missing from config.py")
    return models


def _read_message_content(message):
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
        if parts:
            return "\n".join(parts).strip()
    output_text = message.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()
    return ""


def _nvidia_request(prompt, max_tokens=3000):
    api_key = _get_api_key()
    if not api_key:
        raise RuntimeError("NVIDIA_API_KEY missing from Streamlit Secrets")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    last_err = None
    for model in _get_model_candidates():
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
                {"role": "user", "content": prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.2,
        }

        try:
            response = requests.post(NVIDIA_URL, headers=headers, json=payload, timeout=60)
            if response.status_code == 404:
                last_err = RuntimeError(f"NVIDIA HTTP 404 for model '{model}'")
                continue
            response.raise_for_status()
        except requests.exceptions.Timeout:
            last_err = RuntimeError("NVIDIA API request timed out")
            continue
        except requests.exceptions.HTTPError:
            try:
                error_body = response.text[:1000]
            except Exception:
                error_body = "No error details"
            last_err = RuntimeError(f"NVIDIA HTTP {response.status_code}: {error_body}")
            if response.status_code == 404:
                continue
            raise last_err
        except requests.exceptions.RequestException as exc:
            raise RuntimeError(f"NVIDIA connection error: {exc}")

        try:
            body = response.json()
        except ValueError:
            raise RuntimeError("NVIDIA returned an invalid JSON API response")

        choices = body.get("choices", [])
        if not choices:
            raise RuntimeError(f"NVIDIA returned no choices: {str(body)[:500]}")

        choice = choices[0]
        content = _read_message_content(choice.get("message") or {})
        if not content:
            finish_reason = choice.get("finish_reason", "unknown")
            raise RuntimeError(
                f"NVIDIA returned empty final content. Finish reason: {finish_reason}."
            )

        try:
            return _extract_json(content)
        except Exception as exc:
            raise RuntimeError(f"NVIDIA response parsing failed: {exc}")

    raise last_err or RuntimeError("All NVIDIA models failed (HTTP 404).")


def _read_cache(key):
    cached = _cache.get(key)
    if not cached:
        return None
    if time.time() - cached["time"] < cached["ttl"]:
        return cached["data"]
    _cache.pop(key, None)
    return None


def _write_cache(key, data, ttl):
    _cache[key] = {"time": time.time(), "ttl": ttl, "data": data}
    if len(_cache) > 100:
        oldest = min(_cache, key=lambda item: _cache[item]["time"])
        _cache.pop(oldest, None)


def ai_trade_check(symbol, indicators):
    key = _cache_key(f"trade_check:{symbol}", indicators)
    cached = _read_cache(key)
    if cached is not None:
        return cached

    if not _get_api_key():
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
- This is analysis, not an order instruction.

Return ONLY JSON:
{{
  "verdict": "OK|NOT_OK|WAIT",
  "confidence": 0,
  "reason": "Short explanation"
}}
"""
    try:
        data = _nvidia_request(prompt, max_tokens=1200)
        verdict = str(data.get("verdict", "WAIT")).upper()
        if verdict not in ("OK", "NOT_OK", "WAIT"):
            verdict = "WAIT"
        try:
            confidence = int(float(data.get("confidence", 0)))
        except (TypeError, ValueError):
            confidence = 0
        result = {
            "verdict": verdict,
            "confidence": max(0, min(100, confidence)),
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

    _write_cache(key, result, ttl)
    return result


def ai_options_review(signal, market_data=None):
    signal = signal or {}
    market_data = market_data or {}
    payload = {
        "signal_engine_output": signal,
        "additional_market_data": market_data,
    }
    key = _cache_key("options_review_v2", payload)
    cached = _read_cache(key)
    if cached is not None:
        return cached

    if not _get_api_key():
        return {
            "available": False,
            "error": "NVIDIA_API_KEY missing from Streamlit Secrets",
            "disclaimer": DISCLAIMER,
        }

    prompt = f"""
Perform THREE separate institutional-grade analyses for an Indian
NIFTY options buyer using ONLY the supplied, timestamped snapshot.
Never invent missing values (if a metric like VWAP, gamma exposure,
or expiry is missing, explicitly state "unavailable").

INPUT DATA:
{json.dumps(payload, default=str)}

1. OI Data + Price Action Analysis
2. CE/PE Strike Selection + Premium Decay
3. Gamma Explosion + CE/PE Buying Bias

CRITICAL CONSTRAINTS:
- Signal engine action (`BUY CE` / `BUY PE` / `NO TRADE`) is authoritative.
- Never upgrade `NO TRADE` into a BUY recommendation.
- Never change supplied contract symbols, entry, stop-loss or target prices.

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
    "greeks_summary": "Delta, Gamma, Theta, Vega & IV impact summary",
    "evidence": ["Fact 1...", "Fact 2..."],
    "when_unsuitable": "Conditions where option buying may be unsuitable.",
    "explanation": "Comparison of CE/PE suitability and premium decay risk."
  }},
  "gamma_decay": {{
    "assessment": "CE BUYING|PE BUYING|NO TRADE",
    "gamma_risk": "HIGH|MODERATE|LOW|UNAVAILABLE",
    "confirmation_conditions": ["Condition 1...", "Condition 2..."],
    "evidence": ["Fact 1...", "Fact 2..."],
    "risks_and_invalidation": "Invalidation levels and premium-decay / vol-crush risks.",
    "explanation": "Quantitative summary of potential gamma-driven move vs decay risk."
  }},
  "overall_comment": "Short synthesis of all 3 analyses."
}}
"""
    try:
        data = _nvidia_request(prompt, max_tokens=3000)
        result = {
            "available": True,
            "oi_price_action": data.get("oi_price_action", {}),
            "strike_premium": data.get("strike_premium", {}),
            "gamma_decay": data.get("gamma_decay", {}),
            "overall_comment": str(data.get("overall_comment", "")),
            "engine_action": signal.get("action", "NO TRADE"),
            "disclaimer": DISCLAIMER,
        }
        for section in ("oi_price_action", "strike_premium", "gamma_decay"):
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
