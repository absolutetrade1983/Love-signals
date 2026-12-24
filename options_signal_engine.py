"""Love Signals - NIFTY options analysis engine.

Signals only. Does not place orders.
Uses actual option-chain premiums and available market data.
"""

from datetime import datetime
import math

import pandas as pd


# ============================================================
# DEFAULT SETTINGS
# ============================================================

MIN_VOLUME = 1000
MIN_OI = 1000
MAX_SPREAD_PCT = 3.0

# Aligned with determine_market_bias() where 2 confirmations = 60 score
MIN_CONFIDENCE = 60
MIN_CONFIRMATIONS = 2

# PCR bands
PCR_BULL_THRESHOLD = 1.20
PCR_BEAR_THRESHOLD = 0.85

STOP_LOSS_PCT = 0.20
TARGET_1_R = 1.5
TARGET_2_R = 2.0

MAX_IV = 35.0


# ============================================================
# SAFE HELPERS
# ============================================================

def number(value, default=0.0):
    try:
        if value is None or pd.isna(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def valid_value(value):
    try:
        return value is not None and not pd.isna(value)
    except (TypeError, ValueError):
        return False


def normalize_chain(chain):
    """Normalize option-chain columns without inventing missing data."""

    if chain is None or not isinstance(chain, pd.DataFrame):
        return pd.DataFrame()

    if chain.empty:
        return pd.DataFrame()

    df = chain.copy()

    required = [
        "symbol", "strike", "option_type", "ltp",
        "bid", "ask", "volume", "oi", "oi_change",
        "change", "iv", "delta", "gamma", "theta", "vega",
    ]

    for col in required:
        if col not in df.columns:
            df[col] = None

    df["option_type"] = (
        df["option_type"]
        .fillna("")
        .astype(str)
        .str.upper()
    )

    numeric = [
        "strike", "ltp", "bid", "ask", "volume",
        "oi", "oi_change", "change", "iv",
        "delta", "gamma", "theta", "vega",
    ]

    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["spread"] = df.apply(
        lambda r: (
            r["ask"] - r["bid"]
            if number(r["ask"]) > 0 and number(r["bid"]) > 0
            else None
        ),
        axis=1,
    )

    df["spread_pct"] = df.apply(
        lambda r: (
            r["spread"] / r["ltp"] * 100
            if valid_value(r["spread"]) and number(r["ltp"]) > 0
            else None
        ),
        axis=1,
    )

    return df


# ============================================================
# OPTION CHAIN ANALYSIS
# ============================================================

def calculate_oi_analysis(chain, spot):
    """Calculate PCR, OI walls and observed OI/price combinations."""

    df = normalize_chain(chain)

    if df.empty:
        return {
            "available": False,
            "reason": "Option chain unavailable",
        }

    calls = df[df["option_type"] == "CE"]
    puts = df[df["option_type"] == "PE"]

    call_oi = number(calls["oi"].fillna(0).sum())
    put_oi = number(puts["oi"].fillna(0).sum())

    pcr = put_oi / call_oi if call_oi > 0 else None

    call_walls = calls.dropna(subset=["oi"])
    put_walls = puts.dropna(subset=["oi"])

    resistance = None
    support = None

    if not call_walls.empty:
        resistance = number(
            call_walls.loc[call_walls["oi"].idxmax(), "strike"]
        )

    if not put_walls.empty:
        support = number(
            put_walls.loc[put_walls["oi"].idxmax(), "strike"]
        )

    # OI buildup classification requires both OI change
    # and corresponding option premium movement.
    ce = classify_oi_buildup(calls)
    pe = classify_oi_buildup(puts)

    return {
        "available": True,
        "call_oi": call_oi,
        "put_oi": put_oi,
        "pcr": round(pcr, 2) if pcr is not None else None,
        "support": support,
        "resistance": resistance,
        "call_analysis": ce,
        "put_analysis": pe,
        "timestamp": datetime.now().astimezone().isoformat(),
    }


def classify_oi_buildup(options):
    """Classify observed option price/OI combinations."""

    if options.empty:
        return {"classification": "UNKNOWN", "evidence": []}

    oi_change = options["oi_change"].dropna()
    price_change = options["change"].dropna()

    if oi_change.empty or price_change.empty:
        return {
            "classification": "UNKNOWN",
            "evidence": ["OI change or premium change unavailable"],
        }

    avg_oi_change = number(oi_change.mean())
    avg_price_change = number(price_change.mean())

    if avg_oi_change > 0 and avg_price_change > 0:
        result = "LONG BUILDUP"
    elif avg_oi_change > 0 and avg_price_change < 0:
        result = "SHORT BUILDUP"
    elif avg_oi_change < 0 and avg_price_change > 0:
        result = "SHORT COVERING"
    elif avg_oi_change < 0 and avg_price_change < 0:
        result = "LONG UNWINDING"
    else:
        result = "MIXED"

    return {
        "classification": result,
        "average_oi_change": round(avg_oi_change, 2),
        "average_premium_change": round(avg_price_change, 2),
        "evidence": [
            "Classification uses option premium movement and OI change.",
            "It is not proof of trader identity or directional positioning.",
        ],
    }


# ============================================================
# STRIKE SELECTION
# ============================================================

def select_option(chain, spot, option_type, preferred="ATM"):
    """Select a liquid CE/PE contract near ATM."""

    df = normalize_chain(chain)

    if df.empty or number(spot) <= 0:
        return None

    candidates = df[
        (df["option_type"] == option_type)
        & (df["strike"] > 0)
        & (df["ltp"] > 0)
    ].copy()

    if candidates.empty:
        return None

    candidates["distance"] = abs(candidates["strike"] - spot)

    if preferred == "ITM":
        if option_type == "CE":
            candidates = candidates[
                candidates["strike"] <= spot
            ]
        else:
            candidates = candidates[
                candidates["strike"] >= spot
            ]

    elif preferred == "OTM":
        if option_type == "CE":
            candidates = candidates[
                candidates["strike"] >= spot
            ]
        else:
            candidates = candidates[
                candidates["strike"] <= spot
            ]

    if candidates.empty:
        return None

    candidates = candidates.sort_values("distance")

    # Prefer contracts with usable liquidity and a real quote.
    for _, row in candidates.iterrows():
        ltp = number(row["ltp"])
        bid = number(row["bid"])
        ask = number(row["ask"])
        volume = number(row["volume"])
        oi = number(row["oi"])
        spread_pct = row["spread_pct"]

        if ltp <= 0:
            continue

        if bid <= 0 or ask <= 0:
            continue

        if ask < bid:
            continue

        if volume < MIN_VOLUME or oi < MIN_OI:
            continue

        if not valid_value(spread_pct):
            continue

        if number(spread_pct) > MAX_SPREAD_PCT:
            continue

        return row.to_dict()

    return None


# ============================================================
# MARKET BIAS
# ============================================================

def determine_market_bias(oi_analysis, price_action=None):
    """Combine OI evidence with existing spot price-action analysis."""

    bull = 0
    bear = 0
    evidence = []

    if not oi_analysis.get("available"):
        return {
            "bias": "NEUTRAL",
            "bull_score": 0,
            "bear_score": 0,
            "evidence": ["Option chain unavailable"],
        }

    pcr = oi_analysis.get("pcr")

    if pcr is not None:
        if pcr >= PCR_BULL_THRESHOLD:
            bull += 1
            evidence.append(f"PCR {pcr}: put OI relatively stronger")
        elif pcr <= PCR_BEAR_THRESHOLD:
            bear += 1
            evidence.append(f"PCR {pcr}: call OI relatively stronger")

    put_class = oi_analysis.get(
        "put_analysis", {}
    ).get("classification")

    call_class = oi_analysis.get(
        "call_analysis", {}
    ).get("classification")

    if put_class == "LONG BUILDUP":
        bull += 1
        evidence.append("Put premium and OI both increased")

    if put_class == "SHORT BUILDUP":
        bear += 1
        evidence.append("Put premium fell while OI increased")

    if call_class == "LONG BUILDUP":
        bear += 1
        evidence.append("Call premium and OI both increased")

    if call_class == "SHORT BUILDUP":
        bull += 1
        evidence.append("Call premium fell while OI increased")

    if price_action:
        trend = str(price_action.get("trend", "")).upper()
        structure = str(
            price_action.get("structure", "")
        ).upper()

        if "UPTREND" in trend or "BULLISH" in structure:
            bull += 1
            evidence.append("Spot price action bullish")

        if "DOWNTREND" in trend or "BEARISH" in structure:
            bear += 1
            evidence.append("Spot price action bearish")

    if bull >= 2 and bull > bear:
        bias = "BULLISH"
    elif bear >= 2 and bear > bull:
        bias = "BEARISH"
    else:
        bias = "NEUTRAL"

    return {
        "bias": bias,
        "bull_score": bull,
        "bear_score": bear,
        "evidence": evidence,
    }


# ============================================================
# PREMIUM RISK MANAGEMENT
# ============================================================

def calculate_premium_levels(entry):
    """Calculate SL and targets from the actual option premium."""

    entry = number(entry)

    if entry <= 0:
        return None

    risk = entry * STOP_LOSS_PCT

    stop = entry - risk
    target_1 = entry + risk * TARGET_1_R
    target_2 = entry + risk * TARGET_2_R

    return {
        "entry": round(entry, 2),
        "stop_loss": round(stop, 2),
        "target_1": round(target_1, 2),
        "target_2": round(target_2, 2),
        "risk_points": round(risk, 2),
        "reward_risk_1": TARGET_1_R,
        "reward_risk_2": TARGET_2_R,
    }


# ============================================================
# GREEKS / IV / GAMMA
# ============================================================

def analyze_greeks(contract):
    if not contract:
        return {"available": False}

    result = {}

    for key in ("delta", "gamma", "theta", "vega"):
        value = contract.get(key)
        result[key] = (
            round(number(value), 6)
            if valid_value(value)
            else None
        )

    result["available"] = any(
        result[key] is not None
        for key in ("delta", "gamma", "theta", "vega")
    )

    iv = contract.get("iv")
    result["iv"] = (
        round(number(iv), 2)
        if valid_value(iv)
        else None
    )

    result["gamma_note"] = (
        "Contract gamma only; dealer gamma exposure is not established."
    )

    return result


# ============================================================
# FINAL SIGNAL ENGINE
# ============================================================

def generate_options_signal(
    chain,
    spot,
    price_action=None,
    preferred_strike="ATM",
    min_confidence=MIN_CONFIDENCE,
):
    """Generate BUY CE, BUY PE or NO TRADE with premium-based levels."""

    spot = number(spot)

    result = {
        "action": "NO TRADE",
        "direction": "NEUTRAL",
        "confidence": 0,
        "spot": spot,
        "contract": None,
        "levels": None,
        "oi_analysis": None,
        "market_analysis": None,
        "greeks": None,
        "reasons": [],
        "timestamp": datetime.now().astimezone().isoformat(),
    }

    if spot <= 0:
        result["reasons"].append("Invalid spot price")
        return result

    df = normalize_chain(chain)

    if df.empty:
        result["reasons"].append("Live option chain unavailable")
        return result

    oi = calculate_oi_analysis(df, spot)
    bias = determine_market_bias(oi, price_action)

    result["oi_analysis"] = oi
    result["market_analysis"] = bias

    if bias["bias"] == "NEUTRAL":
        result["reasons"].append(
            "Insufficient directional agreement between OI and price action"
        )
        return result

    option_type = (
        "CE" if bias["bias"] == "BULLISH" else "PE"
    )

    contract = select_option(
        df,
        spot,
        option_type,
        preferred_strike,
    )

    if contract is None:
        result["reasons"].append(
            "No sufficiently liquid option contract with valid bid/ask"
        )
        return result

    premium = number(contract.get("ltp"))

    greeks = analyze_greeks(contract)
    iv = greeks.get("iv")

    if iv is not None and iv > MAX_IV:
        result["reasons"].append(
            f"IV is elevated ({iv}%). Premium buying risk is high."
        )
        return result

    # Confidence is an evidence score, not a probability of profit.
    score = min(
        40
        + 10 * max(
            bias["bull_score"],
            bias["bear_score"],
        ),
        90,
    )

    confirmations = len(bias["evidence"])

    if confirmations < MIN_CONFIRMATIONS:
        result["reasons"].append(
            "Not enough independent confirmations"
        )
        return result

    if score < min_confidence:
        result["reasons"].append(
            "Signal confidence threshold not reached"
        )
        return result

    levels = calculate_premium_levels(premium)

    if not levels:
        result["reasons"].append("Invalid option premium")
        return result

    result.update({
        "action": f"BUY {option_type}",
        "direction": bias["bias"],
        "confidence": score,
        "contract": {
            "symbol": contract.get("symbol"),
            "strike": number(contract.get("strike")),
            "option_type": option_type,
            "premium": round(premium, 2),
            "bid": number(contract.get("bid")),
            "ask": number(contract.get("ask")),
            "volume": number(contract.get("volume")),
            "oi": number(contract.get("oi")),
            "oi_change": (
                number(contract.get("oi_change"))
                if valid_value(contract.get("oi_change"))
                else None
            ),
            "spread_pct": round(
                number(contract.get("spread_pct")), 2
            ),
        },
        "levels": levels,
        "greeks": greeks,
        "reasons": bias["evidence"],
    })

    return result


# Alias for integrations using a shorter function name.
analyze_options = generate_options_signal
