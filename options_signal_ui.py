"""
Love Signals - Live NIFTY Options Signal UI.

Displays deterministic BUY CE / BUY PE / NO TRADE signals
using actual option-chain premiums.

NVIDIA provides three supporting research analyses but
cannot override the deterministic signal or trade levels.
"""

import streamlit as st
import time
import json
import hashlib

from options_signal_engine import generate_options_signal
from ai_analysis import ai_options_review


# ============================================================
# HELPERS
# ============================================================

def _safe_number(value, digits=2):
    try:
        if value is None:
            return "Unavailable"
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return "Unavailable"


def _describe(value):
    """Convert price-action output into readable text."""

    if isinstance(value, dict):
        for key in ("trend", "structure", "signal", "bias", "label"):
            if value.get(key):
                return str(value[key])

        return str(value)

    return str(value) if value else "Unavailable"


def _render_ai_section(title, section):
    """Display one NVIDIA research analysis with all prompt fields."""

    st.markdown(f"#### {title}")

    if not isinstance(section, dict):
        st.info("Analysis unavailable.")
        return

    assessment = section.get("assessment", "INSUFFICIENT")
    st.markdown(f"**Assessment:** `{assessment}`")

    # Optional structured fields from the 3 NIFTY AI prompts
    for key, label in (
        ("buildup_type", "Buildup Classification"),
        ("gamma_risk", "Gamma Risk"),
        ("greeks_summary", "Greeks & IV Summary"),
        ("trade_plan", "Trade Plan (Entry / SL / Targets / Invalidation)"),
        ("when_unsuitable", "When Option Buying Is Unsuitable"),
        ("risks_and_invalidation", "Risks & Invalidation"),
    ):
        val = section.get(key)
        if val:
            st.markdown(f"**{label}:** {val}")

    confirmation = section.get("confirmation_conditions", [])
    if isinstance(confirmation, list) and confirmation:
        st.markdown("**Confirmation Conditions:**")
        for item in confirmation:
            st.write(f"• {item}")

    evidence = section.get("evidence", [])
    if isinstance(evidence, list) and evidence:
        st.markdown("**Evidence (Facts vs Hypotheses):**")
        for item in evidence:
            st.write(f"• {item}")

    explanation = section.get("explanation")
    if explanation:
        st.write(explanation)


# ============================================================
# NVIDIA AI CACHE
# ============================================================

def _get_cached_ai_review(signal, market_data):
    """
    Cache NVIDIA research results.

    Successful response: 120 seconds.
    Failed response: 30 seconds.
    """

    cache = st.session_state.setdefault(
        "_love_ai_review_cache", {}
    )

    cache_key = hashlib.sha256(
        json.dumps(
            {
                "signal": signal,
                "market_data": market_data,
            },
            sort_keys=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()

    now = time.time()

    cached = cache.get(cache_key)

    if cached:
        review = cached.get("review", {})

        ttl = (
            120
            if isinstance(review, dict)
            and review.get("available")
            else 30
        )

        if now - cached.get("time", 0) < ttl:
            return review

    try:
        review = ai_options_review(signal, market_data)

        if not isinstance(review, dict):
            review = {
                "available": False,
                "error": "Invalid NVIDIA response format.",
            }

    except Exception as exc:
        review = {
            "available": False,
            "error": str(exc),
        }

    cache[cache_key] = {
        "time": now,
        "review": review,
    }

    # Keep cache size controlled.
    if len(cache) > 20:
        oldest_key = min(
            cache,
            key=lambda key: cache[key]["time"],
        )
        cache.pop(oldest_key, None)

    return review


# ============================================================
# MAIN LOVE SIGNALS UI
# ============================================================

def render_options_signal_ui(
    chain,
    spot,
    trend=None,
    structure=None,
):
    """Render the complete three-analysis options signal panel."""

    st.subheader("Love Signals — AI Options Research")

    # --------------------------------------------------------
    # Validate live data
    # --------------------------------------------------------

    if chain is None or getattr(chain, "empty", True):
        st.warning(
            "Live option chain unavailable. No signal generated."
        )
        return

    try:
        spot_price = float(spot)

    except (TypeError, ValueError):
        st.error("Invalid spot price.")
        return

    if spot_price <= 0:
        st.error("Invalid NIFTY spot price.")
        return

    # --------------------------------------------------------
    # Price action
    # --------------------------------------------------------

    price_action = {
        "trend": _describe(trend),
        "structure": _describe(structure),
    }

    # --------------------------------------------------------
    # Deterministic signal engine
    # --------------------------------------------------------

    try:
        signal = generate_options_signal(
            chain=chain,
            spot=spot_price,
            price_action=price_action,
            preferred_strike="ATM",
        )

    except Exception as exc:
        st.error(f"Signal engine error: {exc}")
        return

    if not isinstance(signal, dict):
        st.error("Signal engine returned invalid data.")
        return

    action = signal.get("action", "NO TRADE")

    contract = signal.get("contract") or {}
    levels = signal.get("levels") or {}

    # --------------------------------------------------------
    # Signal heading
    # --------------------------------------------------------

    st.divider()

    if action == "BUY CE":
        st.success("BUY CE")

    elif action == "BUY PE":
        st.error("BUY PE")

    else:
        st.warning("NO TRADE")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "NIFTY Spot",
            _safe_number(spot_price),
        )

    with col2:
        st.metric(
            "Market Bias",
            signal.get("direction", "NEUTRAL"),
        )

    with col3:
        st.metric(
            "Evidence Score",
            f"{signal.get('confidence', 0)} / 100",
        )

    st.caption(
        "Evidence score is not a probability of profit. "
        f"Analysis time: {signal.get('timestamp', 'Unavailable')}"
    )

    # --------------------------------------------------------
    # Actual option contract
    # --------------------------------------------------------

    if action in ("BUY CE", "BUY PE") and contract and levels:

        st.markdown("### Actual Option Contract")

        st.markdown(
            f"**Contract:** `{contract.get('symbol') or 'Unavailable'}`"
        )

        cols = st.columns(4)

        cols[0].metric(
            "Strike",
            _safe_number(contract.get("strike"), 0),
        )

        cols[1].metric(
            "Option Premium",
            f"₹{_safe_number(contract.get('premium'))}",
        )

        cols[2].metric(
            "Bid / Ask",
            f"{_safe_number(contract.get('bid'))} / "
            f"{_safe_number(contract.get('ask'))}",
        )

        cols[3].metric(
            "Spread",
            f"{_safe_number(contract.get('spread_pct'))}%",
        )

        # ----------------------------------------------------
        # Premium entry, SL and targets
        # ----------------------------------------------------

        st.markdown("### Premium-Based Trade Levels")

        cols = st.columns(4)

        cols[0].metric(
            "Entry",
            f"₹{_safe_number(levels.get('entry'))}",
        )

        cols[1].metric(
            "Stop Loss",
            f"₹{_safe_number(levels.get('stop_loss'))}",
        )

        cols[2].metric(
            "Target 1",
            f"₹{_safe_number(levels.get('target_1'))}",
        )

        cols[3].metric(
            "Target 2",
            f"₹{_safe_number(levels.get('target_2'))}",
        )

        # ----------------------------------------------------
        # Contract data
        # ----------------------------------------------------

        st.markdown("### Contract Data")

        cols = st.columns(4)

        cols[0].metric(
            "Volume",
            _safe_number(contract.get("volume"), 0),
        )

        cols[1].metric(
            "Open Interest",
            _safe_number(contract.get("oi"), 0),
        )

        cols[2].metric(
            "OI Change",
            _safe_number(contract.get("oi_change"), 0),
        )

        greeks = signal.get("greeks") or {}

        cols[3].metric(
            "IV",
            _safe_number(greeks.get("iv")),
        )

        with st.expander("Option Greeks and Premium Risk"):

            st.write(
                f"Delta: {_safe_number(greeks.get('delta'), 4)}"
            )

            st.write(
                f"Gamma: {_safe_number(greeks.get('gamma'), 6)}"
            )

            st.write(
                f"Theta: {_safe_number(greeks.get('theta'), 4)}"
            )

            st.write(
                f"Vega: {_safe_number(greeks.get('vega'), 4)}"
            )

            st.caption(
                greeks.get("gamma_note", "")
            )

    else:

        # ----------------------------------------------------
        # NO TRADE explanation
        # ----------------------------------------------------

        st.markdown("### Why No Trade?")

        reasons = signal.get("reasons", [])

        if reasons:
            for reason in reasons:
                st.warning(reason)

        else:
            st.info(
                "Required confirmations are not available."
            )

    # ========================================================
    # ANALYSIS 1 — OI + PRICE ACTION
    # ========================================================

    oi = signal.get("oi_analysis") or {}
    bias = signal.get("market_analysis") or {}

    with st.expander(
        "Analysis 1 — OI + Price Action",
        expanded=True,
    ):

        if oi.get("available"):

            cols = st.columns(4)

            cols[0].metric(
                "PCR",
                _safe_number(oi.get("pcr")),
            )

            cols[1].metric(
                "Call OI",
                _safe_number(oi.get("call_oi"), 0),
            )

            cols[2].metric(
                "Put OI",
                _safe_number(oi.get("put_oi"), 0),
            )

            cols[3].metric(
                "OI Support",
                _safe_number(oi.get("support"), 0),
            )

            call_analysis = oi.get("call_analysis") or {}
            put_analysis = oi.get("put_analysis") or {}

            st.write(
                "**Call OI classification:**",
                call_analysis.get(
                    "classification",
                    "UNKNOWN",
                ),
            )

            st.write(
                "**Put OI classification:**",
                put_analysis.get(
                    "classification",
                    "UNKNOWN",
                ),
            )

            st.write(
                "**Spot trend:**",
                price_action["trend"],
            )

            st.write(
                "**Market structure:**",
                price_action["structure"],
            )

            st.write("**Directional evidence:**")

            for item in bias.get("evidence", []):
                st.write(f"• {item}")

        else:

            st.warning(
                oi.get(
                    "reason",
                    "OI analysis unavailable.",
                )
            )

    # ========================================================
    # ANALYSIS 2 & 3 — NVIDIA AI
    # ========================================================

    with st.expander(
        "Analysis 2 & 3 — NVIDIA AI Research",
        expanded=True,
    ):

        market_data = {
            "spot": spot_price,
            "price_action": price_action,
            "timestamp": signal.get("timestamp"),
        }

        with st.spinner(
            "Running NVIDIA options research..."
        ):

            review = _get_cached_ai_review(
                signal,
                market_data,
            )

        if not review.get("available"):

            st.warning(
                "NVIDIA AI analysis unavailable: "
                + str(
                    review.get(
                        "error",
                        "Unknown error",
                    )
                )
            )

        else:

            # Analysis 1
            _render_ai_section(
                "Analysis 1 — OI + Price Action",
                review.get("oi_price_action"),
            )

            st.divider()

            # Analysis 2
            _render_ai_section(
                "Analysis 2 — CE/PE Strike + Premium",
                review.get("strike_premium"),
            )

            st.divider()

            # Analysis 3
            _render_ai_section(
                "Analysis 3 — Gamma + Premium Decay",
                review.get("gamma_decay"),
            )

            if review.get("overall_comment"):
                st.info(
                    review["overall_comment"]
                )

        st.caption(
            "NVIDIA AI is advisory only. It cannot change "
            "the signal engine's decision or trade prices."
        )

    # ========================================================
    # DISCLAIMER
    # ========================================================

    st.caption(
        "Signals only — no live orders are placed. "
        "Premium levels are indicative calculations, "
        "not guaranteed fills."
    )
