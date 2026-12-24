"""
Love Signals - Live NIFTY Options Signal UI (Redesigned Card Layout).

Displays deterministic BUY CE / BUY PE / NO TRADE signals
using actual option-chain premiums inside a sleek dark card.
"""

import streamlit as st
import time
import json
import hashlib
from datetime import datetime
from zoneinfo import ZoneInfo

_IST = ZoneInfo("Asia/Kolkata")

def _format_ist_timestamp(raw_ts) -> str:
    if not raw_ts:
        return datetime.now(_IST).strftime("%d %b %Y, %I:%M:%S %p IST")
    if isinstance(raw_ts, datetime):
        dt = raw_ts
    else:
        s = str(raw_ts).strip().replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(s)
        except ValueError:
            return str(raw_ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=ZoneInfo("UTC"))
    return dt.astimezone(_IST).strftime("%d %b %Y, %I:%M:%S %p IST")

from options_signal_engine import generate_options_signal
from ai_analysis import ai_options_review


def _safe_number(value, digits=2):
    try:
        if value is None:
            return "Unavailable"
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return "Unavailable"


def _describe(value):
    if isinstance(value, dict):
        for key in ("trend", "structure", "signal", "bias", "label"):
            if value.get(key):
                return str(value[key])
        return str(value)
    return str(value) if value else "Unavailable"


def _render_ai_section(title, section):
    st.markdown(f"#### {title}")
    if not isinstance(section, dict):
        st.info("Analysis unavailable.")
        return

    assessment = section.get("assessment", "INSUFFICIENT")
    st.markdown(f"**Assessment:** `{assessment}`")

    for key, label in (
        ("buildup_type", "Buildup Classification"),
        ("gamma_risk", "Gamma Risk"),
        ("greeks_summary", "Greeks & IV Summary"),
        ("trade_plan", "Trade Plan"),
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


def _get_cached_ai_review(signal, market_data):
    cache = st.session_state.setdefault("_love_ai_review_cache", {})
    cache_key = hashlib.sha256(
        json.dumps({"signal": signal, "market_data": market_data}, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()

    now = time.time()
    cached = cache.get(cache_key)
    if cached:
        review = cached.get("review", {})
        ttl = 120 if isinstance(review, dict) and review.get("available") else 30
        if now - cached.get("time", 0) < ttl:
            return review

    try:
        review = ai_options_review(signal, market_data)
        if not isinstance(review, dict):
            review = {"available": False, "error": "Invalid NVIDIA response format."}
    except Exception as exc:
        review = {"available": False, "error": str(exc)}

    cache[cache_key] = {"time": now, "review": review}
    if len(cache) > 20:
        oldest_key = min(cache, key=lambda key: cache[key]["time"])
        cache.pop(oldest_key, None)
    return review


def render_options_signal_ui(chain, spot, trend=None, structure=None, composite_score=None):
    """Render the sleek Love Signals summary card + collapsible research."""
    st.markdown(
        "<div style='display:flex;align-items:center;gap:8px;margin:8px 0 10px 0;'>"
        "<span style='background:linear-gradient(135deg,#2563eb,#10b981);padding:4px 8px;"
        "border-radius:8px;font-size:0.75rem;font-weight:700;color:#fff;letter-spacing:0.5px;'>AI</span>"
        "<span style='font-size:1.15rem;font-weight:700;color:#f8fafc;letter-spacing:0.3px;'>"
        "LOVE SIGNALS — AI OPTIONS RESEARCH</span></div>",
        unsafe_allow_html=True,
    )

    if chain is None or getattr(chain, "empty", True):
        st.warning("Live option chain unavailable. No signal generated.")
        return

    try:
        spot_price = float(spot)
    except (TypeError, ValueError):
        st.error("Invalid spot price.")
        return

    if spot_price <= 0:
        st.error("Invalid NIFTY spot price.")
        return

    price_action = {
        "trend": _describe(trend),
        "structure": _describe(structure),
    }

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
    bias = str(signal.get("direction", "NEUTRAL")).upper()
    confidence = int(signal.get("confidence", 0) or 0)
    contract = signal.get("contract") or {}
    levels = signal.get("levels") or {}
    reasons = signal.get("reasons", [])

    if bias == "BULLISH" or action == "BUY CE":
        bias_color, bias_bg = "#22c55e", "rgba(34,197,94,0.14)"
    elif bias == "BEARISH" or action == "BUY PE":
        bias_color, bias_bg = "#ef4444", "rgba(239,68,68,0.14)"
    else:
        bias_color, bias_bg = "#f59e0b", "rgba(245,158,11,0.14)"

    gauge_score = int(composite_score) if composite_score is not None else confidence
    why_text = " | ".join(reasons) if reasons else "Signal confidence threshold not reached"

    signal_time = _format_ist_timestamp(signal.get("timestamp"))

    # Unified top summary card
    st.markdown(
        f"""
        <div class="ls-card">
          <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px;">
            <div style="display:flex;align-items:center;gap:8px;">
              <span style="color:#94a3b8;font-size:0.9rem;font-weight:500;">Market Bias:</span>
              <span style="background:{bias_bg};color:{bias_color};border:1px solid {bias_color};
                    padding:3px 10px;border-radius:8px;font-size:0.82rem;font-weight:700;letter-spacing:0.5px;">
                {bias}
              </span>
            </div>
            <div style="display:flex;align-items:center;gap:12px;">
              <div style="text-align:center;">
                <div style="font-size:0.95rem;font-weight:700;color:#f8fafc;">
                  <span style="color:{bias_color};">{gauge_score}</span><span style="color:#64748b;font-size:0.78rem;">/100</span>
                </div>
                <div style="font-size:0.65rem;color:#64748b;">Signal Score</div>
              </div>
              <div style="background:#0f172a;border:1px solid rgba(148,163,184,0.22);border-radius:10px;
                          padding:5px 12px;text-align:center;">
                <div style="font-size:0.65rem;color:#94a3b8;">Evidence Score</div>
                <div style="font-size:0.9rem;font-weight:700;color:#f8fafc;">{confidence}/100</div>
              </div>
            </div>
          </div>
          <div style="margin-top:8px;font-size:0.74rem;color:#94a3b8;">Generated at: <b style="color:#cbd5e1;">{signal_time}</b></div>
          {f'<div style="margin-top:8px;background:#1e293b;border:1px solid rgba(148,163,184,0.18);border-radius:8px;padding:8px 12px;font-size:0.82rem;color:#cbd5e1;">ℹ️ <b>Why No Trade?</b> &nbsp; {why_text}</div>' if action == "NO TRADE" else ''}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Lightweight debug caption for troubleshooting NO TRADE gates
    st.caption(
        f"Debug: {signal.get('market_analysis')} | reasons={reasons}"
    )

    if action in ("BUY CE", "BUY PE") and contract and levels:
        st.markdown(
            f"""
            <div class="ls-card" style="border-color:{bias_color};">
              <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:6px;margin-bottom:6px;">
                <span style="font-size:0.95rem;font-weight:700;color:{bias_color};">
                  {action} — {contract.get('symbol') or 'Option Contract'}
                </span>
                <span style="font-size:0.76rem;color:#94a3b8;">Generated at: <b style="color:#f8fafc;">{signal_time}</b></span>
              </div>
              <div class="ls-grid-4">
                <div class="ls-chip"><span class="ls-label">Strike</span><span class="ls-val">{_safe_number(contract.get('strike'), 0)}</span></div>
                <div class="ls-chip"><span class="ls-label">Entry</span><span class="ls-val">₹{_safe_number(levels.get('entry'))}</span></div>
                <div class="ls-chip"><span class="ls-label">Stop Loss</span><span class="ls-val" style="color:#ef4444;">₹{_safe_number(levels.get('stop_loss'))}</span></div>
                <div class="ls-chip"><span class="ls-label">Target 1 / 2</span><span class="ls-val" style="color:#22c55e;">₹{_safe_number(levels.get('target_1'))} / {_safe_number(levels.get('target_2'))}</span></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    oi = signal.get("oi_analysis") or {}
    bias_data = signal.get("market_analysis") or {}
    with st.expander("Analysis 1 — OI + Price Action", expanded=False):
        if oi.get("available"):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("PCR", _safe_number(oi.get("pcr")))
            c2.metric("Call OI", _safe_number(oi.get("call_oi"), 0))
            c3.metric("Put OI", _safe_number(oi.get("put_oi"), 0))
            c4.metric("OI Support", _safe_number(oi.get("support"), 0))
            st.write("**Call OI classification:**", (oi.get("call_analysis") or {}).get("classification", "UNKNOWN"))
            st.write("**Put OI classification:**", (oi.get("put_analysis") or {}).get("classification", "UNKNOWN"))
            for item in bias_data.get("evidence", []):
                st.write(f"• {item}")
        else:
            st.warning(oi.get("reason", "OI analysis unavailable."))

    with st.expander("Analysis 2 & 3 — NVIDIA AI Research", expanded=False):
        market_data = {
            "spot": spot_price,
            "price_action": price_action,
            "timestamp": signal.get("timestamp"),
        }
        with st.spinner("Running NVIDIA options research..."):
            review = _get_cached_ai_review(signal, market_data)

        if not review.get("available"):
            st.warning("NVIDIA AI analysis unavailable: " + str(review.get("error", "Unknown error")))
        else:
            _render_ai_section("Analysis 1 — OI + Price Action", review.get("oi_price_action"))
            st.divider()
            _render_ai_section("Analysis 2 — CE/PE Strike + Premium", review.get("strike_premium"))
            st.divider()
            _render_ai_section("Analysis 3 — Gamma + Premium Decay", review.get("gamma_decay"))
            if review.get("overall_comment"):
                st.info(review["overall_comment"])
        st.caption("NVIDIA AI is advisory only. Signals only — no live orders are placed.")
