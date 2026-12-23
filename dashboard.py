"""Options Trading Dashboard — real-time metrics via Fyers API (Redesigned Card UI)."""

import json
import os
import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from auth import get_valid_token, run_auth_flow, load_token, validate_token, save_token, generate_auth_url, generate_token
from backtest_ui import render_backtest_tab
from paper_trading_ui import render_paper_trading_tab
from data_fetcher import FyersDataFetcher
from metrics import enrich_with_greeks, calculate_pcr, calculate_max_pain, calculate_futures_basis, compare_expiry_oi
from history_fetcher import HistoryFetcher
import data_store
from price_action import (
    detect_trend, detect_structure, compute_iv_context,
    generate_entry_signals, generate_composite_signal, confirm_quick_trade,
)
from plotly.subplots import make_subplots
import confluence as cf
from options_signal_ui import render_options_signal_ui
from ai_analysis import ai_trade_check
from live_data_provider import LiveDataProvider

# ======================================================================
# Page config
# ======================================================================
st.set_page_config(
    page_title="Options Trading Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Custom Mobile-First Dark Card CSS
st.markdown("""
<style>
    .block-container {
        padding-top: 2.2rem;
        padding-left: 1rem;
        padding-right: 1rem;
        max-width: 1100px;
    }
    .stDataFrame { font-size: 13px; }
    div[data-testid="stMetric"] {
        background-color: #0f172a;
        border: 1px solid rgba(148,163,184,0.18);
        border-radius: 10px;
        padding: 10px 12px;
    }
    .ls-card {
        background: #111827;
        border: 1px solid rgba(148,163,184,0.18);
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 12px;
        height: 100%;
    }
    .ls-card-title {
        font-size: 0.98rem;
        font-weight: 700;
        color: #f8fafc;
        margin-bottom: 10px;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .ls-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 4px 0;
        border-bottom: 1px solid rgba(148,163,184,0.08);
        font-size: 0.86rem;
    }
    .ls-row:last-child { border-bottom: none; }
    .ls-row-k { color: #94a3b8; }
    .ls-row-v { color: #f8fafc; font-weight: 600; }
    .ls-grid-4 {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(110px, 1fr));
        gap: 8px;
        margin-top: 6px;
    }
    .ls-chip {
        background: #0f172a;
        border: 1px solid rgba(148,163,184,0.16);
        border-radius: 8px;
        padding: 7px 10px;
        display: flex;
        flex-direction: column;
        gap: 2px;
    }
    .ls-label { font-size: 0.7rem; color: #94a3b8; }
    .ls-val { font-size: 0.9rem; font-weight: 700; color: #f8fafc; }
    .ls-badge {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.4px;
    }
    .ls-spot-bar {
        background: #111827;
        border: 1px solid rgba(148,163,184,0.18);
        border-radius: 12px;
        padding: 12px 16px;
        margin-bottom: 8px;
    }
    .ls-spot-top {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 8px;
    }
    .ls-spot-chips {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        margin-top: 8px;
    }
    .ls-mini-chip {
        background: #0f172a;
        border: 1px solid rgba(148,163,184,0.15);
        border-radius: 6px;
        padding: 3px 8px;
        font-size: 0.75rem;
        color: #cbd5e1;
    }
    .ls-flow-bar {
        display: flex;
        width: 100%;
        height: 8px;
        border-radius: 6px;
        overflow: hidden;
        margin: 8px 0 4px 0;
        background: #1e293b;
    }
    .ls-leg-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
        gap: 8px;
        margin: 10px 0;
    }
    .ls-leg-card {
        background: #0f172a;
        border: 1px solid rgba(148,163,184,0.16);
        border-radius: 8px;
        padding: 8px 10px;
    }
</style>
""", unsafe_allow_html=True)


def _active_profile() -> dict:
    return st.session_state.get(
        "_index_profile", config.INDEX_PROFILES["NIFTY 50"]
    )


# ======================================================================
# Centralized data fetching with TTL cache
# ======================================================================

def _fetch_shared_data(fetcher: FyersDataFetcher, strike_count: int,
                       expiry_ts: str) -> dict | None:
    cache = st.session_state.get("_shared_data")
    now = datetime.now()
    index_name = _active_profile().get("name", "")
    if cache and (now - cache["fetch_time"]).total_seconds() < 2:
        if (cache.get("expiry_ts") == expiry_ts
                and cache.get("strike_count") == strike_count
                and cache.get("index_name") == index_name):
            return cache
    try:
        spot = fetcher.get_spot_quote()
        chain_df, expiry_list = fetcher.get_option_chain_with_expiries(
            strike_count=strike_count, expiry_ts=expiry_ts,
        )
    except Exception:
        return None
    data = {
        "spot": spot,
        "chain_df": chain_df,
        "expiry_list": expiry_list,
        "fetch_time": now,
        "expiry_ts": expiry_ts,
        "strike_count": strike_count,
        "index_name": index_name,
    }
    st.session_state["_shared_data"] = data
    return data


# ======================================================================
# Authentication check
# ======================================================================

def check_auth() -> str | None:
    token = load_token()
    if token:
        valid, err = validate_token(token)
        if valid:
            return token
        st.warning(f"Token expired or invalid: {err}")

    if not config.FYERS_APP_ID or not config.FYERS_SECRET_KEY:
        st.error("FYERS_APP_ID and FYERS_SECRET_KEY must be set in Streamlit secrets or .env")
        return None

    st.info("Please log in to Fyers to start the dashboard.")
    try:
        auth_url = generate_auth_url()
    except Exception as e:
        st.error(f"Failed to generate auth URL: {e}")
        return None

    st.markdown(f"### Step 1: [Click here to log in to Fyers]({auth_url})")
    st.markdown(
        "After logging in, copy the **entire redirect URL** (or just `auth_code`) and paste it below."
    )
    user_input = st.text_input("Step 2: Paste redirect URL or auth_code here", key="auth_code_input")
    if st.button("Connect", key="auth_connect_btn") and user_input.strip():
        raw = user_input.strip()
        if "auth_code=" in raw:
            try:
                from urllib.parse import urlparse, parse_qs
                parsed = parse_qs(urlparse(raw).query)
                raw = parsed.get("auth_code", [raw])[0]
            except Exception:
                pass
        with st.spinner("Exchanging auth code for token..."):
            try:
                access_token = generate_token(raw)
                st.session_state["_fyers_token"] = access_token
                st.success("Authenticated successfully!")
                st.rerun()
            except Exception as e:
                st.error(f"Authentication failed: {e}")
    return None


# ======================================================================
# Sidebar
# ======================================================================

def render_sidebar(fetcher: FyersDataFetcher) -> dict:
    with st.sidebar:
        st.title("⚙️ Settings")
        strike_count = st.slider(
            "Strikes (above & below ATM)",
            min_value=5, max_value=30,
            value=config.DEFAULT_STRIKE_COUNT, step=1,
        )
        expiry_data = []
        selected_expiry_ts = ""
        selected_expiry_date = ""
        try:
            expiry_data = fetcher.get_expiry_dates()
        except Exception as e:
            st.error(f"Failed to fetch expiries: {e}")

        if expiry_data:
            date_labels = [e["date"] for e in expiry_data]
            selected_date = st.selectbox("Expiry", options=date_labels, index=0)
            for e in expiry_data:
                if e["date"] == selected_date:
                    selected_expiry_ts = e["expiry"]
                    selected_expiry_date = e["date"]
                    break
        st.divider()
        st.caption(f"Last refresh: {datetime.now().strftime('%H:%M:%S')}")

    return {
        "strike_count": strike_count,
        "selected_expiry_ts": selected_expiry_ts,
        "selected_expiry_date": selected_expiry_date,
        "expiry_data": expiry_data,
    }


def time_to_expiry(expiry_date_str: str) -> float:
    try:
        expiry = datetime.strptime(expiry_date_str, "%d-%m-%Y").replace(hour=15, minute=30)
        delta = (expiry - datetime.now()).total_seconds()
        return max(delta / (365.25 * 24 * 3600), 1 / (365.25 * 24 * 3600))
    except Exception:
        return 1 / 365.25


# ======================================================================
# Compact Spot Header (Mobile-First Pill Bar)
# ======================================================================

def render_spot_header(spot: dict, index_name: str = "NIFTY 50"):
    change_color = "#22c55e" if spot["change"] >= 0 else "#ef4444"
    arrow = "▲" if spot["change"] >= 0 else "▼"
    st.markdown(
        f"""
        <div class="ls-spot-bar">
          <div class="ls-spot-top">
            <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
              <span style="background:#1e293b;color:#cbd5e1;padding:3px 9px;border-radius:6px;
                           font-size:0.78rem;font-weight:700;letter-spacing:0.4px;">{index_name}</span>
              <span style="font-size:1.45rem;font-weight:800;color:#f8fafc;">₹{spot['ltp']:,.2f}</span>
            </div>
            <span style="color:{change_color};font-size:0.95rem;font-weight:700;">
              {arrow} {spot['change']:+.2f} ({spot['change_pct']:+.2f}%)
            </span>
          </div>
          <div class="ls-spot-chips">
            <span class="ls-mini-chip">Open: <b>₹{spot['open']:,.2f}</b></span>
            <span class="ls-mini-chip">High: <b>₹{spot['high']:,.2f}</b></span>
            <span class="ls-mini-chip">Low: <b>₹{spot['low']:,.2f}</b></span>
            <span class="ls-mini-chip">Prev Close: <b>₹{spot['prev_close']:,.2f}</b></span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ======================================================================
# Secondary Chart / Table Renderers (collapsed by default)
# ======================================================================

def render_option_chain_table(df: pd.DataFrame, spot: float):
    keep_cols = [
        "strike", "option_type", "ltp", "bid", "ask", "change",
        "volume", "oi", "oi_change", "iv", "delta",
    ]
    keep_cols = [c for c in keep_cols if c in df.columns]
    calls = df.loc[df["option_type"] == "CE", keep_cols].copy().drop(columns=["option_type"]).set_index("strike")
    puts = df.loc[df["option_type"] == "PE", keep_cols].copy().drop(columns=["option_type"]).set_index("strike")
    calls = calls.loc[:, ~calls.columns.duplicated()]
    puts = puts.loc[:, ~puts.columns.duplicated()]
    calls.columns = [f"CE_{c}" for c in calls.columns]
    puts.columns = [f"PE_{c}" for c in puts.columns]
    merged = calls.join(puts, how="outer").reset_index().sort_values("strike").reset_index(drop=True)
    display_cols = [
        "CE_oi", "CE_oi_change", "CE_volume", "CE_iv", "CE_delta",
        "CE_ltp", "CE_change", "CE_bid", "CE_ask", "strike",
        "PE_bid", "PE_ask", "PE_change", "PE_ltp",
        "PE_delta", "PE_iv", "PE_volume", "PE_oi_change", "PE_oi",
    ]
    display_cols = [c for c in display_cols if c in merged.columns]
    display_df = merged[display_cols].copy()
    atm_idx = (display_df["strike"] - spot).abs().idxmin()
    st.caption(f"ATM Strike: **{display_df.loc[atm_idx, 'strike']:,.0f}**")
    st.dataframe(display_df.round(2), width="stretch", height=460)


def render_oi_analysis(df: pd.DataFrame, spot: float):
    pcr = calculate_pcr(df)
    max_pain = calculate_max_pain(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("PCR (OI)", f"{pcr['pcr_oi']:.3f}")
    c2.metric("PCR (Volume)", f"{pcr['pcr_volume']:.3f}")
    c3.metric("Max Pain", f"₹{max_pain:,.0f}")
    c4.metric("Spot vs Max Pain", f"{spot - max_pain:+,.0f}")

    col_l, col_r = st.columns(2)
    calls = df[df["option_type"] == "CE"].sort_values("strike")
    puts = df[df["option_type"] == "PE"].sort_values("strike")
    with col_l:
        fig = go.Figure()
        fig.add_trace(go.Bar(x=calls["strike"], y=calls["oi"], name="Call OI", marker_color="#ef4444", opacity=0.85))
        fig.add_trace(go.Bar(x=puts["strike"], y=puts["oi"], name="Put OI", marker_color="#22c55e", opacity=0.85))
        fig.add_vline(x=spot, line_dash="dash", line_color="yellow", annotation_text=f"Spot {spot:,.0f}")
        fig.update_layout(title="OI Distribution", xaxis_range=[spot - 500, spot + 500],
                          barmode="group", template="plotly_dark", height=360, margin=dict(t=35, b=35))
        st.plotly_chart(fig, key="oi_dist", width="stretch")
    with col_r:
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(x=calls["strike"], y=calls["oi_change"], name="Call OI Chg", marker_color="#ef4444", opacity=0.85))
        fig2.add_trace(go.Bar(x=puts["strike"], y=puts["oi_change"], name="Put OI Chg", marker_color="#22c55e", opacity=0.85))
        fig2.add_vline(x=spot, line_dash="dash", line_color="yellow")
        fig2.update_layout(title="OI Change", xaxis_range=[spot - 500, spot + 500],
                           barmode="group", template="plotly_dark", height=360, margin=dict(t=35, b=35))
        st.plotly_chart(fig2, key="oi_chg", width="stretch")


def render_greeks(df: pd.DataFrame, spot: float):
    calls = df[df["option_type"] == "CE"].sort_values("strike")
    puts = df[df["option_type"] == "PE"].sort_values("strike")
    col_l, col_r = st.columns(2)
    with col_l:
        fig = go.Figure()
        if "iv" in calls.columns:
            fig.add_trace(go.Scatter(x=calls["strike"], y=calls["iv"], mode="lines+markers", name="Call IV", line=dict(color="#ef4444")))
            fig.add_trace(go.Scatter(x=puts["strike"], y=puts["iv"], mode="lines+markers", name="Put IV", line=dict(color="#22c55e")))
        fig.add_vline(x=spot, line_dash="dash", line_color="yellow")
        fig.update_layout(title="IV Smile / Skew", xaxis_range=[spot - 500, spot + 500],
                          template="plotly_dark", height=360, margin=dict(t=35, b=35))
        st.plotly_chart(fig, key="iv_smile", width="stretch")
    with col_r:
        fig2 = go.Figure()
        if "delta" in calls.columns:
            fig2.add_trace(go.Scatter(x=calls["strike"], y=calls["delta"], mode="lines+markers", name="Call Delta", line=dict(color="#ef4444")))
            fig2.add_trace(go.Scatter(x=puts["strike"], y=puts["delta"], mode="lines+markers", name="Put Delta", line=dict(color="#22c55e")))
        fig2.add_vline(x=spot, line_dash="dash", line_color="yellow")
        fig2.update_layout(title="Delta by Strike", xaxis_range=[spot - 500, spot + 500],
                           template="plotly_dark", height=360, margin=dict(t=35, b=35))
        st.plotly_chart(fig2, key="delta_curve", width="stretch")


def render_volume_price(df: pd.DataFrame, spot: float):
    calls = df[df["option_type"] == "CE"].sort_values("strike")
    puts = df[df["option_type"] == "PE"].sort_values("strike")
    col_l, col_r = st.columns(2)
    with col_l:
        fig = go.Figure()
        fig.add_trace(go.Bar(x=calls["strike"], y=calls["volume"], name="Call Vol", marker_color="#ef4444", opacity=0.75))
        fig.add_trace(go.Bar(x=puts["strike"], y=puts["volume"], name="Put Vol", marker_color="#22c55e", opacity=0.75))
        fig.update_layout(title="Volume by Strike", xaxis_range=[spot - 500, spot + 500],
                          barmode="group", template="plotly_dark", height=360, margin=dict(t=35, b=35))
        st.plotly_chart(fig, key="vol_dist", width="stretch")
    with col_r:
        fig2 = go.Figure()
        if "spread" in calls.columns:
            fig2.add_trace(go.Scatter(x=calls["strike"], y=calls["spread"], mode="lines+markers", name="Call Spread", line=dict(color="#ef4444")))
            fig2.add_trace(go.Scatter(x=puts["strike"], y=puts["spread"], mode="lines+markers", name="Put Spread", line=dict(color="#22c55e")))
        fig2.update_layout(title="Bid-Ask Spread", xaxis_range=[spot - 500, spot + 500],
                           template="plotly_dark", height=360, margin=dict(t=35, b=35))
        st.plotly_chart(fig2, key="spread_curve", width="stretch")


def _get_cached_vix_candles(fetcher: FyersDataFetcher) -> pd.DataFrame:
    now = datetime.now()
    cached_ts = st.session_state.get("_vix_candles_ts")
    if cached_ts and (now - cached_ts).total_seconds() < 300:
        cached = st.session_state.get("_vix_candles")
        if cached is not None and not cached.empty:
            return cached
    try:
        history = HistoryFetcher(fetcher.fyers, underlying=fetcher.underlying)
        candles = history.get_vix_candles((now - timedelta(days=5)).strftime("%Y-%m-%d"), now.strftime("%Y-%m-%d"), resolution="15")
        if not candles.empty:
            st.session_state["_vix_candles"] = candles
            st.session_state["_vix_candles_ts"] = now
        return candles
    except Exception:
        return pd.DataFrame()


def render_spot_vix_chart(spot_candles: pd.DataFrame, vix_candles: pd.DataFrame, vix_quote: dict = None):
    if spot_candles.empty:
        st.info("No spot candle data available.")
        return
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Candlestick(
        x=spot_candles["timestamp"], open=spot_candles["open"], high=spot_candles["high"],
        low=spot_candles["low"], close=spot_candles["close"], name="Spot",
        increasing_line_color="#26a69a", decreasing_line_color="#ef5350",
    ), secondary_y=False)
    if not vix_candles.empty:
        fig.add_trace(go.Scatter(x=vix_candles["timestamp"], y=vix_candles["close"], name="India VIX",
                                 line=dict(color="#ffab40", width=2)), secondary_y=True)
    fig.update_layout(template="plotly_dark", height=400, margin=dict(t=30, b=30), xaxis_rangeslider_visible=False)
    st.plotly_chart(fig, key="spot_vix_chart", use_container_width=True)
    if vix_quote:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("VIX", f"{vix_quote['ltp']:.2f}", f"{vix_quote['change']:+.2f}")
        c2.metric("Day Range", f"{vix_quote['low']:.1f} – {vix_quote['high']:.1f}")
        c3.metric("Prev Close", f"{vix_quote['prev_close']:.2f}")
        zone = "High Fear" if vix_quote["ltp"] > 20 else ("Normal" if vix_quote["ltp"] > 13 else "Low")
        c4.metric("Fear Zone", zone)


def render_futures_data(spot_ltp: float, futures_data: dict, days_to_expiry: float):
    if not futures_data:
        st.info("Futures data unavailable.")
        return
    basis = calculate_futures_basis(spot_ltp, futures_data["ltp"], days_to_expiry)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Futures LTP", f"₹{futures_data['ltp']:,.2f}", f"{futures_data['change']:+.2f}")
    c2.metric("Basis", f"₹{basis['basis']:+.2f}", f"{basis['basis_pct']:+.3f}%")
    c3.metric("Annualized", f"{basis['annualized_pct']:+.2f}%")
    c4.metric("Futures OI", f"{futures_data['oi']:,}" if futures_data["oi"] else "N/A")
    c5.metric("Volume", f"{futures_data['volume']:,}" if futures_data["volume"] else "N/A")


def _classify_expiry(date_str: str, expiry_weekday: int) -> str:
    import calendar
    try:
        dt = datetime.strptime(date_str, "%d-%m-%Y")
    except ValueError:
        return "Weekly"
    last_day = calendar.monthrange(dt.year, dt.month)[1]
    d = dt.replace(day=last_day)
    while d.weekday() != expiry_weekday:
        d = d.replace(day=d.day - 1)
    return "Monthly" if dt.date() == d.date() else "Weekly"


def render_multi_expiry_oi(fetcher: FyersDataFetcher, expiry_list: list[dict]):
    if not expiry_list or len(expiry_list) < 2:
        st.info("Need at least 2 expiries for comparison.")
        return
    weekday = _active_profile().get("expiry_weekday", 3)
    classified = [{**e, "kind": _classify_expiry(e["date"], weekday)} for e in expiry_list]
    weekly = next((e for e in classified if e["kind"] == "Weekly"), classified[0])
    monthly = next((e for e in classified if e["kind"] == "Monthly"), classified[1])
    chain1 = st.session_state.get("_enriched_chain", pd.DataFrame())
    if chain1.empty:
        return
    cache_key, cache_ts_key = f"_multi_oi_{monthly['expiry']}", f"_multi_oi_ts_{monthly['expiry']}"
    now = datetime.now()
    chain2 = pd.DataFrame()
    if st.session_state.get(cache_ts_key) and (now - st.session_state[cache_ts_key]).total_seconds() < 300:
        chain2 = st.session_state.get(cache_key, pd.DataFrame())
    if chain2.empty:
        try:
            chain2 = fetcher.get_option_chain(expiry_ts=monthly["expiry"])
            st.session_state[cache_key] = chain2
            st.session_state[cache_ts_key] = now
        except Exception:
            st.warning("Failed to fetch second expiry chain.")
            return
    l1, l2 = f"{weekly['date']} ({weekly['kind']})", f"{monthly['date']} ({monthly['kind']})"
    comparison = compare_expiry_oi(chain1, chain2, l1, l2)
    c1, c2 = st.columns(2)
    c1.metric(f"{l1} PCR", f"{comparison[l1]['pcr']:.2f}")
    c2.metric(f"{l2} PCR", f"{comparison[l2]['pcr']:.2f}")


def render_signal_dashboard(signal: dict):
    score = signal["score"]
    bias = signal["bias"]
    color = "#26a69a" if score > 20 else "#ef5350" if score < -20 else "#ffab40"
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score,
        title={"text": bias, "font": {"size": 18}},
        number={"font": {"size": 36}},
        gauge={
            "axis": {"range": [-100, 100]},
            "bar": {"color": color},
            "steps": [
                {"range": [-100, -20], "color": "rgba(239,83,80,0.2)"},
                {"range": [-20, 20], "color": "rgba(255,171,64,0.15)"},
                {"range": [20, 100], "color": "rgba(38,166,154,0.2)"},
            ],
        },
    ))
    fig.update_layout(template="plotly_dark", height=220, margin=dict(t=40, b=10))
    st.plotly_chart(fig, key="signal_gauge_dashboard_main", use_container_width=True)
    cols = st.columns(len(signal["components"]))
    for i, comp in enumerate(signal["components"]):
        with cols[i]:
            st.metric(comp["name"], f"{comp['score']:+d}", f"wt: {comp['weight']}%",
                      delta_color="normal" if comp["score"] >= 0 else "inverse")
            st.caption(comp["detail"])


# ======================================================================
# Helpers for Price Action / Smart Money / Trade Boxes
# ======================================================================

def _get_cached_spot_candles(fetcher: FyersDataFetcher, resolution: str = "15", ttl_sec: int = 300) -> pd.DataFrame:
    _sfx = "" if resolution == "15" else f"_{resolution}"
    cache_key, cache_ts_key, cache_idx_key = f"_pa_spot_candles{_sfx}", f"_pa_spot_candles{_sfx}_ts", f"_pa_spot_candles{_sfx}_idx"
    profile = _active_profile()
    now = datetime.now()
    if (st.session_state.get(cache_ts_key)
            and (now - st.session_state[cache_ts_key]).total_seconds() < ttl_sec
            and st.session_state.get(cache_idx_key) == profile["name"]):
        cached = st.session_state.get(cache_key)
        if cached is not None and not cached.empty:
            return cached
    try:
        history = HistoryFetcher(fetcher.fyers, underlying=fetcher.underlying)
        candles = history.get_spot_candles((now - timedelta(days=5)).strftime("%Y-%m-%d"), now.strftime("%Y-%m-%d"), resolution=resolution)
        if not candles.empty:
            st.session_state[cache_key] = candles
            st.session_state[cache_ts_key] = now
            st.session_state[cache_idx_key] = profile["name"]
        return candles
    except Exception:
        return pd.DataFrame()


def _get_historical_atm_iv(spot: float, days: int = 30) -> list[float]:
    try:
        data_store.init_db()
        strike_step = _active_profile()["strike_step"]
        atm_strike = round(spot / strike_step) * strike_step
        from_dt, to_dt = datetime.now() - timedelta(days=days), datetime.now()
        ce_hist = data_store.get_option_history(atm_strike, "CE", from_dt, to_dt)
        pe_hist = data_store.get_option_history(atm_strike, "PE", from_dt, to_dt)
        if not ce_hist.empty and not pe_hist.empty:
            merged = pd.merge(ce_hist[["ts", "iv"]], pe_hist[["ts", "iv"]], on="ts", suffixes=("_ce", "_pe"))
            if not merged.empty:
                return [v for v in ((merged["iv_ce"] + merged["iv_pe"]) / 2).tolist() if v > 0]
        return []
    except Exception:
        return []


def _classify_oi_action(oi_change: float, price_change: float) -> str:
    if oi_change > 0 and price_change > 0:
        return "Long Buildup"
    elif oi_change > 0 and price_change <= 0:
        return "Short Buildup"
    elif oi_change < 0 and price_change < 0:
        return "Long Unwinding"
    elif oi_change < 0 and price_change >= 0:
        return "Short Covering"
    return "No Change"


def _buyer_fraction(change_pct: float) -> float:
    import math
    x = max(min(change_pct * 1.0, 10), -10)
    return 1.0 / (1.0 + math.exp(-x))


def _signal_to_legs(strategy: str, spot: float, offset: int = 200) -> list[tuple]:
    step = _active_profile()["strike_step"]
    atm = round(spot / step) * step
    mapping = {
        "Long Call (ATM)": [("BUY", "CE", 0)],
        "Bull Call Spread": [("BUY", "CE", 0), ("SELL", "CE", offset)],
        "Bull Put Spread (sell put)": [("SELL", "PE", 0), ("BUY", "PE", -offset)],
        "Long Put (ATM)": [("BUY", "PE", 0)],
        "Bear Put Spread": [("BUY", "PE", 0), ("SELL", "PE", -offset)],
        "Bear Call Spread (sell call)": [("SELL", "CE", 0), ("BUY", "CE", offset)],
        "Iron Condor (sell both sides)": [
            ("SELL", "CE", offset), ("BUY", "CE", offset + step),
            ("SELL", "PE", -offset), ("BUY", "PE", -(offset + step)),
        ],
        "Long Straddle": [("BUY", "CE", 0), ("BUY", "PE", 0)],
    }
    raw = mapping.get(strategy)
    return [(a, o, atm + off) for a, o, off in raw] if raw else []


def _premium_levels(entry: float, sl_pct: float = None, rr: float = None) -> dict:
    sl_pct = config.TRADE_SL_PCT if sl_pct is None else sl_pct
    rr = config.TRADE_RR if rr is None else rr
    _tick = lambda x: round(round(x / 0.05) * 0.05, 2)
    sl = _tick(entry * (1 - sl_pct))
    risk = entry - sl
    tp = _tick(entry + rr * risk)
    return {"entry": _tick(entry), "sl": sl, "tp": tp, "risk": round(risk, 2), "reward": round(tp - entry, 2)}


def _quick_store_path() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "quick_trades.json")


@st.cache_resource
def _quick_trade_store() -> dict:
    store = {"active": None, "history": [], "last_closed_dir": None}
    try:
        with open(_quick_store_path(), encoding="utf-8") as f:
            saved = json.load(f)
        store["active"] = saved.get("active")
        store["history"] = saved.get("history", [])
        store["last_closed_dir"] = saved.get("last_closed_dir")
    except Exception:
        pass
    return store


def _quick_store_save(store: dict):
    try:
        with open(_quick_store_path(), "w", encoding="utf-8") as f:
            json.dump(store, f, ensure_ascii=False)
    except Exception:
        pass


def _quick_close(store: dict, stt: dict, outcome: str, exit_price: float, now):
    if stt.get("t1_hit") and "TARGET" not in outcome:
        outcome += " (T1 pehle hit hua tha)"
    rec = dict(stt)
    rec.update({
        "outcome": outcome, "exit_price": round(exit_price, 2),
        "pnl_unit": round(exit_price - stt["entry"], 2),
        "closed_at": now.strftime("%d %b %H:%M:%S"), "closed_ts": now.timestamp(),
    })
    store["history"] = (store["history"] + [rec])[-200:]
    store["last_closed_dir"] = stt["direction"]
    store["active"] = None
    _quick_store_save(store)


def _outcome_color(outcome: str) -> str:
    return "#22c55e" if "TARGET" in outcome else ("#ef4444" if "SL" in outcome else "#f59e0b")


# ======================================================================
# Actionable Trade Cards
# ======================================================================

def _render_simple_trade_box(quick: dict, chain_df: pd.DataFrame = None, spot: float = 0, expiry_date: str = ""):
    st.markdown("<div style='font-size:0.98rem;font-weight:700;color:#f8fafc;margin:14px 0 6px 0;'>⚡ Simple Trade (10m + 15m confirmed)</div>", unsafe_allow_html=True)
    store = _quick_trade_store()
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    lot = _active_profile()["lot_size"]
    _tick = lambda x: round(round(x / 0.05) * 0.05, 2)

    def _ltp_of(stt):
        if chain_df is None or chain_df.empty:
            return 0.0
        cur = chain_df[(chain_df["strike"] == stt["strike"]) & (chain_df["option_type"] == stt["opt"])]
        return float(cur.iloc[0]["ltp"]) if not cur.empty else 0.0

    stt = store.get("active")
    if stt:
        ltp = _ltp_of(stt)
        if ltp > 0:
            stt["last_ltp"] = ltp
            if ltp <= stt["sl"]:
                _quick_close(store, stt, "SL HIT", stt["sl"], now)
            elif ltp >= stt["t2"]:
                if not stt.get("t1_hit"):
                    stt["t1_hit"], stt["t1_time"] = True, now.strftime("%H:%M:%S")
                _quick_close(store, stt, "TARGET 2 HIT", stt["t2"], now)
            elif ltp >= stt["t1"] and not stt.get("t1_hit"):
                stt["t1_hit"], stt["t1_time"] = True, now.strftime("%H:%M:%S")
                _quick_store_save(store)
        stt = store.get("active")
        if stt and now.timestamp() > stt["exit_ts"]:
            _quick_close(store, stt, "TIME EXPIRED", stt.get("last_ltp", stt["entry"]), now)
            stt = None

    direction = (quick or {}).get("direction")
    if store.get("last_closed_dir") and direction != store["last_closed_dir"]:
        store["last_closed_dir"] = None
        _quick_store_save(store)
    in_window = config.QUICK_ENTRY_START <= now.strftime("%H:%M") <= config.QUICK_ENTRY_END
    if (not stt and quick and not quick.get("missing") and direction and in_window
            and direction != store.get("last_closed_dir")
            and chain_df is not None and not chain_df.empty and spot > 0):
        strategy = "Long Call (ATM)" if direction == "BULLISH" else "Long Put (ATM)"
        legs = _signal_to_legs(strategy, spot)
        if legs:
            _a, opt, strike = legs[0]
            m = chain_df[(chain_df["strike"] == strike) & (chain_df["option_type"] == opt)]
            prem = float(m.iloc[0]["ltp"]) if not m.empty else 0
            if prem > 0:
                lv = _premium_levels(prem, config.QUICK_SL_PCT, config.QUICK_RR)
                exit_dt = now + pd.Timedelta(minutes=config.QUICK_HOLD_MIN)
                stt = {
                    "key": strategy, "opt": opt, "strike": float(strike), "direction": direction,
                    "entry": lv["entry"], "sl": lv["sl"],
                    "t1": _tick(lv["entry"] + config.QUICK_T1_R * lv["risk"]), "t2": lv["tp"],
                    "risk": lv["risk"], "t10": quick.get("t10", ""), "t15": quick.get("t15", ""),
                    "created_at": now.strftime("%d %b %Y, %H:%M:%S"),
                    "exit_by": exit_dt.strftime("%H:%M"), "exit_ts": exit_dt.timestamp(),
                    "t1_hit": False, "t1_time": "", "last_ltp": prem,
                }
                store["active"] = stt
                _quick_store_save(store)

    if stt:
        color = "#ef4444" if stt["opt"] == "PE" else "#22c55e"
        st.markdown(
            f"""
            <div class="ls-card">
              <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
                <div>
                  <span style="color:{color};font-size:1.05rem;font-weight:800;">
                    ⚡ BUY {stt['opt']} {stt['strike']:.0f} @ ₹{stt['entry']:.2f}
                  </span>
                  <div style="color:#94a3b8;font-size:0.8rem;margin-top:2px;">
                    T1: <b>₹{stt['t1']:.2f}</b> • T2: <b>₹{stt['t2']:.2f}</b> • SL: <b>₹{stt['sl']:.2f}</b>
                    &nbsp;|&nbsp; Exit by <b>{stt['exit_by']}</b>
                  </div>
                </div>
                <div style="text-align:right;">
                  <div style="font-size:0.7rem;color:#94a3b8;">Risk/lot</div>
                  <div style="font-size:1rem;font-weight:700;color:#f8fafc;">₹{stt['risk'] * lot:,.0f}</div>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button(f"📝 Paper Trade: {stt['key']}", key="pt_simple_box", type="primary", use_container_width=True):
            from paper_trading import place_order as _pt_box
            _pt_box(
                expiry_date=expiry_date, strike=stt["strike"], option_type=stt["opt"],
                action="BUY", lots=1, entry_price=stt["entry"], sl_price=stt["sl"],
                target_price=stt["t2"], strategy=stt["key"],
                notes=f"Quick 10m+15m signal {stt['created_at']}", lot_size=lot,
            )
            st.success("Paper trade placed. Paper Trading tab me dekho.")
    else:
        st.markdown(
            "<div class='ls-card' style='color:#94a3b8;font-size:0.84rem;'>No active 10m+15m confirmed trade right now.</div>",
            unsafe_allow_html=True,
        )

    hist = store.get("history", [])
    if st.toggle(f"📜 Old trades dikhao ({len(hist)})", key="show_old_quick_trades"):
        for h in list(reversed(hist))[:15]:
            oc = _outcome_color(h["outcome"])
            st.caption(f"BUY {h['opt']} {h['strike']:.0f} @ ₹{h['entry']:.2f} → **{h['outcome']}** ({h['pnl_unit']:+.2f}/unit)")


@st.cache_resource
def _confluence_store() -> dict:
    return cf.load_store()


def _render_confluence_box(candles15: pd.DataFrame, chain_df: pd.DataFrame,
                           spot: float, pcr_oi: float, max_pain: float, expiry_date: str = ""):
    store = _confluence_store()
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    lot = _active_profile()["lot_size"]
    strike_step = _active_profile()["strike_step"]
    sig = cf.compute_confluence(candles15, pcr_oi=pcr_oi, spot=spot, max_pain=max_pain)
    direction = sig["direction"]
    in_window = config.CONFLUENCE_ENTRY_START <= now.strftime("%H:%M") <= config.CONFLUENCE_ENTRY_END

    def _lookup(opt, strike):
        if chain_df is None or chain_df.empty:
            return 0.0
        strikes = pd.to_numeric(chain_df["strike"], errors="coerce")
        prices = pd.to_numeric(chain_df["ltp"], errors="coerce")
        types = chain_df["option_type"].astype(str).str.upper().str.strip()
        matches = prices[strikes.sub(float(strike)).abs().lt(0.01) & (types == str(opt).upper())].dropna()
        return float(matches.iloc[0]) if not matches.empty and float(matches.iloc[0]) > 0 else 0.0

    votes_text = f"{sig['bull']} bull / {sig['bear']} bear of {len(sig['votes'])}"
    if spot > 0:
        cf.step(store, direction=direction, spot=spot, strike_step=strike_step,
                lookup=_lookup, votes_text=votes_text, now=now, in_window=in_window)

    with st.expander(f"🧭 Confluence Trade — {direction or 'WAITING'} ({votes_text})", expanded=False):
        stt = store.get("active")
        if stt:
            st.markdown(f"**BUY {stt['opt']} {stt['strike']:.0f} @ ₹{stt['entry']:.2f}** | SL ₹{stt['sl']:.2f} | T1 ₹{stt['t1']:.2f} | T2 ₹{stt['t2']:.2f}")
            if st.button("📝 Paper Trade Confluence", key="pt_confluence_box", type="primary"):
                from paper_trading import place_order as _pt_box
                _pt_box(expiry_date=expiry_date, strike=stt["strike"], option_type=stt["opt"],
                        action="BUY", lots=1, entry_price=stt["entry"], sl_price=stt["sl"],
                        target_price=stt["t2"], strategy="Confluence 5-indicator", lot_size=lot)
                st.success("Paper trade placed.")
        rows = [{"Indicator": n, "Vote": {1: "▲ Bull", -1: "▼ Bear", 0: "– Neutral"}[v], "Detail": d} for n, v, d in sig["votes"]]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


# ======================================================================
# 2x2 Responsive Market Intelligence Cards + Trade Suggestion + Trap
# ======================================================================

def render_market_intelligence(df: pd.DataFrame, spot: float, pcr_data: dict,
                               spot_candles: pd.DataFrame = None,
                               expiry_date: str = "", quick_candles: tuple = None):
    calls = df[df["option_type"] == "CE"].copy()
    puts = df[df["option_type"] == "PE"].copy()
    pcr_oi = pcr_data["pcr_oi"]
    max_pain = calculate_max_pain(df)
    total_ce_oi_chg = calls["oi_change"].sum()
    total_pe_oi_chg = puts["oi_change"].sum()

    atm_strike = df.loc[(df["strike"] - spot).abs().idxmin(), "strike"]
    atm_calls = calls[calls["strike"] == atm_strike]
    atm_puts = puts[puts["strike"] == atm_strike]
    atm_ce_iv = atm_calls["iv"].iloc[0] if not atm_calls.empty and "iv" in atm_calls.columns else 0
    atm_pe_iv = atm_puts["iv"].iloc[0] if not atm_puts.empty and "iv" in atm_puts.columns else 0
    atm_iv = (atm_ce_iv + atm_pe_iv) / 2 if (atm_ce_iv + atm_pe_iv) > 0 else 0

    otm_calls, otm_puts = calls[calls["strike"] > spot], puts[puts["strike"] < spot]
    iv_skew = (otm_puts["iv"].mean() if not otm_puts.empty else 0) - (otm_calls["iv"].mean() if not otm_calls.empty else 0)
    imm_sup = puts.nlargest(1, "oi")["strike"].iloc[0] if not puts.empty else 0
    imm_res = calls.nlargest(1, "oi")["strike"].iloc[0] if not calls.empty else 0
    range_width = imm_res - imm_sup

    vol_status = "High" if atm_iv > 25 else ("Mod" if atm_iv > 15 else "Low")
    pcr_balanced = 0.7 <= pcr_oi <= 1.3
    low_vol = atm_iv < 20
    if pcr_balanced and low_vol:
        mkt_sig, sig_color, sig_bg = "RANGE-BOUND", "#f59e0b", "rgba(245,158,11,0.16)"
    elif not pcr_balanced or atm_iv > 22:
        mkt_sig, sig_color, sig_bg = "TRENDING", "#38bdf8", "rgba(56,189,248,0.16)"
    else:
        mkt_sig, sig_color, sig_bg = "TRANSITIONING", "#eab308", "rgba(234,179,8,0.16)"

    trend_data = detect_trend(spot_candles) if spot_candles is not None and not spot_candles.empty else {"trend": "UNKNOWN", "strength": 0}
    struct_data = detect_structure(spot_candles) if spot_candles is not None and not spot_candles.empty else {"structure": "UNCLEAR"}
    trend = trend_data.get("trend", "UNKNOWN")
    t_color, t_bg = ("#22c55e", "rgba(34,197,94,0.16)") if "UPTREND" in trend else (("#ef4444", "rgba(239,68,68,0.16)") if "DOWNTREND" in trend else ("#f59e0b", "rgba(245,158,11,0.16)"))
    t_icon = "▲" if "UPTREND" in trend else ("▼" if "DOWNTREND" in trend else "◆")
    struct = struct_data.get("structure", "UNCLEAR")
    s_color = "#22c55e" if "BULLISH" in struct else ("#ef4444" if "BEARISH" in struct else "#94a3b8")

    # Key Levels position badge
    if spot > 0 and abs(spot - imm_sup) / spot < 0.005:
        pos_lbl, pos_c, pos_bg = "AT SUPPORT", "#22c55e", "rgba(34,197,94,0.16)"
    elif spot > 0 and abs(spot - imm_res) / spot < 0.005:
        pos_lbl, pos_c, pos_bg = "AT RESISTANCE", "#ef4444", "rgba(239,68,68,0.16)"
    elif spot > imm_res:
        pos_lbl, pos_c, pos_bg = "ABOVE RES", "#f97316", "rgba(249,115,22,0.16)"
    elif spot < imm_sup:
        pos_lbl, pos_c, pos_bg = "BELOW SUP", "#f97316", "rgba(249,115,22,0.16)"
    else:
        pos_lbl, pos_c, pos_bg = "IN RANGE", "#94a3b8", "rgba(148,163,184,0.15)"

    # Smart Money calculations
    lot_size = _active_profile()["lot_size"]
    spot_data = st.session_state.get("_spot", {})
    spot_pct = ((spot_data["ltp"] - spot_data["open"]) / spot_data["open"] * 100) if isinstance(spot_data, dict) and spot_data.get("open", 0) > 0 else 0
    ce_bf, pe_bf = _buyer_fraction(spot_pct), _buyer_fraction(-spot_pct)
    for subset, bf in ((calls, ce_bf), (puts, pe_bf)):
        pd_col = subset["oi_change"].abs() * subset["ltp"] * lot_size
        fresh = subset["oi_change"] > 0
        subset["b_prem"] = np.where(fresh, pd_col * bf, 0.0)
        subset["w_prem"] = np.where(fresh, pd_col * (1 - bf), 0.0)
    bull_prem = calls["b_prem"].sum() + puts["w_prem"].sum()
    bear_prem = calls["w_prem"].sum() + puts["b_prem"].sum()
    total_fresh = bull_prem + bear_prem
    bull_pct = (bull_prem / total_fresh * 100) if total_fresh > 0 else 50
    bear_pct = 100 - bull_pct
    if bull_pct > 55:
        sm_lbl, sm_c, sm_bg = "● BULLISH", "#22c55e", "rgba(34,197,94,0.16)"
    elif bull_pct < 45:
        sm_lbl, sm_c, sm_bg = "● BEARISH", "#ef4444", "rgba(239,68,68,0.16)"
    else:
        sm_lbl, sm_c, sm_bg = "● NEUTRAL", "#f59e0b", "rgba(245,158,11,0.16)"

    # ---- SECTION HEADER ----
    st.markdown("<div style='font-size:0.98rem;font-weight:700;color:#e2e8f0;margin:10px 0 8px 0;'>Option Chain & Market Intelligence Cards</div>", unsafe_allow_html=True)

    # Row 1: Market State | Price Action
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        st.markdown(
            f"""
            <div class="ls-card">
              <div class="ls-card-title"><span>Market State</span></div>
              <div class="ls-row"><span class="ls-row-k">PCR (OI)</span><span class="ls-row-v">{pcr_oi:.3f}</span></div>
              <div class="ls-row"><span class="ls-row-k">ATM IV</span><span class="ls-row-v">{atm_iv:.1f}% ({vol_status})</span></div>
              <div class="ls-row"><span class="ls-row-k">IV Skew</span><span class="ls-row-v">{iv_skew:+.1f}%</span></div>
              <div class="ls-row"><span class="ls-row-k">Max Pain</span><span class="ls-row-v">₹{max_pain:,.0f}</span></div>
              <div class="ls-row"><span class="ls-row-k">Signal</span>
                <span class="ls-badge" style="background:{sig_bg};color:{sig_color};border:1px solid {sig_color};">{mkt_sig}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r1c2:
        st.markdown(
            f"""
            <div class="ls-card">
              <div class="ls-card-title"><span>Price Action</span>
                <span class="ls-badge" style="background:{t_bg};color:{t_color};border:1px solid {t_color};">{t_icon} {trend}</span>
              </div>
              <div class="ls-row"><span class="ls-row-k">Trend Strength</span><span class="ls-row-v">{trend_data.get('strength', 0)}/100</span></div>
              <div class="ls-row"><span class="ls-row-k">Recent Move</span><span class="ls-row-v" style="color:#22c55e;">{trend_data.get('recent_change_pct', 0):+.2f}%</span></div>
              <div class="ls-row"><span class="ls-row-k">Structure</span><span class="ls-row-v" style="color:{s_color};">{struct}</span></div>
              <div class="ls-row"><span class="ls-row-k">EMA Fast / Slow</span><span class="ls-row-v">{trend_data.get('ema_fast', 0):,.0f} / {trend_data.get('ema_slow', 0):,.0f}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Row 2: Key Levels | Smart Money Tracking
    r2c1, r2c2 = st.columns(2)
    with r2c1:
        st.markdown(
            f"""
            <div class="ls-card">
              <div class="ls-card-title"><span>Key Levels</span></div>
              <div class="ls-row"><span class="ls-row-k">Support (Put OI Max)</span><span class="ls-row-v">₹{imm_sup:,.0f}</span></div>
              <div class="ls-row"><span class="ls-row-k">Resistance (Call OI Max)</span><span class="ls-row-v">₹{imm_res:,.0f}</span></div>
              <div class="ls-row"><span class="ls-row-k">Position</span>
                <span class="ls-badge" style="background:{pos_bg};color:{pos_c};border:1px solid {pos_c};">{pos_lbl}</span>
              </div>
              <div class="ls-row"><span class="ls-row-k">Range Width</span><span class="ls-row-v">{range_width:,.0f} pts</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r2c2:
        st.markdown(
            f"""
            <div class="ls-card">
              <div class="ls-card-title"><span>Smart Money Tracking</span>
                <span class="ls-badge" style="background:{sm_bg};color:{sm_c};border:1px solid {sm_c};">{sm_lbl}</span>
              </div>
              <div class="ls-row"><span class="ls-row-k">Bullish Flow</span><span class="ls-row-v">₹{bull_prem/100000:,.1f}L</span></div>
              <div class="ls-row"><span class="ls-row-k">Bearish Flow</span><span class="ls-row-v">₹{bear_prem/100000:,.1f}L</span></div>
              <div class="ls-row"><span class="ls-row-k">Total Fresh OI</span><span class="ls-row-v">₹{total_fresh/100000:,.1f}L</span></div>
              <div class="ls-flow-bar">
                <div style="width:{bull_pct:.1f}%;background:#22c55e;"></div>
                <div style="width:{bear_pct:.1f}%;background:#ef4444;"></div>
              </div>
              <div style="display:flex;justify-content:space-between;font-size:0.75rem;">
                <span style="color:#22c55e;font-weight:700;">Bullish {bull_pct:.0f}%</span>
                <span style="color:#ef4444;font-weight:700;">Bearish {bear_pct:.0f}%</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ---- SIMPLE TRADE (10m + 15m confirmed) ----
    quick = confirm_quick_trade(quick_candles[0], quick_candles[1]) if quick_candles else None
    _render_simple_trade_box(quick, chain_df=df, spot=spot, expiry_date=expiry_date)

    # ---- CONFLUENCE (collapsed by default) ----
    _render_confluence_box(
        candles15=quick_candles[0] if quick_candles else None,
        chain_df=df, spot=spot, pcr_oi=pcr_oi, max_pain=max_pain, expiry_date=expiry_date,
    )

    # ---- TRADE SUGGESTION (Horizontal Leg Chips) ----
    st.markdown("<div style='font-size:0.98rem;font-weight:700;color:#f8fafc;margin:14px 0 6px 0;'>Trade Suggestion</div>", unsafe_allow_html=True)

    calls_sc, puts_sc = calls.copy(), puts.copy()
    _sc = lambda r: r.get("oi", 0) * 0.5 + r.get("volume", 0) * 0.3 + (1 / (r.get("spread", 0) + 0.05)) * 0.2
    calls_sc["_score"] = calls_sc.apply(_sc, axis=1)
    puts_sc["_score"] = puts_sc.apply(_sc, axis=1)
    otm_ce = calls_sc[calls_sc["strike"] > spot]
    otm_pe = puts_sc[puts_sc["strike"] < spot]
    best_ce = otm_ce.nlargest(1, "_score").iloc[0] if not otm_ce.empty else None
    best_pe = otm_pe.nlargest(1, "_score").iloc[0] if not otm_pe.empty else None
    all_strikes = sorted(df["strike"].unique())

    def _next_strike(strike, d=1):
        idx = all_strikes.index(strike) if strike in all_strikes else -1
        ni = idx + d
        return all_strikes[ni] if 0 <= ni < len(all_strikes) else strike + _active_profile()["strike_step"] * d

    strat = None
    if mkt_sig == "RANGE-BOUND" and best_ce is not None and best_pe is not None:
        sc_k, sp_k = best_ce["strike"], best_pe["strike"]
        bc_k, bp_k = _next_strike(sc_k, +1), _next_strike(sp_k, -1)
        bc_r = calls_sc[calls_sc["strike"] == bc_k]
        bp_r = puts_sc[puts_sc["strike"] == bp_k]
        bc_p = float(bc_r["ltp"].iloc[0]) if not bc_r.empty else 0.0
        bp_p = float(bp_r["ltp"].iloc[0]) if not bp_r.empty else 0.0
        net_cr = (float(best_ce["ltp"]) + float(best_pe["ltp"])) - (bc_p + bp_p)
        strat = {
            "name": "Iron Condor",
            "legs": [
                {"action": "SELL", "type": "CE", "strike": sc_k, "premium": float(best_ce["ltp"])},
                {"action": "BUY", "type": "CE", "strike": bc_k, "premium": bc_p},
                {"action": "SELL", "type": "PE", "strike": sp_k, "premium": float(best_pe["ltp"])},
                {"action": "BUY", "type": "PE", "strike": bp_k, "premium": bp_p},
            ],
            "net_credit": net_cr,
        }

    if strat:
        leg_html = "".join(
            f"<div class='ls-leg-card'>"
            f"<div style='font-size:0.75rem;font-weight:700;color:{'#ef4444' if l['action']=='SELL' else '#22c55e'};'>"
            f"{l['action']} {l['type']}</div>"
            f"<div style='font-size:0.88rem;font-weight:700;color:#f8fafc;'>{l['strike']:,.0f} @ {l['premium']:.2f}</div>"
            f"</div>"
            for l in strat["legs"]
        )
        st.markdown(
            f"""
            <div class="ls-card">
              <div class="ls-card-title"><span>🛡️ {strat['name']}</span></div>
              <div class="ls-leg-grid">{leg_html}</div>
              <div class="ls-row" style="margin-top:6px;">
                <span class="ls-row-k">Net Credit</span>
                <span class="ls-row-v" style="color:#f8fafc;">₹{strat['net_credit']:,.2f}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button(f"📝 Paper Trade: {strat['name']}", key="pt_suggestion_0", type="primary", use_container_width=True):
            import uuid
            from paper_trading import place_order as _pt_place
            gid = uuid.uuid4().hex[:12]
            for l in strat["legs"]:
                if l["premium"] > 0:
                    _pt_place(
                        expiry_date=expiry_date, strike=l["strike"], option_type=l["type"],
                        action=l["action"], lots=1, entry_price=l["premium"],
                        strategy=strat["name"], group_id=gid, lot_size=lot_size,
                    )
            st.success(f"Paper trade placed: {strat['name']} ({len(strat['legs'])} legs)")
    else:
        st.markdown("<div class='ls-card' style='color:#94a3b8;font-size:0.84rem;'>Monitor — No strong edge right now.</div>", unsafe_allow_html=True)

    # ---- TRAP DETECTOR BANNER ----
    st.markdown("<div style='font-size:0.98rem;font-weight:700;color:#f8fafc;margin:14px 0 6px 0;'>Trap Detector</div>", unsafe_allow_html=True)
    traps = []
    for res_k in calls.nlargest(3, "oi")["strike"].tolist():
        if spot > res_k:
            row = calls[calls["strike"] == res_k]
            if not row.empty and row["oi_change"].iloc[0] > 0:
                traps.append(f"BULL TRAP DETECTED @ ₹{res_k:,.0f} (Call OI +{row['oi_change'].iloc[0]:,.0f})")
    for sup_k in puts.nlargest(3, "oi")["strike"].tolist():
        if spot < sup_k:
            row = puts[puts["strike"] == sup_k]
            if not row.empty and row["oi_change"].iloc[0] > 0:
                traps.append(f"BEAR TRAP DETECTED @ ₹{sup_k:,.0f} (Put OI +{row['oi_change'].iloc[0]:,.0f})")

    if traps:
        for t in traps:
            st.markdown(
                f"<div style='background:rgba(239,68,68,0.14);border:1px solid #ef4444;border-radius:10px;"
                f"padding:10px 14px;color:#fca5a5;font-size:0.86rem;font-weight:700;margin-bottom:8px;'>"
                f"🐂 Trap Detector: {t}</div>",
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            "<div style='background:rgba(34,197,94,0.1);border:1px solid rgba(34,197,94,0.35);border-radius:10px;"
            "padding:10px 14px;color:#86efac;font-size:0.84rem;'>✅ No Traps Detected — Price respecting OI levels.</div>",
            unsafe_allow_html=True,
        )


# ======================================================================
# Main Dashboard Flow
# ======================================================================

def render_dashboard(fetcher: FyersDataFetcher, settings: dict):
    data = _fetch_shared_data(fetcher, settings["strike_count"], settings["selected_expiry_ts"])
    if data is None:
        st.error("Failed to fetch data. Check API credentials and network connection.")
        return
    spot, chain_df = data["spot"], data["chain_df"]
    if chain_df.empty or (chain_df["strike"] == 0).all():
        st.warning("No valid option chain data returned.")
        return

    T = time_to_expiry(settings["selected_expiry_date"]) if settings["selected_expiry_date"] else 1 / 365.25
    chain_df = enrich_with_greeks(chain_df, spot["ltp"], config.RISK_FREE_RATE, T)
    st.session_state["_enriched_chain"] = chain_df
    st.session_state["_spot"] = spot
    st.session_state["_expiry_data"] = data["expiry_list"]
    st.session_state["_expiry_date"] = settings["selected_expiry_date"]

    @st.fragment(run_every=timedelta(seconds=config.REFRESH_INTERVAL_SEC))
    def _live_data_refresh():
        provider = st.session_state.get("_live_data_provider")
        now = datetime.now()
        if provider is None:
            try:
                live_spot = fetcher.get_spot_quote()
                st.session_state["_spot"] = live_spot
            except Exception:
                live_spot = spot
            render_spot_header(live_spot, index_name=_active_profile()["name"])
            st.markdown(f"<div style='text-align:center;font-size:0.75rem;color:#94a3b8;margin-bottom:6px;'>● REST Mode • {now.strftime('%H:%M:%S')}</div>", unsafe_allow_html=True)
            return

        last_rest = st.session_state.get("_last_rest_refresh")
        if last_rest is None or (now - last_rest).total_seconds() > config.CHAIN_REST_REFRESH_SEC:
            try:
                provider.refresh_chain(fetcher)
                st.session_state["_last_rest_refresh"] = now
            except Exception:
                pass

        latest = provider.get_latest()
        if latest is not None and latest["spot"] is not None:
            live_spot = latest["spot"]
            enriched = enrich_with_greeks(latest["chain_df"], live_spot["ltp"], config.RISK_FREE_RATE, T)
            st.session_state["_enriched_chain"] = enriched
            st.session_state["_spot"] = live_spot
            st.session_state["_expiry_data"] = latest["expiry_list"]
            render_spot_header(live_spot, index_name=_active_profile()["name"])
            status = provider.status()
            age = (now - latest["fetch_time"]).total_seconds() if latest["fetch_time"] else 999
            if not status["connected"]:
                st.markdown("<div style='text-align:center;font-size:0.75rem;color:#ef4444;'>● WebSocket Disconnected — Reconnecting...</div>", unsafe_allow_html=True)
            elif age > config.LIVE_DATA_STALE_SEC:
                st.markdown(f"<div style='text-align:center;font-size:0.75rem;color:#f59e0b;'>● Data {int(age)}s old • Check connection</div>", unsafe_allow_html=True)
            else:
                st.markdown(f"<div style='text-align:center;font-size:0.75rem;color:#22c55e;'>● Live WebSocket Connected • {latest['fetch_time'].strftime('%H:%M:%S')}</div>", unsafe_allow_html=True)
        else:
            render_spot_header(spot, index_name=_active_profile()["name"])

    _live_data_refresh()

    spot_candles = _get_cached_spot_candles(fetcher)
    vix_candles = _get_cached_vix_candles(fetcher)
    try:
        vix_quote = fetcher.get_vix_quote()
    except Exception:
        vix_quote = None
    profile = _active_profile()
    try:
        futures_data = fetcher.get_futures_quote(futures_prefix=profile.get("futures_prefix"))
    except Exception:
        futures_data = None
    days_to_expiry = T * 365.25

    @st.fragment(run_every=timedelta(seconds=5))
    def _live_chain_sections():
        live_chain = st.session_state.get("_enriched_chain", chain_df)
        live_spot = st.session_state.get("_spot", spot)
        live_spot_ltp = live_spot["ltp"] if isinstance(live_spot, dict) else live_spot

        pcr_data = calculate_pcr(live_chain)
        max_pain = calculate_max_pain(live_chain)
        trend = detect_trend(spot_candles) if not spot_candles.empty else {}
        structure = detect_structure(spot_candles) if not spot_candles.empty else {}
        strike_step = profile.get("strike_step", 50)
        atm_k = round(live_spot_ltp / strike_step) * strike_step
        ac = live_chain[(live_chain["strike"] == atm_k) & (live_chain["option_type"] == "CE")]
        ap = live_chain[(live_chain["strike"] == atm_k) & (live_chain["option_type"] == "PE")]
        atm_iv = ((ac["iv"].iloc[0] if not ac.empty and "iv" in ac.columns else 0) +
                  (ap["iv"].iloc[0] if not ap.empty and "iv" in ap.columns else 0)) / 2
        iv_ctx = compute_iv_context(atm_iv, _get_historical_atm_iv(live_spot_ltp))
        futures_basis = calculate_futures_basis(live_spot_ltp, futures_data["ltp"], days_to_expiry) if futures_data else None
        signal = generate_composite_signal(
            trend=trend, structure=structure, iv_ctx=iv_ctx,
            pcr_oi=pcr_data["pcr_oi"], spot=live_spot_ltp, max_pain=max_pain,
            vix_ltp=vix_quote["ltp"] if vix_quote else None, futures_basis=futures_basis,
        )

        # 1. Unified Love Signals Top Card
        render_options_signal_ui(
            chain=live_chain, spot=live_spot_ltp,
            trend=trend, structure=structure,
            composite_score=signal.get("score"),
        )

        # 2. Primary 2x2 Intelligence Cards + Trade Boxes + Trap Detector
        _q15 = _get_cached_spot_candles(fetcher, "15", ttl_sec=60)
        _q10 = _get_cached_spot_candles(fetcher, "10", ttl_sec=60)
        render_market_intelligence(
            live_chain, live_spot_ltp, pcr_data, spot_candles,
            expiry_date=settings["selected_expiry_date"],
            quick_candles=(_q15, _q10),
        )

        # 3. Heavy analytics collapsed by default
        with st.expander("Trade Signal Gauge", expanded=False):
            render_signal_dashboard(signal)
        with st.expander("🤖 AI Trade Check", expanded=False):
            ai = ai_trade_check(profile.get("name", "NIFTY 50"), {
                "spot": live_spot_ltp, "pcr_oi": pcr_data.get("pcr_oi"),
                "max_pain": max_pain, "trend": trend, "structure": structure,
                "iv_context": iv_ctx, "composite_signal": signal,
            })
            st.markdown(f"**Verdict:** {ai.get('verdict', 'WAIT')} | **Confidence:** {ai.get('confidence', 0)}%")
            st.write(ai.get("reason", ""))
            st.caption(ai.get("disclaimer", "AI suggestion only."))
        with st.expander("Spot Price & India VIX", expanded=False):
            render_spot_vix_chart(spot_candles, vix_candles, vix_quote)
        with st.expander("Futures Data", expanded=False):
            render_futures_data(live_spot_ltp, futures_data, days_to_expiry)
        with st.expander("Option Chain", expanded=False):
            render_option_chain_table(live_chain, live_spot_ltp)
        with st.expander("Open Interest Analysis", expanded=False):
            render_oi_analysis(live_chain, live_spot_ltp)
        with st.expander("Multi-Expiry OI Comparison", expanded=False):
            render_multi_expiry_oi(fetcher, st.session_state.get("_expiry_data", data["expiry_list"]))
        with st.expander("Option Greeks & IV", expanded=False):
            render_greeks(live_chain, live_spot_ltp)
        with st.expander("Volume & Spread Analysis", expanded=False):
            render_volume_price(live_chain, live_spot_ltp)

    _live_chain_sections()


def main():
    with st.sidebar:
        index_name = st.selectbox("Index", list(config.INDEX_PROFILES.keys()), key="index_selector")
        profile = config.INDEX_PROFILES[index_name]
        st.session_state["_index_profile"] = profile
        st.divider()

    tab_dashboard, tab_backtest, tab_paper, tab_migrate = st.tabs(
        ["Live Dashboard", "Backtest", "Paper Trading", "DB Migration"]
    )
    token = check_auth()
    if not token:
        return

    fetcher = FyersDataFetcher(token, underlying=profile["underlying"], options_symbol=profile["options_symbol"])
    settings = render_sidebar(fetcher)

    provider_key = "_live_data_provider"
    provider = st.session_state.get(provider_key)
    if provider is not None and provider._underlying != profile["underlying"]:
        provider.stop()
        provider = None
        st.session_state.pop(provider_key, None)

    if provider is None:
        try:
            provider = LiveDataProvider(
                access_token=token, underlying=profile["underlying"],
                options_symbol=profile["options_symbol"], strike_count=settings["strike_count"],
                expiry_ts=settings["selected_expiry_ts"], index_name=profile["name"],
                futures_prefix=profile.get("futures_prefix"),
            )
            provider.start(fetcher)
            st.session_state[provider_key] = provider
        except Exception as e:
            st.sidebar.warning(f"WebSocket init failed: {e}. Using REST fallback.")
    else:
        provider.update_params(
            strike_count=settings["strike_count"], expiry_ts=settings["selected_expiry_ts"],
            index_name=profile["name"], futures_prefix=profile.get("futures_prefix"),
        )

    with tab_dashboard:
        render_dashboard(fetcher, settings)
    with tab_backtest:
        render_backtest_tab(fetcher)
    with tab_paper:
        render_paper_trading_tab(fetcher)
    with tab_migrate:
        st.info("Upload local `market_data.db` in DB Migration tab when PostgreSQL is configured.")


if __name__ == "__main__":
    main()
