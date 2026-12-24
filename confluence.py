"""6-of-10 indicator confluence engine for the 'Confluence Trade' box.

Pure logic (no Streamlit imports) so it can be tested on its own.
A trade fires only when at least 6 (CONFLUENCE_MIN_VOTES) indicators point the
same way on the 15-min spot candles (plus OI/max-pain/futures where given)
AND the signal persists for CONFLUENCE_CONFIRM_BARS consecutive refreshes.
"""
import json
import os

import numpy as np
import pandas as pd

import config
from price_action import detect_structure

STORE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "confluence_trades.json")
TICK = 0.05
DEFAULT_MIN_VOTES = 6


def _tick(x: float) -> float:
    return round(round(x / TICK) * TICK, 2)


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    return rsi.mask((loss == 0) & (gain > 0), 100.0)


def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()


def _resolve_min_votes(min_votes: int = None) -> int:
    if min_votes is not None:
        return int(min_votes)
    cfg_val = getattr(config, "CONFLUENCE_MIN_VOTES", DEFAULT_MIN_VOTES)
    return DEFAULT_MIN_VOTES if cfg_val is None else int(cfg_val)


def compute_confluence(candles: pd.DataFrame, pcr_oi: float = None,
                       spot: float = 0.0, max_pain: float = 0.0,
                       futures_basis_pct: float = None,
                       min_votes: int = None) -> dict:
    min_votes = _resolve_min_votes(min_votes)
    empty = {"direction": None, "bull": 0, "bear": 0, "votes": [], "reason": ""}
    if candles is None or len(candles) < 30:
        empty["reason"] = "15-min candles kam hain (30 chahiye)"
        return empty

    df = candles.copy()
    close = df["close"]
    last = float(close.iloc[-1])
    votes = []

    st_ = detect_structure(df).get("structure", "UNCLEAR")
    v = 1 if "BULLISH" in st_ else -1 if "BEARISH" in st_ else 0
    votes.append(("Price action (HH/HL / LH/LL)", v, st_))

    prior = df.iloc[-11:-1]
    if len(prior) >= 10:
        v = 1 if last > prior["high"].max() else -1 if last < prior["low"].min() else 0
        detail = f"close {last:,.0f} vs range {prior['low'].min():,.0f}-{prior['high'].max():,.0f}"
    else:
        v, detail = 0, "data kam"
    votes.append(("Higher high / lower low breakout", v, detail))

    e9, e21 = _ema(close, 9).iloc[-1], _ema(close, 21).iloc[-1]
    v = 1 if e9 > e21 else -1 if e9 < e21 else 0
    votes.append(("EMA 9 vs EMA 21", v, f"{e9:,.0f} / {e21:,.0f}"))

    e50 = _ema(close, 50).iloc[-1]
    v = 1 if last > e50 else -1
    votes.append(("Price vs EMA 50", v, f"{last:,.0f} vs {e50:,.0f}"))

    rsi = _rsi(close).iloc[-1]
    if pd.isna(rsi):
        v = 0
    else:
        v = 1 if rsi > 55 else -1 if rsi < 45 else 0
    votes.append(("RSI (14)", v, "n/a" if pd.isna(rsi) else f"{rsi:.1f}"))

    macd = _ema(close, 12) - _ema(close, 26)
    hist = (macd - _ema(macd, 9)).iloc[-1]
    v = 1 if hist > 0 else -1 if hist < 0 else 0
    votes.append(("MACD histogram", v, f"{hist:+.2f}"))

    last3 = df.tail(3)
    green = int((last3["close"] > last3["open"]).sum())
    v = 1 if green >= 2 else -1
    votes.append(("Last 3 candles momentum", v, f"{green}/3 green"))

    if pcr_oi is None:
        v, detail = 0, "N/A"
    else:
        v = 1 if pcr_oi > 1.1 else -1 if pcr_oi < 0.9 else 0
        detail = f"PCR {pcr_oi:.2f}"
    votes.append(("PCR (OI)", v, detail))

    if max_pain and max_pain > 0 and spot > 0:
        d = (spot - max_pain) / max_pain * 100
        v = 1 if d < -0.2 else -1 if d > 0.2 else 0
        detail = f"spot {d:+.2f}% from max pain {max_pain:,.0f}"
    else:
        v, detail = 0, "N/A"
    votes.append(("Spot vs Max Pain", v, detail))

    if futures_basis_pct is None:
        v, detail = 0, "N/A"
    else:
        v = 1 if futures_basis_pct > 0.1 else -1 if futures_basis_pct < -0.1 else 0
        detail = f"basis {futures_basis_pct:+.3f}%"
    votes.append(("Futures basis", v, detail))

    bull = sum(1 for _, v, _ in votes if v > 0)
    bear = sum(1 for _, v, _ in votes if v < 0)
    direction = None
    if bull >= min_votes and bull > bear:
        direction = "BULLISH"
    elif bear >= min_votes and bear > bull:
        direction = "BEARISH"

    return {"direction": direction, "bull": bull, "bear": bear,
            "votes": votes, "reason": ""}


def pick_strike(direction: str, spot: float, strike_step: int,
                mode: str = "ATM") -> tuple[str, int]:
    """BULLISH -> CE, BEARISH -> PE. mode: ATM / ITM1 / OTM1."""
    atm = int(round(spot / strike_step) * strike_step)
    off = {"ITM1": -strike_step, "ATM": 0, "OTM1": strike_step}.get(mode, 0)
    if direction == "BULLISH":
        return "CE", atm + off
    return "PE", atm - off


def premium_levels(entry: float, sl_points: float, t1_points: float,
                   t2_points: float) -> dict:
    """Fixed option-premium levels: small SL, wider absolute-point targets."""
    entry = _tick(entry)
    sl = _tick(max(TICK, entry - max(TICK, float(sl_points))))
    risk = round(entry - sl, 2)
    return {
        "entry": entry,
        "sl": sl,
        "risk": risk,
        "t1": _tick(entry + max(TICK, float(t1_points))),
        "t2": _tick(entry + max(float(t1_points), float(t2_points))),
    }


def load_store(path: str = STORE_PATH) -> dict:
    store = {
        "active": None,
        "history": [],
        "prev_dir": None,
        "pending_dir": None,
        "confirm_dir": None,
        "confirm_count": 0,
        "last_opened_dir": None,
        "last_block_reason": "",
        "last_closed_ts": 0.0,
    }
    try:
        with open(path, encoding="utf-8") as f:
            saved = json.load(f)
        for k in store:
            if k in saved:
                store[k] = saved[k]
        if ("pending_dir" not in saved and not store.get("active")
                and not store.get("history") and store.get("prev_dir")):
            store["pending_dir"] = store["prev_dir"]
    except Exception:
        pass
    return store


def save_store(store: dict, path: str = STORE_PATH):
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(store, f, ensure_ascii=False)
    except Exception:
        pass


def _close(store: dict, outcome: str, exit_price: float, now_ts: float, now_str: str) -> dict:
    stt = store["active"]
    if stt.get("t1_hit") and "TARGET" not in outcome:
        outcome += " (T1 pehle hit hua tha)"
    rec = dict(stt)
    rec.update({
        "outcome": outcome,
        "exit_price": round(exit_price, 2),
        "pnl_unit": round(exit_price - stt["entry"], 2),
        "closed_at": now_str,
        "closed_ts": now_ts,
    })
    store["history"] = (store["history"] + [rec])[-200:]
    store["active"] = None
    store["last_closed_ts"] = now_ts
    return rec


def _check_active(store: dict, ltp: float, now_ts: float, now_str: str,
                  signal_dir: str = None, flip_confirmed: bool = False):
    stt = store.get("active")
    if not stt:
        return None
    if ltp and ltp > 0:
        stt["last_ltp"] = ltp
        if ltp <= stt["sl"]:
            return _close(store, "SL HIT", stt["sl"], now_ts, now_str)
        if ltp >= stt["t2"]:
            return _close(store, "TARGET 2 HIT", stt["t2"], now_ts, now_str)
        if ltp >= stt["t1"] and not stt.get("t1_hit"):
            stt["t1_hit"], stt["t1_time"] = True, now_str
            # After T1, protect the position: move SL to entry (break-even).
            stt["sl"] = max(float(stt["sl"]), float(stt["entry"]))
        if signal_dir and signal_dir != stt["direction"] and flip_confirmed:
            return _close(store, "SIGNAL FLIP (confirmed ulta confluence)", ltp, now_ts, now_str)
    if now_ts >= stt["exit_ts"]:
        return _close(store, "TIME EXPIRED", stt.get("last_ltp", stt["entry"]), now_ts, now_str)
    return None


def step(store: dict, *, direction: str, spot: float, strike_step: int,
         lookup, votes_text: str, now: pd.Timestamp, in_window: bool) -> list:
    """Advance the trade state with multi-bar confirmation to reduce whipsaws."""
    now_ts, now_str = now.timestamp(), now.strftime("%H:%M:%S")
    events = []
    prev = store.get("prev_dir")

    if direction != prev:
        store["pending_dir"] = direction
    store["prev_dir"] = direction

    # Multi-bar confirmation counter
    need_bars = max(1, int(getattr(config, "CONFLUENCE_CONFIRM_BARS", 2)))
    if direction and direction == store.get("confirm_dir"):
        store["confirm_count"] = store.get("confirm_count", 0) + 1
    else:
        store["confirm_dir"] = direction
        store["confirm_count"] = 1 if direction else 0
    confirmed = bool(direction) and store["confirm_count"] >= need_bars

    stt = store.get("active")
    if stt:
        rec = _check_active(
            store,
            lookup(stt["opt"], stt["strike"]),
            now_ts,
            now_str,
            signal_dir=direction,
            flip_confirmed=confirmed,
        )
        if rec:
            events.append(("closed", rec))

    gap_ok = now_ts - store.get("last_closed_ts", 0.0) >= config.CONFLUENCE_COOLDOWN_MIN * 60
    pending = store.get("pending_dir")
    min_votes = _resolve_min_votes()
    if store.get("active") is None and pending and pending == direction:
        if not confirmed:
            store["last_block_reason"] = f"Confirmation pending ({store['confirm_count']}/{need_bars})"
        elif not in_window:
            store["last_block_reason"] = "Entry window ke bahar — signal pending hai"
        elif not gap_ok:
            remaining = max(0, int(config.CONFLUENCE_COOLDOWN_MIN * 60 -
                                  (now_ts - store.get("last_closed_ts", 0.0))))
            store["last_block_reason"] = f"Cooldown active — {remaining}s baaki"
        else:
            opt, strike = pick_strike(direction, spot, strike_step, config.CONFLUENCE_STRIKE)
            entry = lookup(opt, strike)
            if entry > 0:
                lv = premium_levels(entry, config.CONFLUENCE_SL_POINTS,
                                    config.CONFLUENCE_T1_POINTS,
                                    config.CONFLUENCE_T2_POINTS)
                exit_dt = now + pd.Timedelta(minutes=config.CONFLUENCE_HOLD_MIN)
                store["active"] = {
                    "opt": opt, "strike": float(strike), "direction": direction,
                    "entry": lv["entry"], "sl": lv["sl"], "t1": lv["t1"], "t2": lv["t2"],
                    "risk": lv["risk"], "votes": votes_text,
                    "created_at": now.strftime("%d %b %H:%M:%S"),
                    "created_ts": now_ts,
                    "exit_by": exit_dt.strftime("%H:%M"), "exit_ts": exit_dt.timestamp(),
                    "t1_hit": False, "t1_time": "", "last_ltp": entry,
                }
                events.append(("opened", store["active"]))
                store["pending_dir"] = None
                store["last_opened_dir"] = direction
                store["last_block_reason"] = ""
            else:
                store["last_block_reason"] = f"Option premium unavailable: {opt} {strike} — next refresh par retry hoga"
    elif not direction:
        store["last_block_reason"] = f"{min_votes}+ same-direction indicator votes nahi hain"
    elif store.get("active") is not None:
        store["last_block_reason"] = "Ek trade already active hai"
    elif store.get("pending_dir") is None:
        store["last_block_reason"] = "Same signal par duplicate entry roki gayi hai"

    save_store(store)
    return events
