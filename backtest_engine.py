"""Backtesting engine for NIFTY option strategies.

Hybrid approach:
  1. Uses locally collected option chain data (SQLite) when available
  2. Falls back to Black-Scholes synthetic pricing from NIFTY spot candles
  3. Adds realistic execution costs (slippage + brokerage + STT estimate)
"""

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

import config
import data_store
from metrics import bs_price


def determine_atm_strike(spot_price: float, step: int = None) -> int:
    if step is None:
        step = config.NIFTY_STRIKE_STEP
    return int(round(spot_price / step) * step)


def generate_weekly_expiries(start: date, end: date,
                             expiry_weekday: int = 3) -> list[date]:
    expiries = []
    d = start
    while d.weekday() != expiry_weekday:
        d += timedelta(days=1)
    while d <= end:
        expiries.append(d)
        d += timedelta(weeks=1)
    return expiries


def entry_date_for_expiry(expiry: date, days_before: int = 4) -> date:
    d = expiry - timedelta(days=days_before)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


@dataclass
class Leg:
    action: str       # "BUY" or "SELL"
    option_type: str  # "CE" or "PE"
    strike_offset: int  # offset from ATM in points

    @property
    def direction(self) -> int:
        return 1 if self.action == "BUY" else -1


def construct_strategy_legs(strategy: str, ce_offset: int = 200,
                            pe_offset: int = 200,
                            wing_width: int = 50) -> list[Leg]:
    if strategy == "Long Call":
        return [Leg("BUY", "CE", ce_offset)]
    elif strategy == "Long Put":
        return [Leg("BUY", "PE", -pe_offset)]
    elif strategy == "Long Straddle":
        return [Leg("BUY", "CE", 0), Leg("BUY", "PE", 0)]
    elif strategy == "Long Strangle":
        return [Leg("BUY", "CE", ce_offset), Leg("BUY", "PE", -pe_offset)]
    elif strategy == "Bull Call Spread":
        return [Leg("BUY", "CE", 0), Leg("SELL", "CE", ce_offset)]
    elif strategy == "Bear Put Spread":
        return [Leg("BUY", "PE", 0), Leg("SELL", "PE", -pe_offset)]
    elif strategy == "Bull Put Spread":
        return [Leg("SELL", "PE", 0), Leg("BUY", "PE", -pe_offset)]
    elif strategy == "Bear Call Spread":
        return [Leg("SELL", "CE", 0), Leg("BUY", "CE", ce_offset)]
    elif strategy == "Iron Condor":
        return [
            Leg("SELL", "CE", ce_offset),
            Leg("BUY", "CE", ce_offset + wing_width),
            Leg("SELL", "PE", -pe_offset),
            Leg("BUY", "PE", -(pe_offset + wing_width)),
        ]
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def _get_option_prices_from_db(strike: float, option_type: str,
                               entry_dt: date, expiry: date) -> pd.DataFrame | None:
    from_dt = datetime.combine(entry_dt, datetime.min.time())
    to_dt = datetime.combine(expiry, datetime.max.time().replace(microsecond=0))
    expiry_str = expiry.strftime("%Y-%m-%d")

    df = data_store.get_option_history(strike, option_type, from_dt, to_dt, expiry_str)
    if df.empty or len(df) < 2:
        return None
    return df


def _compute_bs_prices(spot_candles: pd.DataFrame, strike: int,
                       option_type: str, expiry: date,
                       iv: float, r: float) -> pd.DataFrame:
    expiry_dt = datetime.combine(expiry, datetime.min.time()).replace(hour=15, minute=30)
    results = []
    for _, row in spot_candles.iterrows():
        ts = row["timestamp"]
        spot = row["close"]
        T = max((expiry_dt - ts).total_seconds() / (365.25 * 86400), 0)
        if T <= 0:
            price = max(spot - strike, 0) if option_type == "CE" else max(strike - spot, 0)
        else:
            price = bs_price(spot, strike, T, r, iv, option_type)
        results.append({"ts": ts, "ltp": price, "spot_price": spot})
    return pd.DataFrame(results)


@dataclass
class TradeResult:
    expiry: date
    entry_date: date
    atm_strike: int
    legs_detail: list[dict]
    total_pnl: float
    exit_reason: str
    data_source: str = ""
    peak_pnl: float = 0
    trough_pnl: float = 0


@dataclass
class BacktestResult:
    strategy_name: str
    params: dict
    trades: list[TradeResult] = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    equity_curve: list[float] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def simulate_single_expiry(spot_candles: pd.DataFrame, expiry: date,
                           atm_strike: int, legs: list[Leg], lot_size: int,
                           stop_loss_pct: float, target_pct: float,
                           entry_dt: date, iv: float,
                           slippage_pts: float = 0, brokerage_per_lot: float = 0,
                           r: float = None) -> TradeResult:
    if r is None:
        r = config.RISK_FREE_RATE

    candles = spot_candles[spot_candles["timestamp"].dt.date >= entry_dt].copy()
    if candles.empty:
        return TradeResult(
            expiry=expiry, entry_date=entry_dt, atm_strike=atm_strike,
            legs_detail=[{"error": "no spot candles for entry period"}],
            total_pnl=0, exit_reason="skipped",
        )
    candles = candles.reset_index(drop=True)

    leg_info = []
    data_sources = set()

    for leg in legs:
        strike = atm_strike + leg.strike_offset
        db_data = _get_option_prices_from_db(strike, leg.option_type, entry_dt, expiry)
        if db_data is not None and len(db_data) >= 2:
            prices = db_data.rename(columns={"ts": "timestamp"})
            data_sources.add("db")
        else:
            prices = _compute_bs_prices(candles, strike, leg.option_type, expiry, iv, r)
            prices = prices.rename(columns={"ts": "timestamp"})
            data_sources.add("bs_model")

        if prices.empty:
            return TradeResult(
                expiry=expiry, entry_date=entry_dt, atm_strike=atm_strike,
                legs_detail=[{"error": f"no price data for {leg.option_type} {strike}"}],
                total_pnl=0, exit_reason="skipped",
            )

        leg_info.append({
            "leg": leg,
            "strike": strike,
            "prices": prices,
            "entry_price": prices.iloc[0]["ltp"],
        })

    if data_sources == {"db"}:
        source = "db"
    elif data_sources == {"bs_model"}:
        source = "bs_model"
    else:
        source = "mixed"

    for li in leg_info:
        if li["leg"].action == "BUY":
            li["entry_price"] += slippage_pts
        else:
            li["entry_price"] -= slippage_pts

    net_entry = sum(li["entry_price"] * li["leg"].direction for li in leg_info)

    has_sell = any(leg.action == "SELL" for leg in legs)
    has_buy = any(leg.action == "BUY" for leg in legs)
    if has_sell and has_buy:
        ce_strikes = [atm_strike + l.strike_offset for l in legs if l.option_type == "CE"]
        pe_strikes = [atm_strike + l.strike_offset for l in legs if l.option_type == "PE"]
        ce_width = (max(ce_strikes) - min(ce_strikes)) if len(ce_strikes) > 1 else 0
        pe_width = (max(pe_strikes) - min(pe_strikes)) if len(pe_strikes) > 1 else 0
        max_width = max(ce_width, pe_width)
        max_risk = max_width - abs(net_entry) if max_width > 0 else abs(net_entry)
    else:
        max_risk = abs(net_entry)

    max_risk_amount = max_risk * lot_size
    sl_threshold = -max_risk_amount * stop_loss_pct / 100
    tp_threshold = abs(net_entry) * lot_size * target_pct / 100

    n_candles = min(len(li["prices"]) for li in leg_info)
    peak_pnl = 0.0
    trough_pnl = 0.0
    exit_reason = "expiry"
    exit_idx = n_candles - 1

    for i in range(n_candles):
        pnl = 0.0
        for li in leg_info:
            current_price = li["prices"].iloc[i]["ltp"]
            leg_pnl = (current_price - li["entry_price"]) * li["leg"].direction * lot_size
            pnl += leg_pnl
        peak_pnl = max(peak_pnl, pnl)
        trough_pnl = min(trough_pnl, pnl)

        if sl_threshold < 0 and pnl <= sl_threshold:
            exit_reason = "stoploss"
            exit_idx = i
            break
        if tp_threshold > 0 and pnl >= tp_threshold:
            exit_reason = "target"
            exit_idx = i
            break

    total_pnl = 0.0
    legs_detail = []
    for li in leg_info:
        idx = min(exit_idx, len(li["prices"]) - 1)
        exit_price = li["prices"].iloc[idx]["ltp"]
        if li["leg"].action == "BUY":
            exit_price -= slippage_pts
        else:
            exit_price += slippage_pts

        leg_pnl = (exit_price - li["entry_price"]) * li["leg"].direction * lot_size
        total_pnl += leg_pnl
        legs_detail.append({
            "strike": li["strike"],
            "action": li["leg"].action,
            "type": li["leg"].option_type,
            "entry_price": round(li["entry_price"], 2),
            "exit_price": round(exit_price, 2),
            "pnl": round(leg_pnl, 2),
        })

    # Realistic brokerage + turnover-based STT estimate
    gross_turnover = sum(
        (li["entry_price"] + li["exit_price"]) * lot_size
        for li in legs_detail if "error" not in li
    )
    stt_pct = getattr(config, "STT_EST_PCT", 0.0006)
    est_charges = (brokerage_per_lot * len(legs) * 2) + (gross_turnover * stt_pct)
    total_pnl -= est_charges

    return TradeResult(
        expiry=expiry,
        entry_date=entry_dt,
        atm_strike=atm_strike,
        legs_detail=legs_detail,
        total_pnl=round(total_pnl, 2),
        exit_reason=exit_reason,
        data_source=source,
        peak_pnl=round(peak_pnl, 2),
        trough_pnl=round(trough_pnl, 2),
    )


def _nearest_expiry_on_or_after(d: date, expiry_weekday: int = 3) -> date:
    while d.weekday() != expiry_weekday:
        d += timedelta(days=1)
    return d


def _get_trading_days(history_fetcher, start: date, end: date) -> list[date]:
    candles = history_fetcher.get_spot_candles(
        start.strftime("%Y-%m-%d"),
        end.strftime("%Y-%m-%d"),
        "D",
    )
    if candles.empty:
        return []
    return sorted(candles["timestamp"].dt.date.unique())


def run_backtest(history_fetcher, strategy_name: str,
                 start_date: date, end_date: date,
                 ce_offset: int = 200, pe_offset: int = 200,
                 wing_width: int = 50, lot_size: int = None,
                 stop_loss_pct: float = 50, target_pct: float = 50,
                 days_before_expiry: int = 4,
                 resolution: str = "15",
                 iv: float = 0.15,
                 slippage_pts: float = 1.0,
                 brokerage_per_lot: float = 20.0,
                 holding_mode: str = "Expiry",
                 expiry_weekday: int = 3,
                 progress_callback=None) -> BacktestResult:
    if lot_size is None:
        lot_size = config.NIFTY_LOT_SIZE
    data_store.init_db()
    legs_template = construct_strategy_legs(strategy_name, ce_offset, pe_offset, wing_width)

    result = BacktestResult(
        strategy_name=strategy_name,
        params={
            "ce_offset": ce_offset, "pe_offset": pe_offset,
            "wing_width": wing_width, "lot_size": lot_size,
            "stop_loss_pct": stop_loss_pct, "target_pct": target_pct,
            "holding_mode": holding_mode,
            "days_before_expiry": days_before_expiry,
            "resolution": resolution, "iv": f"{iv*100:.0f}%",
            "slippage": f"{slippage_pts} pts",
            "brokerage": f"₹{brokerage_per_lot}/lot",
            "stt_est_pct": f"{getattr(config, 'STT_EST_PCT', 0.0006)*100:.3f}%",
            "start_date": str(start_date), "end_date": str(end_date),
        },
    )

    if holding_mode == "Overnight":
        _run_overnight_backtest(
            history_fetcher, result, legs_template, lot_size,
            start_date, end_date, iv, slippage_pts, brokerage_per_lot,
            expiry_weekday, progress_callback,
        )
    elif holding_mode in ("Intraday", "BTST"):
        _run_daily_backtest(
            history_fetcher, result, legs_template, lot_size,
            start_date, end_date, stop_loss_pct, target_pct,
            resolution, iv, slippage_pts, brokerage_per_lot,
            holding_mode, expiry_weekday, progress_callback,
        )
    else:
        _run_expiry_backtest(
            history_fetcher, result, legs_template, lot_size,
            start_date, end_date, stop_loss_pct, target_pct,
            days_before_expiry, resolution, iv, slippage_pts,
            brokerage_per_lot, expiry_weekday, progress_callback,
        )

    result.summary = calculate_summary(result.trades, holding_mode)
    return result


def _run_expiry_backtest(history_fetcher, result, legs_template, lot_size,
                         start_date, end_date, stop_loss_pct, target_pct,
                         days_before_expiry, resolution, iv,
                         slippage_pts, brokerage_per_lot,
                         expiry_weekday, progress_callback):
    expanded_end = end_date + timedelta(days=7)
    expiries = generate_weekly_expiries(start_date, expanded_end, expiry_weekday)
    cumulative_pnl = 0.0
    if not expiries:
        result.warnings.append(f"No weekly expiries found between {start_date} and {expanded_end}")

    for i, expiry in enumerate(expiries):
        if progress_callback:
            progress_callback(i, len(expiries), f"Processing expiry {expiry}")
        entry_dt = entry_date_for_expiry(expiry, days_before_expiry)
        window_start = entry_dt - timedelta(days=5)
        spot_candles = history_fetcher.get_spot_candles(
            window_start.strftime("%Y-%m-%d"), expiry.strftime("%Y-%m-%d"), resolution,
        )
        if spot_candles.empty:
            err = history_fetcher.last_error or "unknown"
            result.warnings.append(f"No spot data near {entry_dt} for expiry {expiry}: {err}")
            continue
        on_or_after = spot_candles[spot_candles["timestamp"].dt.date >= entry_dt]
        actual_entry_dt = on_or_after.iloc[0]["timestamp"].date() if not on_or_after.empty else spot_candles.iloc[-1]["timestamp"].date()
        entry_candles = spot_candles[spot_candles["timestamp"].dt.date == actual_entry_dt]
        if entry_candles.empty:
            entry_candles = on_or_after if not on_or_after.empty else spot_candles
        spot_at_entry = entry_candles.iloc[0]["open"]
        atm_strike = determine_atm_strike(spot_at_entry)

        trade = simulate_single_expiry(
            spot_candles, expiry, atm_strike, legs_template,
            lot_size, stop_loss_pct, target_pct, actual_entry_dt, iv,
            slippage_pts, brokerage_per_lot,
        )
        result.trades.append(trade)
        if trade.exit_reason == "skipped":
            detail = trade.legs_detail[0] if trade.legs_detail else {}
            result.warnings.append(f"Expiry {expiry}: skipped — {detail.get('error', 'unknown')}")
        else:
            cumulative_pnl += trade.total_pnl
        result.equity_curve.append(cumulative_pnl)
    if progress_callback:
        progress_callback(len(expiries), len(expiries), "Done")


def _run_daily_backtest(history_fetcher, result, legs_template, lot_size,
                        start_date, end_date, stop_loss_pct, target_pct,
                        resolution, iv, slippage_pts, brokerage_per_lot,
                        holding_mode, expiry_weekday, progress_callback):
    trading_days = _get_trading_days(history_fetcher, start_date, end_date)
    if not trading_days:
        err = history_fetcher.last_error or "no data"
        result.warnings.append(f"No trading days found {start_date}→{end_date}: {err}")
        return
    cumulative_pnl = 0.0
    day_pairs = list(zip(trading_days[:-1], trading_days[1:])) if holding_mode == "BTST" else [(d, d) for d in trading_days]
    total = len(day_pairs)

    for i, (entry_day, exit_day) in enumerate(day_pairs):
        if progress_callback:
            progress_callback(i, total, f"Processing {entry_day}")
        expiry = _nearest_expiry_on_or_after(entry_day, expiry_weekday)
        spot_candles = history_fetcher.get_spot_candles(
            entry_day.strftime("%Y-%m-%d"), exit_day.strftime("%Y-%m-%d"), resolution,
        )
        if spot_candles.empty:
            result.warnings.append(f"No spot data for {entry_day}: {history_fetcher.last_error or 'no data'}")
            continue
        if holding_mode == "Intraday":
            spot_candles = spot_candles[spot_candles["timestamp"].dt.date == entry_day]
            if spot_candles.empty:
                result.warnings.append(f"No intraday candles for {entry_day}")
                continue
        spot_at_entry = spot_candles.iloc[0]["open"]
        atm_strike = determine_atm_strike(spot_at_entry)

        trade = simulate_single_expiry(
            spot_candles, expiry, atm_strike, legs_template,
            lot_size, stop_loss_pct, target_pct, entry_day, iv,
            slippage_pts, brokerage_per_lot,
        )
        if trade.exit_reason == "expiry":
            trade = TradeResult(
                expiry=trade.expiry, entry_date=trade.entry_date,
                atm_strike=trade.atm_strike, legs_detail=trade.legs_detail,
                total_pnl=trade.total_pnl,
                exit_reason="eod" if holding_mode == "Intraday" else "next_day_close",
                data_source=trade.data_source,
                peak_pnl=trade.peak_pnl, trough_pnl=trade.trough_pnl,
            )
        result.trades.append(trade)
        if trade.exit_reason == "skipped":
            detail = trade.legs_detail[0] if trade.legs_detail else {}
            result.warnings.append(f"{entry_day}: skipped — {detail.get('error', 'unknown')}")
        else:
            cumulative_pnl += trade.total_pnl
        result.equity_curve.append(cumulative_pnl)
    if progress_callback:
        progress_callback(total, total, "Done")


def _run_overnight_backtest(history_fetcher, result, legs_template, lot_size,
                            start_date, end_date, iv, slippage_pts,
                            brokerage_per_lot, expiry_weekday, progress_callback):
    r = config.RISK_FREE_RATE
    daily_candles = history_fetcher.get_spot_candles(
        start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d"), "D",
    )
    if daily_candles.empty:
        result.warnings.append(f"No daily data {start_date}→{end_date}: {history_fetcher.last_error or 'no data'}")
        return
    daily_candles = daily_candles.sort_values("timestamp").reset_index(drop=True)
    if len(daily_candles) < 2:
        result.warnings.append("Need at least 2 trading days for overnight backtest")
        return

    cumulative_pnl = 0.0
    total = len(daily_candles) - 1
    stt_pct = getattr(config, "STT_EST_PCT", 0.0006)

    for i in range(total):
        if progress_callback:
            progress_callback(i, total, f"Processing {daily_candles.iloc[i]['timestamp'].date()}")
        day1, day2 = daily_candles.iloc[i], daily_candles.iloc[i + 1]
        entry_day, exit_day = day1["timestamp"].date(), day2["timestamp"].date()
        expiry = _nearest_expiry_on_or_after(entry_day, expiry_weekday)

        entry_ts = datetime.combine(entry_day, datetime.min.time()).replace(hour=15, minute=30)
        exit_ts = datetime.combine(exit_day, datetime.min.time()).replace(hour=9, minute=15)
        expiry_ts = datetime.combine(expiry, datetime.min.time()).replace(hour=15, minute=30)
        T_entry = max((expiry_ts - entry_ts).total_seconds() / (365.25 * 86400), 0)
        T_exit = max((expiry_ts - exit_ts).total_seconds() / (365.25 * 86400), 0)
        atm_strike = determine_atm_strike(day1["close"])

        total_pnl = 0.0
        legs_detail = []
        skip = False
        for leg in legs_template:
            strike = atm_strike + leg.strike_offset
            entry_price = bs_price(day1["close"], strike, T_entry, r, iv, leg.option_type)
            exit_price = bs_price(day2["open"], strike, T_exit, r, iv, leg.option_type)
            if leg.action == "BUY":
                entry_price += slippage_pts
                exit_price -= slippage_pts
            else:
                entry_price -= slippage_pts
                exit_price += slippage_pts
            if entry_price < 0.5:
                skip = True
                break
            leg_pnl = (exit_price - entry_price) * leg.direction * lot_size
            total_pnl += leg_pnl
            legs_detail.append({
                "strike": strike, "action": leg.action, "type": leg.option_type,
                "entry_price": round(entry_price, 2), "exit_price": round(exit_price, 2),
                "pnl": round(leg_pnl, 2),
            })

        if skip:
            trade = TradeResult(
                expiry=expiry, entry_date=entry_day, atm_strike=atm_strike,
                legs_detail=[{"error": "premium too low"}],
                total_pnl=0, exit_reason="skipped", data_source="bs_model",
            )
        else:
            gross_turnover = sum((ld["entry_price"] + ld["exit_price"]) * lot_size for ld in legs_detail)
            total_pnl -= (brokerage_per_lot * len(legs_template) * 2) + (gross_turnover * stt_pct)
            trade = TradeResult(
                expiry=expiry, entry_date=entry_day, atm_strike=atm_strike,
                legs_detail=legs_detail, total_pnl=round(total_pnl, 2),
                exit_reason="next_day_open", data_source="bs_model",
                peak_pnl=round(total_pnl, 2) if total_pnl > 0 else 0,
                trough_pnl=round(total_pnl, 2) if total_pnl < 0 else 0,
            )
        result.trades.append(trade)
        if trade.exit_reason != "skipped":
            cumulative_pnl += trade.total_pnl
        result.equity_curve.append(cumulative_pnl)
    if progress_callback:
        progress_callback(total, total, "Done")


def calculate_summary(trades: list[TradeResult], holding_mode: str = "Expiry") -> dict:
    valid = [t for t in trades if t.exit_reason != "skipped"]
    if not valid:
        return {
            "total_trades": 0, "executed_trades": 0,
            "skipped": len(trades), "total_pnl": 0,
            "win_rate": 0, "avg_win": 0, "avg_loss": 0,
            "max_drawdown": 0, "profit_factor": 0, "expectancy": 0,
            "sharpe_ratio": 0, "sortino_ratio": 0,
        }
    pnls = [t.total_pnl for t in valid]
    winners = [p for p in pnls if p > 0]
    losers = [p for p in pnls if p <= 0]
    total_pnl = sum(pnls)
    win_rate = len(winners) / len(valid) * 100
    avg_win = np.mean(winners) if winners else 0
    avg_loss = np.mean(losers) if losers else 0
    gross_profit = sum(winners)
    gross_loss = abs(sum(losers))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")
    cum = np.cumsum(pnls)
    max_drawdown = abs((cum - np.maximum.accumulate(cum)).min()) if len(cum) > 0 else 0
    expectancy = (win_rate / 100 * avg_win) - ((1 - win_rate / 100) * abs(avg_loss))
    trades_per_year = 250 if holding_mode in ("Intraday", "BTST", "Overnight") else 52
    pnl_arr = np.array(pnls)
    std_ret = pnl_arr.std()
    sharpe = (pnl_arr.mean() / std_ret * np.sqrt(trades_per_year)) if std_ret > 0 else 0
    downside = pnl_arr[pnl_arr < 0]
    downside_std = downside.std() if len(downside) > 1 else 0
    sortino = (pnl_arr.mean() / downside_std * np.sqrt(trades_per_year)) if downside_std > 0 else 0
    exit_reasons = {}
    data_sources = {}
    for t in valid:
        exit_reasons[t.exit_reason] = exit_reasons.get(t.exit_reason, 0) + 1
        src = t.data_source or "unknown"
        data_sources[src] = data_sources.get(src, 0) + 1
    return {
        "total_trades": len(trades), "executed_trades": len(valid),
        "skipped": len(trades) - len(valid), "total_pnl": round(total_pnl, 2),
        "win_rate": round(win_rate, 1), "winners": len(winners), "losers": len(losers),
        "avg_win": round(avg_win, 2), "avg_loss": round(avg_loss, 2),
        "max_drawdown": round(max_drawdown, 2), "profit_factor": round(profit_factor, 2),
        "expectancy": round(expectancy, 2), "sharpe_ratio": round(sharpe, 2),
        "sortino_ratio": round(sortino, 2), "best_trade": round(max(pnls), 2),
        "worst_trade": round(min(pnls), 2), "exit_reasons": exit_reasons,
        "data_sources": data_sources,
    }
