"""Fetch option chain and market data from the FYERS API."""

import re
from datetime import date, datetime

import pandas as pd
from fyers_apiv3 import fyersModel

import config


def _first(item, *keys, default=None):
    """Return the first non-empty value from possible API field names."""
    for key in keys:
        value = item.get(key)
        if value is not None and value != "":
            return value
    return default


def _number(value, default=0.0):
    """Safely convert API values to numbers."""
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _extract_strike(item):
    """Extract strike price from API fields or option symbol."""
    strike = _number(
        _first(
            item,
            "strikePrice",
            "strike_price",
            "strikeprice",
            "strike",
        ),
        0,
    )

    if strike > 0:
        return strike

    symbol = str(item.get("symbol", ""))
    match = re.search(r"(\d{4,6})(CE|PE)$", symbol)

    if match:
        return float(match.group(1))

    return 0.0


def _extract_option_type(item):
    """Normalize CE/PE option type."""
    value = str(
        _first(item, "option_type", "optionType", "type", default="")
    ).upper()

    if value in ("CE", "PE"):
        return value

    symbol = str(item.get("symbol", "")).upper()

    if symbol.endswith("CE"):
        return "CE"
    if symbol.endswith("PE"):
        return "PE"

    return value


def _extract_greeks(item):
    """Read Greeks when supplied by the API."""
    greeks = item.get("greeks") or {}

    if not isinstance(greeks, dict):
        greeks = {}

    return {
        "delta": _number(
            _first(item, "delta", default=greeks.get("delta")),
            None,
        ),
        "gamma": _number(
            _first(item, "gamma", default=greeks.get("gamma")),
            None,
        ),
        "theta": _number(
            _first(item, "theta", default=greeks.get("theta")),
            None,
        ),
        "vega": _number(
            _first(item, "vega", default=greeks.get("vega")),
            None,
        ),
    }


def _normalize_option(item):
    """Convert one FYERS option-chain item into a consistent row."""
    oi = _number(_first(item, "oi", "open_interest"), 0)

    previous_oi_raw = _first(
        item,
        "prevOI",
        "prev_oi",
        "previous_oi",
        default=None,
    )

    previous_oi = (
        _number(previous_oi_raw, None)
        if previous_oi_raw is not None
        else None
    )

    api_oi_change = _first(
        item,
        "oich",
        "oi_change",
        "change_oi",
        default=None,
    )

    oi_change = (
        _number(api_oi_change, None)
        if api_oi_change is not None
        else (
            oi - previous_oi
            if previous_oi is not None
            else None
        )
    )

    ltp = _number(_first(item, "ltp", "lp"), 0)
    bid = _number(_first(item, "bid", "bid_price"), 0)
    ask = _number(_first(item, "ask", "ask_price"), 0)

    change = _number(
        _first(item, "change", "ltpch", "ltp_change"),
        0,
    )

    change_pct = _number(
        _first(item, "changePer", "chp", "ltpchp"),
        0,
    )

    row = {
        "symbol": str(item.get("symbol", "")),
        "strike": _extract_strike(item),
        "option_type": _extract_option_type(item),
        "ltp": ltp,
        "bid": bid,
        "ask": ask,
        "open": _number(_first(item, "open", "open_price"), 0),
        "high": _number(_first(item, "high", "high_price"), 0),
        "low": _number(_first(item, "low", "low_price"), 0),
        "prev_close": _number(
            _first(item, "prevClose", "prev_close", "prev_close_price"),
            0,
        ),
        "volume": _number(
            _first(item, "volume", "vol_traded_today"),
            0,
        ),
        "oi": oi,
        "prev_oi": previous_oi,
        "oi_change": oi_change,
        "change": change,
        "change_pct": change_pct,
        "iv": _number(_first(item, "iv", "implied_volatility"), None),
    }

    row.update(_extract_greeks(item))

    row["spread"] = ask - bid if bid > 0 and ask > 0 else None

    row["spread_pct"] = (
        (row["spread"] / ltp) * 100
        if row["spread"] is not None and ltp > 0
        else None
    )

    return row


class FyersDataFetcher:
    """Wrapper around FYERS API for spot, options and futures data."""

    def __init__(
        self,
        access_token: str,
        underlying: str = None,
        options_symbol: str = None,
    ):
        self.fyers = fyersModel.FyersModel(
            client_id=config.FYERS_APP_ID,
            token=access_token,
            is_async=False,
            log_path="",
        )

        self.underlying = underlying or config.NIFTY_UNDERLYING

        # Fixed: use the configured options symbol as the fallback.
        self.options_symbol = (
            options_symbol or config.NIFTY_OPTIONS_SYMBOL
        )

    @staticmethod
    def _check_response(resp, label):
        if not isinstance(resp, dict):
            raise RuntimeError(f"{label}: Invalid API response")

        if resp.get("s") == "error":
            raise RuntimeError(f"{label}: {resp}")

        code = resp.get("code")
        if code not in (None, 200):
            raise RuntimeError(f"{label}: {resp}")

    # ---------------------------------------------------------
    # SPOT QUOTE
    # ---------------------------------------------------------

    def get_spot_quote(self):
        resp = self.fyers.quotes({"symbols": self.underlying})
        self._check_response(resp, "Spot quotes API error")

        data = resp.get("d", [])

        if not data or not isinstance(data[0].get("v"), dict):
            raise RuntimeError(f"Spot quote missing: {resp}")

        d = data[0]["v"]

        return {
            "ltp": _number(d.get("lp")),
            "change": _number(d.get("ch")),
            "change_pct": _number(d.get("chp")),
            "open": _number(d.get("open_price")),
            "high": _number(d.get("high_price")),
            "low": _number(d.get("low_price")),
            "prev_close": _number(d.get("prev_close_price")),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

    # ---------------------------------------------------------
    # OPTION CHAIN
    # ---------------------------------------------------------

    def _fetch_option_chain_response(self, strike_count=None, expiry_ts=""):
        if strike_count is None:
            strike_count = config.DEFAULT_STRIKE_COUNT

        params = {
            "symbol": self.options_symbol,
            "strikecount": int(strike_count),
            "timestamp": str(expiry_ts or ""),
        }

        resp = self.fyers.optionchain(params)
        self._check_response(resp, "Option chain API error")

        return resp

    def _build_chain_dataframe(self, chain):
        if not chain:
            return pd.DataFrame()

        rows = [
            _normalize_option(item)
            for item in chain
            if isinstance(item, dict)
        ]

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows)

        numeric_columns = [
            "strike",
            "ltp",
            "bid",
            "ask",
            "open",
            "high",
            "low",
            "prev_close",
            "volume",
            "oi",
            "prev_oi",
            "oi_change",
            "change",
            "change_pct",
            "iv",
            "delta",
            "gamma",
            "theta",
            "vega",
            "spread",
            "spread_pct",
        ]

        for column in numeric_columns:
            if column in df.columns:
                df[column] = pd.to_numeric(
                    df[column],
                    errors="coerce",
                )

        return df

    def get_option_chain(self, strike_count=None, expiry_ts=""):
        resp = self._fetch_option_chain_response(
            strike_count,
            expiry_ts,
        )

        chain = resp.get("data", {}).get("optionsChain", [])

        return self._build_chain_dataframe(chain)

    def get_option_chain_with_expiries(
        self,
        strike_count=None,
        expiry_ts="",
    ):
        resp = self._fetch_option_chain_response(
            strike_count,
            expiry_ts,
        )

        data = resp.get("data", {})

        chain = data.get("optionsChain", [])
        expiry_data = data.get("expiryData", [])

        df = self._build_chain_dataframe(chain)

        return df, expiry_data

    def get_expiry_dates(self):
        resp = self._fetch_option_chain_response(
            strike_count=1,
            expiry_ts="",
        )

        expiry_data = resp.get("data", {}).get("expiryData", [])

        if not expiry_data:
            raise RuntimeError(
                f"No expiry data returned: {resp}"
            )

        return expiry_data

    # ---------------------------------------------------------
    # INDIA VIX
    # ---------------------------------------------------------

    def get_vix_quote(self):
        resp = self.fyers.quotes({"symbols": config.VIX_SYMBOL})
        self._check_response(resp, "VIX quotes API error")

        data = resp.get("d", [])

        if not data or not isinstance(data[0].get("v"), dict):
            raise RuntimeError(f"VIX quote missing: {resp}")

        d = data[0]["v"]

        return {
            "ltp": _number(d.get("lp")),
            "change": _number(d.get("ch")),
            "change_pct": _number(d.get("chp")),
            "open": _number(d.get("open_price")),
            "high": _number(d.get("high_price")),
            "low": _number(d.get("low_price")),
            "prev_close": _number(d.get("prev_close_price")),
        }

    # ---------------------------------------------------------
    # FUTURES
    # ---------------------------------------------------------

    @staticmethod
    def _futures_symbol(prefix, dt=None):
        dt = dt or date.today()
        yy = dt.strftime("%y")
        month = dt.strftime("%b").upper()

        return f"{prefix}{yy}{month}FUT"

    def get_futures_quote(self, futures_prefix=None):
        prefix = futures_prefix or "NSE:NIFTY"
        today = date.today()

        symbols = [
            self._futures_symbol(prefix, today),
        ]

        if today.month == 12:
            next_month = today.replace(
                year=today.year + 1,
                month=1,
                day=1,
            )
        else:
            next_month = today.replace(
                month=today.month + 1,
                day=1,
            )

        symbols.append(
            self._futures_symbol(prefix, next_month)
        )

        for symbol in symbols:
            try:
                resp = self.fyers.quotes({"symbols": symbol})
                self._check_response(resp, "Futures quotes API error")

                data = resp.get("d", [])

                if not data or not isinstance(data[0].get("v"), dict):
                    continue

                d = data[0]["v"]

                ltp = _number(d.get("lp"))

                if ltp <= 0:
                    continue

                return {
                    "symbol": symbol,
                    "ltp": ltp,
                    "change": _number(d.get("ch")),
                    "change_pct": _number(d.get("chp")),
                    "open": _number(d.get("open_price")),
                    "high": _number(d.get("high_price")),
                    "low": _number(d.get("low_price")),
                    "prev_close": _number(d.get("prev_close_price")),
                    "volume": _number(d.get("volume")),
                    "oi": _number(
                        _first(d, "open_interest", "oi")
                    ),
                }

            except Exception:
                continue

        return None
