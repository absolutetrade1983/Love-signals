import os
from dotenv import load_dotenv

load_dotenv()


def _get_secret(key: str, default: str = "") -> str:
    """Read from Streamlit Cloud secrets first, then .env / os.environ."""
    try:
        import streamlit as st
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return os.getenv(key, default)


# Fyers API credentials
FYERS_APP_ID = _get_secret("FYERS_APP_ID")
FYERS_SECRET_KEY = _get_secret("FYERS_SECRET_KEY")
FYERS_REDIRECT_URI = _get_secret(
    "FYERS_REDIRECT_URI",
    "https://trade.fyers.in/api-login/redirect-uri/abc123",
)

# NVIDIA AI (trade analysis)
NVIDIA_API_KEY = _get_secret("NVIDIA_API_KEY")
NVIDIA_MODEL = _get_secret(
    "NVIDIA_MODEL",
    "nvidia/nemotron-3.5-lightning-30b-a3b",
)

# Market settings
RISK_FREE_RATE = float(_get_secret("RISK_FREE_RATE", "0.07"))
DEFAULT_STRIKE_COUNT = int(_get_secret("DEFAULT_STRIKE_COUNT", "15"))
REFRESH_INTERVAL_SEC = float(_get_secret("REFRESH_INTERVAL_SEC", "1"))
LIVE_DATA_STALE_SEC = int(_get_secret("LIVE_DATA_STALE_SEC", "10"))
CHAIN_REST_REFRESH_SEC = int(_get_secret("CHAIN_REST_REFRESH_SEC", "60"))

# Symbols
NIFTY_UNDERLYING = "NSE:NIFTY50-INDEX"
NIFTY_OPTIONS_SYMBOL = "NSE:NIFTY50-INDEX"
VIX_SYMBOL = "NSE:INDIAVIX-INDEX"

# NIFTY option parameters
NIFTY_LOT_SIZE = 65
NIFTY_STRIKE_STEP = 50

# Index profiles for multi-index support
INDEX_PROFILES = {
    "NIFTY 50": {
        "name": "NIFTY 50",
        "underlying": "NSE:NIFTY50-INDEX",
        "options_symbol": "NSE:NIFTY50-INDEX",
        "futures_prefix": "NSE:NIFTY",
        "lot_size": 65,
        "strike_step": 50,
        "expiry_weekday": 3,  # Thursday
    },
    "SENSEX": {
        "name": "SENSEX",
        "underlying": "BSE:SENSEX-INDEX",
        "options_symbol": "BSE:SENSEX-INDEX",
        "futures_prefix": "BSE:SENSEX",
        "lot_size": 10,
        "strike_step": 100,
        "expiry_weekday": 4,  # Friday
    },
}

# Simple BUY CE / BUY PE trade rules (used for SL / TP / time in signals)
TRADE_SL_PCT = float(_get_secret("TRADE_SL_PCT", "0.25"))   # premium SL = 25% below entry
TRADE_RR = float(_get_secret("TRADE_RR", "1.8"))            # target = 1.8x the risk
ENTRY_WINDOW = _get_secret("ENTRY_WINDOW", "09:45-10:30")   # best time to enter
TIME_STOP = _get_secret("TIME_STOP", "13:30")               # exit if no move by now
EXIT_BY = _get_secret("EXIT_BY", "15:00")                   # forced intraday exit

# Quick trade (10-min + 15-min confirmed) rules
QUICK_SL_PCT = float(_get_secret("QUICK_SL_PCT", "0.20"))   # premium SL = 20% below entry
QUICK_T1_R = float(_get_secret("QUICK_T1_R", "1.0"))        # Target 1 = 1x the risk
QUICK_RR = float(_get_secret("QUICK_RR", "2.0"))            # Target 2 = 2x the risk
QUICK_HOLD_MIN = int(_get_secret("QUICK_HOLD_MIN", "15"))   # max hold time in minutes
QUICK_ENTRY_START = _get_secret("QUICK_ENTRY_START", "09:25")  # no new trade before this
QUICK_ENTRY_END = _get_secret("QUICK_ENTRY_END", "14:45")      # no new trade after this

# 5-of-10 indicator confluence trade box
CONFLUENCE_MIN_VOTES = int(_get_secret("CONFLUENCE_MIN_VOTES", "5"))   # indicators that must agree
CONFLUENCE_CONFIRM_BARS = int(_get_secret("CONFLUENCE_CONFIRM_BARS", "2"))  # consecutive confirmations
CONFLUENCE_STRIKE = _get_secret("CONFLUENCE_STRIKE", "ATM")            # ATM / ITM1 / OTM1
# Fixed option-premium levels for the Confluence Trade box.
# Targets are absolute premium points above entry; SL is points below entry.
CONFLUENCE_SL_POINTS = float(_get_secret("CONFLUENCE_SL_POINTS", "6.0"))
CONFLUENCE_T1_POINTS = float(_get_secret("CONFLUENCE_T1_POINTS", "15.0"))
CONFLUENCE_T2_POINTS = float(_get_secret("CONFLUENCE_T2_POINTS", "20.0"))
CONFLUENCE_HOLD_MIN = int(_get_secret("CONFLUENCE_HOLD_MIN", "30"))    # max hold (minutes)
CONFLUENCE_COOLDOWN_MIN = int(_get_secret("CONFLUENCE_COOLDOWN_MIN", "10"))  # gap after a close
CONFLUENCE_ENTRY_START = _get_secret("CONFLUENCE_ENTRY_START", "09:20")
CONFLUENCE_ENTRY_END = _get_secret("CONFLUENCE_ENTRY_END", "14:45")

# Signal quality / VIX / Cost filters
MIN_VIX_FOR_SELL = float(_get_secret("MIN_VIX_FOR_SELL", "12.0"))
MAX_VIX_FOR_BUY = float(_get_secret("MAX_VIX_FOR_BUY", "20.0"))
STT_EST_PCT = float(_get_secret("STT_EST_PCT", "0.0006"))

# Backtesting
HISTORY_API_DELAY_SEC = 0.15

# Token file path
TOKEN_FILE = os.path.join(os.path.dirname(__file__), ".fyers_token")
