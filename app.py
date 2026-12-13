from __future__ import annotations

import pandas as pd
import streamlit as st
import yfinance as yf


st.set_page_config(page_title="44 MA Scanner", page_icon="📈", layout="wide")

FYERS_FO_MASTER = "https://public.fyers.in/sym_details/NSE_FO.csv"
NIFTY100_MASTER = "https://www.niftyindices.com/IndexConstituent/ind_nifty100list.csv"
FO_COLUMNS = [
    "Fytoken", "Symbol Details", "Instrument Type", "Lot Size", "Tick Size", "ISIN",
    "Trading Session", "Last Update", "Expiry", "Symbol ticker", "Exchange", "Segment",
    "Scrip code", "Underlying symbol", "Underlying scrip code", "Strike price", "Option type",
    "Underlying FyToken", "Reserved 1", "Reserved 2", "Reserved 3",
]
INDEX_UNDERLYINGS = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50", "SENSEX", "BANKEX"}


def yahoo_symbol(symbol: str) -> str:
    symbol = symbol.strip().upper()
    return symbol if "." in symbol else f"{symbol}.NS"


@st.cache_data(ttl=86400, show_spinner=False)
def get_universe(name: str) -> list[str]:
    if name == "Nifty 100":
        table = pd.read_csv(NIFTY100_MASTER)
        symbol_col = next((c for c in table.columns if c.strip().lower() == "symbol"), None)
        if not symbol_col:
            raise ValueError("Nifty Indices CSV did not contain a Symbol column.")
        return sorted(table[symbol_col].dropna().astype(str).str.strip().unique().tolist())
    if name == "F&O stocks":
        table = pd.read_csv(FYERS_FO_MASTER, header=None, names=FO_COLUMNS, low_memory=False)
        table = table[table["Underlying symbol"].astype(str).str.lower() != "underlying symbol"]
        underlyings = table["Underlying symbol"].dropna().astype(str).str.strip().str.upper()
        symbols = sorted({
            s for s in underlyings
            if s and s not in INDEX_UNDERLYINGS and not s.startswith("NIFTY")
            and not s.endswith("-INDEX")
        })
        if not symbols:
            raise ValueError("No stock underlyings were found in the public F&O symbol master.")
        return symbols
    raise ValueError(f"Unknown universe: {name}")


@st.cache_data(ttl=900, show_spinner=False)
def download_history(symbols: tuple[str, ...], period: str) -> dict[str, pd.DataFrame]:
    result: dict[str, pd.DataFrame] = {}
    for start in range(0, len(symbols), 50):
        batch = symbols[start:start + 50]
        raw = yf.download(
            tickers=[yahoo_symbol(s) for s in batch], period=period, interval="1d",
            auto_adjust=True, group_by="ticker", threads=True, progress=False,
        )
        for symbol in batch:
            ticker = yahoo_symbol(symbol)
            try:
                frame = raw[ticker].copy() if isinstance(raw.columns, pd.MultiIndex) else raw.copy()
                frame = frame.dropna(subset=["Open", "High", "Low", "Close"])
                if len(frame) >= 50:
                    frame.index = pd.to_datetime(frame.index).tz_localize(None)
                    result[symbol] = frame
            except (KeyError, TypeError):
                continue
    return result


def scan(frames: dict[str, pd.DataFrame], ma_type: str, slope_days: int, support_pct: float,
         max_distance_pct: float) -> tuple[pd.DataFrame, int]:
    rows = []
    eligible = 0
    for symbol, data in frames.items():
        d = data.copy()
        d["MA44"] = (d["Close"].rolling(44).mean() if ma_type == "SMA"
                     else d["Close"].ewm(span=44, adjust=False).mean())
        d = d.dropna(subset=["MA44"])
        if len(d) <= slope_days:
            continue
        eligible += 1
        last = d.iloc[-1]
        prior_ma = d["MA44"].iloc[-(slope_days + 1)]
        slope = (last["MA44"] / prior_ma - 1) * 100 if prior_ma else 0
        low_to_ma_pct = (last["Low"] / last["MA44"] - 1) * 100
        close_to_ma_pct = (last["Close"] / last["MA44"] - 1) * 100
        green = last["Close"] > last["Open"]
        touched_support = -support_pct <= low_to_ma_pct <= support_pct
        above_ma = last["Close"] > last["MA44"]
        not_extended = 0 <= close_to_ma_pct <= max_distance_pct
        if slope > 0 and green and touched_support and above_ma and not_extended:
            rows.append({
                "Symbol": symbol,
                "Date": d.index[-1].strftime("%d %b %Y"),
                "Close (₹)": last["Close"],
                "44 MA (₹)": last["MA44"],
                "Slope / %": slope,
                "Trigger > (₹)": last["High"],
                "Setup low (₹)": last["Low"],
                "Distance from MA / %": close_to_ma_pct,
                "Chart": f"https://finance.yahoo.com/quote/{yahoo_symbol(symbol)}/chart/",
            })
    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values(["Slope / %", "Distance from MA / %"], ascending=[False, True])
    return result, eligible


st.title("44 MA Scanner")
st.caption("Daily swing setups · rule based watchlist · decisions stay with you")

with st.sidebar:
    st.header("Scan settings")
    universe = st.selectbox("Stock universe", ["F&O stocks", "Nifty 100", "Custom symbols"])
    custom = st.text_area("Custom symbols (comma separated)", "RELIANCE, HDFCBANK, INFY") if universe == "Custom symbols" else ""
    ma_type = st.selectbox("44-period average", ["SMA", "EMA"], help="Choose the average used by your version of the setup.")
    slope_days = st.slider("Upward slope lookback (sessions)", 3, 15, 5)
    support_pct = st.slider("Support touch tolerance (%)", 0.0, 3.0, 1.0, 0.1)
    max_distance_pct = st.slider("Maximum close above MA (%)", 0.5, 8.0, 3.0, 0.5)
    lookback = st.selectbox("History", ["6mo", "1y", "2y"], index=1)
    refresh = st.button("Refresh data", type="primary", use_container_width=True)

if refresh:
    download_history.clear()
    get_universe.clear()

if universe == "Custom symbols":
    symbols = list(dict.fromkeys(s.strip().upper() for s in custom.split(",") if s.strip()))
else:
    try:
        with st.spinner("Loading the latest stock universe…"):
            symbols = get_universe(universe)
    except Exception as exc:
        st.error(f"Could not load the {universe} list: {exc}. Try again later or use Custom symbols.")
        st.stop()
if not symbols:
    st.info("Add one or more symbols in the sidebar to start scanning.")
    st.stop()

with st.spinner(f"Scanning daily candles for {len(symbols)} symbols…"):
    frames = download_history(tuple(symbols), lookback)

if not frames:
    st.error("No daily candles were returned. Check the symbols or try again later.")
    st.stop()

matches, eligible = scan(frames, ma_type, slope_days, support_pct, max_distance_pct)
latest = max(frame.index[-1] for frame in frames.values())
st.caption(f"Latest candle in data: {latest:%d %b %Y} · Data provider: Yahoo Finance · Daily bars refresh after close; cached up to 15 minutes.")

c1, c2, c3 = st.columns(3)
c1.metric("Symbols scanned", len(symbols))
c2.metric("With enough history", eligible)
c3.metric("Rule matches", len(matches))

st.subheader("Potential 44 MA pullback setups")
st.markdown("A match means the latest daily candle is green, has tested the rising 44 MA, and closed above it without exceeding the chosen extension limit. **Trigger >** is the setup candle high; confirm the next session and your own risk plan before acting.")
if matches.empty:
    st.info("No symbols match all selected rules in the latest available daily candle.")
else:
    st.dataframe(
        matches,
        column_config={
            "Close (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "44 MA (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Trigger > (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Setup low (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Slope / %": st.column_config.NumberColumn(format="%.2f%%"),
            "Distance from MA / %": st.column_config.NumberColumn(format="%.2f%%"),
            "Chart": st.column_config.LinkColumn(display_text="Open chart"),
        }, hide_index=True, use_container_width=True,
    )
    st.download_button("Download matches as CSV", matches.to_csv(index=False), "44ma_matches.csv", "text/csv")

st.divider()
st.caption("Screening aid only. It does not place orders or account for liquidity, corporate events, transaction costs, gaps, or your personal risk limits. Yahoo Finance data is an unofficial data source; confirm prices and candles with your broker before making a decision.")

